"""Standalone inference module for KotoVec (100 Hz Hourglass-Conformer content encoder).

Self-contained copy of KotoVec's inference architecture (pure PyTorch with SDPA
FlashAttention and fused ``F.rms_norm``, zero external Triton or training
dependencies) so ShiroRVC can load ``rvc/models/embedders/kotovec/kotovec.pth``
on any CUDA or CPU setup.

Output contract:
- Input: 16 kHz mono float32 waveform ``[B, N]`` (raw unnormalized, gain-invariant).
- Output: 100 Hz (10 ms / 160-sample hop) 256-dim continuous features ``[B, N // 160, 256]``.
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from typing import Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F


@dataclasses.dataclass
class KotoVecConfig:
    sample_rate: int = 16000
    n_fft: int = 512
    win_length: int = 400
    hop_length: int = 160
    n_mels: int = 80
    mel_fmin: float = 20.0
    mel_fmax: float = 7600.0
    multi_res_mel: bool = True
    short_n_fft: int = 256
    short_win_length: int = 160
    stem_channels: int = 64
    dim: int = 384
    core_layers: int = 6
    heads: int = 6
    local_ffn_expansion: float = 1.5
    ffn_expansion: float = 2.5
    local_kernel_size: int = 7
    core_kernel_size: int = 15
    core_kernel_sizes: Tuple[int, ...] = (7, 11, 15, 15, 23, 31)
    layerscale_init: float = 0.1
    out_dim: int = 256
    dropout: float = 0.05
    causal: bool = False
    chunk_frames_50hz: int = 0


def _hz_to_mel(hz: torch.Tensor) -> torch.Tensor:
    return 2595.0 * torch.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: torch.Tensor) -> torch.Tensor:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _build_mel_filterbank(
    sample_rate: int,
    n_fft: int,
    n_mels: int,
    fmin: float = 20.0,
    fmax: float = 7600.0,
) -> torch.Tensor:
    n_freqs = n_fft // 2 + 1
    all_freqs = torch.linspace(0.0, sample_rate / 2.0, n_freqs, dtype=torch.float64)
    m_min = _hz_to_mel(torch.tensor(float(fmin), dtype=torch.float64))
    m_max = _hz_to_mel(torch.tensor(float(fmax), dtype=torch.float64))
    m_pts = torch.linspace(m_min, m_max, n_mels + 2, dtype=torch.float64)
    f_pts = _mel_to_hz(m_pts)

    f_diff = f_pts[1:] - f_pts[:-1]
    slopes = f_pts.unsqueeze(0) - all_freqs.unsqueeze(1)
    down = -slopes[:, :-2] / f_diff[:-1].unsqueeze(0).clamp_min(1e-12)
    up = slopes[:, 2:] / f_diff[1:].unsqueeze(0).clamp_min(1e-12)
    fb = torch.clamp(torch.minimum(down, up), min=0.0).transpose(0, 1)

    enorm = 2.0 / (f_pts[2 : n_mels + 2] - f_pts[:n_mels]).clamp_min(1e-12)
    fb = fb * enorm.unsqueeze(1)
    return fb.float()


class GlobalLogMel(nn.Module):
    """Exact 100 Hz Log-Mel frontend with dual-resolution (25 ms + 10 ms) channels."""

    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 512,
        win_length: int = 400,
        hop_length: int = 160,
        n_mels: int = 80,
        fmin: float = 20.0,
        fmax: float = 7600.0,
        eps: float = 1e-5,
        multi_res: bool = True,
        short_n_fft: int = 256,
        short_win_length: int = 160,
    ):
        super().__init__()
        self.sample_rate = int(sample_rate)
        self.n_fft = int(n_fft)
        self.win_length = int(win_length)
        self.hop_length = int(hop_length)
        self.n_mels = int(n_mels)
        self.eps = float(eps)
        self.multi_res = bool(multi_res)
        self.short_n_fft = int(short_n_fft)
        self.short_win_length = int(short_win_length)
        self.out_channels = 2 if self.multi_res else 1

        self.register_buffer("window", torch.hann_window(self.win_length, periodic=True))
        self.register_buffer(
            "mel_fb",
            _build_mel_filterbank(self.sample_rate, self.n_fft, self.n_mels, fmin, fmax),
        )
        self.register_buffer("mel_mean", torch.full((self.n_mels,), -6.0))
        self.register_buffer("mel_std", torch.full((self.n_mels,), 2.5))

        if self.multi_res:
            self.register_buffer("short_window", torch.hann_window(self.short_win_length, periodic=True))
            self.register_buffer(
                "short_mel_fb",
                _build_mel_filterbank(self.sample_rate, self.short_n_fft, self.n_mels, fmin, fmax),
            )
            self.register_buffer("short_mel_mean", torch.full((self.n_mels,), -6.5))
            self.register_buffer("short_mel_std", torch.full((self.n_mels,), 2.5))

    def _stft_mag(self, wav: torch.Tensor, n_fft: int, win_length: int, window: torch.Tensor) -> torch.Tensor:
        with torch.autocast(wav.device.type, enabled=False):
            w = wav.float()
            if w.dim() == 1:
                w = w.unsqueeze(0)
            n_frames = w.shape[-1] // self.hop_length
            pad = n_fft // 2
            w_pad = F.pad(w, (pad, pad), mode="constant", value=0.0)
            spec = torch.stft(
                w_pad,
                n_fft=n_fft,
                hop_length=self.hop_length,
                win_length=win_length,
                window=window.to(device=w.device, dtype=torch.float32),
                center=False,
                return_complex=True,
            )
            if n_frames > 0 and spec.shape[-1] > n_frames:
                spec = spec[..., :n_frames]
            return torch.sqrt(spec.real.square() + spec.imag.square() + 1e-12)

    def _mag_to_norm_mel(
        self,
        mag: torch.Tensor,
        mel_fb: torch.Tensor,
        mel_mean: torch.Tensor,
        mel_std: torch.Tensor,
    ) -> torch.Tensor:
        with torch.autocast(mag.device.type, enabled=False):
            m = torch.matmul(mel_fb.to(device=mag.device, dtype=torch.float32), mag.float())
            log_m = torch.log(m.clamp_min(self.eps))
            mean = mel_mean.to(device=mag.device, dtype=torch.float32).view(1, -1, 1)
            std = mel_std.to(device=mag.device, dtype=torch.float32).view(1, -1, 1)
            return (log_m - mean) / std

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        mag_long = self._stft_mag(wav, self.n_fft, self.win_length, self.window)
        m_long = self._mag_to_norm_mel(mag_long, self.mel_fb, self.mel_mean, self.mel_std)
        if not self.multi_res:
            return m_long
        mag_short = self._stft_mag(wav, self.short_n_fft, self.short_win_length, self.short_window)
        m_short = self._mag_to_norm_mel(
            mag_short, self.short_mel_fb, self.short_mel_mean, self.short_mel_std
        )
        return torch.stack((m_long, m_short), dim=1)


class RMSNorm(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-6, affine: bool = True):
        super().__init__()
        self.channels = int(channels)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.channels)) if affine else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight
        if w is not None and w.dtype != x.dtype and not torch.is_autocast_enabled(x.device.type):
            w = w.to(x.dtype)
        y = F.rms_norm(x, (self.channels,), w, self.eps)
        return y.to(x.dtype) if y.dtype != x.dtype else y


class RoPECache(nn.Module):
    def __init__(self, head_dim: int, max_len: int = 4096, base: float = 10000.0):
        super().__init__()
        self.head_dim = int(head_dim)
        self.base = float(base)
        cos, sin = self._build(max_len, device=torch.device("cpu"))
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def _build(self, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        half = self.head_dim // 2
        inv_freq = torch.exp(
            -math.log(self.base) * torch.arange(half, device=device, dtype=torch.float32) / max(1, half)
        )
        pos = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = pos[:, None] * inv_freq[None, :]
        return freqs.cos()[None, None, :, :], freqs.sin()[None, None, :, :]

    def get(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        if seq_len > self.cos.shape[2]:
            new_len = max(seq_len, self.cos.shape[2] * 2)
            cos, sin = self._build(new_len, device=device)
            self.cos = cos
            self.sin = sin
        return (
            self.cos[:, :, :seq_len, :].to(device=device, dtype=dtype),
            self.sin[:, :, :seq_len, :].to(device=device, dtype=dtype),
        )


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x_e = x[..., 0::2]
    x_o = x[..., 1::2]
    out_e = x_e * cos - x_o * sin
    out_o = x_e * sin + x_o * cos
    return torch.stack((out_e, out_o), dim=-1).flatten(-2)


class SwiGLUConvBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        expansion: float = 2.0,
        kernel_size: int = 7,
        dropout: float = 0.0,
        causal: bool = False,
        layerscale_init: float = 0.1,
    ):
        super().__init__()
        self.causal = bool(causal)
        self.kernel_size = int(kernel_size)
        inner = max(64, int(round(dim * float(expansion) / 64.0)) * 64)
        self.norm = RMSNorm(dim, affine=True)
        pad = 0 if self.causal else self.kernel_size // 2
        self.dwconv = nn.Conv1d(dim, dim, self.kernel_size, padding=pad, groups=dim)
        self.w12 = nn.Linear(dim, inner * 2)
        self.w3 = nn.Linear(inner, dim)
        self.gamma = nn.Parameter(torch.full((dim,), float(layerscale_init)))
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        y = self.norm(x)
        if mask is not None:
            y = y * mask
        yt = y.transpose(1, 2)
        if self.causal and self.kernel_size > 1:
            yt = F.pad(yt, (self.kernel_size - 1, 0))
        y = self.dwconv(yt).transpose(1, 2)
        a, b = self.w12(y).chunk(2, dim=-1)
        y = self.w3(F.silu(a) * b)
        out = x + self.gamma.to(y.dtype) * y
        return out * mask if mask is not None else out


class QKNormRoPEAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int = 6,
        dropout: float = 0.0,
        causal: bool = False,
        chunk_frames: int = 0,
        layerscale_init: float = 0.1,
    ):
        super().__init__()
        self.dim = int(dim)
        self.heads = int(heads)
        self.head_dim = self.dim // self.heads
        self.causal = bool(causal)
        self.chunk_frames = int(chunk_frames)
        self.norm = RMSNorm(self.dim, affine=True)
        self.qkv = nn.Linear(self.dim, self.dim * 3, bias=False)
        self.q_norm = RMSNorm(self.head_dim, affine=True)
        self.k_norm = RMSNorm(self.head_dim, affine=True)
        self.proj = nn.Linear(self.dim, self.dim)
        self.gamma = nn.Parameter(torch.full((self.dim,), float(layerscale_init)))
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, t, c = x.shape
        y = self.norm(x)
        q, k, v = self.qkv(y).view(b, t, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        q = _apply_rope(self.q_norm(q), rope_cos, rope_sin)
        k = _apply_rope(self.k_norm(k), rope_cos, rope_sin)

        if attn_mask is None and self.causal and self.chunk_frames == 0:
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)

        proj_out = self.proj(attn.transpose(1, 2).reshape(b, t, c))
        out = x + self.gamma.to(proj_out.dtype) * proj_out
        return out * mask if mask is not None else out


class ConformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int = 6,
        expansion: float = 2.5,
        kernel_size: int = 15,
        dropout: float = 0.05,
        causal: bool = False,
        chunk_frames: int = 0,
        layerscale_init: float = 0.1,
    ):
        super().__init__()
        self.attn = QKNormRoPEAttention(
            dim,
            heads=heads,
            dropout=dropout,
            causal=causal,
            chunk_frames=chunk_frames,
            layerscale_init=layerscale_init,
        )
        self.conv_ffn = SwiGLUConvBlock(
            dim,
            expansion=expansion,
            kernel_size=kernel_size,
            dropout=dropout,
            causal=causal,
            layerscale_init=layerscale_init,
        )

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = self.attn(x, rope_cos, rope_sin, attn_mask=attn_mask, mask=mask)
        x = self.conv_ffn(x, mask)
        return x


class MelStem2D(nn.Module):
    def __init__(
        self,
        in_channels: int,
        n_mels: int,
        stem_channels: int,
        dim: int,
        causal: bool = False,
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.causal = bool(causal)
        pad_t = 0 if self.causal else 1
        c1 = max(16, stem_channels // 2)
        self.conv1 = nn.Conv2d(self.in_channels, c1, kernel_size=(3, 3), stride=(2, 1), padding=(1, pad_t))
        self.conv2 = nn.Conv2d(c1, stem_channels, kernel_size=(3, 3), stride=(2, 1), padding=(1, pad_t))
        self.conv3 = nn.Conv2d(stem_channels, stem_channels, kernel_size=(3, 3), stride=(2, 1), padding=(1, pad_t))
        freq_out = math.ceil(math.ceil(math.ceil(n_mels / 2) / 2) / 2)
        self.proj = nn.Linear(stem_channels * freq_out, dim)
        self.norm = RMSNorm(dim, affine=True)

    def forward(self, mel: torch.Tensor, frame_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = mel.unsqueeze(1) if mel.dim() == 3 else mel
        fm4 = frame_mask.transpose(1, 2).unsqueeze(1).to(x.dtype) if frame_mask is not None else None
        if fm4 is not None:
            x = x * fm4
        if self.causal:
            x = F.pad(x, (2, 0, 0, 0))
        x = F.silu(self.conv1(x))
        if fm4 is not None:
            x = x * fm4
        if self.causal:
            x = F.pad(x, (2, 0, 0, 0))
        x = F.silu(self.conv2(x))
        if fm4 is not None:
            x = x * fm4
        if self.causal:
            x = F.pad(x, (2, 0, 0, 0))
        x = F.silu(self.conv3(x))
        if fm4 is not None:
            x = x * fm4
        b, c, f, t = x.shape
        x = x.permute(0, 3, 1, 2).reshape(b, t, c * f)
        return self.norm(self.proj(x))


class AdaptiveSkipGate(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        mid = max(64, dim // 4)
        self.net = nn.Sequential(
            nn.Linear(dim * 2, mid),
            nn.SiLU(),
            nn.Linear(mid, dim),
        )

    def forward(self, h_up: torch.Tensor, h_skip: torch.Tensor) -> torch.Tensor:
        gate = torch.sigmoid(self.net(torch.cat((h_up, h_skip), dim=-1)))
        return h_up + gate * h_skip


class KotoVec(nn.Module):
    """Inference-ready KotoVec 100 Hz Hourglass-Conformer content encoder."""

    is_kotovec = True

    def __init__(self, cfg: Optional[KotoVecConfig] = None):
        super().__init__()
        self.cfg = cfg or KotoVecConfig()
        c = self.cfg

        self.mel = GlobalLogMel(
            sample_rate=c.sample_rate,
            n_fft=c.n_fft,
            win_length=c.win_length,
            hop_length=c.hop_length,
            n_mels=c.n_mels,
            fmin=c.mel_fmin,
            fmax=c.mel_fmax,
            multi_res=c.multi_res_mel,
            short_n_fft=c.short_n_fft,
            short_win_length=c.short_win_length,
        )
        self.stem = MelStem2D(
            self.mel.out_channels, c.n_mels, c.stem_channels, c.dim, causal=c.causal
        )
        self.entry_block = SwiGLUConvBlock(
            c.dim,
            expansion=c.local_ffn_expansion,
            kernel_size=c.local_kernel_size,
            dropout=c.dropout,
            causal=c.causal,
            layerscale_init=c.layerscale_init,
        )
        self.down_proj = nn.Linear(c.dim * 2, c.dim)
        self.down_norm = RMSNorm(c.dim, affine=True)
        self.rope_cache = RoPECache(c.dim // c.heads, max_len=4096)

        ks_list = list(c.core_kernel_sizes) if c.core_kernel_sizes else [c.core_kernel_size] * c.core_layers
        if len(ks_list) < c.core_layers:
            ks_list = ks_list + [ks_list[-1]] * (c.core_layers - len(ks_list))
        self.core_blocks = nn.ModuleList(
            [
                ConformerBlock(
                    c.dim,
                    heads=c.heads,
                    expansion=c.ffn_expansion,
                    kernel_size=int(ks_list[i]),
                    dropout=c.dropout,
                    causal=c.causal,
                    chunk_frames=c.chunk_frames_50hz,
                    layerscale_init=c.layerscale_init,
                )
                for i in range(c.core_layers)
            ]
        )
        self.up_proj = nn.Linear(c.dim, c.dim)
        self.up_norm = RMSNorm(c.dim, affine=True)
        self.skip_gate = AdaptiveSkipGate(c.dim)
        self.exit_block = SwiGLUConvBlock(
            c.dim,
            expansion=c.local_ffn_expansion,
            kernel_size=c.local_kernel_size,
            dropout=c.dropout,
            causal=c.causal,
            layerscale_init=c.layerscale_init,
        )
        self.out_proj = nn.Linear(c.dim, c.out_dim)
        self.out_norm = RMSNorm(c.out_dim, affine=True)

    def _build_core_attn_mask(
        self, seq_len: int, fm50: Optional[torch.Tensor], device: torch.device
    ) -> Optional[torch.Tensor]:
        c = self.cfg
        causal_or_chunk = None
        if c.causal:
            idx = torch.arange(seq_len, device=device)
            causal_or_chunk = idx[None, :] <= idx[:, None]
            if c.chunk_frames_50hz > 0:
                causal_or_chunk = causal_or_chunk & ((idx[:, None] - idx[None, :]) < c.chunk_frames_50hz)
        elif c.chunk_frames_50hz > 0:
            idx = torch.arange(seq_len, device=device)
            chunk_id = idx // c.chunk_frames_50hz
            causal_or_chunk = (chunk_id[:, None] - chunk_id[None, :]).abs() <= 1

        if fm50 is None:
            return None if causal_or_chunk is None else causal_or_chunk[None, None, :, :]

        valid = fm50.squeeze(-1) > 0.5
        safe_valid = valid.clone()
        safe_valid[:, 0] = safe_valid[:, 0] | (~valid.any(dim=-1))
        if causal_or_chunk is None:
            return safe_valid[:, None, None, :]
        return safe_valid[:, None, None, :] & causal_or_chunk[None, None, :, :]

    def extract_from_mel(
        self,
        mel_norm: torch.Tensor,
        frame_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b = mel_norm.shape[0]
        frames = mel_norm.shape[-1]
        trunk_dtype = self.stem.conv1.weight.dtype
        if mel_norm.dtype != trunk_dtype and not torch.is_autocast_enabled(mel_norm.device.type):
            mel_norm = mel_norm.to(trunk_dtype)
        fm = frame_mask.to(trunk_dtype) if frame_mask is not None else None
        h = self.stem(mel_norm, frame_mask=fm)
        if fm is not None:
            h = h * fm

        h = self.entry_block(h, fm)
        h_skip = h

        pad_t = frames & 1
        if pad_t:
            h_pad = F.pad(h, (0, 0, 0, 1))
            fm_pad = F.pad(fm, (0, 0, 0, 1)) if fm is not None else None
        else:
            h_pad = h
            fm_pad = fm
        t_half = h_pad.shape[1] // 2
        h50 = self.down_norm(self.down_proj(h_pad.view(b, t_half, self.cfg.dim * 2)))
        fm50 = fm_pad.view(b, t_half, 2, 1).amax(dim=2) if fm_pad is not None else None
        if fm50 is not None:
            h50 = h50 * fm50

        rope_cos, rope_sin = self.rope_cache.get(t_half, h50.device, h50.dtype)
        attn_mask = self._build_core_attn_mask(t_half, fm50, h50.device)
        for blk in self.core_blocks:
            h50 = blk(h50, rope_cos, rope_sin, attn_mask=attn_mask, mask=fm50)

        h50_next = torch.cat((h50[:, 1:, :], h50[:, -1:, :]), dim=1)
        if fm50 is not None:
            fm50_next = torch.cat((fm50[:, 1:, :], torch.zeros_like(fm50[:, -1:, :])), dim=1)
            h50_next = torch.where(fm50_next > 0.5, h50_next, h50)
        h50_mid = 0.5 * (h50 + h50_next)
        h_up_raw = torch.stack((h50, h50_mid), dim=2).reshape(b, t_half * 2, self.cfg.dim)[:, :frames, :]
        h_up = self.up_norm(self.up_proj(h_up_raw))
        h = self.skip_gate(h_up, h_skip)
        if fm is not None:
            h = h * fm

        h = self.exit_block(h, fm)

        with torch.autocast(h.device.type, enabled=False):
            hf = h.float()
            w_out = self.out_proj.weight.float()
            b_out = self.out_proj.bias.float() if self.out_proj.bias is not None else None
            z_lin = F.linear(hf, w_out, b_out)
            w_n = self.out_norm.weight.float() if self.out_norm.weight is not None else None
            z = F.rms_norm(z_lin, (self.out_norm.channels,), w_n, self.out_norm.eps)
        if frame_mask is not None:
            z = z * frame_mask.float()
        return z

    def forward(
        self,
        wav_16k: torch.Tensor,
        frame_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        mel_norm = self.mel(wav_16k)
        return self.extract_from_mel(mel_norm, frame_mask=frame_mask)

    def extract_varlen(self, sources: list[torch.Tensor]) -> list[torch.Tensor]:
        """Exact-parity single-pass batched extraction for variable-length 1D 16 kHz clips."""
        if not sources:
            return []
        if len(sources) == 1:
            return [self.forward(sources[0].unsqueeze(0)).squeeze(0)]

        hop = self.cfg.hop_length
        frame_lens = [int(t.shape[0]) // hop for t in sources]
        if all(t.shape[0] == sources[0].shape[0] for t in sources):
            out = self.forward(torch.stack(sources, dim=0))
            return [out[i] for i in range(out.shape[0])]

        max_n = max(int(t.shape[0]) for t in sources)
        max_f = max_n // hop
        device = sources[0].device
        padded = torch.zeros((len(sources), max_n), device=device, dtype=torch.float32)
        mask = torch.zeros((len(sources), max_f, 1), device=device, dtype=torch.float32)
        for i, (wav, nf) in enumerate(zip(sources, frame_lens)):
            padded[i, : wav.shape[0]] = wav.float()
            mask[i, :nf, 0] = 1.0
        out = self.forward(padded, frame_mask=mask)
        return [out[i, :nf] for i, nf in enumerate(frame_lens)]


def load_kotovec_checkpoint(path: str | Path, device: str = "cpu") -> KotoVec:
    """Load a standalone KotoVec inference checkpoint (.pth)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt.get("kind") != "kotovec":
        raise ValueError(f"{path} is not a KotoVec checkpoint (kind={ckpt.get('kind')!r}).")
    mcfg = dict(ckpt["model_config"])
    if "core_kernel_sizes" in mcfg and isinstance(mcfg["core_kernel_sizes"], list):
        mcfg["core_kernel_sizes"] = tuple(int(x) for x in mcfg["core_kernel_sizes"])
    valid_fields = {f.name for f in dataclasses.fields(KotoVecConfig)}
    filtered = {k: v for k, v in mcfg.items() if k in valid_fields}
    cfg = KotoVecConfig(**filtered)
    model = KotoVec(cfg)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    return model.to(device).eval()
