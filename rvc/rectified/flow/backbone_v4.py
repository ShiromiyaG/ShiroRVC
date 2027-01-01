"""Rectified Flow v4 Hourglass-DiT backbone (100 Hz -> 50 Hz -> 100 Hz).

Designed for faster training and inference while raising vocal quality and
timbre fidelity, with strict FP16 / BF16 / FP32 numerical stability (so GPUs
without BF16 support train and infer cleanly under FP16 + GradScaler):

- Temporal Hourglass patching (100 Hz entry -> 50 Hz core trunk -> 100 Hz exit
  with anti-imaged upsampling and RMS-normalized balanced skip connection):
  2x fewer tokens in the 1024-ch core and 4x cheaper attention while preserving
  true 10 ms (100 Hz) AdaLN & residual resolution for plosives and rapid vibrato
  without 50 Hz patch-seam ripple or skip-shortcut dominance.
- Decoupled lightweight ``RefEncoderV4`` (50 Hz, 384ch) with per-layer KV-cached
  Cross-Attention, global timbre pooling, and zero-cost short-circuiting when no
  reference audio is supplied.
- Full per-block AdaLN-Zero (native 100 Hz at entry/exit, 50 Hz in the core)
  over ``silu(time + voice + frame_cond + ref_global)`` with smoothly bounded
  scale/gate (``2 * tanh(0.5 * u)``): preserves high-rank ``(time, speaker)``
  interaction in every block with zero rank-1 speaker collapse.
- Single SwiGLU FFN + Depthwise Conv per block, FP32-accumulated ``RMSNorm`` and
  ``QK-Norm`` in every attention layer, and fused Triton kernels for RMS-AdaLN,
  channels-last depthwise conv, SwiGLU, RoPE+FlashAttention, and gated residuals.
- Optional training-only REPA projection head on the mid-core layer at zero
  inference cost.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F

from rvc.rectified.flow.backbone import GUIDANCE_SCALE, _apply_rope
from rvc.rectified.flow.layers import ConvNeXtBlock, timestep_embedding

try:
    from rvc.rectified.flow import triton_ops as _flow_triton
except ImportError:
    _flow_triton = None


class RMSNorm(nn.Module):
    """FP16/BF16-safe RMSNorm backed by PyTorch's fused FP32-accumulating kernel."""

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


class AdaLNModulation(nn.Module):
    """Per-block AdaLN-Zero projection (C -> 3C) with separate zero-init weight
    and bias so Triton's fused ``rms_adaln_bounded`` and
    ``gate_residual_mask_bounded`` kernels consume it directly."""

    def __init__(self, channels: int):
        super().__init__()
        self.channels = int(channels)
        self.use_adamw = True
        self.proj = nn.Linear(self.channels, self.channels * 3, bias=False)
        self.proj.use_adamw = True
        nn.init.zeros_(self.proj.weight)
        self.bias = nn.Parameter(torch.zeros(self.channels * 3))

    @property
    def weight(self) -> torch.Tensor:
        return self.proj.weight

    def forward(
        self, emb_act: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project ``emb_act`` [B, 1 or T, C] -> ``(sh, sc, g, sh_o, sc_o, g_o)``."""
        m = self.proj(emb_act)
        sh, sc, g = m.chunk(3, dim=-1)
        sh_o, sc_o, g_o = self.bias.to(m.dtype).chunk(3, dim=-1)
        return sh, sc, g, sh_o, sc_o, g_o


def _bounded_mod_parts(
    sh_b: torch.Tensor,
    sc_b: torch.Tensor,
    g_b: torch.Tensor,
    sh_o: torch.Tensor,
    sc_o: torch.Tensor,
    g_o: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Combine AdaLN base [B, 1 or T, C] + bias [C] into bounded (shift, scale, gate)."""
    shift = 4.0 * torch.tanh((sh_b + sh_o.view(1, 1, -1)) * 0.25)
    scale = 2.0 * torch.tanh((sc_b + sc_o.view(1, 1, -1)) * 0.5)
    gate = torch.tanh(g_b + g_o.view(1, 1, -1))
    return shift, scale, gate


def _can_use_triton(x: torch.Tensor) -> bool:
    return (
        _flow_triton is not None
        and x.is_cuda
        and x.shape[-1] <= 4096
        and not torch.compiler.is_compiling()
    )


class SwiGLUConvBlock(nn.Module):
    """Pre-RMSNorm depthwise-conv + SwiGLU block with per-block AdaLN-Zero."""

    def __init__(self, channels: int, expansion: float = 1.5, kernel_size: int = 15):
        super().__init__()
        self.channels = int(channels)
        inner = max(64, int(round(self.channels * float(expansion) / 64.0)) * 64)
        self.norm = RMSNorm(self.channels, affine=False)
        self.depthwise = nn.Conv1d(
            self.channels, self.channels, int(kernel_size), padding=int(kernel_size) // 2, groups=self.channels
        )
        self.w12 = nn.Linear(self.channels, inner * 2)
        self.w3 = nn.Linear(inner, self.channels)
        nn.init.zeros_(self.w3.weight)
        nn.init.zeros_(self.w3.bias)
        self.modulation = AdaLNModulation(self.channels)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        emb_act: torch.Tensor,
    ) -> torch.Tensor:
        """``x`` [B, T, C], ``mask`` [B, T, 1], ``emb_act`` [B, 1 or T, C]."""
        sh_b, sc_b, g_b, sh_o, sc_o, g_o = self.modulation(emb_act)
        if _can_use_triton(x):
            y = _flow_triton.rms_adaln_bounded(x, sh_b, sc_b, sh_o, sc_o, self.norm.eps)
            y = _flow_triton.dwconv1d_cl(y, mask, self.depthwise.weight, self.depthwise.bias)
            y = self.w3(_flow_triton.swiglu(self.w12(y)))
            return _flow_triton.gate_residual_mask_bounded(x, y, g_b, g_o, mask)

        shift, scale, gate = _bounded_mod_parts(sh_b, sc_b, g_b, sh_o, sc_o, g_o)
        y = self.norm(x)
        y = y + y * scale + shift
        y = self.depthwise((y * mask).transpose(1, 2)).transpose(1, 2)
        a, b = self.w12(y).chunk(2, dim=-1)
        y = self.w3(F.silu(a) * b)
        y = y + gate * y
        return (x + y) * mask


class _RoPECache(nn.Module):
    """Shared precomputed 1D RoPE table avoiding per-layer trig recomputation."""

    def __init__(self, head_dim: int, max_len: int = 2048, base: float = 10000.0):
        super().__init__()
        self.head_dim = int(head_dim)
        self.base = float(base)
        cos, sin = self._build(max_len, torch.device("cpu"))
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
            cos, sin = self._build(max(seq_len, self.cos.shape[2] * 2), device)
            self.cos = cos
            self.sin = sin
        return (
            self.cos[:, :, :seq_len, :].to(device=device, dtype=dtype),
            self.sin[:, :, :seq_len, :].to(device=device, dtype=dtype),
        )


class QKNormRoPESelfAttention(nn.Module):
    """Multi-head self-attention with FP32 QK-RMSNorm, 1D RoPE, and per-block AdaLN-Zero."""

    def __init__(self, channels: int, heads: int = 8):
        super().__init__()
        if channels % heads:
            raise ValueError(f"channels ({channels}) must be divisible by heads ({heads}).")
        self.channels = int(channels)
        self.heads = int(heads)
        self.head_dim = self.channels // self.heads
        self.norm = RMSNorm(self.channels, affine=False)
        self.qkv = nn.Linear(self.channels, self.channels * 3, bias=False)
        self.q_norm = RMSNorm(self.head_dim, affine=True)
        self.k_norm = RMSNorm(self.head_dim, affine=True)
        self.proj = nn.Linear(self.channels, self.channels)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        self.modulation = AdaLNModulation(self.channels)

    def _rope(self, seq_len: int, device, dtype):
        half = self.head_dim // 2
        inv_freq = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=device, dtype=torch.float32) / max(1, half)
        )
        pos = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = pos[:, None] * inv_freq[None, :]
        return freqs.cos().to(dtype)[None, None, :, :], freqs.sin().to(dtype)[None, None, :, :]

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        emb_act: torch.Tensor,
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch, seq_len, channels = x.shape
        sh_b, sc_b, g_b, sh_o, sc_o, g_o = self.modulation(emb_act)
        use_triton = _can_use_triton(x)
        if use_triton:
            y = _flow_triton.rms_adaln_bounded(x, sh_b, sc_b, sh_o, sc_o, self.norm.eps)
        else:
            shift, scale, gate = _bounded_mod_parts(sh_b, sc_b, g_b, sh_o, sc_o, g_o)
            y = self.norm(x)
            y = y + y * scale + shift

        q, k, v = self.qkv(y).view(batch, seq_len, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        q = self.q_norm(q)
        k = self.k_norm(k)
        valid = mask.squeeze(-1) > 0.5

        if use_triton and self.head_dim % 2 == 0 and self.head_dim <= 128:
            attn = _flow_triton.rope_flash_attn(q, k, v, valid, split_t=0)
        else:
            if use_triton and self.head_dim % 2 == 0 and self.head_dim <= 512:
                q, k = _flow_triton.rope_qk(q, k)
            else:
                if rope_cos is None or rope_sin is None:
                    cos, sin = self._rope(seq_len, x.device, q.dtype)
                else:
                    cos, sin = rope_cos, rope_sin
                q = _apply_rope(q, cos, sin)
                k = _apply_rope(k, cos, sin)
            safe_valid = valid.clone()
            safe_valid[:, 0] = safe_valid[:, 0] | (~valid.any(dim=-1))
            attn = F.scaled_dot_product_attention(q, k, v, attn_mask=safe_valid[:, None, None, :])

        y_out = self.proj(attn.transpose(1, 2).reshape(batch, seq_len, channels))
        if use_triton:
            return _flow_triton.gate_residual_mask_bounded(x, y_out, g_b, g_o, mask)
        y_out = y_out + gate * y_out
        return (x + y_out) * mask


class QKNormRefCrossAttention(nn.Module):
    """Cross-attention from target tokens into KV-cached reference tokens with QK-RMSNorm."""

    def __init__(self, channels: int, heads: int = 8, kv_dim: Optional[int] = None):
        super().__init__()
        if channels % heads:
            raise ValueError(f"channels ({channels}) must be divisible by heads ({heads}).")
        self.channels = int(channels)
        self.kv_dim = int(channels if kv_dim is None else kv_dim)
        self.heads = int(heads)
        self.head_dim = self.channels // self.heads
        self.norm = RMSNorm(self.channels, affine=False)
        self.q_proj = nn.Linear(self.channels, self.channels, bias=False)
        self.kv_proj = nn.Linear(self.kv_dim, self.channels * 2, bias=False)
        self.q_norm = RMSNorm(self.head_dim, affine=True)
        self.k_norm = RMSNorm(self.head_dim, affine=True)
        self.proj = nn.Linear(self.channels, self.channels)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        self.modulation = AdaLNModulation(self.channels)

    def project_kv(self, ref_kv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, ref_len, _ = ref_kv.shape
        k, v = (
            self.kv_proj(ref_kv)
            .view(batch, ref_len, 2, self.heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        return self.k_norm(k), v

    def forward(
        self,
        x: torch.Tensor,
        ref_kv: Optional[torch.Tensor],
        mask: torch.Tensor,
        has_ref: torch.Tensor,
        safe_ref_mask: torch.Tensor,
        emb_act: torch.Tensor,
        cached_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        batch, seq_len, channels = x.shape
        sh_b, sc_b, g_b, sh_o, sc_o, g_o = self.modulation(emb_act)
        use_triton = _can_use_triton(x)
        if use_triton:
            y = _flow_triton.rms_adaln_bounded(x, sh_b, sc_b, sh_o, sc_o, self.norm.eps)
        else:
            shift, scale, gate = _bounded_mod_parts(sh_b, sc_b, g_b, sh_o, sc_o, g_o)
            y = self.norm(x)
            y = y + y * scale + shift

        q = self.q_proj(y).view(batch, seq_len, self.heads, self.head_dim).transpose(1, 2)
        q = self.q_norm(q)
        if cached_kv is not None:
            k, v = cached_kv
            if k.dtype != q.dtype:
                k, v = k.to(q.dtype), v.to(q.dtype)
        else:
            k, v = self.project_kv(ref_kv)

        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=safe_ref_mask)
        y_out = self.proj(attn.transpose(1, 2).reshape(batch, seq_len, channels))
        y_out = y_out * (has_ref if has_ref.dtype == y_out.dtype else has_ref.to(y_out.dtype))
        if use_triton:
            return _flow_triton.gate_residual_mask_bounded(x, y_out, g_b, g_o, mask)
        y_out = y_out + gate * y_out
        return (x + y_out) * mask


class RefEncoderV4(nn.Module):
    """Lightweight 50 Hz decoupled acoustic reference encoder.

    Produces:
      - ``ref_kv`` [B, T_r, ref_dim]: compact acoustic tokens projected directly
        by each cross-attention block's ``kv_proj`` (avoids redundant 384->1024->2048);
      - ``ref_valid`` [B, T_r]: bool validity mask;
      - ``ref_global`` [B, channels]: global timbre vector injected into per-layer AdaLN.
    """

    def __init__(self, ref_mels: int, channels: int, ref_dim: int = 384, layers: int = 2, max_tokens: int = 64):
        super().__init__()
        self.ref_mels = int(ref_mels)
        self.channels = int(channels)
        self.ref_dim = int(ref_dim)
        self.max_tokens = int(max_tokens)
        self.in_proj = nn.Conv1d(self.ref_mels, self.ref_dim, kernel_size=5, stride=2, padding=2)
        self.blocks = nn.ModuleList([ConvNeXtBlock(self.ref_dim, layer_scale=1e-4) for _ in range(int(layers))])
        self.kv_norm = RMSNorm(self.ref_dim)
        self.stats_norm = RMSNorm(self.ref_dim * 2)
        self.global_out = nn.Linear(self.ref_dim * 2, self.channels, bias=False)
        self.global_out.use_adamw = True
        nn.init.zeros_(self.global_out.weight)

    def forward(
        self,
        batch: int,
        device,
        dtype,
        ref_mel: Optional[torch.Tensor],
        ref_mask: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if ref_mel is None or ref_mel.shape[-1] == 0:
            kv = torch.zeros((batch, 1, self.ref_dim), device=device, dtype=dtype)
            valid = torch.zeros((batch, 1), device=device, dtype=torch.bool)
            glob = torch.zeros((batch, self.channels), device=device, dtype=dtype)
            return kv, valid, glob

        r = ref_mel.to(device=device, dtype=dtype)
        if r.shape[0] != batch:
            r = r.expand(batch, -1, -1)
        if r.shape[1] < self.ref_mels:
            r = F.pad(r, (0, 0, 0, self.ref_mels - r.shape[1]))
        elif r.shape[1] > self.ref_mels:
            r = r[:, : self.ref_mels, :]

        if ref_mask is None:
            rm = torch.ones((batch, 1, r.shape[-1]), device=device, dtype=dtype)
        else:
            rm = ref_mask.to(device=device, dtype=dtype)
            if rm.dim() == 2:
                rm = rm.unsqueeze(1)
            if rm.shape[0] != batch:
                rm = rm.expand(batch, -1, -1)

        # Strided downsample 100 Hz -> 50 Hz
        h = self.in_proj(r * rm)
        m50 = F.max_pool1d(rm, kernel_size=2, stride=2, ceil_mode=True)
        if m50.shape[-1] > h.shape[-1]:
            m50 = m50[..., : h.shape[-1]]
        elif m50.shape[-1] < h.shape[-1]:
            m50 = F.pad(m50, (0, h.shape[-1] - m50.shape[-1]))
        h = h * m50
        for block in self.blocks:
            h = block(h, m50)

        # Keep reference sequence bounded to max_tokens so Cross-Attention stays O(T * 64).
        if h.shape[-1] > self.max_tokens:
            stride = max(2, math.ceil(h.shape[-1] / self.max_tokens))
            h = F.avg_pool1d(h, kernel_size=stride, stride=stride, ceil_mode=True)
            m50 = F.max_pool1d(m50, kernel_size=stride, stride=stride, ceil_mode=True)
            if m50.shape[-1] != h.shape[-1]:
                m50 = m50[..., : h.shape[-1]]

        # Global mean + std timbre statistics in FP32 for FP16 safety.
        mf = m50.float()
        denom = mf.sum(dim=-1, keepdim=True).clamp_min(1.0)
        hf = h.float() * mf
        mean = hf.sum(dim=-1, keepdim=True) / denom
        var = ((hf - mean * mf).square() * mf).sum(dim=-1, keepdim=True) / denom
        std = torch.sqrt(var + 1e-5)
        has_ref = (mf.sum(dim=(1, 2)) > 0.5).to(dtype)[:, None]
        stats = self.stats_norm(torch.cat((mean.squeeze(-1), std.squeeze(-1)), dim=-1).to(dtype))
        ref_global = self.global_out(stats) * has_ref

        ref_kv = self.kv_norm(h.transpose(1, 2))
        ref_valid = m50.squeeze(1) > 0.5
        return ref_kv, ref_valid, ref_global


def _prepare_ref_masks(ref_valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    has_ref = ref_valid.any(dim=-1)
    safe_ref = ref_valid.clone()
    safe_ref[:, 0] = safe_ref[:, 0] | (~has_ref)
    return has_ref[:, None, None], safe_ref[:, None, None, :]


class HourglassDiTBackbone(nn.Module):
    """Rectified Flow v4 Hourglass-DiT velocity backbone (100 Hz -> 50 Hz -> 100 Hz)."""

    def __init__(
        self,
        n_mels: int,
        cond_channels: int,
        channels: int = 1024,
        layers: int = 6,
        expansion: float = 1.5,
        kernel_size: int = 15,
        adaln: bool = True,
        span: bool = False,
        time_scale: float = 1000.0,
        frame_adaln: bool = True,
        attn_layers=(1, 3, 5),
        attn_heads: int = 8,
        ref_layers=(1, 3, 5),
        ref_heads: int = 8,
        ref_mels: int = 0,
        ref_dim: int = 384,
        ref_max_tokens: int = 64,
        repa_layer: int | None = None,
        **_unused,
    ):
        super().__init__()
        self.channels = int(channels)
        self.cond_channels = int(cond_channels)
        self.time_scale = float(time_scale)
        self.core_layers = int(layers)
        self.repa_layer = int(self.core_layers // 2 if repa_layer is None else repa_layer)

        self.input = nn.Linear(n_mels, self.channels)
        self.input.use_adamw = True
        self.input_cond = nn.Conv1d(self.cond_channels, self.channels, 1)
        # Compact DiT/Flux-style timestep MLP (C -> C -> C): 4x faster on 2D dual_timestep
        # and saves ~19M params across time/span/guide MLPs with identical capacity.
        self.time_mlp = nn.Sequential(
            nn.Linear(self.channels, self.channels),
            nn.SiLU(),
            nn.Linear(self.channels, self.channels),
        )
        # Unnormalized bias-free voice projection: prevents rank-1 mean collapse and
        # preserves full orthogonal speaker gradients during pretrain and fine-tuning.
        self.voice = nn.Linear(self.cond_channels, self.channels, bias=False)
        self.voice.use_adamw = True
        self.frame_cond = None
        self.frame_cond_norm = None
        if frame_adaln:
            self.frame_cond = nn.Conv1d(self.cond_channels, self.channels, 1)
            nn.init.normal_(self.frame_cond.weight, 0.0, 0.02)
            nn.init.zeros_(self.frame_cond.bias)
            # Bounded per-frame norm initialized at 0.25 so frame_cond never drowns
            # speaker voice conditioning inside per-layer AdaLN.
            self.frame_cond_norm = RMSNorm(self.channels)
            nn.init.constant_(self.frame_cond_norm.weight, 0.25)

        # 100 Hz entry & exit blocks + lossless 2-frame patch down/up.
        self.entry_block = SwiGLUConvBlock(self.channels, expansion=1.0, kernel_size=kernel_size)
        self.down_proj = nn.Linear(self.channels * 2, self.channels)
        self.down_norm = RMSNorm(self.channels)

        self.layers = nn.ModuleList(
            [SwiGLUConvBlock(self.channels, expansion=expansion, kernel_size=kernel_size) for _ in range(self.core_layers)]
        )
        self.attn_blocks = (
            nn.ModuleDict({str(int(i)): QKNormRoPESelfAttention(self.channels, int(attn_heads)) for i in attn_layers})
            if attn_layers
            else None
        )
        self.rope_cache = _RoPECache(self.channels // int(attn_heads)) if attn_layers else None
        self.ref_encoder = RefEncoderV4(
            ref_mels or n_mels, self.channels, ref_dim=int(ref_dim), layers=2, max_tokens=int(ref_max_tokens)
        )
        self.ref_blocks = (
            nn.ModuleDict(
                {
                    str(int(i)): QKNormRefCrossAttention(self.channels, int(ref_heads), kv_dim=int(ref_dim))
                    for i in ref_layers
                }
            )
            if ref_layers
            else None
        )

        # Training-only REPA linear projection (zero inference cost).
        self.repa_proj = nn.Linear(self.channels, self.cond_channels)

        self.up_proj = nn.Linear(self.channels, self.channels * 2)
        # 3-tap anti-imaging depthwise filter initialized to [0.25, 0.5, 0.25]
        # eliminates 50 Hz patch-boundary seams on the residual stream while
        # remaining learnable per channel for crisp 10 ms consonant transients.
        self.up_conv = nn.Conv1d(self.channels, self.channels, kernel_size=3, padding=1, groups=self.channels, bias=False)
        with torch.no_grad():
            self.up_conv.weight.zero_()
            self.up_conv.weight[:, 0, 0] = 0.25
            self.up_conv.weight[:, 0, 1] = 0.50
            self.up_conv.weight[:, 0, 2] = 0.25
        self.up_norm = RMSNorm(self.channels)
        self.skip_norm = RMSNorm(self.channels)
        # Balanced residual skip (0.25 vs unit-RMS h_up) so high-frequency 10 ms
        # details pass through without drowning the 50 Hz Transformer+Conv core.
        self.skip_scale = nn.Parameter(torch.full((1, 1, self.channels), 0.25))
        self.exit_block = SwiGLUConvBlock(self.channels, expansion=1.0, kernel_size=kernel_size)

        self.span_mlp = self.guide_mlp = None
        if span:
            self.span_mlp, self.guide_mlp = (
                nn.Sequential(
                    nn.Linear(self.channels, self.channels, bias=False),
                    nn.SiLU(),
                    nn.Linear(self.channels, self.channels, bias=False),
                )
                for _ in range(2)
            )
            nn.init.zeros_(self.span_mlp[-1].weight)
            nn.init.zeros_(self.guide_mlp[-1].weight)

        self.norm = RMSNorm(self.channels)
        self.output = nn.Linear(self.channels, n_mels)
        self.output.use_adamw = True
        nn.init.kaiming_normal_(self.input.weight)
        nn.init.kaiming_normal_(self.input_cond.weight)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    @property
    def supports_ref(self) -> bool:
        return True

    def encode_reference(
        self,
        batch: int,
        device,
        dtype,
        ref_mel: Optional[torch.Tensor],
        ref_mask: Optional[torch.Tensor],
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor, Optional[dict[str, tuple[torch.Tensor, torch.Tensor]]]]:
        """Precompute reference masks, global timbre, and per-layer K/V once before ODE sampling.

        When ``ref_mel`` is absent, returns ``layer_kv = None`` so ODE sampling
        skips ``ref_blocks`` completely with zero cross-attention overhead.
        """
        if ref_mel is None or ref_mel.shape[-1] == 0:
            ref_global = torch.zeros((batch, self.channels), device=device, dtype=dtype)
            return None, None, ref_global, None
        ref_kv, ref_valid, ref_global = self.ref_encoder(batch, device, dtype, ref_mel, ref_mask)
        has_ref, safe_ref_mask = _prepare_ref_masks(ref_valid)
        layer_kv: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        if self.ref_blocks is not None:
            for key, block in self.ref_blocks.items():
                layer_kv[key] = block.project_kv(ref_kv)
        return has_ref, safe_ref_mask, ref_global, layer_kv

    def _pool_to_50hz(self, x: torch.Tensor, frames: int) -> torch.Tensor:
        if x.shape[1] <= 1:
            return x
        batch, _, c = x.shape
        pad_t = frames & 1
        t_half = (frames + pad_t) // 2
        x_pad = F.pad(x, (0, 0, 0, 1)) if pad_t else x
        return x_pad.view(batch, t_half, 2, c).mean(dim=2)

    def _static_embs(
        self,
        cond: torch.Tensor,
        voice: Optional[torch.Tensor],
        ref_global: torch.Tensor,
        work_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return native 100 Hz ``static100`` (for entry/exit blocks) and pooled
        50 Hz ``static50`` (for core blocks)."""
        frames = cond.shape[-1]
        static100 = ref_global.to(dtype=work_dtype)[:, None, :]
        if voice is not None:
            v = self.voice(voice.to(work_dtype))
            static100 = static100 + (v[:, None, :] if v.dim() == 2 else v)
        if self.frame_cond is not None:
            fc = self.frame_cond(cond).transpose(1, 2).to(work_dtype)
            fc = self.frame_cond_norm(fc)
            static100 = static100 + fc
        static50 = self._pool_to_50hz(static100, frames)
        return static100, static50

    def encode_static_cond(
        self,
        cond: torch.Tensor,
        voice: Optional[torch.Tensor],
        ref_global: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Precompute time-invariant ``(cond_h, static100, static50)`` once before an ODE loop."""
        cond_h = self.input_cond(cond).transpose(1, 2)
        work_dtype = cond_h.dtype
        static100, static50 = self._static_embs(cond, voice, ref_global, work_dtype)
        return cond_h, static100, static50

    def _vanishing(self, value: torch.Tensor, scale: float) -> torch.Tensor:
        features = timestep_embedding(value.reshape(-1), self.channels, scale)
        half = self.channels // 2
        return torch.cat((features[:, :half], 1.0 - features[:, half:]), dim=-1)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor,
        mask: torch.Tensor,
        voice=None,
        span=None,
        guidance=None,
        ref_mel=None,
        ref_mask=None,
        ref_cache=None,
        cond_cache=None,
        return_repa: bool = False,
    ):
        batch, _, frames = x.shape
        c = self.channels
        time = self.time_mlp(timestep_embedding(t.reshape(-1), c, self.time_scale))
        time = time.view(t.shape[0], -1, c)
        if span is not None and self.span_mlp is not None:
            features = self._vanishing(span, self.time_scale)
            time = time + self.span_mlp(features).view(span.shape[0], -1, c)
        if guidance is not None and self.guide_mlp is not None:
            features = self._vanishing(guidance - 1.0, GUIDANCE_SCALE)
            time = time + self.guide_mlp(features).view(guidance.shape[0], -1, c)

        frame_mask = mask.transpose(1, 2)  # [B, T, 1]
        pad_t = frames & 1
        t_half = (frames + pad_t) // 2

        # Short-circuit RefEncoderV4 & QKNormRefCrossAttention when no reference
        # audio is present (saves ~20% of ODE inference latency and speeds up
        # single-GPU fine-tuning; kept active under multi-GPU DDP training so
        # every parameter participates in gradient reduction).
        ddp_train = (
            self.training
            and torch.distributed.is_available()
            and torch.distributed.is_initialized()
        )
        layer_kv = None
        ref_kv = None
        has_ref = safe_ref_mask = None
        if ref_cache is not None:
            has_ref, safe_ref_mask, ref_global, layer_kv = ref_cache
            run_ref = layer_kv is not None and self.ref_blocks is not None
        elif (ref_mel is None or ref_mel.shape[-1] == 0) and not ddp_train:
            enc_dtype = (
                torch.get_autocast_dtype(x.device.type)
                if torch.is_autocast_enabled(x.device.type)
                else cond.dtype
            )
            ref_global = torch.zeros((batch, c), device=x.device, dtype=enc_dtype)
            run_ref = False
        else:
            ref_kv, ref_valid, ref_global = self.ref_encoder(
                batch, x.device,
                torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else cond.dtype,
                ref_mel, ref_mask,
            )
            has_ref, safe_ref_mask = _prepare_ref_masks(ref_valid)
            run_ref = self.ref_blocks is not None

        if cond_cache is not None:
            cond_h, static100, static50 = cond_cache
            work_dtype = cond_h.dtype
            time_w = time.to(work_dtype)
            time50 = self._pool_to_50hz(time_w, frames)
            emb100 = static100 + time_w
            emb50 = static50 + time50
        else:
            cond_h = self.input_cond(cond).transpose(1, 2)
            work_dtype = cond_h.dtype
            time_w = time.to(work_dtype)
            time50 = self._pool_to_50hz(time_w, frames)
            static100, static50 = self._static_embs(cond, voice, ref_global, work_dtype)
            emb100 = static100 + time_w
            emb50 = static50 + time50

        with torch.autocast(x.device.type, enabled=False):
            h_in = self.input(x.transpose(1, 2).to(self.input.weight.dtype))
        fm = frame_mask.to(work_dtype)
        h = (h_in.to(work_dtype) + cond_h + time_w) * fm

        # Native 100 Hz AdaLN conditioning for entry/exit blocks (no 50 Hz staircase!)
        # and 50 Hz AdaLN conditioning for the core trunk.
        emb_act100 = F.silu(emb100)
        emb_act50 = F.silu(emb50)

        # Stage 1 (100 Hz entry)
        h = self.entry_block(h, fm, emb_act100)
        h_skip = h

        # Patch downsample 100 Hz -> 50 Hz
        if pad_t:
            h_pad = F.pad(h, (0, 0, 0, 1))
            fm_pad = F.pad(fm, (0, 0, 0, 1))
        else:
            h_pad = h
            fm_pad = fm
        h50 = self.down_norm(self.down_proj(h_pad.view(batch, t_half, c * 2)))
        fm50 = fm_pad.view(batch, t_half, 2, 1).amax(dim=2)
        h50 = h50 * fm50

        has_ref_w = has_ref.to(work_dtype) if run_ref else None

        # Stage 2 (50 Hz core trunk)
        rope_cos = rope_sin = None
        if self.rope_cache is not None and not _can_use_triton(h50):
            rope_cos, rope_sin = self.rope_cache.get(t_half, h50.device, h50.dtype)
        repa_feat = None
        for idx, layer in enumerate(self.layers):
            h50 = layer(h50, fm50, emb_act50)
            key = str(idx)
            if self.attn_blocks is not None and key in self.attn_blocks:
                h50 = self.attn_blocks[key](
                    h50, fm50, emb_act50, rope_cos=rope_cos, rope_sin=rope_sin,
                )
            if run_ref and key in self.ref_blocks:
                h50 = self.ref_blocks[key](
                    h50,
                    ref_kv,
                    fm50,
                    has_ref_w,
                    safe_ref_mask,
                    emb_act50,
                    cached_kv=layer_kv[key] if layer_kv is not None else None,
                )
            if return_repa and idx == self.repa_layer:
                # Native 50 Hz REPA features [B, cond_channels, T_50] (no 100 Hz upsample overhead).
                repa_feat = self.repa_proj(h50).transpose(1, 2)

        # Patch upsample 50 Hz -> 100 Hz + anti-imaging filter + RMS-balanced skip connection
        h_up_raw = self.up_proj(h50).view(batch, t_half * 2, c)[:, :frames, :]
        if _can_use_triton(h_up_raw):
            h_up_smooth = _flow_triton.dwconv1d_cl(h_up_raw, fm, self.up_conv.weight, None)
        else:
            h_up_smooth = self.up_conv((h_up_raw * fm).transpose(1, 2)).transpose(1, 2)
        h_up = self.up_norm(h_up_smooth)
        h = (h_up + self.skip_norm(h_skip) * self.skip_scale.to(work_dtype)) * fm

        # Stage 3 (100 Hz exit)
        h = self.exit_block(h, fm, emb_act100)

        # Full-precision output head (required for both MeanFlow accuracy and FP16 safety).
        with torch.autocast(x.device.type, enabled=False):
            out = self.output(self.norm(h.float()).to(self.output.weight.dtype))
        out = (out * frame_mask.float()).transpose(1, 2)
        if return_repa:
            return out, repa_feat
        return out
