"""Rectified Flow v3 style-cloning modules (all four pillars).

1. ``PhonationPredictor``: predicts speaker-characteristic breathiness, tension,
   and micro-energy delta from content, pitch, macro energy, and speaker.
2. ``F0StyleRefiner``: compact 1D Rectified Flow predicting the target
   speaker's micro-F0 residual (vibrato, scoops, attacks) around the macro
   melody curve.
3. ``ReferenceEncoder`` & ``ReferenceCrossAttentionBlock``: ACE-Music-V1-Flash
   inspired learned KV refiner slots + reference mel cross-attention for
   in-context vocal style prompting.
4. ``DurationStylePredictor``: predicts per-frame log speech/cadence rate
   (optional monotonic time-warping for speech/VC; off by default for singing).
"""

from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F

from rvc.rectified.flow.backbone import LYNXNet2Block
from rvc.rectified.flow.conditioning import LOG_F0_CENTER, LOG_F0_SCALE, Conditioning
from rvc.rectified.flow.layers import ConvNeXtBlock, timestep_embedding

try:
    from rvc.rectified.flow import triton_ops as _flow_triton
except ImportError:
    _flow_triton = None

#: Maximum absolute log-rate predicted by ``DurationStylePredictor``.
MAX_LOG_RATE = 0.35


_HANN_KERNEL_CACHE: dict[tuple[int, str, int | None], torch.Tensor] = {}


def smooth_1d(x: torch.Tensor, mask: torch.Tensor, kernel_size: int = 21) -> torch.Tensor:
    """Masked Hann-window 1D smoothing for ``x`` ``[B, T]`` with ``mask`` ``[B, 1, T]`` or ``[B, T]``."""
    m = mask.squeeze(1) if mask.dim() == 3 else mask
    m = m.to(dtype=x.dtype)
    k = max(3, int(kernel_size) | 1)
    pad = k // 2
    key = (k, x.device.type, x.device.index)
    window = _HANN_KERNEL_CACHE.get(key)
    if window is None:
        window = torch.hann_window(k + 2, device=x.device, dtype=torch.float32)[1:-1]
        window = (window / window.sum()).view(1, 1, k)
        if not torch.compiler.is_compiling():
            _HANN_KERNEL_CACHE[key] = window
    xf = (x * m).float().unsqueeze(1)
    mf = m.float().unsqueeze(1)
    num = F.conv1d(F.pad(xf, (pad, pad), mode="replicate"), window)
    den = F.conv1d(F.pad(mf, (pad, pad), mode="replicate"), window).clamp_min(1e-6)
    return (num / den).squeeze(1).to(x.dtype) * m


def macro_log_f0(
    f0: torch.Tensor, mask: torch.Tensor, kernel_size: int = 21
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decompose ``f0`` [B, T] (Hz) into normalized ``(macro_log_f0, micro_residual, voiced)``.

    Only voiced frames contribute to the smoothed macro curve so unvoiced gaps
    do not pull surrounding notes downward.
    """
    m = mask.squeeze(1) if mask.dim() == 3 else mask
    voiced = ((f0 > 0) & (m > 0.5)).to(dtype=f0.dtype)
    log_f0 = (torch.log(f0.clamp_min(1.0)) - LOG_F0_CENTER) / LOG_F0_SCALE
    macro = smooth_1d(log_f0, voiced, kernel_size=kernel_size)
    micro = (log_f0 - macro) * voiced
    return macro, micro, voiced


def _pool_voice(voice: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Return ``[B, C]`` voice embedding from either ``[B, C]`` or ``[B, T, C]``."""
    if voice.dim() == 2:
        return voice
    m = mask.transpose(1, 2).to(voice.dtype)  # [B, T, 1]
    return (voice * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)


def _mark_adamw(module: nn.Module) -> None:
    for child in module.modules():
        child.use_adamw = True


class PhonationPredictor(nn.Module):
    """Pillar 1: predicts ``(breathiness, tension, energy_delta)`` from
    content, pitch, macro energy, and target speaker."""

    def __init__(self, hidden_channels: int, layers: int = 2, dropout: float = 0.05):
        super().__init__()
        self.in_proj = nn.Conv1d(hidden_channels + 3, hidden_channels, 1)
        self.blocks = nn.ModuleList(
            [
                ConvNeXtBlock(hidden_channels, layer_scale=1e-4, dropout=dropout, speaker_channels=hidden_channels)
                for _ in range(layers)
            ]
        )
        self.out_proj = nn.Conv1d(hidden_channels, 3, 1)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        _mark_adamw(self.out_proj)
        for block in self.blocks:
            if block.speaker is not None:
                _mark_adamw(block.speaker)

    def forward(
        self,
        content_h: torch.Tensor,
        f0: torch.Tensor,
        energy_macro: torch.Tensor,
        voice: torch.Tensor,
        mask: torch.Tensor,
        f0_decomp: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        m = mask.squeeze(1)
        macro_f0, _, voiced = macro_log_f0(f0, mask) if f0_decomp is None else f0_decomp
        aux = torch.stack((macro_f0, voiced, energy_macro * m), dim=1).to(content_h.dtype)
        x = self.in_proj(torch.cat((content_h, aux), dim=1)) * mask
        v = _pool_voice(voice, mask)
        for block in self.blocks:
            x = block(x, mask, v)
        b_logit, tension_hat, d_energy_hat = self.out_proj(x).unbind(dim=1)
        return torch.sigmoid(b_logit) * m, tension_hat * m, d_energy_hat * m

    @staticmethod
    def loss(
        pred: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        target_breathiness: Optional[torch.Tensor],
        target_tension: Optional[torch.Tensor],
        target_energy_delta: Optional[torch.Tensor],
        mask: torch.Tensor,
    ) -> torch.Tensor:
        m = mask.squeeze(1).float()
        denom = m.sum().clamp_min(1.0)
        b_hat, t_hat, de_hat = pred
        total = b_hat.new_zeros((), dtype=torch.float32)
        terms = 0
        if target_breathiness is not None:
            total = total + ((b_hat.float() - target_breathiness.float()).abs() * m).sum() / denom
            terms += 1
        if target_tension is not None:
            total = total + ((t_hat.float() - target_tension.float()).abs() * m).sum() / denom
            terms += 1
        if target_energy_delta is not None:
            total = total + ((de_hat.float() - target_energy_delta.float()).abs() * m).sum() / denom
            terms += 1
        return total / max(1, terms)


class F0StyleRefiner(nn.Module):
    """Pillar 2: compact 1D Rectified Flow predicting micro-F0 residual
    (vibrato, scoops, attacks) conditioned on macro melody and speaker."""

    def __init__(self, hidden_channels: int, channels: int = 256, layers: int = 3, kernel_size: int = 15):
        super().__init__()
        self.channels = int(channels)
        self.input_x = nn.Linear(1, self.channels)
        self.cond_proj = nn.Conv1d(hidden_channels + 3, self.channels, 1)
        self.voice_proj = nn.Linear(hidden_channels, self.channels)
        self.time_mlp = nn.Sequential(
            nn.Linear(self.channels, self.channels * 2),
            nn.GELU(),
            nn.Linear(self.channels * 2, self.channels),
        )
        self.layers = nn.ModuleList(
            [LYNXNet2Block(self.channels, expansion=1, kernel_size=kernel_size, adaln=True) for _ in range(layers)]
        )
        self.norm = nn.LayerNorm(self.channels)
        self.output = nn.Linear(self.channels, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        _mark_adamw(self.time_mlp)
        _mark_adamw(self.voice_proj)
        _mark_adamw(self.output)
        for layer in self.layers:
            if layer.modulation is not None:
                _mark_adamw(layer.modulation)

    def _velocity(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        cond_h: torch.Tensor,
        voice_h: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """``x_t`` [B, 1, T], ``t`` [B], ``cond_h`` [B, C, T], ``voice_h`` [B, C], ``mask`` [B, 1, T]."""
        frame_mask = mask.transpose(1, 2)
        t_emb = self.time_mlp(timestep_embedding(t.reshape(-1), self.channels, scale=1.0)).view(t.shape[0], 1, -1)
        h = self.input_x(x_t.transpose(1, 2)) + cond_h.transpose(1, 2) + t_emb
        h = h * frame_mask
        emb = t_emb + voice_h[:, None, :]
        for layer in self.layers:
            h = layer(h, frame_mask, emb)
        out = self.output(self.norm(h)) * frame_mask
        return out.transpose(1, 2)

    def _build_cond(
        self,
        content_h: torch.Tensor,
        macro_f0: torch.Tensor,
        voiced: torch.Tensor,
        energy_macro: torch.Tensor,
        voice: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        aux = torch.stack((macro_f0, voiced, energy_macro * mask.squeeze(1)), dim=1).to(content_h.dtype)
        cond_h = self.cond_proj(torch.cat((content_h, aux), dim=1)) * mask
        voice_h = self.voice_proj(_pool_voice(voice, mask))
        return cond_h, voice_h

    def loss(
        self,
        content_h: torch.Tensor,
        f0: torch.Tensor,
        energy_macro: torch.Tensor,
        voice: torch.Tensor,
        mask: torch.Tensor,
        generator=None,
        f0_decomp: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        macro_f0, micro, voiced = macro_log_f0(f0, mask) if f0_decomp is None else f0_decomp
        v_mask = voiced.unsqueeze(1)
        batch = f0.shape[0]
        cond_h, voice_h = self._build_cond(content_h, macro_f0, voiced, energy_macro, voice, mask)
        t = torch.rand(batch, device=f0.device, generator=generator)
        noise = torch.randn(
            (batch, 1, f0.shape[1]), device=f0.device, dtype=content_h.dtype, generator=generator
        )
        target_x = micro.unsqueeze(1).to(content_h.dtype)
        mix = t[:, None, None].to(content_h.dtype)
        x_t = (1.0 - mix) * noise + mix * target_x
        pred = self._velocity(x_t, t, cond_h, voice_h, mask)
        err = (pred.float() - (target_x.float() - noise.float())).square() * v_mask.float()
        return err.sum() / v_mask.float().sum().clamp_min(1.0)

    @torch.no_grad()
    def sample(
        self,
        content_h: torch.Tensor,
        f0: torch.Tensor,
        energy_macro: torch.Tensor,
        voice: torch.Tensor,
        mask: torch.Tensor,
        steps: int = 4,
        noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        macro_f0, _, voiced = macro_log_f0(f0, mask)
        cond_h, voice_h = self._build_cond(content_h, macro_f0, voiced, energy_macro, voice, mask)
        batch, frames = f0.shape
        if noise is None:
            noise = torch.randn((batch, 1, frames), device=f0.device, dtype=content_h.dtype)
        x = noise * mask.to(content_h.dtype)
        steps = max(1, int(steps))
        h = 1.0 / steps
        for idx in range(steps):
            t_now = torch.full((batch,), idx * h, device=f0.device, dtype=torch.float32)
            t_mid = t_now + 0.5 * h
            v1 = self._velocity(x, t_now, cond_h, voice_h, mask)
            v2 = self._velocity(x + 0.5 * h * v1, t_mid, cond_h, voice_h, mask)
            x = (x + h * v2) * mask.to(content_h.dtype)
        return x.squeeze(1) * voiced

    @staticmethod
    def apply_f0_style(
        f0: torch.Tensor,
        macro: torch.Tensor,
        micro_src: torch.Tensor,
        micro_hat: torch.Tensor,
        voiced: torch.Tensor,
        strength: float,
    ) -> torch.Tensor:
        s = float(strength)
        log_f0 = macro + (1.0 - s) * micro_src + s * micro_hat
        hz = torch.exp(log_f0 * LOG_F0_SCALE + LOG_F0_CENTER)
        return torch.where(voiced > 0.5, hz, torch.zeros_like(f0))


class ReferenceEncoder(nn.Module):
    """Pillar 3: encodes a clean reference mel into K/V tokens prepended with
    learned static refiner slots (inspired by ACE-Music-V1-Flash's KV refiner)."""

    def __init__(self, n_mels: int, channels: int, ref_slots: int = 16, layers: int = 2):
        super().__init__()
        self.n_mels = int(n_mels)
        self.channels = int(channels)
        self.ref_slots = int(ref_slots)
        self.down = nn.Conv1d(self.n_mels, self.channels, kernel_size=5, stride=2, padding=2)
        self.blocks = nn.ModuleList([ConvNeXtBlock(self.channels) for _ in range(layers)])
        self.norm = nn.LayerNorm(self.channels)
        self.null_ref_kv = nn.Parameter(torch.randn(1, self.ref_slots, self.channels) * 0.02)

    def forward(
        self,
        batch: int,
        device: torch.device,
        dtype: torch.dtype,
        ref_mel: Optional[torch.Tensor] = None,
        ref_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        slots = self.null_ref_kv.to(device=device, dtype=dtype).expand(batch, -1, -1)
        slot_valid = torch.ones((batch, self.ref_slots), device=device, dtype=torch.bool)
        if ref_mel is None:
            return slots, slot_valid
        x_mel = ref_mel[:, :self.n_mels, :].to(device=device, dtype=self.down.weight.dtype)
        if ref_mask is None:
            rm = torch.ones((x_mel.shape[0], 1, x_mel.shape[-1]), device=device, dtype=x_mel.dtype)
        else:
            rm = ref_mask.to(device=device, dtype=x_mel.dtype)
            if rm.dim() == 2:
                rm = rm.unsqueeze(1)
        x = self.down(x_mel * rm)
        ds_mask = F.interpolate(rm, size=x.shape[-1], mode="nearest")
        for block in self.blocks:
            x = block(x, ds_mask)
        encoded = self.norm(x.transpose(1, 2)).to(dtype)
        valid = ds_mask.squeeze(1) > 0.5
        if encoded.shape[0] != batch:
            encoded = encoded.expand(batch, -1, -1)
            valid = valid.expand(batch, -1)
        return torch.cat((slots, encoded), dim=1), torch.cat((slot_valid, valid), dim=1)


class ReferenceCrossAttentionBlock(nn.Module):
    """Pillar 3: cross-attention from audio frames into static KV refiner slots
    plus optional encoded reference mel tokens. Zero-initialized gate so new
    blocks start as exact identity."""

    def __init__(self, channels: int, heads: int = 8, adaln: bool = True):
        super().__init__()
        if channels % heads:
            raise ValueError(f"channels ({channels}) must be divisible by heads ({heads}).")
        self.heads = int(heads)
        self.head_dim = channels // self.heads
        self.norm = nn.LayerNorm(channels, elementwise_affine=not adaln)
        self.q_proj = nn.Linear(channels, channels, bias=False)
        self.kv_proj = nn.Linear(channels, channels * 2, bias=False)
        self.out_proj = nn.Linear(channels, channels)
        # Keep out_proj zero-initialized for identity at step 0, and refiner_scale
        # at 1.0 so gradients are non-zero (0 * 0 would freeze the block forever).
        self.refiner_scale = nn.Parameter(torch.ones(()))
        self.modulation = None
        if adaln:
            self.modulation = nn.Linear(channels, channels * 3)
            nn.init.zeros_(self.modulation.weight)
            nn.init.zeros_(self.modulation.bias)
            _mark_adamw(self.modulation)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        x: torch.Tensor,
        ref_kv: torch.Tensor,
        mask: torch.Tensor,
        ref_valid: Optional[torch.Tensor] = None,
        embedding: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """``x`` [B, T, C], ``ref_kv`` [B, S, C], ``mask`` [B, T, 1], ``ref_valid`` [B, S] bool."""
        batch, seq_len, channels = x.shape
        ref_len = ref_kv.shape[1]
        use_triton = (
            _flow_triton is not None
            and x.is_cuda
            and channels <= 4096
            and not torch.compiler.is_compiling()
        )
        gate = None
        if self.modulation is not None and embedding is not None:
            shift, scale, gate = self.modulation(F.silu(embedding)).chunk(3, dim=-1)
            if use_triton:
                y = _flow_triton.adaln(x, shift, scale, self.norm.eps)
            else:
                y = self.norm(x)
                y = y + y * scale + shift
        else:
            y = self.norm(x)
        q = self.q_proj(y).view(batch, seq_len, self.heads, self.head_dim).transpose(1, 2)
        k, v = (
            self.kv_proj(ref_kv.to(y.dtype))
            .view(batch, ref_len, 2, self.heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        attn_mask = None if ref_valid is None else ref_valid[:, None, None, :]
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = self.out_proj(out.transpose(1, 2).reshape(batch, seq_len, channels))
        out = out * self.refiner_scale.to(out.dtype)
        if gate is not None:
            if use_triton:
                return _flow_triton.gate_residual_mask(x, out, gate, mask)
            out = out + gate * out
        return (x + out) * mask


class DurationStylePredictor(nn.Module):
    """Pillar 4: predicts per-frame log speaking/cadence rate for optional
    monotonic time-warping in speech/VC mode (default strength 0 keeps singing
    strictly beat-aligned)."""

    def __init__(self, hidden_channels: int, layers: int = 2, dropout: float = 0.05):
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                ConvNeXtBlock(hidden_channels, layer_scale=1e-4, dropout=dropout, speaker_channels=hidden_channels)
                for _ in range(layers)
            ]
        )
        self.out_proj = nn.Conv1d(hidden_channels, 1, 1)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        _mark_adamw(self.out_proj)
        for block in self.blocks:
            if block.speaker is not None:
                _mark_adamw(block.speaker)

    def forward(self, content_h: torch.Tensor, voice: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = content_h * mask
        v = _pool_voice(voice, mask)
        for block in self.blocks:
            x = block(x, mask, v)
        log_rate = self.out_proj(x).squeeze(1)
        return log_rate.clamp(-MAX_LOG_RATE, MAX_LOG_RATE) * mask.squeeze(1)

    @staticmethod
    def loss(
        pred_log_rate: torch.Tensor,
        content_raw: torch.Tensor,
        mask: torch.Tensor,
        speed: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Self-supervised target: centered log local content-change rate (plus
        optional ``log(speed)`` offset when time-stretch augmentation is used)."""
        m = mask.squeeze(1).float()
        c = F.normalize(content_raw.detach().float(), dim=-1)
        diff = (1.0 - (c[:, 1:, :] * c[:, :-1, :]).sum(dim=-1)).clamp(0.0, 2.0)
        diff = F.pad(diff, (1, 0))
        diff = smooth_1d(diff, m, kernel_size=15)
        log_change = torch.log(diff.clamp_min(1e-3))
        mean = (log_change * m).sum(dim=1, keepdim=True) / m.sum(dim=1, keepdim=True).clamp_min(1.0)
        target = (log_change - mean) * m
        if speed is not None:
            target = target + torch.log(speed.detach().float().clamp_min(0.25)).view(-1, 1) * m
        target = target.clamp(-MAX_LOG_RATE, MAX_LOG_RATE)
        return ((pred_log_rate.float() - target).abs() * m).sum() / m.sum().clamp_min(1.0)

    @staticmethod
    def warp_conditioning(inputs: Conditioning, log_rate: torch.Tensor, strength: float) -> Conditioning:
        """Monotonically time-warp ``inputs`` using predicted ``log_rate`` [B, T].

        ``strength <= 0`` returns ``inputs`` unchanged (singing default).
        """
        s = float(strength)
        if s <= 0.0:
            return inputs
        batch, frames = inputs.f0.shape
        device = inputs.f0.device
        m = inputs.mask.squeeze(1).float()
        mean = (log_rate.float() * m).sum(dim=1, keepdim=True) / m.sum(dim=1, keepdim=True).clamp_min(1.0)
        rate = torch.exp((s * (log_rate.float() - mean)).clamp(-MAX_LOG_RATE, MAX_LOG_RATE)) * m
        cum = torch.cumsum(rate, dim=1)
        total = cum[:, -1:].clamp_min(1e-4)
        # Map each output frame uniformly onto cumulative progress in [0, frames - 1].
        src_pos = torch.zeros_like(cum)
        src_pos[:, 1:] = (cum[:, :-1] / total) * max(1, frames - 1)
        src_pos = src_pos.clamp(0.0, max(0, frames - 1))
        left = src_pos.floor().long()
        right = (left + 1).clamp(max=frames - 1)
        w = (src_pos - left.float())

        def _interp_1d(curve: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
            if curve is None:
                return None
            a = torch.gather(curve, 1, left)
            b = torch.gather(curve, 1, right)
            return (a * (1.0 - w.to(curve.dtype)) + b * w.to(curve.dtype))

        def _interp_f0(f0: torch.Tensor) -> torch.Tensor:
            a = torch.gather(f0, 1, left)
            b = torch.gather(f0, 1, right)
            nearest = torch.where(w < 0.5, a, b)
            return torch.where((a > 0) & (b > 0), a * (1.0 - w.to(f0.dtype)) + b * w.to(f0.dtype), nearest)

        w_c = w.unsqueeze(-1).to(inputs.content.dtype)
        left_c = left.unsqueeze(-1).expand(-1, -1, inputs.content.shape[-1])
        right_c = right.unsqueeze(-1).expand(-1, -1, inputs.content.shape[-1])
        content = torch.gather(inputs.content, 1, left_c) * (1.0 - w_c) + torch.gather(inputs.content, 1, right_c) * w_c
        sw = inputs.speaker_weights
        if sw is not None and sw.dim() == 3:
            w_sw = w.unsqueeze(-1).to(sw.dtype)
            left_sw = left.unsqueeze(-1).expand(-1, -1, sw.shape[-1])
            right_sw = right.unsqueeze(-1).expand(-1, -1, sw.shape[-1])
            sw = torch.gather(sw, 1, left_sw) * (1.0 - w_sw) + torch.gather(sw, 1, right_sw) * w_sw
        return inputs._replace(
            content=content,
            f0=_interp_f0(inputs.f0),
            energy=_interp_1d(inputs.energy),
            breathiness=_interp_1d(inputs.breathiness),
            tension=_interp_1d(inputs.tension),
            speaker_weights=sw,
        )
