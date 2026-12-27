"""The velocity network and the aux decoder sampling starts from."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from rvc.rectified.flow.layers import ConvNeXtBlock, atan_glu, timestep_embedding

try:
    from rvc.rectified.flow import triton_ops as _flow_triton
except ImportError:
    _flow_triton = None

#: Multiplies the guidance scale, less 1, before its sinusoids.
GUIDANCE_SCALE = 30.0


class LYNXNet2Block(nn.Module):
    """Depthwise conv, then two ATanGLU projections, pre-norm and residual.

    With ``adaln``, the global embedding (time and speaker) shifts and scales
    the norm and gates the residual (DiT's adaLN-Zero); zero-initialised, so
    the block starts as the plain one.
    """

    def __init__(self, channels, expansion, kernel_size, adaln=False):
        super().__init__()
        inner = int(channels * expansion)
        self.norm = nn.LayerNorm(channels, elementwise_affine=not adaln)
        self.depthwise = nn.Conv1d(channels, channels, kernel_size, padding=kernel_size // 2, groups=channels)
        self.up = nn.Linear(channels, inner * 2)
        self.mid = nn.Linear(inner, inner * 2)
        self.down = nn.Linear(inner, channels)
        self.modulation = None
        if adaln:
            self.modulation = nn.Linear(channels, channels * 3)
            nn.init.zeros_(self.modulation.weight)
            nn.init.zeros_(self.modulation.bias)

    def forward(self, x, mask, embedding=None, split_t: int = 0):
        """``x`` [B, T, C], ``mask`` [B, T, 1], ``embedding`` [B, 1 or T, C].
        When ``split_t > 0``, the depthwise convolution does not cross the
        boundary between ``[:split_t]`` (clean reference) and ``[split_t:]`` (target)."""
        use_triton = _flow_triton is not None and x.is_cuda and x.shape[-1] <= 4096
        gate = None
        if self.modulation is not None:
            shift, scale, gate = self.modulation(F.silu(embedding)).chunk(3, dim=-1)
            if use_triton:
                y = _flow_triton.adaln(x, shift, scale, self.norm.eps)
            else:
                # Not ``1 + scale``: in BF16 that rounds modulations under ~0.004 to nothing.
                y = self.norm(x)
                y = y + y * scale + shift
        else:
            y = self.norm(x)
        if use_triton and self.depthwise.kernel_size[0] <= 63 and self.depthwise.kernel_size[0] % 2 == 1:
            y = _flow_triton.dwconv1d_cl(y, mask, self.depthwise.weight, self.depthwise.bias, split_t=split_t)
        elif split_t > 0:
            ym = (y * mask).transpose(1, 2)
            y = torch.cat(
                (self.depthwise(ym[:, :, :split_t]), self.depthwise(ym[:, :, split_t:])), dim=2
            ).transpose(1, 2)
        else:
            y = self.depthwise((y * mask).transpose(1, 2)).transpose(1, 2)
        y = self.down(atan_glu(self.mid(atan_glu(self.up(y)))))
        if gate is not None:
            if use_triton:
                return _flow_triton.gate_residual_mask(x, y, gate, mask)
            y = y + gate * y
        return (x + y) * mask


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply 1D rotary embeddings to ``x`` [B, H, T, D] with ``cos``/``sin`` [1, 1, T, D//2]."""
    even = x[..., 0::2]
    odd = x[..., 1::2]
    out_even = even * cos - odd * sin
    out_odd = even * sin + odd * cos
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


class RoPESelfAttentionBlock(nn.Module):
    """Pre-norm multi-head self-attention with 1D RoPE and optional AdaLN-Zero."""

    def __init__(self, channels: int, heads: int = 8, adaln: bool = False):
        super().__init__()
        if channels % heads:
            raise ValueError(f"channels ({channels}) must be divisible by heads ({heads}).")
        self.heads = int(heads)
        self.head_dim = channels // self.heads
        self.norm = nn.LayerNorm(channels, elementwise_affine=not adaln)
        self.qkv = nn.Linear(channels, channels * 3, bias=False)
        self.proj = nn.Linear(channels, channels)
        self.modulation = None
        if adaln:
            self.modulation = nn.Linear(channels, channels * 3)
            nn.init.zeros_(self.modulation.weight)
            nn.init.zeros_(self.modulation.bias)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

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
        embedding=None,
        split_t: int = 0,
        ref_x: torch.Tensor | None = None,
        ref_mask: torch.Tensor | None = None,
        ref_embedding=None,
    ):
        """``x`` [B, T, C], ``mask`` [B, T, 1], ``embedding`` [B, 1 or T, C].

        With ``split_t > 0`` (v3 In-Context temporal concatenation ``[ref | target]``),
        positions ``0..split_t-1`` attend only to clean reference tokens while
        positions ``split_t..T-1`` attend to all valid ``[ref | target]`` tokens.
        """
        if ref_x is not None:
            split = ref_x.shape[1]
            x_all = torch.cat((ref_x, x), dim=1)
            m_all = torch.cat((ref_mask, mask), dim=1)
            if embedding is None:
                e_all = None
            else:
                re = ref_embedding.expand(-1, split, -1) if ref_embedding.shape[1] == 1 else ref_embedding
                te = embedding.expand(-1, x.shape[1], -1) if embedding.shape[1] == 1 else embedding
                e_all = torch.cat((re, te), dim=1)
            out_all = self.forward(x_all, m_all, e_all, split_t=split)
            return out_all[:, split:, :], out_all[:, :split, :]

        batch, seq_len, channels = x.shape
        split_t = int(split_t)
        use_triton = _flow_triton is not None and x.is_cuda and channels <= 4096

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

        q, k, v = self.qkv(y).view(batch, seq_len, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        valid = mask.squeeze(-1) > 0.5

        if use_triton and self.head_dim % 2 == 0 and self.head_dim <= 128:
            attn = _flow_triton.rope_flash_attn(q, k, v, valid, split_t=split_t)
        else:
            if use_triton and self.head_dim % 2 == 0 and self.head_dim <= 512:
                q, k = _flow_triton.rope_qk(q, k)
            else:
                cos, sin = self._rope(seq_len, x.device, q.dtype)
                q = _apply_rope(q, cos, sin)
                k = _apply_rope(k, cos, sin)
            if split_t > 0:
                ref_valid = valid[:, :split_t]
                ref_has = ref_valid.any(dim=-1)
                ref_attn_valid = ref_valid
                if not ref_has.all():
                    ref_attn_valid = ref_valid.clone()
                    ref_attn_valid[~ref_has, 0] = True
                attn_ref = F.scaled_dot_product_attention(
                    q[:, :, :split_t], k[:, :, :split_t], v[:, :, :split_t],
                    attn_mask=ref_attn_valid[:, None, None, :],
                )
                all_valid = valid
                all_has = all_valid.any(dim=-1)
                if not all_has.all():
                    all_valid = all_valid.clone()
                    all_valid[~all_has, -1] = True
                attn_tgt = F.scaled_dot_product_attention(
                    q[:, :, split_t:], k, v,
                    attn_mask=all_valid[:, None, None, :],
                )
                attn = torch.cat((attn_ref, attn_tgt), dim=2)
            else:
                all_valid = valid
                if not all_valid.any(dim=-1).all():
                    all_valid = all_valid.clone()
                    all_valid[~all_valid.any(dim=-1), 0] = True
                attn = F.scaled_dot_product_attention(q, k, v, attn_mask=all_valid[:, None, None, :])

        y_out = self.proj(attn.transpose(1, 2).reshape(batch, seq_len, channels))
        if gate is not None:
            if use_triton:
                return _flow_triton.gate_residual_mask(x, y_out, gate, mask)
            y_out = y_out + gate * y_out
        return (x + y_out) * mask


class LYNXNet2Backbone(nn.Module):
    """DiffSinger's current LYNXNet2: condition and time added once at the
    input, then depthwise-separable gated blocks. ``adaln`` also modulates
    every block by time and speaker, as RIFT-SVC's DiT does. ``span`` adds
    MeanFlow's second time input, the length of the step whose mean velocity
    is predicted, and with it the guidance scale that velocity is under, as
    Improved Mean Flows has it.

    ``time_scale`` multiplies the flow time before its sinusoids: 1000 is
    DiffSinger's; 1, as SiT has it, keeps the network smooth in time, which
    mean flow needs because its target is the network a short step on."""

    def __init__(self, n_mels, cond_channels, channels=1024, layers=6, expansion=1, kernel_size=31,
                 adaln=False, span=False, time_scale=1000.0, frame_adaln=False, attn_layers=(), attn_heads=8,
                 ref_layers=(), ref_heads=8, ref_slots=16, ref_mels=0, in_context_ref=False):
        super().__init__()
        self.channels = int(channels)
        self.time_scale = float(time_scale)
        self.input = nn.Linear(n_mels, channels)
        self.input_cond = nn.Conv1d(cond_channels, channels, 1)
        self.time_mlp = nn.Sequential(
            nn.Linear(channels, channels * 4), nn.GELU(), nn.Linear(channels * 4, channels)
        )
        self.layers = nn.ModuleList(
            [LYNXNet2Block(channels, expansion, kernel_size, adaln) for _ in range(layers)]
        )
        self.voice = nn.Linear(cond_channels, channels) if adaln else None
        self.frame_cond = None
        if frame_adaln:
            self.frame_cond = nn.Conv1d(cond_channels, channels, 1)
            nn.init.zeros_(self.frame_cond.weight)
            nn.init.zeros_(self.frame_cond.bias)
        self.attn_blocks = None
        if attn_layers:
            self.attn_blocks = nn.ModuleDict(
                {str(int(idx)): RoPESelfAttentionBlock(channels, int(attn_heads), adaln=adaln) for idx in attn_layers}
            )
        self.in_context_ref = bool(in_context_ref) and self.attn_blocks is not None
        self.ref_cond = nn.Parameter(torch.zeros(channels)) if self.in_context_ref else None
        self.ref_encoder = None
        self.ref_blocks = None
        if ref_layers and not self.in_context_ref:
            from rvc.rectified.flow.style import ReferenceCrossAttentionBlock, ReferenceEncoder

            self.ref_encoder = ReferenceEncoder(ref_mels or n_mels, channels, ref_slots=int(ref_slots))
            self.ref_blocks = nn.ModuleDict(
                {
                    str(int(idx)): ReferenceCrossAttentionBlock(channels, int(ref_heads), adaln=adaln)
                    for idx in ref_layers
                }
            )
        self.span_mlp = self.guide_mlp = None
        if span:
            # No biases, on features that vanish at 0: a zero span adds exactly
            # nothing, so the instantaneous velocity is the network without it.
            # A guidance scale of 1 likewise.
            self.span_mlp, self.guide_mlp = (
                nn.Sequential(
                    nn.Linear(channels, channels * 4, bias=False), nn.GELU(),
                    nn.Linear(channels * 4, channels, bias=False),
                )
                for _ in range(2)
            )
            nn.init.zeros_(self.span_mlp[-1].weight)
            nn.init.zeros_(self.guide_mlp[-1].weight)
        self.norm = nn.LayerNorm(channels)
        self.output = nn.Linear(channels, n_mels)
        self.output.use_adamw = True
        nn.init.kaiming_normal_(self.input.weight)
        nn.init.kaiming_normal_(self.input_cond.weight)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    @property
    def supports_ref(self) -> bool:
        """Whether this backbone consumes clean acoustic reference prompts."""
        return bool(self.in_context_ref or self.ref_encoder is not None)

    def _vanishing(self, value, scale):
        """Sinusoids of ``value`` [B] that are all 0 at 0."""
        features = timestep_embedding(value.reshape(-1), self.channels, scale)
        half = self.channels // 2
        return torch.cat((features[:, :half], 1.0 - features[:, half:]), dim=-1)

    def forward(self, x, t, cond, mask, voice=None, span=None, guidance=None, ref_mel=None, ref_mask=None):
        """``t`` is [B], or [B, T] for a time per frame. ``span`` [B] is the
        length of the step from ``t`` whose mean velocity is wanted; None is
        the velocity at ``t``. ``guidance`` [B] is the speaker guidance scale
        the output is under; None is 1, unguided. ``ref_mel`` / ``ref_mask``
        supply optional clean reference mel/latent frames for v3 in-context prompting."""
        time = self.time_mlp(timestep_embedding(t.reshape(-1), self.channels, self.time_scale))
        time = time.view(t.shape[0], -1, self.channels)
        if span is not None:
            features = self._vanishing(span, self.time_scale)
            time = time + self.span_mlp(features).view(span.shape[0], -1, self.channels)
        if guidance is not None:
            features = self._vanishing(guidance - 1.0, GUIDANCE_SCALE)
            time = time + self.guide_mlp(features).view(guidance.shape[0], -1, self.channels)
        frame_mask = mask.transpose(1, 2)
        # Full precision in, which also keeps the residual stream in FP32: at
        # late t the leftover noise is smaller than BF16's step on x_t.
        with torch.autocast(x.device.type, enabled=False):
            h = self.input(x.transpose(1, 2).to(self.input.weight.dtype))
        h = h + self.input_cond(cond).transpose(1, 2) + time
        h = h * frame_mask
        embedding = None
        if self.voice is not None:
            v = self.voice(voice)
            embedding = time + (v[:, None, :] if v.dim() == 2 else v)
        if self.frame_cond is not None and embedding is not None:
            embedding = embedding + self.frame_cond(cond).transpose(1, 2)

        h_ref = ref_frame_mask = ref_emb = None
        if self.in_context_ref and ref_mel is not None and ref_mel.shape[-1] > 0:
            batch = h.shape[0]
            ref_in = ref_mel.to(device=x.device)
            if ref_in.shape[0] != batch:
                ref_in = ref_in.expand(batch, -1, -1)
            in_ch = self.input.in_features
            if ref_in.shape[1] < in_ch:
                ref_in = F.pad(ref_in, (0, 0, 0, in_ch - ref_in.shape[1]))
            elif ref_in.shape[1] > in_ch:
                ref_in = ref_in[:, :in_ch, :]
            if ref_mask is None:
                rm = torch.ones((batch, 1, ref_in.shape[-1]), device=x.device, dtype=mask.dtype)
            else:
                rm = ref_mask.to(device=x.device, dtype=mask.dtype)
                if rm.dim() == 2:
                    rm = rm.unsqueeze(1)
                if rm.shape[0] != batch:
                    rm = rm.expand(batch, -1, -1)
            ref_frame_mask = rm.transpose(1, 2)
            t_ref = torch.ones((batch,), device=x.device, dtype=t.dtype)
            ref_time = self.time_mlp(timestep_embedding(t_ref, self.channels, self.time_scale)).view(
                batch, 1, self.channels
            )
            with torch.autocast(x.device.type, enabled=False):
                h_ref = self.input((ref_in * rm).transpose(1, 2).to(self.input.weight.dtype))
            h_ref = (h_ref + self.ref_cond.view(1, 1, -1).to(h_ref.dtype) + ref_time) * ref_frame_mask
            ref_emb = ref_time if self.voice is not None else None

        ref_kv = ref_valid = None
        if self.ref_encoder is not None:
            ref_kv, ref_valid = self.ref_encoder(h.shape[0], h.device, h.dtype, ref_mel, ref_mask)
        if h_ref is not None:
            split_t = h_ref.shape[1]
            h_all = torch.cat((h_ref, h), dim=1)
            mask_all = torch.cat((ref_frame_mask, frame_mask), dim=1)
            if embedding is None:
                emb_all = None
            else:
                ref_emb_exp = ref_emb.expand(-1, split_t, -1)
                tgt_emb_exp = embedding.expand(-1, h.shape[1], -1) if embedding.shape[1] == 1 else embedding
                emb_all = torch.cat((ref_emb_exp, tgt_emb_exp), dim=1)
            for idx, layer in enumerate(self.layers):
                h_all = layer(h_all, mask_all, emb_all, split_t=split_t)
                if self.attn_blocks is not None and str(idx) in self.attn_blocks:
                    h_all = self.attn_blocks[str(idx)](h_all, mask_all, emb_all, split_t=split_t)
            h = h_all[:, split_t:, :]
        else:
            for idx, layer in enumerate(self.layers):
                h = layer(h, frame_mask, embedding)
                if self.attn_blocks is not None and str(idx) in self.attn_blocks:
                    h = self.attn_blocks[str(idx)](h, frame_mask, embedding)
                if self.ref_blocks is not None and str(idx) in self.ref_blocks:
                    h = self.ref_blocks[str(idx)](h, ref_kv, frame_mask, ref_valid, embedding)
        # Full precision out as well: the mean-flow target weighs the network
        # against itself a short step on, a difference near BF16's resolution.
        with torch.autocast(x.device.type, enabled=False):
            out = self.output(self.norm(h).to(self.output.weight.dtype))
        return (out * frame_mask).transpose(1, 2)


class AuxDecoder(nn.Module):
    """A deterministic mel from the conditioning, where shallow sampling
    starts. DiffSinger's ConvNeXt aux decoder; with ``speaker`` every block is
    also modulated by the speaker's embedding, [B, cond_channels]."""

    def __init__(self, cond_channels, n_mels, channels=512, layers=6, dropout=0.1, speaker=False):
        super().__init__()
        self.input = nn.Conv1d(cond_channels, channels, 7, padding=3)
        self.blocks = nn.ModuleList(
            [ConvNeXtBlock(channels, layer_scale=1e-6, dropout=dropout,
                           speaker_channels=cond_channels if speaker else 0) for _ in range(layers)]
        )
        self.output = nn.Conv1d(channels, n_mels, 7, padding=3)
        self.output.use_adamw = True

    def forward(self, cond, mask, voice=None):
        x = self.input(cond) * mask
        for block in self.blocks:
            x = block(x, mask, voice)
        return self.output(x) * mask
