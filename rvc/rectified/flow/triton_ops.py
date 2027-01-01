"""Triton kernels for Rectified Flow v1, v2, and v3 (training & inference).

Fuses the memory-bandwidth-bound ops inside ``LYNXNet2Block``,
``RoPESelfAttentionBlock``, and ``ReferenceCrossAttentionBlock`` so eager
PyTorch runs fast with lower activation VRAM and zero ``state_dict`` changes:

1. ``atan_glu``: fused ``out * atan(gate)`` directly on ``[..., 2C]``.
2. ``dwconv1d_cl``: masked depthwise 1D convolution directly on channels-last
   ``[B, T, C]`` (eliminates ``transpose(1, 2)`` copies in and out).
3. ``adaln``: fused ``LayerNorm(x)`` + ``y + y * scale + shift`` reading
   strided ``chunk(3, dim=-1)`` slices without copying.
4. ``gate_residual_mask``: fused ``(x + (y + gate * y)) * mask``.
5. ``rope_qk``: fused rotary position embedding for ``(q, k)`` in one pass
   with zero saved tensors for backward.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

_BLOCK_GLU = 256
_BLOCK_DW_T = 16
_BLOCK_DW_C = 64
_BLOCK_DW_WT = 64
_BLOCK_DW_WC = 64
_BLOCK_GRM = 256


# ---------------------------------------------------------------------------
# 1. Fused ATanGLU  (x [..., 2C] -> out * atan(gate) [..., C])
# ---------------------------------------------------------------------------


@triton.jit
def _atan_glu_fwd(x_ptr, y_ptr, C, BLOCK: tl.constexpr):
    m = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = c < C
    x_row = m * (2 * C)
    o = tl.load(x_ptr + x_row + c, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(x_ptr + x_row + C + c, mask=mask, other=0.0).to(tl.float32)
    y = o * libdevice.atan(g)
    tl.store(y_ptr + m * C + c, y.to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _atan_glu_bwd(gy_ptr, x_ptr, gx_ptr, C, BLOCK: tl.constexpr):
    m = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = c < C
    x_row = m * (2 * C)
    gy = tl.load(gy_ptr + m * C + c, mask=mask, other=0.0).to(tl.float32)
    o = tl.load(x_ptr + x_row + c, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(x_ptr + x_row + C + c, mask=mask, other=0.0).to(tl.float32)
    go = gy * libdevice.atan(g)
    gg = gy * (o / (g * g + 1.0))
    tl.store(gx_ptr + x_row + c, go.to(gx_ptr.dtype.element_ty), mask=mask)
    tl.store(gx_ptr + x_row + C + c, gg.to(gx_ptr.dtype.element_ty), mask=mask)


class _FusedATanGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor):
        x = x.contiguous()
        c = x.shape[-1] // 2
        m = x.numel() // (2 * c)
        y = torch.empty((*x.shape[:-1], c), device=x.device, dtype=x.dtype)
        _atan_glu_fwd[(m, triton.cdiv(c, _BLOCK_GLU))](x, y, c, BLOCK=_BLOCK_GLU)
        ctx.save_for_backward(x)
        return y

    @staticmethod
    def backward(ctx, gy: torch.Tensor):
        (x,) = ctx.saved_tensors
        gy = gy.contiguous()
        c = gy.shape[-1]
        m = gy.numel() // c
        gx = torch.empty_like(x)
        _atan_glu_bwd[(m, triton.cdiv(c, _BLOCK_GLU))](gy, x, gx, c, BLOCK=_BLOCK_GLU)
        return gx


def atan_glu(x: torch.Tensor) -> torch.Tensor:
    return _FusedATanGLU.apply(x)


# ---------------------------------------------------------------------------
# 2. Fused Channels-Last Masked Depthwise Conv1d  ([B, T, C])
# ---------------------------------------------------------------------------


@triton.jit
def _dwconv1d_cl_fwd(
    x_ptr,
    m_ptr,
    wt_ptr,
    b_ptr,
    y_ptr,
    T_DIM,
    C,
    SPLIT_T,
    K: tl.constexpr,
    P: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    t_off = tl.program_id(1).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
    c = tl.program_id(2).to(tl.int64) * BLOCK_C + tl.arange(0, BLOCK_C)
    tmask = t_off < T_DIM
    cmask = c < C
    t_in_ref = t_off < SPLIT_T
    if HAS_BIAS:
        bv = tl.load(b_ptr + c, mask=cmask, other=0.0).to(tl.float32)
        acc = tl.broadcast_to(bv[None, :], (BLOCK_T, BLOCK_C))
    else:
        acc = tl.zeros((BLOCK_T, BLOCK_C), dtype=tl.float32)
    b_x = b * T_DIM * C
    b_m = b * T_DIM
    for k in tl.static_range(K):
        ti = t_off + k - P
        ti_ok = (ti >= 0) & (ti < T_DIM) & ((ti < SPLIT_T) == t_in_ref)
        ti_safe = tl.where(ti_ok, ti, 0)
        mv = tl.load(m_ptr + b_m + ti_safe, mask=ti_ok, other=0.0).to(tl.float32)
        xv = tl.load(x_ptr + b_x + ti_safe[:, None] * C + c[None, :], mask=ti_ok[:, None] & cmask[None, :], other=0.0).to(
            tl.float32
        )
        wv = tl.load(wt_ptr + k * C + c, mask=cmask, other=0.0).to(tl.float32)
        acc += (xv * mv[:, None]) * wv[None, :]
    tl.store(
        y_ptr + b_x + t_off[:, None] * C + c[None, :],
        acc.to(y_ptr.dtype.element_ty),
        mask=tmask[:, None] & cmask[None, :],
    )


@triton.jit
def _dwconv1d_cl_bwd_x(
    gy_ptr,
    m_ptr,
    wt_ptr,
    gx_ptr,
    T_DIM,
    C,
    SPLIT_T,
    K: tl.constexpr,
    P: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    ti = tl.program_id(1).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
    c = tl.program_id(2).to(tl.int64) * BLOCK_C + tl.arange(0, BLOCK_C)
    tmask = ti < T_DIM
    cmask = c < C
    ti_in_ref = ti < SPLIT_T
    b_x = b * T_DIM * C
    mv = tl.load(m_ptr + b * T_DIM + tl.where(tmask, ti, 0), mask=tmask, other=0.0).to(tl.float32)
    acc = tl.zeros((BLOCK_T, BLOCK_C), dtype=tl.float32)
    for k in tl.static_range(K):
        to = ti - k + P
        to_ok = (to >= 0) & (to < T_DIM) & ((to < SPLIT_T) == ti_in_ref)
        to_safe = tl.where(to_ok, to, 0)
        gyv = tl.load(
            gy_ptr + b_x + to_safe[:, None] * C + c[None, :],
            mask=to_ok[:, None] & cmask[None, :],
            other=0.0,
        ).to(tl.float32)
        wv = tl.load(wt_ptr + k * C + c, mask=cmask, other=0.0).to(tl.float32)
        acc += gyv * wv[None, :]
    tl.store(
        gx_ptr + b_x + ti[:, None] * C + c[None, :],
        (acc * mv[:, None]).to(gx_ptr.dtype.element_ty),
        mask=tmask[:, None] & cmask[None, :],
    )


@triton.jit
def _dwconv1d_cl_bwd_w(
    gy_ptr,
    x_ptr,
    m_ptr,
    pdw_ptr,
    pdb_ptr,
    T_DIM,
    C,
    SPLIT_T,
    N_TTILES,
    K: tl.constexpr,
    P: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    bt = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1).to(tl.int64)
    c = tl.program_id(2).to(tl.int64) * BLOCK_C + tl.arange(0, BLOCK_C)
    b = bt // N_TTILES
    t_tile = bt % N_TTILES
    t_off = t_tile * BLOCK_T + tl.arange(0, BLOCK_T)
    tmask = t_off < T_DIM
    cmask = c < C
    t_in_ref = t_off < SPLIT_T
    b_x = b * T_DIM * C
    b_m = b * T_DIM

    t_safe = tl.where(tmask, t_off, 0)
    gyv = tl.load(
        gy_ptr + b_x + t_safe[:, None] * C + c[None, :],
        mask=tmask[:, None] & cmask[None, :],
        other=0.0,
    ).to(tl.float32)
    ti = t_off + k - P
    ti_ok = tmask & (ti >= 0) & (ti < T_DIM) & ((ti < SPLIT_T) == t_in_ref)
    ti_safe = tl.where(ti_ok, ti, 0)
    mv = tl.load(m_ptr + b_m + ti_safe, mask=ti_ok, other=0.0).to(tl.float32)
    xv = tl.load(
        x_ptr + b_x + ti_safe[:, None] * C + c[None, :],
        mask=ti_ok[:, None] & cmask[None, :],
        other=0.0,
    ).to(tl.float32)
    dw = tl.sum(gyv * (xv * mv[:, None]), axis=0)
    tl.store(pdw_ptr + (bt * K + k) * C + c, dw, mask=cmask)
    if HAS_BIAS:
        if k == 0:
            db = tl.sum(gyv, axis=0)
            tl.store(pdb_ptr + bt * C + c, db, mask=cmask)


class _FusedDWConv1dCL(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        mask: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        split_t: int = 0,
    ):
        x = x.contiguous()
        m = mask.contiguous()
        b, t, c = x.shape
        split_t = int(split_t)
        k = weight.shape[2]
        p = k // 2
        wt = weight.view(c, k).transpose(0, 1).contiguous()  # [K, C]
        has_bias = bias is not None
        bias_c = bias.contiguous() if has_bias else wt
        out_dtype = (
            torch.get_autocast_dtype(x.device.type)
            if torch.is_autocast_enabled(x.device.type)
            else x.dtype
        )
        y = torch.empty(x.shape, device=x.device, dtype=out_dtype)
        _dwconv1d_cl_fwd[(b, triton.cdiv(t, _BLOCK_DW_T), triton.cdiv(c, _BLOCK_DW_C))](
            x, m, wt, bias_c, y, t, c, split_t, K=k, P=p, HAS_BIAS=has_bias,
            BLOCK_T=_BLOCK_DW_T, BLOCK_C=_BLOCK_DW_C,
        )
        ctx.save_for_backward(x, m, wt)
        ctx.split_t = split_t
        ctx.has_bias = has_bias
        ctx.weight_shape = weight.shape
        ctx.weight_dtype = weight.dtype
        ctx.bias_dtype = bias.dtype if has_bias else None
        return y

    @staticmethod
    def backward(ctx, gy: torch.Tensor):
        x, m, wt = ctx.saved_tensors
        gy = gy.contiguous()
        b, t, c = x.shape
        split_t = ctx.split_t
        k = wt.shape[0]
        p = k // 2
        gx = torch.empty_like(x)
        _dwconv1d_cl_bwd_x[(b, triton.cdiv(t, _BLOCK_DW_T), triton.cdiv(c, _BLOCK_DW_C))](
            gy, m, wt, gx, t, c, split_t, K=k, P=p, BLOCK_T=_BLOCK_DW_T, BLOCK_C=_BLOCK_DW_C,
        )
        n_ttiles = triton.cdiv(t, _BLOCK_DW_WT)
        pdw = torch.empty((b * n_ttiles, k, c), device=x.device, dtype=torch.float32)
        pdb = torch.empty((b * n_ttiles, c), device=x.device, dtype=torch.float32) if ctx.has_bias else pdw
        _dwconv1d_cl_bwd_w[(b * n_ttiles, k, triton.cdiv(c, _BLOCK_DW_WC))](
            gy, x, m, pdw, pdb, t, c, split_t, n_ttiles, K=k, P=p, HAS_BIAS=ctx.has_bias,
            BLOCK_T=_BLOCK_DW_WT, BLOCK_C=_BLOCK_DW_WC,
        )
        dw = pdw.sum(dim=0).transpose(0, 1).contiguous().to(ctx.weight_dtype).view(ctx.weight_shape)
        db = pdb.sum(dim=0).to(ctx.bias_dtype) if ctx.has_bias else None
        return gx, None, dw, db, None


def dwconv1d_cl(
    x: torch.Tensor,
    mask: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    split_t: int = 0,
) -> torch.Tensor:
    return _FusedDWConv1dCL.apply(x, mask, weight, bias, int(split_t))


# ---------------------------------------------------------------------------
# 3. Fused AdaLN  (LayerNorm(x) + y * scale + shift, reading strided slices)
# ---------------------------------------------------------------------------


@triton.jit
def _adaln_fwd(
    x_ptr,
    sh_ptr,
    sc_ptr,
    y_ptr,
    mean_ptr,
    rstd_ptr,
    T_DIM,
    C,
    sh_sb,
    sh_st,
    sc_sb,
    sc_st,
    eps,
    BLOCK_C: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    t = tl.program_id(1).to(tl.int64)
    c = tl.arange(0, BLOCK_C)
    mask = c < C
    row = (b * T_DIM + t) * C
    xv = tl.load(x_ptr + row + c, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(xv, axis=0) / C
    xc = tl.where(mask, xv - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / C
    rstd = tl.math.rsqrt(var + eps)
    xn = xc * rstd
    sh = tl.load(sh_ptr + b * sh_sb + t * sh_st + c, mask=mask, other=0.0).to(tl.float32)
    sc = tl.load(sc_ptr + b * sc_sb + t * sc_st + c, mask=mask, other=0.0).to(tl.float32)
    yv = xn + xn * sc + sh
    tl.store(y_ptr + row + c, yv.to(y_ptr.dtype.element_ty), mask=mask)
    tl.store(mean_ptr + b * T_DIM + t, mean)
    tl.store(rstd_ptr + b * T_DIM + t, rstd)


@triton.jit
def _adaln_bwd(
    gy_ptr,
    x_ptr,
    sc_ptr,
    mean_ptr,
    rstd_ptr,
    gx_ptr,
    gsc_ptr,
    T_DIM,
    C,
    sc_sb,
    sc_st,
    BLOCK_C: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    t = tl.program_id(1).to(tl.int64)
    c = tl.arange(0, BLOCK_C)
    mask = c < C
    row = (b * T_DIM + t) * C
    gy = tl.load(gy_ptr + row + c, mask=mask, other=0.0).to(tl.float32)
    xv = tl.load(x_ptr + row + c, mask=mask, other=0.0).to(tl.float32)
    sc = tl.load(sc_ptr + b * sc_sb + t * sc_st + c, mask=mask, other=0.0).to(tl.float32)
    mean = tl.load(mean_ptr + b * T_DIM + t)
    rstd = tl.load(rstd_ptr + b * T_DIM + t)
    xn = tl.where(mask, (xv - mean) * rstd, 0.0)
    gxn = tl.where(mask, gy + gy * sc, 0.0)
    c1 = tl.sum(gxn, axis=0) / C
    c2 = tl.sum(gxn * xn, axis=0) / C
    gx = (gxn - c1 - xn * c2) * rstd
    tl.store(gx_ptr + row + c, gx.to(gx_ptr.dtype.element_ty), mask=mask)
    tl.store(gsc_ptr + row + c, (gy * xn).to(gsc_ptr.dtype.element_ty), mask=mask)


class _FusedAdaLN(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor, eps: float):
        x = x.contiguous()
        b, t, c = x.shape
        if shift.stride(-1) != 1:
            shift = shift.contiguous()
        if scale.stride(-1) != 1:
            scale = scale.contiguous()
        sh_t = shift.shape[1]
        sc_t = scale.shape[1]
        sh_st = shift.stride(1) if sh_t > 1 else 0
        sc_st = scale.stride(1) if sc_t > 1 else 0
        block_c = triton.next_power_of_2(c)
        y = torch.empty_like(x)
        mean = torch.empty((b, t), device=x.device, dtype=torch.float32)
        rstd = torch.empty((b, t), device=x.device, dtype=torch.float32)
        _adaln_fwd[(b, t)](
            x, shift, scale, y, mean, rstd, t, c,
            shift.stride(0), sh_st, scale.stride(0), sc_st,
            float(eps), BLOCK_C=block_c,
        )
        ctx.save_for_backward(x, scale, mean, rstd)
        ctx.meta = (sh_t, sc_t, scale.stride(0), sc_st, shift.dtype, scale.dtype, block_c)
        return y

    @staticmethod
    def backward(ctx, gy: torch.Tensor):
        x, scale, mean, rstd = ctx.saved_tensors
        sh_t, sc_t, sc_sb, sc_st, sh_dtype, sc_dtype, block_c = ctx.meta
        gy = gy.contiguous()
        b, t, c = x.shape
        gx = torch.empty_like(x)
        gsc_full = torch.empty((b, t, c), device=x.device, dtype=sc_dtype if sc_t > 1 else torch.float32)
        _adaln_bwd[(b, t)](
            gy, x, scale, mean, rstd, gx, gsc_full, t, c, sc_sb, sc_st, BLOCK_C=block_c
        )
        if sh_t > 1:
            gsh = gy.to(sh_dtype) if gy.dtype != sh_dtype else gy
        else:
            gsh = gy.float().sum(dim=1, keepdim=True).to(sh_dtype)
        gsc = gsc_full if sc_t > 1 else gsc_full.sum(dim=1, keepdim=True).to(sc_dtype)
        return gx, gsh, gsc, None


def adaln(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    return _FusedAdaLN.apply(x, shift, scale, eps)


# ---------------------------------------------------------------------------
# 4. Fused Gate + Residual + Mask  ((x + (y + gate * y)) * mask)
# ---------------------------------------------------------------------------


@triton.jit
def _gate_res_mask_fwd(
    x_ptr,
    y_ptr,
    g_ptr,
    m_ptr,
    o_ptr,
    T_DIM,
    C,
    g_sb,
    g_st,
    BLOCK_C: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    t = tl.program_id(1).to(tl.int64)
    c = tl.program_id(2) * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = c < C
    row = (b * T_DIM + t) * C
    mv = tl.load(m_ptr + b * T_DIM + t).to(tl.float32)
    xv = tl.load(x_ptr + row + c, mask=mask, other=0.0).to(tl.float32)
    yv = tl.load(y_ptr + row + c, mask=mask, other=0.0).to(tl.float32)
    gv = tl.load(g_ptr + b * g_sb + t * g_st + c, mask=mask, other=0.0).to(tl.float32)
    ov = (xv + yv + gv * yv) * mv
    tl.store(o_ptr + row + c, ov.to(o_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _gate_res_mask_bwd(
    go_ptr,
    y_ptr,
    g_ptr,
    m_ptr,
    gx_ptr,
    gy_ptr,
    gg_ptr,
    T_DIM,
    C,
    g_sb,
    g_st,
    BLOCK_C: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    t = tl.program_id(1).to(tl.int64)
    c = tl.program_id(2) * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = c < C
    row = (b * T_DIM + t) * C
    mv = tl.load(m_ptr + b * T_DIM + t).to(tl.float32)
    go = tl.load(go_ptr + row + c, mask=mask, other=0.0).to(tl.float32)
    yv = tl.load(y_ptr + row + c, mask=mask, other=0.0).to(tl.float32)
    gv = tl.load(g_ptr + b * g_sb + t * g_st + c, mask=mask, other=0.0).to(tl.float32)
    gom = go * mv
    tl.store(gx_ptr + row + c, gom.to(gx_ptr.dtype.element_ty), mask=mask)
    tl.store(gy_ptr + row + c, (gom + gom * gv).to(gy_ptr.dtype.element_ty), mask=mask)
    tl.store(gg_ptr + row + c, (gom * yv).to(gg_ptr.dtype.element_ty), mask=mask)


class _FusedGateResidualMask(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, y: torch.Tensor, gate: torch.Tensor, mask: torch.Tensor):
        x = x.contiguous()
        y = y.contiguous()
        m = mask.contiguous()
        if gate.stride(-1) != 1:
            gate = gate.contiguous()
        b, t, c = x.shape
        g_t = gate.shape[1]
        g_st = gate.stride(1) if g_t > 1 else 0
        out = torch.empty_like(x)
        _gate_res_mask_fwd[(b, t, triton.cdiv(c, _BLOCK_GRM))](
            x, y, gate, m, out, t, c, gate.stride(0), g_st, BLOCK_C=_BLOCK_GRM
        )
        ctx.save_for_backward(y, gate, m)
        ctx.meta = (g_t, gate.stride(0), g_st, x.dtype, gate.dtype)
        return out

    @staticmethod
    def backward(ctx, go: torch.Tensor):
        y, gate, m = ctx.saved_tensors
        g_t, g_sb, g_st, x_dtype, g_dtype = ctx.meta
        go = go.contiguous()
        b, t, c = y.shape
        gx = torch.empty((b, t, c), device=y.device, dtype=x_dtype)
        gy = torch.empty_like(y)
        gg_full = torch.empty((b, t, c), device=y.device, dtype=g_dtype if g_t > 1 else torch.float32)
        _gate_res_mask_bwd[(b, t, triton.cdiv(c, _BLOCK_GRM))](
            go, y, gate, m, gx, gy, gg_full, t, c, g_sb, g_st, BLOCK_C=_BLOCK_GRM
        )
        gg = gg_full if g_t > 1 else gg_full.sum(dim=1, keepdim=True).to(g_dtype)
        return gx, gy, gg, None


def gate_residual_mask(
    x: torch.Tensor, y: torch.Tensor, gate: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    return _FusedGateResidualMask.apply(x, y, gate, mask)


# ---------------------------------------------------------------------------
# 5. Fused 1D RoPE for (Q, K)  ([B, H, T, D] -> contiguous [B, H, T, D])
# ---------------------------------------------------------------------------


@triton.jit
def _rope_qk_kernel(
    q_ptr,
    k_ptr,
    qo_ptr,
    ko_ptr,
    q_sb,
    q_sh,
    q_st,
    k_sb,
    k_sh,
    k_st,
    H,
    T_DIM,
    D,
    POS_OFFSET,
    SIGN: tl.constexpr,
    HALF: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
):
    bh = tl.program_id(0).to(tl.int64)
    t = tl.program_id(1).to(tl.int64)
    b = bh // H
    h = bh % H
    i = tl.arange(0, BLOCK_HALF)
    mask = i < HALF
    inv_freq = tl.exp(-9.210340371976184 * i.to(tl.float32) / HALF)
    angle = (t + POS_OFFSET).to(tl.float32) * inv_freq
    c = libdevice.cos(angle)
    s = SIGN * libdevice.sin(angle)

    q_base = b * q_sb + h * q_sh + t * q_st
    k_base = b * k_sb + h * k_sh + t * k_st
    o_base = (bh * T_DIM + t) * D

    qe = tl.load(q_ptr + q_base + 2 * i, mask=mask, other=0.0).to(tl.float32)
    qo = tl.load(q_ptr + q_base + 2 * i + 1, mask=mask, other=0.0).to(tl.float32)
    tl.store(qo_ptr + o_base + 2 * i, (qe * c - qo * s).to(qo_ptr.dtype.element_ty), mask=mask)
    tl.store(qo_ptr + o_base + 2 * i + 1, (qe * s + qo * c).to(qo_ptr.dtype.element_ty), mask=mask)

    ke = tl.load(k_ptr + k_base + 2 * i, mask=mask, other=0.0).to(tl.float32)
    ko = tl.load(k_ptr + k_base + 2 * i + 1, mask=mask, other=0.0).to(tl.float32)
    tl.store(ko_ptr + o_base + 2 * i, (ke * c - ko * s).to(ko_ptr.dtype.element_ty), mask=mask)
    tl.store(ko_ptr + o_base + 2 * i + 1, (ke * s + ko * c).to(ko_ptr.dtype.element_ty), mask=mask)


class _FusedRoPEQK(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q: torch.Tensor, k: torch.Tensor, pos_offset: int = 0):
        if q.stride(-1) != 1:
            q = q.contiguous()
        if k.stride(-1) != 1:
            k = k.contiguous()
        b, h, t, d = q.shape
        pos_offset = int(pos_offset)
        half = d // 2
        block_half = triton.next_power_of_2(half)
        qo = torch.empty((b, h, t, d), device=q.device, dtype=q.dtype)
        ko = torch.empty((b, h, t, d), device=k.device, dtype=k.dtype)
        _rope_qk_kernel[(b * h, t)](
            q, k, qo, ko,
            q.stride(0), q.stride(1), q.stride(2),
            k.stride(0), k.stride(1), k.stride(2),
            h, t, d, pos_offset, SIGN=1.0, HALF=half, BLOCK_HALF=block_half,
        )
        ctx.meta = (half, block_half, pos_offset)
        return qo, ko

    @staticmethod
    def backward(ctx, gq: torch.Tensor, gk: torch.Tensor):
        half, block_half, pos_offset = ctx.meta
        if gq.stride(-1) != 1:
            gq = gq.contiguous()
        if gk.stride(-1) != 1:
            gk = gk.contiguous()
        b, h, t, d = gq.shape
        dq = torch.empty((b, h, t, d), device=gq.device, dtype=gq.dtype)
        dk = torch.empty((b, h, t, d), device=gk.device, dtype=gk.dtype)
        _rope_qk_kernel[(b * h, t)](
            gq, gk, dq, dk,
            gq.stride(0), gq.stride(1), gq.stride(2),
            gk.stride(0), gk.stride(1), gk.stride(2),
            h, t, d, pos_offset, SIGN=-1.0, HALF=half, BLOCK_HALF=block_half,
        )
        return dq, dk, None


def rope_qk(q: torch.Tensor, k: torch.Tensor, pos_offset: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    return _FusedRoPEQK.apply(q, k, int(pos_offset))


# ---------------------------------------------------------------------------
# 6. Fused Asymmetric RoPE FlashAttention-2 (with integrated mask & split_t)
#    q, k, v: [B, H, T, D] (may be strided QKV views with stride(-1) == 1)
#    valid:   [B, T] uint8/bool (1 = valid token, 0 = padded/dropped token)
#    split_t: 0 for standard self-attention, >0 for in-context [ref | target]
#             where ref [0:split_t) attends only to ref, and target [split_t:T)
#             attends to all valid [ref | target] tokens.
# ---------------------------------------------------------------------------


@triton.jit
def _rope_flash_attn_fwd(
    q_ptr,
    k_ptr,
    v_ptr,
    valid_ptr,
    o_ptr,
    lse_ptr,
    q_sb,
    q_sh,
    q_st,
    k_sb,
    k_sh,
    k_st,
    v_sb,
    v_sh,
    v_st,
    H,
    T_DIM,
    SPLIT_T,
    NUM_REF_Q,
    SM_SCALE,
    D: tl.constexpr,
    HALF: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    DOT_PREC: tl.constexpr,
):
    bh = tl.program_id(0).to(tl.int64)
    pid_m = tl.program_id(1).to(tl.int64)
    b = bh // H
    h = bh % H

    if pid_m < NUM_REF_Q:
        q_start = pid_m * BLOCK_M
        q_end = SPLIT_T
        k_end = SPLIT_T
    else:
        q_start = SPLIT_T + (pid_m - NUM_REF_Q) * BLOCK_M
        q_end = T_DIM
        k_end = T_DIM

    offs_m = q_start + tl.arange(0, BLOCK_M)
    m_mask = offs_m < q_end
    offs_h = tl.arange(0, BLOCK_HALF)
    h_mask = offs_h < HALF
    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < D

    inv_freq = tl.exp(-9.210340371976184 * offs_h.to(tl.float32) / HALF)
    ang_m = offs_m[:, None].to(tl.float32) * inv_freq[None, :]
    cos_m = libdevice.cos(ang_m)
    sin_m = libdevice.sin(ang_m)

    q_base = b * q_sb + h * q_sh
    q_ptrs = q_base + offs_m[:, None] * q_st
    qm = m_mask[:, None] & h_mask[None, :]
    qe = tl.load(q_ptr + q_ptrs + 2 * offs_h[None, :], mask=qm, other=0.0).to(tl.float32)
    qo = tl.load(q_ptr + q_ptrs + 2 * offs_h[None, :] + 1, mask=qm, other=0.0).to(tl.float32)
    dot_ty = q_ptr.dtype.element_ty
    qre = (qe * cos_m - qo * sin_m).to(dot_ty)
    qro = (qe * sin_m + qo * cos_m).to(dot_ty)

    m_i = tl.full((BLOCK_M,), -1e20, dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)

    k_base = b * k_sb + h * k_sh
    v_base = b * v_sb + h * v_sh
    valid_base = b * T_DIM

    for k_start in range(0, k_end, BLOCK_N):
        offs_n = k_start + tl.arange(0, BLOCK_N)
        n_mask = offs_n < k_end
        kv_valid = tl.load(valid_ptr + valid_base + offs_n, mask=n_mask, other=0) != 0
        k_ok = n_mask & kv_valid

        ang_n = offs_n[:, None].to(tl.float32) * inv_freq[None, :]
        cos_n = libdevice.cos(ang_n)
        sin_n = libdevice.sin(ang_n)

        k_ptrs = k_base + offs_n[:, None] * k_st
        km = k_ok[:, None] & h_mask[None, :]
        ke = tl.load(k_ptr + k_ptrs + 2 * offs_h[None, :], mask=km, other=0.0).to(tl.float32)
        ko = tl.load(k_ptr + k_ptrs + 2 * offs_h[None, :] + 1, mask=km, other=0.0).to(tl.float32)
        kre = (ke * cos_n - ko * sin_n).to(dot_ty)
        kro = (ke * sin_n + ko * cos_n).to(dot_ty)

        qk = (
            tl.dot(qre, tl.trans(kre), input_precision=DOT_PREC)
            + tl.dot(qro, tl.trans(kro), input_precision=DOT_PREC)
        ) * SM_SCALE
        qk = tl.where(k_ok[None, :], qk, -1e20)

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.where(k_ok[None, :], tl.exp(qk - m_ij[:, None]), 0.0)
        alpha = tl.where(l_i > 0.0, tl.exp(m_i - m_ij), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]

        v_ptrs = v_base + offs_n[:, None] * v_st + offs_d[None, :]
        v = tl.load(v_ptr + v_ptrs, mask=k_ok[:, None] & d_mask[None, :], other=0.0).to(dot_ty)
        acc += tl.dot(p.to(dot_ty), v, input_precision=DOT_PREC)
        m_i = m_ij

    has_k = l_i > 0.0
    l_safe = tl.where(has_k, l_i, 1.0)
    out_tile = tl.where(has_k[:, None], acc / l_safe[:, None], 0.0)
    lse_tile = tl.where(has_k, m_i + tl.log(l_safe), -1e9)

    o_base = bh * T_DIM * D
    tl.store(
        o_ptr + o_base + offs_m[:, None] * D + offs_d[None, :],
        out_tile.to(o_ptr.dtype.element_ty),
        mask=m_mask[:, None] & d_mask[None, :],
    )
    tl.store(lse_ptr + bh * T_DIM + offs_m, lse_tile, mask=m_mask)


@triton.jit
def _attn_bwd_delta(
    o_ptr,
    do_ptr,
    delta_ptr,
    T_DIM,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    bh = tl.program_id(0).to(tl.int64)
    pid_m = tl.program_id(1).to(tl.int64)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    m_mask = offs_m < T_DIM
    d_mask = offs_d < D
    base = bh * T_DIM * D + offs_m[:, None] * D + offs_d[None, :]
    ov = tl.load(o_ptr + base, mask=m_mask[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
    dov = tl.load(do_ptr + base, mask=m_mask[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
    delta = tl.sum(ov * dov, axis=1)
    tl.store(delta_ptr + bh * T_DIM + offs_m, delta, mask=m_mask)


@triton.jit
def _rope_flash_attn_bwd_dq(
    q_ptr,
    k_ptr,
    v_ptr,
    valid_ptr,
    do_ptr,
    lse_ptr,
    delta_ptr,
    dq_ptr,
    q_sb,
    q_sh,
    q_st,
    k_sb,
    k_sh,
    k_st,
    v_sb,
    v_sh,
    v_st,
    H,
    T_DIM,
    SPLIT_T,
    NUM_REF_Q,
    SM_SCALE,
    D: tl.constexpr,
    HALF: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    DOT_PREC: tl.constexpr,
):
    bh = tl.program_id(0).to(tl.int64)
    pid_m = tl.program_id(1).to(tl.int64)
    b = bh // H
    h = bh % H

    if pid_m < NUM_REF_Q:
        q_start = pid_m * BLOCK_M
        q_end = SPLIT_T
        k_end = SPLIT_T
    else:
        q_start = SPLIT_T + (pid_m - NUM_REF_Q) * BLOCK_M
        q_end = T_DIM
        k_end = T_DIM

    offs_m = q_start + tl.arange(0, BLOCK_M)
    m_mask = offs_m < q_end
    offs_h = tl.arange(0, BLOCK_HALF)
    h_mask = offs_h < HALF
    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < D

    inv_freq = tl.exp(-9.210340371976184 * offs_h.to(tl.float32) / HALF)
    ang_m = offs_m[:, None].to(tl.float32) * inv_freq[None, :]
    cos_m = libdevice.cos(ang_m)
    sin_m = libdevice.sin(ang_m)

    dot_ty = q_ptr.dtype.element_ty
    q_base = b * q_sb + h * q_sh
    q_ptrs = q_base + offs_m[:, None] * q_st
    qm = m_mask[:, None] & h_mask[None, :]
    qe = tl.load(q_ptr + q_ptrs + 2 * offs_h[None, :], mask=qm, other=0.0).to(tl.float32)
    qo = tl.load(q_ptr + q_ptrs + 2 * offs_h[None, :] + 1, mask=qm, other=0.0).to(tl.float32)
    qre = (qe * cos_m - qo * sin_m).to(dot_ty)
    qro = (qe * sin_m + qo * cos_m).to(dot_ty)

    do_base = bh * T_DIM * D
    do_t = tl.load(
        do_ptr + do_base + offs_m[:, None] * D + offs_d[None, :],
        mask=m_mask[:, None] & d_mask[None, :],
        other=0.0,
    ).to(dot_ty)
    lse = tl.load(lse_ptr + bh * T_DIM + offs_m, mask=m_mask, other=-1e9)
    delta = tl.load(delta_ptr + bh * T_DIM + offs_m, mask=m_mask, other=0.0)
    q_has = m_mask & (lse > -1e8)

    dqre = tl.zeros((BLOCK_M, BLOCK_HALF), dtype=tl.float32)
    dqro = tl.zeros((BLOCK_M, BLOCK_HALF), dtype=tl.float32)

    k_base = b * k_sb + h * k_sh
    v_base = b * v_sb + h * v_sh
    valid_base = b * T_DIM

    for k_start in range(0, k_end, BLOCK_N):
        offs_n = k_start + tl.arange(0, BLOCK_N)
        n_mask = offs_n < k_end
        kv_valid = tl.load(valid_ptr + valid_base + offs_n, mask=n_mask, other=0) != 0
        k_ok = n_mask & kv_valid

        ang_n = offs_n[:, None].to(tl.float32) * inv_freq[None, :]
        cos_n = libdevice.cos(ang_n)
        sin_n = libdevice.sin(ang_n)

        k_ptrs = k_base + offs_n[:, None] * k_st
        km = k_ok[:, None] & h_mask[None, :]
        ke = tl.load(k_ptr + k_ptrs + 2 * offs_h[None, :], mask=km, other=0.0).to(tl.float32)
        ko = tl.load(k_ptr + k_ptrs + 2 * offs_h[None, :] + 1, mask=km, other=0.0).to(tl.float32)
        kre = (ke * cos_n - ko * sin_n).to(dot_ty)
        kro = (ke * sin_n + ko * cos_n).to(dot_ty)

        qk = (
            tl.dot(qre, tl.trans(kre), input_precision=DOT_PREC)
            + tl.dot(qro, tl.trans(kro), input_precision=DOT_PREC)
        ) * SM_SCALE
        p_valid = k_ok[None, :] & q_has[:, None]
        p = tl.where(p_valid, tl.exp(tl.where(p_valid, qk - lse[:, None], -1e9)), 0.0)

        v_ptrs = v_base + offs_n[:, None] * v_st + offs_d[None, :]
        v = tl.load(v_ptr + v_ptrs, mask=k_ok[:, None] & d_mask[None, :], other=0.0).to(dot_ty)
        dp = tl.dot(do_t, tl.trans(v), input_precision=DOT_PREC)
        ds = (p * (dp - delta[:, None]) * SM_SCALE).to(dot_ty)

        dqre += tl.dot(ds, kre, input_precision=DOT_PREC)
        dqro += tl.dot(ds, kro, input_precision=DOT_PREC)

    dqe = dqre * cos_m + dqro * sin_m
    dqo = -dqre * sin_m + dqro * cos_m
    dq_base = bh * T_DIM * D + offs_m[:, None] * D
    tl.store(dq_ptr + dq_base + 2 * offs_h[None, :], dqe.to(dq_ptr.dtype.element_ty), mask=qm)
    tl.store(dq_ptr + dq_base + 2 * offs_h[None, :] + 1, dqo.to(dq_ptr.dtype.element_ty), mask=qm)


@triton.jit
def _rope_flash_attn_bwd_dkv(
    q_ptr,
    k_ptr,
    v_ptr,
    valid_ptr,
    do_ptr,
    lse_ptr,
    delta_ptr,
    dk_ptr,
    dv_ptr,
    q_sb,
    q_sh,
    q_st,
    k_sb,
    k_sh,
    k_st,
    v_sb,
    v_sh,
    v_st,
    H,
    T_DIM,
    SPLIT_T,
    NUM_REF_K,
    SM_SCALE,
    D: tl.constexpr,
    HALF: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    DOT_PREC: tl.constexpr,
):
    bh = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    b = bh // H
    h = bh % H

    if pid_n < NUM_REF_K:
        k_start = pid_n * BLOCK_N
        k_end = SPLIT_T
        q_loop_start = 0
    else:
        k_start = SPLIT_T + (pid_n - NUM_REF_K) * BLOCK_N
        k_end = T_DIM
        q_loop_start = SPLIT_T

    offs_n = k_start + tl.arange(0, BLOCK_N)
    n_mask = offs_n < k_end
    offs_h = tl.arange(0, BLOCK_HALF)
    h_mask = offs_h < HALF
    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < D

    kv_valid = tl.load(valid_ptr + b * T_DIM + offs_n, mask=n_mask, other=0) != 0
    k_ok = n_mask & kv_valid

    inv_freq = tl.exp(-9.210340371976184 * offs_h.to(tl.float32) / HALF)
    ang_n = offs_n[:, None].to(tl.float32) * inv_freq[None, :]
    cos_n = libdevice.cos(ang_n)
    sin_n = libdevice.sin(ang_n)

    dot_ty = k_ptr.dtype.element_ty
    k_base = b * k_sb + h * k_sh
    k_ptrs = k_base + offs_n[:, None] * k_st
    km = k_ok[:, None] & h_mask[None, :]
    ke = tl.load(k_ptr + k_ptrs + 2 * offs_h[None, :], mask=km, other=0.0).to(tl.float32)
    ko = tl.load(k_ptr + k_ptrs + 2 * offs_h[None, :] + 1, mask=km, other=0.0).to(tl.float32)
    kre = (ke * cos_n - ko * sin_n).to(dot_ty)
    kro = (ke * sin_n + ko * cos_n).to(dot_ty)

    v_base = b * v_sb + h * v_sh
    v = tl.load(
        v_ptr + v_base + offs_n[:, None] * v_st + offs_d[None, :],
        mask=k_ok[:, None] & d_mask[None, :],
        other=0.0,
    ).to(dot_ty)

    dkre = tl.zeros((BLOCK_N, BLOCK_HALF), dtype=tl.float32)
    dkro = tl.zeros((BLOCK_N, BLOCK_HALF), dtype=tl.float32)
    dv = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)

    q_base = b * q_sb + h * q_sh
    do_base = bh * T_DIM * D

    for q_start in range(q_loop_start, T_DIM, BLOCK_M):
        offs_m = q_start + tl.arange(0, BLOCK_M)
        m_mask = offs_m < T_DIM
        lse = tl.load(lse_ptr + bh * T_DIM + offs_m, mask=m_mask, other=-1e9)
        delta = tl.load(delta_ptr + bh * T_DIM + offs_m, mask=m_mask, other=0.0)
        q_has = m_mask & (lse > -1e8)

        ang_m = offs_m[:, None].to(tl.float32) * inv_freq[None, :]
        cos_m = libdevice.cos(ang_m)
        sin_m = libdevice.sin(ang_m)

        q_ptrs = q_base + offs_m[:, None] * q_st
        qm = m_mask[:, None] & h_mask[None, :]
        qe = tl.load(q_ptr + q_ptrs + 2 * offs_h[None, :], mask=qm, other=0.0).to(tl.float32)
        qo = tl.load(q_ptr + q_ptrs + 2 * offs_h[None, :] + 1, mask=qm, other=0.0).to(tl.float32)
        qre = (qe * cos_m - qo * sin_m).to(dot_ty)
        qro = (qe * sin_m + qo * cos_m).to(dot_ty)

        do_t = tl.load(
            do_ptr + do_base + offs_m[:, None] * D + offs_d[None, :],
            mask=m_mask[:, None] & d_mask[None, :],
            other=0.0,
        ).to(dot_ty)

        qk = (
            tl.dot(qre, tl.trans(kre), input_precision=DOT_PREC)
            + tl.dot(qro, tl.trans(kro), input_precision=DOT_PREC)
        ) * SM_SCALE
        p_valid = k_ok[None, :] & q_has[:, None]
        p = tl.where(p_valid, tl.exp(tl.where(p_valid, qk - lse[:, None], -1e9)), 0.0)

        dv += tl.dot(tl.trans(p.to(dot_ty)), do_t, input_precision=DOT_PREC)
        dp = tl.dot(do_t, tl.trans(v), input_precision=DOT_PREC)
        ds = (p * (dp - delta[:, None]) * SM_SCALE).to(dot_ty)
        dkre += tl.dot(tl.trans(ds), qre, input_precision=DOT_PREC)
        dkro += tl.dot(tl.trans(ds), qro, input_precision=DOT_PREC)

    dke = tl.where(k_ok[:, None], dkre * cos_n + dkro * sin_n, 0.0)
    dko = tl.where(k_ok[:, None], -dkre * sin_n + dkro * cos_n, 0.0)
    dv = tl.where(k_ok[:, None], dv, 0.0)

    out_base = bh * T_DIM * D + offs_n[:, None] * D
    nm_h = n_mask[:, None] & h_mask[None, :]
    tl.store(dk_ptr + out_base + 2 * offs_h[None, :], dke.to(dk_ptr.dtype.element_ty), mask=nm_h)
    tl.store(dk_ptr + out_base + 2 * offs_h[None, :] + 1, dko.to(dk_ptr.dtype.element_ty), mask=nm_h)
    tl.store(dv_ptr + out_base + offs_d[None, :], dv.to(dv_ptr.dtype.element_ty), mask=n_mask[:, None] & d_mask[None, :])


class _FusedRoPEFlashAttn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        valid: torch.Tensor,
        split_t: int = 0,
    ):
        if q.stride(-1) != 1:
            q = q.contiguous()
        if k.stride(-1) != 1:
            k = k.contiguous()
        if v.stride(-1) != 1:
            v = v.contiguous()
        valid_u8 = valid.to(torch.uint8).contiguous()
        b, h, t, d = q.shape
        split_t = int(split_t)
        half = d // 2
        block_d = max(16, triton.next_power_of_2(d))
        block_half = max(16, triton.next_power_of_2(half))
        block_m = 64 if d <= 128 else 32
        block_n = 32 if d >= 128 else 64
        dot_prec = "ieee" if q.dtype == torch.float32 else "tf32"
        sm_scale = d ** -0.5

        num_ref_q = triton.cdiv(split_t, block_m) if split_t > 0 else 0
        num_tgt_q = triton.cdiv(t - split_t, block_m) if t > split_t else 0
        out = torch.empty((b, h, t, d), device=q.device, dtype=q.dtype)
        lse = torch.empty((b, h, t), device=q.device, dtype=torch.float32)

        if num_ref_q + num_tgt_q > 0:
            _rope_flash_attn_fwd[(b * h, num_ref_q + num_tgt_q)](
                q, k, v, valid_u8, out, lse,
                q.stride(0), q.stride(1), q.stride(2),
                k.stride(0), k.stride(1), k.stride(2),
                v.stride(0), v.stride(1), v.stride(2),
                h, t, split_t, num_ref_q, sm_scale,
                D=d, HALF=half, BLOCK_M=block_m, BLOCK_N=block_n,
                BLOCK_D=block_d, BLOCK_HALF=block_half, DOT_PREC=dot_prec,
                num_warps=4, num_stages=2,
            )
        ctx.save_for_backward(q, k, v, valid_u8, out, lse)
        ctx.meta = (split_t, sm_scale, d, half, block_d, block_half, dot_prec)
        return out

    @staticmethod
    def backward(ctx, do: torch.Tensor):
        q, k, v, valid_u8, out, lse = ctx.saved_tensors
        split_t, sm_scale, d, half, block_d, block_half, dot_prec = ctx.meta
        do = do.contiguous()
        b, h, t, _ = q.shape

        delta = torch.empty((b, h, t), device=q.device, dtype=torch.float32)
        _attn_bwd_delta[(b * h, triton.cdiv(t, 64))](
            out, do, delta, t, D=d, BLOCK_M=64, BLOCK_D=block_d, num_warps=4,
        )

        bm_dq = 32
        bn_dq = 32
        num_ref_q = triton.cdiv(split_t, bm_dq) if split_t > 0 else 0
        num_tgt_q = triton.cdiv(t - split_t, bm_dq) if t > split_t else 0
        dq = torch.empty((b, h, t, d), device=q.device, dtype=q.dtype)
        if num_ref_q + num_tgt_q > 0:
            _rope_flash_attn_bwd_dq[(b * h, num_ref_q + num_tgt_q)](
                q, k, v, valid_u8, do, lse, delta, dq,
                q.stride(0), q.stride(1), q.stride(2),
                k.stride(0), k.stride(1), k.stride(2),
                v.stride(0), v.stride(1), v.stride(2),
                h, t, split_t, num_ref_q, sm_scale,
                D=d, HALF=half, BLOCK_M=bm_dq, BLOCK_N=bn_dq,
                BLOCK_D=block_d, BLOCK_HALF=block_half, DOT_PREC=dot_prec,
                num_warps=4, num_stages=2,
            )

        bm_dkv = 32
        bn_dkv = 32
        num_ref_k = triton.cdiv(split_t, bn_dkv) if split_t > 0 else 0
        num_tgt_k = triton.cdiv(t - split_t, bn_dkv) if t > split_t else 0
        dk = torch.empty((b, h, t, d), device=k.device, dtype=k.dtype)
        dv = torch.empty((b, h, t, d), device=v.device, dtype=v.dtype)
        if num_ref_k + num_tgt_k > 0:
            _rope_flash_attn_bwd_dkv[(b * h, num_ref_k + num_tgt_k)](
                q, k, v, valid_u8, do, lse, delta, dk, dv,
                q.stride(0), q.stride(1), q.stride(2),
                k.stride(0), k.stride(1), k.stride(2),
                v.stride(0), v.stride(1), v.stride(2),
                h, t, split_t, num_ref_k, sm_scale,
                D=d, HALF=half, BLOCK_M=bm_dkv, BLOCK_N=bn_dkv,
                BLOCK_D=block_d, BLOCK_HALF=block_half, DOT_PREC=dot_prec,
                num_warps=4, num_stages=2,
            )
        return dq, dk, dv, None, None


def rope_flash_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    valid: torch.Tensor,
    split_t: int = 0,
) -> torch.Tensor:
    return _FusedRoPEFlashAttn.apply(q, k, v, valid, int(split_t))


# ---------------------------------------------------------------------------
# 7. Fused SwiGLU  (x [..., 2C] -> silu(a) * b [..., C])  (Flow v4)
# ---------------------------------------------------------------------------


@triton.jit
def _swiglu_fwd(x_ptr, y_ptr, C, BLOCK: tl.constexpr):
    m = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = c < C
    x_row = m * (2 * C)
    a = tl.load(x_ptr + x_row + c, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(x_ptr + x_row + C + c, mask=mask, other=0.0).to(tl.float32)
    sig = tl.sigmoid(a)
    y = (a * sig) * b
    tl.store(y_ptr + m * C + c, y.to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _swiglu_bwd(gy_ptr, x_ptr, gx_ptr, C, BLOCK: tl.constexpr):
    m = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = c < C
    x_row = m * (2 * C)
    gy = tl.load(gy_ptr + m * C + c, mask=mask, other=0.0).to(tl.float32)
    a = tl.load(x_ptr + x_row + c, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(x_ptr + x_row + C + c, mask=mask, other=0.0).to(tl.float32)
    sig = tl.sigmoid(a)
    silu_a = a * sig
    ga = gy * b * (sig * (1.0 + a * (1.0 - sig)))
    gb = gy * silu_a
    tl.store(gx_ptr + x_row + c, ga.to(gx_ptr.dtype.element_ty), mask=mask)
    tl.store(gx_ptr + x_row + C + c, gb.to(gx_ptr.dtype.element_ty), mask=mask)


class _FusedSwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor):
        x = x.contiguous()
        c = x.shape[-1] // 2
        m = x.numel() // (2 * c)
        y = torch.empty((*x.shape[:-1], c), device=x.device, dtype=x.dtype)
        _swiglu_fwd[(m, triton.cdiv(c, _BLOCK_GLU))](x, y, c, BLOCK=_BLOCK_GLU)
        ctx.save_for_backward(x)
        return y

    @staticmethod
    def backward(ctx, gy: torch.Tensor):
        (x,) = ctx.saved_tensors
        gy = gy.contiguous()
        c = gy.shape[-1]
        m = gy.numel() // c
        gx = torch.empty_like(x)
        _swiglu_bwd[(m, triton.cdiv(c, _BLOCK_GLU))](gy, x, gx, c, BLOCK=_BLOCK_GLU)
        return gx


def swiglu(x: torch.Tensor) -> torch.Tensor:
    return _FusedSwiGLU.apply(x)


# ---------------------------------------------------------------------------
# 8. Fused Bounded RMS-AdaLN  (RMSNorm(x) * (1 + 2*tanh(0.5*(sc+osc))) + 4*tanh(0.25*(sh+osh)))
# ---------------------------------------------------------------------------


@triton.jit
def _rms_adaln_bounded_fwd(
    x_ptr,
    sh_ptr,
    sc_ptr,
    osh_ptr,
    osc_ptr,
    y_ptr,
    rstd_ptr,
    T_DIM,
    C,
    sh_sb,
    sh_st,
    sc_sb,
    sc_st,
    eps,
    BLOCK_C: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    t = tl.program_id(1).to(tl.int64)
    c = tl.arange(0, BLOCK_C)
    mask = c < C
    row = (b * T_DIM + t) * C
    xv = tl.load(x_ptr + row + c, mask=mask, other=0.0).to(tl.float32)
    ms = tl.sum(xv * xv, axis=0) / C
    rstd = tl.math.rsqrt(ms + eps)
    xn = xv * rstd
    sh = tl.load(sh_ptr + b * sh_sb + t * sh_st + c, mask=mask, other=0.0).to(tl.float32)
    osh = tl.load(osh_ptr + c, mask=mask, other=0.0).to(tl.float32)
    sc = tl.load(sc_ptr + b * sc_sb + t * sc_st + c, mask=mask, other=0.0).to(tl.float32)
    osc = tl.load(osc_ptr + c, mask=mask, other=0.0).to(tl.float32)
    sh_b = 4.0 * libdevice.tanh(0.25 * (sh + osh))
    sc_b = 2.0 * libdevice.tanh(0.5 * (sc + osc))
    yv = xn + xn * sc_b + sh_b
    tl.store(y_ptr + row + c, yv.to(y_ptr.dtype.element_ty), mask=mask)
    tl.store(rstd_ptr + b * T_DIM + t, rstd)


@triton.jit
def _rms_adaln_bounded_bwd(
    gy_ptr,
    x_ptr,
    sh_ptr,
    osh_ptr,
    sc_ptr,
    osc_ptr,
    rstd_ptr,
    gx_ptr,
    gsh_ptr,
    gsc_ptr,
    T_DIM,
    C,
    sh_sb,
    sh_st,
    sc_sb,
    sc_st,
    BLOCK_C: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    t = tl.program_id(1).to(tl.int64)
    c = tl.arange(0, BLOCK_C)
    mask = c < C
    row = (b * T_DIM + t) * C
    gy = tl.load(gy_ptr + row + c, mask=mask, other=0.0).to(tl.float32)
    xv = tl.load(x_ptr + row + c, mask=mask, other=0.0).to(tl.float32)
    sh = tl.load(sh_ptr + b * sh_sb + t * sh_st + c, mask=mask, other=0.0).to(tl.float32)
    osh = tl.load(osh_ptr + c, mask=mask, other=0.0).to(tl.float32)
    sc = tl.load(sc_ptr + b * sc_sb + t * sc_st + c, mask=mask, other=0.0).to(tl.float32)
    osc = tl.load(osc_ptr + c, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + b * T_DIM + t)
    xn = tl.where(mask, xv * rstd, 0.0)
    th_sh = libdevice.tanh(0.25 * (sh + osh))
    dsh_du = 1.0 - th_sh * th_sh
    th = libdevice.tanh(0.5 * (sc + osc))
    sc_b = 2.0 * th
    dsc_du = 1.0 - th * th
    gxn = tl.where(mask, gy + gy * sc_b, 0.0)
    c2 = tl.sum(gxn * xn, axis=0) / C
    gx = (gxn - xn * c2) * rstd
    gsh = gy * dsh_du
    gu = (gy * xn) * dsc_du
    tl.store(gx_ptr + row + c, gx.to(gx_ptr.dtype.element_ty), mask=mask)
    tl.store(gsh_ptr + row + c, gsh.to(gsh_ptr.dtype.element_ty), mask=mask)
    tl.store(gsc_ptr + row + c, gu.to(gsc_ptr.dtype.element_ty), mask=mask)


class _FusedRMSAdaLNBounded(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        shift: torch.Tensor,
        scale: torch.Tensor,
        off_shift: torch.Tensor,
        off_scale: torch.Tensor,
        eps: float,
    ):
        x = x.contiguous()
        b, t, c = x.shape
        if shift.stride(-1) != 1:
            shift = shift.contiguous()
        if scale.stride(-1) != 1:
            scale = scale.contiguous()
        off_shift = off_shift.contiguous()
        off_scale = off_scale.contiguous()
        sh_t = shift.shape[1]
        sc_t = scale.shape[1]
        sh_st = shift.stride(1) if sh_t > 1 else 0
        sc_st = scale.stride(1) if sc_t > 1 else 0
        block_c = triton.next_power_of_2(c)
        y = torch.empty_like(x)
        rstd = torch.empty((b, t), device=x.device, dtype=torch.float32)
        _rms_adaln_bounded_fwd[(b, t)](
            x, shift, scale, off_shift, off_scale, y, rstd, t, c,
            shift.stride(0), sh_st, scale.stride(0), sc_st,
            float(eps), BLOCK_C=block_c,
        )
        ctx.save_for_backward(x, shift, off_shift, scale, off_scale, rstd)
        ctx.meta = (
            sh_t, sc_t, shift.stride(0), sh_st, scale.stride(0), sc_st,
            shift.dtype, scale.dtype, off_shift.dtype, off_scale.dtype, block_c,
        )
        return y

    @staticmethod
    def backward(ctx, gy: torch.Tensor):
        x, shift, off_shift, scale, off_scale, rstd = ctx.saved_tensors
        sh_t, sc_t, sh_sb, sh_st, sc_sb, sc_st, sh_dtype, sc_dtype, osh_dtype, osc_dtype, block_c = ctx.meta
        gy = gy.contiguous()
        b, t, c = x.shape
        gx = torch.empty_like(x)
        gsh_full = torch.empty((b, t, c), device=x.device, dtype=sh_dtype if sh_t > 1 else torch.float32)
        gsc_full = torch.empty((b, t, c), device=x.device, dtype=sc_dtype if sc_t > 1 else torch.float32)
        _rms_adaln_bounded_bwd[(b, t)](
            gy, x, shift, off_shift, scale, off_scale, rstd, gx, gsh_full, gsc_full, t, c,
            sh_sb, sh_st, sc_sb, sc_st, BLOCK_C=block_c,
        )
        g_osh = gsh_full.sum(dim=(0, 1), dtype=torch.float32).to(osh_dtype)
        g_osc = gsc_full.sum(dim=(0, 1), dtype=torch.float32).to(osc_dtype)
        gsh = gsh_full if sh_t > 1 else gsh_full.sum(dim=1, keepdim=True).to(sh_dtype)
        gsc = gsc_full if sc_t > 1 else gsc_full.sum(dim=1, keepdim=True).to(sc_dtype)
        return gx, gsh, gsc, g_osh, g_osc, None


def rms_adaln_bounded(
    x: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    off_shift: torch.Tensor,
    off_scale: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    return _FusedRMSAdaLNBounded.apply(x, shift, scale, off_shift, off_scale, float(eps))


# ---------------------------------------------------------------------------
# 9. Fused Bounded Gate + Residual + Mask  ((x + y * (1 + tanh(g+og))) * m)
# ---------------------------------------------------------------------------


@triton.jit
def _gate_res_mask_bounded_fwd(
    x_ptr,
    y_ptr,
    g_ptr,
    og_ptr,
    m_ptr,
    o_ptr,
    T_DIM,
    C,
    g_sb,
    g_st,
    BLOCK_C: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    t = tl.program_id(1).to(tl.int64)
    c = tl.program_id(2) * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = c < C
    row = (b * T_DIM + t) * C
    mv = tl.load(m_ptr + b * T_DIM + t).to(tl.float32)
    xv = tl.load(x_ptr + row + c, mask=mask, other=0.0).to(tl.float32)
    yv = tl.load(y_ptr + row + c, mask=mask, other=0.0).to(tl.float32)
    gv = tl.load(g_ptr + b * g_sb + t * g_st + c, mask=mask, other=0.0).to(tl.float32)
    og = tl.load(og_ptr + c, mask=mask, other=0.0).to(tl.float32)
    gb = libdevice.tanh(gv + og)
    ov = (xv + yv + gb * yv) * mv
    tl.store(o_ptr + row + c, ov.to(o_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _gate_res_mask_bounded_bwd(
    go_ptr,
    y_ptr,
    g_ptr,
    og_ptr,
    m_ptr,
    gx_ptr,
    gy_ptr,
    gg_ptr,
    T_DIM,
    C,
    g_sb,
    g_st,
    BLOCK_C: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    t = tl.program_id(1).to(tl.int64)
    c = tl.program_id(2) * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = c < C
    row = (b * T_DIM + t) * C
    mv = tl.load(m_ptr + b * T_DIM + t).to(tl.float32)
    go = tl.load(go_ptr + row + c, mask=mask, other=0.0).to(tl.float32)
    yv = tl.load(y_ptr + row + c, mask=mask, other=0.0).to(tl.float32)
    gv = tl.load(g_ptr + b * g_sb + t * g_st + c, mask=mask, other=0.0).to(tl.float32)
    og = tl.load(og_ptr + c, mask=mask, other=0.0).to(tl.float32)
    th = libdevice.tanh(gv + og)
    gb = th
    dg_du = 1.0 - th * th
    gom = go * mv
    tl.store(gx_ptr + row + c, gom.to(gx_ptr.dtype.element_ty), mask=mask)
    tl.store(gy_ptr + row + c, (gom + gom * gb).to(gy_ptr.dtype.element_ty), mask=mask)
    tl.store(gg_ptr + row + c, ((gom * yv) * dg_du).to(gg_ptr.dtype.element_ty), mask=mask)


class _FusedGateResidualMaskBounded(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        y: torch.Tensor,
        gate: torch.Tensor,
        off_gate: torch.Tensor,
        mask: torch.Tensor,
    ):
        x = x.contiguous()
        y = y.contiguous()
        m = mask.contiguous()
        if gate.stride(-1) != 1:
            gate = gate.contiguous()
        off_gate = off_gate.contiguous()
        b, t, c = x.shape
        g_t = gate.shape[1]
        g_st = gate.stride(1) if g_t > 1 else 0
        out = torch.empty_like(x)
        _gate_res_mask_bounded_fwd[(b, t, triton.cdiv(c, _BLOCK_GRM))](
            x, y, gate, off_gate, m, out, t, c, gate.stride(0), g_st, BLOCK_C=_BLOCK_GRM
        )
        ctx.save_for_backward(y, gate, off_gate, m)
        ctx.meta = (g_t, gate.stride(0), g_st, x.dtype, gate.dtype, off_gate.dtype)
        return out

    @staticmethod
    def backward(ctx, go: torch.Tensor):
        y, gate, off_gate, m = ctx.saved_tensors
        g_t, g_sb, g_st, x_dtype, g_dtype, og_dtype = ctx.meta
        go = go.contiguous()
        b, t, c = y.shape
        gx = torch.empty((b, t, c), device=y.device, dtype=x_dtype)
        gy = torch.empty_like(y)
        gg_full = torch.empty((b, t, c), device=y.device, dtype=g_dtype if g_t > 1 else torch.float32)
        _gate_res_mask_bounded_bwd[(b, t, triton.cdiv(c, _BLOCK_GRM))](
            go, y, gate, off_gate, m, gx, gy, gg_full, t, c, g_sb, g_st, BLOCK_C=_BLOCK_GRM
        )
        g_og = gg_full.sum(dim=(0, 1), dtype=torch.float32).to(og_dtype)
        gg = gg_full if g_t > 1 else gg_full.sum(dim=1, keepdim=True).to(g_dtype)
        return gx, gy, gg, g_og, None


def gate_residual_mask_bounded(
    x: torch.Tensor,
    y: torch.Tensor,
    gate: torch.Tensor,
    off_gate: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    return _FusedGateResidualMaskBounded.apply(x, y, gate, off_gate, mask)
