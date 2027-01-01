"""Triton kernels for Nagi-STFT, Nagi-STFT-VAE, and SpectralDiscriminator.

Fuses the memory-bandwidth-bound elementwise, normalization, reflect-padded
depthwise 2D, complex spectrogram, DDSP mixing, cycle-modulated noise, and
phase-relation paths so eager PyTorch runs fast with low activation VRAM and
no ``torch.compile`` dependency. Every entry point falls back transparently
when called on CPU or when Triton is unavailable.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

BLOCK_S = 256
BLOCK_T = 256
BLOCK_E = 256


# ---------------------------------------------------------------------------
# 1. Fused RMSNorm2d  ([B, C, H, W], C <= 64)
# ---------------------------------------------------------------------------


@triton.jit
def _rmsnorm2d_fwd(
    x_ptr,
    g_ptr,
    y_ptr,
    rstd_ptr,
    S,
    eps,
    C: tl.constexpr,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    s = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = s < S
    base = b * C * S
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for c in tl.static_range(C):
        xv = tl.load(x_ptr + base + c * S + s, mask=mask, other=0.0).to(tl.float32)
        acc += xv * xv
    rstd = tl.math.rsqrt(acc * (1.0 / C) + eps)
    tl.store(rstd_ptr + b * S + s, rstd, mask=mask)
    for c in tl.static_range(C):
        xv = tl.load(x_ptr + base + c * S + s, mask=mask, other=0.0).to(tl.float32)
        gv = tl.load(g_ptr + c).to(tl.float32)
        yv = xv * rstd * gv
        tl.store(y_ptr + base + c * S + s, yv.to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _rmsnorm2d_bwd(
    gy_ptr,
    x_ptr,
    g_ptr,
    rstd_ptr,
    gx_ptr,
    pdg_ptr,
    S,
    N_TILES,
    C: tl.constexpr,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    s = tile * BLOCK + tl.arange(0, BLOCK)
    mask = s < S
    base = b * C * S
    rstd = tl.load(rstd_ptr + b * S + s, mask=mask, other=0.0)
    dot = tl.zeros((BLOCK,), dtype=tl.float32)
    for c in tl.static_range(C):
        xv = tl.load(x_ptr + base + c * S + s, mask=mask, other=0.0).to(tl.float32)
        gyv = tl.load(gy_ptr + base + c * S + s, mask=mask, other=0.0).to(tl.float32)
        gv = tl.load(g_ptr + c).to(tl.float32)
        dot += gyv * gv * xv
    scale = dot * (rstd * rstd * (1.0 / C))
    pdg_row = (b * N_TILES + tile) * C
    for c in tl.static_range(C):
        xv = tl.load(x_ptr + base + c * S + s, mask=mask, other=0.0).to(tl.float32)
        gyv = tl.load(gy_ptr + base + c * S + s, mask=mask, other=0.0).to(tl.float32)
        gv = tl.load(g_ptr + c).to(tl.float32)
        gxv = rstd * (gyv * gv - xv * scale)
        tl.store(gx_ptr + base + c * S + s, gxv.to(gx_ptr.dtype.element_ty), mask=mask)
        dg_c = tl.sum(tl.where(mask, gyv * xv * rstd, 0.0), axis=0)
        tl.store(pdg_ptr + pdg_row + c, dg_c)


class _FusedRMSNorm2d(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, gamma: torch.Tensor, eps: float):
        x = x.contiguous()
        gamma_f = gamma.float().contiguous()
        b, c, h, w = x.shape
        s = h * w
        y = torch.empty_like(x)
        rstd = torch.empty((b, 1, h, w), device=x.device, dtype=torch.float32)
        n_tiles = triton.cdiv(s, BLOCK_S)
        _rmsnorm2d_fwd[(b, n_tiles)](x, gamma_f, y, rstd, s, float(eps), C=c, BLOCK=BLOCK_S)
        ctx.save_for_backward(x, gamma_f, rstd)
        ctx.gamma_dtype = gamma.dtype
        return y

    @staticmethod
    def backward(ctx, gy: torch.Tensor):
        x, gamma_f, rstd = ctx.saved_tensors
        gy = gy.contiguous()
        b, c, h, w = x.shape
        s = h * w
        n_tiles = triton.cdiv(s, BLOCK_S)
        gx = torch.empty_like(x)
        pdg = torch.empty((b * n_tiles, c), device=x.device, dtype=torch.float32)
        _rmsnorm2d_bwd[(b, n_tiles)](gy, x, gamma_f, rstd, gx, pdg, s, n_tiles, C=c, BLOCK=BLOCK_S)
        dg = pdg.sum(dim=0).to(ctx.gamma_dtype)
        return gx, dg, None


def rmsnorm2d(x: torch.Tensor, gamma: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return _FusedRMSNorm2d.apply(x, gamma, eps)


# ---------------------------------------------------------------------------
# 2. Fused Reflect-Padded Separable Depthwise Conv2d (along F and along T)
# ---------------------------------------------------------------------------


@triton.jit
def _dwconv_f_reflect_fwd(
    x_ptr,
    w_ptr,
    y_ptr,
    F_DIM,
    T_DIM,
    C,
    K: tl.constexpr,
    P: tl.constexpr,
    BLOCK: tl.constexpr,
):
    bc = tl.program_id(0).to(tl.int64)
    f = tl.program_id(1).to(tl.int64)
    t = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    mask = t < T_DIM
    c = bc % C
    plane = bc * F_DIM * T_DIM
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for k in tl.static_range(K):
        idx = f + k - P
        rf = tl.where(idx < 0, -idx, tl.where(idx >= F_DIM, 2 * (F_DIM - 1) - idx, idx))
        xv = tl.load(x_ptr + plane + rf * T_DIM + t, mask=mask, other=0.0).to(tl.float32)
        wv = tl.load(w_ptr + c * K + k).to(tl.float32)
        acc += xv * wv
    tl.store(y_ptr + plane + f * T_DIM + t, acc.to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _dwconv_f_reflect_bwd(
    gy_ptr,
    x_ptr,
    w_ptr,
    gx_ptr,
    pdw_ptr,
    F_DIM,
    T_DIM,
    C,
    N_TILES,
    K: tl.constexpr,
    P: tl.constexpr,
    BLOCK: tl.constexpr,
):
    bc = tl.program_id(0).to(tl.int64)
    f = tl.program_id(1).to(tl.int64)
    tile = tl.program_id(2).to(tl.int64)
    t = tile * BLOCK + tl.arange(0, BLOCK)
    mask = t < T_DIM
    c = bc % C
    plane = bc * F_DIM * T_DIM
    gy_cur = tl.load(gy_ptr + plane + f * T_DIM + t, mask=mask, other=0.0).to(tl.float32)
    dx_acc = tl.zeros((BLOCK,), dtype=tl.float32)
    pdw_base = ((bc * F_DIM + f) * N_TILES + tile) * K
    for k in tl.static_range(K):
        wv = tl.load(w_ptr + c * K + k).to(tl.float32)
        # dw contribution from output row f: gy[f] * x[reflect(f + k - P)]
        idx_r = f + k - P
        rf = tl.where(idx_r < 0, -idx_r, tl.where(idx_r >= F_DIM, 2 * (F_DIM - 1) - idx_r, idx_r))
        xv_r = tl.load(x_ptr + plane + rf * T_DIM + t, mask=mask, other=0.0).to(tl.float32)
        tl.store(pdw_ptr + pdw_base + k, tl.sum(tl.where(mask, gy_cur * xv_r, 0.0), axis=0))

        # dx contribution to input row f from direct + left-reflect + right-reflect outputs
        i0 = f - k + P
        m0 = mask & (i0 >= 0) & (i0 < F_DIM)
        dx_acc += wv * tl.load(gy_ptr + plane + tl.where(m0, i0, 0) * T_DIM + t, mask=m0, other=0.0).to(tl.float32)

        if f >= 1:
            if f <= P:
                i1 = P - k - f
                m1 = mask & (i1 >= 0) & (i1 < F_DIM)
                dx_acc += wv * tl.load(gy_ptr + plane + tl.where(m1, i1, 0) * T_DIM + t, mask=m1, other=0.0).to(
                    tl.float32
                )
        if f >= F_DIM - 1 - P:
            if f <= F_DIM - 2:
                i2 = 2 * (F_DIM - 1) - f - k + P
                m2 = mask & (i2 >= 0) & (i2 < F_DIM)
                dx_acc += wv * tl.load(gy_ptr + plane + tl.where(m2, i2, 0) * T_DIM + t, mask=m2, other=0.0).to(
                    tl.float32
                )

    tl.store(gx_ptr + plane + f * T_DIM + t, dx_acc.to(gx_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _dwconv_t_reflect_fwd(
    x_ptr,
    w_ptr,
    y_ptr,
    F_DIM,
    T_DIM,
    C,
    K: tl.constexpr,
    P: tl.constexpr,
    BLOCK: tl.constexpr,
):
    bcf = tl.program_id(0).to(tl.int64)
    t = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = t < T_DIM
    c = (bcf // F_DIM) % C
    row = bcf * T_DIM
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for k in tl.static_range(K):
        idx = t + k - P
        rt = tl.where(idx < 0, -idx, tl.where(idx >= T_DIM, 2 * (T_DIM - 1) - idx, idx))
        xv = tl.load(x_ptr + row + rt, mask=mask, other=0.0).to(tl.float32)
        wv = tl.load(w_ptr + c * K + k).to(tl.float32)
        acc += xv * wv
    tl.store(y_ptr + row + t, acc.to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _dwconv_t_reflect_bwd(
    gy_ptr,
    x_ptr,
    w_ptr,
    gx_ptr,
    pdw_ptr,
    F_DIM,
    T_DIM,
    C,
    N_TILES,
    K: tl.constexpr,
    P: tl.constexpr,
    BLOCK: tl.constexpr,
):
    bcf = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    t = tile * BLOCK + tl.arange(0, BLOCK)
    mask = t < T_DIM
    c = (bcf // F_DIM) % C
    row = bcf * T_DIM
    gy_cur = tl.load(gy_ptr + row + t, mask=mask, other=0.0).to(tl.float32)
    dx_acc = tl.zeros((BLOCK,), dtype=tl.float32)
    pdw_base = (bcf * N_TILES + tile) * K
    for k in tl.static_range(K):
        wv = tl.load(w_ptr + c * K + k).to(tl.float32)
        # dw contribution
        idx_r = t + k - P
        rt = tl.where(idx_r < 0, -idx_r, tl.where(idx_r >= T_DIM, 2 * (T_DIM - 1) - idx_r, idx_r))
        xv_r = tl.load(x_ptr + row + rt, mask=mask, other=0.0).to(tl.float32)
        tl.store(pdw_ptr + pdw_base + k, tl.sum(tl.where(mask, gy_cur * xv_r, 0.0), axis=0))

        # dx contribution: direct + left-reflect + right-reflect
        i0 = t - k + P
        m0 = mask & (i0 >= 0) & (i0 < T_DIM)
        dx_acc += wv * tl.load(gy_ptr + row + tl.where(m0, i0, 0), mask=m0, other=0.0).to(tl.float32)

        i1 = P - k - t
        m1 = mask & (t >= 1) & (t <= P) & (i1 >= 0) & (i1 < T_DIM)
        dx_acc += wv * tl.load(gy_ptr + row + tl.where(m1, i1, 0), mask=m1, other=0.0).to(tl.float32)

        i2 = 2 * (T_DIM - 1) - t - k + P
        m2 = mask & (t >= T_DIM - 1 - P) & (t <= T_DIM - 2) & (i2 >= 0) & (i2 < T_DIM)
        dx_acc += wv * tl.load(gy_ptr + row + tl.where(m2, i2, 0), mask=m2, other=0.0).to(tl.float32)

    tl.store(gx_ptr + row + t, dx_acc.to(gx_ptr.dtype.element_ty), mask=mask)


class _FusedDWConvFReflect(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor):
        x = x.contiguous()
        w = weight.view(weight.shape[0], weight.shape[2]).contiguous()
        b, c, f_dim, t_dim = x.shape
        k = w.shape[1]
        p = k // 2
        y = torch.empty_like(x)
        n_tiles = triton.cdiv(t_dim, BLOCK_T)
        _dwconv_f_reflect_fwd[(b * c, f_dim, n_tiles)](
            x, w, y, f_dim, t_dim, c, K=k, P=p, BLOCK=BLOCK_T
        )
        ctx.save_for_backward(x, w)
        ctx.weight_shape = weight.shape
        ctx.weight_dtype = weight.dtype
        return y

    @staticmethod
    def backward(ctx, gy: torch.Tensor):
        x, w = ctx.saved_tensors
        gy = gy.contiguous()
        b, c, f_dim, t_dim = x.shape
        k = w.shape[1]
        p = k // 2
        n_tiles = triton.cdiv(t_dim, BLOCK_T)
        gx = torch.empty_like(x)
        pdw = torch.empty((b, c, f_dim * n_tiles, k), device=x.device, dtype=torch.float32)
        _dwconv_f_reflect_bwd[(b * c, f_dim, n_tiles)](
            gy, x, w, gx, pdw, f_dim, t_dim, c, n_tiles, K=k, P=p, BLOCK=BLOCK_T
        )
        dw = pdw.sum(dim=(0, 2)).to(ctx.weight_dtype).view(ctx.weight_shape)
        return gx, dw


class _FusedDWConvTReflect(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor):
        x = x.contiguous()
        w = weight.view(weight.shape[0], weight.shape[3]).contiguous()
        b, c, f_dim, t_dim = x.shape
        k = w.shape[1]
        p = k // 2
        y = torch.empty_like(x)
        n_tiles = triton.cdiv(t_dim, BLOCK_T)
        _dwconv_t_reflect_fwd[(b * c * f_dim, n_tiles)](
            x, w, y, f_dim, t_dim, c, K=k, P=p, BLOCK=BLOCK_T
        )
        ctx.save_for_backward(x, w)
        ctx.weight_shape = weight.shape
        ctx.weight_dtype = weight.dtype
        return y

    @staticmethod
    def backward(ctx, gy: torch.Tensor):
        x, w = ctx.saved_tensors
        gy = gy.contiguous()
        b, c, f_dim, t_dim = x.shape
        k = w.shape[1]
        p = k // 2
        n_tiles = triton.cdiv(t_dim, BLOCK_T)
        gx = torch.empty_like(x)
        pdw = torch.empty((b, c, f_dim * n_tiles, k), device=x.device, dtype=torch.float32)
        _dwconv_t_reflect_bwd[(b * c * f_dim, n_tiles)](
            gy, x, w, gx, pdw, f_dim, t_dim, c, n_tiles, K=k, P=p, BLOCK=BLOCK_T
        )
        dw = pdw.sum(dim=(0, 2)).to(ctx.weight_dtype).view(ctx.weight_shape)
        return gx, dw


def dwconv_f_reflect(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return _FusedDWConvFReflect.apply(x, weight)


def dwconv_t_reflect(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return _FusedDWConvTReflect.apply(x, weight)


# ---------------------------------------------------------------------------
# 3. Fused Residual LayerScale  (x + gamma * y)
# ---------------------------------------------------------------------------


@triton.jit
def _res_scale_fwd(x_ptr, y_ptr, g_ptr, out_ptr, S, C, BLOCK: tl.constexpr):
    bc = tl.program_id(0).to(tl.int64)
    s = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = s < S
    c = bc % C
    row = bc * S
    xv = tl.load(x_ptr + row + s, mask=mask, other=0.0).to(tl.float32)
    yv = tl.load(y_ptr + row + s, mask=mask, other=0.0).to(tl.float32)
    gv = tl.load(g_ptr + c).to(tl.float32)
    ov = xv + gv * yv
    tl.store(out_ptr + row + s, ov.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _res_scale_bwd(go_ptr, y_ptr, g_ptr, gy_ptr, pdg_ptr, S, C, N_TILES, BLOCK: tl.constexpr):
    bc = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    s = tile * BLOCK + tl.arange(0, BLOCK)
    mask = s < S
    c = bc % C
    row = bc * S
    gov = tl.load(go_ptr + row + s, mask=mask, other=0.0).to(tl.float32)
    yv = tl.load(y_ptr + row + s, mask=mask, other=0.0).to(tl.float32)
    gv = tl.load(g_ptr + c).to(tl.float32)
    tl.store(gy_ptr + row + s, (gov * gv).to(gy_ptr.dtype.element_ty), mask=mask)
    tl.store(pdg_ptr + bc * N_TILES + tile, tl.sum(tl.where(mask, gov * yv, 0.0), axis=0))


class _FusedResidualScale(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, y: torch.Tensor, gamma: torch.Tensor):
        x = x.contiguous()
        y = y.contiguous()
        g = gamma.view(-1).contiguous()
        b, c, h, w = x.shape
        s = h * w
        out = torch.empty_like(x)
        n_tiles = triton.cdiv(s, BLOCK_S)
        _res_scale_fwd[(b * c, n_tiles)](x, y, g, out, s, c, BLOCK=BLOCK_S)
        ctx.save_for_backward(y, g)
        ctx.gamma_shape = gamma.shape
        ctx.gamma_dtype = gamma.dtype
        return out

    @staticmethod
    def backward(ctx, go: torch.Tensor):
        y, g = ctx.saved_tensors
        go = go.contiguous()
        b, c, h, w = y.shape
        s = h * w
        n_tiles = triton.cdiv(s, BLOCK_S)
        gy = torch.empty_like(y)
        pdg = torch.empty((b, c, n_tiles), device=y.device, dtype=torch.float32)
        _res_scale_bwd[(b * c, n_tiles)](go, y, g, gy, pdg, s, c, n_tiles, BLOCK=BLOCK_S)
        dg = pdg.sum(dim=(0, 2)).to(ctx.gamma_dtype).view(ctx.gamma_shape)
        # dx == go directly (zero-copy!).
        return go, gy, dg


def residual_scale(x: torch.Tensor, y: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
    return _FusedResidualScale.apply(x, y, gamma)


# ---------------------------------------------------------------------------
# 4. Fused Refiner2D Input Planes & Output Complex Modulation
# ---------------------------------------------------------------------------


@triton.jit
def _refiner_input_fwd(
    hr_ptr,
    hi_ptr,
    nr_ptr,
    ni_ptr,
    pr_ptr,
    pi_ptr,
    out_ptr,
    S,
    exp_pow,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    s = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = s < S
    src = b * S + s
    hr = tl.load(hr_ptr + src, mask=mask, other=0.0)
    hi = tl.load(hi_ptr + src, mask=mask, other=0.0)
    nr = tl.load(nr_ptr + src, mask=mask, other=0.0)
    ni = tl.load(ni_ptr + src, mask=mask, other=0.0)
    pr = tl.load(pr_ptr + src, mask=mask, other=0.0)
    pi = tl.load(pi_ptr + src, mask=mask, other=0.0)

    hm = tl.maximum(libdevice.hypot(hr, hi), 1e-7)
    hs = libdevice.pow(hm, exp_pow)
    nm = tl.maximum(libdevice.hypot(nr, ni), 1e-7)
    ns = libdevice.pow(nm, exp_pow)
    pm = tl.maximum(libdevice.hypot(pr, pi), 1e-5)

    dst = b * 5 * S
    tl.store(out_ptr + dst + 0 * S + s, hr * hs, mask=mask)
    tl.store(out_ptr + dst + 1 * S + s, hi * hs, mask=mask)
    tl.store(out_ptr + dst + 2 * S + s, nr * ns, mask=mask)
    tl.store(out_ptr + dst + 3 * S + s, ni * ns, mask=mask)
    tl.store(out_ptr + dst + 4 * S + s, tl.log(pm), mask=mask)


@triton.jit
def _refiner_input_bwd(
    go_ptr,
    hr_ptr,
    hi_ptr,
    nr_ptr,
    ni_ptr,
    pr_ptr,
    pi_ptr,
    ghr_ptr,
    ghi_ptr,
    gnr_ptr,
    gni_ptr,
    gpr_ptr,
    gpi_ptr,
    S,
    exp_pow,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    s = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = s < S
    src = b * S + s
    dst = b * 5 * S

    g0 = tl.load(go_ptr + dst + 0 * S + s, mask=mask, other=0.0)
    g1 = tl.load(go_ptr + dst + 1 * S + s, mask=mask, other=0.0)
    g2 = tl.load(go_ptr + dst + 2 * S + s, mask=mask, other=0.0)
    g3 = tl.load(go_ptr + dst + 3 * S + s, mask=mask, other=0.0)
    g4 = tl.load(go_ptr + dst + 4 * S + s, mask=mask, other=0.0)

    hr = tl.load(hr_ptr + src, mask=mask, other=0.0)
    hi = tl.load(hi_ptr + src, mask=mask, other=0.0)
    nr = tl.load(nr_ptr + src, mask=mask, other=0.0)
    ni = tl.load(ni_ptr + src, mask=mask, other=0.0)
    pr = tl.load(pr_ptr + src, mask=mask, other=0.0)
    pi = tl.load(pi_ptr + src, mask=mask, other=0.0)

    # h_in = h * clamp(|h|, 1e-7)^exp_pow
    hm_raw = libdevice.hypot(hr, hi)
    hm = tl.maximum(hm_raw, 1e-7)
    hs = libdevice.pow(hm, exp_pow)
    h_act = hm_raw > 1e-7
    h_dot = (g0 * hr + g1 * hi) * hs * exp_pow / (hm * hm)
    h_dot = tl.where(h_act, h_dot, 0.0)
    tl.store(ghr_ptr + src, g0 * hs + h_dot * hr, mask=mask)
    tl.store(ghi_ptr + src, g1 * hs + h_dot * hi, mask=mask)

    # n_in = n * clamp(|n|, 1e-7)^exp_pow
    nm_raw = libdevice.hypot(nr, ni)
    nm = tl.maximum(nm_raw, 1e-7)
    ns = libdevice.pow(nm, exp_pow)
    n_act = nm_raw > 1e-7
    n_dot = (g2 * nr + g3 * ni) * ns * exp_pow / (nm * nm)
    n_dot = tl.where(n_act, n_dot, 0.0)
    tl.store(gnr_ptr + src, g2 * ns + n_dot * nr, mask=mask)
    tl.store(gni_ptr + src, g3 * ns + n_dot * ni, mask=mask)

    # log_mag = log(clamp(|p|, 1e-5))
    pm_raw = libdevice.hypot(pr, pi)
    p_act = pm_raw > 1e-5
    p_inv2 = tl.where(p_act, g4 / (pm_raw * pm_raw), 0.0)
    tl.store(gpr_ptr + src, p_inv2 * pr, mask=mask)
    tl.store(gpi_ptr + src, p_inv2 * pi, mask=mask)


class _FusedRefinerInput(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hr: torch.Tensor,
        hi: torch.Tensor,
        nr: torch.Tensor,
        ni: torch.Tensor,
        pr: torch.Tensor,
        pi: torch.Tensor,
        compression: float,
    ):
        hr, hi = hr.float().contiguous(), hi.float().contiguous()
        nr, ni = nr.float().contiguous(), ni.float().contiguous()
        pr, pi = pr.float().contiguous(), pi.float().contiguous()
        b, f, t = pr.shape
        s = f * t
        out = torch.empty((b, 5, f, t), device=pr.device, dtype=torch.float32)
        exp_pow = float(compression) - 1.0
        _refiner_input_fwd[(b, triton.cdiv(s, BLOCK_E))](
            hr, hi, nr, ni, pr, pi, out, s, exp_pow, BLOCK=BLOCK_E
        )
        ctx.save_for_backward(hr, hi, nr, ni, pr, pi)
        ctx.exp_pow = exp_pow
        return out

    @staticmethod
    def backward(ctx, go: torch.Tensor):
        hr, hi, nr, ni, pr, pi = ctx.saved_tensors
        go = go.float().contiguous()
        b, f, t = pr.shape
        s = f * t
        ghr, ghi = torch.empty_like(hr), torch.empty_like(hi)
        gnr, gni = torch.empty_like(nr), torch.empty_like(ni)
        gpr, gpi = torch.empty_like(pr), torch.empty_like(pi)
        _refiner_input_bwd[(b, triton.cdiv(s, BLOCK_E))](
            go, hr, hi, nr, ni, pr, pi, ghr, ghi, gnr, gni, gpr, gpi, s, ctx.exp_pow, BLOCK=BLOCK_E
        )
        return ghr, ghi, gnr, gni, gpr, gpi, None


def refiner_input_planes(
    h_spec: torch.Tensor, n_spec: torch.Tensor, prior_spec: torch.Tensor, compression: float
) -> torch.Tensor:
    return _FusedRefinerInput.apply(
        h_spec.real, h_spec.imag, n_spec.real, n_spec.imag, prior_spec.real, prior_spec.imag, compression
    )


@triton.jit
def _refiner_output_fwd(
    pr_ptr,
    pi_ptr,
    out_ptr,
    yr_ptr,
    yi_ptr,
    S,
    max_log_scale,
    max_residual,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    s = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = s < S
    src = b * S + s
    ob = b * 5 * S

    pr = tl.load(pr_ptr + src, mask=mask, other=0.0)
    pi = tl.load(pi_ptr + src, mask=mask, other=0.0)
    o0 = tl.load(out_ptr + ob + 0 * S + s, mask=mask, other=0.0)
    o1 = tl.load(out_ptr + ob + 1 * S + s, mask=mask, other=0.0)
    o2 = tl.load(out_ptr + ob + 2 * S + s, mask=mask, other=0.0)
    o3 = tl.load(out_ptr + ob + 3 * S + s, mask=mask, other=0.0)
    o4 = tl.load(out_ptr + ob + 4 * S + s, mask=mask, other=0.0)

    scale = tl.exp(max_log_scale * libdevice.tanh(o0))
    u = 1.0 + o1
    v = o2
    inv_n = 1.0 / tl.maximum(libdevice.hypot(u, v), 1e-6)
    re = u * inv_n
    im = v * inv_n

    ar = scale * (pr * re - pi * im)
    ai = scale * (pr * im + pi * re)
    rs = (libdevice.hypot(pr, pi) + 1e-4) * max_residual

    tl.store(yr_ptr + src, ar + rs * libdevice.tanh(o3), mask=mask)
    tl.store(yi_ptr + src, ai + rs * libdevice.tanh(o4), mask=mask)


@triton.jit
def _refiner_output_bwd(
    gyr_ptr,
    gyi_ptr,
    pr_ptr,
    pi_ptr,
    out_ptr,
    gpr_ptr,
    gpi_ptr,
    gout_ptr,
    S,
    max_log_scale,
    max_residual,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    s = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = s < S
    src = b * S + s
    ob = b * 5 * S

    gyr = tl.load(gyr_ptr + src, mask=mask, other=0.0)
    gyi = tl.load(gyi_ptr + src, mask=mask, other=0.0)
    pr = tl.load(pr_ptr + src, mask=mask, other=0.0)
    pi = tl.load(pi_ptr + src, mask=mask, other=0.0)
    o0 = tl.load(out_ptr + ob + 0 * S + s, mask=mask, other=0.0)
    o1 = tl.load(out_ptr + ob + 1 * S + s, mask=mask, other=0.0)
    o2 = tl.load(out_ptr + ob + 2 * S + s, mask=mask, other=0.0)
    o3 = tl.load(out_ptr + ob + 3 * S + s, mask=mask, other=0.0)
    o4 = tl.load(out_ptr + ob + 4 * S + s, mask=mask, other=0.0)

    t0 = libdevice.tanh(o0)
    scale = tl.exp(max_log_scale * t0)
    u = 1.0 + o1
    v = o2
    n_raw = libdevice.hypot(u, v)
    n_clamped = tl.maximum(n_raw, 1e-6)
    inv_n = 1.0 / n_clamped
    re = u * inv_n
    im = v * inv_n

    ar = scale * (pr * re - pi * im)
    ai = scale * (pr * im + pi * re)

    pm = libdevice.hypot(pr, pi)
    rs = (pm + 1e-4) * max_residual
    t3 = libdevice.tanh(o3)
    t4 = libdevice.tanh(o4)

    # Grad wrt o0
    g_logs = gyr * ar + gyi * ai
    go0 = g_logs * max_log_scale * (1.0 - t0 * t0)

    # Grad wrt rotation (re, im) -> (o1, o2)
    gre = scale * (gyr * pr + gyi * pi)
    gim = scale * (gyi * pr - gyr * pi)
    proj = tl.where(n_raw > 1e-6, gre * re + gim * im, 0.0)
    go1 = (gre - proj * re) * inv_n
    go2 = (gim - proj * im) * inv_n

    # Grad wrt o3, o4
    go3 = gyr * rs * (1.0 - t3 * t3)
    go4 = gyi * rs * (1.0 - t4 * t4)

    # Grad wrt prior (pr, pi)
    g_pm = (gyr * t3 + gyi * t4) * max_residual
    pm_fac = tl.where(pm > 0.0, g_pm / pm, 0.0)
    gpr = scale * (gyr * re + gyi * im) + pm_fac * pr
    gpi = scale * (gyi * re - gyr * im) + pm_fac * pi

    tl.store(gpr_ptr + src, gpr, mask=mask)
    tl.store(gpi_ptr + src, gpi, mask=mask)
    tl.store(gout_ptr + ob + 0 * S + s, go0, mask=mask)
    tl.store(gout_ptr + ob + 1 * S + s, go1, mask=mask)
    tl.store(gout_ptr + ob + 2 * S + s, go2, mask=mask)
    tl.store(gout_ptr + ob + 3 * S + s, go3, mask=mask)
    tl.store(gout_ptr + ob + 4 * S + s, go4, mask=mask)


class _FusedRefinerOutput(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        pr: torch.Tensor,
        pi: torch.Tensor,
        out: torch.Tensor,
        max_log_scale: float,
        max_residual: float,
    ):
        pr, pi = pr.float().contiguous(), pi.float().contiguous()
        out = out.float().contiguous()
        b, f, t = pr.shape
        s = f * t
        yr = torch.empty_like(pr)
        yi = torch.empty_like(pi)
        _refiner_output_fwd[(b, triton.cdiv(s, BLOCK_E))](
            pr, pi, out, yr, yi, s, float(max_log_scale), float(max_residual), BLOCK=BLOCK_E
        )
        ctx.save_for_backward(pr, pi, out)
        ctx.max_log_scale = float(max_log_scale)
        ctx.max_residual = float(max_residual)
        return yr, yi

    @staticmethod
    def backward(ctx, gyr: torch.Tensor, gyi: torch.Tensor):
        pr, pi, out = ctx.saved_tensors
        gyr, gyi = gyr.float().contiguous(), gyi.float().contiguous()
        b, f, t = pr.shape
        s = f * t
        gpr, gpi = torch.empty_like(pr), torch.empty_like(pi)
        gout = torch.empty_like(out)
        _refiner_output_bwd[(b, triton.cdiv(s, BLOCK_E))](
            gyr, gyi, pr, pi, out, gpr, gpi, gout, s, ctx.max_log_scale, ctx.max_residual, BLOCK=BLOCK_E
        )
        return gpr, gpi, gout, None, None


def refiner_output(
    prior_spec: torch.Tensor, out: torch.Tensor, max_log_scale: float, max_residual: float
) -> torch.Tensor:
    yr, yi = _FusedRefinerOutput.apply(prior_spec.real, prior_spec.imag, out, max_log_scale, max_residual)
    return torch.complex(yr, yi)


# ---------------------------------------------------------------------------
# 5. Fused Glottal-Cycle Modulated Noise (no_grad) & DDSP STFT Mixing
# ---------------------------------------------------------------------------


@triton.jit
def _cycle_noise_fwd(
    white_ptr,
    turns_ptr,
    out_ptr,
    T,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    t = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = t < T
    w = tl.load(white_ptr + b * T + t, mask=mask, other=0.0)
    tr = tl.load(turns_ptr + b * T + t, mask=mask, other=0.0)
    ch = 1 + 2 * H
    ob = b * ch * T
    tl.store(out_ptr + ob + t, w, mask=mask)
    for h in tl.static_range(1, H + 1):
        prod = tr * h
        frac = prod - libdevice.floor(prod)
        theta = (6.283185307179586 * frac).to(tl.float32)
        tl.store(out_ptr + ob + (2 * h - 1) * T + t, w * libdevice.cos(theta), mask=mask)
        tl.store(out_ptr + ob + (2 * h) * T + t, w * libdevice.sin(theta), mask=mask)


def cycle_noise(white: torch.Tensor, turns: torch.Tensor, noise_harmonics: int) -> torch.Tensor:
    """Fused ``[white, white*cos(h*2pi*turns), white*sin(h*2pi*turns), ...]`` -> ``[B, 1+2H, T]``."""
    white = white.float().contiguous()
    turns = turns.double().contiguous()
    b, t = white.shape
    h = int(noise_harmonics)
    out = torch.empty((b, 1 + 2 * h, t), device=white.device, dtype=torch.float32)
    _cycle_noise_fwd[(b, triton.cdiv(t, BLOCK_E))](white, turns, out, t, H=h, BLOCK=BLOCK_E)
    return out


@triton.jit
def _ddsp_mix_fwd(
    lmh_ptr,
    phh_ptr,
    ang_ptr,
    shr_ptr,
    lmn_ptr,
    phn_ptr,
    psr_ptr,
    psi_ptr,
    mnr_ptr,
    mni_ptr,
    hr_ptr,
    hi_ptr,
    nr_ptr,
    ni_ptr,
    pr_ptr,
    pi_ptr,
    S,
    HAS_IRREG: tl.constexpr,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    s = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = s < S
    idx = b * S + s

    lmh = tl.load(lmh_ptr + idx, mask=mask, other=0.0)
    phh = tl.load(phh_ptr + idx, mask=mask, other=0.0)
    ang = tl.load(ang_ptr + idx, mask=mask, other=0.0)
    lmn = tl.load(lmn_ptr + idx, mask=mask, other=0.0)
    phn = tl.load(phn_ptr + idx, mask=mask, other=0.0)
    mnr = tl.load(mnr_ptr + idx, mask=mask, other=0.0)
    mni = tl.load(mni_ptr + idx, mask=mask, other=0.0)

    mh = tl.exp(lmh)
    ca = libdevice.cos(ang)
    sa = libdevice.sin(ang)
    cp = libdevice.cos(phh)
    sp = libdevice.sin(phh)

    n_pulses = 3 if HAS_IRREG else 2
    pb = b * n_pulses * S
    p0r = tl.load(psr_ptr + pb + 0 * S + s, mask=mask, other=0.0)
    p0i = tl.load(psi_ptr + pb + 0 * S + s, mask=mask, other=0.0)
    p1r = tl.load(psr_ptr + pb + 1 * S + s, mask=mask, other=0.0)
    p1i = tl.load(psi_ptr + pb + 1 * S + s, mask=mask, other=0.0)

    if HAS_IRREG:
        shr = tl.load(shr_ptr + idx, mask=mask, other=0.0)
        p2r = tl.load(psr_ptr + pb + 2 * S + s, mask=mask, other=0.0)
        p2i = tl.load(psi_ptr + pb + 2 * S + s, mask=mask, other=0.0)
        reg = mh * tl.sqrt(tl.maximum(1.0 - shr, 0.0))
        w0 = reg * ca
        w1 = reg * sa
        w2 = mh * tl.sqrt(tl.maximum(shr, 0.0))
        qr = w0 * p0r + w1 * p1r + w2 * p2r
        qi = w0 * p0i + w1 * p1i + w2 * p2i
    else:
        w0 = mh * ca
        w1 = mh * sa
        qr = w0 * p0r + w1 * p1r
        qi = w0 * p0i + w1 * p1i

    hr = qr * cp - qi * sp
    hi = qr * sp + qi * cp

    mn = tl.exp(lmn)
    cn = libdevice.cos(phn)
    sn = libdevice.sin(phn)
    nr = mn * (mnr * cn - mni * sn)
    ni = mn * (mnr * sn + mni * cn)

    tl.store(hr_ptr + idx, hr, mask=mask)
    tl.store(hi_ptr + idx, hi, mask=mask)
    tl.store(nr_ptr + idx, nr, mask=mask)
    tl.store(ni_ptr + idx, ni, mask=mask)
    tl.store(pr_ptr + idx, hr + nr, mask=mask)
    tl.store(pi_ptr + idx, hi + ni, mask=mask)


@triton.jit
def _ddsp_mix_bwd(
    ghr_ptr,
    ghi_ptr,
    gnr_ptr,
    gni_ptr,
    gpr_ptr,
    gpi_ptr,
    lmh_ptr,
    phh_ptr,
    ang_ptr,
    shr_ptr,
    lmn_ptr,
    phn_ptr,
    psr_ptr,
    psi_ptr,
    mnr_ptr,
    mni_ptr,
    glmh_ptr,
    gphh_ptr,
    gang_ptr,
    gshr_ptr,
    glmn_ptr,
    gphn_ptr,
    gmnr_ptr,
    gmni_ptr,
    S,
    HAS_IRREG: tl.constexpr,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    s = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = s < S
    idx = b * S + s

    ghr = tl.load(ghr_ptr + idx, mask=mask, other=0.0) + tl.load(gpr_ptr + idx, mask=mask, other=0.0)
    ghi = tl.load(ghi_ptr + idx, mask=mask, other=0.0) + tl.load(gpi_ptr + idx, mask=mask, other=0.0)
    gnr = tl.load(gnr_ptr + idx, mask=mask, other=0.0) + tl.load(gpr_ptr + idx, mask=mask, other=0.0)
    gni = tl.load(gni_ptr + idx, mask=mask, other=0.0) + tl.load(gpi_ptr + idx, mask=mask, other=0.0)

    lmh = tl.load(lmh_ptr + idx, mask=mask, other=0.0)
    phh = tl.load(phh_ptr + idx, mask=mask, other=0.0)
    ang = tl.load(ang_ptr + idx, mask=mask, other=0.0)
    lmn = tl.load(lmn_ptr + idx, mask=mask, other=0.0)
    phn = tl.load(phn_ptr + idx, mask=mask, other=0.0)
    mnr = tl.load(mnr_ptr + idx, mask=mask, other=0.0)
    mni = tl.load(mni_ptr + idx, mask=mask, other=0.0)

    mh = tl.exp(lmh)
    ca = libdevice.cos(ang)
    sa = libdevice.sin(ang)
    cp = libdevice.cos(phh)
    sp = libdevice.sin(phh)

    n_pulses = 3 if HAS_IRREG else 2
    pb = b * n_pulses * S
    p0r = tl.load(psr_ptr + pb + 0 * S + s, mask=mask, other=0.0)
    p0i = tl.load(psi_ptr + pb + 0 * S + s, mask=mask, other=0.0)
    p1r = tl.load(psr_ptr + pb + 1 * S + s, mask=mask, other=0.0)
    p1i = tl.load(psi_ptr + pb + 1 * S + s, mask=mask, other=0.0)

    gqr = ghr * cp + ghi * sp
    gqi = -ghr * sp + ghi * cp
    gw0 = gqr * p0r + gqi * p0i
    gw1 = gqr * p1r + gqi * p1i

    if HAS_IRREG:
        shr = tl.load(shr_ptr + idx, mask=mask, other=0.0)
        p2r = tl.load(psr_ptr + pb + 2 * S + s, mask=mask, other=0.0)
        p2i = tl.load(psi_ptr + pb + 2 * S + s, mask=mask, other=0.0)
        gw2 = gqr * p2r + gqi * p2i

        om = tl.maximum(1.0 - shr, 0.0)
        sh = tl.maximum(shr, 0.0)
        sqrt_om = tl.sqrt(om)
        sqrt_sh = tl.sqrt(sh)
        reg = mh * sqrt_om
        w0 = reg * ca
        w1 = reg * sa
        w2 = mh * sqrt_sh

        qr = w0 * p0r + w1 * p1r + w2 * p2r
        qi = w0 * p0i + w1 * p1i + w2 * p2i
        hr = qr * cp - qi * sp
        hi = qr * sp + qi * cp

        glmh = gw0 * w0 + gw1 * w1 + gw2 * w2
        gang = -gw0 * w1 + gw1 * w0
        g_reg = gw0 * ca + gw1 * sa
        d_om = tl.where(om > 1e-12, -0.5 * mh / sqrt_om, 0.0)
        d_sh = tl.where(sh > 1e-12, 0.5 * mh / sqrt_sh, 0.0)
        gshr = g_reg * d_om + gw2 * d_sh
        tl.store(gshr_ptr + idx, gshr, mask=mask)
    else:
        w0 = mh * ca
        w1 = mh * sa
        qr = w0 * p0r + w1 * p1r
        qi = w0 * p0i + w1 * p1i
        hr = qr * cp - qi * sp
        hi = qr * sp + qi * cp
        glmh = gw0 * w0 + gw1 * w1
        gang = -gw0 * w1 + gw1 * w0

    gphh = -ghr * hi + ghi * hr
    tl.store(glmh_ptr + idx, glmh, mask=mask)
    tl.store(gphh_ptr + idx, gphh, mask=mask)
    tl.store(gang_ptr + idx, gang, mask=mask)

    mn = tl.exp(lmn)
    cn = libdevice.cos(phn)
    sn = libdevice.sin(phn)
    nr = mn * (mnr * cn - mni * sn)
    ni = mn * (mnr * sn + mni * cn)

    tl.store(glmn_ptr + idx, gnr * nr + gni * ni, mask=mask)
    tl.store(gphn_ptr + idx, -gnr * ni + gni * nr, mask=mask)
    tl.store(gmnr_ptr + idx, mn * (gnr * cn + gni * sn), mask=mask)
    tl.store(gmni_ptr + idx, mn * (-gnr * sn + gni * cn), mask=mask)


class _FusedDDSPMix(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        lmh: torch.Tensor,
        phh: torch.Tensor,
        ang: torch.Tensor,
        shr: torch.Tensor | None,
        lmn: torch.Tensor,
        phn: torch.Tensor,
        psr: torch.Tensor,
        psi: torch.Tensor,
        mnr: torch.Tensor,
        mni: torch.Tensor,
    ):
        lmh, phh, ang = lmh.float().contiguous(), phh.float().contiguous(), ang.float().contiguous()
        lmn, phn = lmn.float().contiguous(), phn.float().contiguous()
        psr, psi = psr.float().contiguous(), psi.float().contiguous()
        mnr, mni = mnr.float().contiguous(), mni.float().contiguous()
        has_irreg = shr is not None
        shr_c = shr.float().contiguous() if has_irreg else lmh
        b, f, t = lmh.shape
        s = f * t
        hr, hi = torch.empty_like(lmh), torch.empty_like(lmh)
        nr, ni = torch.empty_like(lmh), torch.empty_like(lmh)
        pr, pi = torch.empty_like(lmh), torch.empty_like(lmh)
        _ddsp_mix_fwd[(b, triton.cdiv(s, BLOCK_E))](
            lmh, phh, ang, shr_c, lmn, phn, psr, psi, mnr, mni,
            hr, hi, nr, ni, pr, pi, s, HAS_IRREG=has_irreg, BLOCK=BLOCK_E,
        )
        ctx.save_for_backward(lmh, phh, ang, shr_c, lmn, phn, psr, psi, mnr, mni)
        ctx.has_irreg = has_irreg
        return hr, hi, nr, ni, pr, pi

    @staticmethod
    def backward(ctx, ghr, ghi, gnr, gni, gpr, gpi):
        lmh, phh, ang, shr_c, lmn, phn, psr, psi, mnr, mni = ctx.saved_tensors
        ghr = ghr.float().contiguous() if ghr is not None else torch.zeros_like(lmh)
        ghi = ghi.float().contiguous() if ghi is not None else torch.zeros_like(lmh)
        gnr = gnr.float().contiguous() if gnr is not None else torch.zeros_like(lmh)
        gni = gni.float().contiguous() if gni is not None else torch.zeros_like(lmh)
        gpr = gpr.float().contiguous() if gpr is not None else torch.zeros_like(lmh)
        gpi = gpi.float().contiguous() if gpi is not None else torch.zeros_like(lmh)
        b, f, t = lmh.shape
        s = f * t
        glmh, gphh, gang = torch.empty_like(lmh), torch.empty_like(lmh), torch.empty_like(lmh)
        gshr = torch.empty_like(lmh) if ctx.has_irreg else glmh
        glmn, gphn = torch.empty_like(lmh), torch.empty_like(lmh)
        gmnr, gmni = torch.empty_like(lmh), torch.empty_like(lmh)
        _ddsp_mix_bwd[(b, triton.cdiv(s, BLOCK_E))](
            ghr, ghi, gnr, gni, gpr, gpi,
            lmh, phh, ang, shr_c, lmn, phn, psr, psi, mnr, mni,
            glmh, gphh, gang, gshr, glmn, gphn, gmnr, gmni,
            s, HAS_IRREG=ctx.has_irreg, BLOCK=BLOCK_E,
        )
        return (
            glmh,
            gphh,
            gang,
            gshr if ctx.has_irreg else None,
            glmn,
            gphn,
            None,
            None,
            gmnr,
            gmni,
        )


def ddsp_mix(
    log_mag_h: torch.Tensor,
    phase_h: torch.Tensor,
    angle: torch.Tensor,
    share: torch.Tensor | None,
    log_mag_n: torch.Tensor,
    phase_n: torch.Tensor,
    pulse_specs: torch.Tensor,
    mod_noise: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    hr, hi, nr, ni, pr, pi = _FusedDDSPMix.apply(
        log_mag_h,
        phase_h,
        angle,
        share,
        log_mag_n,
        phase_n,
        pulse_specs.real,
        pulse_specs.imag,
        mod_noise.real,
        mod_noise.imag,
    )
    return torch.complex(hr, hi), torch.complex(nr, ni), torch.complex(pr, pi)


# ---------------------------------------------------------------------------
# 6. Fused Phase Relations for SpectralDiscriminator (phase=True)
# ---------------------------------------------------------------------------


@triton.jit
def _phase_relations_fwd(
    sr_ptr,
    si_ptr,
    or_ptr,
    oi_ptr,
    out_ptr,
    F_DIM,
    T_DIM,
    compression,
    pf,
    pf_pow,
    pf2,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    f = tl.program_id(1).to(tl.int64)
    t = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    mask = t < T_DIM
    S = F_DIM * T_DIM
    plane = b * S
    idx = plane + f * T_DIM + t

    sr = tl.load(sr_ptr + idx, mask=mask, other=0.0)
    si = tl.load(si_ptr + idx, mask=mask, other=0.0)
    sm = libdevice.hypot(sr, si)
    mag = libdevice.pow(sm + pf, compression) - pf_pow

    ob = b * 5 * S + f * T_DIM + t
    tl.store(out_ptr + ob + 0 * S, mag, mask=mask)

    # Channel 1, 2: temporal phase advance (t >= 1)
    mt = mask & (t >= 1)
    pt = tl.where(mt, t - 1, 0)
    spr = tl.load(sr_ptr + plane + f * T_DIM + pt, mask=mt, other=0.0)
    spi = tl.load(si_ptr + plane + f * T_DIM + pt, mask=mt, other=0.0)
    owr = tl.load(or_ptr + f)
    owi = tl.load(oi_ptr + f)
    # s * conj(s_prev)
    cr = sr * spr + si * spi
    ci = si * spr - sr * spi
    # * own
    ar = cr * owr - ci * owi
    ai = cr * owi + ci * owr
    af = mag / (libdevice.hypot(ar, ai) + pf2)
    tl.store(out_ptr + ob + 1 * S, tl.where(mt, ar * af, 0.0), mask=mask)
    tl.store(out_ptr + ob + 2 * S, tl.where(mt, ai * af, 0.0), mask=mask)

    # Channel 3, 4: frequency phase step (f >= 1)
    if f >= 1:
        sbr = tl.load(sr_ptr + plane + (f - 1) * T_DIM + t, mask=mask, other=0.0)
        sbi = tl.load(si_ptr + plane + (f - 1) * T_DIM + t, mask=mask, other=0.0)
        tr_ = sr * sbr + si * sbi
        ti_ = si * sbr - sr * sbi
        tf = mag / (libdevice.hypot(tr_, ti_) + pf2)
        tl.store(out_ptr + ob + 3 * S, tr_ * tf, mask=mask)
        tl.store(out_ptr + ob + 4 * S, ti_ * tf, mask=mask)
    else:
        tl.store(out_ptr + ob + 3 * S, tl.zeros((BLOCK,), dtype=tl.float32), mask=mask)
        tl.store(out_ptr + ob + 4 * S, tl.zeros((BLOCK,), dtype=tl.float32), mask=mask)


@triton.jit
def _norm_vec_bwd(gr, gi, vr, vi, mag, pf2):
    """Grad of ``v / (|v| + pf2) * mag`` wrt ``(vr, vi)`` and ``mag``."""
    vm = libdevice.hypot(vr, vi)
    denom = vm + pf2
    inv_d = 1.0 / denom
    # g_mag = (gr*vr + gi*vi) / denom
    dot = gr * vr + gi * vi
    g_mag = dot * inv_d
    # d(v * mag / denom) / dv = (mag / denom) * (I - (v v^T) / (|v| * denom))
    fac = mag * inv_d
    proj = tl.where(vm > 0.0, dot / (vm * denom), 0.0)
    gvr = fac * (gr - proj * vr)
    gvi = fac * (gi - proj * vi)
    return gvr, gvi, g_mag


@triton.jit
def _phase_relations_bwd(
    go_ptr,
    sr_ptr,
    si_ptr,
    or_ptr,
    oi_ptr,
    gsr_ptr,
    gsi_ptr,
    F_DIM,
    T_DIM,
    compression,
    pf,
    pf_pow,
    pf2,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    f = tl.program_id(1).to(tl.int64)
    t = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    mask = t < T_DIM
    S = F_DIM * T_DIM
    plane = b * S
    idx = plane + f * T_DIM + t
    ob = b * 5 * S + f * T_DIM + t

    sr = tl.load(sr_ptr + idx, mask=mask, other=0.0)
    si = tl.load(si_ptr + idx, mask=mask, other=0.0)
    sm = libdevice.hypot(sr, si)
    mag = libdevice.pow(sm + pf, compression) - pf_pow

    g_mag = tl.load(go_ptr + ob + 0 * S, mask=mask, other=0.0)
    gsr = tl.zeros((BLOCK,), dtype=tl.float32)
    gsi = tl.zeros((BLOCK,), dtype=tl.float32)

    owr = tl.load(or_ptr + f)
    owi = tl.load(oi_ptr + f)

    # 1. Own advance at (f, t), t >= 1
    mt = mask & (t >= 1)
    pt = tl.where(mt, t - 1, 0)
    spr = tl.load(sr_ptr + plane + f * T_DIM + pt, mask=mt, other=0.0)
    spi = tl.load(si_ptr + plane + f * T_DIM + pt, mask=mt, other=0.0)
    g1 = tl.load(go_ptr + ob + 1 * S, mask=mt, other=0.0)
    g2 = tl.load(go_ptr + ob + 2 * S, mask=mt, other=0.0)
    cr = sr * spr + si * spi
    ci = si * spr - sr * spi
    ar = cr * owr - ci * owi
    ai = cr * owi + ci * owr
    gar, gai, gm_adv = _norm_vec_bwd(g1, g2, ar, ai, mag, pf2)
    g_mag += tl.where(mt, gm_adv, 0.0)
    # a = c * own -> gc = ga * conj(own)
    gcr = gar * owr + gai * owi
    gci = gai * owr - gar * owi
    # c = s * conj(s_prev) -> gs += gc * s_prev
    gsr += tl.where(mt, gcr * spr - gci * spi, 0.0)
    gsi += tl.where(mt, gcr * spi + gci * spr, 0.0)

    # 2. Next frame's advance at (f, t + 1), t + 1 < T_DIM (where current s is s_prev)
    mn = mask & (t + 1 < T_DIM)
    nt = tl.where(mn, t + 1, 0)
    snr = tl.load(sr_ptr + plane + f * T_DIM + nt, mask=mn, other=0.0)
    sni = tl.load(si_ptr + plane + f * T_DIM + nt, mask=mn, other=0.0)
    mn_mag = libdevice.pow(libdevice.hypot(snr, sni) + pf, compression) - pf_pow
    ob_n = b * 5 * S + f * T_DIM + nt
    g1n = tl.load(go_ptr + ob_n + 1 * S, mask=mn, other=0.0)
    g2n = tl.load(go_ptr + ob_n + 2 * S, mask=mn, other=0.0)
    crn = snr * sr + sni * si
    cin = sni * sr - snr * si
    arn = crn * owr - cin * owi
    ain = crn * owi + cin * owr
    garn, gain, _ = _norm_vec_bwd(g1n, g2n, arn, ain, mn_mag, pf2)
    gcrn = garn * owr + gain * owi
    gcin = gain * owr - garn * owi
    # c_next = s_next * conj(s) -> gs += conj(gc_next) * s_next
    gsr += tl.where(mn, gcrn * snr + gcin * sni, 0.0)
    gsi += tl.where(mn, gcrn * sni - gcin * snr, 0.0)

    # 3. Own step at (f, t), f >= 1
    if f >= 1:
        sbr = tl.load(sr_ptr + plane + (f - 1) * T_DIM + t, mask=mask, other=0.0)
        sbi = tl.load(si_ptr + plane + (f - 1) * T_DIM + t, mask=mask, other=0.0)
        g3 = tl.load(go_ptr + ob + 3 * S, mask=mask, other=0.0)
        g4 = tl.load(go_ptr + ob + 4 * S, mask=mask, other=0.0)
        tr_ = sr * sbr + si * sbi
        ti_ = si * sbr - sr * sbi
        gtr, gti, gm_stp = _norm_vec_bwd(g3, g4, tr_, ti_, mag, pf2)
        g_mag += gm_stp
        gsr += gtr * sbr - gti * sbi
        gsi += gtr * sbi + gti * sbr

    # 4. Next bin's step at (f + 1, t), f + 1 < F_DIM (where current s is s_below)
    if f + 1 < F_DIM:
        sur = tl.load(sr_ptr + plane + (f + 1) * T_DIM + t, mask=mask, other=0.0)
        sui = tl.load(si_ptr + plane + (f + 1) * T_DIM + t, mask=mask, other=0.0)
        u_mag = libdevice.pow(libdevice.hypot(sur, sui) + pf, compression) - pf_pow
        ob_u = b * 5 * S + (f + 1) * T_DIM + t
        g3u = tl.load(go_ptr + ob_u + 3 * S, mask=mask, other=0.0)
        g4u = tl.load(go_ptr + ob_u + 4 * S, mask=mask, other=0.0)
        tru = sur * sr + sui * si
        tiu = sui * sr - sur * si
        gtru, gtiu, _ = _norm_vec_bwd(g3u, g4u, tru, tiu, u_mag, pf2)
        gsr += gtru * sur + gtiu * sui
        gsi += gtru * sui - gtiu * sur

    # 5. Chain rule from g_mag through mag = (|s| + pf)^compression - pf^compression
    dmag_dsm = compression * libdevice.pow(sm + pf, compression - 1.0)
    sm_fac = tl.where(sm > 0.0, g_mag * dmag_dsm / sm, 0.0)
    gsr += sm_fac * sr
    gsi += sm_fac * si

    tl.store(gsr_ptr + idx, gsr, mask=mask)
    tl.store(gsi_ptr + idx, gsi, mask=mask)


class _FusedPhaseRelations(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        sr: torch.Tensor,
        si: torch.Tensor,
        own_r: torch.Tensor,
        own_i: torch.Tensor,
        compression: float,
        phase_floor: float,
    ):
        sr, si = sr.float().contiguous(), si.float().contiguous()
        own_r, own_i = own_r.float().contiguous(), own_i.float().contiguous()
        b, f_dim, t_dim = sr.shape
        out = torch.empty((b, 5, f_dim, t_dim), device=sr.device, dtype=torch.float32)
        pf = float(phase_floor)
        pf_pow = pf ** float(compression)
        pf2 = pf * pf
        _phase_relations_fwd[(b, f_dim, triton.cdiv(t_dim, BLOCK_T))](
            sr, si, own_r, own_i, out, f_dim, t_dim, float(compression), pf, pf_pow, pf2, BLOCK=BLOCK_T
        )
        ctx.save_for_backward(sr, si, own_r, own_i)
        ctx.params = (float(compression), pf, pf_pow, pf2)
        return out

    @staticmethod
    def backward(ctx, go: torch.Tensor):
        sr, si, own_r, own_i = ctx.saved_tensors
        go = go.float().contiguous()
        b, f_dim, t_dim = sr.shape
        gsr, gsi = torch.empty_like(sr), torch.empty_like(si)
        compression, pf, pf_pow, pf2 = ctx.params
        _phase_relations_bwd[(b, f_dim, triton.cdiv(t_dim, BLOCK_T))](
            go, sr, si, own_r, own_i, gsr, gsi, f_dim, t_dim, compression, pf, pf_pow, pf2, BLOCK=BLOCK_T
        )
        return gsr, gsi, None, None, None, None


def phase_relations(
    spec_norm: torch.Tensor, phase_own: torch.Tensor, compression: float, phase_floor: float
) -> torch.Tensor:
    own_1d = phase_own.view(-1)[: spec_norm.shape[1]]
    return _FusedPhaseRelations.apply(
        spec_norm.real, spec_norm.imag, own_1d.real, own_1d.imag, compression, phase_floor
    )


# ---------------------------------------------------------------------------
# 9. Fused Refiner2D v2 Output (4-channel angle rotation + sub-F0 residual mask)
# ---------------------------------------------------------------------------


@triton.jit
def _refiner_v2_out_fwd(
    pr_ptr,
    pi_ptr,
    out_ptr,
    mask_ptr,
    yr_ptr,
    yi_ptr,
    S,
    max_log_scale,
    max_residual,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    s = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    valid = s < S
    p_idx = b * S + s
    pr = tl.load(pr_ptr + p_idx, mask=valid, other=0.0).to(tl.float32)
    pi = tl.load(pi_ptr + p_idx, mask=valid, other=0.0).to(tl.float32)
    sub_m = tl.load(mask_ptr + p_idx, mask=valid, other=1.0).to(tl.float32)

    o_base = b * 4 * S + s
    o0 = tl.load(out_ptr + o_base + 0 * S, mask=valid, other=0.0).to(tl.float32)
    o1 = tl.load(out_ptr + o_base + 1 * S, mask=valid, other=0.0).to(tl.float32)
    o2 = tl.load(out_ptr + o_base + 2 * S, mask=valid, other=0.0).to(tl.float32)
    o3 = tl.load(out_ptr + o_base + 3 * S, mask=valid, other=0.0).to(tl.float32)

    t0 = libdevice.tanh(o0)
    scale = tl.exp(max_log_scale * t0)
    t1 = libdevice.tanh(o1)
    theta = 3.141592653589793 * t1
    cr = tl.cos(theta)
    ci = tl.sin(theta)

    # prior * scale * (cr + j ci)
    mr = scale * (pr * cr - pi * ci)
    mi = scale * (pr * ci + pi * cr)

    pmag = libdevice.hypot(pr, pi)
    rs = (pmag + 1e-4) * max_residual * sub_m
    t2 = libdevice.tanh(o2)
    t3 = libdevice.tanh(o3)

    tl.store(yr_ptr + p_idx, mr + rs * t2, mask=valid)
    tl.store(yi_ptr + p_idx, mi + rs * t3, mask=valid)


@triton.jit
def _refiner_v2_out_bwd(
    gyr_ptr,
    gyi_ptr,
    pr_ptr,
    pi_ptr,
    out_ptr,
    mask_ptr,
    gpr_ptr,
    gpi_ptr,
    go_ptr,
    S,
    max_log_scale,
    max_residual,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    s = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    valid = s < S
    p_idx = b * S + s

    gyr = tl.load(gyr_ptr + p_idx, mask=valid, other=0.0).to(tl.float32)
    gyi = tl.load(gyi_ptr + p_idx, mask=valid, other=0.0).to(tl.float32)
    pr = tl.load(pr_ptr + p_idx, mask=valid, other=0.0).to(tl.float32)
    pi = tl.load(pi_ptr + p_idx, mask=valid, other=0.0).to(tl.float32)
    sub_m = tl.load(mask_ptr + p_idx, mask=valid, other=1.0).to(tl.float32)

    o_base = b * 4 * S + s
    o0 = tl.load(out_ptr + o_base + 0 * S, mask=valid, other=0.0).to(tl.float32)
    o1 = tl.load(out_ptr + o_base + 1 * S, mask=valid, other=0.0).to(tl.float32)
    o2 = tl.load(out_ptr + o_base + 2 * S, mask=valid, other=0.0).to(tl.float32)
    o3 = tl.load(out_ptr + o_base + 3 * S, mask=valid, other=0.0).to(tl.float32)

    t0 = libdevice.tanh(o0)
    scale = tl.exp(max_log_scale * t0)
    t1 = libdevice.tanh(o1)
    theta = 3.141592653589793 * t1
    cr = tl.cos(theta)
    ci = tl.sin(theta)

    # rot_p = pr * cr - pi * ci + j (pr * ci + pi * cr)
    rpr = pr * cr - pi * ci
    rpi = pr * ci + pi * cr

    # d/do0
    d_scale = gyr * rpr + gyi * rpi
    go0 = d_scale * scale * max_log_scale * (1.0 - t0 * t0)

    # d/dtheta = scale * (gyr * (-rpi) + gyi * rpr)
    d_theta = scale * (gyi * rpr - gyr * rpi)
    go1 = d_theta * 3.141592653589793 * (1.0 - t1 * t1)

    # d/do2, d/do3
    pmag = libdevice.hypot(pr, pi)
    rs = (pmag + 1e-4) * max_residual * sub_m
    t2 = libdevice.tanh(o2)
    t3 = libdevice.tanh(o3)
    go2 = gyr * rs * (1.0 - t2 * t2)
    go3 = gyi * rs * (1.0 - t3 * t3)

    # d/d(pr, pi) from multiplicative term + residual magnitude anchor
    g_pmag = (gyr * t2 + gyi * t3) * max_residual * sub_m
    inv_pmag = tl.where(pmag > 0.0, g_pmag / pmag, 0.0)
    gpr = scale * (gyr * cr + gyi * ci) + inv_pmag * pr
    gpi = scale * (-gyr * ci + gyi * cr) + inv_pmag * pi

    tl.store(gpr_ptr + p_idx, gpr, mask=valid)
    tl.store(gpi_ptr + p_idx, gpi, mask=valid)
    tl.store(go_ptr + o_base + 0 * S, go0, mask=valid)
    tl.store(go_ptr + o_base + 1 * S, go1, mask=valid)
    tl.store(go_ptr + o_base + 2 * S, go2, mask=valid)
    tl.store(go_ptr + o_base + 3 * S, go3, mask=valid)


class _FusedRefinerV2Output(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        pr: torch.Tensor,
        pi: torch.Tensor,
        out: torch.Tensor,
        sub_mask: torch.Tensor,
        max_log_scale: float,
        max_residual: float,
    ):
        pr = pr.float().contiguous()
        pi = pi.float().contiguous()
        out = out.float().contiguous()
        sub_mask = sub_mask.float().contiguous()
        b, f_dim, t_dim = pr.shape
        s = f_dim * t_dim
        yr = torch.empty_like(pr)
        yi = torch.empty_like(pi)
        _refiner_v2_out_fwd[(b, triton.cdiv(s, BLOCK_S))](
            pr, pi, out, sub_mask, yr, yi, s, float(max_log_scale), float(max_residual), BLOCK=BLOCK_S
        )
        ctx.save_for_backward(pr, pi, out, sub_mask)
        ctx.params = (float(max_log_scale), float(max_residual))
        return yr, yi

    @staticmethod
    def backward(ctx, gyr: torch.Tensor, gyi: torch.Tensor):
        pr, pi, out, sub_mask = ctx.saved_tensors
        gyr = gyr.float().contiguous()
        gyi = gyi.float().contiguous()
        b, f_dim, t_dim = pr.shape
        s = f_dim * t_dim
        gpr = torch.empty_like(pr)
        gpi = torch.empty_like(pi)
        go = torch.empty_like(out)
        max_log_scale, max_residual = ctx.params
        _refiner_v2_out_bwd[(b, triton.cdiv(s, BLOCK_S))](
            gyr, gyi, pr, pi, out, sub_mask, gpr, gpi, go, s, max_log_scale, max_residual, BLOCK=BLOCK_S
        )
        return gpr, gpi, go, None, None, None


def refiner_v2_output(
    prior_spec: torch.Tensor,
    out: torch.Tensor,
    sub_f0_mask: torch.Tensor,
    max_log_scale: float,
    max_residual: float,
) -> torch.Tensor:
    yr, yi = _FusedRefinerV2Output.apply(
        prior_spec.real, prior_spec.imag, out, sub_f0_mask, max_log_scale, max_residual
    )
    return torch.complex(yr, yi)
