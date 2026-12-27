"""Shared Triton kernels for Classic RVC v2 and so-vits-svc 4.1 (GAN & Diffusion).

Accelerates both training (custom forward + backward autograd functions) and
inference (direct no-grad kernel launch without autograd overhead) on CUDA
without altering any ``state_dict`` keys or shapes:

1. ``gated_tanh_sigmoid`` — fused WaveNet gated activation
   ``tanh(a + ga) * sigmoid(b + gb)`` (VITS) and ``sigmoid(a + ga) * tanh(b + gb)``
   (so-vits-svc 4.1 Diffusion), reading strided broadcast ``[B, 2C, 1]``
   conditioning directly with zero copy.
2. ``wavenet_res_skip_mask`` — fused WaveNet residual + skip + mask update
   ``x_new = (x + res) * mask``, ``out_new = out + skip`` (with FP32 residual support).
3. ``channel_layernorm`` — fused channels-first ``[B, C, T]`` LayerNorm
   eliminating both ``transpose(1, -1)`` copies in Transformer & ConvReluNorm blocks.
4. ``resblock_add_lrelu`` / ``stage_merge_lrelu`` — fused HiFi-GAN NSF ResBlock
   residual-add + LeakyReLU transition and parallel-branch average + LeakyReLU merge.
5. ``kl_loss_fused`` — fused FP32 VITS KL divergence loss + backward with zero
   saved intermediate ``[B, C, T]`` activations.
6. ``diff_res_skip_scale`` — fused Diffusion WaveNet split + scaled residual
   ``((x + res) / sqrt(2), skip)``.
7. ``sine_gen_fused`` / ``sine_gen_harmonic_fused`` — single-pass audio-rate
   NSF sine + noise excitation kernels (fundamental for RVC v2, multi-harmonic
   for so-vits-svc 4.1).
"""

from __future__ import annotations

import math

import torch

try:
    import triton
    import triton.language as tl

    AVAILABLE = True
except ImportError:  # pragma: no cover - CPU-only environments
    triton = None
    tl = None
    AVAILABLE = False


def can_use_triton(*tensors: torch.Tensor | None) -> bool:
    """True when Triton is importable and every provided tensor lives on CUDA."""
    if not AVAILABLE:
        return False
    for t in tensors:
        if t is not None and not t.is_cuda:
            return False
    return True


_BLOCK_T = 256
_BLOCK_ELEM = 2048
_BLOCK_LN_T = 8
_MAX_LN_C = 2048
# Below ~8M elements, PyTorch's C++ add + leaky_relu beats a Python Triton launch
# when called 24-30x per HiFi-GAN generator step; above it, HBM fusion wins.
_MIN_ELEM_ADD_LRELU = 8_388_608


if AVAILABLE:
    # -----------------------------------------------------------------------
    # 1. Fused Gated Activation (VITS WaveNet & Diffusion WaveNet)
    # -----------------------------------------------------------------------

    @triton.jit
    def _gated_act_fwd(
        x_ptr,
        g_ptr,
        y_ptr,
        B,
        C,
        T,
        stride_gb,
        stride_gc,
        HAS_G: tl.constexpr,
        G_BCAST: tl.constexpr,
        SWAP_GATE: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        bc = tl.program_id(0).to(tl.int64)
        t = tl.program_id(1).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
        tmask = t < T
        b = bc // C
        c = bc - b * C
        base_x = (b * (2 * C) + c) * T
        a = tl.load(x_ptr + base_x + t, mask=tmask, other=0.0).to(tl.float32)
        d = tl.load(x_ptr + base_x + C * T + t, mask=tmask, other=0.0).to(tl.float32)
        if HAS_G:
            if G_BCAST:
                ga = tl.load(g_ptr + b * stride_gb + c * stride_gc).to(tl.float32)
                gd = tl.load(g_ptr + b * stride_gb + (C + c) * stride_gc).to(tl.float32)
            else:
                ga = tl.load(g_ptr + base_x + t, mask=tmask, other=0.0).to(tl.float32)
                gd = tl.load(g_ptr + base_x + C * T + t, mask=tmask, other=0.0).to(tl.float32)
            a = a + ga
            d = d + gd
        if SWAP_GATE:
            s = tl.sigmoid(a)
            th = 2.0 * tl.sigmoid(2.0 * d) - 1.0
            y = s * th
        else:
            th = 2.0 * tl.sigmoid(2.0 * a) - 1.0
            s = tl.sigmoid(d)
            y = th * s
        tl.store(y_ptr + bc * T + t, y.to(y_ptr.dtype.element_ty), mask=tmask)

    @triton.jit
    def _gated_act_bwd(
        gy_ptr,
        x_ptr,
        g_ptr,
        gx_ptr,
        gg_ptr,
        B,
        C,
        T,
        stride_gb,
        stride_gc,
        HAS_G: tl.constexpr,
        G_BCAST: tl.constexpr,
        G_GRAD: tl.constexpr,
        SWAP_GATE: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        bc = tl.program_id(0).to(tl.int64)
        t = tl.program_id(1).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
        tmask = t < T
        b = bc // C
        c = bc - b * C
        base_x = (b * (2 * C) + c) * T
        gy = tl.load(gy_ptr + bc * T + t, mask=tmask, other=0.0).to(tl.float32)
        a = tl.load(x_ptr + base_x + t, mask=tmask, other=0.0).to(tl.float32)
        d = tl.load(x_ptr + base_x + C * T + t, mask=tmask, other=0.0).to(tl.float32)
        if HAS_G:
            if G_BCAST:
                ga = tl.load(g_ptr + b * stride_gb + c * stride_gc).to(tl.float32)
                gd = tl.load(g_ptr + b * stride_gb + (C + c) * stride_gc).to(tl.float32)
            else:
                ga = tl.load(g_ptr + base_x + t, mask=tmask, other=0.0).to(tl.float32)
                gd = tl.load(g_ptr + base_x + C * T + t, mask=tmask, other=0.0).to(tl.float32)
            a = a + ga
            d = d + gd
        if SWAP_GATE:
            s = tl.sigmoid(a)
            th = 2.0 * tl.sigmoid(2.0 * d) - 1.0
            da = gy * th * s * (1.0 - s)
            dd = gy * s * (1.0 - th * th)
        else:
            th = 2.0 * tl.sigmoid(2.0 * a) - 1.0
            s = tl.sigmoid(d)
            da = gy * s * (1.0 - th * th)
            dd = gy * th * s * (1.0 - s)
        da = tl.where(tmask, da, 0.0)
        dd = tl.where(tmask, dd, 0.0)
        tl.store(gx_ptr + base_x + t, da.to(gx_ptr.dtype.element_ty), mask=tmask)
        tl.store(gx_ptr + base_x + C * T + t, dd.to(gx_ptr.dtype.element_ty), mask=tmask)
        if HAS_G and G_GRAD and G_BCAST:
            tl.atomic_add(gg_ptr + b * (2 * C) + c, tl.sum(da, axis=0))
            tl.atomic_add(gg_ptr + b * (2 * C) + C + c, tl.sum(dd, axis=0))

    # -----------------------------------------------------------------------
    # 2. Fused WaveNet Residual + Skip + Mask Update
    # -----------------------------------------------------------------------

    @triton.jit
    def _wavenet_res_skip_fwd(
        x_ptr,
        out_ptr,
        rs_ptr,
        m_ptr,
        xnew_ptr,
        outnew_ptr,
        C,
        T,
        IS_LAST: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        bc = tl.program_id(0).to(tl.int64)
        t = tl.program_id(1).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
        tmask = t < T
        b = bc // C
        c = bc - b * C
        mv = tl.load(m_ptr + b * T + t, mask=tmask, other=0.0).to(tl.float32)
        ov = tl.load(out_ptr + bc * T + t, mask=tmask, other=0.0).to(tl.float32)
        if IS_LAST:
            sv = tl.load(rs_ptr + bc * T + t, mask=tmask, other=0.0).to(tl.float32)
            onew = (ov + sv) * mv
            tl.store(outnew_ptr + bc * T + t, onew.to(outnew_ptr.dtype.element_ty), mask=tmask)
        else:
            base_rs = (b * (2 * C) + c) * T
            xv = tl.load(x_ptr + bc * T + t, mask=tmask, other=0.0).to(tl.float32)
            rv = tl.load(rs_ptr + base_rs + t, mask=tmask, other=0.0).to(tl.float32)
            sv = tl.load(rs_ptr + base_rs + C * T + t, mask=tmask, other=0.0).to(tl.float32)
            xnew = (xv + rv) * mv
            onew = ov + sv
            tl.store(xnew_ptr + bc * T + t, xnew.to(xnew_ptr.dtype.element_ty), mask=tmask)
            tl.store(outnew_ptr + bc * T + t, onew.to(outnew_ptr.dtype.element_ty), mask=tmask)

    @triton.jit
    def _wavenet_res_skip_bwd(
        gxnew_ptr,
        goutnew_ptr,
        m_ptr,
        gx_ptr,
        gout_ptr,
        grs_ptr,
        C,
        T,
        IS_LAST: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        bc = tl.program_id(0).to(tl.int64)
        t = tl.program_id(1).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
        tmask = t < T
        b = bc // C
        c = bc - b * C
        mv = tl.load(m_ptr + b * T + t, mask=tmask, other=0.0).to(tl.float32)
        go = tl.load(goutnew_ptr + bc * T + t, mask=tmask, other=0.0).to(tl.float32)
        if IS_LAST:
            gom = go * mv
            tl.store(gout_ptr + bc * T + t, gom.to(gout_ptr.dtype.element_ty), mask=tmask)
            tl.store(grs_ptr + bc * T + t, gom.to(grs_ptr.dtype.element_ty), mask=tmask)
        else:
            gxn = tl.load(gxnew_ptr + bc * T + t, mask=tmask, other=0.0).to(tl.float32)
            gxm = gxn * mv
            base_rs = (b * (2 * C) + c) * T
            tl.store(gx_ptr + bc * T + t, gxm.to(gx_ptr.dtype.element_ty), mask=tmask)
            tl.store(gout_ptr + bc * T + t, go.to(gout_ptr.dtype.element_ty), mask=tmask)
            tl.store(grs_ptr + base_rs + t, gxm.to(grs_ptr.dtype.element_ty), mask=tmask)
            tl.store(grs_ptr + base_rs + C * T + t, go.to(grs_ptr.dtype.element_ty), mask=tmask)

    # -----------------------------------------------------------------------
    # 3. Fused Channels-First [B, C, T] LayerNorm
    # -----------------------------------------------------------------------

    @triton.jit
    def _channel_ln_fwd(
        x_ptr,
        w_ptr,
        b_ptr,
        y_ptr,
        mean_ptr,
        rstd_ptr,
        C,
        T,
        eps,
        SAVE_STATS: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        bi = tl.program_id(0).to(tl.int64)
        t = tl.program_id(1).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
        c = tl.arange(0, BLOCK_C)
        tmask = t < T
        cmask = c < C
        mask = cmask[:, None] & tmask[None, :]
        off = (bi * C + c[:, None]) * T + t[None, :]
        x = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
        mean = tl.sum(x, axis=0) / C
        xc = tl.where(cmask[:, None], x - mean[None, :], 0.0)
        var = tl.sum(xc * xc, axis=0) / C
        rstd = tl.rsqrt(var + eps)
        w = tl.load(w_ptr + c, mask=cmask, other=1.0).to(tl.float32)
        bias = tl.load(b_ptr + c, mask=cmask, other=0.0).to(tl.float32)
        y = (xc * rstd[None, :]) * w[:, None] + bias[:, None]
        tl.store(y_ptr + off, y.to(y_ptr.dtype.element_ty), mask=mask)
        if SAVE_STATS:
            tl.store(mean_ptr + bi * T + t, mean, mask=tmask)
            tl.store(rstd_ptr + bi * T + t, rstd, mask=tmask)

    @triton.jit
    def _channel_ln_bwd(
        gy_ptr,
        x_ptr,
        w_ptr,
        mean_ptr,
        rstd_ptr,
        gx_ptr,
        gw_ptr,
        gb_ptr,
        C,
        T,
        W_GRAD: tl.constexpr,
        B_GRAD: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        bi = tl.program_id(0).to(tl.int64)
        t = tl.program_id(1).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
        c = tl.arange(0, BLOCK_C)
        tmask = t < T
        cmask = c < C
        mask = cmask[:, None] & tmask[None, :]
        off = (bi * C + c[:, None]) * T + t[None, :]
        gy = tl.load(gy_ptr + off, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + c, mask=cmask, other=1.0).to(tl.float32)
        mean = tl.load(mean_ptr + bi * T + t, mask=tmask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + bi * T + t, mask=tmask, other=0.0).to(tl.float32)
        xhat = tl.where(mask, (x - mean[None, :]) * rstd[None, :], 0.0)
        dy_w = tl.where(mask, gy * w[:, None], 0.0)
        c1 = tl.sum(dy_w, axis=0) / C
        c2 = tl.sum(dy_w * xhat, axis=0) / C
        dx = rstd[None, :] * (dy_w - c1[None, :] - xhat * c2[None, :])
        tl.store(gx_ptr + off, dx.to(gx_ptr.dtype.element_ty), mask=mask)
        if W_GRAD:
            tl.atomic_add(gw_ptr + c, tl.sum(gy * xhat, axis=1), mask=cmask)
        if B_GRAD:
            tl.atomic_add(gb_ptr + c, tl.sum(gy, axis=1), mask=cmask)

    # -----------------------------------------------------------------------
    # 4. Fused HiFi-GAN NSF ResBlock Add + LeakyReLU & Stage Merge
    # -----------------------------------------------------------------------

    @triton.jit
    def _add_lrelu_fwd(
        res_ptr,
        y_ptr,
        xnew_ptr,
        act_ptr,
        pos_ptr,
        NUMEL,
        slope,
        NEED_ACT: tl.constexpr,
        SAVE_POS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        m = i < NUMEL
        v = (
            tl.load(res_ptr + i, mask=m, other=0.0).to(tl.float32)
            + tl.load(y_ptr + i, mask=m, other=0.0).to(tl.float32)
        )
        tl.store(xnew_ptr + i, v.to(xnew_ptr.dtype.element_ty), mask=m)
        if NEED_ACT:
            pos = v > 0.0
            act = tl.where(pos, v, v * slope)
            tl.store(act_ptr + i, act.to(act_ptr.dtype.element_ty), mask=m)
            if SAVE_POS:
                tl.store(pos_ptr + i, pos.to(tl.int8), mask=m)

    @triton.jit
    def _add_lrelu_bwd(
        gxnew_ptr,
        gact_ptr,
        pos_ptr,
        gout_ptr,
        NUMEL,
        slope,
        BLOCK: tl.constexpr,
    ):
        i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        m = i < NUMEL
        pos = tl.load(pos_ptr + i, mask=m, other=0) != 0
        gx = tl.load(gxnew_ptr + i, mask=m, other=0.0).to(tl.float32)
        ga = tl.load(gact_ptr + i, mask=m, other=0.0).to(tl.float32)
        g = gx + ga * tl.where(pos, 1.0, slope)
        tl.store(gout_ptr + i, g.to(gout_ptr.dtype.element_ty), mask=m)

    @triton.jit
    def _merge3_lrelu_fwd(
        a_ptr,
        b_ptr,
        c_ptr,
        out_ptr,
        pos_ptr,
        NUMEL,
        scale,
        slope,
        SAVE_POS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        m = i < NUMEL
        v = (
            tl.load(a_ptr + i, mask=m, other=0.0).to(tl.float32)
            + tl.load(b_ptr + i, mask=m, other=0.0).to(tl.float32)
            + tl.load(c_ptr + i, mask=m, other=0.0).to(tl.float32)
        ) * scale
        pos = v > 0.0
        y = tl.where(pos, v, v * slope)
        tl.store(out_ptr + i, y.to(out_ptr.dtype.element_ty), mask=m)
        if SAVE_POS:
            tl.store(pos_ptr + i, pos.to(tl.int8), mask=m)

    @triton.jit
    def _merge3_lrelu_bwd(
        gy_ptr,
        pos_ptr,
        gx_ptr,
        NUMEL,
        scale,
        slope,
        BLOCK: tl.constexpr,
    ):
        i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        m = i < NUMEL
        pos = tl.load(pos_ptr + i, mask=m, other=0) != 0
        gy = tl.load(gy_ptr + i, mask=m, other=0.0).to(tl.float32)
        g = gy * scale * tl.where(pos, 1.0, slope)
        tl.store(gx_ptr + i, g.to(gx_ptr.dtype.element_ty), mask=m)

    # -----------------------------------------------------------------------
    # 5. Fused VITS KL Divergence Loss
    # -----------------------------------------------------------------------

    @triton.jit
    def _kl_loss_fwd(
        zp_ptr,
        lq_ptr,
        mp_ptr,
        lp_ptr,
        m_ptr,
        acc_ptr,
        C,
        T,
        BLOCK_T: tl.constexpr,
    ):
        bc = tl.program_id(0).to(tl.int64)
        t = tl.program_id(1).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
        tmask = t < T
        b = bc // C
        off = bc * T + t
        mv = tl.load(m_ptr + b * T + t, mask=tmask, other=0.0).to(tl.float32)
        zp = tl.load(zp_ptr + off, mask=tmask, other=0.0).to(tl.float32)
        lq = tl.load(lq_ptr + off, mask=tmask, other=0.0).to(tl.float32)
        mp = tl.load(mp_ptr + off, mask=tmask, other=0.0).to(tl.float32)
        lp = tl.load(lp_ptr + off, mask=tmask, other=0.0).to(tl.float32)
        diff = zp - mp
        kl = (lp - lq - 0.5 + 0.5 * (diff * diff) * tl.exp(-2.0 * lp)) * mv
        kl = tl.where(tmask, kl, 0.0)
        tl.atomic_add(acc_ptr, tl.sum(kl, axis=0))

    @triton.jit
    def _kl_loss_bwd(
        zp_ptr,
        mp_ptr,
        lp_ptr,
        m_ptr,
        gzp_ptr,
        glq_ptr,
        gmp_ptr,
        glp_ptr,
        scale_ptr,
        C,
        T,
        BLOCK_T: tl.constexpr,
    ):
        bc = tl.program_id(0).to(tl.int64)
        t = tl.program_id(1).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
        tmask = t < T
        b = bc // C
        off = bc * T + t
        scale = tl.load(scale_ptr).to(tl.float32)
        mv = tl.load(m_ptr + b * T + t, mask=tmask, other=0.0).to(tl.float32)
        w = scale * mv
        zp = tl.load(zp_ptr + off, mask=tmask, other=0.0).to(tl.float32)
        mp = tl.load(mp_ptr + off, mask=tmask, other=0.0).to(tl.float32)
        lp = tl.load(lp_ptr + off, mask=tmask, other=0.0).to(tl.float32)
        diff = zp - mp
        inv_var = tl.exp(-2.0 * lp)
        gzp = w * diff * inv_var
        gmp = -gzp
        glq = -w
        glp = w * (1.0 - (diff * diff) * inv_var)
        tl.store(gzp_ptr + off, gzp.to(gzp_ptr.dtype.element_ty), mask=tmask)
        tl.store(glq_ptr + off, glq.to(glq_ptr.dtype.element_ty), mask=tmask)
        tl.store(gmp_ptr + off, gmp.to(gmp_ptr.dtype.element_ty), mask=tmask)
        tl.store(glp_ptr + off, glp.to(glp_ptr.dtype.element_ty), mask=tmask)

    # -----------------------------------------------------------------------
    # 6. Fused Diffusion WaveNet Residual + Skip Split
    # -----------------------------------------------------------------------

    @triton.jit
    def _diff_res_skip_fwd(
        x_ptr,
        op_ptr,
        xnew_ptr,
        skip_ptr,
        C,
        T,
        inv_sqrt2,
        BLOCK_T: tl.constexpr,
    ):
        bc = tl.program_id(0).to(tl.int64)
        t = tl.program_id(1).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
        tmask = t < T
        b = bc // C
        c = bc - b * C
        base_op = (b * (2 * C) + c) * T
        xv = tl.load(x_ptr + bc * T + t, mask=tmask, other=0.0).to(tl.float32)
        rv = tl.load(op_ptr + base_op + t, mask=tmask, other=0.0).to(tl.float32)
        sv = tl.load(op_ptr + base_op + C * T + t, mask=tmask, other=0.0).to(tl.float32)
        xnew = (xv + rv) * inv_sqrt2
        tl.store(xnew_ptr + bc * T + t, xnew.to(xnew_ptr.dtype.element_ty), mask=tmask)
        tl.store(skip_ptr + bc * T + t, sv.to(skip_ptr.dtype.element_ty), mask=tmask)

    @triton.jit
    def _diff_res_skip_bwd(
        gxnew_ptr,
        gskip_ptr,
        gx_ptr,
        gop_ptr,
        C,
        T,
        inv_sqrt2,
        BLOCK_T: tl.constexpr,
    ):
        bc = tl.program_id(0).to(tl.int64)
        t = tl.program_id(1).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
        tmask = t < T
        b = bc // C
        c = bc - b * C
        base_op = (b * (2 * C) + c) * T
        gxn = tl.load(gxnew_ptr + bc * T + t, mask=tmask, other=0.0).to(tl.float32) * inv_sqrt2
        gsk = tl.load(gskip_ptr + bc * T + t, mask=tmask, other=0.0).to(tl.float32)
        tl.store(gx_ptr + bc * T + t, gxn.to(gx_ptr.dtype.element_ty), mask=tmask)
        tl.store(gop_ptr + base_op + t, gxn.to(gop_ptr.dtype.element_ty), mask=tmask)
        tl.store(gop_ptr + base_op + C * T + t, gsk.to(gop_ptr.dtype.element_ty), mask=tmask)

    # -----------------------------------------------------------------------
    # 7. Fused Audio-Rate NSF Sine + Noise Excitation (Fundamental & Harmonic)
    # -----------------------------------------------------------------------

    @triton.jit(do_not_specialize=["seed"])
    def _sine_gen_fwd(
        f0_ptr,
        phase0_ptr,
        out_ptr,
        B,
        L,
        UPP,
        inv_sr,
        sine_amp,
        noise_std,
        unvoiced_noise_amp,
        voiced_thresh,
        seed,
        BLOCK_S: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        s = tl.program_id(1).to(tl.int64) * BLOCK_S + tl.arange(0, BLOCK_S)
        total = L * UPP
        smask = s < total
        frame = tl.minimum(s // UPP, L - 1)
        sub = (s - frame * UPP + 1).to(tl.float32)
        f0 = tl.load(f0_ptr + b * L + frame, mask=smask, other=0.0).to(tl.float32)
        p0 = tl.load(phase0_ptr + b * L + frame, mask=smask, other=0.0).to(tl.float32)
        phase = p0 + (f0 * inv_sr) * sub
        uv = tl.where(f0 > voiced_thresh, 1.0, 0.0)
        sine = tl.sin(6.283185307179586 * phase) * sine_amp
        noise_amp = uv * noise_std + (1.0 - uv) * unvoiced_noise_amp
        n = tl.randn(seed, b * total + s)
        out = sine * uv + noise_amp * n
        tl.store(out_ptr + b * total + s, out, mask=smask)

    @triton.jit(do_not_specialize=["seed"])
    def _sine_gen_harm_fwd(
        f0_ptr,
        phase0_ptr,
        out_ptr,
        uv_ptr,
        L,
        UPP,
        H,
        inv_sr,
        sine_amp,
        noise_std,
        unvoiced_noise_amp,
        voiced_thresh,
        seed,
        BLOCK_S: tl.constexpr,
    ):
        bh = tl.program_id(0).to(tl.int64)
        s = tl.program_id(1).to(tl.int64) * BLOCK_S + tl.arange(0, BLOCK_S)
        total = L * UPP
        smask = s < total
        b = bh // H
        h = bh - b * H
        frame = tl.minimum(s // UPP, L - 1)
        sub = (s - frame * UPP + 1).to(tl.float32)
        f0 = tl.load(f0_ptr + b * L + frame, mask=smask, other=0.0).to(tl.float32)
        p0 = tl.load(phase0_ptr + (b * L + frame) * H + h, mask=smask, other=0.0).to(tl.float32)
        h_mul = (h + 1).to(tl.float32)
        rad = (f0 * h_mul * inv_sr) % 1.0
        phase = p0 + rad * sub
        uv = tl.where(f0 > voiced_thresh, 1.0, 0.0)
        sine = tl.sin(6.283185307179586 * phase) * sine_amp
        noise_amp = uv * noise_std + (1.0 - uv) * unvoiced_noise_amp
        idx = (b * total + s) * H + h
        n = tl.randn(seed, idx)
        out = sine * uv + noise_amp * n
        tl.store(out_ptr + idx, out, mask=smask)
        if h == 0:
            tl.store(uv_ptr + b * total + s, uv, mask=smask)


# ===========================================================================
# Autograd Functions & Public API (with transparent CPU / non-Triton fallback)
# ===========================================================================


def _launch_gated_fwd(x_in: torch.Tensor, g_l: torch.Tensor | None, swap_gate: bool):
    x_in = x_in.contiguous()
    B, C2, T = x_in.shape
    C = C2 // 2
    has_g = g_l is not None
    g_bcast = False
    stride_gb = 0
    stride_gc = 0
    if has_g:
        g_bcast = g_l.shape[-1] == 1 and T > 1
        if g_bcast:
            # Read strided [B, 2C, 1] slice directly without .contiguous() copy
            stride_gb = g_l.stride(0)
            stride_gc = g_l.stride(1)
        else:
            if g_l.shape[-1] != T:
                g_l = g_l.expand(B, C2, T)
            g_l = g_l.contiguous()
    y = torch.empty((B, C, T), device=x_in.device, dtype=x_in.dtype)
    _gated_act_fwd[(B * C, triton.cdiv(T, _BLOCK_T))](
        x_in,
        g_l if has_g else x_in,
        y,
        B,
        C,
        T,
        stride_gb,
        stride_gc,
        HAS_G=has_g,
        G_BCAST=g_bcast,
        SWAP_GATE=swap_gate,
        BLOCK_T=_BLOCK_T,
    )
    return y, x_in, g_l, has_g, g_bcast, stride_gb, stride_gc


class _GatedTanhSigmoidFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_in: torch.Tensor, g_l: torch.Tensor | None, swap_gate: bool):
        y, x_in, g_l, has_g, g_bcast, stride_gb, stride_gc = _launch_gated_fwd(x_in, g_l, swap_gate)
        ctx.save_for_backward(x_in, g_l if has_g else torch.empty(0, device=x_in.device))
        ctx.meta = (has_g, g_bcast, swap_gate, g_l.dtype if has_g else x_in.dtype, stride_gb, stride_gc)
        return y

    @staticmethod
    def backward(ctx, gy: torch.Tensor):
        x_in, g_l = ctx.saved_tensors
        has_g, g_bcast, swap_gate, g_dtype, stride_gb, stride_gc = ctx.meta
        gy = gy.contiguous()
        B, C, T = gy.shape
        gx = torch.empty_like(x_in)
        g_needs_grad = has_g and ctx.needs_input_grad[1]
        if g_needs_grad and g_bcast:
            gg_buf = torch.zeros((B, 2 * C, 1), device=x_in.device, dtype=torch.float32)
        else:
            gg_buf = gx
        _gated_act_bwd[(B * C, triton.cdiv(T, _BLOCK_T))](
            gy,
            x_in,
            g_l if has_g else x_in,
            gx,
            gg_buf,
            B,
            C,
            T,
            stride_gb,
            stride_gc,
            HAS_G=has_g,
            G_BCAST=g_bcast,
            G_GRAD=g_needs_grad,
            SWAP_GATE=swap_gate,
            BLOCK_T=_BLOCK_T,
        )
        if not g_needs_grad:
            gg = None
        elif g_bcast:
            gg = gg_buf.to(g_dtype)
        else:
            gg = gx.to(g_dtype) if g_dtype != gx.dtype else gx
        return gx, gg, None


def gated_tanh_sigmoid(
    x_in: torch.Tensor,
    g_l: torch.Tensor | None = None,
    *,
    swap_gate: bool = False,
) -> torch.Tensor:
    """Fused ``tanh(a) * sigmoid(b)`` (or ``sigmoid(a) * tanh(b)`` if ``swap_gate``)."""
    if can_use_triton(x_in, g_l) and x_in.dim() == 3 and x_in.shape[1] % 2 == 0 and x_in.numel() > 0:
        if torch.is_grad_enabled() and (x_in.requires_grad or (g_l is not None and g_l.requires_grad)):
            return _GatedTanhSigmoidFn.apply(x_in, g_l, bool(swap_gate))
        return _launch_gated_fwd(x_in, g_l, bool(swap_gate))[0]
    in_act = x_in if g_l is None else x_in + g_l
    c = in_act.shape[1] // 2
    a, b = in_act[:, :c, :], in_act[:, c:, :]
    return torch.sigmoid(a) * torch.tanh(b) if swap_gate else torch.tanh(a) * torch.sigmoid(b)


def _launch_wavenet_res_skip_fwd(
    x: torch.Tensor, output: torch.Tensor, res_skip: torch.Tensor, x_mask: torch.Tensor, is_last: bool
):
    x = x.contiguous()
    output = output.contiguous()
    res_skip = res_skip.contiguous()
    x_mask = x_mask.contiguous()
    B, C, T = output.shape
    x_new = x if is_last else torch.empty_like(x)
    out_new = torch.empty_like(output)
    _wavenet_res_skip_fwd[(B * C, triton.cdiv(T, _BLOCK_T))](
        x,
        output,
        res_skip,
        x_mask,
        x_new,
        out_new,
        C,
        T,
        IS_LAST=is_last,
        BLOCK_T=_BLOCK_T,
    )
    return x_new, out_new, x_mask


class _WaveNetResSkipMaskFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, output: torch.Tensor, res_skip: torch.Tensor, x_mask: torch.Tensor, is_last: bool):
        x_new, out_new, x_mask = _launch_wavenet_res_skip_fwd(x, output, res_skip, x_mask, is_last)
        ctx.save_for_backward(x_mask)
        ctx.meta = (is_last, x.dtype, output.dtype, res_skip.dtype)
        return x_new, out_new

    @staticmethod
    def backward(ctx, gx_new: torch.Tensor, gout_new: torch.Tensor):
        (x_mask,) = ctx.saved_tensors
        is_last, x_dtype, out_dtype, rs_dtype = ctx.meta
        gout_new = gout_new.contiguous()
        B, C, T = gout_new.shape
        gout = torch.empty((B, C, T), device=gout_new.device, dtype=out_dtype)
        if is_last:
            gx = None
            grs = torch.empty((B, C, T), device=gout_new.device, dtype=rs_dtype)
            _wavenet_res_skip_bwd[(B * C, triton.cdiv(T, _BLOCK_T))](
                gout_new,
                gout_new,
                x_mask,
                gout,
                gout,
                grs,
                C,
                T,
                IS_LAST=True,
                BLOCK_T=_BLOCK_T,
            )
            return gx, gout, grs, None, None
        gx_new = gx_new.contiguous()
        gx = torch.empty((B, C, T), device=gout_new.device, dtype=x_dtype)
        grs = torch.empty((B, 2 * C, T), device=gout_new.device, dtype=rs_dtype)
        _wavenet_res_skip_bwd[(B * C, triton.cdiv(T, _BLOCK_T))](
            gx_new,
            gout_new,
            x_mask,
            gx,
            gout,
            grs,
            C,
            T,
            IS_LAST=False,
            BLOCK_T=_BLOCK_T,
        )
        return gx, gout, grs, None, None


def wavenet_res_skip_mask(
    x: torch.Tensor,
    output: torch.Tensor,
    res_skip: torch.Tensor,
    x_mask: torch.Tensor,
    *,
    is_last: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused WaveNet residual + skip + mask update, returning ``(x_new, out_new)``."""
    if (
        can_use_triton(x, output, res_skip, x_mask)
        and output.dim() == 3
        and x_mask.shape[1] == 1
        and output.numel() > 0
    ):
        if torch.is_grad_enabled() and (x.requires_grad or output.requires_grad or res_skip.requires_grad):
            return _WaveNetResSkipMaskFn.apply(x, output, res_skip, x_mask, bool(is_last))
        x_new, out_new, _ = _launch_wavenet_res_skip_fwd(x, output, res_skip, x_mask, bool(is_last))
        return x_new, out_new
    if is_last:
        return x, (output + res_skip) * x_mask
    c = output.shape[1]
    x_new = (x + res_skip[:, :c, :]) * x_mask
    out_new = output + res_skip[:, c:, :]
    return x_new, out_new


def _launch_channel_ln_fwd(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float, save_stats: bool
):
    x = x.contiguous()
    weight = weight.contiguous()
    bias = bias.contiguous()
    B, C, T = x.shape
    block_c = triton.next_power_of_2(C)
    y = torch.empty_like(x)
    if save_stats:
        mean = torch.empty((B, T), device=x.device, dtype=torch.float32)
        rstd = torch.empty((B, T), device=x.device, dtype=torch.float32)
    else:
        mean = y
        rstd = y
    _channel_ln_fwd[(B, triton.cdiv(T, _BLOCK_LN_T))](
        x,
        weight,
        bias,
        y,
        mean,
        rstd,
        C,
        T,
        float(eps),
        SAVE_STATS=save_stats,
        BLOCK_C=block_c,
        BLOCK_T=_BLOCK_LN_T,
    )
    return y, x, weight, mean, rstd, block_c


class _ChannelLayerNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float):
        y, x, weight, mean, rstd, block_c = _launch_channel_ln_fwd(x, weight, bias, eps, True)
        ctx.save_for_backward(x, weight, mean, rstd)
        ctx.meta = (block_c, weight.dtype, bias.dtype)
        return y

    @staticmethod
    def backward(ctx, gy: torch.Tensor):
        x, weight, mean, rstd = ctx.saved_tensors
        block_c, w_dtype, b_dtype = ctx.meta
        gy = gy.contiguous()
        B, C, T = gy.shape
        gx = torch.empty_like(x)
        w_grad = ctx.needs_input_grad[1]
        b_grad = ctx.needs_input_grad[2]
        gw_buf = torch.zeros(C, device=x.device, dtype=torch.float32) if w_grad else weight
        gb_buf = torch.zeros(C, device=x.device, dtype=torch.float32) if b_grad else weight
        _channel_ln_bwd[(B, triton.cdiv(T, _BLOCK_LN_T))](
            gy,
            x,
            weight,
            mean,
            rstd,
            gx,
            gw_buf,
            gb_buf,
            C,
            T,
            W_GRAD=w_grad,
            B_GRAD=b_grad,
            BLOCK_C=block_c,
            BLOCK_T=_BLOCK_LN_T,
        )
        return gx, (gw_buf.to(w_dtype) if w_grad else None), (gb_buf.to(b_dtype) if b_grad else None), None


def channel_layernorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Channels-first ``[B, C, T]`` LayerNorm without transposes."""
    if can_use_triton(x, weight, bias) and x.dim() == 3 and 0 < x.shape[1] <= _MAX_LN_C and x.numel() > 0:
        if torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad or bias.requires_grad):
            return _ChannelLayerNormFn.apply(x, weight, bias, float(eps))
        return _launch_channel_ln_fwd(x, weight, bias, float(eps), False)[0]
    x_t = x.transpose(1, -1)
    y_t = torch.nn.functional.layer_norm(x_t, (x.shape[1],), weight, bias, eps)
    return y_t.transpose(1, -1)


class _ResBlockAddLReLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, residual: torch.Tensor, conv_out: torch.Tensor, slope: float, save_pos: bool):
        residual = residual.contiguous()
        conv_out = conv_out.contiguous()
        n = residual.numel()
        x_new = torch.empty_like(residual)
        act = torch.empty_like(residual)
        pos = torch.empty(residual.shape, device=residual.device, dtype=torch.int8) if save_pos else x_new
        _add_lrelu_fwd[(triton.cdiv(n, _BLOCK_ELEM),)](
            residual,
            conv_out,
            x_new,
            act,
            pos,
            n,
            float(slope),
            NEED_ACT=True,
            SAVE_POS=save_pos,
            BLOCK=_BLOCK_ELEM,
            num_warps=8,
        )
        if save_pos:
            ctx.save_for_backward(pos)
            ctx.slope = float(slope)
        return x_new, act

    @staticmethod
    def backward(ctx, gx_new: torch.Tensor, gact: torch.Tensor):
        (pos,) = ctx.saved_tensors
        gx_new = gx_new.contiguous()
        gact = gact.contiguous()
        n = gx_new.numel()
        g = torch.empty_like(gx_new)
        _add_lrelu_bwd[(triton.cdiv(n, _BLOCK_ELEM),)](
            gx_new,
            gact,
            pos,
            g,
            n,
            ctx.slope,
            BLOCK=_BLOCK_ELEM,
            num_warps=8,
        )
        return g, g, None, None


def resblock_add_lrelu(
    residual: torch.Tensor,
    conv_out: torch.Tensor,
    slope: float = 0.1,
    *,
    force_triton: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``x_new = residual + conv_out`` and ``act = leaky_relu(x_new, slope)``."""
    if (
        can_use_triton(residual, conv_out)
        and residual.shape == conv_out.shape
        and (force_triton or residual.numel() >= _MIN_ELEM_ADD_LRELU)
        and residual.numel() > 0
    ):
        if torch.is_grad_enabled() and (residual.requires_grad or conv_out.requires_grad):
            return _ResBlockAddLReLUFn.apply(residual, conv_out, float(slope), True)
        residual = residual.contiguous()
        conv_out = conv_out.contiguous()
        n = residual.numel()
        x_new = torch.empty_like(residual)
        act = torch.empty_like(residual)
        _add_lrelu_fwd[(triton.cdiv(n, _BLOCK_ELEM),)](
            residual,
            conv_out,
            x_new,
            act,
            x_new,
            n,
            float(slope),
            NEED_ACT=True,
            SAVE_POS=False,
            BLOCK=_BLOCK_ELEM,
            num_warps=8,
        )
        return x_new, act
    x_new = residual + conv_out
    return x_new, torch.nn.functional.leaky_relu(x_new, slope)


class _StageMerge3LReLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, slope: float, save_pos: bool):
        a, b, c = a.contiguous(), b.contiguous(), c.contiguous()
        n = a.numel()
        out = torch.empty_like(a)
        pos = torch.empty(a.shape, device=a.device, dtype=torch.int8) if save_pos else out
        scale = 1.0 / 3.0
        _merge3_lrelu_fwd[(triton.cdiv(n, _BLOCK_ELEM),)](
            a, b, c, out, pos, n, scale, float(slope), SAVE_POS=save_pos, BLOCK=_BLOCK_ELEM, num_warps=8
        )
        if save_pos:
            ctx.save_for_backward(pos)
            ctx.meta = (scale, float(slope))
        return out

    @staticmethod
    def backward(ctx, gy: torch.Tensor):
        (pos,) = ctx.saved_tensors
        scale, slope = ctx.meta
        gy = gy.contiguous()
        n = gy.numel()
        gx = torch.empty_like(gy)
        _merge3_lrelu_bwd[(triton.cdiv(n, _BLOCK_ELEM),)](
            gy, pos, gx, n, scale, slope, BLOCK=_BLOCK_ELEM, num_warps=8
        )
        return gx, gx, gx, None, None


def stage_merge_lrelu(branches: list[torch.Tensor], slope: float = 0.1) -> torch.Tensor:
    """Fused ``leaky_relu(mean(branches), slope)`` for parallel HiFi-GAN ResBlocks."""
    if len(branches) == 3 and can_use_triton(*branches) and branches[0].numel() > 0:
        if torch.is_grad_enabled() and any(t.requires_grad for t in branches):
            return _StageMerge3LReLUFn.apply(branches[0], branches[1], branches[2], float(slope), True)
        a, b, c = branches[0].contiguous(), branches[1].contiguous(), branches[2].contiguous()
        n = a.numel()
        out = torch.empty_like(a)
        _merge3_lrelu_fwd[(triton.cdiv(n, _BLOCK_ELEM),)](
            a, b, c, out, out, n, 1.0 / 3.0, float(slope), SAVE_POS=False, BLOCK=_BLOCK_ELEM, num_warps=8
        )
        return out
    acc = branches[0]
    for br in branches[1:]:
        acc = acc + br
    return torch.nn.functional.leaky_relu(acc * (1.0 / len(branches)), slope)


class _KLLossFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        z_p: torch.Tensor,
        logs_q: torch.Tensor,
        m_p: torch.Tensor,
        logs_p: torch.Tensor,
        z_mask: torch.Tensor,
    ):
        z_p = z_p.contiguous()
        logs_q = logs_q.contiguous()
        m_p = m_p.contiguous()
        logs_p = logs_p.contiguous()
        z_mask = z_mask.contiguous()
        B, C, T = z_p.shape
        acc = torch.zeros((), device=z_p.device, dtype=torch.float32)
        _kl_loss_fwd[(B * C, triton.cdiv(T, _BLOCK_T))](
            z_p, logs_q, m_p, logs_p, z_mask, acc, C, T, BLOCK_T=_BLOCK_T
        )
        denom = z_mask.float().sum()
        ctx.save_for_backward(z_p, m_p, logs_p, z_mask, denom)
        ctx.dtypes = (z_p.dtype, logs_q.dtype, m_p.dtype, logs_p.dtype)
        return acc / denom

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        z_p, m_p, logs_p, z_mask, denom = ctx.saved_tensors
        d_zp, d_lq, d_mp, d_lp = ctx.dtypes
        B, C, T = z_p.shape
        scale = grad_out.float() / denom
        gzp = torch.empty((B, C, T), device=z_p.device, dtype=d_zp)
        glq = torch.empty((B, C, T), device=z_p.device, dtype=d_lq)
        gmp = torch.empty((B, C, T), device=z_p.device, dtype=d_mp)
        glp = torch.empty((B, C, T), device=z_p.device, dtype=d_lp)
        _kl_loss_bwd[(B * C, triton.cdiv(T, _BLOCK_T))](
            z_p, m_p, logs_p, z_mask, gzp, glq, gmp, glp, scale, C, T, BLOCK_T=_BLOCK_T
        )
        return gzp, glq, gmp, glp, None


def kl_loss_fused(
    z_p: torch.Tensor,
    logs_q: torch.Tensor,
    m_p: torch.Tensor,
    logs_p: torch.Tensor,
    z_mask: torch.Tensor,
) -> torch.Tensor:
    """Fused FP32 VITS KL divergence loss ``(kl * z_mask).sum() / z_mask.sum()``."""
    if can_use_triton(z_p, logs_q, m_p, logs_p, z_mask) and z_p.dim() == 3 and z_mask.shape[1] == 1 and z_p.numel() > 0:
        if torch.is_grad_enabled() and any(t.requires_grad for t in (z_p, logs_q, m_p, logs_p)):
            return _KLLossFn.apply(z_p, logs_q, m_p, logs_p, z_mask)
        z_p, logs_q, m_p, logs_p, z_mask = (
            z_p.contiguous(),
            logs_q.contiguous(),
            m_p.contiguous(),
            logs_p.contiguous(),
            z_mask.contiguous(),
        )
        B, C, T = z_p.shape
        acc = torch.zeros((), device=z_p.device, dtype=torch.float32)
        _kl_loss_fwd[(B * C, triton.cdiv(T, _BLOCK_T))](
            z_p, logs_q, m_p, logs_p, z_mask, acc, C, T, BLOCK_T=_BLOCK_T
        )
        return acc / z_mask.float().sum()
    z_p_f, logs_q_f, m_p_f, logs_p_f = z_p.float(), logs_q.float(), m_p.float(), logs_p.float()
    kl = logs_p_f - logs_q_f - 0.5 + 0.5 * ((z_p_f - m_p_f) ** 2) * torch.exp(-2.0 * logs_p_f)
    return (kl * z_mask).sum() / z_mask.sum()


def _launch_diff_res_skip_fwd(x: torch.Tensor, out_proj: torch.Tensor, inv_sqrt2: float):
    x = x.contiguous()
    out_proj = out_proj.contiguous()
    B, C, T = x.shape
    x_new = torch.empty_like(x)
    skip = torch.empty_like(x)
    _diff_res_skip_fwd[(B * C, triton.cdiv(T, _BLOCK_T))](
        x, out_proj, x_new, skip, C, T, float(inv_sqrt2), BLOCK_T=_BLOCK_T
    )
    return x_new, skip


class _DiffResSkipScaleFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, out_proj: torch.Tensor, inv_sqrt2: float):
        x_new, skip = _launch_diff_res_skip_fwd(x, out_proj, inv_sqrt2)
        ctx.meta = (float(inv_sqrt2), x.dtype, out_proj.dtype)
        return x_new, skip

    @staticmethod
    def backward(ctx, gx_new: torch.Tensor, gskip: torch.Tensor):
        inv_sqrt2, x_dtype, op_dtype = ctx.meta
        gx_new = gx_new.contiguous()
        gskip = gskip.contiguous()
        B, C, T = gx_new.shape
        gx = torch.empty((B, C, T), device=gx_new.device, dtype=x_dtype)
        gop = torch.empty((B, 2 * C, T), device=gx_new.device, dtype=op_dtype)
        _diff_res_skip_bwd[(B * C, triton.cdiv(T, _BLOCK_T))](
            gx_new, gskip, gx, gop, C, T, inv_sqrt2, BLOCK_T=_BLOCK_T
        )
        return gx, gop, None


def diff_res_skip_scale(
    x: torch.Tensor,
    out_proj: torch.Tensor,
    inv_sqrt2: float = 1.0 / math.sqrt(2.0),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Diffusion WaveNet split + scaled residual ``((x + res) / sqrt(2), skip)``."""
    if can_use_triton(x, out_proj) and x.dim() == 3 and out_proj.shape[1] == 2 * x.shape[1] and x.numel() > 0:
        if torch.is_grad_enabled() and (x.requires_grad or out_proj.requires_grad):
            return _DiffResSkipScaleFn.apply(x, out_proj, float(inv_sqrt2))
        return _launch_diff_res_skip_fwd(x, out_proj, float(inv_sqrt2))
    c = x.shape[1]
    residual, skip = torch.split(out_proj, [c, c], dim=1)
    return (x + residual) * inv_sqrt2, skip


@torch.no_grad()
def sine_gen_fused(
    f0: torch.Tensor,
    upsampling_factor: int,
    sampling_rate: int,
    sine_amplitude: float = 0.1,
    noise_stddev: float = 0.003,
    voiced_threshold: float = 0.0,
) -> torch.Tensor:
    """Single-pass audio-rate NSF fundamental sine + noise source ``[B, L * upp, 1]``."""
    f0_2d = f0.float().contiguous()
    if f0_2d.dim() == 3:
        f0_2d = f0_2d.squeeze(-1)
    B, L = f0_2d.shape
    upp = int(upsampling_factor)
    total = L * upp
    frame_end = (f0_2d / float(sampling_rate)) * float(upp)
    rem = torch.fmod(frame_end[:, :-1] + 0.5, 1.0) - 0.5
    cum = rem.cumsum(dim=1).fmod(1.0)
    phase0 = torch.nn.functional.pad(cum, (1, 0), mode="constant").contiguous()

    out = torch.empty((B, total), device=f0_2d.device, dtype=torch.float32)
    seed = int(torch.randint(0, 2**31 - 1, (1,)).item())
    _sine_gen_fwd[(B, triton.cdiv(total, _BLOCK_ELEM))](
        f0_2d,
        phase0,
        out,
        B,
        L,
        upp,
        1.0 / float(sampling_rate),
        float(sine_amplitude),
        float(noise_stddev),
        float(sine_amplitude) / 3.0,
        float(voiced_threshold),
        seed,
        BLOCK_S=_BLOCK_ELEM,
        num_warps=8,
    )
    return out.unsqueeze(-1)


@torch.no_grad()
def sine_gen_harmonic_fused(
    f0: torch.Tensor,
    upsampling_factor: int,
    sampling_rate: int,
    harmonic_num: int = 8,
    sine_amplitude: float = 0.1,
    noise_stddev: float = 0.003,
    voiced_threshold: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass audio-rate multi-harmonic NSF sine + noise source.

    Takes frame-rate ``f0 [B, L]`` and produces ``(sine_waves [B, L*upp, H], uv [B, L*upp, 1])``
    in one Triton kernel pass, eliminating nearest-neighbor F0 upsampling and audio-rate
    multi-harmonic ``cumsum`` allocations in so-vits-svc 4.1.
    """
    f0_2d = f0.float().contiguous()
    if f0_2d.dim() == 3:
        f0_2d = f0_2d.squeeze(-1)
    B, L = f0_2d.shape
    upp = int(upsampling_factor)
    H = int(harmonic_num) + 1
    total = L * upp

    harmonics = torch.arange(1, H + 1, device=f0_2d.device, dtype=torch.float32)
    rad_frame = torch.remainder(f0_2d.unsqueeze(-1) * harmonics / float(sampling_rate), 1.0)
    frame_step = torch.remainder(rad_frame * float(upp), 1.0)
    rand_ini = torch.rand((B, 1, H), device=f0_2d.device, dtype=torch.float32)
    rand_ini[:, :, 0] = 0.0
    if L > 1:
        cum = torch.remainder(frame_step[:, :-1, :].cumsum(dim=1) + rand_ini, 1.0)
        phase0 = torch.cat([rand_ini, cum], dim=1).contiguous()
    else:
        phase0 = rand_ini.contiguous()

    out = torch.empty((B, total, H), device=f0_2d.device, dtype=torch.float32)
    uv = torch.empty((B, total, 1), device=f0_2d.device, dtype=torch.float32)
    seed = int(torch.randint(0, 2**31 - 1, (1,)).item())
    _sine_gen_harm_fwd[(B * H, triton.cdiv(total, _BLOCK_ELEM))](
        f0_2d,
        phase0,
        out,
        uv,
        L,
        upp,
        H,
        1.0 / float(sampling_rate),
        float(sine_amplitude),
        float(noise_stddev),
        float(sine_amplitude) / 3.0,
        float(voiced_threshold),
        seed,
        BLOCK_S=_BLOCK_ELEM,
        num_warps=8,
    )
    return out, uv
