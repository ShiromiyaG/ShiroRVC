"""Numerical parity, backward gradient verification, and module integration tests
for ``rvc.lib.algorithm.vits_triton`` (shared by Classic RVC v2 and so-vits-svc 4.1)."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from rvc.lib.algorithm import vits_triton


def _ref_gated(x_in, g_l=None, swap_gate=False):
    in_act = x_in if g_l is None else x_in + g_l
    c = in_act.shape[1] // 2
    a, b = in_act[:, :c, :], in_act[:, c:, :]
    return torch.sigmoid(a) * torch.tanh(b) if swap_gate else torch.tanh(a) * torch.sigmoid(b)


def _ref_res_skip(x, output, res_skip, x_mask, is_last=False):
    if is_last:
        return x, (output + res_skip) * x_mask
    c = output.shape[1]
    return (x + res_skip[:, :c, :]) * x_mask, output + res_skip[:, c:, :]


def _ref_channel_ln(x, w, b, eps=1e-5):
    return F.layer_norm(x.transpose(1, -1), (x.shape[1],), w, b, eps).transpose(1, -1)


def _ref_kl(z_p, logs_q, m_p, logs_p, z_mask):
    zp, lq, mp, lp = z_p.float(), logs_q.float(), m_p.float(), logs_p.float()
    kl = lp - lq - 0.5 + 0.5 * ((zp - mp) ** 2) * torch.exp(-2.0 * lp)
    return (kl * z_mask).sum() / z_mask.sum()


def test_cpu_fallback_parity():
    torch.manual_seed(0)
    B, C, T = 2, 16, 37
    x2 = torch.randn(B, 2 * C, T, requires_grad=True)
    g1 = torch.randn(B, 2 * C, 1, requires_grad=True)
    for swap in (False, True):
        y = vits_triton.gated_tanh_sigmoid(x2, g1, swap_gate=swap)
        y_ref = _ref_gated(x2, g1, swap_gate=swap)
        assert torch.allclose(y, y_ref, atol=1e-6)

    x = torch.randn(B, C, T)
    out = torch.randn(B, C, T)
    rs = torch.randn(B, 2 * C, T)
    mask = (torch.rand(B, 1, T) > 0.2).float()
    xn, on = vits_triton.wavenet_res_skip_mask(x, out, rs, mask, is_last=False)
    xn_r, on_r = _ref_res_skip(x, out, rs, mask, is_last=False)
    assert torch.allclose(xn, xn_r) and torch.allclose(on, on_r)

    w, b = torch.randn(C), torch.randn(C)
    assert torch.allclose(vits_triton.channel_layernorm(x, w, b), _ref_channel_ln(x, w, b), atol=1e-5)

    xn2, act2 = vits_triton.resblock_add_lrelu(x, out, 0.1)
    assert torch.allclose(xn2, x + out) and torch.allclose(act2, F.leaky_relu(x + out, 0.1))

    brs = [torch.randn(B, C, T) for _ in range(3)]
    assert torch.allclose(vits_triton.stage_merge_lrelu(brs, 0.1), F.leaky_relu(sum(brs) / 3.0, 0.1), atol=1e-6)

    zp, lq, mp, lp = [torch.randn(B, C, T) for _ in range(4)]
    assert torch.allclose(vits_triton.kl_loss_fused(zp, lq, mp, lp, mask), _ref_kl(zp, lq, mp, lp, mask), atol=1e-6)

    dxn, dsk = vits_triton.diff_res_skip_scale(x, rs)
    assert torch.allclose(dxn, (x + rs[:, :C, :]) / math.sqrt(2.0))
    assert torch.allclose(dsk, rs[:, C:, :])


@pytest.mark.skipif(not (torch.cuda.is_available() and vits_triton.AVAILABLE), reason="needs CUDA + Triton")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("g_mode", ["none", "bcast", "full"])
@pytest.mark.parametrize("swap_gate", [False, True])
def test_cuda_gated_tanh_sigmoid_fwd_bwd(dtype, g_mode, swap_gate):
    torch.manual_seed(1)
    B, C, T = 3, 192, 317
    tol = 1e-5 if dtype == torch.float32 else 2e-2

    x = torch.randn(B, 2 * C, T, device="cuda", dtype=dtype, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)
    if g_mode == "none":
        g = g_ref = None
    elif g_mode == "bcast":
        g = torch.randn(B, 2 * C, 1, device="cuda", dtype=dtype, requires_grad=True)
        g_ref = g.detach().clone().requires_grad_(True)
    else:
        g = torch.randn(B, 2 * C, T, device="cuda", dtype=dtype, requires_grad=True)
        g_ref = g.detach().clone().requires_grad_(True)

    y = vits_triton.gated_tanh_sigmoid(x, g, swap_gate=swap_gate)
    y_ref = _ref_gated(x_ref, g_ref, swap_gate=swap_gate)
    assert torch.allclose(y.float(), y_ref.float(), atol=tol, rtol=tol)

    gy = torch.randn_like(y)
    y.backward(gy)
    y_ref.backward(gy)
    assert torch.allclose(x.grad.float(), x_ref.grad.float(), atol=tol, rtol=tol)
    if g is not None:
        g_tol = 5e-4 if dtype == torch.float32 else 1e-1
        assert torch.allclose(g.grad.float(), g_ref.grad.float(), atol=g_tol, rtol=tol)


@pytest.mark.skipif(not (torch.cuda.is_available() and vits_triton.AVAILABLE), reason="needs CUDA + Triton")
@pytest.mark.parametrize("is_last", [False, True])
@pytest.mark.parametrize("fp32_res", [False, True])
def test_cuda_wavenet_res_skip_mask_fwd_bwd(is_last, fp32_res):
    torch.manual_seed(2)
    B, C, T = 2, 192, 293
    res_dtype = torch.float32 if fp32_res else torch.bfloat16
    rs_dtype = torch.bfloat16 if fp32_res else torch.bfloat16
    tol = 2e-2

    x = torch.randn(B, C, T, device="cuda", dtype=res_dtype, requires_grad=True)
    out = torch.randn(B, C, T, device="cuda", dtype=res_dtype, requires_grad=True)
    rs = torch.randn(B, C if is_last else 2 * C, T, device="cuda", dtype=rs_dtype, requires_grad=True)
    mask = (torch.rand(B, 1, T, device="cuda") > 0.15).to(res_dtype)

    x_r = x.detach().clone().requires_grad_(True)
    o_r = out.detach().clone().requires_grad_(True)
    rs_r = rs.detach().clone().requires_grad_(True)

    xn, on = vits_triton.wavenet_res_skip_mask(x, out, rs, mask, is_last=is_last)
    xn_r, on_r = _ref_res_skip(x_r, o_r, rs_r, mask, is_last=is_last)
    assert torch.allclose(on.float(), on_r.float(), atol=tol)
    if not is_last:
        assert torch.allclose(xn.float(), xn_r.float(), atol=tol)

    gon = torch.randn_like(on)
    if is_last:
        on.backward(gon)
        on_r.backward(gon)
    else:
        gxn = torch.randn_like(xn)
        (xn * gxn + on * gon).sum().backward()
        (xn_r * gxn + on_r * gon).sum().backward()
        assert torch.allclose(x.grad.float(), x_r.grad.float(), atol=tol)
    assert torch.allclose(out.grad.float(), o_r.grad.float(), atol=tol)
    assert torch.allclose(rs.grad.float(), rs_r.grad.float(), atol=tol)


@pytest.mark.skipif(not (torch.cuda.is_available() and vits_triton.AVAILABLE), reason="needs CUDA + Triton")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cuda_channel_layernorm_fwd_bwd(dtype):
    torch.manual_seed(3)
    B, C, T = 3, 192, 261
    tol = 1e-4 if dtype == torch.float32 else 2e-2

    x = torch.randn(B, C, T, device="cuda", dtype=dtype, requires_grad=True)
    w = torch.randn(C, device="cuda", dtype=dtype, requires_grad=True)
    b = torch.randn(C, device="cuda", dtype=dtype, requires_grad=True)
    x_r = x.detach().clone().requires_grad_(True)
    w_r = w.detach().clone().requires_grad_(True)
    b_r = b.detach().clone().requires_grad_(True)

    y = vits_triton.channel_layernorm(x, w, b, 1e-5)
    y_r = _ref_channel_ln(x_r, w_r, b_r, 1e-5)
    assert torch.allclose(y.float(), y_r.float(), atol=tol, rtol=tol)

    gy = torch.randn_like(y)
    y.backward(gy)
    y_r.backward(gy)
    assert torch.allclose(x.grad.float(), x_r.grad.float(), atol=tol, rtol=tol)
    g_tol = 1e-3 if dtype == torch.float32 else 2e-1
    assert torch.allclose(w.grad.float(), w_r.grad.float(), atol=g_tol, rtol=tol)
    assert torch.allclose(b.grad.float(), b_r.grad.float(), atol=g_tol, rtol=tol)


@pytest.mark.skipif(not (torch.cuda.is_available() and vits_triton.AVAILABLE), reason="needs CUDA + Triton")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cuda_resblock_add_lrelu_and_stage_merge_fwd_bwd(dtype):
    torch.manual_seed(4)
    B, C, T = 2, 64, 4099
    tol = 1e-5 if dtype == torch.float32 else 2e-2

    res = torch.randn(B, C, T, device="cuda", dtype=dtype, requires_grad=True)
    conv = torch.randn(B, C, T, device="cuda", dtype=dtype, requires_grad=True)
    res_r = res.detach().clone().requires_grad_(True)
    conv_r = conv.detach().clone().requires_grad_(True)

    xn, act = vits_triton.resblock_add_lrelu(res, conv, 0.1, force_triton=True)
    xn_r = res_r + conv_r
    act_r = F.leaky_relu(xn_r, 0.1)
    assert torch.allclose(xn.float(), xn_r.float(), atol=tol)
    assert torch.allclose(act.float(), act_r.float(), atol=tol)

    g1, g2 = torch.randn_like(xn), torch.randn_like(act)
    (xn * g1 + act * g2).sum().backward()
    (xn_r * g1 + act_r * g2).sum().backward()
    assert torch.allclose(res.grad.float(), res_r.grad.float(), atol=tol)
    assert torch.allclose(conv.grad.float(), conv_r.grad.float(), atol=tol)

    brs = [torch.randn(B, C, T, device="cuda", dtype=dtype, requires_grad=True) for _ in range(3)]
    brs_r = [t.detach().clone().requires_grad_(True) for t in brs]
    m = vits_triton.stage_merge_lrelu(brs, 0.1)
    m_r = F.leaky_relu((brs_r[0].float() + brs_r[1].float() + brs_r[2].float()) / 3.0, 0.1).to(dtype)
    assert torch.allclose(m.float(), m_r.float(), atol=tol, rtol=tol)
    gm = torch.randn_like(m)
    m.backward(gm)
    m_r.backward(gm)
    for t, tr in zip(brs, brs_r):
        assert torch.allclose(t.grad.float(), tr.grad.float(), atol=tol, rtol=tol)


@pytest.mark.skipif(not (torch.cuda.is_available() and vits_triton.AVAILABLE), reason="needs CUDA + Triton")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cuda_kl_loss_and_diff_res_skip_fwd_bwd(dtype):
    torch.manual_seed(5)
    B, C, T = 3, 192, 251
    tol = 1e-4 if dtype == torch.float32 else 2e-2

    zp = torch.randn(B, C, T, device="cuda", dtype=dtype, requires_grad=True)
    lq = torch.randn(B, C, T, device="cuda", dtype=dtype, requires_grad=True)
    mp = torch.randn(B, C, T, device="cuda", dtype=dtype, requires_grad=True)
    lp = (torch.randn(B, C, T, device="cuda", dtype=dtype) * 0.5).detach().requires_grad_(True)
    mask = (torch.rand(B, 1, T, device="cuda") > 0.2).float()

    zp_r = zp.detach().clone().requires_grad_(True)
    lq_r = lq.detach().clone().requires_grad_(True)
    mp_r = mp.detach().clone().requires_grad_(True)
    lp_r = lp.detach().clone().requires_grad_(True)

    loss = vits_triton.kl_loss_fused(zp, lq, mp, lp, mask)
    loss_r = _ref_kl(zp_r, lq_r, mp_r, lp_r, mask)
    assert torch.allclose(loss, loss_r, atol=1e-3, rtol=1e-4)

    loss.backward()
    loss_r.backward()
    for t, tr in ((zp, zp_r), (lq, lq_r), (mp, mp_r), (lp, lp_r)):
        assert torch.allclose(t.grad.float(), tr.grad.float(), atol=tol, rtol=tol)

    x = torch.randn(B, C, T, device="cuda", dtype=dtype, requires_grad=True)
    op = torch.randn(B, 2 * C, T, device="cuda", dtype=dtype, requires_grad=True)
    x_r = x.detach().clone().requires_grad_(True)
    op_r = op.detach().clone().requires_grad_(True)
    xn, sk = vits_triton.diff_res_skip_scale(x, op)
    r_ref, s_ref = torch.split(op_r, [C, C], dim=1)
    xn_r = (x_r + r_ref) / math.sqrt(2.0)
    assert torch.allclose(xn.float(), xn_r.float(), atol=tol, rtol=tol)
    assert torch.allclose(sk.float(), s_ref.float(), atol=tol, rtol=tol)
    g1, g2 = torch.randn_like(xn), torch.randn_like(sk)
    (xn * g1 + sk * g2).sum().backward()
    (xn_r * g1 + s_ref * g2).sum().backward()
    assert torch.allclose(x.grad.float(), x_r.grad.float(), atol=tol, rtol=tol)
    assert torch.allclose(op.grad.float(), op_r.grad.float(), atol=tol, rtol=tol)


@pytest.mark.skipif(not (torch.cuda.is_available() and vits_triton.AVAILABLE), reason="needs CUDA + Triton")
def test_cuda_sine_gen_fused_and_full_models():
    from rvc.lib.algorithm.generators.hifigan_nsf import HiFiGANNSFGenerator
    from rvc.lib.algorithm.transformer_encoder import TransformerEncoder
    from rvc.lib.algorithm.wavenet import WaveNet
    from rvc.sovits.diffusion.wavenet import WaveNet as DiffWaveNet

    torch.manual_seed(6)
    f0 = torch.full((2, 32), 220.0, device="cuda")
    f0[:, 24:] = 0.0
    out = vits_triton.sine_gen_fused(f0, 480, 48000, sine_amplitude=0.1, noise_stddev=0.003)
    assert out.shape == (2, 32 * 480, 1) and torch.isfinite(out).all()

    # RVC v2 modules on CUDA (forward + backward)
    wn = WaveNet(64, 5, 1, 4, gin_channels=32).cuda()
    x = torch.randn(2, 64, 40, device="cuda", requires_grad=True)
    m = torch.ones(2, 1, 40, device="cuda")
    g = torch.randn(2, 32, 1, device="cuda", requires_grad=True)
    wn(x, m, g).sum().backward()
    assert x.grad is not None and g.grad is not None

    enc = TransformerEncoder(64, 128, 2, 2).cuda()
    x2 = torch.randn(2, 64, 40, device="cuda", requires_grad=True)
    enc(x2, m).sum().backward()
    assert x2.grad is not None

    gen = HiFiGANNSFGenerator(32, [3, 7, 11], [[1, 3, 5]] * 3, [8, 8, 2, 2], 64, [16, 16, 4, 4], 32, 32000).cuda()
    z = torch.randn(2, 32, 16, device="cuda", requires_grad=True)
    f0_g = torch.full((2, 16), 220.0, device="cuda")
    gen(z, f0_g, g).sum().backward()
    assert z.grad is not None

    # so-vits-svc 4.1 multi-harmonic sine gen + Generator on CUDA
    from rvc.sovits.vdecoder.hifigan.models import Generator as SovitsGen

    sine_h, uv_h = vits_triton.sine_gen_harmonic_fused(f0, 512, 44100, harmonic_num=8)
    assert sine_h.shape == (2, 32 * 512, 9) and uv_h.shape == (2, 32 * 512, 1)
    assert torch.isfinite(sine_h).all()
    assert (uv_h[:, : 24 * 512, :] == 1.0).all()
    assert (uv_h[:, 24 * 512 :, :] == 0.0).all()

    h_cfg = {
        "inter_channels": 32,
        "resblock": "1",
        "resblock_kernel_sizes": [3, 7, 11],
        "resblock_dilation_sizes": [[1, 3, 5]] * 3,
        "upsample_rates": [8, 8, 2, 2, 2],
        "upsample_initial_channel": 64,
        "upsample_kernel_sizes": [16, 16, 4, 4, 4],
        "gin_channels": 32,
        "sampling_rate": 44100,
    }
    sgen = SovitsGen(h_cfg).cuda()
    zs = torch.randn(2, 32, 16, device="cuda", requires_grad=True)
    sgen(zs, f0_g, g).sum().backward()
    assert zs.grad is not None

    # Direct no_grad() inference paths (including strided g_l slice)
    with torch.no_grad():
        g_big = torch.randn(2, 128 * 4, 1, device="cuda")
        g_slice = g_big[:, 128:256, :]
        xin = torch.randn(2, 128, 40, device="cuda")
        y_ng = vits_triton.gated_tanh_sigmoid(xin, g_slice)
        y_ref = torch.tanh(xin[:, :64] + g_slice[:, :64]) * torch.sigmoid(xin[:, 64:] + g_slice[:, 64:])
        assert torch.allclose(y_ng, y_ref, atol=1e-5)

    # so-vits-svc 4.1 Diffusion WaveNet on CUDA (forward + backward + BF16 precision policy)
    from rvc.train.setup import apply_precision_policy

    dwn = DiffWaveNet(in_dims=32, n_layers=4, n_chans=64, n_hidden=32).cuda()
    apply_precision_policy(dwn, torch.bfloat16)
    assert dwn.fp32_residuals is True
    spec = torch.randn(2, 1, 32, 40, device="cuda", requires_grad=True)
    step = torch.tensor([5, 10], device="cuda", dtype=torch.float32)
    cond = torch.randn(2, 32, 40, device="cuda", requires_grad=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_dwn = dwn(spec, step, cond)
    out_dwn.sum().backward()
    assert spec.grad is not None and cond.grad is not None

    # so-vits-svc 4.1 WN fp32_residuals under BF16 autocast
    from rvc.sovits.modules.modules import WN as SovitsWN

    swn = SovitsWN(64, 5, 1, 4, gin_channels=32).cuda()
    apply_precision_policy(swn, torch.bfloat16)
    assert swn.fp32_residuals is True
    xs = torch.randn(2, 64, 40, device="cuda", requires_grad=True)
    ms = torch.ones(2, 1, 40, device="cuda")
    gs = torch.randn(2, 32, 1, device="cuda", requires_grad=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        ys = swn(xs, ms, gs)
    assert ys.dtype == torch.float32
    ys.sum().backward()
    assert xs.grad is not None and gs.grad is not None
