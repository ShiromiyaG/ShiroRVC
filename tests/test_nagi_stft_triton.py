"""Forward and backward numerical parity tests for ``rvc.rectified.nagi_stft_triton``."""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from rvc.rectified import chouwagan, nagi_rf, nagi_stft, nagi_stft_vae

triton_mod = pytest.importorskip("rvc.rectified.nagi_stft_triton")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernels require CUDA")


@pytest.mark.parametrize("channels", [24, 32, 48])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_rmsnorm2d_forward_backward_parity(channels, dtype):
    torch.manual_seed(0)
    x_ref = torch.randn(2, channels, 65, 33, device="cuda", dtype=dtype, requires_grad=True)
    g_ref = torch.randn(channels, device="cuda", dtype=torch.float32, requires_grad=True)
    x_tri = x_ref.detach().clone().requires_grad_(True)
    g_tri = g_ref.detach().clone().requires_grad_(True)

    xf = x_ref.float()
    y_ref = (xf * xf.square().mean(dim=1, keepdim=True).add(1e-6).rsqrt() * g_ref.view(1, -1, 1, 1)).to(dtype)
    y_tri = triton_mod.rmsnorm2d(x_tri, g_tri, 1e-6)

    atol = 1e-5 if dtype == torch.float32 else 2e-2
    rtol = 1e-4 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(y_tri, y_ref, atol=atol, rtol=rtol)

    grad_out = torch.randn_like(y_ref)
    y_ref.backward(grad_out)
    y_tri.backward(grad_out)

    torch.testing.assert_close(x_tri.grad, x_ref.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(g_tri.grad, g_ref.grad, atol=5e-3 if dtype == torch.float32 else 5e-1, rtol=2e-2)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_dwconv2d_reflect_forward_backward_parity(dtype):
    torch.manual_seed(1)
    b, c, f_dim, t_dim = 2, 24, 49, 37
    kf, kt = 13, 7
    conv_f = nn.Conv2d(c, c, (kf, 1), padding=(kf // 2, 0), groups=c, bias=False, padding_mode="reflect").cuda()
    conv_t = nn.Conv2d(c, c, (1, kt), padding=(0, kt // 2), groups=c, bias=False, padding_mode="reflect").cuda()
    if dtype == torch.bfloat16:
        conv_f, conv_t = conv_f.to(dtype), conv_t.to(dtype)

    x_ref = torch.randn(b, c, f_dim, t_dim, device="cuda", dtype=dtype, requires_grad=True)
    x_tri = x_ref.detach().clone().requires_grad_(True)
    wf_tri = conv_f.weight.detach().clone().requires_grad_(True)
    wt_tri = conv_t.weight.detach().clone().requires_grad_(True)

    y_ref = conv_t(conv_f(x_ref))
    y_tri = triton_mod.dwconv_t_reflect(triton_mod.dwconv_f_reflect(x_tri, wf_tri), wt_tri)

    atol = 1e-4 if dtype == torch.float32 else 3e-2
    rtol = 1e-4 if dtype == torch.float32 else 3e-2
    torch.testing.assert_close(y_tri, y_ref, atol=atol, rtol=rtol)

    go = torch.randn_like(y_ref)
    y_ref.backward(go)
    y_tri.backward(go)

    torch.testing.assert_close(x_tri.grad, x_ref.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(wf_tri.grad, conv_f.weight.grad, atol=5e-3 if dtype == torch.float32 else 2e-1, rtol=2e-2)
    torch.testing.assert_close(wt_tri.grad, conv_t.weight.grad, atol=5e-3 if dtype == torch.float32 else 2e-1, rtol=2e-2)


def test_residual_scale_forward_backward_parity():
    torch.manual_seed(2)
    x_ref = torch.randn(2, 32, 41, 29, device="cuda", requires_grad=True)
    y_ref = torch.randn_like(x_ref, requires_grad=True)
    g_ref = torch.randn(1, 32, 1, 1, device="cuda", requires_grad=True)

    x_tri = x_ref.detach().clone().requires_grad_(True)
    y_tri = y_ref.detach().clone().requires_grad_(True)
    g_tri = g_ref.detach().clone().requires_grad_(True)

    o_ref = x_ref + g_ref * y_ref
    o_tri = triton_mod.residual_scale(x_tri, y_tri, g_tri)
    torch.testing.assert_close(o_tri, o_ref, atol=1e-5, rtol=1e-5)

    go = torch.randn_like(o_ref)
    o_ref.backward(go)
    o_tri.backward(go)
    torch.testing.assert_close(x_tri.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(y_tri.grad, y_ref.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(g_tri.grad, g_ref.grad, atol=1e-3, rtol=1e-4)


def test_refiner_input_and_output_forward_backward_parity():
    torch.manual_seed(3)
    b, f_dim, t_dim = 2, 65, 31
    h_ref = torch.complex(torch.randn(b, f_dim, t_dim, device="cuda"), torch.randn(b, f_dim, t_dim, device="cuda")).requires_grad_(True)
    n_ref = torch.complex(torch.randn(b, f_dim, t_dim, device="cuda"), torch.randn(b, f_dim, t_dim, device="cuda")).requires_grad_(True)
    p_ref = torch.complex(torch.randn(b, f_dim, t_dim, device="cuda"), torch.randn(b, f_dim, t_dim, device="cuda")).requires_grad_(True)
    out_ref = torch.randn(b, 5, f_dim, t_dim, device="cuda", requires_grad=True)

    h_tri = h_ref.detach().clone().requires_grad_(True)
    n_tri = n_ref.detach().clone().requires_grad_(True)
    p_tri = p_ref.detach().clone().requires_grad_(True)
    out_tri = out_ref.detach().clone().requires_grad_(True)

    comp = 0.3
    h_in = h_ref * h_ref.abs().clamp(min=1e-7).pow(comp - 1.0)
    n_in = n_ref * n_ref.abs().clamp(min=1e-7).pow(comp - 1.0)
    log_mag = torch.log(p_ref.abs().clamp(min=1e-5))
    planes_ref = torch.stack((h_in.real, h_in.imag, n_in.real, n_in.imag, log_mag), dim=1)
    planes_tri = triton_mod.refiner_input_planes(h_tri, n_tri, p_tri, comp)
    torch.testing.assert_close(planes_tri, planes_ref, atol=1e-5, rtol=1e-5)

    # Output modulation
    max_log_scale, max_residual = 4.0, 1.0
    log_scale = max_log_scale * torch.tanh(out_ref[:, 0])
    rot_re, rot_im = 1.0 + out_ref[:, 1], out_ref[:, 2]
    rot_norm = torch.hypot(rot_re, rot_im).clamp(min=1e-6)
    rotation = torch.complex(rot_re / rot_norm, rot_im / rot_norm)
    res_scale = (p_ref.abs() + 1e-4) * max_residual
    residual = torch.complex(res_scale * torch.tanh(out_ref[:, 3]), res_scale * torch.tanh(out_ref[:, 4]))
    y_ref = p_ref * torch.exp(log_scale) * rotation + residual
    y_tri = triton_mod.refiner_output(p_tri, out_tri, max_log_scale, max_residual)
    torch.testing.assert_close(y_tri.real, y_ref.real, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(y_tri.imag, y_ref.imag, atol=1e-4, rtol=1e-4)

    w_p = torch.randn_like(planes_ref)
    w_r = torch.randn_like(y_ref.real)
    w_i = torch.randn_like(y_ref.imag)
    loss_ref = (planes_ref * w_p).sum() + (y_ref.real * w_r).sum() + (y_ref.imag * w_i).sum()
    loss_tri = (planes_tri * w_p).sum() + (y_tri.real * w_r).sum() + (y_tri.imag * w_i).sum()
    loss_ref.backward()
    loss_tri.backward()

    torch.testing.assert_close(h_tri.grad, h_ref.grad, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(n_tri.grad, n_ref.grad, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(p_tri.grad, p_ref.grad, atol=1e-3, rtol=1e-4)
    torch.testing.assert_close(out_tri.grad, out_ref.grad, atol=1e-3, rtol=1e-4)


def test_cycle_noise_and_ddsp_mix_parity():
    torch.manual_seed(4)
    white = torch.randn(2, 4096, device="cuda")
    turns = torch.rand(2, 4096, device="cuda", dtype=torch.float64) * 50.0
    noises_ref = [white]
    for h in range(1, 5):
        theta = (2 * math.pi * torch.remainder(h * turns, 1.0)).float()
        noises_ref += [white * torch.cos(theta), white * torch.sin(theta)]
    noises_ref = torch.stack(noises_ref, dim=1)
    noises_tri = triton_mod.cycle_noise(white, turns, 4)
    torch.testing.assert_close(noises_tri, noises_ref, atol=1e-5, rtol=1e-5)

    for has_irreg in (True, False):
        b, f_dim, t_dim = 2, 49, 25
        lmh_r = (torch.randn(b, f_dim, t_dim, device="cuda") * 0.5).requires_grad_(True)
        phh_r = torch.randn(b, f_dim, t_dim, device="cuda", requires_grad=True)
        ang_r = (torch.rand(b, f_dim, t_dim, device="cuda") * (0.5 * math.pi)).requires_grad_(True)
        shr_r = (torch.rand(b, f_dim, t_dim, device="cuda") * 0.8 + 0.1).requires_grad_(True) if has_irreg else None
        lmn_r = (torch.randn(b, f_dim, t_dim, device="cuda") * 0.5).requires_grad_(True)
        phn_r = torch.randn(b, f_dim, t_dim, device="cuda", requires_grad=True)
        p_n = 3 if has_irreg else 2
        pulse_specs = torch.complex(
            torch.randn(b, p_n, f_dim, t_dim, device="cuda"),
            torch.randn(b, p_n, f_dim, t_dim, device="cuda"),
        )
        mn_r = torch.complex(
            torch.randn(b, f_dim, t_dim, device="cuda"),
            torch.randn(b, f_dim, t_dim, device="cuda"),
        ).requires_grad_(True)

        lmh_t = lmh_r.detach().clone().requires_grad_(True)
        phh_t = phh_r.detach().clone().requires_grad_(True)
        ang_t = ang_r.detach().clone().requires_grad_(True)
        shr_t = shr_r.detach().clone().requires_grad_(True) if has_irreg else None
        lmn_t = lmn_r.detach().clone().requires_grad_(True)
        phn_t = phn_r.detach().clone().requires_grad_(True)
        mn_t = mn_r.detach().clone().requires_grad_(True)

        mag = torch.exp(lmh_r)
        if has_irreg:
            reg = mag * (1.0 - shr_r).clamp(min=0.0).sqrt()
            w = torch.stack((reg * torch.cos(ang_r), reg * torch.sin(ang_r), mag * shr_r.sqrt()), dim=1)
        else:
            w = torch.stack((mag * torch.cos(ang_r), mag * torch.sin(ang_r)), dim=1)
        h_ref = (pulse_specs * torch.polar(w, phh_r.unsqueeze(1))).sum(1)
        n_ref = mn_r * torch.polar(torch.exp(lmn_r), phn_r)
        p_ref = h_ref + n_ref

        h_tri, n_tri, p_tri = triton_mod.ddsp_mix(lmh_t, phh_t, ang_t, shr_t, lmn_t, phn_t, pulse_specs, mn_t)
        torch.testing.assert_close(h_tri.real, h_ref.real, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(h_tri.imag, h_ref.imag, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(n_tri.real, n_ref.real, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(p_tri.real, p_ref.real, atol=1e-4, rtol=1e-4)

        wr, wi = torch.randn_like(h_ref.real), torch.randn_like(h_ref.imag)
        loss_r = (h_ref.real * wr + h_ref.imag * wi + n_ref.real * wi + p_ref.imag * wr).sum()
        loss_t = (h_tri.real * wr + h_tri.imag * wi + n_tri.real * wi + p_tri.imag * wr).sum()
        loss_r.backward()
        loss_t.backward()

        for a, b_t in ((lmh_t, lmh_r), (phh_t, phh_r), (ang_t, ang_r), (lmn_t, lmn_r), (phn_t, phn_r), (mn_t, mn_r)):
            torch.testing.assert_close(a.grad, b_t.grad, atol=5e-4, rtol=5e-4)
        if has_irreg:
            torch.testing.assert_close(shr_t.grad, shr_r.grad, atol=5e-4, rtol=5e-4)


def test_phase_relations_forward_backward_parity():
    torch.manual_seed(5)
    disc = chouwagan.SpectralDiscriminator(
        512, 128, 512, compression=0.3, floor=0.001, first_channels=16, use_san=True, phase=True, min_bin=16
    ).cuda()
    spec_ref = torch.complex(
        torch.randn(2, 241, 45, device="cuda"),
        torch.randn(2, 241, 45, device="cuda"),
    ).requires_grad_(True)
    spec_tri = spec_ref.detach().clone().requires_grad_(True)

    saved = chouwagan.nagi_stft_triton
    try:
        chouwagan.nagi_stft_triton = None
        out_ref = disc._phase_relations(spec_ref)
        chouwagan.nagi_stft_triton = triton_mod
        out_tri = disc._phase_relations(spec_tri)
    finally:
        chouwagan.nagi_stft_triton = saved

    torch.testing.assert_close(out_tri, out_ref, atol=1e-5, rtol=1e-5)

    go = torch.randn_like(out_ref)
    out_ref.backward(go)
    out_tri.backward(go)
    torch.testing.assert_close(spec_tri.grad, spec_ref.grad, atol=5e-4, rtol=5e-4)
