"""Forward and backward numerical parity tests for ``rvc.rectified.flow.triton_ops``."""

from __future__ import annotations

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from rvc.rectified.flow import backbone, layers, style

triton_ops = pytest.importorskip("rvc.rectified.flow.triton_ops")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernels require CUDA")


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_atan_glu_forward_backward_parity(dtype):
    torch.manual_seed(0)
    x_ref = torch.randn(3, 64, 2048, device="cuda", dtype=dtype, requires_grad=True)
    x_tri = x_ref.detach().clone().requires_grad_(True)

    o, g = x_ref.chunk(2, dim=-1)
    y_ref = o * torch.atan(g)
    y_tri = triton_ops.atan_glu(x_tri)

    atol = 1e-5 if dtype == torch.float32 else 2e-2
    rtol = 1e-4 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(y_tri, y_ref, atol=atol, rtol=rtol)

    go = torch.randn_like(y_ref)
    y_ref.backward(go)
    y_tri.backward(go)
    torch.testing.assert_close(x_tri.grad, x_ref.grad, atol=atol, rtol=rtol)


@pytest.mark.parametrize("kernel_size,channels", [(31, 1024), (15, 256)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_dwconv1d_cl_forward_backward_parity(kernel_size, channels, dtype):
    torch.manual_seed(1)
    b, t = 2, 73
    conv = nn.Conv1d(channels, channels, kernel_size, padding=kernel_size // 2, groups=channels).cuda()
    if dtype == torch.bfloat16:
        conv = conv.to(dtype)

    x_ref = torch.randn(b, t, channels, device="cuda", dtype=dtype, requires_grad=True)
    mask = torch.ones(b, t, 1, device="cuda", dtype=dtype)
    mask[0, -10:] = 0
    x_tri = x_ref.detach().clone().requires_grad_(True)
    w_tri = conv.weight.detach().clone().requires_grad_(True)
    b_tri = conv.bias.detach().clone().requires_grad_(True)

    y_ref = conv((x_ref * mask).transpose(1, 2)).transpose(1, 2)
    y_tri = triton_ops.dwconv1d_cl(x_tri, mask, w_tri, b_tri)

    atol = 1e-4 if dtype == torch.float32 else 5e-2
    rtol = 1e-4 if dtype == torch.float32 else 3e-2
    torch.testing.assert_close(y_tri, y_ref, atol=atol, rtol=rtol)

    go = torch.randn_like(y_ref)
    y_ref.backward(go)
    y_tri.backward(go)
    torch.testing.assert_close(x_tri.grad, x_ref.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(w_tri.grad, conv.weight.grad, atol=5e-3 if dtype == torch.float32 else 3e-1, rtol=3e-2)
    torch.testing.assert_close(b_tri.grad, conv.bias.grad, atol=5e-3 if dtype == torch.float32 else 3e-1, rtol=3e-2)


@pytest.mark.parametrize("t_mod", [1, 64])
@pytest.mark.parametrize("x_dtype,m_dtype", [(torch.float32, torch.float32), (torch.float32, torch.bfloat16)])
def test_adaln_forward_backward_parity(t_mod, x_dtype, m_dtype):
    torch.manual_seed(2)
    b, t, c = 2, 64, 1024
    x_ref = torch.randn(b, t, c, device="cuda", dtype=x_dtype, requires_grad=True)
    mod_ref = torch.randn(b, t_mod, 3 * c, device="cuda", dtype=m_dtype, requires_grad=True)
    x_tri = x_ref.detach().clone().requires_grad_(True)
    mod_tri = mod_ref.detach().clone().requires_grad_(True)

    sh_r, sc_r, _ = mod_ref.chunk(3, dim=-1)
    y_ref = F.layer_norm(x_ref, (c,), eps=1e-5)
    y_ref = y_ref + y_ref * sc_r + sh_r

    sh_t, sc_t, _ = mod_tri.chunk(3, dim=-1)
    y_tri = triton_ops.adaln(x_tri, sh_t, sc_t, 1e-5)

    atol = 1e-4 if m_dtype == torch.float32 else 2e-2
    rtol = 1e-4 if m_dtype == torch.float32 else 2e-2
    torch.testing.assert_close(y_tri, y_ref, atol=atol, rtol=rtol)

    go = torch.randn_like(y_ref)
    y_ref.backward(go)
    y_tri.backward(go)
    torch.testing.assert_close(x_tri.grad, x_ref.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(
        mod_tri.grad, mod_ref.grad, atol=5e-3 if m_dtype == torch.float32 else 2e-1, rtol=2e-2
    )


@pytest.mark.parametrize("t_mod", [1, 64])
@pytest.mark.parametrize("y_dtype", [torch.float32, torch.bfloat16])
def test_gate_residual_mask_forward_backward_parity(t_mod, y_dtype):
    torch.manual_seed(3)
    b, t, c = 2, 64, 1024
    x_ref = torch.randn(b, t, c, device="cuda", dtype=torch.float32, requires_grad=True)
    y_ref = torch.randn(b, t, c, device="cuda", dtype=y_dtype, requires_grad=True)
    mod_ref = torch.randn(b, t_mod, 3 * c, device="cuda", dtype=y_dtype, requires_grad=True)
    mask = torch.ones(b, t, 1, device="cuda", dtype=torch.float32)
    mask[1, -8:] = 0.0

    x_tri = x_ref.detach().clone().requires_grad_(True)
    y_tri = y_ref.detach().clone().requires_grad_(True)
    mod_tri = mod_ref.detach().clone().requires_grad_(True)

    _, _, g_r = mod_ref.chunk(3, dim=-1)
    o_ref = (x_ref + (y_ref + g_r * y_ref)) * mask
    _, _, g_t = mod_tri.chunk(3, dim=-1)
    o_tri = triton_ops.gate_residual_mask(x_tri, y_tri, g_t, mask)

    atol = 1e-5 if y_dtype == torch.float32 else 2e-2
    rtol = 1e-4 if y_dtype == torch.float32 else 2e-2
    torch.testing.assert_close(o_tri, o_ref, atol=atol, rtol=rtol)

    go = torch.randn_like(o_ref)
    o_ref.backward(go)
    o_tri.backward(go)
    torch.testing.assert_close(x_tri.grad, x_ref.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(y_tri.grad, y_ref.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(
        mod_tri.grad, mod_ref.grad, atol=5e-3 if y_dtype == torch.float32 else 2e-1, rtol=2e-2
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_rope_qk_forward_backward_parity(dtype):
    torch.manual_seed(4)
    b, h, t, d = 2, 8, 97, 128
    qkv_ref = torch.randn(b, t, 3, h, d, device="cuda", dtype=dtype, requires_grad=True)
    qkv_tri = qkv_ref.detach().clone().requires_grad_(True)

    blk = backbone.RoPESelfAttentionBlock(h * d, heads=h, adaln=True).cuda()
    q_r, k_r, _ = qkv_ref.permute(2, 0, 3, 1, 4).unbind(0)
    cos, sin = blk._rope(t, q_r.device, dtype)
    qo_ref = backbone._apply_rope(q_r, cos, sin)
    ko_ref = backbone._apply_rope(k_r, cos, sin)

    q_t, k_t, _ = qkv_tri.permute(2, 0, 3, 1, 4).unbind(0)
    qo_tri, ko_tri = triton_ops.rope_qk(q_t, k_t)

    atol = 1e-4 if dtype == torch.float32 else 3e-2
    rtol = 1e-4 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(qo_tri, qo_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(ko_tri, ko_ref, atol=atol, rtol=rtol)

    gq = torch.randn_like(qo_ref)
    gk = torch.randn_like(ko_ref)
    (qo_ref * gq + ko_ref * gk).sum().backward()
    (qo_tri * gq + ko_tri * gk).sum().backward()
    torch.testing.assert_close(qkv_tri.grad, qkv_ref.grad, atol=atol, rtol=rtol)


def test_end_to_end_flow_blocks_parity_bf16():
    """Verify full LYNXNet2Block + RoPESelfAttention + ReferenceCrossAttention parity."""
    torch.manual_seed(5)
    b, t, c = 2, 48, 256
    lynx = backbone.LYNXNet2Block(c, expansion=1, kernel_size=15, adaln=True).cuda()
    attn = backbone.RoPESelfAttentionBlock(c, heads=4, adaln=True).cuda()
    ref_blk = style.ReferenceCrossAttentionBlock(c, heads=4, adaln=True).cuda()
    with torch.no_grad():
        nn.init.normal_(lynx.modulation.weight, std=0.02)
        nn.init.normal_(attn.proj.weight, std=0.02)
        nn.init.normal_(ref_blk.out_proj.weight, std=0.02)
        ref_blk.refiner_scale.fill_(0.5)

    x0 = torch.randn(b, t, c, device="cuda")
    emb0 = torch.randn(b, t, c, device="cuda")
    mask = torch.ones(b, t, 1, device="cuda")
    mask[0, -5:] = 0.0
    ref_kv = torch.randn(b, 20, c, device="cuda")
    ref_valid = torch.ones(b, 20, device="cuda", dtype=torch.bool)

    def run(use_triton: bool):
        mod = triton_ops if use_triton else None
        layers._flow_triton = mod
        backbone._flow_triton = mod
        style._flow_triton = mod
        x = x0.clone().requires_grad_(True)
        emb = emb0.clone().requires_grad_(True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = lynx(x, mask, emb)
            h = attn(h, mask, emb)
            h = ref_blk(h, ref_kv, mask, ref_valid, emb)
            loss = h.square().mean()
        loss.backward()
        return h.detach(), x.grad.detach(), emb.grad.detach()

    try:
        h_ref, gx_ref, ge_ref = run(False)
        for m in (lynx, attn, ref_blk):
            m.zero_grad(set_to_none=True)
        h_tri, gx_tri, ge_tri = run(True)
    finally:
        layers._flow_triton = triton_ops
        backbone._flow_triton = triton_ops
        style._flow_triton = triton_ops

    torch.testing.assert_close(h_tri, h_ref, atol=4e-2, rtol=3e-2)
    torch.testing.assert_close(gx_tri, gx_ref, atol=2e-2, rtol=3e-2)
    torch.testing.assert_close(ge_tri, ge_ref, atol=2e-2, rtol=3e-2)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_dwconv1d_cl_split_t_parity(dtype):
    torch.manual_seed(6)
    b, t_ref, t_tgt, c, k = 2, 37, 51, 256, 31
    t_all = t_ref + t_tgt
    conv = nn.Conv1d(c, c, k, padding=k // 2, groups=c).cuda()
    if dtype == torch.bfloat16:
        conv = conv.to(dtype)

    x_ref = torch.randn(b, t_all, c, device="cuda", dtype=dtype, requires_grad=True)
    mask = torch.ones(b, t_all, 1, device="cuda", dtype=dtype)
    mask[0, t_ref - 5 : t_ref] = 0
    mask[1, :t_ref] = 0
    mask[1, -7:] = 0

    x_tri = x_ref.detach().clone().requires_grad_(True)
    w_tri = conv.weight.detach().clone().requires_grad_(True)
    b_tri = conv.bias.detach().clone().requires_grad_(True)

    xm = (x_ref * mask).transpose(1, 2)
    y_ref = torch.cat((conv(xm[:, :, :t_ref]), conv(xm[:, :, t_ref:])), dim=2).transpose(1, 2)
    y_tri = triton_ops.dwconv1d_cl(x_tri, mask, w_tri, b_tri, split_t=t_ref)

    atol = 1e-4 if dtype == torch.float32 else 5e-2
    rtol = 1e-4 if dtype == torch.float32 else 3e-2
    torch.testing.assert_close(y_tri, y_ref, atol=atol, rtol=rtol)

    go = torch.randn_like(y_ref)
    y_ref.backward(go)
    y_tri.backward(go)
    torch.testing.assert_close(x_tri.grad, x_ref.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(w_tri.grad, conv.weight.grad, atol=5e-3 if dtype == torch.float32 else 3e-1, rtol=3e-2)
    torch.testing.assert_close(b_tri.grad, conv.bias.grad, atol=5e-3 if dtype == torch.float32 else 3e-1, rtol=3e-2)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_rope_qk_pos_offset_parity(dtype):
    torch.manual_seed(7)
    b, h, t, d, offset = 2, 8, 53, 128, 41
    qkv_ref = torch.randn(b, t, 3, h, d, device="cuda", dtype=dtype, requires_grad=True)
    qkv_tri = qkv_ref.detach().clone().requires_grad_(True)

    blk = backbone.RoPESelfAttentionBlock(h * d, heads=h, adaln=True).cuda()
    q_r, k_r, _ = qkv_ref.permute(2, 0, 3, 1, 4).unbind(0)
    cos_full, sin_full = blk._rope(offset + t, q_r.device, dtype)
    cos, sin = cos_full[:, :, offset:], sin_full[:, :, offset:]
    qo_ref = backbone._apply_rope(q_r, cos, sin)
    ko_ref = backbone._apply_rope(k_r, cos, sin)

    q_t, k_t, _ = qkv_tri.permute(2, 0, 3, 1, 4).unbind(0)
    qo_tri, ko_tri = triton_ops.rope_qk(q_t, k_t, pos_offset=offset)

    atol = 1e-4 if dtype == torch.float32 else 3e-2
    rtol = 1e-4 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(qo_tri, qo_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(ko_tri, ko_ref, atol=atol, rtol=rtol)

    gq = torch.randn_like(qo_ref)
    gk = torch.randn_like(ko_ref)
    (qo_ref * gq + ko_ref * gk).sum().backward()
    (qo_tri * gq + ko_tri * gk).sum().backward()
    torch.testing.assert_close(qkv_tri.grad, qkv_ref.grad, atol=atol, rtol=rtol)


@pytest.mark.parametrize("split_t", [0, 45])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_rope_flash_attn_forward_backward_parity(split_t, head_dim, dtype):
    torch.manual_seed(8)
    b, h, t = 2, 4, 117
    qkv_ref = torch.randn(b, t, 3, h, head_dim, device="cuda", dtype=dtype, requires_grad=True)
    qkv_tri = qkv_ref.detach().clone().requires_grad_(True)

    valid = torch.ones(b, t, device="cuda", dtype=torch.bool)
    if split_t > 0:
        valid[0, split_t - 6 : split_t] = False
        valid[0, -9:] = False
        # Item 1 has a dropped reference (all-False ref_mask) — must stay finite with 0 output/grad.
        valid[1, :split_t] = False
        valid[1, -4:] = False
    else:
        valid[0, -11:] = False

    blk = backbone.RoPESelfAttentionBlock(h * head_dim, heads=h, adaln=True).cuda()
    q_r, k_r, v_r = qkv_ref.permute(2, 0, 3, 1, 4).unbind(0)
    cos, sin = blk._rope(t, q_r.device, dtype)
    qr = backbone._apply_rope(q_r, cos, sin)
    kr = backbone._apply_rope(k_r, cos, sin)
    if split_t > 0:
        ref_v = valid[:, :split_t]
        ref_m = ref_v.clone()
        ref_m[~ref_m.any(dim=-1), 0] = True
        o_ref_part = F.scaled_dot_product_attention(
            qr[:, :, :split_t], kr[:, :, :split_t], v_r[:, :, :split_t],
            attn_mask=ref_m[:, None, None, :],
        )
        # Zero out dropped-ref queries to match Triton (which outputs 0 when no valid keys exist).
        o_ref_part = o_ref_part * ref_v.any(dim=-1)[:, None, None, None].to(dtype)
        o_tgt_part = F.scaled_dot_product_attention(
            qr[:, :, split_t:], kr, v_r, attn_mask=valid[:, None, None, :],
        )
        o_ref = torch.cat((o_ref_part, o_tgt_part), dim=2)
    else:
        o_ref = F.scaled_dot_product_attention(qr, kr, v_r, attn_mask=valid[:, None, None, :])

    q_t, k_t, v_t = qkv_tri.permute(2, 0, 3, 1, 4).unbind(0)
    o_tri = triton_ops.rope_flash_attn(q_t, k_t, v_t, valid, split_t=split_t)

    assert torch.isfinite(o_tri).all()
    atol = 2e-4 if dtype == torch.float32 else 2.5e-2
    rtol = 2e-4 if dtype == torch.float32 else 2.5e-2
    torch.testing.assert_close(o_tri, o_ref, atol=atol, rtol=rtol)

    # Zero upstream gradient on padded/dropped queries (as gate_residual_mask does in practice).
    go = torch.randn_like(o_ref) * valid[:, None, :, None].to(dtype)
    o_ref.backward(go)
    o_tri.backward(go)
    assert torch.isfinite(qkv_tri.grad).all()
    g_atol = 5e-4 if dtype == torch.float32 else 5e-2
    g_rtol = 5e-4 if dtype == torch.float32 else 4e-2
    torch.testing.assert_close(qkv_tri.grad, qkv_ref.grad, atol=g_atol, rtol=g_rtol)


def test_end_to_end_v3_in_context_backbone_parity_bf16():
    """Verify full v3 LYNXNet2Backbone with in_context_ref=True (Triton vs eager BF16)."""
    torch.manual_seed(9)
    b, t_tgt, t_ref, c, n_mels, cond_c = 2, 64, 37, 256, 48, 64
    net = backbone.LYNXNet2Backbone(
        n_mels=n_mels,
        cond_channels=cond_c,
        channels=c,
        layers=4,
        expansion=1,
        kernel_size=15,
        adaln=True,
        span=True,
        time_scale=1.0,
        frame_adaln=True,
        attn_layers=(0, 2, 3),
        attn_heads=4,
        in_context_ref=True,
    ).cuda()
    with torch.no_grad():
        for blk in net.layers:
            nn.init.normal_(blk.modulation.weight, std=0.02)
        for ablk in net.attn_blocks.values():
            nn.init.normal_(ablk.proj.weight, std=0.02)
            nn.init.normal_(ablk.modulation.weight, std=0.02)
        nn.init.normal_(net.output.weight, std=0.02)
        nn.init.normal_(net.ref_cond, std=0.05)

    x0 = torch.randn(b, n_mels, t_tgt, device="cuda")
    t0 = torch.rand(b, device="cuda")
    cond0 = torch.randn(b, cond_c, t_tgt, device="cuda")
    mask = torch.ones(b, 1, t_tgt, device="cuda")
    mask[0, :, -6:] = 0.0
    voice0 = torch.randn(b, t_tgt, cond_c, device="cuda")
    ref_mel0 = torch.randn(b, n_mels, t_ref, device="cuda")
    ref_mask = torch.ones(b, 1, t_ref, device="cuda")
    ref_mask[1] = 0.0  # Dropped ref on item 1

    def run(use_triton: bool):
        mod = triton_ops if use_triton else None
        layers._flow_triton = mod
        backbone._flow_triton = mod
        style._flow_triton = mod
        x = x0.clone().requires_grad_(True)
        cond = cond0.clone().requires_grad_(True)
        voice = voice0.clone().requires_grad_(True)
        ref_mel = ref_mel0.clone().requires_grad_(True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = net(x, t0, cond, mask, voice, ref_mel=ref_mel, ref_mask=ref_mask)
            loss = out.square().mean()
        loss.backward()
        return (
            out.detach(),
            x.grad.detach(),
            ref_mel.grad.detach(),
            net.ref_cond.grad.detach().clone(),
        )

    try:
        o_ref, gx_ref, gr_ref, grc_ref = run(False)
        net.zero_grad(set_to_none=True)
        o_tri, gx_tri, gr_tri, grc_tri = run(True)
    finally:
        layers._flow_triton = triton_ops
        backbone._flow_triton = triton_ops
        style._flow_triton = triton_ops

    assert torch.isfinite(o_tri).all()
    assert torch.isfinite(gx_tri).all() and torch.isfinite(gr_tri).all() and torch.isfinite(grc_tri).all()
    assert grc_tri.abs().sum() > 0
    torch.testing.assert_close(o_tri, o_ref, atol=5e-2, rtol=3e-2)
    torch.testing.assert_close(gx_tri, gx_ref, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(gr_tri, gr_ref, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(grc_tri, grc_ref, atol=3e-2, rtol=3e-2)
