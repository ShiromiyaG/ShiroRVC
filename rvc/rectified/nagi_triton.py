"""Triton kernels for Nagi's block FIR: every block of ``W`` output samples
is its sources' samples through that block's own kernels, summed over the
sources. It reads the sources in place, where the grouped convolution it
replaces first copies every block's samples out.

With ``x`` [B, C, T] the padded sources, ``k`` [B, L, C, K] the kernels and
``hop`` the blocks' spacing:

    y[b, l, m] = sum_c sum_q x[b, c, l * hop + m + q] * k[b, l, c, K - 1 - q]

Its backward is the kernels' gradient alone: the sources are not learned.
It is a correlation of the output's gradient with the sources, taken by FFT
(``fir_kernel_grad``), a few blocks' worth at a time: the direct sum reads
every source sample once per tap and output sample, and was most of Nagi's
step.

``pulse`` is ``nagi.class_pulse`` as one kernel, the scattered phases'
drift interpolated inside it: the same operations in the same order, with
libdevice's sine, cosine and correctly rounded division, as PyTorch's.
A fast or range-reduced sine is not enough: the closed form divides a small
sine by another, which keeps no absolute error small.
"""

import math

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

BLOCK = 128
BLOCK_K = 64


@triton.jit
def _fir(x_ptr, k_ptr, y_ptr, T, L, HOP: tl.constexpr, C: tl.constexpr, K: tl.constexpr, W: tl.constexpr,
         BLOCK: tl.constexpr, BLOCK_K: tl.constexpr):
    row = tl.program_id(0)
    m = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    batch = (row // L).to(tl.int64)
    start = (row % L) * HOP
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for c in tl.static_range(C):
        x_row = x_ptr + (batch * C + c) * T + start
        k_row = k_ptr + (row.to(tl.int64) * C + c) * K
        for first in tl.static_range(0, K, BLOCK_K):
            q = first + tl.arange(0, BLOCK_K)
            h = tl.load(k_row + (K - 1 - q), mask=q < K, other=0.0)
            mask = (m[:, None] < W) & (q[None, :] < K)
            xv = tl.load(x_row + m[:, None] + q[None, :], mask=mask, other=0.0)
            acc += tl.sum(xv * h[None, :], axis=1)
    tl.store(y_ptr + row.to(tl.int64) * W + m, acc, mask=m < W)


#: Complex values per pass of ``fir_kernel_grad``: bounds its memory.
GRAD_ELEMENTS = 1 << 24
PULSE_BLOCK = 256


def fft_size(n: int) -> int:
    """The smallest size of at least ``n`` with no prime factor over 7."""
    best = 1 << (n - 1).bit_length()
    for odd in (3, 5, 7, 9, 15, 21, 25, 27, 35, 45, 49):
        size = odd
        while size < n:
            size *= 2
        best = min(best, size)
    return best


def fir_kernel_grad(x, gy, shape, hop):
    """The kernels' gradient [B, L, C, K] of ``BlockFIR`` for the padded
    sources ``x`` [B, C, T] and the output's gradient ``gy`` [B, L, W]:
    ``gk[b, l, c, j] = sum_m gy[b, l, m] x[b, c, l * hop + m + K - 1 - j]``."""
    batch, blocks, channels, taps = shape
    window = gy.shape[-1]
    span = window + taps - 1
    n = fft_size(span)
    segments = x.unfold(-1, span, hop)
    step = max(1, GRAD_ELEMENTS // (batch * channels * (n // 2 + 1)))
    gk = torch.empty(shape, device=x.device, dtype=torch.float32)
    for begin in range(0, blocks, step):
        end = min(blocks, begin + step)
        sources = torch.fft.rfft(segments[:, :, begin:end], n=n)
        grad = torch.fft.rfft(gy[:, begin:end], n=n).conj().unsqueeze(1)
        # Lag r of the correlation is tap K - 1 - r.
        lags = torch.fft.irfft(sources * grad, n=n)[..., :taps]
        gk[:, begin:end] = lags.flip(-1).transpose(1, 2)
    return gk


@triton.jit
def _cosine_sum(x, phase, first, last):
    count = tl.maximum(last - first + 1.0, 0.0)
    x = libdevice.fmod(x + 3.141592653589793, 6.283185307179586)
    x = tl.where((x != 0) & (x < 0), x + 6.283185307179586, x) - 3.141592653589793
    half = libdevice.sin(libdevice.div_rn(x, 2.0))
    small = tl.abs(half) < 1e-9
    kernel = tl.where(small, count, libdevice.div_rn(libdevice.sin(libdevice.div_rn(count * x, 2.0)),
                                                     tl.where(small, 1.0, half)))
    return kernel * libdevice.cos(libdevice.div_rn((first + last) * x, 2.0) + phase)


@triton.jit
def _pulse(turns_ptr, f0_ptr, base_ptr, knots_ptr, out_ptr, T, KNOTS, SPAN, drift, start, top_hz, pi_classes,
           taper, C: tl.constexpr, HAS_KNOTS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    t = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    inside = t < T
    turns = tl.load(turns_ptr + row * T + t, mask=inside, other=0.0)
    f0 = tl.load(f0_ptr + row * T + t, mask=inside, other=1.0)
    scaled = turns * C
    x = (6.283185307179586 * (scaled - libdevice.floor(scaled))).to(tl.float32)
    slope = libdevice.div_rn(pi_classes * f0, taper)
    if HAS_KNOTS:
        position = libdevice.div_rn(t.to(tl.float64) * (KNOTS - 1), SPAN.to(tl.float64))
        left = tl.minimum(libdevice.floor(position), KNOTS - 2.0)
        weight = (position - left).to(tl.float32)
        left = left.to(tl.int64)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for c in range(C):
        index = c * 1.0
        product = turns * c
        phase = (6.283185307179586 * (product - libdevice.floor(product))).to(tl.float32)
        base = tl.load(base_ptr + c)
        if HAS_KNOTS:
            knot = knots_ptr + (row * C + c) * KNOTS + left
            a = tl.load(knot, mask=inside, other=0.0)
            b = tl.load(knot + 1, mask=inside, other=0.0)
            base = base + drift * (a * (1 - weight) + b * weight)
        phase = phase + base
        first = tl.where(c == 0, 1.0, 0.0)
        flat = libdevice.floor(libdevice.div_rn(libdevice.div_rn(start, f0) - index, C * 1.0))
        top = libdevice.ceil(libdevice.div_rn(libdevice.div_rn(top_hz, f0) - index, C * 1.0)) - 1.0
        offset = libdevice.div_rn(3.141592653589793 * (index * f0 - start), taper)
        fade_first = tl.maximum(flat + 1.0, first)
        faded = (0.5 * _cosine_sum(x, phase, fade_first, top)
                 + 0.25 * _cosine_sum(x + slope, phase + offset, fade_first, top)
                 + 0.25 * _cosine_sum(x - slope, phase - offset, fade_first, top))
        acc += _cosine_sum(x, phase, first, flat) + faded
    tl.store(out_ptr + row * T + t, acc, mask=inside)


def pulse(turns, f0, base, start, taper, knots=None, drift=0.0):
    """``nagi.class_pulse(turns, f0, phases, start, taper)`` [B, T] for
    ``phases`` = ``base`` [classes] plus ``drift`` times ``knots`` [B,
    classes, K] interpolated over the T samples as ``nagi.drift_phases``."""
    turns = turns.double().contiguous()
    f0 = f0.float().contiguous()
    base = base.float().contiguous()
    batch, samples = turns.shape
    classes = base.shape[0]
    out = torch.empty(batch, samples, device=turns.device, dtype=torch.float32)
    knots_arg = knots.float().contiguous() if knots is not None else out
    _pulse[(batch, triton.cdiv(samples, PULSE_BLOCK))](
        turns, f0, base, knots_arg, out, samples, knots.shape[-1] if knots is not None else 2,
        max(samples - 1, 1), float(drift), float(start), float(start + taper), math.pi * classes, float(taper),
        C=classes, HAS_KNOTS=knots is not None, BLOCK=PULSE_BLOCK,
    )
    return out


class BlockFIR(torch.autograd.Function):
    """``(x, kernels, hop, window) -> y`` [B, L, window], all FP32; ``x``
    must hold ``(L - 1) * hop + window + K - 1`` samples and gets no gradient."""

    @staticmethod
    def forward(ctx, x, kernels, hop, window):
        x, kernels = x.contiguous(), kernels.contiguous()
        batch, blocks, channels, taps = kernels.shape
        y = torch.empty(batch, blocks, window, device=x.device, dtype=torch.float32)
        _fir[(batch * blocks, triton.cdiv(window, BLOCK))](
            x, kernels, y, x.shape[-1], blocks, HOP=hop, C=channels, K=taps, W=window, BLOCK=BLOCK, BLOCK_K=BLOCK_K,
        )
        ctx.save_for_backward(x)
        ctx.shape, ctx.hop = kernels.shape, hop
        return y

    @staticmethod
    def backward(ctx, gy):
        (x,) = ctx.saved_tensors
        return None, fir_kernel_grad(x, gy.float(), ctx.shape, ctx.hop), None, None
