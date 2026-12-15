import json
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from rvc.rectified import nagi, nagi2
from rvc.rectified.vocoder import GENERATORS, generator_architecture

RECIPES = Path(__file__).resolve().parents[1] / "rvc" / "configs" / "rectified"
OPTIONS = ("irregular_source", "breath_noise", "cycle_controls", "peak_shortcut", "free_headroom", "mel_f0")
HOPS = {32000: 320, 40000: 400, 44100: 512, 48000: 480}


def _build(cls, rate=48000, **options):
    recipe = json.loads((RECIPES / "nagi2" / f"{rate}.json").read_text(encoding="utf-8"))
    model = {key: value for key, value in recipe["model"].items() if key not in OPTIONS}
    if cls is nagi2.Nagi2:
        model.update({key: recipe["model"][key] for key in OPTIONS})
    model.update(options)
    return cls(rate, 128, HOPS[rate], mel_fmax=rate / 2, **model)


def test_registered_as_its_own_architecture():
    assert GENERATORS[nagi2.ARCHITECTURE] is nagi2.Nagi2
    assert generator_architecture(_build(nagi2.Nagi2)) == nagi2.ARCHITECTURE
    assert generator_architecture(_build(nagi.Nagi)) == nagi.ARCHITECTURE


def test_everything_off_is_nagi():
    torch.manual_seed(0)
    old = _build(nagi.Nagi, mel_f0=False).eval()
    new = _build(nagi2.Nagi2, **dict.fromkeys(OPTIONS, False)).eval()
    new.load_state_dict(old.state_dict())
    mel, f0 = torch.randn(1, 128, 30) * 0.5, torch.full((1, 30), 180.0)
    f0[:, 20:] = 0
    torch.manual_seed(1)
    expected = old(mel, f0)
    torch.manual_seed(1)
    assert torch.equal(new(mel, f0), expected)


@pytest.mark.parametrize("rate", sorted(HOPS))
def test_recipe_renders_and_trains(rate):
    generator = _build(nagi2.Nagi2, rate).train()
    frames = 12
    target = torch.randn(2, 1, frames * HOPS[rate]) * 0.1
    audio, harmonic = generator(torch.randn(2, 128, frames) * 0.5, torch.full((2, frames), 150.0), target=target,
                                return_harmonic=True)
    assert audio.shape == harmonic.shape == (2, 1, frames * HOPS[rate])
    (audio.square().mean() + harmonic.square().mean()).backward()
    assert generator.extra_head.weight.grad.abs().sum() > 0
    assert generator.cycle_input.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("peak_shortcut", [False, True])
def test_extra_head_starts_where_meant_whatever_the_options(peak_shortcut):
    generator = _build(nagi2.Nagi2, peak_shortcut=peak_shortcut)
    irregular, breath = generator.extra_head.bias.split(generator.extra_splits)
    assert torch.all(irregular == nagi2.IRREGULAR_INIT_LOGIT)
    assert torch.all(breath == nagi2.BREATH_GAIN_BIAS - nagi.PULSE_GAIN_BIAS)
    # No extra head at all: builds.
    _build(nagi2.Nagi2, peak_shortcut=peak_shortcut, irregular_source=False, breath_noise=False)


def test_regular_pulses_are_nagis_kernels():
    generator = _build(nagi2.Nagi2)
    bands, steps = generator.bands, 3
    log_gain, scatter, turn = (torch.randn(1, bands, steps) for _ in range(3))
    expected = nagi.Nagi._pulse_kernels(generator, log_gain, scatter, turn)
    regular = generator._pulse_kernels(log_gain, scatter, turn, torch.randn(1, bands, steps), True)
    assert torch.equal(regular, expected)
    # A vanishing irregular share leaves Nagi's.
    fading = generator._pulse_kernels(log_gain, scatter, turn, torch.full((1, bands, steps), -40.0))
    assert torch.allclose(fading[:, :, :2], expected, atol=1e-6)


def test_breath_reads_the_mels_band_mean():
    generator = _build(nagi2.Nagi2)
    matrix = generator.breath_shortcut
    assert torch.allclose(matrix.sum(0), torch.ones(generator.bands))
    flat = torch.full((1, 128, 4), -3.0)
    assert torch.allclose(nagi2.band_mean_levels(flat, matrix), torch.full((1, generator.bands, 4), -3.0))


def test_pulse_shares_keep_the_filters_power():
    generator = _build(nagi2.Nagi2)
    bands, steps = generator.bands, 3
    log_gain = torch.zeros(1, bands, steps)
    kernels = generator._pulse_kernels(log_gain, torch.randn(1, bands, steps), torch.zeros(1, bands, steps),
                                       torch.randn(1, bands, steps))
    alone = generator._pulse_kernels(log_gain, torch.full((1, bands, steps), -30.0), torch.zeros(1, bands, steps),
                                     torch.full((1, bands, steps), -30.0))
    # Up to what the taps' fade trims of the longer responses.
    power = kernels.square().sum((2, 3))
    assert torch.allclose(power, alone.square().sum((2, 3)), rtol=0.02)


def test_irregular_pulse_has_subharmonics():
    generator = _build(nagi2.Nagi2).eval()
    samples = 48000
    cf0 = torch.full((1, samples // 480), 200.0)
    pulses, _, breath = generator._sources(cf0, samples)
    assert pulses.shape[1] == 3 and breath.shape == (1, 1, samples)
    spectrum = torch.fft.rfft(pulses[0] * torch.hann_window(samples)).abs()
    # 100 Hz, half the pitch: only the irregular pulse has it.
    assert spectrum[2, 100] > 20 * spectrum[0, 100]


def test_peak_shortcut_reads_the_harmonic_not_the_gap():
    generator = _build(nagi2.Nagi2)
    assert float(generator.peak_centers[4]) == 400.0
    mels = generator.peak_mels
    centre = torch.zeros(1, generator.bands, 1)
    at = lambda hz: int(torch.argmin((mels - hz).abs()))
    # At 200 Hz the harmonic nearest the 400 Hz band centre is 400 Hz: a loud mel band next to it is read...
    level = torch.full((1, 128, 1), -5.0)
    level[0, at(420.0)] = 0.0
    assert abs(float(mels[at(420.0)]) - 400.0) <= nagi2.PEAK_REACH * 200.0
    assert generator._peak_levels(level, torch.full((1, 1), 200.0), centre)[0, 4, 0] == 0.0
    # ...one in the gap to the next harmonic is not, though within half an f0 of the centre.
    level = torch.full((1, 128, 1), -5.0)
    level[0, at(490.0)] = 0.0
    assert generator._peak_levels(level, torch.full((1, 1), 200.0), centre)[0, 4, 0] < 0.0


def test_locked_pulses_leave_the_irregular_share_alone():
    generator = _build(nagi2.Nagi2).train()
    frames = 12
    target = torch.randn(1, 1, frames * 480) * 0.1
    _, regular = generator(torch.randn(1, 128, frames) * 0.5, torch.full((1, frames), 150.0), target=target,
                           return_harmonic=True)
    regular.square().mean().backward()
    # The extra head (irregular share and breath) gets no gradient from them at all.
    grad = generator.extra_head.weight.grad
    assert grad is None or grad[:generator.extra_splits[0]].abs().max() == 0
    assert generator.head.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("cls", (nagi.Nagi, nagi2.Nagi2))
def test_block_wise_render_is_the_whole_one(cls, monkeypatch):
    generator = _build(cls).eval()
    mel, f0 = torch.randn(1, 128, 40) * 0.5, torch.full((1, 40), 170.0)
    f0[:, 25:30] = 0
    with torch.no_grad():
        torch.manual_seed(2)
        whole = generator(mel, f0)
        monkeypatch.setattr(nagi, "DSP_BLOCKS", 37)
        monkeypatch.setattr(nagi, "PULSE_CHUNK", 1001)
        torch.manual_seed(2)
        pieces = generator(mel, f0)
    assert torch.allclose(whole, pieces, atol=1e-5 * whole.abs().max().item())


cuda = pytest.mark.skipif(not torch.cuda.is_available() or nagi.nagi_triton is None, reason="needs CUDA and Triton")


@cuda
@pytest.mark.parametrize("drift", (False, True))
def test_triton_pulse_is_class_pulse(drift):
    torch.manual_seed(0)
    batch, samples, classes = 2, 4000, 32
    f0 = (90 + 400 * torch.rand(batch, 1)).expand(batch, samples).cuda()
    turns = torch.remainder(torch.cumsum(f0.double() / 48000, -1), 1.0)
    base = torch.rand(classes).cuda() * 6.28
    knots = torch.randn(batch, classes, 6).cuda() if drift else None
    phases = base.view(1, -1, 1) + (nagi.drift_phases(knots, samples, 0, samples) if drift else 0.0)
    expected = nagi.class_pulse(turns, f0, phases.expand(batch, -1, samples), 22000.0, 1000.0)
    got = nagi.nagi_triton.pulse(turns, f0, base, 22000.0, 1000.0, knots, 1.0)
    assert (got - expected).abs().max() < 1e-5 * expected.abs().max()


@cuda
@pytest.mark.parametrize("channels, taps, hop", ((3, 1104, 60), (13, 280, 30)))
def test_block_fir_gradient_by_fft(channels, taps, hop):
    torch.manual_seed(0)
    batch, blocks, window = 2, 40, 4 * hop
    x = torch.randn(batch, channels, (blocks - 1) * hop + window + taps - 1).cuda()
    kernels = (torch.randn(batch, blocks, channels, taps) * 0.03).cuda().requires_grad_()
    grad = torch.randn(batch, blocks, window).cuda()
    got, = torch.autograd.grad(nagi.nagi_triton.BlockFIR.apply(x, kernels, hop, window), kernels, grad)
    # The grouped convolution Nagi falls back to off CUDA.
    segments = x.unfold(-1, window + taps - 1, hop).transpose(1, 2)
    direct = F.conv1d(segments.reshape(1, -1, window + taps - 1), kernels.flip(-1).reshape(-1, 1, taps),
                      groups=batch * blocks * channels).view(batch, blocks, channels, window).sum(2)
    expected, = torch.autograd.grad(direct, kernels, grad)
    assert (got - expected).abs().max() < 1e-5 * expected.abs().max()


def test_irregular_cycle_starts_with_the_regular_one():
    generator = _build(nagi2.Nagi2).train()
    samples = 4800
    cf0 = torch.full((2, samples // 480), 150.0)
    target = torch.randn(2, samples) * 0.1
    for seed in range(4):
        torch.manual_seed(seed)
        generator._sources(cf0, samples, target)
        # The random start and the lock are the regular cycle's; only the first step's wander differs.
        gap = torch.remainder(generator.irregular_cycles[:, 0] - generator.cycle_turns[:, 0] + 0.5, 1.0) - 0.5
        assert gap.abs().max() < 2 * 150 / 48000


def test_peak_levels_read_one_harmonic_and_come_in_chunks():
    generator = _build(nagi2.Nagi2)
    frames = nagi2.PEAK_FRAMES + 7
    level = torch.randn(1, 128, frames)
    cf0 = torch.full((1, frames), 300.0)
    centre = torch.randn(1, generator.bands, frames)
    whole = generator._peak_chunk(level, cf0, centre)
    assert torch.equal(generator._peak_levels(level, cf0, centre), whole)


def test_free_headroom_starts_shut_and_learns():
    generator = _build(nagi2.Nagi2).train()
    assert torch.all(generator.free_headroom == 0)
    frames = 12
    f0 = torch.full((1, frames), 150.0)
    f0[:, 6:] = 0
    audio = generator(torch.randn(1, 128, frames) * 0.5, f0)
    audio.square().mean().backward()
    assert generator.free_headroom.grad.abs().sum() > 0


def test_peak_levels_glide_between_harmonics():
    generator = _build(nagi2.Nagi2)
    mels = generator.peak_mels
    at = lambda hz: int(torch.argmin((mels - hz).abs()))
    centre = torch.zeros(1, generator.bands, 1)
    # Band centre 400 Hz at a 160 Hz pitch: halfway between harmonics 2 (320 Hz) and 3 (480 Hz).
    level = torch.full((1, 128, 1), -5.0)
    level[0, at(320.0)], level[0, at(480.0)] = -1.0, -3.0
    peak = generator._peak_levels(level, torch.full((1, 1), 160.0), centre)[0, 4, 0]
    assert torch.isclose(peak, torch.tensor(-2.0))


def test_roughness_keeps_its_band_on_a_short_clip():
    modulation = nagi2.roughness(2, 300, 48000, "cpu")
    assert modulation.shape == (2, 300)
    assert modulation.abs().max() > 0


def test_lock_keeps_the_irregular_cycles_parity():
    generator = _build(nagi2.Nagi2).train()
    samples = 48000
    cf0 = torch.full((1, samples // 480), 150.0)
    # A target a third of a cycle off the free one: wraps of the two fall apart.
    time = torch.arange(samples) / 48000
    target = torch.cos(2 * torch.pi * 150.0 * time + 2.0).unsqueeze(0)
    torch.manual_seed(0)
    generator._sources(cf0, samples, target)
    step = torch.diff(generator.irregular_cycles, dim=-1)
    # Over two cycles, only the wrap from 2 to 0 may jump.
    step = torch.remainder(step + 1.0, 2.0) - 1.0
    assert step.abs().max() < 0.05


def _comb(generator, true, frames):
    """Log mel [B, mels, frames] with a peak at each harmonic of ``true`` [B]."""
    mels = generator.f0_mels.view(1, -1, 1)
    harmonics = torch.arange(1, 30).view(1, 1, -1) * true.view(-1, 1, 1)
    return torch.log(torch.exp(-((mels - harmonics) / 25.0).square()).sum(2, keepdim=True) + 1e-3).expand(-1, -1, frames)


@pytest.mark.parametrize("cls", (nagi.Nagi, nagi2.Nagi2))
def test_mel_f0_finds_the_mels_harmonics(cls):
    generator = _build(cls)
    true = torch.tensor([206.0, 388.0])
    frames = nagi.MEL_F0_FRAMES + 20
    f0 = torch.tensor([200.0, 400.0]).view(-1, 1).expand(-1, frames).clone()
    f0[:, -1] = 0
    refined = generator._refine_f0(_comb(generator, true, frames), f0)
    # From 3% off to within the mel's resolution.
    assert torch.all((refined[:, :-1] / true.view(-1, 1) - 1).abs() < 0.006)
    assert torch.all(refined[:, -1] == 0)


@pytest.mark.parametrize("cls", (nagi.Nagi, nagi2.Nagi2))
def test_mel_f0_moves_only_an_f0_clearly_off(cls, monkeypatch):
    generator = _build(cls)
    f0 = torch.full((1, 40), 200.0)
    off = {0.004: 0.0, -0.009: 0.0, 0.0125: 0.5 * 0.0125, -0.015: -0.015, 0.03: 0.03}
    for found, moved in off.items():
        monkeypatch.setattr(generator, "_f0_ratio", lambda level, f0: torch.full_like(f0, 1 + found))
        refined = generator._refine_f0(torch.zeros(1, 128, 40), f0)
        assert torch.allclose(refined, f0 * (1 + moved), atol=2e-3)
    # A few stray frames move nothing.
    stray = torch.ones(1, 40)
    stray[:, 18:22] = 1.03
    monkeypatch.setattr(generator, "_f0_ratio", lambda level, f0: stray)
    assert torch.equal(generator._refine_f0(torch.zeros(1, 128, 40), f0), f0)
