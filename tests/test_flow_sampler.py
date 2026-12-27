"""The rectified flow's sampler and the converter's vocoder joins."""

import torch

from rvc.rectified.flow import Conditioning, RectifiedFlow
from rvc.rectified.flow.sampling import time_grid
from rvc.rectified.infer import VOCODER_JOIN_SEARCH, RectifiedConverter


def _flow(mean_flow=False):
    torch.manual_seed(0)
    return RectifiedFlow(
        n_mels=8, speaker_count=2, content_channels=16, hidden_channels=16, encoder_layers=1,
        speaker_channels=8, backbone_args=dict(channels=32, layers=1, kernel_size=3, adaln=True),
        mean_flow=mean_flow,
    ).eval()


def _inputs(frames=40):
    return Conditioning(
        content=torch.randn(1, frames, 16), f0=torch.full((1, frames), 200.0), energy=torch.zeros(1, frames),
        speaker=torch.tensor([0]), mask=torch.ones(1, 1, frames),
    )


def test_the_grid_closes_in_on_the_mel():
    times = time_grid(8, 0.0, "cpu")
    steps = times.diff()
    assert times[0] == 0 and times[-1] == 1
    assert bool((steps[1:] < steps[:-1]).all())
    assert torch.allclose(time_grid(4, 0.0, "cpu", dense_end=False), torch.linspace(0, 1, 5))


def test_each_step_is_the_midpoint_rule():
    flow, inputs = _flow(), _inputs()
    noise = torch.randn(1, flow.channels, 40)
    cond, voice = flow.encoder(inputs), flow.encoder.voice(inputs.speaker)

    def velocity(x, t):
        return flow.backbone(x, torch.full((1,), float(t)), cond, inputs.mask, voice)

    x, times = noise.clone(), time_grid(3, 0.0, "cpu")
    for now, after in zip(times, times[1:]):
        h = after - now
        x = x + h * velocity(x + 0.5 * h * velocity(x, now), now + 0.5 * h)
    calls = []
    out = flow.sample(inputs, steps=3, noise=noise, callback=lambda: calls.append(1))
    assert torch.allclose(out, flow._decode(x), atol=1e-6)
    assert len(calls) == 3


def test_guidance_and_mean_flow_sample():
    inputs = _inputs()
    guided = _flow().sample(inputs, steps=2, cfg_scale=2.0)
    assert guided.shape == (1, 8, 40) and bool(torch.isfinite(guided).all())
    mean = _flow(mean_flow=True).sample(inputs, steps=1, cfg_scale=2.0)
    assert mean.shape == (1, 8, 40) and bool(torch.isfinite(mean).all())


def test_mean_flow_midpoint_override():
    flow, inputs = _flow(mean_flow=True), _inputs()
    noise = torch.randn(1, flow.channels, 40)
    cond, voice = flow.encoder(inputs), flow.encoder.voice(inputs.speaker)

    def velocity(x, t):
        return flow.backbone(x, torch.full((1,), float(t)), cond, inputs.mask, voice, None, None)

    x, times = noise.clone(), time_grid(3, 0.0, "cpu", dense_end=True)
    for now, after in zip(times, times[1:]):
        h = after - now
        x = x + h * velocity(x + 0.5 * h * velocity(x, now), now + 0.5 * h)
    out = flow.sample(inputs, steps=3, noise=noise, midpoint=True)
    assert torch.allclose(out, flow._decode(x), atol=1e-6)

    guided = flow.sample(inputs, steps=2, cfg_scale=2.0, midpoint=True)
    assert guided.shape == (1, 8, 40) and bool(torch.isfinite(guided).all())


def test_vocoder_joins_fall_in_quiet_unvoiced_frames():
    converter = RectifiedConverter.__new__(RectifiedConverter)
    converter.vocoder_config = {"data": {"n_mels": 4}}
    frames, chunk = 1000, 300
    mel = torch.zeros(1, 4, frames)
    f0 = torch.full((1, frames), 150.0)
    # A quiet voiced frame and a louder unvoiced one before the first join.
    mel[..., 250] = -5.0
    f0[:, 230] = 0.0
    bounds = converter._joins(mel, f0, chunk)
    assert bounds[0] == 0 and bounds[-1] == frames
    assert bounds[1] == 230
    assert all(0 < b - a <= chunk for a, b in zip(bounds, bounds[1:]))
    # With nothing unvoiced near, the quietest frame in the search window.
    f0[:, 230] = 150.0
    assert converter._joins(mel, f0, chunk)[1] == 250
    assert chunk - VOCODER_JOIN_SEARCH <= converter._joins(mel, f0, chunk)[2] - 250 <= chunk
