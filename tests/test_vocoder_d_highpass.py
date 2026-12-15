"""The discriminator's input high-pass (``d_highpass_hz``)."""

import math

import pytest
import torch

from rvc.rectified import chouwagan
from rvc.rectified.train_vocoder import Adversary, Discriminators

SR = 44100


def _adversary(highpass_hz):
    settings = {"discriminator": {"mrd_fft_sizes": [512], "mrd_hop_sizes": [128], "mrd_win_lengths": [512],
                                  "d_highpass_hz": highpass_hz}}
    net = Discriminators(chouwagan.build_families(settings["discriminator"], SR))
    return Adversary(net, net, settings, SR)


def _tone(hz, seconds=0.6):
    t = torch.arange(int(SR * seconds)) / SR
    return torch.sin(2 * math.pi * hz * t).view(1, 1, -1)


def test_rumble_is_removed_and_the_voice_band_kept():
    adversary = _adversary(50.0)
    middle = slice(SR // 10, -SR // 10)
    rumble = adversary._input(_tone(20.0))[..., middle]
    voice = adversary._input(_tone(200.0))
    assert rumble.abs().max() < 0.01
    assert torch.allclose(voice[..., middle], _tone(200.0)[..., middle], atol=1e-3)


def test_gradient_reaches_the_generator_and_off_is_identity():
    adversary = _adversary(50.0)
    x = _tone(200.0).clone().requires_grad_(True)
    adversary._input(x).square().sum().backward()
    assert x.grad.abs().sum() > 0
    y = torch.randn(2, 1, 4000)
    assert torch.equal(_adversary(0.0)._input(y), y)


def test_needs_the_sample_rate():
    settings = {"discriminator": {"mrd_fft_sizes": [512], "mrd_hop_sizes": [128], "mrd_win_lengths": [512],
                                  "d_highpass_hz": 50.0}}
    net = Discriminators(chouwagan.build_families(settings["discriminator"], SR))
    with pytest.raises(ValueError):
        Adversary(net, net, settings)


def test_resolution_lists_of_different_lengths_are_refused():
    with pytest.raises(ValueError):
        chouwagan.build_families({"mrd_fft_sizes": [512, 1024], "mrd_hop_sizes": [128], "mrd_win_lengths": [512, 1024]}, SR)
