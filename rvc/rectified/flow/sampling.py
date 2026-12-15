"""The sampler's time grid and speaker guidance."""

from dataclasses import dataclass

import torch

from rvc.rectified.flow.conditioning import Conditioning

#: How far the guided velocity's spread is pulled back to the unguided one's,
#: against oversaturation.
GUIDANCE_RESCALE = 0.7


def time_grid(steps: int, start: float, device, dense_end: bool = True) -> torch.Tensor:
    """``steps + 1`` times from ``start`` to 1.

    ``dense_end`` spaces them as 1 - (1 - u)^2, closer together towards 1,
    where the trajectory bends: on a fine-tuned flow the velocity at a step's
    middle departs from the step's chord by 0.02% of it half-way and by 4.6%
    over the last sixteenth. Against a converged solution, 8 midpoint steps
    on this grid are 1.6x closer than on an even one. Even otherwise."""
    u = torch.linspace(0.0, 1.0, steps + 1, device=device)
    g = 1.0 - (1.0 - u).square() if dense_end else u
    g[0], g[-1] = 0.0, 1.0
    return start + (1.0 - start) * g


@dataclass(frozen=True)
class Guidance:
    """Classifier-free guidance on the speaker: ``cfg_scale`` pushes away
    from the null speaker (1 is off), and the guided velocity's spread over
    each item is pulled ``GUIDANCE_RESCALE`` of the way back to the unguided
    one's."""

    cfg_scale: float = 1.0

    @property
    def on(self) -> bool:
        return self.cfg_scale != 1.0

    def variants(self, inputs: Conditioning, null_speaker: int) -> list:
        """The speaker of each pass: the plain one, then the null speaker
        when guidance is on."""
        speakers = [inputs.speaker]
        if self.on:
            speakers.append(torch.full_like(inputs.speaker, null_speaker))
        return speakers

    def combine(self, passes, mask: torch.Tensor) -> torch.Tensor:
        """The guided velocity, from the passes in ``variants``' order."""
        plain = passes[0]
        if not self.on:
            return plain
        guided = plain + (self.cfg_scale - 1.0) * (plain - passes[1])
        rescaled = guided * self._spread(plain, mask) / self._spread(guided, mask).clamp_min(1e-6)
        return GUIDANCE_RESCALE * rescaled + (1.0 - GUIDANCE_RESCALE) * guided

    @staticmethod
    def _spread(velocity: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """RMS of ``velocity`` [B, channels, T] over each item's frames."""
        count = mask.sum((1, 2)).clamp_min(1.0) * velocity.shape[1]
        return ((velocity.square() * mask).sum((1, 2)) / count).sqrt()[:, None, None]
