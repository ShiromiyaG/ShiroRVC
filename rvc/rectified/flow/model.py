"""The rectified flow: its losses, its sampler and how its weights load."""

import math
from typing import Callable, NamedTuple, Optional

import torch
from torch import nn

from rvc.rectified.flow.backbone import AuxDecoder, LYNXNet2Backbone
from rvc.rectified.flow.conditioning import ConditionEncoder, Conditioning, HarmonicPrior
from rvc.rectified.flow.sampling import Guidance, time_grid

#: Share of the frames that get the second time under ``dual_timestep``.
DUAL_TIMESTEP_SHARE = 0.25
#: Share of the mean-flow items trained at a zero span: the velocity itself
#: under a guidance scale, which the other items' targets read.
BOUNDARY_SHARE = 0.25
#: Inputs that start at zero, so a checkpoint from before them loads unchanged.
ZERO_INPUTS = ("encoder.tension.", "backbone.span_mlp.", "backbone.guide_mlp.")
#: What a model without the input leaves out of the weights it loads.
DROPPED_INPUTS = ("backbone.span_mlp.", "backbone.guide_mlp.", "backbone.step.", "encoder.phonation.")
#: The per-bin mel statistics; a checkpoint from before them keeps the identity.
MEL_STATS = ("mel_shift", "mel_scale")
#: Floor of a bin's spread, in the data's normalisation, so a bin that hardly
#: moves is not blown up into noise.
MIN_MEL_SCALE = 0.1


class MeanFlowLosses(NamedTuple):
    """The losses of the share of a batch that trains the mean velocity.
    Only ``objective`` is optimised; the rest are detached, to read."""

    #: Mean-flow loss under ``adaptive_weight``.
    objective: torch.Tensor
    #: The rest of the batch's flow loss, unweighted.
    flow: torch.Tensor
    #: Mean-flow loss, unweighted, as MeanFlow's residual: alike at any alpha.
    mean: torch.Tensor


def adaptive_weight(error: torch.Tensor) -> torch.Tensor:
    """MeanFlow's per-item loss weight, 1 / (error + c): each item pulls alike
    whatever its error, which a bootstrapped target far off would otherwise
    dominate."""
    return (error.detach() + 1e-3).reciprocal()


class RectifiedFlow(nn.Module):
    """Velocity field from Gaussian noise (t = 0) to the normalised log mel
    (t = 1), conditioned per frame.

    With an ``aux_decoder`` and ``t_start`` > 0 it is DiffSinger's shallow
    flow: trained on ``t >= t_start`` only, and sampling starts there from the
    aux decoder's mel mixed with noise.

    With ``mean_flow`` the backbone also learns the mean velocity over a step
    (MeanFlow), which sampling then takes in any number of steps, one
    included, under a speaker guidance scale it reads; the velocity at a time
    is still the same network at a zero span and a scale of 1.

    The mel goes in and out in the data's normalisation; inside, each bin is
    normalised again by ``set_mel_stats``' statistics. With
    ``contrast_band_edges`` it carries, after its ``n_mels`` bins, the
    harmonic contrast of those bands that a ChouwaGAN vocoder reads, which
    the mel cannot show: ``channels`` rows in all.
    """

    def __init__(
        self,
        n_mels: int,
        speaker_count: int,
        content_channels: int = 768,
        hidden_channels: int = 384,
        encoder_layers: int = 4,
        speaker_channels: int = 256,
        pitch_fourier: int = 0,
        harmonic_prior: Optional[dict] = None,
        breathiness: bool = False,
        key_shift: bool = False,
        speed: bool = False,
        backbone: str = "lynxnet2",
        backbone_args: Optional[dict] = None,
        aux_decoder: Optional[dict] = None,
        t_start: float = 0.0,
        aux_grad: float = 0.1,
        tension: bool = False,
        dual_timestep: bool = False,
        mean_flow: bool = False,
        contrast_band_edges: Optional[list] = None,
    ):
        """``harmonic_prior`` is the mel's ``sample_rate``, ``n_fft``, ``fmin``
        and ``fmax``, or None for no prior. ``aux_decoder`` is ``AuxDecoder``'s
        arguments, or None for a flow from pure noise; ``aux_grad`` scales its
        gradient into the encoder and the speaker table. ``backbone`` is kept
        because configs and exports name it; LYNXNet2 is the only one.
        ``dual_timestep`` trains a share of each item's frames at a second
        time, as DiffSinger does. ``mean_flow`` gives the backbone the length
        of a step and a guidance scale to read (Geng et al., "Mean Flows for
        One-step Generative Modeling" and "Improved Mean Flows"), trained by
        α-Flow's objective (Zhang et al., "AlphaFlow: Understanding and
        Improving MeanFlow Models")."""
        super().__init__()
        if backbone != "lynxnet2":
            raise ValueError(f"Only the lynxnet2 backbone is supported, not {backbone!r}.")
        self.n_mels = int(n_mels)
        self.contrast_band_edges = [float(hz) for hz in contrast_band_edges or ()]
        self.channels = self.n_mels + (len(self.contrast_band_edges) + 1 if self.contrast_band_edges else 0)
        self.hidden_channels = int(hidden_channels)
        self.encoder = ConditionEncoder(
            content_channels,
            hidden_channels,
            speaker_count,
            speaker_channels,
            encoder_layers,
            pitch_fourier,
            HarmonicPrior(n_mels=n_mels, **harmonic_prior) if harmonic_prior else None,
            breathiness,
            key_shift,
            speed,
            tension,
        )
        self.backbone = LYNXNet2Backbone(
            self.channels, hidden_channels, span=bool(mean_flow), **(backbone_args or {})
        )
        self.aux = AuxDecoder(hidden_channels, self.channels, **aux_decoder) if aux_decoder else None
        # Time and speaker reach the network through these; on AdamW, where
        # gradient clipping bounds the step, since Muon's step ignores the
        # gradient's size.
        conditioning = [
            self.backbone.time_mlp, self.backbone.span_mlp, self.backbone.guide_mlp, *self.speaker_layers(),
        ]
        for module in filter(None, conditioning):
            for child in module.modules():
                child.use_adamw = True
        self.t_start = float(t_start) if self.aux is not None else 0.0
        self.aux_grad = float(aux_grad)
        self.dual_timestep = bool(dual_timestep)
        #: Draws training's noise, times and dropouts when set, so they do
        #: not depend on what else draws from the global generator.
        self.generator = None
        self.register_buffer("mel_shift", torch.zeros(self.channels, 1))
        self.register_buffer("mel_scale", torch.ones(self.channels, 1))

    @property
    def speaker_count(self) -> int:
        return self.encoder.speaker_count

    @property
    def starts_from_aux(self) -> bool:
        """Whether sampling starts from the aux decoder's mel."""
        return self.t_start > 0

    @torch.no_grad()
    def set_mel_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        """Normalise each mel bin inside the model by its ``mean`` and ``std``
        [channels], taken over the training set in the data's normalisation."""
        self.mel_shift.copy_(mean.view(-1, 1))
        self.mel_scale.copy_(std.view(-1, 1).clamp_min(MIN_MEL_SCALE))

    def _encode(self, mel):
        return (mel - self.mel_shift) / self.mel_scale

    def _decode(self, mel):
        return mel * self.mel_scale + self.mel_shift

    def speaker_layers(self) -> list:
        """The layers the speaker's embedding reaches the network through,
        None for one the model lacks. The adaLN ones take the time as well."""
        layers = [self.encoder.speaker_proj, self.backbone.voice]
        layers += [layer.modulation for layer in self.backbone.layers]
        if self.aux is not None:
            layers += [block.speaker for block in self.aux.blocks]
        return layers

    def _drop_speakers(self, speaker, speaker_dropout):
        if speaker_dropout <= 0:
            return speaker
        dropped = torch.rand(speaker.shape, device=speaker.device, generator=self.generator) < speaker_dropout
        return torch.where(dropped, torch.full_like(speaker, self.speaker_count), speaker)

    @staticmethod
    def _on_path(noise, mel, t):
        """The point at ``t`` [B], or [B, T] for a time per frame, on the
        straight path from ``noise`` to ``mel``."""
        mix = t[:, None, None] if t.dim() == 1 else t[:, None, :]
        return (1.0 - mix) * noise + mix * mel

    def _item_error(self, prediction, target, mask):
        """Squared error per item [B], over its frames and channels."""
        error = (prediction.float() - target.float()).square() * mask
        return error.sum((1, 2)) / (mask.sum((1, 2)) * self.channels).clamp_min(1.0)

    def _flow_error(self, mel, noise, cond, voice, mask, t, backbone):
        """Flow loss per item [B] on the path from ``noise`` to ``mel``;
        ``t`` is [B], or [B, T] for a time per frame."""
        prediction = backbone(self._on_path(noise, mel, t), t, cond, mask, voice)
        return self._item_error(prediction, mel - noise, mask)

    def _aux_loss(self, mel, cond, voice, mask):
        """The aux decoder's L1, or None without one."""
        if self.aux is None:
            return None
        cond, voice = (
            value * self.aux_grad + value.detach() * (1.0 - self.aux_grad) for value in (cond, voice)
        )
        error = (self.aux(cond, mask, voice).float() - mel.float()).abs() * mask
        return error.sum() / (mask.sum() * self.channels).clamp_min(1.0)

    @torch.no_grad()
    def _mean_targets(self, mel, noise, inputs: Conditioning, cond, voice, backbone, guidance_max, alpha):
        """The state, time, span, guidance scale (None without the input) and
        target of the items that train the mean velocity, over steps between
        two drawn times, and the ``alpha`` each took: 1 at a zero span.

        α-Flow's target: the item's own velocity over the first ``alpha`` of
        the step, then the network's mean velocity from where that ends. 1 is
        the flow-matching target; towards 0 it is MeanFlow's, without the
        derivative. With ``guidance_max`` over 1 each item draws a speaker
        guidance scale up to it and trains the mean of the velocity guided by it."""
        mask, batch, device = inputs.mask, mel.shape[0], mel.device
        first, second = (self._times(batch, device) for _ in range(2))
        t, span = torch.minimum(first, second), (first - second).abs()
        span = span * (torch.rand(batch, device=device, generator=self.generator) >= BOUNDARY_SHARE)
        x_t = self._on_path(noise, mel, t)
        velocity = mel - noise
        guidance = None if self.backbone.guide_mlp is None else torch.ones_like(t)
        if guidance_max > 1.0:
            # Log-uniform: the smaller scales are the ones used most.
            draw = torch.rand(batch, device=device, generator=self.generator)
            guidance = torch.exp(draw * math.log(guidance_max))
            null = inputs._replace(speaker=torch.full_like(inputs.speaker, self.speaker_count))
            path, free = backbone(
                torch.cat((x_t, x_t)), torch.cat((t, t)), torch.cat((cond, self.encoder(null))),
                torch.cat((mask, mask)), torch.cat((voice, self.encoder.voice(null.speaker))),
                None, torch.cat((guidance, guidance)),
            ).chunk(2)
            # The guided velocity, from the item's own and the network's
            # guided and speaker-free ones.
            push = (1.0 - 1.0 / guidance)[:, None, None]
            velocity = velocity + push * (path - free) * mask
        share = torch.where(span > 0, torch.full_like(span, alpha), torch.ones_like(span))
        target = velocity
        if alpha < 1.0:
            ahead = share * span
            later = backbone(x_t + ahead[:, None, None] * velocity, t + ahead, cond, mask, voice,
                             span - ahead, guidance)
            target = share[:, None, None] * velocity + (1.0 - share[:, None, None]) * later
        return x_t, t, span, guidance, target, share

    def _times(self, batch, device):
        """Times over the trained range, stratified across the batch so every
        batch spans the range."""
        u = (torch.arange(batch, device=device) + torch.rand(batch, device=device, generator=self.generator)) / batch
        u = u[torch.randperm(batch, device=device, generator=self.generator)]
        return self.t_start + (1.0 - self.t_start) * u

    def _train_times(self, batch, frames, device):
        """A time per item, [B]; under ``dual_timestep`` a share of each
        item's frames gets a second one, [B, T]."""
        t = self._times(batch, device)
        if not self.dual_timestep:
            return t
        other = self._times(batch, device)
        swap = torch.rand(batch, frames, device=device, generator=self.generator) < DUAL_TIMESTEP_SHARE
        return torch.where(swap, other[:, None], t[:, None])

    @staticmethod
    def _pooled(error, frames, weighted=False):
        """Per-item ``error`` averaged over the batch's frames; ``weighted``
        applies ``adaptive_weight``."""
        weight = adaptive_weight(error) if weighted else 1.0
        return (weight * error * frames).sum() / frames.sum().clamp_min(1.0)

    def forward(self, mel, inputs: Conditioning, speaker_dropout=0.0, backbone=None, tension_dropout=0.0,
                mean_ratio=0.0, mean_guidance=1.0, alpha=1.0):
        """Flow-matching loss for normalised ``mel`` [B, channels, T], the aux
        decoder's L1 (None without one) and the ``MeanFlowLosses`` (None when
        off), all on the per-bin normalised mel. ``backbone`` stands in for
        ``self.backbone``, as its compiled wrapper does.

        The first ``mean_ratio`` of the batch trains the mean velocity instead
        of the flow, at ``_mean_targets``' ``alpha``; the whole batch then goes
        through the backbone in one pass, and every item's loss takes
        ``adaptive_weight``, as in MeanFlow. ``mean_guidance`` is the largest
        guidance scale it is trained under; 1 trains it unguided.

        ``speaker_dropout`` is the share of items trained on the null speaker,
        and ``tension_dropout`` the share trained with a flat tension, so the
        input can be turned down at inference."""
        speaker = self._drop_speakers(inputs.speaker, speaker_dropout)
        tension = inputs.tension
        if tension is not None and tension_dropout > 0:
            kept = torch.rand(tension.shape[0], 1, device=tension.device, generator=self.generator) >= tension_dropout
            tension = tension * kept
        inputs = inputs._replace(speaker=speaker, tension=tension)
        mask = inputs.mask
        mel = self._encode(mel) * mask
        cond = self.encoder(inputs)
        voice = self.encoder.voice(speaker)
        noise = torch.randn_like(mel) if self.generator is None else torch.randn(
            mel.shape, device=mel.device, dtype=mel.dtype, generator=self.generator
        )
        # The batch's head trains the mean velocity, the rest the flow.
        batch, frames = mel.shape[0], mel.shape[-1]
        mean_items = 0
        if self.backbone.span_mlp is not None:
            mean_items = min(batch - 1, int(round(mean_ratio * batch)))
        head, rest = slice(0, mean_items), slice(mean_items, None)
        # Not ``backbone or ...``: a compiled module's truth test calls len().
        backbone = self.backbone if backbone is None else backbone

        t = self._train_times(batch - mean_items, frames, mel.device)
        x, target = self._on_path(noise[rest], mel[rest], t), mel[rest] - noise[rest]
        # A zero span and a guidance scale of 1 add exactly nothing, and keep
        # those inputs in the graph, as DDP wants.
        span = None if self.backbone.span_mlp is None else t.new_zeros(batch - mean_items)
        guidance = None if self.backbone.guide_mlp is None else t.new_ones(batch - mean_items)
        if mean_items:
            head_x, head_t, head_span, head_guidance, head_target, share = self._mean_targets(
                mel[head], noise[head], inputs.map(lambda value: value[head]), cond[head], voice[head],
                backbone, mean_guidance, alpha,
            )
            if t.dim() == 2:
                head_t = head_t[:, None].expand(-1, frames)
            x, t, span, target = (
                torch.cat(pair) for pair in ((head_x, x), (head_t, t), (head_span, span), (head_target, target))
            )
            if guidance is not None:
                guidance = torch.cat((head_guidance, guidance))
        error = self._item_error(backbone(x, t, cond, mask, voice, span, guidance), target, mask)
        item_frames = mask.sum((1, 2))
        flow = self._pooled(error[rest], item_frames[rest])
        mean = None
        if mean_items:
            # The error is alpha times MeanFlow's residual, squared.
            residual = error[head] / share.square()
            mean_frames = item_frames[head]
            # Over alpha and under the residual's weight, the gradient is
            # MeanFlow's at any alpha.
            weighted = adaptive_weight(residual) * residual * share
            mean = MeanFlowLosses(
                objective=(weighted * mean_frames).sum() / mean_frames.sum().clamp_min(1.0),
                flow=flow.detach(),
                mean=self._pooled(residual, mean_frames).detach(),
            )
            flow = self._pooled(error[rest], item_frames[rest], True)
        return flow, self._aux_loss(mel, cond, voice, mask), mean

    @torch.no_grad()
    def validation_losses(self, mel, inputs: Conditioning, noise, fractions):
        """Flow loss at each of ``fractions`` of the trained time range, [len],
        from fixed ``noise``, and the aux decoder's L1 (None without one)."""
        mask = inputs.mask
        mel = self._encode(mel) * mask
        cond = self.encoder(inputs)
        voice = self.encoder.voice(inputs.speaker)
        frames = mask.sum((1, 2))
        losses = []
        for fraction in fractions:
            t = torch.full((mel.shape[0],), self.t_start + (1.0 - self.t_start) * fraction, device=mel.device)
            error = self._flow_error(mel, noise, cond, voice, mask, t, self.backbone)
            losses.append(self._pooled(error, frames))
        return torch.stack(losses), self._aux_loss(mel, cond, voice, mask)

    @torch.no_grad()
    def aux_mel(self, inputs: Conditioning) -> torch.Tensor:
        """The aux decoder's normalised mel, [B, channels, T], where sampling
        starts under ``t_start``."""
        mel = self.aux(self.encoder(inputs), inputs.mask, self.encoder.voice(inputs.speaker))
        return self._decode(mel) * inputs.mask

    @torch.no_grad()
    def sample(
        self,
        inputs: Conditioning,
        steps: int = 8,
        cfg_scale: float = 1.0,
        noise: Optional[torch.Tensor] = None,
        callback: Optional[Callable[[], None]] = None,
        start_mel: Optional[torch.Tensor] = None,
    ):
        """Integrate the ODE from ``noise`` (drawn when None) to a normalised
        mel, [B, channels, T], in ``steps`` steps; ``callback`` is called
        after each.

        Each step is the explicit midpoint rule, two passes of the network,
        on ``time_grid``'s steps closer together towards the mel. At the same
        number of passes it lands nearer the converged ODE than Euler (4.6x
        at 16 passes), Adams-Bashforth 2 (1.8x) or Heun, whose last pass reads
        the field at t = 1, where it bends most. A model trained with mean
        flow takes instead one pass per even step, of its mean velocity.

        ``cfg_scale`` is classifier-free guidance on the speaker (1 is off;
        see ``Guidance``); a mean-flow model that reads the scale takes it in
        its one pass. Under ``t_start`` sampling starts there from the aux
        decoder's mel, or from ``start_mel`` [B, channels, T] in its stead,
        as the real mel does to tell the flow's error from the aux decoder's.
        """
        batch, frames = inputs.content.shape[:2]
        mask = inputs.mask
        mean = self.backbone.span_mlp is not None
        # The mean velocity under a speaker guidance scale is one pass of a
        # network that reads the scale.
        scale = None
        if mean and self.backbone.guide_mlp is not None and cfg_scale != 1.0:
            scale = torch.full((batch,), float(cfg_scale), device=mask.device)
            cfg_scale = 1.0
        guidance = Guidance(float(cfg_scale))

        # The null speaker's pass rides along in the batch, after the plain one.
        speakers = guidance.variants(inputs, self.speaker_count)
        count = len(speakers)

        def repeat(value):
            return None if value is None else value.repeat(count, *([1] * (value.dim() - 1)))

        stacked = inputs.map(repeat)._replace(speaker=torch.cat(speakers))
        cond = self.encoder(stacked)
        voice = self.encoder.voice(stacked.speaker)

        def velocity(x, t, span=None):
            t = t.expand(batch)
            if count == 1:
                return self.backbone(x, t, cond, mask, voice, span, scale)
            passes = self.backbone(repeat(x), repeat(t), cond, stacked.mask, voice, repeat(span), repeat(scale))
            return guidance.combine(passes.chunk(count), mask)

        if noise is None:
            noise = torch.randn((batch, self.channels, frames), device=inputs.content.device)
        x, t0 = noise * mask, 0.0
        if self.starts_from_aux:
            start_mel = self.aux(cond[:batch], mask, voice[:batch]) if start_mel is None else self._encode(start_mel)
            t0 = self.t_start
            x = ((1.0 - t0) * noise + t0 * start_mel) * mask
        times = time_grid(max(1, int(steps)), t0, x.device, dense_end=not mean)
        for index in range(times.shape[0] - 1):
            now, after = times[index], times[index + 1]
            h = after - now
            if mean:
                x = x + h * velocity(x, now, h.expand(batch))
            else:
                x = x + h * velocity(x + 0.5 * h * velocity(x, now), now + 0.5 * h)
            if callback is not None:
                callback()
        return self._decode(x) * mask

def resize_speakers(state_dict: dict, speaker_count: int) -> dict:
    """Fit a checkpoint's speaker table to ``speaker_count`` speakers.

    A fine-tune's speakers are not the pretrain's, so every row starts at the
    mean of the trained speakers; the null row is kept.
    """
    key = "encoder.speaker.weight"
    table = state_dict[key]
    if table.shape[0] == speaker_count + 1:
        return state_dict
    trained, null = table[:-1], table[-1:]
    rows = trained.mean(0, keepdim=True).expand(speaker_count, -1).clone()
    state_dict = dict(state_dict)
    state_dict[key] = torch.cat((rows, null), dim=0)
    return state_dict


def match_inputs(state_dict: dict, model: RectifiedFlow) -> dict:
    """Fit other weights to ``model``: the optional inputs and mel statistics
    they lack keep ``model``'s own, and what ``model`` has no input for (a
    mean-flow run's span, a shortcut one's jump lengths) is dropped, which
    leaves the plain flow. A span or guidance input the weights lack starts
    at zero."""
    own = model.state_dict()
    state_dict = {
        key: value for key, value in state_dict.items()
        if key in own or not key.startswith(DROPPED_INPUTS)
    }
    for key, value in own.items():
        if key not in state_dict and key.startswith(ZERO_INPUTS + MEL_STATS):
            state_dict[key] = value
    return state_dict


def build_flow(config: dict, speaker_count: int) -> RectifiedFlow:
    model = dict(config["flow"]["model"])
    # Exports and configs from when these were options name them.
    for name in ("phonation", "prior_noise", "prior_degrade", "time_sampling", "shortcut", "shortcut_steps"):
        model.pop(name, None)
    data = config["data"]
    if model.pop("harmonic_prior", False):
        model["harmonic_prior"] = dict(
            sample_rate=data["sample_rate"], n_fft=data["n_fft"],
            fmin=data["mel_fmin"], fmax=data["mel_fmax"],
        )
    return RectifiedFlow(n_mels=data["n_mels"], speaker_count=speaker_count, **model)
