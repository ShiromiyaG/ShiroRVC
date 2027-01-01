"""The rectified flow: its losses, its sampler and how its weights load."""

import math
from typing import Callable, NamedTuple, Optional

import torch
from torch import nn
from torch.nn import functional as F

from rvc.rectified.flow.backbone import AuxDecoder, LYNXNet2Backbone
from rvc.rectified.flow.backbone_v4 import HourglassDiTBackbone
from rvc.rectified.flow.conditioning import ConditionEncoder, Conditioning, HarmonicPrior
from rvc.rectified.flow.sampling import Guidance, time_grid

#: Share of the frames that get the second time under ``dual_timestep``.
DUAL_TIMESTEP_SHARE = 0.25
#: Share of the mean-flow items trained at a zero span: the velocity itself
#: under a guidance scale, which the other items' targets read.
BOUNDARY_SHARE = 0.25
#: Inputs that start at zero, so a checkpoint from before them loads unchanged.
ZERO_INPUTS = (
    "encoder.tension.",
    "backbone.span_mlp.",
    "backbone.guide_mlp.",
    "backbone.ref_cond",
    "backbone.ref_encoder.",
    "backbone.ref_blocks.",
    "backbone.repa_proj.",
    "backbone.shared_adaln.",
    "backbone.voice_adaln.",
    "backbone.time_norm.",
    "backbone.voice_norm.",
    "backbone.frame_cond_norm.",
    "backbone.up_conv.",
    "backbone.up_norm.",
    "backbone.skip_norm.",
    "backbone.ref_encoder.stats_norm.",
    "backbone.adaln_table",
    "phonation_predictor.",
    "f0_refiner.",
    "duration_predictor.",
)
#: What a model without the input leaves out of the weights it loads.
DROPPED_INPUTS = (
    "backbone.span_mlp.",
    "backbone.guide_mlp.",
    "backbone.step.",
    "encoder.phonation.",
    "backbone.shared_adaln.",
    "backbone.voice_adaln.",
    "backbone.voice_norm.",
    "backbone.ref_encoder.out_proj.",
)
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
        version: str = "v1",
        t_sampling: str = "uniform",
        mel_delta_weight: float = 0.0,
        content_bottleneck: int = 0,
        content_dropout: float = 0.0,
        prosody_deltas: bool = False,
        relative_pitch: bool = False,
        timbre_prototypes: int = 0,
        ref_sample_rate: Optional[int] = None,
        nyquist_hz: Optional[float] = None,
        content_noise_std: float = 0.0,
        phonation_predictor: bool = False,
        phonation_loss_weight: float = 0.15,
        f0_refiner: bool = False,
        f0_style_loss_weight: float = 0.15,
        duration_predictor: bool = False,
        duration_loss_weight: float = 0.05,
        ref_dropout: float = 0.25,
        latent_dim: int = 0,
        content_instance_norm: bool = False,
        speaker_norm: bool = False,
        repa_weight: float = 0.0,
        contrast_delta_weight: float = 0.0,
        ref_id_dropout: float = 0.0,
    ):
        """``harmonic_prior`` is the mel's ``sample_rate``, ``n_fft``, ``fmin``
        and ``fmax``, or None for no prior. ``aux_decoder`` is ``AuxDecoder``'s
        arguments, or None for a flow from pure noise; ``aux_grad`` scales its
        gradient into the encoder and the speaker table. ``backbone`` selects
        ``lynxnet2`` (v1/v2/v3) or ``hourglass_dit`` (v4).
        ``dual_timestep`` trains a share of each item's frames at a second
        time, as DiffSinger does. ``mean_flow`` gives the backbone the length
        of a step and a guidance scale to read (Geng et al., "Mean Flows for
        One-step Generative Modeling" and "Improved Mean Flows"), trained by
        α-Flow's objective (Zhang et al., "AlphaFlow: Understanding and
        Improving MeanFlow Models")."""
        super().__init__()
        if backbone not in ("lynxnet2", "hourglass_dit"):
            raise ValueError(f"Unsupported backbone {backbone!r}; expected 'lynxnet2' or 'hourglass_dit'.")
        self.backbone_type = str(backbone)
        self.version = str(version)
        self.t_sampling = str(t_sampling)
        self.mel_delta_weight = float(mel_delta_weight)
        self.repa_weight = float(repa_weight)
        self.contrast_delta_weight = float(contrast_delta_weight)
        self.ref_id_dropout = float(ref_id_dropout)
        self.n_mels = int(n_mels)
        self.latent_dim = int(latent_dim)
        self.is_latent = self.latent_dim > 0
        if self.is_latent:
            self.contrast_band_edges = []
            self.channels = self.latent_dim
        else:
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
            content_bottleneck=content_bottleneck,
            content_dropout=content_dropout,
            prosody_deltas=prosody_deltas,
            relative_pitch=relative_pitch,
            timbre_prototypes=timbre_prototypes,
            content_noise_std=content_noise_std,
            content_instance_norm=content_instance_norm,
            speaker_norm=speaker_norm,
        )
        backbone_kwargs = dict(backbone_args or {})
        if (backbone == "hourglass_dit" or backbone_kwargs.get("ref_layers")) and "ref_mels" not in backbone_kwargs:
            backbone_kwargs["ref_mels"] = self.latent_dim if self.is_latent else self.n_mels
        if backbone == "hourglass_dit":
            self.backbone = HourglassDiTBackbone(
                self.channels, hidden_channels, span=bool(mean_flow), **backbone_kwargs
            )
        else:
            self.backbone = LYNXNet2Backbone(
                self.channels, hidden_channels, span=bool(mean_flow), **backbone_kwargs
            )
        self.aux = AuxDecoder(hidden_channels, self.channels, **aux_decoder) if aux_decoder else None
        self.phonation_loss_weight = float(phonation_loss_weight)
        self.f0_style_loss_weight = float(f0_style_loss_weight)
        self.duration_loss_weight = float(duration_loss_weight)
        self.ref_dropout = float(ref_dropout)
        self.phonation_predictor = self.f0_refiner = self.duration_predictor = None
        if phonation_predictor or f0_refiner or duration_predictor:
            from rvc.rectified.flow.style import DurationStylePredictor, F0StyleRefiner, PhonationPredictor

            if phonation_predictor:
                self.phonation_predictor = PhonationPredictor(hidden_channels)
            if f0_refiner:
                self.f0_refiner = F0StyleRefiner(hidden_channels)
            if duration_predictor:
                self.duration_predictor = DurationStylePredictor(hidden_channels)
        # Time and speaker reach the network through these; on AdamW, where
        # gradient clipping bounds the step, since Muon's step ignores the
        # gradient's size.
        conditioning = [
            self.backbone.time_mlp, self.backbone.span_mlp, self.backbone.guide_mlp,
            getattr(self.backbone, "shared_adaln", None),
            getattr(self.backbone, "repa_proj", None),
            self.encoder.timbre_query, self.encoder.timbre_proj,
            self.encoder.rel_pitch, *self.speaker_layers(),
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
        self.ref_sample_rate = int(ref_sample_rate) if ref_sample_rate is not None else None
        self.nyquist_hz = float(nyquist_hz) if nyquist_hz is not None else None
        channel_mask = torch.ones(self.channels, 1)
        if not self.is_latent and self.ref_sample_rate is not None and self.nyquist_hz is not None and self.nyquist_hz < self.ref_sample_rate / 2.0:
            ref_nyq = float(self.ref_sample_rate) / 2.0
            mel_max = 2595.0 * math.log10(1.0 + ref_nyq / 700.0)
            mels = torch.linspace(0.0, mel_max, self.n_mels + 2)[1:-1]
            centers = 700.0 * (torch.pow(10.0, mels / 2595.0) - 1.0)
            channel_mask[:self.n_mels, 0] = (centers <= self.nyquist_hz).float()
            if self.contrast_band_edges:
                lower_edges = [0.0, *self.contrast_band_edges]
                for idx, lo in enumerate(lower_edges):
                    channel_mask[self.n_mels + idx, 0] = 1.0 if lo < self.nyquist_hz else 0.0
        self.register_buffer("channel_mask", channel_mask, persistent=False)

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
        layers = [self.encoder.speaker_proj, self.backbone.voice, self.backbone.frame_cond]
        for attr in ("shared_adaln", "voice_adaln", "voice_norm", "frame_cond_norm"):
            mod = getattr(self.backbone, attr, None)
            if mod is not None:
                layers.append(mod)
        for attr in ("entry_block", "exit_block"):
            block = getattr(self.backbone, attr, None)
            mod = getattr(block, "modulation", None) if block is not None else None
            if mod is not None:
                layers.append(mod)
        for layer in self.backbone.layers:
            mod = getattr(layer, "modulation", None)
            if mod is not None:
                layers.append(mod)
        if self.backbone.attn_blocks is not None:
            for block in self.backbone.attn_blocks.values():
                mod = getattr(block, "modulation", None)
                if mod is not None:
                    layers.append(mod)
        if self.backbone.ref_blocks is not None:
            for block in self.backbone.ref_blocks.values():
                mod = getattr(block, "modulation", None)
                if mod is not None:
                    layers.append(mod)
        if self.aux is not None:
            layers += [block.speaker for block in self.aux.blocks]
        if self.phonation_predictor is not None:
            layers += [block.speaker for block in self.phonation_predictor.blocks]
        if self.f0_refiner is not None:
            layers += [self.f0_refiner.voice_proj]
            layers += [layer.modulation for layer in self.f0_refiner.layers]
        if self.duration_predictor is not None:
            layers += [block.speaker for block in self.duration_predictor.blocks]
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
        """Squared error per item [B], over its frames and active channels."""
        full_mask = mask * self.channel_mask
        error = (prediction.float() - target.float()).square() * full_mask
        active_ch = self.channel_mask.sum().clamp_min(1.0)
        return error.sum((1, 2)) / (mask.sum((1, 2)) * active_ch).clamp_min(1.0)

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

    def _build_training_ref(
        self,
        mel: torch.Tensor,
        inputs: Conditioning,
        ref_dropout: Optional[float] = None,
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor]:
        """Leak-free acoustic reference prompt for v3 training.

        When another clip from the same non-null speaker exists in the batch,
        samples a contiguous slice from that clip (keeping 100% of target frames).
        Otherwise uses F5-TTS / Seed-VC style disjoint prefix/suffix splitting:
        takes a clean slice from one end of the clip as ``ref_mel`` and masks
        that region (plus a short guard gap) out of ``target_mask`` so the flow
        never sees overlapping target frames in the reference.
        """
        orig_mask = inputs.mask
        if not self.backbone.supports_ref:
            return None, None, orig_mask
        if inputs.ref_mel is not None:
            return inputs.ref_mel, inputs.ref_mask, orig_mask
        drop = self.ref_dropout if ref_dropout is None else float(ref_dropout)
        batch, _, frames = mel.shape
        device = mel.device
        ref_ch = self.channels if self.is_latent else self.n_mels
        ref_max = min(200, max(1, frames // 2))
        ref_mel = mel.new_zeros((batch, ref_ch, ref_max))
        ref_mask = mel.new_zeros((batch, 1, ref_max))
        target_mask = orig_mask.clone()
        # Pull lengths, speakers, and uniform draws once instead of ~100 per-item .item() syncs.
        valid_lens = orig_mask.sum((1, 2)).long().tolist()
        speakers_list = inputs.speaker.tolist()
        rand_u = torch.rand((batch, 4), device=device, generator=self.generator).tolist()
        by_speaker: dict[int, list[int]] = {}
        for j, spk_j in enumerate(speakers_list):
            if spk_j != self.speaker_count and valid_lens[j] >= 16:
                by_speaker.setdefault(spk_j, []).append(j)

        actual_max = 0
        for i in range(batch):
            spk = speakers_list[i]
            if spk == self.speaker_count:
                continue
            u_drop, u_pick, u_len, u_pos = rand_u[i]
            if drop > 0.0 and u_drop < drop:
                continue
            peers = by_speaker.get(spk)
            same = [j for j in peers if j != i] if peers and len(peers) > 1 else None
            if same:
                pick = same[min(len(same) - 1, int(u_pick * len(same)))]
                vj = valid_lens[pick]
                max_len = min(vj, ref_max)
                min_len = min(max_len, 48)
                length = max_len if max_len <= min_len else min_len + int(u_len * (max_len - min_len + 1))
                length = min(length, max_len)
                max_start = max(0, vj - length)
                start = 0 if max_start == 0 else min(max_start, int(u_pos * (max_start + 1)))
                ref_mel[i, :, :length] = mel[pick, :ref_ch, start : start + length]
                ref_mask[i, :, :length] = orig_mask[pick, :, start : start + length]
                if length > actual_max:
                    actual_max = length
            else:
                vi = valid_lens[i]
                if vi < 24:
                    continue
                max_len = min(ref_max, max(8, int(round(0.45 * vi))))
                min_len = min(max_len, max(8, int(round(0.25 * vi))))
                length = max_len if max_len <= min_len else min_len + int(u_len * (max_len - min_len + 1))
                length = min(length, max_len)
                gap = min(8, max(0, vi - length - 12))
                if u_pos < 0.5:
                    ref_mel[i, :, :length] = mel[i, :ref_ch, :length]
                    ref_mask[i, :, :length] = orig_mask[i, :, :length]
                    target_mask[i, :, : length + gap] = 0.0
                else:
                    start = vi - length
                    ref_mel[i, :, :length] = mel[i, :ref_ch, start:vi]
                    ref_mask[i, :, :length] = orig_mask[i, :, start:vi]
                    target_mask[i, :, max(0, start - gap) : vi] = 0.0
                if length > actual_max:
                    actual_max = length
        if actual_max == 0:
            return None, None, orig_mask
        # Pad reference length to a 32-frame grid so [ref | target] stabilizes cudnn/compile shapes.
        padded_max = min(ref_max, -(-actual_max // 32) * 32)
        if padded_max < ref_max:
            ref_mel = ref_mel[:, :, :padded_max]
            ref_mask = ref_mask[:, :, :padded_max]
        return ref_mel, ref_mask, target_mask

    @torch.no_grad()
    def _mean_targets(self, mel, noise, inputs: Conditioning, cond, voice, backbone, guidance_max, alpha,
                      ref_mel=None, ref_mask=None):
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
            null_cond = self.encoder(null)
            null_voice = self.encoder.frame_voice(null.speaker, null_cond)
            path, free = backbone(
                torch.cat((x_t, x_t)), torch.cat((t, t)), torch.cat((cond, null_cond)),
                torch.cat((mask, mask)), torch.cat((voice, null_voice)),
                None, torch.cat((guidance, guidance)),
                ref_mel=None if ref_mel is None else torch.cat((ref_mel, torch.zeros_like(ref_mel))),
                ref_mask=None if ref_mask is None else torch.cat((ref_mask, torch.zeros_like(ref_mask))),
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
                             span - ahead, guidance, ref_mel=ref_mel, ref_mask=ref_mask)
            target = share[:, None, None] * velocity + (1.0 - share[:, None, None]) * later
        return x_t, t, span, guidance, target, share

    def _times(self, batch, device):
        """Times over the trained range: uniform stratified, logit-normal (v2/v3),
        or stratified logit-normal (v4, lower gradient variance, FP32-safe)."""
        if self.t_sampling == "stratified_logit_normal":
            u_lin = (
                torch.arange(batch, device=device, dtype=torch.float32)
                + torch.rand(batch, device=device, generator=self.generator, dtype=torch.float32)
            ) / float(max(1, batch))
            u_lin = u_lin[torch.randperm(batch, device=device, generator=self.generator)].clamp(1e-4, 1.0 - 1e-4)
            z = torch.erfinv(2.0 * u_lin - 1.0) * math.sqrt(2.0)
            u = torch.sigmoid(z)
        elif self.t_sampling == "logit_normal":
            u = torch.sigmoid(torch.randn(batch, device=device, generator=self.generator, dtype=torch.float32))
        else:
            u = (torch.arange(batch, device=device, dtype=torch.float32) + torch.rand(batch, device=device, generator=self.generator, dtype=torch.float32)) / float(max(1, batch))
            u = u[torch.randperm(batch, device=device, generator=self.generator)]
        return self.t_start + (1.0 - self.t_start) * u

    def _train_times(self, batch, frames, device):
        """A time per item, [B]; under ``dual_timestep`` a share of each
        item's frames gets a second one, [B, T].

        For ``hourglass_dit`` (100 Hz -> 50 Hz 2-frame patching), swaps are
        drawn on 2-frame 50 Hz patches so ``down_proj`` and 50 Hz ``time_pool``
        never blend two different noise levels inside one patch.
        """
        t = self._times(batch, device)
        if not self.dual_timestep:
            return t
        other = self._times(batch, device)
        if self.backbone_type == "hourglass_dit":
            t_half = (frames + 1) // 2
            swap50 = torch.rand(batch, t_half, device=device, generator=self.generator) < DUAL_TIMESTEP_SHARE
            swap = swap50.repeat_interleave(2, dim=1)[:, :frames]
        else:
            swap = torch.rand(batch, frames, device=device, generator=self.generator) < DUAL_TIMESTEP_SHARE
        return torch.where(swap, other[:, None], t[:, None])

    @staticmethod
    def _pooled(error, frames, weighted=False):
        """Per-item ``error`` averaged over the batch's frames; ``weighted``
        applies ``adaptive_weight``."""
        weight = adaptive_weight(error) if weighted else 1.0
        return (weight * error * frames).sum() / frames.sum().clamp_min(1.0)

    def forward(self, mel, inputs: Conditioning, speaker_dropout=0.0, backbone=None, tension_dropout=0.0,
                mean_ratio=0.0, mean_guidance=1.0, alpha=1.0, breathiness_dropout=0.0,
                teacher_backbone=None, run_style=True):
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
        ``tension_dropout`` the share trained with a flat tension, and
        ``breathiness_dropout`` the share trained with neutral breathiness."""
        orig_mask = inputs.mask
        raw_speaker = inputs.speaker
        raw_breathiness = inputs.breathiness
        raw_tension = inputs.tension
        speaker = self._drop_speakers(raw_speaker, speaker_dropout)
        tension = raw_tension
        if tension is not None and tension_dropout > 0:
            kept = torch.rand(tension.shape[0], 1, device=tension.device, generator=self.generator) >= tension_dropout
            tension = tension * kept
        breathiness = raw_breathiness
        if breathiness is not None and breathiness_dropout > 0:
            kept = torch.rand(
                breathiness.shape[0], 1, device=breathiness.device, generator=self.generator
            ) >= breathiness_dropout
            breathiness = torch.where(kept, breathiness, torch.ones_like(breathiness))
        flow_inputs = inputs._replace(speaker=speaker, tension=tension, breathiness=breathiness)
        mel_enc = self._encode(mel) * orig_mask
        ref_mel, ref_mask, mask = self._build_training_ref(mel_enc, flow_inputs)
        # In multi-speaker v4 pretraining, drop the discrete speaker ID on a share
        # of clips that have a clean reference prompt so timbre is forced through RefEncoderV4.
        if (
            self.ref_id_dropout > 0.0
            and self.speaker_count > 1
            and ref_mel is not None
            and ref_mask is not None
        ):
            has_ref = ref_mask.sum((1, 2)) > 0.5
            drop_id = has_ref & (
                torch.rand(speaker.shape, device=speaker.device, generator=self.generator) < self.ref_id_dropout
            )
            speaker = torch.where(drop_id, torch.full_like(speaker, self.speaker_count), speaker)
            flow_inputs = flow_inputs._replace(speaker=speaker)
        flow_inputs = flow_inputs._replace(mask=mask)
        mel = mel_enc * mask
        need_style = bool(run_style) and (
            self.phonation_predictor is not None
            or self.f0_refiner is not None
            or self.duration_predictor is not None
        )
        want_repa = self.repa_weight > 0.0 and hasattr(self.backbone, "repa_proj")
        if need_style or want_repa:
            cond, raw_content_h = self.encoder(flow_inputs, return_content=True)
        else:
            cond = self.encoder(flow_inputs)
            raw_content_h = None
        voice = self.encoder.frame_voice(speaker, cond)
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
            teacher = backbone if teacher_backbone is None else teacher_backbone
            head_x, head_t, head_span, head_guidance, head_target, share = self._mean_targets(
                mel[head], noise[head], flow_inputs.map(lambda value: value[head]), cond[head], voice[head],
                teacher, mean_guidance, alpha,
                ref_mel=None if ref_mel is None else ref_mel[head],
                ref_mask=None if ref_mask is None else ref_mask[head],
            )
            if t.dim() == 2:
                head_t = head_t[:, None].expand(-1, frames)
            x, t, span, target = (
                torch.cat(pair) for pair in ((head_x, x), (head_t, t), (head_span, span), (head_target, target))
            )
            if guidance is not None:
                guidance = torch.cat((head_guidance, guidance))
        if want_repa:
            pred, repa_feat = backbone(
                x, t, cond, mask, voice, span, guidance, ref_mel=ref_mel, ref_mask=ref_mask, return_repa=True
            )
        else:
            pred = backbone(x, t, cond, mask, voice, span, guidance, ref_mel=ref_mel, ref_mask=ref_mask)
            repa_feat = None
        error = self._item_error(pred, target, mask)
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
        if self.mel_delta_weight > 0.0 and x[rest].shape[0] > 0:
            t_rest = t[rest]
            mix = t_rest[:, None, None] if t_rest.dim() == 1 else t_rest[:, None, :]
            target_ch = self.channels if self.is_latent else self.n_mels
            x1_full = x[rest].float() + (1.0 - mix.float()) * pred[rest].float()
            mel_r_full = mel[rest].float()
            x1_hat = x1_full[:, :target_ch, :]
            mel_r = mel_r_full[:, :target_ch, :]
            m_r = mask[rest].float()
            w_t = mix.float().square()
            mel_mask = self.channel_mask[:target_ch].view(1, target_ch, 1)
            active_mels = mel_mask.sum().clamp_min(1.0)
            dt_mask = m_r[..., 1:] * m_r[..., :-1] * (w_t[..., 1:] if w_t.shape[-1] > 1 else w_t)
            dt_err = ((x1_hat[..., 1:] - x1_hat[..., :-1]) - (mel_r[..., 1:] - mel_r[..., :-1])).abs() * dt_mask * mel_mask
            dt_loss = dt_err.sum() / (dt_mask.sum() * active_mels).clamp_min(1.0)
            w_m = m_r * w_t
            if self.is_latent:
                flow = flow + self.mel_delta_weight * dt_loss
            else:
                df_pair_mask = mel_mask[:, 1:, :] * mel_mask[:, :-1, :]
                active_pairs = df_pair_mask.sum().clamp_min(1.0)
                df_err = ((x1_hat[:, 1:, :] - x1_hat[:, :-1, :]) - (mel_r[:, 1:, :] - mel_r[:, :-1, :])).abs() * w_m * df_pair_mask
                df_loss = df_err.sum() / (w_m.sum() * active_pairs).clamp_min(1.0)
                flow = flow + self.mel_delta_weight * (dt_loss + df_loss)
            if self.contrast_delta_weight > 0.0 and not self.is_latent and self.channels > self.n_mels:
                c_pred = x1_full[:, self.n_mels:, :]
                c_true = mel_r_full[:, self.n_mels:, :]
                c_mask = self.channel_mask[self.n_mels:].view(1, -1, 1)
                c_active = c_mask.sum().clamp_min(1.0)
                c_err = (c_pred - c_true).abs() * w_m * c_mask
                flow = flow + self.contrast_delta_weight * (c_err.sum() / (w_m.sum() * c_active).clamp_min(1.0))
        if repa_feat is not None and raw_content_h is not None and x[rest].shape[0] > 0:
            # FP32 cosine alignment between backbone mid-layer and detached content features.
            # Supports native 50 Hz REPA features by pooling content & mask to match T_repa.
            rf_raw = repa_feat[rest].float()
            cf_raw = raw_content_h[rest].detach().float()
            m_r = mask[rest].float()
            if rf_raw.shape[-1] != cf_raw.shape[-1]:
                if cf_raw.shape[-1] & 1:
                    cf_raw = F.pad(cf_raw, (0, 1))
                    m_r = F.pad(m_r, (0, 1))
                cf_raw = F.avg_pool1d(cf_raw, kernel_size=2, stride=2)
                m_r = F.max_pool1d(m_r, kernel_size=2, stride=2)
                cf_raw = cf_raw[..., : rf_raw.shape[-1]]
                m_r = m_r[..., : rf_raw.shape[-1]]
            rf = F.normalize(rf_raw, dim=1, eps=1e-6)
            cf = F.normalize(cf_raw, dim=1, eps=1e-6)
            cos_sim = (rf * cf).sum(dim=1, keepdim=True)
            repa_loss = ((1.0 - cos_sim) * m_r).sum() / m_r.sum().clamp_min(1.0)
            flow = flow + self.repa_weight * repa_loss
        if need_style:
            from rvc.rectified.flow.style import macro_log_f0, smooth_1d

            # Reuse content_h detached from the encoder pass (no duplicate content_down
            # forward) and compute macro_log_f0 once for both phonation & F0 heads.
            style_content_h = (raw_content_h * orig_mask).detach()
            with torch.no_grad():
                style_voice = self.encoder.voice(raw_speaker)
            energy_macro = smooth_1d(inputs.energy, orig_mask, kernel_size=21)
            energy_delta = (inputs.energy - energy_macro) * orig_mask.squeeze(1)
            f0_decomp = (
                macro_log_f0(inputs.f0, orig_mask)
                if (
                    (self.phonation_predictor is not None and self.phonation_loss_weight > 0.0)
                    or (self.f0_refiner is not None and self.f0_style_loss_weight > 0.0)
                )
                else None
            )
            if self.phonation_predictor is not None and self.phonation_loss_weight > 0.0:
                p_pred = self.phonation_predictor(
                    style_content_h, inputs.f0, energy_macro, style_voice, orig_mask, f0_decomp=f0_decomp
                )
                p_loss = self.phonation_predictor.loss(
                    p_pred, raw_breathiness, raw_tension, energy_delta, orig_mask
                )
                flow = flow + self.phonation_loss_weight * p_loss
            if self.f0_refiner is not None and self.f0_style_loss_weight > 0.0:
                f0_loss = self.f0_refiner.loss(
                    style_content_h, inputs.f0, energy_macro, style_voice, orig_mask,
                    generator=self.generator, f0_decomp=f0_decomp,
                )
                flow = flow + self.f0_style_loss_weight * f0_loss
            if self.duration_predictor is not None and self.duration_loss_weight > 0.0:
                d_pred = self.duration_predictor(style_content_h, style_voice, orig_mask)
                d_loss = self.duration_predictor.loss(d_pred, inputs.content, orig_mask, speed=inputs.speed)
                flow = flow + self.duration_loss_weight * d_loss
        return flow, self._aux_loss(mel, cond, voice, mask), mean

    @torch.no_grad()
    def validation_losses(self, mel, inputs: Conditioning, noise, fractions):
        """Flow loss at each of ``fractions`` of the trained time range, [len],
        from fixed ``noise``, and the aux decoder's L1 (None without one)."""
        mask = inputs.mask
        mel = self._encode(mel) * mask
        cond = self.encoder(inputs)
        voice = self.encoder.frame_voice(inputs.speaker, cond, speaker_weights=inputs.speaker_weights)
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
        voice = self.encoder.voice(inputs.speaker, speaker_weights=inputs.speaker_weights)
        if voice.dim() == 3:
            m = inputs.mask.transpose(1, 2)
            voice = (voice * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
        mel = self.aux(self.encoder(inputs), inputs.mask, voice)
        return self._decode(mel) * inputs.mask

    def _pooled_voice(self, inputs: Conditioning) -> torch.Tensor:
        voice = self.encoder.voice(inputs.speaker, speaker_weights=inputs.speaker_weights)
        if voice.dim() == 3:
            m = inputs.mask.transpose(1, 2)
            voice = (voice * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
        return voice

    @torch.no_grad()
    def prepare_styled_inputs(
        self,
        inputs: Conditioning,
        phonation_style: float = 0.0,
        f0_style: float = 0.0,
        duration_style: float = 0.0,
    ) -> Conditioning:
        """Apply optional v3 target-speaker style predictors to ``inputs``."""
        if phonation_style <= 0.0 and f0_style <= 0.0 and duration_style <= 0.0:
            return inputs
        from rvc.rectified.flow.style import macro_log_f0, smooth_1d

        if duration_style > 0.0 and self.duration_predictor is not None:
            content_h = self.encoder.content_features(inputs.content, inputs.mask)
            voice = self._pooled_voice(inputs)
            log_rate = self.duration_predictor(content_h, voice, inputs.mask)
            inputs = self.duration_predictor.warp_conditioning(inputs, log_rate, duration_style)
        if f0_style > 0.0 and self.f0_refiner is not None:
            content_h = self.encoder.content_features(inputs.content, inputs.mask)
            voice = self._pooled_voice(inputs)
            energy_macro = smooth_1d(inputs.energy, inputs.mask, kernel_size=21)
            macro, micro_src, voiced = macro_log_f0(inputs.f0, inputs.mask)
            micro_hat = self.f0_refiner.sample(content_h, inputs.f0, energy_macro, voice, inputs.mask)
            styled_f0 = self.f0_refiner.apply_f0_style(inputs.f0, macro, micro_src, micro_hat, voiced, f0_style)
            inputs = inputs._replace(f0=styled_f0)
        if phonation_style > 0.0 and self.phonation_predictor is not None:
            s = float(phonation_style)
            content_h = self.encoder.content_features(inputs.content, inputs.mask)
            voice = self._pooled_voice(inputs)
            energy_macro = smooth_1d(inputs.energy, inputs.mask, kernel_size=21)
            b_hat, t_hat, de_hat = self.phonation_predictor(content_h, inputs.f0, energy_macro, voice, inputs.mask)
            b_src = torch.ones_like(b_hat) if inputs.breathiness is None else inputs.breathiness
            t_src = torch.zeros_like(t_hat) if inputs.tension is None else inputs.tension
            e_src = inputs.energy
            e_tgt = energy_macro + de_hat
            inputs = inputs._replace(
                breathiness=(1.0 - s) * b_src + s * b_hat,
                tension=(1.0 - s) * t_src + s * t_hat,
                energy=(1.0 - s) * e_src + s * e_tgt,
            )
        return inputs

    @torch.no_grad()
    def sample(
        self,
        inputs: Conditioning,
        steps: int = 8,
        cfg_scale: float = 1.0,
        noise: Optional[torch.Tensor] = None,
        callback: Optional[Callable[[], None]] = None,
        start_mel: Optional[torch.Tensor] = None,
        midpoint: bool = False,
        phonation_style: float = 0.0,
        f0_style: float = 0.0,
        duration_style: float = 0.0,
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
        its one pass unless ``midpoint=True``, which forces explicit midpoint
        ODE integration (``span=0``, ``dense_end=True``, explicit CFG) even on
        mean-flow checkpoints. Under ``t_start`` sampling starts there from the
        aux decoder's mel, or from ``start_mel`` [B, channels, T] in its stead,
        as the real mel does to tell the flow's error from the aux decoder's.
        """
        inputs = self.prepare_styled_inputs(
            inputs,
            phonation_style=phonation_style,
            f0_style=f0_style,
            duration_style=duration_style,
        )
        batch, frames = inputs.content.shape[:2]
        mask = inputs.mask
        ref_mel = inputs.ref_mel
        ref_mask = inputs.ref_mask
        mean = (self.backbone.span_mlp is not None) and not midpoint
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
        if inputs.speaker_weights is not None and count > 1:
            sw = inputs.speaker_weights
            total_rows = self.speaker_count + 1
            plain_sw = sw.new_zeros((*sw.shape[:-1], total_rows))
            plain_sw[..., : sw.shape[-1]] = sw
            null_sw = sw.new_zeros((*sw.shape[:-1], total_rows))
            null_sw[..., self.speaker_count] = 1.0
            stacked = stacked._replace(speaker_weights=torch.cat((plain_sw, null_sw), dim=0))
        cond = self.encoder(stacked)
        voice = self.encoder.frame_voice(stacked.speaker, cond, speaker_weights=stacked.speaker_weights)
        if ref_mel is not None and count > 1:
            stacked_ref_mel = torch.cat((ref_mel, torch.zeros_like(ref_mel)), dim=0)
            rm = torch.ones((ref_mel.shape[0], 1, ref_mel.shape[-1]), device=ref_mel.device, dtype=ref_mel.dtype) \
                if ref_mask is None else ref_mask
            stacked_ref_mask = torch.cat((rm, torch.zeros_like(rm)), dim=0)
        else:
            stacked_ref_mel = ref_mel
            stacked_ref_mask = ref_mask

        ref_cache = None
        cond_cache = None
        if hasattr(self.backbone, "encode_reference"):
            work_dtype = (
                torch.get_autocast_dtype(mask.device.type)
                if torch.is_autocast_enabled(mask.device.type)
                else cond.dtype
            )
            ref_cache = self.backbone.encode_reference(
                batch * count, mask.device, work_dtype, stacked_ref_mel, stacked_ref_mask
            )
            if hasattr(self.backbone, "encode_static_cond"):
                cond_cache = self.backbone.encode_static_cond(cond, voice, ref_cache[2])

        def velocity(x, t, span=None):
            t = t.expand(batch)
            if count == 1:
                if ref_cache is not None:
                    return self.backbone(
                        x, t, cond, mask, voice, span, scale, ref_cache=ref_cache, cond_cache=cond_cache
                    )
                return self.backbone(x, t, cond, mask, voice, span, scale, ref_mel=ref_mel, ref_mask=ref_mask)
            if ref_cache is not None:
                passes = self.backbone(
                    repeat(x), repeat(t), cond, stacked.mask, voice, repeat(span), repeat(scale),
                    ref_cache=ref_cache, cond_cache=cond_cache,
                )
            else:
                passes = self.backbone(
                    repeat(x), repeat(t), cond, stacked.mask, voice, repeat(span), repeat(scale),
                    ref_mel=stacked_ref_mel, ref_mask=stacked_ref_mask,
                )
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
    """Fit a checkpoint's speaker table (and v2 prototype bank / speaker F0)
    to ``speaker_count`` speakers.

    A fine-tune's speakers are not the pretrain's, so every row starts at the
    mean of the trained speakers; the null row is kept.
    """
    state_dict = dict(state_dict)
    for key in ("encoder.speaker.weight", "encoder.timbre_bank.weight", "encoder.speaker_f0.weight"):
        if key not in state_dict:
            continue
        table = state_dict[key]
        if table.shape[0] == speaker_count + 1:
            continue
        trained, null = table[:-1], table[-1:]
        shape = (speaker_count,) + table.shape[1:]
        rows = trained.mean(0, keepdim=True).expand(shape).clone()
        state_dict[key] = torch.cat((rows, null), dim=0)
    return state_dict


#: Content-input layers reset during a multi-speaker embedder-swap warm-start.
CONTENT_INPUT_KEYS = (
    "encoder.content.",
    "encoder.content_norm.",
    "encoder.content_down.",
    "encoder.content_up.",
)


def strip_content_inputs(state_dict: dict) -> dict:
    """Return ``state_dict`` without embedder-specific ``encoder.content*`` weights."""
    return {key: value for key, value in state_dict.items() if not key.startswith(CONTENT_INPUT_KEYS)}


def match_inputs(state_dict: dict, model: RectifiedFlow, allow_missing_prefixes: tuple = ()) -> dict:
    """Fit other weights to ``model``: the optional inputs and mel statistics
    they lack keep ``model``'s own, and what ``model`` has no input for (a
    mean-flow run's span, a shortcut one's jump lengths) is dropped, which
    leaves the plain flow. A span or guidance input the weights lack starts
    at zero. ``allow_missing_prefixes`` permits additional missing prefixes
    (e.g. ``CONTENT_INPUT_KEYS`` for a multi-speaker embedder-swap warm-start)."""
    own = model.state_dict()
    state_dict = {
        key: value for key, value in state_dict.items()
        if key in own or not key.startswith(DROPPED_INPUTS)
    }
    allowed = ZERO_INPUTS + MEL_STATS + tuple(allow_missing_prefixes)
    for key, value in own.items():
        if key not in state_dict and key.startswith(allowed):
            state_dict[key] = value
    return state_dict


def build_flow(config: dict, speaker_count: int) -> RectifiedFlow:
    model = dict(config["flow"]["model"])
    # Exports and configs from when these were options name them; latent_vocoder
    # is cache/export metadata rather than a module constructor argument.
    for name in (
        "phonation",
        "prior_noise",
        "prior_degrade",
        "time_sampling",
        "shortcut",
        "shortcut_steps",
        "latent_vocoder",
    ):
        model.pop(name, None)
    data = config["data"]
    if model.pop("harmonic_prior", False):
        model["harmonic_prior"] = dict(
            sample_rate=data["sample_rate"], n_fft=data["n_fft"],
            fmin=data["mel_fmin"], fmax=data["mel_fmax"],
        )
    return RectifiedFlow(n_mels=data["n_mels"], speaker_count=speaker_count, **model)
