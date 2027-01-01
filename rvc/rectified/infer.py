import os
import random
import time
import traceback
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Optional

import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from scipy import signal

from rvc.configs.config import get_precision_preference, get_training_precision
from rvc.lib.algorithm.commons import upsample_content
from rvc.lib.catalog import embedder_hop_16k, embedder_upsample_factor
from rvc.lib.algorithm.energy import frame_energy
from rvc.lib.algorithm.loudness import integrated_loudness, limit_peaks, loudness_gain
from rvc.lib.extras.split_audio import merge_audio, process_audio
from rvc.lib.model_bundle import (
    RECTIFIED_KIND,
    default_model_name,
    get_bundle_models,
    is_model_bundle,
    load_model_bundle,
    model_kind,
)
from rvc.lib.terminal import info, print_error_panel, print_settings_panel, progress_task, success, warning
from rvc.lib.utils import extract_features, load_audio_infer, load_embedder_model
from rvc.rectified.aperiodicity import aperiodicity, tension
from rvc.rectified.common import (
    TENSION_SMOOTH_SECONDS,
    clean_f0,
    curve_to_mel_rate,
    f0_to_mel_rate,
    mel_frames,
    smooth_curve,
    to_mel_rate,
)
from rvc.rectified.flow import Conditioning, build_flow, match_inputs
from rvc.rectified.vocoder import load_vocoder, mel_mismatch

INPUT_RATE = 16000
INPUT_HOP = 160
#: Content frames (20 ms) per embedder pass; the embedder's receptive field is
#: 400 samples at a 320-sample stride.
EMBEDDER_CHUNK = 1500
EMBEDDER_RATE = 50
EMBEDDER_STRIDE = 320
EMBEDDER_FIELD = 400
#: Frames per flow pass, and the overlap crossfaded between passes. The
#: network reads about 75 frames either side of a frame, so the overlap holds
#: each pass's edge out of the other's: at 256 a join is within 0.002 of an
#: unsplit pass, at 100 within 0.025 (log-mel RMS).
FLOW_CHUNK = 3000
FLOW_OVERLAP = 256
#: Frames per vocoder pass, the context rendered on each side, and the
#: crossfade at each join: every pass starts its sine at phase zero, so a hard
#: join would click.
VOCODER_CHUNK = 6000
VOCODER_MIN_CHUNK = 375
VOCODER_CONTEXT = 50
VOCODER_CROSSFADE = 4
#: Frames before each nominal join searched for the quietest one, an
#: unvoiced one before any voiced: two passes' pulses are out of phase there,
#: and their crossfade loses 2 dB in a vowel against 0.2 to 0.6 dB in a pause.
VOCODER_JOIN_SEARCH = 100
#: High-pass on the input: a sub-bass pop would set the peak the input is
#: normalised to and read as a loud frame of the energy input.
INPUT_HIGHPASS_HZ = 40.0


@dataclass(frozen=True)
class PitchOptions:
    """How the pitch to sing is made from the input's: transposed by
    ``transpose`` semitones, or autotuned. ``median`` and ``octave_fix`` are
    ``clean_f0``'s, on the input's pitch."""

    method: str = "rmvpe"
    transpose: int = 0
    autotune: bool = False
    autotune_strength: float = 1.0
    median: int = 0
    octave_fix: bool = False

    def describe(self) -> str:
        return f"{self.transpose:+d} st, {self.method}" + (", autotune" if self.autotune else "")

    def describe_cleanup(self) -> str:
        return f"median {self.median} frames" + (", octave fix" if self.octave_fix else "")


@dataclass(frozen=True)
class IndexOptions:
    """Retrieval over the experiment's content features; ``protect`` below 0.5
    keeps the unretrieved features in unvoiced frames, as the RVC pipeline
    does."""

    rate: float = 0.5
    k: int = 8
    power: float = 2.0
    continuity: float = 0.5
    protect: float = 0.33

    def describe(self, source: str) -> str:
        """``source`` names the index; empty without one."""
        if self.rate <= 0 or not source:
            return "off"
        return f"{source}, rate {self.rate:g}, protect {self.protect:g}"


@dataclass(frozen=True)
class SamplingOptions:
    """``RectifiedFlow.sample``'s arguments, under its names."""

    steps: int = 8
    cfg_scale: float = 1.0
    midpoint: bool = False

    def describe(self) -> str:
        return f"{self.steps} midpoint steps"

    def describe_guidance(self, speakers: int, single_speaker_registers: bool = False) -> str:
        if self.cfg_scale == 1.0:
            return "off"
        if speakers < 2 or single_speaker_registers:
            return f"speaker {self.cfg_scale:g} (single-speaker vs pretrain null)"
        return f"speaker {self.cfg_scale:g}"


class RectifiedConverter:
    """Audio -> content and f0 -> rectified flow -> mel -> PCPH-BigVGAN."""

    def __init__(self):
        from rvc.configs.config import Config

        self.config = Config()
        self.device = self.config.device
        self.flow = self.flow_path = self.flow_meta = None
        #: ``(index_data, index_meta)`` of a bundled flow's own index, or None.
        self.flow_index = None
        self.vocoder = self.vocoder_path = self.vocoder_config = None
        self.embedder = self.embedder_name = None
        self.embedder_normalize = False
        self.pipeline = None
        self.retriever = self.retriever_path = None

    def _load_flow(self, path, submodel=None):
        """A flow export, or the flow ``submodel`` of a bundle (its first
        flow when None)."""
        key = (path, submodel or None)
        if key == self.flow_path:
            return
        index = None
        if is_model_bundle(path):
            models = {
                name: entry for name, entry in get_bundle_models(load_model_bundle(path)).items()
                if model_kind(entry.get("model_state") or {}) == RECTIFIED_KIND
            }
            name = submodel or default_model_name(models)
            if name not in models:
                raise ValueError(
                    f"'{name}' is not a rectified flow in {os.path.basename(path)}." if name
                    else f"{os.path.basename(path)} holds no rectified flow."
                )
            entry = models[name]
            checkpoint = entry["model_state"]
            if entry.get("index_data") is not None:
                index = (entry["index_data"], entry.get("index_meta"))
        else:
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint.get("kind") != "rectified_flow":
            raise ValueError(f"{path} is not an exported rectified-flow model.")
        model = build_flow(checkpoint["config"], checkpoint["speaker_count"])
        model.load_state_dict(match_inputs(checkpoint["model"], model))
        self.flow = model.to(self.device).eval()
        self.flow_path = key
        self.flow_meta = checkpoint
        self.flow_index = index

    def _load_vocoder(self, path, data):
        """The vocoder at ``path`` for the flow's mel ``data``, rebuilt when
        the flow's sample rate, hop length, or normalisation changes."""
        key = (
            path,
            int(data["sample_rate"]),
            int(data["hop_length"]),
            data["mel_mean"],
            data["mel_std"],
        )
        if key == self.vocoder_path:
            return
        prev_sr = (
            int(self.vocoder_config["data"]["sample_rate"])
            if self.vocoder_config is not None
            else None
        )
        model, vocoder_data = load_vocoder(path, data)
        self.vocoder = model.to(self.device)
        self.vocoder_path = key
        self.vocoder_config = {"data": vocoder_data}
        self.vocoder_chunk = VOCODER_CHUNK
        if prev_sr != int(vocoder_data["sample_rate"]):
            self.pipeline = None

    def _load_embedder(self, name):
        if name == self.embedder_name:
            return
        model, self.embedder_normalize = load_embedder_model(name)
        self.embedder = model.to(self.device).float().eval()
        self.embedder_name = name

    def unload(self):
        """Free every loaded model."""
        import gc

        self.flow = self.flow_path = self.flow_meta = self.flow_index = None
        self.vocoder = self.vocoder_path = self.vocoder_config = None
        self.embedder = self.embedder_name = None
        self.pipeline = None
        self.retriever = self.retriever_path = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _load_retriever(self, path):
        """The loaded flow's bundled index when it has one, else the index at
        ``path``; built once per source, None without one."""
        from rvc.infer.retrieval import IndexRetriever

        if self.flow_index is not None:
            key = ("bundle", self.flow_path)
            if key != self.retriever_path:
                import faiss

                from rvc.lib import index_meta

                data, meta = self.flow_index
                self.retriever = IndexRetriever.from_loaded(
                    faiss.deserialize_index(data),
                    meta if meta is not None else index_meta.from_index_bytes(data),
                    self.device,
                )
                self.retriever_path = key
            return self.retriever
        if not path or not os.path.exists(path):
            return None
        if os.path.abspath(path) != self.retriever_path:
            self.retriever = IndexRetriever.from_path(path, self.device)
            self.retriever_path = os.path.abspath(path)
        return self.retriever

    def _pitch(self, audio, frames, options: PitchOptions):
        """The input's own pitch, which the breathiness is measured against, and
        the pitch to sing, transposed or autotuned as ``Pipeline.get_f0`` does."""
        target_sr = int(self.vocoder_config["data"]["sample_rate"])
        if self.pipeline is None or getattr(self.pipeline, "tgt_sr", None) != target_sr:
            from rvc.infer.pipeline import Pipeline

            self.pipeline = Pipeline(target_sr, self.config)
        _, source = self.pipeline.get_f0(audio, frames, options.method, 0)
        source = np.asarray(source, dtype=np.float32)[:frames]
        source = np.pad(source, (0, frames - source.shape[0]))
        source = clean_f0(source, options.median, options.octave_fix)
        if options.autotune:
            f0 = self.pipeline.autotune.autotune_f0(source.copy(), options.autotune_strength)
        else:
            f0 = source * pow(2, options.transpose / 12)
        return source, np.asarray(f0, dtype=np.float32)

    @torch.no_grad()
    def _content(self, source, context_seconds=2.0):
        """Content features [1, T, C] of ``source`` [1, samples], in passes
        with ``context_seconds`` either side so long inputs fit in memory."""
        if self.embedder_normalize:
            # Over the whole input, as a single pass would.
            source = F.layer_norm(source, source.shape[-1:])
        stride = embedder_hop_16k(self.embedder_name)
        rate = INPUT_RATE // stride
        chunk = EMBEDDER_CHUNK * (EMBEDDER_STRIDE // stride)
        is_kotovec = getattr(self.embedder, "is_kotovec", False)
        frames = (
            source.shape[-1] // stride
            if is_kotovec
            else (source.shape[-1] - EMBEDDER_FIELD) // stride + 1
        )
        context = max(0, int(round(context_seconds * rate)))
        parts = []
        for start in range(0, frames, chunk):
            stop = min(frames, start + chunk)
            left = max(0, start - context)
            right = min(frames, stop + context)
            if is_kotovec:
                window = source[:, left * stride : right * stride]
            else:
                window = source[:, left * stride : (right - 1) * stride + EMBEDDER_FIELD]
            part = extract_features(self.embedder, window, "v2", do_normalize=False).float()
            parts.append(part[:, start - left : stop - left])
        return torch.cat(parts, 1)

    @torch.no_grad()
    def _extract_ref_mel(self, ref_audio_path: str, data: dict, max_seconds: float = 8.0):
        """Extract normalized reference mel or VAE latent [1, C, T_ref] and mask for v3 prompting."""
        from rvc.rectified.mel import LogMel, normalize_mel

        rate = int(data["sample_rate"])
        ref = load_audio_infer(ref_audio_path, rate)
        max_samples = int(max_seconds * rate)
        if ref.shape[0] > max_samples:
            ref = ref[:max_samples]
        ref_t = torch.from_numpy(ref).view(1, -1).to(self.device)
        if self.flow.is_latent:
            ref_mel = self.vocoder.encode(ref_t)
            ch = self.flow.channels
            if self.flow.mel_shift is not None and self.flow.mel_scale is not None:
                ref_mel = (ref_mel - self.flow.mel_shift[:ch]) / self.flow.mel_scale[:ch]
            ref_mask = torch.ones((1, 1, ref_mel.shape[-1]), device=self.device, dtype=ref_mel.dtype)
            return ref_mel, ref_mask
        mel_fn = LogMel(
            sample_rate=rate,
            n_fft=int(data["n_fft"]),
            win_length=int(data["win_length"]),
            hop_length=int(data["hop_length"]),
            n_mels=int(data["n_mels"]),
            fmin=float(data["mel_fmin"]),
            fmax=float(data["mel_fmax"]),
        ).to(self.device)
        ref_mel = normalize_mel(mel_fn(ref_t), data)[:, : int(data["n_mels"]), :]
        if self.flow.mel_shift is not None and self.flow.mel_scale is not None:
            n_mels = int(data["n_mels"])
            ref_mel = (ref_mel - self.flow.mel_shift[:n_mels]) / self.flow.mel_scale[:n_mels]
        ref_mask = torch.ones((1, 1, ref_mel.shape[-1]), device=self.device, dtype=ref_mel.dtype)
        return ref_mel, ref_mask

    @torch.no_grad()
    def _inputs(self, audio, full, sid, pitch: PitchOptions, index: IndexOptions, retriever, content_context,
                formant_shift, tension_strength, breathiness_strength, ref_mel=None, ref_mask=None) -> Conditioning:
        """The flow's inputs for ``audio``, a NumPy array at ``INPUT_RATE``, at
        the mel frame rate. ``full`` is the same input at the mel's sample
        rate: training measures the loudness, breathiness and tension there,
        and a 16 kHz copy has lost what a sibilant carries above 8 kHz.
        ``retriever`` is the loaded index, or None."""
        data = self.flow_meta["config"]["data"]
        rate, hop = data["sample_rate"], data["hop_length"]
        source = torch.from_numpy(audio).view(1, -1).to(self.device)
        full = torch.from_numpy(full).view(1, -1).to(self.device)
        content = self._content(source, content_context)
        original = content
        if retriever is not None:
            from rvc.infer.retrieval import RetrievalConfig

            config = RetrievalConfig.build(k=index.k, power=index.power, continuity=index.continuity)
            content = retriever.retrieve(content, float(index.rate), config)
        upsample_factor = embedder_upsample_factor(self.embedder_name)
        content = upsample_content(content, data["content_interpolation"], factor=upsample_factor)
        original = upsample_content(original, data["content_interpolation"], factor=upsample_factor)
        frames = min(audio.shape[0] // INPUT_HOP, content.shape[1])
        content, original = content[:, :frames], original[:, :frames]

        source_f0, f0 = self._pitch(audio, frames, pitch)
        source_f0 = torch.from_numpy(source_f0).view(1, -1).to(self.device)
        f0 = torch.from_numpy(f0).view(1, -1).to(self.device)
        energy = smooth_curve(frame_energy(full, rate, frames))
        share = aperiodicity(full, rate, source_f0, frames)
        voiced = source_f0 > 0
        if breathiness_strength < 1 and voiced.any():
            # Voiced frames only: the unvoiced ones are the consonants. Only
            # the breathier than usual are pulled back: pulling the clearer
            # ones up as well made the whole voice breathier. On a sung test,
            # 0.5 halves the voiced frames heard as rough and leaves the rest
            # clearer than at 1, where scaling both ways left them murkier.
            usual = share[voiced].median()
            pulled = usual + float(breathiness_strength) * (share - usual)
            share = torch.where(voiced & (share > usual), pulled, share)
        breathiness = smooth_curve(share)
        strain = None
        if self.flow.encoder.tension is not None and tension_strength > 0:
            strain = float(tension_strength) * smooth_curve(
                tension(full, rate, source_f0, frames), TENSION_SMOOTH_SECONDS
            )

        # Everything above is at 100 frames per second; the mel has its own rate.
        frames = mel_frames(frames, rate, hop)
        content = to_mel_rate(content, frames, rate, hop)
        original = to_mel_rate(original, frames, rate, hop)
        f0 = f0_to_mel_rate(f0, frames, rate, hop)
        if retriever is not None and index.protect < 0.5:
            keep = torch.where(f0 > 0, 1.0, float(index.protect)).unsqueeze(-1)
            content = content * keep + original * (1.0 - keep)
        return Conditioning(
            content=content,
            f0=f0,
            energy=curve_to_mel_rate(energy, frames, rate, hop),
            speaker=torch.tensor([sid], device=self.device),
            mask=torch.ones(1, 1, frames, device=self.device),
            breathiness=curve_to_mel_rate(breathiness, frames, rate, hop),
            key_shift=torch.full((1,), float(formant_shift), device=self.device),
            tension=None if strain is None else curve_to_mel_rate(strain, frames, rate, hop),
            ref_mel=ref_mel,
            ref_mask=ref_mask,
        )

    @torch.no_grad()
    def _sample_mel(self, inputs: Conditioning, options: SamplingOptions):
        """Normalised mel [1, n_mels, T], in overlapping passes crossfaded."""
        frames = inputs.content.shape[1]
        cfg_scale = float(options.cfg_scale)
        # Single-speaker fine-tunes preserve the pretrain's null row for CFG; when
        # CFG > 1 on a mean-flow single-speaker fine-tune, force explicit midpoint
        # CFG so guidance uses (plain - null) even if guide_mlp wasn't fine-tuned.
        voice_profile = (self.flow_meta or {}).get("voice_profile") or {}
        is_single_voice = self.flow.speaker_count == 1 or bool(voice_profile.get("register_bank"))
        use_midpoint = bool(options.midpoint) or (
            cfg_scale != 1.0 and is_single_voice and self.flow.backbone.span_mlp is not None
        )
        noise = torch.randn(1, self.flow.channels, frames, device=self.device)
        mel = torch.zeros_like(noise)
        weight = torch.zeros(1, 1, frames, device=self.device)
        passes = 1 + max(0, -(-(frames - FLOW_CHUNK) // (FLOW_CHUNK - FLOW_OVERLAP)))
        with progress_task(passes * options.steps, "Sampling") as (progress, task):
            start = 0
            while start < frames:
                stop = self._flow_pass(
                    inputs, options.steps, cfg_scale, noise, mel, weight, start,
                    lambda: progress.advance(task), midpoint=use_midpoint,
                )
                if stop == frames:
                    break
                start = stop - FLOW_OVERLAP
        return mel / weight.clamp_min(1e-4)

    def _flow_amp_context(self):
        """Autocast context for ODE sampling, matching the configured precision."""
        if torch.device(self.device).type != "cuda":
            return nullcontext()
        precision = get_training_precision()
        if precision == "bf16":
            return torch.autocast("cuda", dtype=torch.bfloat16)
        if precision == "fp16" and (
            getattr(self.flow, "version", "") == "v4" or get_precision_preference() == "fp16"
        ):
            return torch.autocast("cuda", dtype=torch.float16)
        return nullcontext()

    def _flow_pass(
        self, inputs: Conditioning, steps, cfg_scale, noise, mel, weight, start, callback, midpoint: bool = False
    ):
        """One flow pass from ``start``, added into ``mel`` and ``weight`` with
        its crossfade ramps; returns where it stopped."""
        frames = inputs.content.shape[1]
        stop = min(frames, start + FLOW_CHUNK)
        with self._flow_amp_context():
            part = self.flow.sample(
                inputs.crop(start, stop), steps=steps, cfg_scale=cfg_scale, noise=noise[..., start:stop],
                callback=callback, midpoint=midpoint,
            ).float()
        ramp = torch.ones(stop - start, device=self.device)
        fade = min(FLOW_OVERLAP, stop - start)
        if start > 0:
            ramp[:fade] = torch.linspace(0.0, 1.0, fade, device=self.device)
        if stop < frames:
            ramp[-fade:] = torch.minimum(ramp[-fade:], torch.linspace(1.0, 0.0, fade, device=self.device))
        mel[..., start:stop] += part * ramp
        weight[..., start:stop] += ramp
        return stop

    @torch.no_grad()
    def _render(self, mel, f0):
        """Waveform from the flow's [1, channels, T], in passes crossfaded at the joins.
        The passes halve when one does not fit in memory."""
        hop = self.vocoder_config["data"]["hop_length"]
        frames = mel.shape[-1]
        half = VOCODER_CROSSFADE * hop // 2
        chunk = self.vocoder_chunk
        while True:
            output = torch.zeros(frames * hop, device=self.device)
            bounds = self._joins(mel, f0, chunk)
            try:
                with progress_task(len(bounds) - 1, "Rendering", disable=len(bounds) < 3) as (progress, task):
                    for start, stop in zip(bounds, bounds[1:]):
                        self._vocoder_pass(mel, f0, output, start, stop, half)
                        progress.advance(task)
                # Kept for the next conversions with this vocoder.
                self.vocoder_chunk = chunk
                return output.cpu().numpy()
            except torch.OutOfMemoryError:
                if chunk <= VOCODER_MIN_CHUNK:
                    raise
            # Outside the handler, whose traceback holds the pass's tensors.
            del output
            torch.cuda.empty_cache()
            chunk = max(VOCODER_MIN_CHUNK, chunk // 2)
            warning(f"The vocoder ran out of memory; rendering {chunk} frames per pass.", tag="[RECTIFIED]")

    def _joins(self, mel, f0, chunk) -> list:
        """Where the passes of at most ``chunk`` frames start and stop: each
        join at the quietest of the ``VOCODER_JOIN_SEARCH`` frames before
        where it would fall, an unvoiced one when there is one."""
        frames = mel.shape[-1]
        if self.flow.is_latent:
            loudness = mel[0].float().square().mean(0)
        else:
            bins = int(self.vocoder_config["data"]["n_mels"])
            loudness = mel[0, :bins].float().exp().mean(0)
        # Above every unvoiced frame's: a voiced frame is chosen only when no unvoiced one is near.
        loudness = loudness + (f0[0] > 0).float() * (loudness.max() + 1.0)
        bounds = [0]
        while frames - bounds[-1] > chunk:
            nominal = bounds[-1] + chunk
            first = max(bounds[-1] + 1, nominal - VOCODER_JOIN_SEARCH)
            bounds.append(first + int(loudness[first:nominal].argmin()))
        return bounds + [frames]

    def _vocoder_pass(self, mel, f0, output, start, stop, half):
        """Render frames ``start`` to ``stop`` and add them into ``output``,
        faded in and out over ``half`` samples either side of their joins."""
        hop = self.vocoder_config["data"]["hop_length"]
        frames = mel.shape[-1]
        left = max(0, start - VOCODER_CONTEXT)
        right = min(frames, stop + VOCODER_CONTEXT)
        audio = self.vocoder(mel[..., left:right], f0[:, left:right])[0, 0].float()
        position = torch.arange(left * hop, left * hop + audio.shape[0], device=self.device)
        weight = torch.ones_like(audio)
        if start > 0:
            weight = weight * ((position - (start * hop - half)) / (2 * half)).clamp(0, 1)
        if stop < frames:
            weight = weight * (((stop * hop + half) - position) / (2 * half)).clamp(0, 1)
        output[left * hop : left * hop + audio.shape[0]] += audio * weight

    def convert(
        self,
        audio_input_path: str,
        audio_output_path: str,
        flow_path: str,
        vocoder_path: str,
        sid: int = 0,
        pitch: PitchOptions = PitchOptions(),
        sampling: SamplingOptions = SamplingOptions(),
        index: IndexOptions = IndexOptions(),
        index_path: str = "",
        seed: int = 0,
        export_format: str = "WAV",
        formant_shift: float = 0.0,
        tension_strength: float = 1.0,
        breathiness_strength: float = 0.5,
        split_audio: bool = False,
        silence_gate_db: float = -60.0,
        content_context: float = 2.0,
        flow_submodel: str = "",
        match_level: bool = True,
        restore_level: bool = False,
        normalize_loudness: bool = False,
        min_loudness: float = -18.0,
        peak_limiter: bool = False,
        embedder_model: str = "",
        ref_audio_path: str = "",
        phonation_style: float = 0.0,
        f0_style: float = 0.0,
        duration_style: float = 0.0,
        style_match: float = 0.5,
        auto_register: bool = True,
    ):
        """Convert one file; returns the path written, or None on failure.

        ``embedder_model`` overrides the content embedder the flow records
        (contentvec when it records none).

        ``flow_submodel`` picks the flow when ``flow_path`` is a bundle; a
        bundled index, when the flow has one, is used in place of
        ``index_path``, an RVC retrieval index over this experiment's content
        features. ``seed`` 0 draws one.

        ``formant_shift`` moves the formants by that many semitones, apart
        from the pitch. ``tension_strength`` scales how far the input's
        tension, its departure from its own usual, carries over; ignored by a
        model without the input. ``breathiness_strength`` scales how far the
        input's voiced frames that are breathier than their median depart
        from it, against a rough or hoarse output.
        ``content_context`` is the seconds of audio each content pass sees
        either side.

        ``split_audio`` converts each non-silent segment on its own and puts
        the silences back. ``silence_gate_db`` fades the output out where the
        input is quieter than that, as ``AudioProcessor.gate_to_source`` does.
        ``match_level`` peak-normalises the input as the training data was,
        since the energy input is absolute; off, the input is only attenuated
        when it would clip. ``restore_level`` puts the output back at the
        input's level instead of the model's.

        ``normalize_loudness`` brings the output to the input's integrated
        loudness, or to ``min_loudness`` LUFS when the input is quieter than
        that, in place of either level. The model renders the input's
        dynamics, so its output can sit well under an RVC model's.
        ``peak_limiter`` then limits the peaks under -1 dBFS; off, the output
        is only scaled down when it would clip."""
        try:
            started = time.time()
            self._load_flow(flow_path, flow_submodel)
            flow_data = self.flow_meta["config"]["data"]
            self._load_vocoder(vocoder_path, flow_data)
            self._load_embedder(embedder_model or self.flow_meta.get("embedder_model", "contentvec"))
            vocoder_is_vae = bool(getattr(self.vocoder, "is_vae", False))
            if self.flow.is_latent:
                if not vocoder_is_vae:
                    raise ValueError(
                        "This latent flow model requires a VAE vocoder (e.g. nagi_stft_vae)."
                    )
                if int(self.vocoder.latent_dim) != int(self.flow.latent_dim):
                    raise ValueError(
                        f"Latent dimension mismatch: flow expects {self.flow.latent_dim}, "
                        f"vocoder provides {self.vocoder.latent_dim}."
                    )
                for key in ("sample_rate", "hop_length"):
                    if int(flow_data[key]) != int(self.vocoder_config["data"][key]):
                        raise ValueError(
                            f"The flow and vocoder models disagree on {key} "
                            f"({flow_data[key]} vs {self.vocoder_config['data'][key]})."
                        )
            else:
                if vocoder_is_vae:
                    raise ValueError(
                        "A mel-based flow model cannot be rendered with a VAE vocoder (nagi_stft_vae)."
                    )
                mismatch = mel_mismatch(flow_data, self.vocoder_config["data"])
                if mismatch:
                    raise ValueError(f"The flow and vocoder models disagree on {mismatch}.")
            if not 0 <= int(sid) < int(self.flow_meta["speaker_count"]):
                raise ValueError(f"Speaker {sid} is not in this model.")
            seed = int(seed) or random.randint(1, 2**31 - 1)
            torch.manual_seed(seed)
            voice_profile = self.flow_meta.get("voice_profile") or {}
            register_bank = voice_profile.get("register_bank")
            style_profile = voice_profile.get("style_profile")
            use_auto_reg = bool(auto_register and register_bank is not None and int(sid) == 0)
            index_source = "bundled" if self.flow_index is not None else os.path.basename(index_path)
            print_settings_panel(
                [
                    ("Input", audio_input_path),
                    ("Flow", os.path.basename(flow_path) + (f" [{flow_submodel}]" if flow_submodel else "")),
                    ("Vocoder", os.path.basename(vocoder_path)),
                    ("Speaker", f"auto ({register_bank['n_registers']} vocal registers)" if use_auto_reg else sid),
                    ("Pitch", pitch.describe()),
                    ("Pitch cleanup", pitch.describe_cleanup()),
                    ("Sampling", sampling.describe()),
                    ("Guidance", sampling.describe_guidance(
                        int(self.flow_meta["speaker_count"]), single_speaker_registers=bool(register_bank)
                    )),
                    ("Content context", f"{content_context:g} s"),
                    ("Formant shift", f"{formant_shift:+g} st"),
                    ("Tension", f"{tension_strength:g}" if self.flow.encoder.tension is not None else "not in this model"),
                    ("Breathiness", f"{breathiness_strength:g}"),
                    ("Style profile", f"match {style_match:g} ({len(style_profile['band_centers_log_f0'])} F0 bands)"
                     if (style_profile is not None and style_match > 0) else "off"),
                    ("Index", index.describe(index_source)),
                    ("Match level", ("on" if match_level else "off")
                     + (", output at the input's level" if restore_level else ", output at the model's level")),
                    ("Loudness", f"the input's, at least {min_loudness:g} LUFS" if normalize_loudness else "off"),
                    ("Peak limiter", "-1 dBFS" if peak_limiter else "off"),
                    ("Split audio", "on" if split_audio else "off"),
                    ("Silence gate", f"{silence_gate_db:g} dBFS"),
                    ("Seed", seed),
                ],
                title="Rectified conversion",
            )

            sample_rate = self.vocoder_config["data"]["sample_rate"]
            # Decoded once, at the mel's rate; content and pitch read a copy of it.
            full = load_audio_infer(audio_input_path, sample_rate)
            highpass = signal.butter(4, INPUT_HIGHPASS_HZ, "highpass", fs=sample_rate, output="sos")
            full = signal.sosfiltfilt(highpass, full).astype(np.float32)
            input_loudness = integrated_loudness(full, sample_rate)
            audio = librosa.resample(full, orig_sr=sample_rate, target_sr=INPUT_RATE, res_type="soxr_vhq")
            peak = float(np.abs(audio).max())
            gain = 0.95 / peak if peak > 0 else 1.0
            if not match_level:
                gain = min(gain, 1.0)
            audio = (audio * gain).astype(np.float32)
            full = (full * gain).astype(np.float32)
            # Only the boost is undone; a hot input stays attenuated.
            restore = 1.0 / max(gain, 1.0)
            retriever = self._load_retriever(index_path) if index.rate > 0 else None
            ref_mel = ref_mask = None
            if ref_audio_path and os.path.exists(ref_audio_path) and self.flow.backbone.supports_ref:
                ref_mel, ref_mask = self._extract_ref_mel(ref_audio_path, flow_data)
            from rvc.infer.pipeline import AudioProcessor

            def convert_segment(audio, full):
                if audio.shape[0] < EMBEDDER_FIELD + INPUT_HOP:
                    return np.zeros(round(audio.shape[0] * sample_rate / INPUT_RATE), dtype=np.float32)
                inputs = self._inputs(
                    audio, full, int(sid), pitch, index, retriever, content_context,
                    formant_shift, tension_strength, breathiness_strength,
                    ref_mel=ref_mel, ref_mask=ref_mask,
                )
                if style_profile is not None and float(style_match) > 0.0:
                    from rvc.rectified.voice_profile import apply_style_profile

                    br_m, te_m = apply_style_profile(
                        style_profile, inputs.f0, inputs.breathiness, inputs.tension, strength=float(style_match)
                    )
                    inputs = inputs._replace(breathiness=br_m, tension=te_m)
                if use_auto_reg:
                    from rvc.rectified.voice_profile import compute_register_weights

                    sw = compute_register_weights(
                        register_bank, inputs.f0, inputs.energy, inputs.tension, inputs.mask
                    )
                    inputs = inputs._replace(speaker_weights=sw)
                inputs = self.flow.prepare_styled_inputs(
                    inputs,
                    phonation_style=phonation_style,
                    f0_style=f0_style,
                    duration_style=duration_style,
                )
                mel = self._sample_mel(inputs, sampling)
                # The vocoder takes the normalised mel the flow produces.
                output = self._render(mel, inputs.f0) * (restore if restore_level else 1.0)
                return AudioProcessor.gate_to_source(
                    audio * restore, INPUT_RATE, output, sample_rate, silence_gate_db
                )

            if split_audio:
                segments, intervals = process_audio(audio, INPUT_RATE)
                info(f"Audio split into {len(segments)} segments.", tag="[RECTIFIED]")
                scale = sample_rate / INPUT_RATE
                converted = [
                    convert_segment(segment, full[round(start * scale) : round(stop * scale)])
                    for segment, (start, stop) in zip(segments, intervals)
                ]
                output = merge_audio(segments, converted, intervals, INPUT_RATE, sample_rate)
            else:
                output = convert_segment(audio, full)

            if normalize_loudness:
                output = output * loudness_gain(output, sample_rate, max(input_loudness, float(min_loudness)))
            # A loud passage can pass full scale at the model's level, and more so once boosted.
            if peak_limiter:
                output = limit_peaks(output.astype(np.float32), sample_rate)
            else:
                output = output / max(1.0, float(np.abs(output).max()))
            os.makedirs(os.path.dirname(os.path.abspath(audio_output_path)), exist_ok=True)
            sf.write(audio_output_path, output, sample_rate, format="WAV")
            if export_format != "WAV":
                from rvc.infer.infer import VoiceConverter

                target = os.path.splitext(audio_output_path)[0] + f".{export_format.lower()}"
                VoiceConverter.convert_audio_format(audio_output_path, target, export_format)
                os.remove(audio_output_path)
                audio_output_path = target
            success(
                f"Converted in {time.time() - started:.2f}s -> '{audio_output_path}'",
                tag="[RECTIFIED]",
            )
            return audio_output_path
        except Exception as error:
            print_error_panel(error, title="Rectified conversion failed", details=traceback.format_exc())
            return None
