import glob
import json
import math
import os
import random
import re
import shutil
from typing import NamedTuple

import numpy as np
import soundfile as sf
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset

from rvc.lib.algorithm.commons import upsample_content
from rvc.lib.algorithm.energy import frame_energy
from rvc.lib.audio_io import read_audio_sf
from rvc.lib.feature_io import feature_exists, load_f0_npy, load_feature_npy
from rvc.lib.paths import LOGS_DIR, MODELS_DIR, ROOT
from rvc.rectified.aperiodicity import aperiodicity, aperiodicity_and_tension, tension
from rvc.rectified.chouwagan import CONTRAST_SCALE, BandContrast
from rvc.rectified.flow import Conditioning
from rvc.rectified.mel import LogMel

CONFIG_DIR = os.path.join(ROOT, "rvc", "configs", "rectified")
#: Frame rate of the extracted pitch, of the content once ``upsample_content``
#: has doubled it, and of ``frame_energy``.
FEATURE_RATE = 100
#: Sample rates with a shipped config. Every one but 44.1 kHz has a 10 ms hop,
#: so a mel frame is a ``FEATURE_RATE`` frame.
SAMPLE_RATES = (32000, 40000, 44100, 48000)
DEFAULT_SAMPLE_RATE = 44100
#: Where downloaded rectified flow pretrains go.
PRETRAINED_DIR = os.path.join(MODELS_DIR, "pretraineds", "rectified")
#: Where the vocoders the flows render through go.
VOCODER_DIR = os.path.join(MODELS_DIR, "vocoders")


#: The trainers' folders inside an experiment, one per model.
PARTS = ("vocoder", "flow")


def run_dir(model_name: str, part: str) -> str:
    """``logs/<model_name>/<part>``: checkpoints, exports, events and previews."""
    return os.path.join(LOGS_DIR, model_name, part)


def vocoder_run_dir(model_name: str) -> str:
    """``logs/<model_name>/vocoder_<architecture>``, the recipe's."""
    from rvc.rectified.vocoder import experiment_architecture

    return run_dir(model_name, f"vocoder_{experiment_architecture(model_name)}")


def shipped_config(sample_rate: int = DEFAULT_SAMPLE_RATE) -> str:
    """Path of the shipped rectified config for ``sample_rate``."""
    if int(sample_rate) not in SAMPLE_RATES:
        raise ValueError(f"The rectified recipe has no config for {sample_rate} Hz, only {SAMPLE_RATES}.")
    return os.path.join(CONFIG_DIR, f"{int(sample_rate)}.json")


def run_config_path(model_name: str) -> str:
    return os.path.join(LOGS_DIR, model_name, "rectified_config.json")


def load_run_config(model_name: str, sample_rate: int | None = None) -> dict:
    """The experiment's rectified config, copied from the shipped one on first
    use. Not ``config.json``, which is the RVC config extraction writes.

    ``sample_rate`` picks the shipped config of a new experiment; an existing
    one must already be at it."""
    path = run_config_path(model_name)
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        shutil.copyfile(shipped_config(sample_rate or DEFAULT_SAMPLE_RATE), path)
    with open(path, encoding="utf-8") as handle:
        config = json.load(handle)
    own_rate = int(config["data"]["sample_rate"])
    if sample_rate and own_rate != int(sample_rate):
        raise ValueError(
            f"{model_name} is set up for {own_rate} Hz. Delete {path} to start it over at "
            f"{sample_rate} Hz, or use another model name."
        )
    return config


def read_filelist(model_name: str):
    """``filelist.txt`` rows as [audio, content, f0, f0_voiced, sid], paths
    resolved against the application root.

    Not ``rvc.train.utils.load_filepaths_and_text``: that module only imports
    with ``rvc/train`` on ``sys.path``, which the interface does not have.
    """
    path = os.path.join(LOGS_DIR, model_name, "filelist.txt")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} does not exist; preprocess and extract the dataset first."
        )
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            fields = line.strip().split("|")
            if len(fields) < 5:
                continue
            for column in range(4):
                fields[column] = os.path.normpath(os.path.join(ROOT, fields[column]))
            rows.append(fields)
    return rows


def speaker_count(entries) -> int:
    return max(int(entry[4]) for entry in entries) + 1


#: Width of the sine window the loudness and breathiness curves are smoothed
#: with, as DiffSinger smooths its variance curves.
SMOOTH_SECONDS = 0.06
#: The tension's: long enough to follow the phrase and not each vowel, whose
#: formants also move the harmonics' tilt.
TENSION_SMOOTH_SECONDS = 0.18


def smooth_curve(curve: torch.Tensor, seconds: float = SMOOTH_SECONDS) -> torch.Tensor:
    """``curve`` [batch, time] at ``FEATURE_RATE``, smoothed over ``seconds``."""
    width = int(round(seconds * FEATURE_RATE))
    kernel = torch.sin(torch.linspace(0, 1, width + 2, device=curve.device)[1:-1] * math.pi)
    kernel = (kernel / kernel.sum()).view(1, 1, -1)
    padded = F.pad(curve.unsqueeze(1), ((width - 1) // 2, width // 2), mode="replicate")
    return F.conv1d(padded, kernel.to(curve.dtype)).squeeze(1)


def _slice_number(path: str):
    """(recording, slice number) of a preprocessed slice, named
    ``{sid}_{idx0}_{idx1}``; None for any other name."""
    parts = os.path.splitext(os.path.basename(path))[0].split("_")
    if len(parts) != 3 or not parts[2].isdigit():
        return None
    return "_".join(parts[:2]), int(parts[2])


def split_holdout(entries, count: int, seed: int = 1234):
    """``(train, holdout)``: non-mute clips drawn with ``seed``, kept out of
    training for the validation loss. Drawn from the speakers in turn, so each
    has one and there are ``count`` or more, up to a tenth of the clips.

    Preprocessing cuts a recording into slices that overlap the next one, so
    the slices before and after a held one are left out of both lists."""
    candidates = [i for i, entry in enumerate(entries) if "mute" not in os.path.basename(entry[0])]
    by_speaker = {}
    for index in sorted(candidates, key=lambda i: entries[i][0]):
        by_speaker.setdefault(entries[index][4], []).append(index)
    rng = random.Random(seed)
    pools = [by_speaker[sid] for sid in sorted(by_speaker)]
    for pool in pools:
        rng.shuffle(pool)
    rng.shuffle(pools)
    target = min(max(count, len(pools)), len(candidates) // 10) if count > 0 else 0
    held = set()
    while len(held) < target:
        for pool in pools:
            if pool and len(held) < target:
                held.add(pool.pop())

    slices = {_slice_number(entry[0]): i for i, entry in enumerate(entries)}
    overlapping = set()
    for index in held:
        key = _slice_number(entries[index][0])
        if key is not None:
            recording, number = key
            overlapping.update(slices.get((recording, number + step), index) for step in (-1, 1))
    train = [entry for i, entry in enumerate(entries) if i not in held and i not in overlapping]
    return train, [entries[i] for i in sorted(held)]


def mel_frames(feature_frames: int, sample_rate: int, hop: int) -> int:
    """Mel frames covered by ``feature_frames`` frames at ``FEATURE_RATE``."""
    return int(feature_frames * sample_rate / (hop * FEATURE_RATE))


def _positions(length: int, frames: int, sample_rate: int, hop: int, device):
    """Neighbouring ``FEATURE_RATE`` indices and weight for each mel frame."""
    position = torch.arange(frames, device=device, dtype=torch.float64)
    position = (position * hop * FEATURE_RATE / sample_rate).clamp(max=length - 1)
    left = position.floor().long()
    right = (left + 1).clamp(max=length - 1)
    return left, right, (position - left).float()


def to_mel_rate(features: torch.Tensor, frames: int, sample_rate: int, hop: int) -> torch.Tensor:
    """``[..., time, channels]`` at ``FEATURE_RATE`` -> ``frames`` mel frames, linearly."""
    left, right, weight = _positions(features.shape[-2], frames, sample_rate, hop, features.device)
    weight = weight.unsqueeze(-1)
    return features[..., left, :] * (1 - weight) + features[..., right, :] * weight


def curve_to_mel_rate(curve: torch.Tensor, frames: int, sample_rate: int, hop: int) -> torch.Tensor:
    """``to_mel_rate`` of a curve, [batch, time] -> [batch, frames]."""
    return to_mel_rate(curve.unsqueeze(-1), frames, sample_rate, hop)[..., 0]


#: Half-width, in frames, of the median an octave error is judged against.
OCTAVE_RADIUS = 25


def _voiced_median(log_f0: np.ndarray, voiced: np.ndarray, radius: int) -> np.ndarray:
    """Median of the voiced ``log_f0`` within ``radius`` frames of each voiced
    frame; unvoiced frames are left as they are."""
    values = np.where(voiced, log_f0, np.nan)
    padded = np.pad(values, radius, constant_values=np.nan)
    windows = np.lib.stride_tricks.sliding_window_view(padded, 2 * radius + 1)
    out = log_f0.copy()
    out[voiced] = np.nanmedian(windows[voiced], axis=-1)
    return out


def clean_f0(f0: np.ndarray, median_radius: int = 0, fix_octaves: bool = False) -> np.ndarray:
    """Pitch at ``FEATURE_RATE`` with octave jumps folded back onto the local
    median and a median filter of ``median_radius`` frames over voiced frames;
    unvoiced frames stay 0."""
    f0 = np.asarray(f0, dtype=np.float32)
    voiced = f0 > 0
    if not voiced.any() or (median_radius <= 0 and not fix_octaves):
        return f0
    log_f0 = np.log2(np.where(voiced, f0, 1.0))
    if fix_octaves:
        jump = log_f0 - _voiced_median(log_f0, voiced, OCTAVE_RADIUS)
        log_f0 = np.where(voiced & (np.abs(jump) > 0.75), log_f0 - np.round(jump), log_f0)
    if median_radius > 0:
        log_f0 = _voiced_median(log_f0, voiced, int(median_radius))
    return np.where(voiced, np.exp2(log_f0), 0.0).astype(np.float32)


def f0_to_mel_rate(f0: torch.Tensor, frames: int, sample_rate: int, hop: int) -> torch.Tensor:
    """``[..., time]`` pitch at ``FEATURE_RATE`` -> ``frames`` mel frames.

    Interpolated only between two voiced frames; elsewhere the nearer frame, so
    no frame gets a pitch halfway to zero.
    """
    left, right, weight = _positions(f0.shape[-1], frames, sample_rate, hop, f0.device)
    a, b = f0[..., left], f0[..., right]
    nearest = torch.where(weight < 0.5, a, b)
    return torch.where((a > 0) & (b > 0), a * (1 - weight) + b * weight, nearest)


def embedder_of(model_name: str) -> str:
    from rvc.lib.catalog import experiment_embedder

    return experiment_embedder(model_name, LOGS_DIR)


def latest_checkpoint(directory: str, prefix: str):
    """Newest ``<prefix>_<step>.pth`` in ``directory``, or None."""
    pattern = re.compile(rf"{re.escape(prefix)}_(\d+)\.pth$")
    found = []
    for path in glob.glob(os.path.join(directory, f"{prefix}_*.pth")):
        match = pattern.search(os.path.basename(path))
        if match:
            found.append((int(match.group(1)), path))
    return max(found)[1] if found else None


#: What a run keeps of its training checkpoints (``<prefix>_<step>.pth``):
#: the latest, all of them, or none, when only the exports are written and a
#: stopped run cannot resume. Exports are always kept.
CHECKPOINT_MODES = ("latest", "all", "none")


def remove_older(directory: str, prefix: str, keep: str | None = None) -> None:
    """Delete ``<prefix>_*.pth`` in ``directory`` but ``keep``; all without it."""
    for path in glob.glob(os.path.join(directory, f"{prefix}_*.pth")):
        if keep is None or os.path.abspath(path) != os.path.abspath(keep):
            os.remove(path)


def pretrained_weights(path: str) -> dict:
    """Weights from a training checkpoint (its EMA when present) or an export."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("architecture"):
        raise ValueError(f"{path} is a {checkpoint['architecture']} vocoder, not a flow.")
    ema = checkpoint.get("ema")
    return ema["shadow"] if ema else checkpoint["model"]


def check_pretrain_embedder(path: str, embedder: str) -> None:
    """Raise when the flow export at ``path`` was trained on another content
    embedder's features than ``embedder``. A checkpoint records none, so it
    passes."""
    from rvc.lib.catalog import embedder_family

    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    trained_on = checkpoint.get("embedder_model")
    if trained_on and embedder_family(trained_on) != embedder_family(embedder):
        raise ValueError(
            f"{os.path.basename(path)} was trained on {trained_on} features, and this "
            f"experiment was extracted with {embedder}. Use a {embedder} pretrain, or "
            f"train from scratch."
        )


class FlowItem(NamedTuple):
    """One flow training crop, without a batch axis: ``mel`` [channels, T]
    (the band contrast under the mel, for a flow that has it),
    ``content`` [T, C], the curves [T], and the rest one number each."""

    mel: torch.Tensor
    content: torch.Tensor
    f0: torch.Tensor
    energy: torch.Tensor
    breathiness: torch.Tensor
    tension: torch.Tensor
    key_shift: float
    speed: float
    speaker: int


class Reference(NamedTuple):
    """The preview clip, as a batch of one: its ``mel`` [1, channels, T], not
    normalised, its ``audio`` [1, samples], the ``path`` it came from and the
    flow's ``inputs`` for it."""

    mel: torch.Tensor
    audio: torch.Tensor
    path: str
    inputs: Conditioning


def reflect_crop_audio(
    audio: torch.Tensor, start_sample: int, length_samples: int, margin: int
) -> tuple[torch.Tensor, int, int]:
    """Slice ``audio[start_sample - margin : start_sample + length_samples + margin]``
    matching ``LogMel``'s clip-boundary reflection padding.

    Returns ``(chunk, zero_left, zero_right)`` where ``chunk`` has length
    ``length_samples + 2 * margin``, ``chunk[margin : margin + length_samples]``
    is ``audio[start_sample : start_sample + length_samples]``, and
    ``zero_left`` / ``zero_right`` count samples lying outside ``[0, len(audio))``
    (so zero-padded transforms like ``BandContrast`` can mask them cleanly).
    """
    orig_len = int(audio.shape[-1])
    margin = int(margin)
    stop_sample = int(start_sample) + int(length_samples)
    if margin <= 0:
        end = min(stop_sample, orig_len)
        seg = audio[start_sample:end]
        if seg.shape[-1] < length_samples:
            seg = F.pad(seg, (0, length_samples - seg.shape[-1]))
        return seg, 0, max(0, stop_sample - orig_len)

    # Ensure enough samples for reflection (mirrors LogMel's short-clip padding).
    work = audio
    if work.shape[-1] <= margin:
        work = F.pad(work, (0, margin + 1 - work.shape[-1]))
    work_len = int(work.shape[-1])

    avail_left = min(int(start_sample), margin)
    need_left = margin - avail_left
    if need_left > 0:
        left_real = work[0:avail_left]
        left_refl = work[1 : need_left + 1].flip(0)
        left = torch.cat((left_refl, left_real), dim=0)
    else:
        left = work[start_sample - margin : start_sample]

    mid_end = min(stop_sample, orig_len)
    mid = work[start_sample:mid_end]
    if mid.shape[-1] < length_samples:
        mid = F.pad(mid, (0, length_samples - mid.shape[-1]))

    avail_right = max(0, min(orig_len - stop_sample, margin))
    need_right = margin - avail_right
    if need_right > 0:
        right_real = work[stop_sample : stop_sample + avail_right]
        # Reflect around the last sample of ``work`` (matching F.pad(..., mode="reflect")).
        # If stop_sample exceeded orig_len, pad the extra right overhang with zeros.
        refl_end = work_len - 1
        refl_start = max(0, refl_end - need_right)
        right_refl = work[refl_start:refl_end].flip(0)
        if right_refl.shape[-1] < need_right:
            right_refl = F.pad(right_refl, (0, need_right - right_refl.shape[-1]))
        right = torch.cat((right_real, right_refl), dim=0)
    else:
        right = work[stop_sample : stop_sample + margin]

    zero_left = max(0, margin - int(start_sample))
    zero_right = max(0, stop_sample + margin - orig_len)
    return torch.cat((left, mid, right), dim=0), zero_left, zero_right


def _mel_margin_frames(mel: LogMel, contrast, hop: int, key_shift: float = 0.0) -> int:
    """Minimum frames of audio context on each side so STFTs match full-clip values."""
    win = int(round(mel.win_length * (2.0 ** (float(key_shift) / 12.0))))
    mel_half = max(0, (win - hop + 1) // 2)
    contrast_half = (contrast.fft_size // 2 - hop // 2) if contrast is not None else 0
    return max(1, math.ceil(max(mel_half, contrast_half) / max(1, hop)))


class RectifiedDataset(Dataset):
    """Clips from an extracted RVC experiment.

    ``vocoder`` items are fixed-length (mel, f0, audio) crops; ``flow`` items
    are ``FlowItem`` crops of up to ``segment_frames``. The mel is taken over the whole clip
    before cropping, as at inference. Flow items are pitch-shifted and
    time-stretched at random with the config's probabilities; ``feature_cache``
    holds the same items made ahead of training. Without
    ``augment``, neither mode is randomly cropped (vocoder items take the
    middle), and flow items are not shifted or stretched. A flow with
    ``contrast_band_edges`` has its items' and the preview's mel carry that
    band contrast after the bins.
    """

    def __init__(
        self,
        entries,
        config: dict,
        mode: str,
        segment_frames: int,
        augment: bool = True,
        content_upsample: int = 2,
        raw_audio: bool = False,
    ):
        if mode not in ("vocoder", "flow"):
            raise ValueError(f"mode must be 'vocoder' or 'flow', not {mode!r}.")
        self.entries = entries
        self.data = config["data"]
        self.mode = mode
        self.segment_frames = int(segment_frames)
        self.content_upsample = int(content_upsample)
        self.raw_audio = bool(raw_audio) and mode == "flow"
        self.hop = int(self.data["hop_length"])
        self.sample_rate = int(self.data["sample_rate"])
        self.mel = LogMel.from_config(self.data)
        self.content_channels = int(config["flow"]["model"]["content_channels"])
        self.key_shift_range = float(config["flow"].get("key_shift_range", 0.0))
        self.key_shift_prob = float(config["flow"].get("key_shift_prob", 0.0))
        self.stretch_range = tuple(config["flow"].get("time_stretch_range", (1.0, 1.0)))
        self.stretch_prob = float(config["flow"].get("time_stretch_prob", 0.0))
        self.augment = augment
        self.tension = bool(config["flow"]["model"].get("tension", False))
        edges = config["flow"]["model"].get("contrast_band_edges") if mode == "flow" else None
        self.contrast = BandContrast(self.sample_rate, self.hop, edges) if edges else None

    def __len__(self):
        return len(self.entries)

    def _audio(self, path):
        data, sample_rate = read_audio_sf(path, dtype="float32")
        audio = torch.from_numpy(data)
        if sample_rate != self.sample_rate:
            raise ValueError(
                f"{path} is {sample_rate} Hz; the rectified models train at "
                f"{self.sample_rate} Hz. Preprocess the dataset at that rate."
            )
        return audio.mean(-1) if audio.dim() == 2 else audio

    def _energy(self, audio, frames, hop):
        """Smoothed loudness per mel frame of ``hop`` samples, [batch, frames],
        from ``audio`` [batch, samples]."""
        feature_frames = audio.shape[-1] // (self.sample_rate // FEATURE_RATE)
        energy = smooth_curve(frame_energy(audio, self.sample_rate, feature_frames))
        return curve_to_mel_rate(energy, frames, self.sample_rate, hop)

    def _breathiness(self, audio, f0, frames, hop):
        """Smoothed aperiodic share per mel frame of ``hop`` samples, [batch,
        frames], from ``audio`` [batch, samples] and its pitch ``f0`` [batch,
        time] at ``FEATURE_RATE``."""
        feature_frames = audio.shape[-1] // (self.sample_rate // FEATURE_RATE)
        share = smooth_curve(aperiodicity(audio, self.sample_rate, f0, feature_frames))
        return curve_to_mel_rate(share, frames, self.sample_rate, hop)

    def _tension(self, audio, f0, frames, hop):
        """Smoothed tension per mel frame, as ``_breathiness``; zeros for a
        model without the input."""
        if not self.tension:
            return torch.zeros(audio.shape[0], frames)
        feature_frames = audio.shape[-1] // (self.sample_rate // FEATURE_RATE)
        curve = smooth_curve(tension(audio, self.sample_rate, f0, feature_frames), TENSION_SMOOTH_SECONDS)
        return curve_to_mel_rate(curve, frames, self.sample_rate, hop)

    def _breathiness_and_tension(self, audio, f0, frames, hop):
        """Smoothed breathiness and tension per mel frame from a single STFT pass."""
        feature_frames = audio.shape[-1] // (self.sample_rate // FEATURE_RATE)
        ap, tr = aperiodicity_and_tension(
            audio, self.sample_rate, f0, feature_frames, need_tension=self.tension
        )
        breath = curve_to_mel_rate(smooth_curve(ap), frames, self.sample_rate, hop)
        if not self.tension:
            strain = torch.zeros(audio.shape[0], frames, device=audio.device, dtype=breath.dtype)
        else:
            strain = curve_to_mel_rate(
                smooth_curve(tr, TENSION_SMOOTH_SECONDS), frames, self.sample_rate, hop
            )
        return breath, strain

    def _with_contrast(self, mel, audio, f0, hop, scale=1.0):
        """``mel`` [n_mels, frames] with the band contrast after it, for a flow
        that learns it; ``f0`` [frames] is the audio's own pitch, and
        ``scale`` the factor the mel was shifted by."""
        if self.contrast is None:
            return mel
        contrast = self.contrast(audio.unsqueeze(0), f0.unsqueeze(0), hop, scale)[0] / CONTRAST_SCALE
        return torch.cat((mel, contrast), dim=0)

    def content(self, index):
        """Clip ``index``'s content at ``FEATURE_RATE``, [time, channels]."""
        return upsample_content(
            torch.from_numpy(load_feature_npy(self.entries[index][1])),
            self.data["content_interpolation"],
            factor=self.content_upsample,
        )

    def source(self, index):
        """What ``features`` takes of clip ``index``: its audio, its pitch
        and content at ``FEATURE_RATE``, and its speaker."""
        wav_path, _, _, f0_path, sid = self.entries[index]
        f0 = torch.from_numpy(load_f0_npy(f0_path))
        return self._audio(wav_path), f0, self.content(index), int(sid)

    def __getitem__(self, index):
        if self.mode == "flow":
            return self._flow_item(*self.source(index))
        wav_path, _, _, f0_path, _ = self.entries[index]
        source_f0 = torch.from_numpy(load_f0_npy(f0_path))
        return self._vocoder_item(self._audio(wav_path), source_f0)

    def _vocoder_item(self, audio, f0):
        frames = min(audio.shape[0] // self.hop, mel_frames(f0.shape[0], self.sample_rate, self.hop))
        f0 = f0_to_mel_rate(f0, frames, self.sample_rate, self.hop)
        if frames < self.segment_frames:
            audio = F.pad(audio, (0, self.segment_frames * self.hop - audio.shape[0]))
            f0 = F.pad(f0, (0, self.segment_frames - f0.shape[0]))
            frames = self.segment_frames
        audio = audio[: frames * self.hop]
        if self.augment:
            start = random.randint(0, frames - self.segment_frames)
        else:
            start = (frames - self.segment_frames) // 2
        stop = start + self.segment_frames
        # Crop before LogMel with an STFT margin so every frame matches full-clip STFT.
        margin = _mel_margin_frames(self.mel, None, self.hop)
        pad_left = min(start, margin)
        pad_right = min(frames - stop, margin)
        crop_start = start - pad_left
        crop_stop = stop + pad_right
        with torch.no_grad():
            mel = self.mel(audio[crop_start * self.hop : crop_stop * self.hop].unsqueeze(0))[
                0, :, pad_left : pad_left + self.segment_frames
            ]
        return mel, f0[start:stop], audio[start * self.hop : stop * self.hop]

    def _flow_item(self, audio, source_f0, content, sid):
        """A crop shifted and stretched as ``features`` does, both drawn when
        augmenting, cropped BEFORE computing STFT/DSP features."""
        key_shift, hop = 0.0, self.hop
        if not self.raw_audio:
            if self.augment and self.key_shift_range > 0 and random.random() < self.key_shift_prob:
                key_shift = random.uniform(-self.key_shift_range, self.key_shift_range)
            if self.augment and self.stretch_prob > 0 and random.random() < self.stretch_prob:
                low, high = self.stretch_range
                hop = int(round(self.hop * low * (high / low) ** random.random()))
        frames = min(
            audio.shape[0] // hop,
            mel_frames(source_f0.shape[0], self.sample_rate, hop),
            mel_frames(content.shape[0], self.sample_rate, hop),
        )
        length = min(frames, self.segment_frames)
        start = random.randint(0, frames - length) if self.augment else 0
        stop = start + length
        audio = audio[: frames * hop]
        content_mel = to_mel_rate(content, frames, self.sample_rate, hop)[start:stop]
        own_f0_full = f0_to_mel_rate(source_f0, frames, self.sample_rate, hop)
        f0 = own_f0_full[start:stop] * 2.0 ** (key_shift / 12.0)

        # Crop audio with STFT + smoothing margin before computing features.
        stft_margin = _mel_margin_frames(self.mel, self.contrast, hop, key_shift)
        smooth_margin_sec = max(SMOOTH_SECONDS, TENSION_SMOOTH_SECONDS if self.tension else SMOOTH_SECONDS) * 0.5 + 0.04
        curve_margin = max(stft_margin, math.ceil(smooth_margin_sec * self.sample_rate / max(1, hop)) + 1)

        if self.raw_audio:
            mel = audio[start * hop : stop * hop]
        else:
            pad_l = min(start, stft_margin)
            pad_r = min(frames - stop, stft_margin)
            c_start, c_stop = start - pad_l, stop + pad_r
            c_frames = c_stop - c_start
            audio_stft = audio[c_start * hop : c_stop * hop]
            with torch.no_grad():
                mel = self.mel(audio_stft.unsqueeze(0), key_shift, hop)[0, :, :c_frames]
            mel = self._with_contrast(mel, audio_stft, own_f0_full[c_start:c_stop], hop, 2.0 ** (key_shift / 12.0))
            mel = mel[:, pad_l : pad_l + length]

        # Curves over cropped window with smoothing margin (or full clip if short).
        cp_l = min(start, curve_margin)
        cp_r = min(frames - stop, curve_margin)
        cc_start, cc_stop = start - cp_l, stop + cp_r
        cc_frames = cc_stop - cc_start
        if cc_start == 0 and cc_stop == frames:
            audio_c = audio.unsqueeze(0)
            f0_c = source_f0.unsqueeze(0)
        else:
            feat_hop = self.sample_rate // FEATURE_RATE
            s0 = cc_start * hop
            s1 = cc_stop * hop
            # Align start to exact FEATURE_RATE sample boundary so f0_c aligns with audio_c.
            f0_idx0 = s0 // feat_hop
            s0_aligned = f0_idx0 * feat_hop
            audio_c = audio[s0_aligned:s1].unsqueeze(0)
            feat_len = max(1, (s1 - s0_aligned) // feat_hop)
            f0_c = source_f0[f0_idx0 : f0_idx0 + feat_len].unsqueeze(0)
            # Recompute local frame mapping from s0_aligned.
            local_audio_offset_frames = (s0 - s0_aligned) / hop
            energy_full = smooth_curve(frame_energy(audio_c, self.sample_rate, feat_len))
            ap, tr = aperiodicity_and_tension(audio_c, self.sample_rate, f0_c, feat_len, need_tension=self.tension)
            breath_full = smooth_curve(ap)
            strain_full = (
                smooth_curve(tr, TENSION_SMOOTH_SECONDS)
                if self.tension
                else torch.zeros_like(breath_full)
            )
            pos = (
                (torch.arange(length, dtype=torch.float64) + cp_l + local_audio_offset_frames)
                * hop
                * FEATURE_RATE
                / self.sample_rate
            ).clamp(max=feat_len - 1)
            left_i = pos.floor().long()
            right_i = (left_i + 1).clamp(max=feat_len - 1)
            w = (pos - left_i).float()

            def _sample_curve(curve_1d):
                return curve_1d[0, left_i] * (1.0 - w) + curve_1d[0, right_i] * w

            return FlowItem(
                mel=mel, content=content_mel, f0=f0,
                energy=_sample_curve(energy_full),
                breathiness=_sample_curve(breath_full),
                tension=_sample_curve(strain_full),
                key_shift=key_shift, speed=hop / self.hop, speaker=sid,
            )

        energy = self._energy(audio_c, cc_frames, hop)[0, cp_l : cp_l + length]
        breathiness, strain = self._breathiness_and_tension(audio_c, f0_c, cc_frames, hop)
        return FlowItem(
            mel=mel, content=content_mel, f0=f0,
            energy=energy,
            breathiness=breathiness[0, cp_l : cp_l + length],
            tension=strain[0, cp_l : cp_l + length],
            key_shift=key_shift, speed=hop / self.hop, speaker=sid,
        )

    def features(self, audio, source_f0, content, sid, key_shift=0.0, hop=None):
        """The whole clip as a ``FlowItem``, shifted by ``key_shift`` semitones
        (pitch and formants) and stretched by reading it at ``hop`` samples a
        frame (a longer hop reads the clip faster)."""
        hop = hop or self.hop
        frames = min(
            audio.shape[0] // hop,
            mel_frames(source_f0.shape[0], self.sample_rate, hop),
            mel_frames(content.shape[0], self.sample_rate, hop),
        )
        audio = audio[: frames * hop]
        content = to_mel_rate(content, frames, self.sample_rate, hop)
        own_f0 = f0_to_mel_rate(source_f0, frames, self.sample_rate, hop)
        f0 = own_f0 * 2.0 ** (key_shift / 12.0)
        if self.raw_audio:
            mel = audio
        else:
            with torch.no_grad():
                mel = self.mel(audio.unsqueeze(0), key_shift, hop)[0, :, :frames]
            mel = self._with_contrast(mel, audio, own_f0, hop, 2.0 ** (key_shift / 12.0))
        breathiness, strain = self._breathiness_and_tension(
            audio.unsqueeze(0), source_f0.unsqueeze(0), frames, hop
        )
        return FlowItem(
            mel=mel, content=content, f0=f0,
            energy=self._energy(audio.unsqueeze(0), frames, hop)[0],
            breathiness=breathiness[0],
            tension=strain[0],
            key_shift=key_shift, speed=hop / self.hop, speaker=sid,
        )

    def _reference_item(self, audio, content, f0, sid, path, max_frames=None):
        """``content`` and ``f0`` at ``FEATURE_RATE``."""
        frames = min(
            audio.shape[0] // self.hop,
            mel_frames(min(f0.shape[0], content.shape[0]), self.sample_rate, self.hop),
        )
        if max_frames is not None:
            frames = min(frames, max_frames)
        audio = audio[: frames * self.hop]
        content = to_mel_rate(content, frames, self.sample_rate, self.hop)
        breathiness, strain = self._breathiness_and_tension(
            audio.unsqueeze(0), f0.unsqueeze(0), frames, self.hop
        )
        f0 = f0_to_mel_rate(f0, frames, self.sample_rate, self.hop)
        with torch.no_grad():
            mel = self.mel(audio.unsqueeze(0))[:, :, :frames]
        mel = self._with_contrast(mel[0], audio, f0, self.hop).unsqueeze(0)
        energy = self._energy(audio.unsqueeze(0), frames, self.hop)
        inputs = Conditioning(
            content=content.unsqueeze(0), f0=f0.unsqueeze(0), energy=energy,
            speaker=torch.tensor([int(sid)]), mask=torch.ones(1, 1, frames),
            breathiness=breathiness, tension=strain,
        )
        return Reference(mel, audio.unsqueeze(0), path, inputs)

    def _custom_reference(self):
        """``logs/reference`` as the RVC trainer reads it, speaker 0, or None.

        Needs ``ref_audio.wav`` as well as the features: the vocoder renders
        from its mel and the flow reads its loudness.
        """
        from rvc.lib.audio_io import load_audio
        from rvc.lib.terminal import info, warning

        folder = os.path.join(LOGS_DIR, "reference")
        feats_path = os.path.join(folder, "ref_feats.npy")
        f0_path = os.path.join(folder, "ref_f0f.npy")
        audio_path = os.path.join(folder, "ref_audio.wav")
        if not (os.path.isfile(feats_path) and os.path.isfile(f0_path)):
            return None
        if not os.path.isfile(audio_path):
            warning("logs/reference has no ref_audio.wav; previewing a dataset clip instead.", tag="[REFERENCE]")
            return None
        features = load_feature_npy(feats_path)
        if features.ndim != 2 or features.shape[1] != self.content_channels:
            warning(
                f"logs/reference/ref_feats.npy is {'x'.join(map(str, features.shape))} but this "
                f"model takes {self.content_channels}-wide features; it was made with a different "
                f"embedder. Previewing a dataset clip instead.",
                tag="[REFERENCE]",
            )
            return None
        f0 = torch.from_numpy(np.load(f0_path).astype(np.float32))
        factor = 1 if abs(features.shape[0] - f0.shape[0]) < abs(features.shape[0] * 2 - f0.shape[0]) else 2
        content = upsample_content(
            torch.from_numpy(features.astype(np.float32)),
            self.data["content_interpolation"],
            factor=factor,
        )
        audio = torch.from_numpy(load_audio(audio_path, self.sample_rate).astype(np.float32))
        info("Using custom reference input from 'logs/reference/'.", tag="[REFERENCE]")
        return self._reference_item(audio, content, f0, 0, folder)

    def reference(self, max_seconds: float = 10.0):
        """The preview clip as a ``Reference``, or None.

        ``logs/reference`` when it is usable, as in the RVC trainer; otherwise
        the first non-mute dataset clip of at least two seconds, in path order,
        cut to ``max_seconds``.
        """
        custom = self._custom_reference()
        if custom is not None:
            return custom
        ordered = sorted(range(len(self.entries)), key=lambda i: self.entries[i][0])
        return next(filter(None, (self._clip(index, max_seconds) for index in ordered)), None)

    def _clip(self, index: int, max_seconds: float):
        """Clip ``index`` as a ``Reference`` cut to ``max_seconds``; None for
        a mute one or one under two seconds."""
        wav_path, content_path, _, f0_path, sid = self.entries[index]
        if "mute" in os.path.basename(wav_path):
            return None
        audio = self._audio(wav_path)
        if audio.shape[0] < 2 * self.sample_rate:
            return None
        f0 = torch.from_numpy(load_f0_npy(f0_path))
        if feature_exists(content_path):
            content = upsample_content(
                torch.from_numpy(load_feature_npy(content_path)),
                self.data["content_interpolation"],
                factor=self.content_upsample,
            )
        elif self.mode == "vocoder":
            # Extracted without an embedder: filelist.txt names content
            # features that were skipped, and the vocoder preview only reads
            # the mel, F0 and audio.
            content = torch.zeros(f0.shape[0], self.content_channels)
        else:
            raise FileNotFoundError(content_path)
        max_frames = int(max_seconds * self.sample_rate) // self.hop
        return self._reference_item(audio, content, f0, sid, wav_path, max_frames)

    def speaker_clips(self, count: int, max_seconds: float = 10.0) -> list:
        """Up to ``count`` clips as ``Reference``s, of speakers spread over the
        dataset's; a speaker gives a second one only once each has given one."""
        by_speaker = {}
        for index in sorted(range(len(self.entries)), key=lambda i: self.entries[i][0]):
            by_speaker.setdefault(int(self.entries[index][4]), []).append(index)
        speakers = sorted(by_speaker)
        speakers = speakers[:: max(1, len(speakers) // max(1, count))]
        clips = []
        for turn in range(max(map(len, by_speaker.values()), default=0)):
            for speaker in speakers:
                if len(clips) == count:
                    return clips
                if turn < len(by_speaker[speaker]):
                    clip = self._clip(by_speaker[speaker][turn], max_seconds)
                    if clip is not None:
                        clips.append(clip)
        return clips

    def speaker_reference_audio(self, sid: int, exclude_path: str = "", max_seconds: float = 6.0):
        """Return a clean ``[1, samples]`` audio clip from speaker ``sid``
        (different from ``exclude_path`` when possible) for v3 in-context
        preview prompting, or None when no suitable clip exists."""
        exclude = os.path.abspath(exclude_path) if exclude_path else ""
        candidates = [
            entry[0] for entry in self.entries
            if int(entry[4]) == int(sid) and "mute" not in os.path.basename(entry[0])
        ]
        candidates.sort()
        fallback = None
        for wav_path in candidates:
            is_excluded = bool(exclude and os.path.abspath(wav_path) == exclude)
            audio = self._audio(wav_path)
            if audio.shape[0] < 2 * self.sample_rate:
                continue
            max_frames = int(max_seconds * self.sample_rate) // self.hop
            frames = min(audio.shape[0] // self.hop, max_frames)
            if frames <= 0:
                continue
            clip = audio[: frames * self.hop].unsqueeze(0)
            if not is_excluded:
                return clip
            if fallback is None:
                fallback = clip
        return fallback


def collate_vocoder(batch):
    mel, f0, audio = zip(*batch)
    return torch.stack(mel), torch.stack(f0), torch.stack(audio).unsqueeze(1)


def collate_flow(batch, frames=None, multiple=1):
    """``FlowItem``s -> the mel [B, n_mels, T] (or raw audio [B, T * hop] for
    on-the-fly latent encoding) and its ``Conditioning``, padded to ``frames``,
    or to the longest item rounded up to a ``multiple``. A fixed length keeps
    every batch one shape for ``torch.compile``."""
    raw_audio = batch[0].mel.dim() == 1
    lengths = [item.f0.shape[0] for item in batch]
    frames = frames or -(-max(lengths) // multiple) * multiple
    size = len(batch)
    if raw_audio:
        hop = batch[0].mel.shape[0] // max(1, lengths[0])
        mel = torch.zeros(size, frames * hop, dtype=batch[0].mel.dtype)
    else:
        mel = torch.zeros(size, batch[0].mel.shape[0], frames)
    # Padding reads as silence: no pitch, the energy floor, fully aperiodic.
    inputs = Conditioning(
        content=torch.zeros(size, frames, batch[0].content.shape[-1]),
        f0=torch.zeros(size, frames),
        energy=torch.full((size, frames), -1.0),
        speaker=torch.tensor([item.speaker for item in batch], dtype=torch.long),
        mask=torch.zeros(size, 1, frames),
        breathiness=torch.ones(size, frames),
        key_shift=torch.tensor([item.key_shift for item in batch], dtype=torch.float32),
        speed=torch.tensor([item.speed for item in batch], dtype=torch.float32),
        tension=torch.zeros(size, frames),
    )
    for i, item in enumerate(batch):
        n = lengths[i]
        if raw_audio:
            mel[i, : item.mel.shape[0]] = item.mel
        else:
            mel[i, :, :n] = item.mel
        inputs.content[i, :n] = item.content
        inputs.f0[i, :n] = item.f0
        inputs.energy[i, :n] = item.energy
        inputs.breathiness[i, :n] = item.breathiness
        inputs.tension[i, :n] = item.tension
        inputs.mask[i, :, :n] = 1.0
    return mel, inputs


def _pretrained_exports(kind: str) -> list:
    """``kind`` exports in ``PRETRAINED_DIR``: ``*_<kind>_<suffix>.pth``,
    ``<kind>_*.pth``, or a download named plainly ``*_<kind>.pth``."""
    found = (
        glob.glob(os.path.join(PRETRAINED_DIR, f"*_{kind}_*.pth"))
        + glob.glob(os.path.join(PRETRAINED_DIR, f"{kind}_*.pth"))
        + glob.glob(os.path.join(PRETRAINED_DIR, f"*_{kind}.pth"))
    )
    return sorted(set(found))


def _vocoder_files(pattern: str) -> list:
    return glob.glob(os.path.join(VOCODER_DIR, pattern))


def list_exports(kind: str) -> list:
    """Models to render with: exported ``kind`` models (``flow`` or
    ``vocoder``) under ``logs/*/flow`` or ``logs/*/vocoder*``; for flows, also
    those kept where RVC models are, at an experiment's root, and the bundles
    holding one; for vocoders, also ``VOCODER_DIR``'s exports. The flow
    pretrains are starting points and are left out."""
    from rvc.lib.catalog import list_bundles, list_root_flows, relative, sort_key
    from rvc.lib.model_bundle import RECTIFIED_KIND

    folder = "vocoder*" if kind == "vocoder" else kind
    paths = glob.glob(os.path.join(LOGS_DIR, "*", folder, f"*_{kind}_*.pth"))
    if kind == "vocoder":
        paths += _vocoder_files("*.pth")
    found = sorted((relative(path) for path in paths), key=sort_key)
    if kind == "flow":
        found += list_root_flows(LOGS_DIR) + list_bundles(LOGS_DIR, RECTIFIED_KIND)
    return found


def resolve_vocoder(reference: str) -> str:
    """The vocoder a flow names, as a path here, or "". A bundle made on
    another machine names a path that may not exist, so the file name is
    looked up among this machine's vocoders too."""
    from rvc.lib.catalog import relative

    if not reference:
        return ""
    if os.path.exists(reference):
        return relative(reference)
    name = os.path.basename(reference.replace("\\", "/"))
    return next((path for path in list_exports("vocoder") if os.path.basename(path) == name), "")


def describe_flow(path: str, submodel: str | None = None) -> dict:
    """``submodels`` (the flows in a bundle, else []), ``submodel`` (the one
    described), its ``speakers``, its resolved ``vocoder`` and its
    ``embedder`` ("" when the file does not record one)."""
    from rvc.lib.model_bundle import RECTIFIED_KIND, bundle_model_info, bundle_model_names, is_model_bundle

    if not path or not os.path.isfile(path):
        return {"submodels": [], "submodel": "", "speakers": [0], "vocoder": "", "embedder": ""}
    if is_model_bundle(path):
        names = bundle_model_names(path, RECTIFIED_KIND)
        name = submodel if submodel in names else (names[0] if names else "")
        info = bundle_model_info(path, name) if name else {}
        count, reference = info.get("speakers_id"), info.get("vocoder") or ""
        embedder = info.get("embedder_model") or ""
        is_multi_reg = bool((info.get("voice_profile") or {}).get("register_bank"))
    else:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        names, name = [], ""
        count, reference = checkpoint.get("speaker_count"), checkpoint.get("vocoder") or ""
        embedder = checkpoint.get("embedder_model") or ""
        is_multi_reg = bool((checkpoint.get("voice_profile") or {}).get("register_bank"))
    return {
        "submodels": names,
        "submodel": name,
        "speakers": [0] if is_multi_reg else list(range(int(count or 1))),
        "vocoder": resolve_vocoder(reference),
        "embedder": embedder,
    }


def list_pretrained(kind: str) -> list:
    """Starting points for a run: ``vocoder_g``, ``vocoder_d`` or ``flow``.

    Other runs' training checkpoints and exports, plus the custom pretrained
    folder.
    """
    from rvc.lib.catalog import list_custom_pretraineds, relative

    patterns = {
        "vocoder_g": ["G_*.pth", "*_vocoder_*.pth", "*_vocoder.pth"],
        "vocoder_d": ["D_*.pth"],
        "flow": ["F_*.pth", "*_flow_*.pth", "flow_*.pth", "*_flow.pth"],
    }[kind]
    folder = "flow" if kind == "flow" else "vocoder*"
    shared = PRETRAINED_DIR if kind == "flow" else VOCODER_DIR
    found = []
    for pattern in patterns:
        found += glob.glob(os.path.join(LOGS_DIR, "*", folder, pattern))
        if not pattern.endswith(("G_*.pth", "D_*.pth", "F_*.pth")):
            found += glob.glob(os.path.join(shared, pattern))
    custom = list_custom_pretraineds({"vocoder_g": "G", "vocoder_d": "D", "flow": "F"}[kind])
    return sorted({relative(path) for path in found}) + custom


def amp_setup(precision: str, device: torch.device, tag: str):
    """Autocast dtype and GradScaler for the run's precision.

    FP16 needs the scaler; BF16 has FP32's exponent range and does not. A
    precision the GPU cannot run falls back to FP32.
    """
    from rvc.lib.terminal import warning

    precision = str(precision).lower()
    if device.type != "cuda" or precision == "fp32":
        return None, None
    if precision == "bf16" and not torch.cuda.is_bf16_supported():
        warning("BF16 is not supported on this GPU; training in FP32.", tag=tag)
        return None, None
    if precision == "fp16":
        scaler = torch.amp.GradScaler("cuda", init_scale=2.0**10, growth_interval=2000)
        return torch.float16, scaler
    return torch.bfloat16, None


def precision_label(amp_dtype) -> str:
    tf32 = torch.backends.cuda.matmul.allow_tf32 and torch.backends.cudnn.allow_tf32
    if amp_dtype is None:
        return "FP32 (TF32 matmul/conv)" if tf32 else "FP32"
    if amp_dtype == torch.float16:
        return "FP16 autocast + GradScaler"
    return "BF16 autocast"


def _renders(path: str, data: dict) -> bool:
    """Whether ``path`` is a rectified vocoder export that renders the mel of
    ``data``, read without loading its weights."""
    from rvc.rectified.vocoder import EXPORT_ARCHITECTURES, mel_mismatch, vocoder_data_for

    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        return (
            checkpoint.get("kind") == "rectified_vocoder" and checkpoint.get("architecture") in EXPORT_ARCHITECTURES
            and mel_mismatch(data, vocoder_data_for(checkpoint, data)) is None
        )
    except Exception:
        return False


def default_pretrained(kind: str, data: dict | None = None):
    """The newest ``flow`` pretrain in ``PRETRAINED_DIR``, or the default
    ``vocoder`` in ``VOCODER_DIR``: ``RECTIFIED_DEFAULT_VOCODER``, else the
    newest export; with ``data``, only one that renders that mel. None when
    there is none."""
    from rvc.lib.catalog import default_vocoder, sort_key

    if kind == "vocoder":
        paths = _vocoder_files("*.pth")
        if data is not None:
            paths = [path for path in paths if _renders(path, data)]
        return default_vocoder(paths)
    paths = _pretrained_exports(kind)
    return max(paths, key=sort_key) if paths else None
