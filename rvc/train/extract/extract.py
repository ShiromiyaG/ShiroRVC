import os
import sys
import glob
import time
import torch
from pathlib import Path

project_root = str(Path(__file__).resolve().parents[3])
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from rvc.configs.vocoders import (
    RECTIFIED_EXTRACTION,
    get_vocoder_sample_rates,
    normalize_vocoder,
)
import numpy as np
import soundfile as sf
import concurrent.futures
import multiprocessing as mp
import json
from collections import deque

from rvc.lib.terminal import (
    error as print_error,
    info,
    install_rich_print,
    progress_task,
    success,
    warning,
)

install_rich_print()

from rvc.lib.catalog import NO_EMBEDDER
from rvc.lib.utils import load_audio_16k, load_embedder_model, extract_features
from rvc.train.extract.preparing_files import generate_config, generate_filelist
from rvc.train.extract.noise_mutes import (
    NOISE_SAMPLES,
    is_noise_source,
    noise_audio,
    prepare_noise_mutes,
)
from rvc.lib.predictors.f0 import CREPE, RMVPE, FCPE, SwiftF0, HSPE, HybridF0, load_high_register_settings
from rvc.configs.config import Config

# Load config
config = Config()
mp.set_start_method("spawn", force=True)


class FeatureInput:
    def __init__(self, f0_method="rmvpe", device="cpu"):
        self.hop_size = 160  # default
        self.sample_rate = 16000  # default
        self.f0_bin = 256
        self.f0_max = 1100.0
        self.f0_min = 50.0
        self.f0_mel_min = 1127 * np.log(1 + self.f0_min / 700)
        self.f0_mel_max = 1127 * np.log(1 + self.f0_max / 700)
        self.device = device

        if f0_method in ("crepe", "crepe-tiny"):
            self.model = CREPE(
                device=self.device, sample_rate=self.sample_rate, hop_size=self.hop_size
            )
        elif f0_method == "rmvpe":
            # Training labels must be the TRUE pitch, never fold-mode values
            # (fold is an inference-side trick for models trained on stock
            # octave-folded labels).  Only relevant when the corrector is
            # enabled in assets/config.json.
            high_register = load_high_register_settings()
            high_register["mode"] = "true_pitch"
            self.model = RMVPE(
                device=self.device,
                sample_rate=self.sample_rate,
                hop_size=self.hop_size,
                high_register=high_register,
            )
        elif f0_method == "fcpe":
            self.model = FCPE(
                device=self.device, sample_rate=self.sample_rate, hop_size=self.hop_size
            )
        elif f0_method == "swiftf0":
            self.model = SwiftF0(
                device=self.device, sample_rate=self.sample_rate, hop_size=self.hop_size
            )
        elif f0_method == "hspe":
            self.model = HSPE(
                device=self.device, sample_rate=self.sample_rate, hop_size=self.hop_size
            )
        elif f0_method == "hybrid":
            high_register = load_high_register_settings()
            high_register["mode"] = "true_pitch"
            self.model = HybridF0(
                device=self.device,
                sample_rate=self.sample_rate,
                hop_size=self.hop_size,
                high_register=high_register,
            )
        self.f0_method = f0_method

    def compute_f0(self, x, p_len=None):
        if self.f0_method == "crepe":
            f0 = self.model.get_f0(x, self.f0_min, self.f0_max, p_len, "full")
        elif self.f0_method == "crepe-tiny":
            f0 = self.model.get_f0(x, self.f0_min, self.f0_max, p_len, "tiny")
        elif self.f0_method == "rmvpe":
            f0 = self.model.get_f0(x, filter_radius=0.03)
        elif self.f0_method == "fcpe":
            f0 = self.model.get_f0(x, p_len, filter_radius=0.006, test_time_augmentation=True)
        elif self.f0_method == "swiftf0":
            f0 = self.model.get_f0(x, self.f0_min, self.f0_max, p_len)
        elif self.f0_method == "hspe":
            f0 = self.model.get_f0(x, self.f0_min, 2000.0, p_len)
        elif self.f0_method == "hybrid":
            f0 = self.model.get_f0(x, self.f0_min, self.f0_max, p_len, filter_radius=0.03)
        return f0

    def coarse_f0(self, f0):
        f0_mel = 1127.0 * np.log(1.0 + f0 / 700.0)
        f0_mel = np.clip(
            (f0_mel - self.f0_mel_min)
            * (self.f0_bin - 2)
            / (self.f0_mel_max - self.f0_mel_min)
            + 1,
            1,
            self.f0_bin - 1,
        )
        return np.rint(f0_mel).astype(np.uint8, copy=False)

    def process_batch(self, batched_model, group, audio=None):
        """``process_file`` for several equal-length clips in one pass.

        Falls back to the single path for the whole group on any failure: a
        batch is all-or-nothing on the GPU, and one unreadable file must not
        cost the other fifteen.
        """
        try:
            if audio is None:
                audio = [load_audio_16k(info[0]) for info in group]
            contours = batched_model.infer_from_audio_batch(audio, thred=0.03)
        except Exception as error:
            print_error(
                f"Batch of {len(group)} failed on {self.device} ({error}); "
                f"retrying one at a time.",
                tag="[EXTRACT]",
            )
            for info in group:
                self.process_file(info)
            return

        for info, contour in zip(group, contours):
            _, opt_path_coarse, opt_path_full, _ = info
            feature_pit = np.asarray(contour, dtype=np.float32)
            np.save(opt_path_full, feature_pit, allow_pickle=False)
            np.save(opt_path_coarse, self.coarse_f0(feature_pit), allow_pickle=False)

    def process_file(self, file_info, audio=None):
        inp_path, opt_path_coarse, opt_path_full, _ = file_info
        if os.path.exists(opt_path_coarse) and os.path.exists(opt_path_full):
            return

        try:
            np_arr = load_audio_16k(inp_path) if audio is None else audio
            feature_pit = np.asarray(self.compute_f0(np_arr), dtype=np.float32)
            np.save(opt_path_full, feature_pit, allow_pickle=False)
            coarse_pit = self.coarse_f0(feature_pit)
            np.save(opt_path_coarse, coarse_pit, allow_pickle=False)
        except Exception as error:
            print_error(
                f"Could not extract {inp_path} on {self.device}: {error}",
                tag="[EXTRACT]",
            )


#: Clips per GPU pass.  A 3-second clip is far too small to fill a GPU on its
#: own, so both stages ran mostly between kernels rather than in them; 16 gets
#: ~8x the throughput and the little that 32 adds is not worth the extra
#: activation memory on an 8 GB card.
BATCH_SIZE = 16


#: Threads reading clip headers; the scan is I/O, not compute.
SCAN_THREADS = 16


def _clip_length(source):
    """``source``'s length at 16 kHz, from its header; -1 when unreadable."""
    if is_noise_source(source):
        # Synthesised, and every mute clip is the same length.
        return NOISE_SAMPLES
    try:
        clip = sf.info(source)
    except Exception:
        return -1
    # The length after resampling, the same way ``load_audio_16k`` derives it:
    # bucketing on the source frame count would put a clip at the project rate
    # in the same batch as a mute whose count is already at 16 kHz.
    return int(round(clip.frames * 16000 / clip.samplerate))


def scan_lengths(sources):
    """``{source: length at 16 kHz}`` for ``sources``, headers read in parallel
    once for both stages."""
    lengths = {}
    if not sources:
        return lengths
    with concurrent.futures.ThreadPoolExecutor(SCAN_THREADS) as pool, progress_task(
        len(sources), "Scanning clip lengths", leave=True
    ) as (progress, task_id):
        for index, (source, length) in enumerate(
            zip(sources, pool.map(_clip_length, sources, chunksize=256)), 1
        ):
            lengths[source] = length
            if index % 1024 == 0 or index == len(sources):
                progress.update(task_id, completed=index)
    return lengths


def _grouped_by_length(files, lengths=None):
    """``files`` bucketed by exact 16 kHz sample count, longest bucket first.

    Exact, not approximate: a batch has to be one tensor, and padding clips to
    a common length would change the model's own padding and every frame that
    follows -- measured at up to 95% relative error on the embeddings.  Equal
    lengths make a batch the same arithmetic as the loop it replaces.

    Preprocessing cuts on a fixed grid, so the great majority of a dataset
    lands on one length (78% of a real experiment here, all 3.00 s); the
    ragged tails fall into small buckets and, at worst, into buckets of one,
    which is exactly the old path.

    ``lengths`` (from ``scan_lengths``) saves reading the headers again; a
    clip missing from it is read here. Unreadable clips (-1) share a bucket and
    fail one at a time through the batch fallback.
    """
    lengths = lengths or {}
    buckets = {}
    for file_info in files:
        source = file_info[0]
        frames = lengths.get(source)
        if frames is None:
            frames = _clip_length(source)
        buckets.setdefault(frames, []).append(file_info)
    return sorted(buckets.values(), key=len, reverse=True)


def _pending_groups(files, lengths, done):
    """``(group, size)`` per batch of equal-length clips: the clips ``done``
    does not rule out, and how many the batch held for the progress bar."""
    for bucket in _grouped_by_length(files, lengths):
        for start in range(0, len(bucket), BATCH_SIZE):
            chunk = bucket[start : start + BATCH_SIZE]
            yield [info for info in chunk if not done(info)], len(chunk)


def _prefetched(groups, workers):
    """``(group, size, audio)`` in order, the audio of the next batches decoded
    and resampled on ``workers`` threads while the GPU runs the current one.
    ``audio`` is None for an empty group or when a clip would not load; the
    callers then fall back to their one-clip path, which reports the error."""

    def load(group):
        return [_clip_audio(info[0]) for info in group] if group else None

    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        queue = deque()
        groups = iter(groups)

        def submit():
            item = next(groups, None)
            if item is not None:
                queue.append((*item, pool.submit(load, item[0])))

        for _ in range(workers * 2):
            submit()
        while queue:
            group, size, future = queue.popleft()
            submit()
            try:
                audio = future.result()
            except Exception:
                audio = None
            yield group, size, audio


def process_files(files, f0_method, device, threads, lengths=None):
    if device == "cpu":
        torch.set_num_threads(max(1, threads))
    fe = FeatureInput(f0_method=f0_method, device=device)
    # Only RMVPE has a batched path; the others keep the one-at-a-time loop.
    batched = getattr(fe.model, "model", None)
    batched = batched if hasattr(batched, "infer_from_audio_batch") else None

    groups = _pending_groups(
        files, lengths, lambda info: os.path.exists(info[1]) and os.path.exists(info[2])
    )
    with progress_task(len(files), f"F0 {device}", leave=True) as (progress, task_id):
        for group, size, audio in _prefetched(groups, max(2, threads)):
            if batched is None or len(group) == 1 or audio is None:
                for index, info in enumerate(group):
                    fe.process_file(info, None if audio is None else audio[index])
            else:
                fe.process_batch(batched, group, audio)
            progress.advance(task_id, size)


def _lengths_for(files, lengths):
    """The part of ``lengths`` one worker needs, so each pickles only its own."""
    if not lengths:
        return None
    return {info[0]: lengths[info[0]] for info in files if info[0] in lengths}


def run_pitch_extraction(files, devices, f0_method, threads, lengths=None):
    if f0_method in ("swiftf0", "hybrid"):
        from rvc.lib.predictors.swiftf0 import ensure_swiftf0_model

        ensure_swiftf0_model(os.path.join("rvc", "models", "predictors", "swift.onnx"))
    elif f0_method == "hspe":
        from rvc.lib.predictors.hspe import ensure_hspe_model

        ensure_hspe_model(os.path.join("rvc", "models", "predictors", "hspe_offline.onnx"))
    devices_str = ", ".join(devices)
    info(
        f"Pitch extraction: {f0_method}, {num_processes} threads on {devices_str}.",
        tag="[EXTRACT]",
    )
    start_time = time.time()

    with concurrent.futures.ProcessPoolExecutor(max_workers=len(devices)) as executor:
        tasks = [
            executor.submit(
                process_files,
                files[i :: len(devices)],
                f0_method,
                devices[i],
                threads // len(devices),
                _lengths_for(files[i :: len(devices)], lengths),
            )
            for i in range(len(devices))
        ]
        for task in concurrent.futures.as_completed(tasks):
            task.result()

    success(
        f"Pitch extraction finished in {time.time() - start_time:.2f}s.",
        tag="[EXTRACT]",
    )


#: fp16 puts a quantisation floor under the retrieval index vectors built from
#: these features while inference queries with float32 ones; fp32 doubles the
#: feature cache (~550MB -> ~1.1GB for 2h) but is the better default.
FEATURE_PRECISIONS = {"fp32": np.float32, "fp16": np.float16}


def _clip_audio(source):
    """A work item's 16 kHz audio: a file to read, or a mute's noise to make.

    The mute clips' embedder input is deterministic in their spec, so it is
    synthesised here instead of being written to disk and read back.
    """
    return noise_audio(source) if is_noise_source(source) else load_audio_16k(source)


def process_file_embedding(
    files, embedder_model, device_num, device, n_threads,
    feature_precision="fp32", lengths=None,
):
    dtype = FEATURE_PRECISIONS.get(feature_precision, np.float32)
    model, do_normalize = load_embedder_model(embedder_model)
    model = model.to(device).float()
    model.eval()
    if device == "cpu":
        torch.set_num_threads(max(1, n_threads))
    use_amp = str(device).startswith("cuda")

    def save(file_info, feats_out):
        source, _, _, out_file_path = file_info
        if np.isfinite(feats_out).all():
            np.save(
                out_file_path,
                feats_out.astype(dtype, copy=False),
                allow_pickle=False,
            )
        else:
            warning(f"{source} produced NaN values; skipping.", tag="[EXTRACT]")

    def worker(file_info, audio=None):
        source, _, _, out_file_path = file_info
        if os.path.exists(out_file_path):
            return
        audio = _clip_audio(source) if audio is None else audio
        feats = torch.from_numpy(audio).to(device).float()
        feats = feats.view(1, -1)
        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=use_amp,
        ):
            result = extract_features(model, feats, "v2", do_normalize=do_normalize)
        save(file_info, result.squeeze(0).float().cpu().numpy())

    def batch_worker(group, audio):
        """One forward pass for a group of equal-length clips.

        Same all-or-nothing fallback as the pitch stage: on any failure the
        group is redone one clip at a time, so a single bad file costs its
        neighbours a retry rather than their features.
        """
        try:
            feats = torch.from_numpy(np.stack(audio)).to(device).float()
            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=use_amp,
            ):
                result = extract_features(model, feats, "v2", do_normalize=do_normalize)
            out = result.float().cpu().numpy()
        except Exception as error:
            print_error(
                f"Batch of {len(group)} failed on {device} ({error}); "
                f"retrying one at a time.",
                tag="[EXTRACT]",
            )
            for info in group:
                worker(info)
            return
        for info, feats_out in zip(group, out):
            save(info, feats_out)

    with progress_task(
        len(files),
        f"Features {device}",
        leave=True,
    ) as (progress, task_id):
        groups = _pending_groups(files, lengths, lambda info: os.path.exists(info[3]))
        with torch.inference_mode():
            for group, size, audio in _prefetched(groups, max(2, n_threads)):
                if len(group) == 1 or audio is None:
                    for index, info in enumerate(group):
                        worker(info, None if audio is None else audio[index])
                else:
                    batch_worker(group, audio)
                progress.advance(task_id, size)


def run_embedding_extraction(
    files, devices, embedder_model, threads,
    feature_precision="fp32", lengths=None,
):
    devices_str = ", ".join(devices)
    info(
        f"Embedding extraction: {num_processes} threads on {devices_str}.",
        tag="[EXTRACT]",
    )
    start_time = time.time()
    with concurrent.futures.ProcessPoolExecutor(max_workers=len(devices)) as executor:
        tasks = [
            executor.submit(
                process_file_embedding,
                files[i :: len(devices)],
                embedder_model,
                i,
                devices[i],
                threads // len(devices),
                feature_precision,
                _lengths_for(files[i :: len(devices)], lengths),
            )
            for i in range(len(devices))
        ]
        for task in concurrent.futures.as_completed(tasks):
            task.result()

    success(
        f"Embedding extraction finished in {time.time() - start_time:.2f}s.",
        tag="[EXTRACT]",
    )


if __name__ == "__main__":
    exp_dir = sys.argv[1]
    f0_method = sys.argv[2]
    num_processes = int(sys.argv[3])
    gpus = sys.argv[4]
    sample_rate = sys.argv[5]
    vocoder_arch = sys.argv[6]
    if vocoder_arch != RECTIFIED_EXTRACTION:
        vocoder_arch = normalize_vocoder(vocoder_arch)
        if int(sample_rate) not in get_vocoder_sample_rates(vocoder_arch):
            raise ValueError(
                f"{vocoder_arch} does not provide a configuration for {sample_rate} Hz."
            )
    embedder_model = sys.argv[7]
    include_mutes = int(sys.argv[8]) if len(sys.argv) > 8 else 5
    feature_precision = sys.argv[9] if len(sys.argv) > 9 else "fp32"
    if feature_precision not in FEATURE_PRECISIONS:
        warning(
            f"Unknown feature precision {feature_precision!r}; using fp32.",
            tag="[EXTRACT]",
        )
        feature_precision = "fp32"

    # The slices at the project rate.  ``load_audio_16k`` resamples each one as
    # it is read, so no second copy of the dataset has to exist on disk.
    wav_path = os.path.join(exp_dir, "sliced_audios")
    os.makedirs(os.path.join(exp_dir, "f0"), exist_ok=True)
    os.makedirs(os.path.join(exp_dir, "f0_voiced"), exist_ok=True)
    os.makedirs(os.path.join(exp_dir, "extracted"), exist_ok=True)

    file_path = os.path.join(exp_dir, "model_info.json")
    if os.path.exists(file_path):
        with open(file_path, "r") as f:
            data = json.load(f)
    else:
        data = {}
    data["embedder_model"] = embedder_model
    with open(file_path, "w") as f:
        json.dump(data, f, indent=4)

    files = []
    audio_files = [
        path
        for path in glob.glob(os.path.join(wav_path, "*"))
        if os.path.isfile(path)
    ]
    audio_files.sort(key=os.path.getsize, reverse=True)
    for file in audio_files:
        file_name = os.path.basename(file)
        feature_name = os.path.splitext(file_name)[0] + ".npy"
        file_info = [
            file,
            os.path.join(exp_dir, "f0", file_name + ".npy"),
            os.path.join(exp_dir, "f0_voiced", file_name + ".npy"),
            os.path.join(exp_dir, "extracted", feature_name),
        ]
        files.append(file_info)

    # Features from the removed content perturbation are deleted before the
    # flag, so an interrupted run still redoes them.
    if data.get("content_perturbation"):
        info("Features were extracted from perturbed audio; re-extracting them.", tag="[EXTRACT]")
        for file_info in files:
            if os.path.exists(file_info[3]):
                os.remove(file_info[3])
        del data["content_perturbation"]
        with open(file_path, "w") as f:
            json.dump(data, f, indent=4)

    devices =["cpu"] if gpus == "-" else [f"cuda:{idx}" for idx in gpus.split("-")]

    # Finished clips are dropped before anything reads an audio header, so a
    # resumed extraction starts where it stopped.
    pitch_pending = [f for f in files if not (os.path.exists(f[1]) and os.path.exists(f[2]))]
    # Without an embedder (a vocoder-only experiment) only the pitch is extracted.
    use_embedder = embedder_model != NO_EMBEDDER
    embed_pending = [f for f in files if use_embedder and not os.path.exists(f[3])]
    lengths = scan_lengths(sorted({f[0] for f in pitch_pending + embed_pending}))

    if pitch_pending:
        run_pitch_extraction(pitch_pending, devices, f0_method, num_processes, lengths)
    else:
        info("Pitch already extracted for every clip.", tag="[EXTRACT]")

    # The mute clips' pitch is written, not tracked (they are unvoiced by
    # construction), so they join only the embedding pass.
    _, mute_files = prepare_noise_mutes(exp_dir, sample_rate, embedder_model, include_mutes)
    embed_pending += [f for f in mute_files if use_embedder and not os.path.exists(f[3])]

    if not use_embedder:
        info("No embedder: content features skipped.", tag="[EXTRACT]")
    elif embed_pending:
        run_embedding_extraction(
            embed_pending,
            devices,
            embedder_model,
            num_processes,
            feature_precision,
            lengths,
        )
    else:
        info("Features already extracted for every clip.", tag="[EXTRACT]")

    if vocoder_arch != RECTIFIED_EXTRACTION:
        generate_config(sample_rate, exp_dir, vocoder_arch, embedder_model)
    generate_filelist(exp_dir, sample_rate, include_mutes, embedder_model, vocoder_arch)
