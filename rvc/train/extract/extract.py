import os
import sys
import time
import torch
import torch.nn.functional as F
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

from rvc.lib.audio_io import audio_info, read_audio_sf, scan_audio_entries
from rvc.lib.catalog import NO_EMBEDDER, embedder_family
from rvc.lib.utils import (
    embedder_feature_dim,
    extract_features,
    extract_features_varlen,
    load_audio_16k,
    load_embedder_model,
)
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

_WRITE_QUEUE_MAX = 16
_WRITE_QUEUE_MAX_KOTOVEC = 128
_WRITER_WORKERS = 2
_MAX_PREFETCH_WORKERS = 4
_BATCH_SIZE_TTA2X = 8
_BATCH_SIZE_KOTOVEC = 64
_KOTOVEC_WINDOW_SIZE = 512
_CPU_ONNX_METHODS = ("swiftf0",)


def _windowed_size_order(scanned: list, window: int = _KOTOVEC_WINDOW_SIZE) -> list:
    """Preserve sequential on-disk directory order while sorting by file size
    inside local windows so GPU batches stay tightly length-matched without
    turning disk reads into full-corpus random seeks."""
    if len(scanned) <= window:
        return sorted(scanned, key=lambda item: item[2], reverse=True)
    out = []
    for start in range(0, len(scanned), window):
        chunk = scanned[start : start + window]
        chunk.sort(key=lambda item: item[2], reverse=True)
        out.extend(chunk)
    return out


def _drain_writes(pending: deque, limit: int = 0) -> None:
    """Wait on the oldest queued disk writes until at most ``limit`` remain."""
    while len(pending) > limit:
        pending.popleft().result()


class _GPUResampler:
    """Cached GPU Kaiser-sinc resampler (project SR -> 16 kHz).

    Matches ``soxr_vhq`` to >100 dB SNR on vocal material while running ~40x
    faster than single-threaded CPU resampling and keeping the resulting 16 kHz
    waveforms directly on GPU for RMVPE and HuBERT/ContentVec/SpinV2.
    """

    def __init__(self, device: str):
        self.device = device
        self._enabled = str(device).startswith("cuda")
        self._resamplers = {}

    @property
    def enabled(self) -> bool:
        return self._enabled

    def _get_resampler(self, orig_sr: int):
        resampler = self._resamplers.get(orig_sr)
        if resampler is None:
            import torchaudio

            resampler = torchaudio.transforms.Resample(
                orig_freq=int(orig_sr),
                new_freq=16000,
                lowpass_filter_width=64,
                rolloff=0.95,
                resampling_method="sinc_interp_kaiser",
                beta=14.769656459379492,
            ).to(self.device)
            self._resamplers[orig_sr] = resampler
        return resampler

    def to_16k_tensors(self, raw_items) -> list[torch.Tensor]:
        """Convert a list of ``(audio_np, sr)`` items to 1D 16 kHz float32 GPU tensors."""
        if not raw_items:
            return []

        # Fast path: entire batch shares one non-16k rate and one length -> single GPU kernel.
        first_audio, first_sr = raw_items[0]
        if (
            self._enabled
            and len(raw_items) > 1
            and first_sr != 16000
            and all(sr == first_sr and a.shape[0] == first_audio.shape[0] for a, sr in raw_items)
        ):
            target = int(round(first_audio.shape[0] * 16000 / first_sr))
            batch = torch.from_numpy(np.stack([a for a, _ in raw_items], axis=0)).to(
                self.device, dtype=torch.float32, non_blocking=True
            )
            res = self._get_resampler(first_sr)(batch)
            if res.shape[1] > target:
                res = res[:, :target]
            elif res.shape[1] < target:
                res = F.pad(res, (0, target - res.shape[1]))
            return [res[i] for i in range(res.shape[0])]

        out = []
        for audio, sr in raw_items:
            tensor = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32)).to(
                self.device, non_blocking=True
            )
            if sr != 16000:
                target = int(round(tensor.shape[0] * 16000 / sr))
                res = self._get_resampler(sr)(tensor.unsqueeze(0)).squeeze(0)
                if res.shape[0] > target:
                    res = res[:target]
                elif res.shape[0] < target:
                    res = F.pad(res, (0, target - res.shape[0]))
                tensor = res
            out.append(tensor)
        return out


def _read_raw_audio(source: str):
    """Read raw mono float32 audio and its native sample rate without resampling."""
    if is_noise_source(source):
        return noise_audio(source), 16000
    audio, sr = read_audio_sf(source, dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1, dtype=np.float32)
    return np.ascontiguousarray(audio.reshape(-1), dtype=np.float32), int(sr)


def _is_cpu_onnx_f0(f0_method: str, devices: list[str]) -> bool:
    """True when ``f0_method`` runs on CPU ONNX Runtime (e.g. SwiftF0 without CUDA EP,
    or HSPE when running on CPU-only devices)."""
    if f0_method == "hspe":
        return devices == ["cpu"]
    if f0_method not in _CPU_ONNX_METHODS:
        return False
    if devices == ["cpu"]:
        return True
    try:
        import onnxruntime as ort

        return "CUDAExecutionProvider" not in ort.get_available_providers()
    except Exception:
        return True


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
        return coarse_f0(f0)

    def process_batch(self, batched_model, group, audio=None, submit_save=None):
        """``process_file`` for several clips in one GPU pass (equal or variable length).

        Falls back to the single path for the whole group on any failure: a
        batch is all-or-nothing on the GPU, and one unreadable file must not
        cost the other fifteen.
        """
        try:
            if audio is None:
                audio = [load_audio_16k(info[0]) for info in group]
            if self.f0_method == "hspe":
                contours = batched_model.infer_from_audio_batch(
                    audio, f0_min=self.f0_min, f0_max=2000.0, threshold=0.5
                )
            elif hasattr(batched_model, "infer_from_audio_varlen_batch"):
                contours = batched_model.infer_from_audio_varlen_batch(audio, thred=0.03)
            else:
                contours = batched_model.infer_from_audio_batch(audio, thred=0.03)
            if self.f0_method == "rmvpe" and getattr(self.model, "high_register", {}).get("enabled"):
                contours = [
                    self.model._fix_high_register(
                        a.detach().cpu().numpy() if torch.is_tensor(a) else a,
                        c,
                        0.03,
                    )
                    for a, c in zip(audio, contours)
                ]
        except Exception as error:
            print_error(
                f"Batch of {len(group)} failed on {self.device} ({error}); "
                f"retrying one at a time.",
                tag="[EXTRACT]",
            )
            for info in group:
                self.process_file(info, submit_save=submit_save)
            return

        for info, contour in zip(group, contours):
            _, _, opt_path_full, _ = info
            feature_pit = np.asarray(contour, dtype=np.float32)
            if submit_save is not None:
                submit_save(opt_path_full, feature_pit)
            else:
                np.save(opt_path_full, feature_pit, allow_pickle=False)

    def process_file(self, file_info, audio=None, submit_save=None):
        inp_path, _, opt_path_full, _ = file_info
        if os.path.exists(opt_path_full):
            return

        try:
            np_arr = load_audio_16k(inp_path) if audio is None else audio
            if torch.is_tensor(np_arr):
                np_arr = np_arr.detach().cpu().numpy()
            feature_pit = np.asarray(self.compute_f0(np_arr), dtype=np.float32)
            if submit_save is not None:
                submit_save(opt_path_full, feature_pit)
            else:
                np.save(opt_path_full, feature_pit, allow_pickle=False)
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


#: Threads reading clip headers; kept modest (4) to avoid random-seek thrashing
#: on HDDs and DRAM-less SSDs.
SCAN_THREADS = 4


def _clip_length(source):
    """``source``'s length at 16 kHz, from its header; -1 when unreadable."""
    if is_noise_source(source):
        # Synthesised, and every mute clip is the same length.
        return NOISE_SAMPLES
    try:
        frames, sr = audio_info(source)
    except Exception:
        return -1
    # The length after resampling, the same way ``load_audio_16k`` derives it:
    # bucketing on the source frame count would put a clip at the project rate
    # in the same batch as a mute whose count is already at 16 kHz.
    return int(round(frames * 16000 / sr))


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


def _chunk_pending(files, done, batch_size=BATCH_SIZE):
    """Chunk ``files`` directly in existing order without reading audio headers."""
    for start in range(0, len(files), batch_size):
        chunk = files[start : start + batch_size]
        yield [info for info in chunk if not done(info)], len(chunk)


def _varlen_groups(files, lengths, done, batch_size=BATCH_SIZE):
    """``(group, size)`` batches supporting variable-length clips cleanly.

    Exact-length buckets of size >= ``batch_size`` are emitted directly with
    zero padding.  Remaining clips (e.g. ``Smart Automatic`` or ``Skip``
    variable-length slices) are sorted by 16 kHz length descending and chunked
    into tight near-equal-length batches so GPU utilization stays high with
    minimal padding waste.  Unreadable clips (``length <= 0``) stay isolated
    in size-1 groups so a corrupt file never forces a healthy batch to retry.
    """
    lengths = lengths or {}
    exact_buckets = {}
    unreadable = []
    for file_info in files:
        source = file_info[0]
        frames = lengths.get(source)
        if frames is None:
            frames = _clip_length(source)
        if frames <= 0:
            unreadable.append(file_info)
        else:
            exact_buckets.setdefault(frames, []).append(file_info)

    ragged = []
    for frames, bucket in sorted(exact_buckets.items(), key=lambda kv: len(kv[1]), reverse=True):
        full_count = (len(bucket) // batch_size) * batch_size
        for start in range(0, full_count, batch_size):
            chunk = bucket[start : start + batch_size]
            yield [info for info in chunk if not done(info)], len(chunk)
        for info_item in bucket[full_count:]:
            ragged.append((frames, info_item))

    if ragged:
        ragged.sort(key=lambda pair: pair[0], reverse=True)
        ragged_infos = [pair[1] for pair in ragged]
        for start in range(0, len(ragged_infos), batch_size):
            chunk = ragged_infos[start : start + batch_size]
            yield [info for info in chunk if not done(info)], len(chunk)

    for bad in unreadable:
        yield ([] if done(bad) else [bad]), 1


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


def _prefetched_raw(groups, workers, resample_on_cpu: bool, queue_mult: int = 2):
    """Prefetch decoded audio for ``groups``.

    When ``resample_on_cpu`` is False (CUDA path), worker threads read raw
    mono float32 audio via ``soundfile`` without running CPU ``soxr`` so the
    GPU resamples the whole batch in ~1 ms.  When True (CPU path), worker
    threads run ``_clip_audio`` (CPU ``soxr_vhq``) as before.
    """

    def load(group):
        if not group:
            return None
        if resample_on_cpu:
            return [(_clip_audio(info[0]), 16000) for info in group]
        return [_read_raw_audio(info[0]) for info in group]

    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        queue = deque()
        groups = iter(groups)

        def submit():
            item = next(groups, None)
            if item is not None:
                queue.append((*item, pool.submit(load, item[0])))

        for _ in range(workers * max(2, int(queue_mult))):
            submit()
        while queue:
            group, size, future = queue.popleft()
            submit()
            try:
                audio = future.result()
            except Exception:
                audio = None
            yield group, size, audio


def _save_f0_npy(path: str, array: np.ndarray) -> None:
    np.save(path, array, allow_pickle=False)


def process_files(
    files, f0_method, device, threads, lengths=None,
    device_num=0, f0_shard_dir=None, skip_exists=False,
):
    if device == "cpu":
        torch.set_num_threads(max(1, threads))
    fe = FeatureInput(f0_method=f0_method, device=device)
    # Only RMVPE has a batched path; the others keep the one-at-a-time loop.
    batched = getattr(fe.model, "model", None)
    batched = batched if hasattr(batched, "infer_from_audio_batch") else None
    resampler = _GPUResampler(device)
    use_gpu_resample = resampler.enabled and batched is not None

    is_done = (lambda _info: False) if skip_exists else (lambda info: os.path.exists(info[2]))
    if lengths is None:
        groups = _chunk_pending(files, is_done, batch_size=BATCH_SIZE)
    elif batched is not None:
        groups = _varlen_groups(files, lengths, is_done, batch_size=BATCH_SIZE)
    else:
        groups = _pending_groups(files, lengths, is_done)
    write_queue = deque()
    f0_shard_queue = deque()
    f0_shard_writer = (
        F0ShardWriter(f0_shard_dir, worker_id=device_num) if f0_shard_dir else None
    )
    f0_shard_dir_abs = f0_shard_writer.f0_dir if f0_shard_writer is not None else ""
    f0_shard_pool = (
        concurrent.futures.ThreadPoolExecutor(max_workers=1)
        if f0_shard_writer is not None
        else None
    )

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=_WRITER_WORKERS) as writer, progress_task(
            len(files), f"F0 {device}", leave=True
        ) as (progress, task_id):
            def submit_f0(path, arr):
                if (
                    f0_shard_writer is not None
                    and os.path.abspath(os.path.dirname(path)) == f0_shard_dir_abs
                ):
                    f0_shard_queue.append(
                        f0_shard_pool.submit(f0_shard_writer.write, os.path.basename(path), arr)
                    )
                    _drain_writes(f0_shard_queue, _WRITE_QUEUE_MAX)
                else:
                    write_queue.append(writer.submit(_save_f0_npy, path, arr))
                    _drain_writes(write_queue, _WRITE_QUEUE_MAX)

            prefetch_workers = min(_MAX_PREFETCH_WORKERS, max(2, threads))
            if use_gpu_resample:
                for group, size, raw_items in _prefetched_raw(groups, prefetch_workers, resample_on_cpu=False):
                    if not group:
                        progress.advance(task_id, size)
                        continue
                    if raw_items is None:
                        for info_item in group:
                            fe.process_file(info_item, submit_save=submit_f0)
                    else:
                        gpu_wavs = resampler.to_16k_tensors(raw_items)
                        if len(group) == 1:
                            fe.process_file(group[0], gpu_wavs[0], submit_save=submit_f0)
                        else:
                            fe.process_batch(batched, group, gpu_wavs, submit_save=submit_f0)
                    progress.advance(task_id, size)
            else:
                for group, size, audio in _prefetched(groups, prefetch_workers):
                    if batched is None or len(group) == 1 or audio is None:
                        for index, info_item in enumerate(group):
                            fe.process_file(
                                info_item,
                                None if audio is None else audio[index],
                                submit_save=submit_f0,
                            )
                    else:
                        fe.process_batch(batched, group, audio, submit_save=submit_f0)
                    progress.advance(task_id, size)

            _drain_writes(write_queue, 0)
            _drain_writes(f0_shard_queue, 0)
    finally:
        if f0_shard_pool is not None:
            f0_shard_pool.shutdown(wait=True)
        if f0_shard_writer is not None:
            f0_shard_writer.close()


def _lengths_for(files, lengths):
    """The part of ``lengths`` one worker needs, so each pickles only its own."""
    if not lengths:
        return None
    return {info[0]: lengths[info[0]] for info in files if info[0] in lengths}


def run_pitch_extraction(
    files, devices, f0_method, threads, lengths=None,
    exp_dir=None, shard_features=False, skip_exists=False,
):
    if f0_method in ("swiftf0", "hybrid"):
        from rvc.lib.predictors.swiftf0 import ensure_swiftf0_model

        ensure_swiftf0_model(os.path.join("rvc", "models", "predictors", "swift.onnx"))
    elif f0_method == "hspe":
        from rvc.lib.predictors.hspe import ensure_hspe_model

        ensure_hspe_model(os.path.join("rvc", "models", "predictors", "hspe_offline.onnx"))

    # CPU-only ONNX predictors (HSPE / SwiftF0 without CUDA EP) run on CPU with
    # 2 threads per session, so spawning only len(devices)==1 process leaves most
    # CPU cores idle.  Scale across up to 6 CPU worker processes instead.
    if _is_cpu_onnx_f0(f0_method, devices):
        n_workers = min(max(len(devices), min(6, max(1, threads // 2))), max(1, len(files)))
        worker_devices = ["cpu"] * n_workers
        worker_threads = max(1, threads // n_workers)
        devices_desc = f"{n_workers} CPU workers"
    else:
        n_workers = len(devices)
        worker_devices = list(devices)
        worker_threads = max(1, threads // n_workers)
        devices_desc = ", ".join(devices)

    f0_shard_dir = os.path.join(exp_dir, "f0_voiced") if (exp_dir and shard_features) else None
    mode_tag = f"{f0_method}, sharded" if f0_shard_dir else f0_method
    info(
        f"Pitch extraction: {mode_tag}, {threads} threads on {devices_desc}.",
        tag="[EXTRACT]",
    )
    start_time = time.time()

    try:
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as executor:
            tasks = [
                executor.submit(
                    process_files,
                    files[i :: n_workers],
                    f0_method,
                    worker_devices[i],
                    worker_threads,
                    _lengths_for(files[i :: n_workers], lengths),
                    i,
                    f0_shard_dir,
                    skip_exists,
                )
                for i in range(n_workers)
            ]
            for task in concurrent.futures.as_completed(tasks):
                task.result()
    finally:
        if f0_shard_dir:
            consolidate_f0_shards(f0_shard_dir)

    success(
        f"Pitch extraction finished in {time.time() - start_time:.2f}s.",
        tag="[EXTRACT]",
    )


from rvc.lib.feature_io import (
    INT8_CALIBRATION_CLIPS,
    ExtractedShardWriter,
    F0ShardWriter,
    coarse_f0,
    compute_channel_scale,
    consolidate_f0_shards,
    consolidate_feature_shards,
    list_f0_files,
    list_feature_stems,
    save_channel_scale,
    save_feature_npy,
    scale_path_for_exp,
)


#: fp16 puts a quantisation floor under the retrieval index vectors built from
#: these features while inference queries with float32 ones; fp32 doubles the
#: feature cache (~550MB -> ~1.1GB for 2h) but is the better default; int8
#: applies per-channel symmetric quantization (halving fp16 again with ~0.99995
#: cosine similarity) and stores a shared 3 KB ``feature_scale.npy``.
FEATURE_PRECISIONS = {"fp32": np.float32, "fp16": np.float16, "int8": np.int8}


def _calibrate_int8_scale(files, embedder_model: str, device: str, n_threads: int) -> np.ndarray:
    """Measure per-channel max absolute value across up to ``INT8_CALIBRATION_CLIPS``
    clips so all workers share one consistent per-channel int8 scale."""
    real = [f for f in files if not is_noise_source(f[0])] or list(files)
    step = max(1, len(real) // INT8_CALIBRATION_CLIPS)
    sample = real[::step][:INT8_CALIBRATION_CLIPS]
    model, do_normalize = load_embedder_model(embedder_model)
    model = model.to(device).float().eval()
    if device == "cpu":
        torch.set_num_threads(max(1, n_threads))
    use_amp = str(device).startswith("cuda")
    resampler = _GPUResampler(device)
    batch_sz = _BATCH_SIZE_TTA2X if getattr(model, "tta2x", False) else BATCH_SIZE
    ch_max = None
    with torch.inference_mode():
        for start in range(0, len(sample), batch_sz):
            chunk = sample[start : start + batch_sz]
            if resampler.enabled:
                raw_items = [_read_raw_audio(info_item[0]) for info_item in chunk]
                wav_tensors = resampler.to_16k_tensors(raw_items)
            else:
                wav_tensors = [
                    torch.from_numpy(_clip_audio(info_item[0])).to(device).float()
                    for info_item in chunk
                ]
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                results = extract_features_varlen(
                    model, wav_tensors, "v2", do_normalize=do_normalize
                )
            for result in results:
                arr = result.float().cpu().numpy()
                if not np.isfinite(arr).all():
                    continue
                cur = np.abs(arr).max(axis=0)
                ch_max = cur if ch_max is None else np.maximum(ch_max, cur)
    if ch_max is None:
        raise RuntimeError("Could not calibrate int8 feature scale: no finite embeddings produced.")
    return compute_channel_scale(ch_max)


def _resolve_int8_scale(files, embedder_model: str, device: str, threads: int, exp_dir: str | None):
    scale_file = scale_path_for_exp(exp_dir) if exp_dir else None
    expected_dim = embedder_feature_dim(embedder_model)
    if scale_file and os.path.isfile(scale_file):
        scale = np.load(scale_file, allow_pickle=False).astype(np.float32)
        extracted_dir = os.path.join(exp_dir, "extracted") if exp_dir else ""
        has_extracted = bool(extracted_dir and list_feature_stems(extracted_dir))
        if scale.ndim == 1 and scale.shape[0] == expected_dim and has_extracted:
            info(f"Reusing existing per-channel int8 scale from {scale_file}.", tag="[EXTRACT]")
            return scale
        reason = (
            f"dimension mismatch ({scale.shape} vs expected ({expected_dim},))"
            if scale.ndim != 1 or scale.shape[0] != expected_dim
            else "extracted/ is empty (fresh extraction)"
        )
        info(
            f"Ignoring stale int8 scale {scale_file} ({reason}); recalibrating for '{embedder_model}'.",
            tag="[EXTRACT]",
        )
    info(
        f"Calibrating per-channel int8 scale on up to {INT8_CALIBRATION_CLIPS} clips on {device}.",
        tag="[EXTRACT]",
    )
    scale = _calibrate_int8_scale(files, embedder_model, device, threads)
    if exp_dir:
        save_channel_scale(exp_dir, scale)
    return scale


def _clip_audio(source):
    """A work item's 16 kHz audio: a file to read, or a mute's noise to make.

    The mute clips' embedder input is deterministic in their spec, so it is
    synthesised here instead of being written to disk and read back.
    """
    return noise_audio(source) if is_noise_source(source) else load_audio_16k(source)


def process_file_embedding(
    files, embedder_model, device_num, device, n_threads,
    feature_precision="fp32", lengths=None, int8_scale=None,
    shard_dir=None, skip_exists=False,
):
    model, do_normalize = load_embedder_model(embedder_model)
    model = model.to(device).float()
    model.eval()
    if device == "cpu":
        torch.set_num_threads(max(1, n_threads))
    use_amp = str(device).startswith("cuda")
    resampler = _GPUResampler(device)
    is_kotovec = getattr(model, "is_kotovec", False)
    if is_kotovec:
        batch_sz = _BATCH_SIZE_KOTOVEC if str(device).startswith("cuda") else BATCH_SIZE
    elif getattr(model, "tta2x", False):
        batch_sz = _BATCH_SIZE_TTA2X
    else:
        batch_sz = BATCH_SIZE
    write_limit = _WRITE_QUEUE_MAX_KOTOVEC if is_kotovec else _WRITE_QUEUE_MAX
    queue_mult = 4 if is_kotovec else 2
    write_queue = deque()
    shard_queue = deque()
    use_shards = bool(shard_dir)
    shard_writer = (
        ExtractedShardWriter(
            shard_dir,
            worker_id=device_num,
            precision=feature_precision,
            scale=int8_scale,
        )
        if use_shards
        else None
    )
    shard_dir_abs = shard_writer.feature_dir if shard_writer is not None else ""
    shard_pool = (
        concurrent.futures.ThreadPoolExecutor(max_workers=1)
        if shard_writer is not None
        else None
    )

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=_WRITER_WORKERS) as writer, progress_task(
            len(files),
            f"Features {device}",
            leave=True,
        ) as (progress, task_id):
            def save(file_info, feats_out):
                source, _, _, out_file_path = file_info
                if np.isfinite(feats_out).all():
                    if (
                        shard_writer is not None
                        and os.path.abspath(os.path.dirname(out_file_path)) == shard_dir_abs
                    ):
                        stem = os.path.splitext(os.path.basename(out_file_path))[0]
                        shard_queue.append(shard_pool.submit(shard_writer.write, stem, feats_out))
                        _drain_writes(shard_queue, write_limit)
                    else:
                        write_queue.append(
                            writer.submit(
                                save_feature_npy,
                                out_file_path,
                                feats_out,
                                feature_precision,
                                int8_scale,
                            )
                        )
                        _drain_writes(write_queue, write_limit)
                else:
                    warning(f"{source} produced NaN values; skipping.", tag="[EXTRACT]")

            def worker(file_info, wav_tensor=None):
                source, _, _, out_file_path = file_info
                if not skip_exists and os.path.exists(out_file_path):
                    return
                try:
                    if wav_tensor is None:
                        if resampler.enabled:
                            wav_tensor = resampler.to_16k_tensors([_read_raw_audio(source)])[0]
                        else:
                            wav_tensor = torch.from_numpy(_clip_audio(source)).to(device).float()
                    feats = wav_tensor.view(1, -1)
                    with torch.autocast(
                        device_type="cuda",
                        dtype=torch.float16,
                        enabled=use_amp,
                    ):
                        result = extract_features(model, feats, "v2", do_normalize=do_normalize)
                    save(file_info, result.squeeze(0).float().cpu().numpy())
                except Exception as error:
                    print_error(
                        f"Could not extract features for {source} on {device}: {error}",
                        tag="[EXTRACT]",
                    )

            def batch_worker(group, wav_tensors):
                """One batched forward pass for equal- or variable-length clips.

                Same all-or-nothing fallback as the pitch stage: on any failure the
                group is redone one clip at a time, so a single bad file costs its
                neighbours a retry rather than their features.
                """
                try:
                    with torch.autocast(
                        device_type="cuda",
                        dtype=torch.float16,
                        enabled=use_amp,
                    ):
                        results = extract_features_varlen(
                            model, wav_tensors, "v2", do_normalize=do_normalize
                        )
                    outs = [r.float().cpu().numpy() for r in results]
                except Exception as error:
                    print_error(
                        f"Batch of {len(group)} failed on {device} ({error}); "
                        f"retrying one at a time.",
                        tag="[EXTRACT]",
                    )
                    for info_item in group:
                        worker(info_item)
                    return
                for info_item, feats_out in zip(group, outs):
                    save(info_item, feats_out)

            is_done = (lambda _item: False) if skip_exists else (lambda info_item: os.path.exists(info_item[3]))
            groups = (
                _chunk_pending(files, is_done, batch_size=batch_sz)
                if lengths is None
                else _varlen_groups(files, lengths, is_done, batch_size=batch_sz)
            )
            with torch.inference_mode():
                for group, size, raw_items in _prefetched_raw(
                    groups,
                    min(_MAX_PREFETCH_WORKERS, max(2, n_threads)),
                    resample_on_cpu=not resampler.enabled,
                    queue_mult=queue_mult,
                ):
                    if not group:
                        progress.advance(task_id, size)
                        continue
                    if raw_items is None:
                        for info_item in group:
                            worker(info_item)
                    else:
                        wav_tensors = (
                            resampler.to_16k_tensors(raw_items)
                            if resampler.enabled
                            else [torch.from_numpy(a).to(device).float() for a, _ in raw_items]
                        )
                        if len(group) == 1:
                            worker(group[0], wav_tensors[0])
                        else:
                            batch_worker(group, wav_tensors)
                    progress.advance(task_id, size)

            _drain_writes(write_queue, 0)
            _drain_writes(shard_queue, 0)
    finally:
        if shard_pool is not None:
            shard_pool.shutdown(wait=True)
        if shard_writer is not None:
            shard_writer.close()


def run_embedding_extraction(
    files, devices, embedder_model, threads,
    feature_precision="fp32", lengths=None, exp_dir=None, int8_scale=None,
    skip_exists=False, shard_features=False,
):
    if feature_precision == "int8" and int8_scale is None:
        int8_scale = _resolve_int8_scale(files, embedder_model, devices[0], threads, exp_dir)

    shard_dir = os.path.join(exp_dir, "extracted") if (exp_dir and shard_features) else None
    devices_str = ", ".join(devices)
    mode_tag = f"{feature_precision}, sharded" if shard_dir else feature_precision
    info(
        f"Embedding extraction ({mode_tag}): {threads} threads on {devices_str}.",
        tag="[EXTRACT]",
    )
    start_time = time.time()
    try:
        with concurrent.futures.ProcessPoolExecutor(max_workers=len(devices)) as executor:
            tasks = [
                executor.submit(
                    process_file_embedding,
                    files[i :: len(devices)],
                    embedder_model,
                    i,
                    devices[i],
                    max(1, threads // len(devices)),
                    feature_precision,
                    _lengths_for(files[i :: len(devices)], lengths),
                    int8_scale,
                    shard_dir,
                    skip_exists,
                )
                for i in range(len(devices))
            ]
            for task in concurrent.futures.as_completed(tasks):
                task.result()
    finally:
        if shard_dir:
            consolidate_feature_shards(shard_dir)

    success(
        f"Embedding extraction finished in {time.time() - start_time:.2f}s.",
        tag="[EXTRACT]",
    )


def process_unified(
    files, f0_method, embedder_model, device, n_threads,
    feature_precision="fp32", lengths=None, int8_scale=None,
    device_num=0, shard_dir=None, skip_exists=False, f0_shard_dir=None,
):
    """Single-pass F0 + Embedding extraction on one device.

    Decodes each audio file once, resamples 48k -> 16k once on GPU, runs both
    pitch and embedding extraction on the same 16 kHz tensors, and writes both
    outputs asynchronously (direct sequential shards when enabled).
    """
    if device == "cpu":
        torch.set_num_threads(max(1, n_threads))
    fe = FeatureInput(f0_method=f0_method, device=device)
    batched_f0 = getattr(fe.model, "model", None)
    batched_f0 = batched_f0 if hasattr(batched_f0, "infer_from_audio_batch") else None

    model, do_normalize = load_embedder_model(embedder_model)
    model = model.to(device).float().eval()
    use_amp = str(device).startswith("cuda")
    resampler = _GPUResampler(device)
    is_kotovec = getattr(model, "is_kotovec", False)
    # In unified extraction the F0 predictor (e.g. HSPE/RMVPE) shares VRAM with
    # the embedder, so keep BATCH_SIZE (16) to stay cleanly under 8 GB on long clips.
    batch_sz = _BATCH_SIZE_TTA2X if getattr(model, "tta2x", False) else BATCH_SIZE
    write_limit = _WRITE_QUEUE_MAX_KOTOVEC if is_kotovec else _WRITE_QUEUE_MAX
    queue_mult = 4 if is_kotovec else 2
    write_queue = deque()
    shard_queue = deque()
    f0_shard_queue = deque()
    use_shards = bool(shard_dir)
    shard_writer = (
        ExtractedShardWriter(
            shard_dir,
            worker_id=device_num,
            precision=feature_precision,
            scale=int8_scale,
        )
        if use_shards
        else None
    )
    shard_dir_abs = shard_writer.feature_dir if shard_writer is not None else ""
    shard_pool = (
        concurrent.futures.ThreadPoolExecutor(max_workers=1)
        if shard_writer is not None
        else None
    )
    f0_shard_writer = (
        F0ShardWriter(f0_shard_dir, worker_id=device_num) if f0_shard_dir else None
    )
    f0_shard_dir_abs = f0_shard_writer.f0_dir if f0_shard_writer is not None else ""
    f0_shard_pool = (
        concurrent.futures.ThreadPoolExecutor(max_workers=1)
        if f0_shard_writer is not None
        else None
    )

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=_WRITER_WORKERS) as writer, progress_task(
            len(files), f"F0 + Features {device}", leave=True
        ) as (progress, task_id):
            def submit_f0(path, arr):
                if (
                    f0_shard_writer is not None
                    and os.path.abspath(os.path.dirname(path)) == f0_shard_dir_abs
                ):
                    f0_shard_queue.append(
                        f0_shard_pool.submit(f0_shard_writer.write, os.path.basename(path), arr)
                    )
                    _drain_writes(f0_shard_queue, write_limit)
                else:
                    write_queue.append(writer.submit(_save_f0_npy, path, arr))
                    _drain_writes(write_queue, write_limit)

            def submit_emb(file_info, feats_out):
                source, _, _, out_file_path = file_info
                if np.isfinite(feats_out).all():
                    if (
                        shard_writer is not None
                        and os.path.abspath(os.path.dirname(out_file_path)) == shard_dir_abs
                    ):
                        stem = os.path.splitext(os.path.basename(out_file_path))[0]
                        shard_queue.append(shard_pool.submit(shard_writer.write, stem, feats_out))
                        _drain_writes(shard_queue, write_limit)
                    else:
                        write_queue.append(
                            writer.submit(
                                save_feature_npy,
                                out_file_path,
                                feats_out,
                                feature_precision,
                                int8_scale,
                            )
                        )
                        _drain_writes(write_queue, write_limit)
                else:
                    warning(f"{source} produced NaN values; skipping.", tag="[EXTRACT]")

            def one_clip(file_info, wav_tensor=None):
                source, _, f0_path, emb_path = file_info
                need_f0 = True if skip_exists else (not os.path.exists(f0_path))
                need_emb = True if skip_exists else (not os.path.exists(emb_path))
                if not need_f0 and not need_emb:
                    return
                try:
                    if wav_tensor is None:
                        if resampler.enabled:
                            wav_tensor = resampler.to_16k_tensors([_read_raw_audio(source)])[0]
                        else:
                            wav_tensor = torch.from_numpy(_clip_audio(source)).to(device).float()
                    if need_f0:
                        fe.process_file(file_info, wav_tensor, submit_save=submit_f0)
                    if need_emb:
                        with torch.autocast(
                            device_type="cuda", dtype=torch.float16, enabled=use_amp
                        ):
                            result = extract_features(
                                model, wav_tensor.view(1, -1), "v2", do_normalize=do_normalize
                            )
                        submit_emb(file_info, result.squeeze(0).float().cpu().numpy())
                except Exception as error:
                    print_error(
                        f"Could not extract {source} on {device}: {error}",
                        tag="[EXTRACT]",
                    )

            done_both = (
                (lambda _item: False)
                if skip_exists
                else (lambda info_item: os.path.exists(info_item[2]) and os.path.exists(info_item[3]))
            )
            groups = (
                _chunk_pending(files, done_both, batch_size=batch_sz)
                if lengths is None
                else _varlen_groups(files, lengths, done_both, batch_size=batch_sz)
            )
            with torch.inference_mode():
                for group, size, raw_items in _prefetched_raw(
                    groups,
                    min(_MAX_PREFETCH_WORKERS, max(2, n_threads)),
                    resample_on_cpu=not resampler.enabled,
                    queue_mult=queue_mult,
                ):
                    if not group:
                        progress.advance(task_id, size)
                        continue
                    if raw_items is None:
                        for info_item in group:
                            one_clip(info_item)
                        progress.advance(task_id, size)
                        continue

                    wav_tensors = (
                        resampler.to_16k_tensors(raw_items)
                        if resampler.enabled
                        else [torch.from_numpy(a).to(device).float() for a, _ in raw_items]
                    )
                    if len(group) == 1:
                        one_clip(group[0], wav_tensors[0])
                    else:
                        # 1. Pitch pass on shared 16 kHz tensors
                        if batched_f0 is not None:
                            fe.process_batch(batched_f0, group, wav_tensors, submit_save=submit_f0)
                        else:
                            for info_item, wt in zip(group, wav_tensors):
                                fe.process_file(info_item, wt, submit_save=submit_f0)

                        # 2. Embedding pass on exact same 16 kHz tensors
                        try:
                            with torch.autocast(
                                device_type="cuda", dtype=torch.float16, enabled=use_amp
                            ):
                                results = extract_features_varlen(
                                    model, wav_tensors, "v2", do_normalize=do_normalize
                                )
                            outs = [r.float().cpu().numpy() for r in results]
                            for info_item, feats_out in zip(group, outs):
                                submit_emb(info_item, feats_out)
                        except Exception as error:
                            print_error(
                                f"Embedding batch of {len(group)} failed on {device} ({error}); "
                                f"retrying one at a time.",
                                tag="[EXTRACT]",
                            )
                            for info_item, wt in zip(group, wav_tensors):
                                one_clip(info_item, wt)

                    progress.advance(task_id, size)

            _drain_writes(write_queue, 0)
            _drain_writes(shard_queue, 0)
            _drain_writes(f0_shard_queue, 0)
    finally:
        if shard_pool is not None:
            shard_pool.shutdown(wait=True)
        if shard_writer is not None:
            shard_writer.close()
        if f0_shard_pool is not None:
            f0_shard_pool.shutdown(wait=True)
        if f0_shard_writer is not None:
            f0_shard_writer.close()


def run_unified_extraction(
    files, devices, f0_method, embedder_model, threads,
    feature_precision="fp32", lengths=None, exp_dir=None, int8_scale=None,
    skip_exists=False, shard_features=False,
):
    if f0_method in ("swiftf0", "hybrid"):
        from rvc.lib.predictors.swiftf0 import ensure_swiftf0_model

        ensure_swiftf0_model(os.path.join("rvc", "models", "predictors", "swift.onnx"))
    elif f0_method == "hspe":
        from rvc.lib.predictors.hspe import ensure_hspe_model

        ensure_hspe_model(os.path.join("rvc", "models", "predictors", "hspe_offline.onnx"))

    if feature_precision == "int8" and int8_scale is None:
        int8_scale = _resolve_int8_scale(files, embedder_model, devices[0], threads, exp_dir)

    shard_dir = os.path.join(exp_dir, "extracted") if (exp_dir and shard_features) else None
    f0_shard_dir = os.path.join(exp_dir, "f0_voiced") if (exp_dir and shard_features) else None
    devices_str = ", ".join(devices)
    mode_tag = f"{feature_precision}, sharded" if shard_dir else feature_precision
    info(
        f"Unified extraction ({f0_method} + {embedder_model}, {mode_tag}): "
        f"{threads} threads on {devices_str}.",
        tag="[EXTRACT]",
    )
    start_time = time.time()
    try:
        with concurrent.futures.ProcessPoolExecutor(max_workers=len(devices)) as executor:
            tasks = [
                executor.submit(
                    process_unified,
                    files[i :: len(devices)],
                    f0_method,
                    embedder_model,
                    devices[i],
                    max(1, threads // len(devices)),
                    feature_precision,
                    _lengths_for(files[i :: len(devices)], lengths),
                    int8_scale,
                    i,
                    shard_dir,
                    skip_exists,
                    f0_shard_dir,
                )
                for i in range(len(devices))
            ]
            for task in concurrent.futures.as_completed(tasks):
                task.result()
    finally:
        if shard_dir:
            consolidate_feature_shards(shard_dir)
        if f0_shard_dir:
            consolidate_f0_shards(f0_shard_dir)

    success(
        f"Unified extraction finished in {time.time() - start_time:.2f}s.",
        tag="[EXTRACT]",
    )
    return int8_scale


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
    shard_features = (
        str(sys.argv[10]).strip().lower() in ("1", "true", "yes", "on")
        if len(sys.argv) > 10
        else False
    )
    if feature_precision not in FEATURE_PRECISIONS:
        warning(
            f"Unknown feature precision {feature_precision!r}; using fp32.",
            tag="[EXTRACT]",
        )
        feature_precision = "fp32"

    # The slices at the project rate.  ``load_audio_16k`` resamples each one as
    # it is read, so no second copy of the dataset has to exist on disk.
    # Coarse ``f0/`` bins are derived on the fly from ``f0_voiced/`` during
    # Classic RVC training, avoiding a redundant set of tiny files on disk.
    wav_path = os.path.join(exp_dir, "sliced_audios")
    f0_voiced_dir = os.path.join(exp_dir, "f0_voiced")
    extracted_dir = os.path.join(exp_dir, "extracted")
    use_embedder = embedder_model != NO_EMBEDDER
    os.makedirs(f0_voiced_dir, exist_ok=True)
    if use_embedder:
        os.makedirs(extracted_dir, exist_ok=True)

    file_path = os.path.join(exp_dir, "model_info.json")
    if os.path.exists(file_path):
        with open(file_path, "r") as f:
            data = json.load(f)
    else:
        data = {}
    prev_embedder = data.get("embedder_model")
    if (
        prev_embedder
        and prev_embedder != NO_EMBEDDER
        and embedder_model != NO_EMBEDDER
        and embedder_family(prev_embedder) != embedder_family(embedder_model)
    ):
        stale_scale = scale_path_for_exp(exp_dir)
        if os.path.isfile(stale_scale):
            os.remove(stale_scale)
            info(
                f"Removed previous int8 scale from '{prev_embedder}' before extracting with '{embedder_model}'.",
                tag="[EXTRACT]",
            )
    data["embedder_model"] = embedder_model
    with open(file_path, "w") as f:
        json.dump(data, f, indent=4)

    # Single scan pass supports both loose audio files and sharded ``sliced_audios/``.
    # For KotoVec, preserve sequential on-disk directory order and sort by size
    # only inside local windows so HDD/DRAM-less SSD reads stay sequential.
    scanned = scan_audio_entries(wav_path)
    if embedder_model == "kotovec":
        scanned = _windowed_size_order(scanned)
    else:
        scanned.sort(key=lambda item: item[2], reverse=True)

    existing_f0 = set(list_f0_files(f0_voiced_dir).values())
    existing_ext = {f"{stem}.npy" for stem in list_feature_stems(extracted_dir)} if use_embedder else set()

    files = []
    file_names = []
    for path, file_name, _ in scanned:
        feature_name = os.path.splitext(file_name)[0] + ".npy"
        f0_name = file_name + ".npy"
        f0_voiced_path = os.path.join(f0_voiced_dir, f0_name)
        file_info = [
            path,
            f0_voiced_path,
            f0_voiced_path,
            os.path.join(extracted_dir, feature_name),
        ]
        files.append(file_info)
        file_names.append((f0_name, feature_name))

    # Features from the removed content perturbation are deleted before the
    # flag, so an interrupted run still redoes them.
    if data.get("content_perturbation"):
        info("Features were extracted from perturbed audio; re-extracting them.", tag="[EXTRACT]")
        for file_info, (_, feature_name) in zip(files, file_names):
            if feature_name in existing_ext:
                os.remove(file_info[3])
        existing_ext.clear()
        del data["content_perturbation"]
        with open(file_path, "w") as f:
            json.dump(data, f, indent=4)

    devices = ["cpu"] if gpus == "-" else [f"cuda:{idx}" for idx in gpus.split("-")]

    # Finished clips are dropped via O(1) directory-set lookup before reading
    # any audio headers, so a resumed extraction starts where it stopped.
    pitch_pending = [
        f for f, (f0_name, _) in zip(files, file_names) if f0_name not in existing_f0
    ]
    embed_pending = [
        f
        for f, (_, feature_name) in zip(files, file_names)
        if use_embedder and feature_name not in existing_ext
    ]
    # All batched GPU paths (RMVPE varlen + extract_features_varlen) support
    # variable-length batches with exact masks, and non-batched predictors
    # process one clip at a time anyway. Since ``files`` is already sorted
    # descending by file size from ``os.scandir``, skip per-file header reads
    # on large corpora (> 2048 pending clips).
    pending_sources = sorted({f[0] for f in pitch_pending + embed_pending})
    lengths = (
        None
        if embedder_model == "kotovec"
        else (scan_lengths(pending_sources) if len(pending_sources) <= 2048 else None)
    )

    int8_scale = None
    # Unified single-pass extraction when both pitch and embeddings are pending
    # on GPU-compatible predictors: decodes & resamples each clip once.
    can_unify = use_embedder and not _is_cpu_onnx_f0(f0_method, devices)
    if can_unify:
        both_pending = [
            f
            for f, (f0_name, feature_name) in zip(files, file_names)
            if f0_name not in existing_f0 and feature_name not in existing_ext
        ]
        pitch_only = [
            f
            for f, (f0_name, feature_name) in zip(files, file_names)
            if f0_name not in existing_f0 and feature_name in existing_ext
        ]
        embed_only = [
            f
            for f, (f0_name, feature_name) in zip(files, file_names)
            if f0_name in existing_f0 and feature_name not in existing_ext
        ]
        if both_pending:
            int8_scale = run_unified_extraction(
                both_pending,
                devices,
                f0_method,
                embedder_model,
                num_processes,
                feature_precision,
                lengths,
                exp_dir=exp_dir,
                skip_exists=True,
                shard_features=shard_features,
            )
        elif not pitch_only and not embed_only:
            info("Pitch and features already extracted for every clip.", tag="[EXTRACT]")

        if pitch_only:
            run_pitch_extraction(
                pitch_only,
                devices,
                f0_method,
                num_processes,
                lengths,
                exp_dir=exp_dir,
                shard_features=shard_features,
                skip_exists=True,
            )
        embed_pending = embed_only
    else:
        if pitch_pending:
            run_pitch_extraction(
                pitch_pending,
                devices,
                f0_method,
                num_processes,
                lengths,
                exp_dir=exp_dir,
                shard_features=shard_features,
                skip_exists=True,
            )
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
            exp_dir=exp_dir,
            int8_scale=int8_scale,
            skip_exists=True,
            shard_features=shard_features,
        )
    else:
        info("Features already extracted for every clip.", tag="[EXTRACT]")

    if vocoder_arch != RECTIFIED_EXTRACTION:
        generate_config(sample_rate, exp_dir, vocoder_arch, embedder_model)
    generate_filelist(exp_dir, sample_rate, include_mutes, embedder_model, vocoder_arch)
