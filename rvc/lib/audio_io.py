"""Reading audio off disk, and nothing else.

Split out of :mod:`rvc.lib.utils` because of what importing that module costs.
It pulls in torch and transformers to serve the embedder helpers
that live alongside these loaders -- 4.6 s on this machine, measured with
``-X importtime`` -- and preprocessing pays it twice over: once in the parent,
and once more in *every* pool worker, because ``multiprocessing`` on Windows
spawns rather than forks and each child re-imports the module it came from.

That fixed cost was most of a preprocessing run and it scaled with the worker
count, which is why raising the thread setting made the stage slower instead of
faster.  Nothing here needs a tensor, so nothing here should import one.

``rvc.lib.utils`` re-exports all three names, so existing callers are
unaffected and either import path keeps working.
"""

from __future__ import annotations

import os

import ffmpeg
import librosa
import numpy as np
import soundfile as sf


#: Feature-extraction rate, and the resampler used to reach it.  ``soxr_vhq``
#: rather than librosa's default ``soxr_hq``, which is a step down.
SAMPLE_RATE_16K = 16000
RES_TYPE_16K = "soxr_vhq"

#: Resampler for the ffmpeg path.  ffmpeg's *default* (swresample) is the worst
#: option available here on both axes at once: measured at 48k -> 32k it is
#: already -0.4 dB at 14 kHz and -2.9 dB at 15 kHz, and it folds energy from
#: above Nyquist back in at only -12 dB.  That shelf is what a dataset
#: preprocessed through this loader sounds like, and the fold lands exactly
#: where the decoder's own alias hunting happens.
#:
#: Naming soxr explicitly fixes both.  ``cutoff`` is the knob ``python-soxr``
#: (and therefore ``librosa``) does not expose at all -- librosa is stuck at an
#: effective 0.95, -3 dB at 15.2 kHz for a 32 kHz project -- while soxr holds
#: alias rejection at ~-180 dB no matter where the cutoff sits.  It buys the
#: passband with filter length instead, which is the trade worth making:
#:
#:   cutoff  flat to    alias      ringing >-60 dB, per side
#:   0.95    15.0 kHz   -180 dB    ~2 ms     (what librosa gives us today)
#:   0.98    15.7 kHz   -183 dB    4.94 ms
#:   0.99    15.85 kHz  -186 dB    4.97 ms
#:   0.995   15.93 kHz  -197 dB    8.03 ms
#:
#: 0.99 dominates 0.98 -- same ringing, more band -- and 0.995 doubles the
#: ringing to buy 80 Hz of a region voices have no energy in.  soxr is
#: linear-phase, so half of that ringing is *pre*-ringing ahead of the
#: transient, which a vocoder discriminator does see; that is the reason not to
#: push further.  ``cutoff=1.0`` is not a stronger setting, soxr clamps it to
#: the same filter as 0.995.
RESAMPLE_FILTER = "aresample=resampler=soxr:precision=28:cutoff=0.99"


def load_audio_16k(file):
    """One clip at 16 kHz, for the pitch and embedder extractors.

    Resampled on demand rather than read from a second copy on disk: the
    ``sliced_audios_16k`` preprocessing used to write held this same signal,
    and deriving it here is what lets a re-extraction run against another f0
    method or embedder without preprocessing the dataset again.
    """
    try:
        audio, sr = sf.read(file, dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = librosa.to_mono(audio.T)
        if sr != SAMPLE_RATE_16K:
            # Length from the rate ratio rather than from the resampler: it is
            # what decides the frame counts the extractors derive.
            target = int(round(len(audio) * SAMPLE_RATE_16K / sr))
            audio = librosa.resample(
                audio, orig_sr=sr, target_sr=SAMPLE_RATE_16K, res_type=RES_TYPE_16K
            )
            if len(audio) != target:
                audio = (
                    audio[:target]
                    if len(audio) > target
                    else np.pad(audio, (0, target - len(audio)))
                )
    except Exception as error:
        raise RuntimeError(f"An error occurred loading the audio: {error}")

    return audio.flatten()


def load_audio(file, sample_rate):
    try:
        file = file.strip(" ").strip('"').strip("\n").strip('"').strip(" ")
        audio, sr = sf.read(file, dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = audio.mean(axis=1, dtype=np.float32)
        if sr != sample_rate:
            audio = librosa.resample(
                audio, orig_sr=sr, target_sr=sample_rate, res_type="soxr_vhq"
            )
    except Exception as error:
        raise RuntimeError(f"An error occurred loading the audio: {error}")

    return audio.reshape(-1)


def load_audio_ffmpeg(
    source: [str, np.ndarray],
    sample_rate: int = 48000,
    source_sr: int = None,
) -> np.ndarray:
    """Load (or resample, for an in-memory chunk) audio via ffmpeg, as float32.

    Resampling goes through :data:`RESAMPLE_FILTER` rather than ffmpeg's
    default, which makes this path strictly better than the librosa one instead
    of strictly worse.  When ``source`` is already at ``sample_rate`` in a
    container ``soundfile`` reads natively (WAV/FLAC/OGG), it decodes directly
    in-process instead of spawning ``ffmpeg`` for a no-op resample.
    """
    if isinstance(source, str):
        source = source.strip(" ").strip('"').strip("\n").strip('"').strip(" ")
        if not os.path.exists(source):
            raise FileNotFoundError(f"The audio file was not found at the provided path: {source}")

        try:
            info = sf.info(source)
        except Exception:
            info = None
        if info is not None and info.samplerate == sample_rate:
            try:
                audio, sr = sf.read(source, dtype="float32", always_2d=False)
                if sr == sample_rate:
                    if audio.ndim > 1:
                        audio = audio.mean(axis=1, dtype=np.float32)
                    return audio.reshape(-1)
            except Exception:
                pass

        try:
            out, err = (
                ffmpeg.input(source, threads=0)
                .output(
                    "-",
                    format="f32le",
                    acodec="pcm_f32le",
                    ac=1,
                    ar=sample_rate,
                    af=RESAMPLE_FILTER,
                )
                .run(cmd=["ffmpeg", "-nostdin"], capture_stdout=True, capture_stderr=True)
            )
        except ffmpeg.Error as e:
            raise RuntimeError(f"Failed to load audio file '{source}':\n{e.stderr.decode()}") from e
        except Exception as e:
            raise RuntimeError(f"An unexpected error occurred while loading audio: {e}") from e
    elif isinstance(source, np.ndarray):
        if source_sr is None:
            raise ValueError("source_sr must be provided when passing a NumPy array.")

        if source.dtype != np.float32:
            source = source.astype(np.float32)

        if source.ndim > 1:
            source = np.mean(source, axis=1)

        try:
            process = (
                ffmpeg
                .input('pipe:0', format='f32le', acodec='pcm_f32le', ar=source_sr, ac=1)
                .output('pipe:1', format='f32le', acodec='pcm_f32le', ar=sample_rate,
                        af=RESAMPLE_FILTER)
                .run_async(pipe_stdin=True, pipe_stdout=True, quiet=True)
            )
            out, err = process.communicate(input=source.tobytes())
        except ffmpeg.Error as e:
            raise RuntimeError(f"Failed to resample audio chunk:\n{e.stderr.decode()}") from e
        except Exception as e:
            raise RuntimeError(f"An unexpected error occurred while processing audio chunk: {e}") from e
    else:
        raise ValueError("Invalid source type. Must be a file path (str) or a NumPy array (np.ndarray).")

    return np.frombuffer(out, np.float32).flatten()
