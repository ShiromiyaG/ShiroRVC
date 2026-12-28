"""Inference engine for so-vits-svc 4.1 (GAN, Shallow Diffusion, Pure Diffusion)."""

from __future__ import annotations

import gc
import os
import pickle
import time
import traceback

import librosa
import numpy as np
import soundfile as sf
import torch
import torchaudio
from scipy import signal

from rvc.configs.config import Config
from rvc.infer.pipeline import AudioProcessor
from rvc.lib.extras.split_audio import merge_audio, process_audio
from rvc.lib.terminal import info, print_error_panel, print_settings_panel, progress_task, success, warning
from rvc.sovits import cluster, utils
from rvc.sovits.common import default_nsf_hifigan_path, guess_config_for, resolve_path
from rvc.sovits.diffusion.unit2mel import load_model_vocoder
from rvc.sovits.encoders import get_f0_predictor, get_speech_encoder
from rvc.sovits.models import SynthesizerTrn
from rvc.sovits.modules.enhancer import Enhancer

TAG = "[SOVITS-INFER]"


def _rvc_highpass(audio: np.ndarray, sr: int) -> np.ndarray:
    """Zero-phase 48 Hz high-pass matching Classic RVC preprocessing & inference."""
    bh, ah = signal.butter(N=5, Wn=48, btype="high", fs=sr)
    min_len = 3 * max(len(bh), len(ah)) + 1
    if len(audio) <= min_len:
        return audio.astype(np.float32, copy=False)
    return signal.filtfilt(bh, ah, audio).astype(np.float32, copy=False)


def _crop_or_pad(chunk: np.ndarray, start: int, length: int) -> np.ndarray:
    end = start + length
    if start < len(chunk) and end <= len(chunk):
        return chunk[start:end]
    out = np.zeros(length, dtype=np.float32)
    if start < len(chunk):
        avail = min(length, len(chunk) - start)
        out[:avail] = chunk[start : start + avail]
    return out


def _find_rvc_split_points(audio: np.ndarray, window: int, t_center: int, t_query: int, t_max: int) -> list[int]:
    """Find quiet split points around every ``t_center`` within ``±t_query`` (Classic RVC algorithm)."""
    if len(audio) + window <= t_max:
        return []
    pad_mode = "reflect" if len(audio) > 1 else "edge"
    audio_pad = np.pad(audio, (window // 2, window // 2), mode=pad_mode)
    cs = np.concatenate(([0.0], np.cumsum(audio_pad, dtype=np.float64)))
    audio_sum = cs[window : window + len(audio)] - cs[: len(audio)]
    opt_ts: list[int] = []
    for t in range(t_center, len(audio), t_center):
        lo = max(0, t - t_query)
        hi = min(len(audio), t + t_query)
        if hi <= lo:
            continue
        seg = np.abs(audio_sum[lo:hi])
        opt_ts.append(lo + int(np.argmin(seg)))
    return opt_ts


def _save_output_audio(audio: np.ndarray, sr: int, output_path: str, export_format: str) -> str:
    fmt = (export_format or "WAV").strip().upper()
    stem, _ext = os.path.splitext(output_path)
    wav_path = stem + ".wav"
    os.makedirs(os.path.dirname(os.path.abspath(wav_path)), exist_ok=True)
    audio = np.asarray(audio, dtype=np.float32)
    peak = float(np.abs(audio).max()) if audio.size else 0.0
    if peak > 1.0:
        audio = audio / peak * 0.99
    if fmt in ("WAV", "FLAC", "OGG"):
        target = f"{stem}.{fmt.lower()}"
        sf.write(target, audio, sr)
        return target
    # MP3 / M4A via ffmpeg (already bundled in ShiroRVC root)
    sf.write(wav_path, audio, sr)
    target = f"{stem}.{fmt.lower()}"
    try:
        import ffmpeg

        (
            ffmpeg.input(wav_path)
            .output(target, loglevel="error")
            .overwrite_output()
            .run()
        )
        return target
    except Exception as err:
        warning(f"Could not convert to {fmt} ({err}); keeping WAV at {wav_path}.", tag=TAG)
        return wav_path


class SoVitsConverter:
    """Cached so-vits-svc 4.1 converter supporting GAN, Shallow Diffusion, and Pure Diffusion."""

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._gan_key = None
        self.net_g = None
        self.hps = None
        self.dtype = torch.float32

        self._diff_key = None
        self.diff_model = None
        self.vocoder = None
        self.diff_args = None

        self._enc_key = None
        self.speech_encoder = None

        self._f0_key = None
        self.f0_predictor = None

        self._enhancer_key = None
        self.enhancer = None

        self._cluster_key = None
        self.cluster_model = None
        self._big_npy = None
        self._big_npy_spk = None

        self._resamplers: dict[tuple[int, int], torchaudio.transforms.Resample] = {}

    def unload(self) -> None:
        self._gan_key = self.net_g = self.hps = None
        self._diff_key = self.diff_model = self.vocoder = self.diff_args = None
        self._enc_key = self.speech_encoder = None
        self._f0_key = self.f0_predictor = None
        self._enhancer_key = self.enhancer = None
        self._cluster_key = self.cluster_model = self._big_npy = self._big_npy_spk = None
        self._resamplers.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _get_resampler(self, src_sr: int, dst_sr: int):
        key = (int(src_sr), int(dst_sr))
        if key not in self._resamplers:
            self._resamplers[key] = torchaudio.transforms.Resample(src_sr, dst_sr).to(self.device)
        return self._resamplers[key]

    def _load_gan(self, model_path: str, config_path: str = ""):
        mpath = resolve_path(model_path)
        if not mpath or not os.path.isfile(mpath):
            raise FileNotFoundError(f"so-vits-svc GAN checkpoint not found: {model_path!r}")
        cpath = resolve_path(config_path) if config_path else resolve_path(guess_config_for(mpath, "gan"))
        key = (os.path.abspath(mpath), os.path.abspath(cpath) if cpath else "")
        if key == self._gan_key and self.net_g is not None:
            return
        ckpt = torch.load(mpath, map_location="cpu", weights_only=False)
        embedded_cfg = ckpt.get("config") if isinstance(ckpt, dict) else None
        if isinstance(embedded_cfg, dict) and embedded_cfg.get("data") and embedded_cfg.get("model"):
            self.hps = utils.InferHParams(**embedded_cfg)
        elif cpath and os.path.isfile(cpath):
            self.hps = utils.get_hparams_from_file(cpath, infer_mode=True)
        else:
            raise FileNotFoundError(
                f"GAN checkpoint {model_path!r} has no embedded config and no config.json was found beside it."
            )
        net_g = SynthesizerTrn(
            self.hps.data.filter_length // 2 + 1,
            self.hps.train.segment_size // self.hps.data.hop_length,
            **self.hps.model,
        )
        saved_state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        state = net_g.state_dict()
        merged = {
            k: saved_state[k] if (k in saved_state and saved_state[k].shape == v.shape) else v
            for k, v in state.items()
        }
        net_g.load_state_dict(merged)
        if "half" in os.path.basename(mpath).lower() and self.device.type == "cuda":
            net_g = net_g.half()
            self.dtype = torch.float16
        else:
            net_g = net_g.float()
            self.dtype = torch.float32
        self.net_g = net_g.eval().to(self.device)
        self._gan_key = key

    def _load_diffusion(self, diff_model_path: str, diff_config_path: str = ""):
        dpath = resolve_path(diff_model_path)
        if not dpath or not os.path.isfile(dpath):
            raise FileNotFoundError(f"so-vits-svc diffusion model not found: {diff_model_path!r}")
        cpath = resolve_path(diff_config_path) if diff_config_path else resolve_path(guess_config_for(dpath, "diffusion"))
        key = (os.path.abspath(dpath), os.path.abspath(cpath) if cpath else "")
        if key == self._diff_key and self.diff_model is not None:
            return
        self.diff_model, self.vocoder, self.diff_args = load_model_vocoder(
            dpath, device=self.device, config_path=(cpath if cpath and os.path.isfile(cpath) else None)
        )
        self._diff_key = key

    def _load_encoder(self, name: str):
        if name == self._enc_key and self.speech_encoder is not None:
            return
        self.speech_encoder = get_speech_encoder(name, device=self.device)
        self._enc_key = name

    def _load_f0(self, method: str, hop_size: int, target_sample: int, threshold: float):
        key = (method, int(hop_size), int(target_sample), float(threshold))
        if key == self._f0_key and self.f0_predictor is not None:
            return
        self.f0_predictor = get_f0_predictor(
            method, hop_length=hop_size, sampling_rate=target_sample, device=self.device, threshold=threshold
        )
        self._f0_key = key

    def _load_enhancer(self, vocoder_ckpt: str = ""):
        ckpt = resolve_path(vocoder_ckpt or default_nsf_hifigan_path())
        key = os.path.abspath(ckpt)
        if key == self._enhancer_key and self.enhancer is not None:
            return
        self.enhancer = Enhancer("nsf-hifigan", ckpt, device=self.device)
        self._enhancer_key = key

    def _load_retrieval(self, path: str, feature_retrieval: bool):
        if not path:
            self._cluster_key = self.cluster_model = None
            return
        resolved = resolve_path(path)
        if not os.path.isfile(resolved):
            raise FileNotFoundError(f"Retrieval/cluster file not found: {path!r}")
        key = (os.path.abspath(resolved), bool(feature_retrieval))
        if key == self._cluster_key and self.cluster_model is not None:
            return
        if feature_retrieval:
            with open(resolved, "rb") as fh:
                self.cluster_model = pickle.load(fh)
        else:
            self.cluster_model = cluster.get_cluster_model(resolved)
        self._big_npy = None
        self._big_npy_spk = None
        self._cluster_key = key

    def _resolve_speaker(self, speaker, spk2id) -> tuple[str, int]:
        mapping = dict(spk2id.items()) if hasattr(spk2id, "items") else dict(spk2id)
        if not mapping:
            return "0", 0
        if speaker in mapping:
            return str(speaker), int(mapping[speaker])
        if isinstance(speaker, int) or (isinstance(speaker, str) and speaker.isdigit()):
            idx = int(speaker)
            for name, sid in mapping.items():
                if int(sid) == idx:
                    return str(name), idx
            if 0 <= idx < len(mapping):
                return str(idx), idx
        # Fallback to first speaker when empty
        if not speaker:
            first_name, first_id = next(iter(mapping.items()))
            return str(first_name), int(first_id)
        raise ValueError(f"Speaker {speaker!r} not in model speakers: {list(mapping.keys())}")

    @torch.no_grad()
    def _infer_chunk(
        self,
        wav: np.ndarray,
        sr: int,
        speaker_name: str,
        speaker_id: int,
        target_sample: int,
        hop_size: int,
        unit_interpolate_mode: str,
        vol_embedding: bool,
        tran: int,
        auto_predict_f0: bool,
        noice_scale: float,
        f0_method: str,
        cr_threshold: float,
        cluster_infer_ratio: float,
        feature_retrieval: bool,
        shallow_diffusion: bool,
        only_diffusion: bool,
        k_step: int,
        second_encoding: bool,
        diff_method: str,
        diff_speedup: int,
        nsf_hifigan_enhance: bool,
        enhancer_adaptive_key: int,
        loudness_envelope_adjustment: float,
    ) -> np.ndarray:
        if sr != target_sample:
            wav_t = torch.from_numpy(wav).float().to(self.device).unsqueeze(0)
            wav_res = self._get_resampler(sr, target_sample)(wav_t)[0].cpu().numpy()
        else:
            wav_res = np.asarray(wav, dtype=np.float32)

        self._load_f0(f0_method, hop_size, target_sample, cr_threshold)
        f0_np, uv_np = self.f0_predictor.compute_f0_uv(wav_res)
        if len(f0_np) == 0:
            return np.zeros(len(wav_res), dtype=np.float32)

        f0 = torch.from_numpy(f0_np).float().to(self.device) * (2.0 ** (tran / 12.0))
        uv = torch.from_numpy(uv_np).float().to(self.device)
        f0 = f0.unsqueeze(0)
        uv = uv.unsqueeze(0)

        wav_dev = torch.from_numpy(wav_res).float().to(self.device)
        wav16k = self._get_resampler(target_sample, 16000)(wav_dev.unsqueeze(0))[0]
        c = self.speech_encoder.encoder(wav16k)
        c = utils.repeat_expand_2d(c.squeeze(0), f0.shape[1], unit_interpolate_mode)

        if cluster_infer_ratio > 0 and self.cluster_model is not None:
            if feature_retrieval:
                feature_index = self.cluster_model[speaker_id]
                feat_np = np.ascontiguousarray(c.transpose(0, 1).cpu().numpy(), dtype=np.float32)
                if self._big_npy is None or self._big_npy_spk != speaker_id:
                    self._big_npy = feature_index.reconstruct_n(0, feature_index.ntotal)
                    self._big_npy_spk = speaker_id
                score, ix = feature_index.search(feat_np, k=8)
                weight = np.square(1.0 / np.maximum(score, 1e-6))
                weight /= weight.sum(axis=1, keepdims=True)
                npy = np.sum(self._big_npy[ix] * np.expand_dims(weight, axis=2), axis=1)
                c = torch.from_numpy(cluster_infer_ratio * npy + (1.0 - cluster_infer_ratio) * feat_np).float().to(self.device).transpose(0, 1)
            else:
                cluster_c = cluster.get_cluster_center_result(self.cluster_model, c.cpu().numpy().T, speaker_name).T
                cluster_c = torch.from_numpy(cluster_c).float().to(self.device)
                c = cluster_infer_ratio * cluster_c + (1.0 - cluster_infer_ratio) * c

        c = c.unsqueeze(0)
        sid = torch.LongTensor([speaker_id]).to(self.device).unsqueeze(0)
        vol_extractor = utils.Volume_Extractor(hop_size)
        vol = None

        if not only_diffusion:
            c_g = c.to(self.dtype)
            f0_g = f0.to(self.dtype)
            uv_g = uv.to(self.dtype)
            if vol_embedding:
                vol = vol_extractor.extract(wav_dev.unsqueeze(0)).unsqueeze(0).to(self.device)
            audio, f0_out = self.net_g.infer(
                c_g, f0=f0_g, g=sid, uv=uv_g, predict_f0=auto_predict_f0, noice_scale=noice_scale, vol=vol
            )
            audio = audio[0, 0].float()
            f0 = f0_out.float()
            audio_mel = self.vocoder.extract(audio.unsqueeze(0), target_sample) if shallow_diffusion else None
        else:
            audio = wav_dev
            audio_mel = None

        if only_diffusion or shallow_diffusion:
            if vol is None:
                vol_diff = vol_extractor.extract(audio.unsqueeze(0)).unsqueeze(0).unsqueeze(-1).to(self.device)
            else:
                vol_diff = vol.unsqueeze(-1).float()
            c_diff = c.float()
            if shallow_diffusion and second_encoding:
                audio16k = self._get_resampler(target_sample, 16000)(audio.unsqueeze(0))[0]
                c_diff = self.speech_encoder.encoder(audio16k)
                c_diff = utils.repeat_expand_2d(c_diff.squeeze(0), f0.shape[1], unit_interpolate_mode).unsqueeze(0)
            f0_diff = f0.unsqueeze(-1).float()
            c_diff = c_diff.transpose(-1, -2)
            min_len = min(c_diff.shape[1], f0_diff.shape[1], vol_diff.shape[1])
            if audio_mel is not None:
                min_len = min(min_len, audio_mel.shape[1])
                audio_mel = audio_mel[:, :min_len, :]
            c_diff = c_diff[:, :min_len, :]
            f0_diff = f0_diff[:, :min_len, :]
            vol_diff = vol_diff[:, :min_len, :]
            k_eff = min(int(k_step), int(self.diff_model.k_step_max)) if shallow_diffusion else int(self.diff_model.timesteps)
            audio_mel = self.diff_model(
                c_diff,
                f0_diff,
                vol_diff,
                spk_id=sid,
                gt_spec=audio_mel,
                infer=True,
                infer_speedup=int(diff_speedup),
                method=diff_method,
                k_step=k_eff,
                use_tqdm=False,
            )
            audio = self.vocoder.infer(audio_mel, f0_diff).squeeze()

        if nsf_hifigan_enhance and not shallow_diffusion and not only_diffusion:
            self._load_enhancer()
            audio, _ = self.enhancer.enhance(
                audio.unsqueeze(0),
                target_sample,
                f0.unsqueeze(-1),
                hop_size,
                adaptive_key=int(enhancer_adaptive_key),
            )

        return audio.detach().cpu().numpy().astype(np.float32)

    def _convert_segment(
        self,
        segment: np.ndarray,
        target_sample: int,
        hop_size: int,
        x_pad: int,
        x_query: int,
        x_center: int,
        x_max: int,
        loudness_envelope_adjustment: float,
        silence_gate_db: float | None,
        infer_kwargs: dict,
    ) -> np.ndarray:
        """Convert one segment with Classic RVC sliding-window padding and silence gate."""
        if len(segment) == 0:
            return np.zeros(0, dtype=np.float32)

        segment_hp = _rvc_highpass(segment, target_sample)
        t_pad = target_sample * int(x_pad)
        t_pad2 = t_pad * 2
        t_query = target_sample * int(x_query)
        t_center = target_sample * int(x_center)
        t_max = target_sample * int(x_max)

        opt_ts = _find_rvc_split_points(segment_hp, hop_size, t_center, t_query, t_max)
        pad_mode = "reflect" if len(segment_hp) > 1 else "edge"
        audio_pad = np.pad(segment_hp, (t_pad, t_pad), mode=pad_mode)

        s = 0
        parts: list[np.ndarray] = []
        for t in opt_ts:
            t = (t // hop_size) * hop_size
            if t <= s:
                continue
            win = audio_pad[s : t + t_pad2]
            out_win = self._infer_chunk(win, target_sample, **infer_kwargs)
            parts.append(_crop_or_pad(out_win, t_pad, t - s))
            s = t

        tail_len = len(segment_hp) - s
        if tail_len > 0:
            win = audio_pad[s:]
            out_win = self._infer_chunk(win, target_sample, **infer_kwargs)
            parts.append(_crop_or_pad(out_win, t_pad, tail_len))

        audio_opt = np.concatenate(parts).astype(np.float32, copy=False) if parts else np.zeros(len(segment_hp), dtype=np.float32)

        if float(loudness_envelope_adjustment) != 1.0:
            audio_opt = utils.change_rms(
                segment_hp, target_sample, audio_opt, target_sample, float(loudness_envelope_adjustment)
            )
            if isinstance(audio_opt, torch.Tensor):
                audio_opt = audio_opt.detach().cpu().numpy().astype(np.float32)

        gate_thresh = None if silence_gate_db is None or float(silence_gate_db) <= -120.0 else float(silence_gate_db)
        if gate_thresh is not None:
            audio_opt = AudioProcessor.gate_to_source(
                segment_hp, target_sample, audio_opt, target_sample, gate_thresh
            ).astype(np.float32, copy=False)

        return audio_opt

    def convert(
        self,
        input_path: str,
        output_path: str,
        model_path: str = "",
        config_path: str = "",
        speaker: str = "",
        pitch: int = 0,
        f0_method: str = "rmvpe",
        speech_encoder: str = "",
        mode: str = "gan",
        diffusion_model_path: str = "",
        diffusion_config_path: str = "",
        k_step: int = 100,
        diff_method: str = "dpm-solver++",
        diff_speedup: int = 10,
        second_encoding: bool = False,
        auto_predict_f0: bool = False,
        noice_scale: float = 0.4,
        cluster_model_path: str = "",
        cluster_infer_ratio: float = 0.0,
        feature_retrieval: bool = True,
        nsf_hifigan_enhance: bool = False,
        enhancer_adaptive_key: int = 0,
        loudness_envelope_adjustment: float = 1.0,
        split_audio: bool = False,
        silence_gate_db: float = -60.0,
        cr_threshold: float = 0.05,
        export_format: str = "WAV",
        **_legacy_slicing,
    ) -> str | None:
        try:
            started = time.time()
            mode = (mode or "gan").lower()
            only_diffusion = mode == "only_diffusion"
            shallow_diffusion = mode == "shallow_diffusion"

            if not only_diffusion:
                self._load_gan(model_path, config_path)
            if shallow_diffusion or only_diffusion:
                self._load_diffusion(diffusion_model_path, diffusion_config_path)

            if only_diffusion:
                target_sample = int(self.diff_args.data.sampling_rate)
                hop_size = int(self.diff_args.data.block_size)
                spk2id = self.diff_args.spk
                speech_enc_name = str(self.diff_args.data.encoder)
                unit_mode = str(getattr(self.diff_args.data, "unit_interpolate_mode", "nearest") or "nearest")
                vol_embedding = False
            else:
                target_sample = int(self.hps.data.sampling_rate)
                hop_size = int(self.hps.data.hop_length)
                spk2id = self.hps.spk
                speech_enc_name = str(getattr(self.hps.model, "speech_encoder", "vec768l12") or "vec768l12")
                unit_mode = str(getattr(self.hps.data, "unit_interpolate_mode", "nearest") or "nearest")
                vol_embedding = bool(getattr(self.hps.model, "vol_embedding", False))

            override_enc = (speech_encoder or "").strip()
            if override_enc and override_enc.lower() != "auto":
                speech_enc_name = override_enc

            self._load_encoder(speech_enc_name)
            if float(cluster_infer_ratio) > 0 and cluster_model_path:
                self._load_retrieval(cluster_model_path, bool(feature_retrieval))

            speaker_name, speaker_id = self._resolve_speaker(speaker, spk2id)
            gate_desc = "off" if silence_gate_db is None or float(silence_gate_db) <= -120.0 else f"{float(silence_gate_db):g} dBFS"
            print_settings_panel(
                [
                    ("Input", input_path),
                    ("Mode", mode),
                    ("GAN Model", os.path.basename(model_path) if not only_diffusion else "disabled"),
                    ("Diffusion", os.path.basename(diffusion_model_path) if (shallow_diffusion or only_diffusion) else "off"),
                    ("Speaker", f"{speaker_name} (id={speaker_id})"),
                    ("Embedder", speech_enc_name),
                    ("Pitch", f"{int(pitch):+d} st, {f0_method}" + (" (auto F0)" if auto_predict_f0 else "")),
                    ("Diffusion cfg", f"{diff_method}, speedup={diff_speedup}, k_step={k_step}" if (shallow_diffusion or only_diffusion) else "n/a"),
                    ("Retrieval", f"{os.path.basename(cluster_model_path)} ({cluster_infer_ratio:g})" if cluster_infer_ratio > 0 and cluster_model_path else "off"),
                    ("Slicing", f"RVC windowing, split_audio={'on' if split_audio else 'off'}, silence_gate={gate_desc}"),
                    ("Enhancer", f"NSF-HiFiGAN (key={enhancer_adaptive_key})" if (nsf_hifigan_enhance and mode == "gan") else "off"),
                ],
                title="so-vits-svc 4.1 conversion",
            )

            audio, _ = librosa.load(input_path, sr=target_sample, mono=True)
            audio = np.asarray(audio, dtype=np.float32)

            cfg = Config()
            x_pad, x_query, x_center, x_max = cfg.x_pad, cfg.x_query, cfg.x_center, cfg.x_max

            infer_kwargs = {
                "speaker_name": speaker_name,
                "speaker_id": speaker_id,
                "target_sample": target_sample,
                "hop_size": hop_size,
                "unit_interpolate_mode": unit_mode,
                "vol_embedding": vol_embedding,
                "tran": int(pitch),
                "auto_predict_f0": bool(auto_predict_f0),
                "noice_scale": float(noice_scale),
                "f0_method": f0_method,
                "cr_threshold": float(cr_threshold),
                "cluster_infer_ratio": float(cluster_infer_ratio),
                "feature_retrieval": bool(feature_retrieval),
                "shallow_diffusion": shallow_diffusion,
                "only_diffusion": only_diffusion,
                "k_step": int(k_step),
                "second_encoding": bool(second_encoding),
                "diff_method": diff_method,
                "diff_speedup": int(diff_speedup),
                "nsf_hifigan_enhance": bool(nsf_hifigan_enhance),
                "enhancer_adaptive_key": int(enhancer_adaptive_key),
                "loudness_envelope_adjustment": 1.0,
            }

            if split_audio:
                chunks, intervals = process_audio(audio, sr=target_sample)
                if not chunks:
                    final_audio = np.zeros(len(audio), dtype=np.float32)
                else:
                    info(f"Audio split into {len(chunks)} chunks.", tag=TAG)
                    converted_chunks: list[np.ndarray] = []
                    with progress_task(len(chunks), "Converting", disable=len(chunks) < 2) as (prog, tid):
                        for seg in chunks:
                            converted_chunks.append(
                                self._convert_segment(
                                    seg,
                                    target_sample,
                                    hop_size,
                                    x_pad,
                                    x_query,
                                    x_center,
                                    x_max,
                                    float(loudness_envelope_adjustment),
                                    silence_gate_db,
                                    infer_kwargs,
                                )
                            )
                            prog.advance(tid)
                    final_audio = merge_audio(chunks, converted_chunks, intervals, target_sample, target_sample)
                    if len(final_audio) < len(audio):
                        final_audio = np.pad(final_audio, (0, len(audio) - len(final_audio)))
                    elif len(final_audio) > len(audio):
                        final_audio = final_audio[: len(audio)]
            else:
                final_audio = self._convert_segment(
                    audio,
                    target_sample,
                    hop_size,
                    x_pad,
                    x_query,
                    x_center,
                    x_max,
                    float(loudness_envelope_adjustment),
                    silence_gate_db,
                    infer_kwargs,
                )

            if final_audio.size == 0:
                final_audio = np.zeros(target_sample // 10, dtype=np.float32)
            written = _save_output_audio(final_audio, target_sample, output_path, export_format)
            success(f"Converted in {time.time() - started:.2f}s -> {written}", tag=TAG)
            return written
        except Exception as err:
            print_error_panel(err, title="so-vits-svc 4.1 inference failed", details=traceback.format_exc())
            return None
