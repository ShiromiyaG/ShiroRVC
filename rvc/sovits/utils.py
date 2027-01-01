"""Utility helpers for so-vits-svc 4.1, adapted for ShiroRVC."""

from __future__ import annotations

import glob
import json
import logging
import os
import re
import traceback
from multiprocessing import cpu_count

import faiss
import librosa
import numpy as np
import soundfile as sf
import torch
from sklearn.cluster import MiniBatchKMeans
from torch.nn import functional as F

MATPLOTLIB_FLAG = False
logger = logging.getLogger("rvc.sovits")

f0_bin = 256
f0_max = 1100.0
f0_min = 50.0
f0_mel_min = 1127 * np.log(1 + f0_min / 700)
f0_mel_max = 1127 * np.log(1 + f0_max / 700)


def normalize_f0(f0, x_mask, uv, random_scale=True):
    uv_sum = torch.sum(uv, dim=1, keepdim=True)
    uv_sum = torch.where(uv_sum == 0, torch.full_like(uv_sum, 9999.0), uv_sum)
    means = torch.sum(f0[:, 0, :] * uv, dim=1, keepdim=True) / uv_sum
    if random_scale:
        factor = torch.empty((f0.shape[0], 1), device=f0.device, dtype=f0.dtype).uniform_(0.8, 1.2)
    else:
        factor = torch.ones((f0.shape[0], 1), device=f0.device, dtype=f0.dtype)
    f0_norm = (f0 - means.unsqueeze(-1)) * factor.unsqueeze(-1)
    f0_norm = torch.nan_to_num(f0_norm, nan=0.0, posinf=0.0, neginf=0.0)
    return f0_norm * x_mask


def _fig_to_rgb(fig) -> np.ndarray:
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    return rgba[:, :, :3].copy()


def plot_data_to_numpy(x, y):
    global MATPLOTLIB_FLAG
    if not MATPLOTLIB_FLAG:
        import matplotlib

        matplotlib.use("Agg")
        MATPLOTLIB_FLAG = True
        logging.getLogger("matplotlib").setLevel(logging.WARNING)
    import matplotlib.pyplot as plt

    fig, _ax = plt.subplots(figsize=(10, 2))
    plt.plot(x)
    plt.plot(y)
    plt.tight_layout()
    data = _fig_to_rgb(fig)
    plt.close(fig)
    return data


def plot_spectrogram_to_numpy(spectrogram):
    global MATPLOTLIB_FLAG
    if not MATPLOTLIB_FLAG:
        import matplotlib

        matplotlib.use("Agg")
        MATPLOTLIB_FLAG = True
        logging.getLogger("matplotlib").setLevel(logging.WARNING)
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 2))
    im = ax.imshow(spectrogram, aspect="auto", origin="lower", interpolation="none")
    plt.colorbar(im, ax=ax)
    plt.xlabel("Frames")
    plt.ylabel("Channels")
    plt.tight_layout()
    data = _fig_to_rgb(fig)
    plt.close(fig)
    return data


def f0_to_coarse(f0):
    f0_mel = 1127.0 * torch.log1p(f0.float() / 700.0)
    a = (f0_bin - 2) / (f0_mel_max - f0_mel_min)
    b = f0_mel_min * a - 1.0
    f0_mel = torch.where(f0_mel > 0, f0_mel * a - b, f0_mel)
    return torch.round(f0_mel).long().clamp_(1, f0_bin - 1)


def get_f0_predictor(f0_predictor, hop_length, sampling_rate, **kwargs):
    from rvc.sovits.encoders import get_f0_predictor as _get_f0

    return _get_f0(f0_predictor, hop_length=hop_length, sampling_rate=sampling_rate, **kwargs)


def get_speech_encoder(speech_encoder, device=None, **kwargs):
    from rvc.sovits.encoders import get_speech_encoder as _get_enc

    return _get_enc(speech_encoder, device=device, **kwargs)


def load_checkpoint(checkpoint_path, model, optimizer=None, skip_optimizer=False):
    assert os.path.isfile(checkpoint_path), f"Checkpoint not found: {checkpoint_path}"
    checkpoint_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    iteration = checkpoint_dict.get("iteration", 1)
    learning_rate = checkpoint_dict.get("learning_rate", 1e-4)
    if optimizer is not None and not skip_optimizer and checkpoint_dict.get("optimizer") is not None:
        try:
            optimizer.load_state_dict(checkpoint_dict["optimizer"])
        except Exception as err:
            logger.warning("Could not restore optimizer state (%s); starting optimizer fresh.", err)
    saved_state_dict = checkpoint_dict["model"]
    if saved_state_dict:
        first_dtype = next(iter(saved_state_dict.values())).dtype
        if first_dtype in (torch.float16, torch.bfloat16, torch.float32):
            model = model.to(first_dtype)
    state_dict = model.module.state_dict() if hasattr(model, "module") else model.state_dict()
    new_state_dict = {}
    for k, v in state_dict.items():
        if k in saved_state_dict and saved_state_dict[k].shape == v.shape:
            new_state_dict[k] = saved_state_dict[k]
        else:
            if "enc_q" not in k and "emb_g" not in k:
                logger.info("%s not loaded from checkpoint (shape mismatch or absent).", k)
            new_state_dict[k] = v
    if hasattr(model, "module"):
        model.module.load_state_dict(new_state_dict)
    else:
        model.load_state_dict(new_state_dict)
    logger.info("Loaded checkpoint '%s' (iteration %s)", checkpoint_path, iteration)
    return model, optimizer, learning_rate, iteration


def save_checkpoint(model, optimizer, learning_rate, iteration, checkpoint_path, config=None, kind=None):
    logger.info("Saving model and optimizer state at iteration %s to %s", iteration, checkpoint_path)
    state_dict = model.module.state_dict() if hasattr(model, "module") else model.state_dict()
    payload = {
        "model": state_dict,
        "iteration": iteration,
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "learning_rate": learning_rate,
    }
    if config is not None:
        payload["config"] = config
    if kind is not None:
        payload["kind"] = kind
    tmp = checkpoint_path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, checkpoint_path)


def clean_checkpoints(path_to_models, n_ckpts_to_keep=3, sort_by_time=True):
    if n_ckpts_to_keep <= 0:
        return
    ckpts_files = [f for f in os.listdir(path_to_models) if os.path.isfile(os.path.join(path_to_models, f))]

    def name_key(_f):
        m = re.compile(r"._(\d+)\.pth").match(_f)
        return int(m.group(1)) if m else -1

    def time_key(_f):
        return os.path.getmtime(os.path.join(path_to_models, _f))

    sort_key = time_key if sort_by_time else name_key

    def x_sorted(_x):
        return sorted(
            [f for f in ckpts_files if f.startswith(_x + "_") and f.endswith(".pth") and not f.endswith("_0.pth")],
            key=sort_key,
        )

    to_del = [
        os.path.join(path_to_models, fn)
        for fn in (x_sorted("G")[:-n_ckpts_to_keep] + x_sorted("D")[:-n_ckpts_to_keep])
    ]
    for fn in to_del:
        try:
            os.remove(fn)
        except OSError:
            pass


def summarize(writer, global_step, scalars=None, histograms=None, images=None, audios=None, audio_sampling_rate=44100):
    for k, v in (scalars or {}).items():
        writer.add_scalar(k, v, global_step)
    for k, v in (histograms or {}).items():
        writer.add_histogram(k, v, global_step)
    for k, v in (images or {}).items():
        writer.add_image(k, v, global_step, dataformats="HWC")
    for k, v in (audios or {}).items():
        writer.add_audio(k, v, global_step, audio_sampling_rate)


def latest_checkpoint_path(dir_path, regex="G_*.pth"):
    f_list = glob.glob(os.path.join(dir_path, regex))
    if not f_list:
        raise FileNotFoundError(f"No checkpoints matching {regex} in {dir_path}")
    f_list.sort(key=lambda f: int("".join(filter(str.isdigit, os.path.basename(f))) or 0))
    return f_list[-1]


def load_wav_to_torch(full_path):
    data, sampling_rate = sf.read(full_path, dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=-1)
    # Match scipy.io.wavfile int16 scale expected by TextAudioSpeakerLoader (divides by 32768.0).
    return torch.from_numpy(data * 32768.0).float(), sampling_rate


def load_filepaths_and_text(filename, split="|"):
    with open(filename, encoding="utf-8") as f:
        return [line.strip().split(split) for line in f if line.strip()]


def get_hparams_from_file(config_path, infer_mode=False):
    with open(config_path, encoding="utf-8") as f:
        config = json.load(f)
    return InferHParams(**config) if infer_mode else HParams(**config)


def repeat_expand_2d(content, target_len, mode="left"):
    return repeat_expand_2d_left(content, target_len) if mode == "left" else repeat_expand_2d_other(content, target_len, mode)


def repeat_expand_2d_left(content, target_len):
    src_len = content.shape[-1]
    target = torch.zeros([content.shape[0], target_len], dtype=content.dtype, device=content.device)
    temp = torch.arange(src_len + 1) * target_len / src_len
    current_pos = 0
    for i in range(target_len):
        if i < temp[current_pos + 1]:
            target[:, i] = content[:, current_pos]
        else:
            current_pos = min(current_pos + 1, src_len - 1)
            target[:, i] = content[:, current_pos]
    return target


def repeat_expand_2d_other(content, target_len, mode="nearest"):
    content = content[None, :, :]
    return F.interpolate(content, size=target_len, mode=mode)[0]


def change_rms(data1, sr1, data2, sr2, rate):
    rms1 = librosa.feature.rms(y=data1, frame_length=sr1 // 2 * 2, hop_length=sr1 // 2)
    rms2 = librosa.feature.rms(y=data2.detach().cpu().numpy(), frame_length=sr2 // 2 * 2, hop_length=sr2 // 2)
    rms1 = torch.from_numpy(rms1).to(data2.device)
    rms1 = F.interpolate(rms1.unsqueeze(0), size=data2.shape[0], mode="linear").squeeze()
    rms2 = torch.from_numpy(rms2).to(data2.device)
    rms2 = F.interpolate(rms2.unsqueeze(0), size=data2.shape[0], mode="linear").squeeze()
    rms2 = torch.max(rms2, torch.zeros_like(rms2) + 1e-6)
    data2 *= torch.pow(rms1, torch.tensor(1 - rate, device=data2.device)) * torch.pow(
        rms2, torch.tensor(rate - 1, device=data2.device)
    )
    return data2


def train_index(spk_name, root_dir):
    n_cpu = cpu_count()
    exp_dir = os.path.join(root_dir, spk_name)
    listdir_res = [os.path.join(exp_dir, f) for f in os.listdir(exp_dir) if f.endswith(".wav.soft.pt")]
    if not listdir_res:
        raise FileNotFoundError(f"No .wav.soft.pt files in {exp_dir}; run feature extraction first.")
    from rvc.lib.feature_io import load_soft_tensor

    npys = [load_soft_tensor(name)[0].transpose(-1, -2).numpy() for name in sorted(listdir_res)]
    big_npy = np.ascontiguousarray(np.concatenate(npys, 0), dtype=np.float32)
    big_npy_idx = np.arange(big_npy.shape[0])
    np.random.shuffle(big_npy_idx)
    big_npy = big_npy[big_npy_idx]
    if big_npy.shape[0] > 2e5:
        try:
            big_npy = (
                MiniBatchKMeans(
                    n_clusters=10000,
                    verbose=False,
                    batch_size=256 * n_cpu,
                    compute_labels=False,
                    init="random",
                )
                .fit(big_npy)
                .cluster_centers_.astype(np.float32)
            )
        except Exception:
            traceback.print_exc()
    n_ivf = max(1, min(int(16 * np.sqrt(big_npy.shape[0])), big_npy.shape[0] // 39))
    index = faiss.index_factory(big_npy.shape[1], f"IVF{n_ivf},Flat")
    index_ivf = faiss.extract_index_ivf(index)
    index_ivf.nprobe = 1
    index.train(big_npy)
    batch_size_add = 8192
    for i in range(0, big_npy.shape[0], batch_size_add):
        index.add(big_npy[i : i + batch_size_add])
    return index


class HParams:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            if isinstance(v, dict):
                v = HParams(**v)
            self[k] = v

    def keys(self):
        return self.__dict__.keys()

    def items(self):
        return self.__dict__.items()

    def values(self):
        return self.__dict__.values()

    def __len__(self):
        return len(self.__dict__)

    def __getitem__(self, key):
        return getattr(self, key)

    def __setitem__(self, key, value):
        return setattr(self, key, value)

    def __contains__(self, key):
        return key in self.__dict__

    def __repr__(self):
        return self.__dict__.__repr__()

    def get(self, index, default=None):
        return self.__dict__.get(index, default)


class InferHParams(HParams):
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            if isinstance(v, dict):
                v = InferHParams(**v)
            self[k] = v

    def __getattr__(self, index):
        return self.get(index)


class Volume_Extractor:
    def __init__(self, hop_size=512):
        self.hop_size = hop_size

    def extract(self, audio):
        if not isinstance(audio, torch.Tensor):
            audio = torch.tensor(audio, dtype=torch.float32)
        n_frames = int(audio.size(-1) // self.hop_size)
        audio2 = audio**2
        audio2 = F.pad(audio2, (int(self.hop_size // 2), int((self.hop_size + 1) // 2)), mode="reflect")
        volume = F.unfold(audio2[:, None, None, :], (1, self.hop_size), stride=self.hop_size)[:, :, :n_frames].mean(
            dim=1
        )[0]
        return torch.sqrt(volume)
