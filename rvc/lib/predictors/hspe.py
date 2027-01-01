"""Standalone HSPE (offline flagship) pitch predictor for ShiroRVC.

Native 100 Hz (``hop = 160`` @ ``16 kHz`` = ``10 ms``) fundamental frequency
(F0) and calibrated voicing-confidence estimation across 6 octaves
(``32.7–2134 Hz``), loaded directly from ``hspe_offline.onnx``.

Execution backends:
- **CUDA / GPU (native PyTorch)**: parses the exact trained weights directly
  from ``hspe_offline.onnx`` (no ``onnxruntime-gpu`` or ``onnx`` package
  required, works on CUDA 12/13 and Blackwell/RTX 50xx GPUs), runs batched
  variable-length inference via cuFFT ``torch.stft`` + cuDNN Conv2d + cuDNN
  BiGRU (~60-100x faster than single-clip ONNX CPU).
- **CPU**: uses ONNX Runtime ``CPUExecutionProvider`` (NCHWc AVX2 fused).
"""

from __future__ import annotations

import hashlib
import math
import os
import tempfile
import urllib.request
from typing import Dict, Sequence, Tuple

import numpy as np

SAMPLE_RATE = 16000
HOP = 160
FRAME_PERIOD = HOP / SAMPLE_RATE  # 0.010 s = 100 Hz
FMIN = 32.70319566257483
FMAX = 2134.0
SILENCE_PEAK = 1e-3

# Offline receptive field: FiLM + confidence convolutions + 6 centered STFT frames.
OFFLINE_LEFT_FRAMES = 54 + 6
OFFLINE_RIGHT_FRAMES = 54 + 6
OFFLINE_WINDOW_FRAMES = 3000

HSPE_VERSION = "v1.1.0"
HSPE_MODEL_NAME = "hspe_offline.onnx"
HSPE_URL = "https://huggingface.co/IAHispano/HSPE/resolve/main/v1.1.0/hspe_offline.onnx"
HSPE_SHA256 = "82f69f75b8fdaf7ed298efa20b332691d192c2006d76855d542a14fc379bf644"

_WINDOWS = (480, 960, 1920)
_PHASE_WINDOWS = (960,)
_HARMONICS = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0)
_PHASE_HARMONICS = (0.5, 1.0, 2.0, 3.0, 4.0)
_BPO = 36
_SPEC_LOG_FLOOR = 1e-8
_COH_EPS = 1e-7
_BLOCK_SPECS = (
    (7, 1, 5, 1, False),
    (5, 36, 3, 1, False),
    (7, 1, 5, 2, False),
    (7, 2, 5, 4, True),
    (5, 36, 5, 8, False),
    (7, 1, 5, 2, False),
)


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_hspe_model(model_path: str) -> str:
    """Ensure HSPE v1.1.0 offline ONNX weights exist at ``model_path``, upgrading v1.0.0 if needed."""
    exists = os.path.isfile(model_path)
    if exists and _sha256_file(model_path) == HSPE_SHA256:
        return model_path
    parent = os.path.dirname(os.path.abspath(model_path))
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix="hspe_offline_", suffix=".onnx", dir=parent)
    os.close(fd)
    try:
        urllib.request.urlretrieve(HSPE_URL, tmp_path)
        try:
            os.replace(tmp_path, model_path)
        except OSError:
            if not os.path.isfile(model_path):
                raise
    except Exception:
        if exists:
            return model_path
        raise
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
    return model_path


# ---------------------------------------------------------------------------
# Zero-dependency ONNX initializer parser (reads float32 weights in ~5 ms)
# ---------------------------------------------------------------------------

def _read_varint(buf: bytes, i: int) -> Tuple[int, int]:
    val = 0
    shift = 0
    while True:
        b = buf[i]
        i += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, i
        shift += 7


def _iter_proto_fields(buf: bytes, start: int, end: int):
    i = start
    while i < end:
        tag, i = _read_varint(buf, i)
        fn, wt = tag >> 3, tag & 7
        if wt == 0:
            v, i = _read_varint(buf, i)
            yield fn, wt, v
        elif wt == 1:
            yield fn, wt, (i, i + 8)
            i += 8
        elif wt == 2:
            length, i = _read_varint(buf, i)
            yield fn, wt, (i, i + length)
            i += length
        elif wt == 5:
            yield fn, wt, (i, i + 4)
            i += 4
        else:
            raise ValueError(f"Unsupported protobuf wire type {wt}")


def _load_onnx_weights_and_meta(model_path: str) -> Tuple[Dict[str, np.ndarray], Dict[str, str]]:
    """Extract float32 initializer tensors and metadata directly from an ``.onnx`` file."""
    with open(model_path, "rb") as f:
        data = f.read()

    weights: Dict[str, np.ndarray] = {}
    meta: Dict[str, str] = {}

    for fn, wt, v in _iter_proto_fields(data, 0, len(data)):
        if fn == 14 and wt == 2:
            # ModelProto.metadata_props (StringStringEntryProto: 1=key, 2=value)
            mk, mv = "", ""
            for mfn, mwt, mval in _iter_proto_fields(data, v[0], v[1]):
                if mfn == 1 and mwt == 2:
                    mk = data[mval[0] : mval[1]].decode("utf-8", "ignore")
                elif mfn == 2 and mwt == 2:
                    mv = data[mval[0] : mval[1]].decode("utf-8", "ignore")
            if mk:
                meta[mk] = mv
        elif fn == 7 and wt == 2:
            # ModelProto.graph (GraphProto: 5=initializer)
            for gfn, gwt, gv in _iter_proto_fields(data, v[0], v[1]):
                if gfn != 5 or gwt != 2:
                    continue
                name = ""
                dims = []
                dtype = 0
                raw_span = None
                float_vals = []
                for tfn, twt, tv in _iter_proto_fields(data, gv[0], gv[1]):
                    if tfn == 8 and twt == 2:
                        name = data[tv[0] : tv[1]].decode("utf-8", "ignore")
                    elif tfn == 1 and twt == 0:
                        dims.append(int(tv))
                    elif tfn == 1 and twt == 2:
                        j = tv[0]
                        while j < tv[1]:
                            d, j = _read_varint(data, j)
                            dims.append(int(d))
                    elif tfn == 2 and twt == 0:
                        dtype = int(tv)
                    elif tfn == 9 and twt == 2:
                        raw_span = tv
                    elif tfn == 4 and twt == 2:
                        float_vals.append(np.frombuffer(data, dtype="<f4", count=(tv[1] - tv[0]) // 4, offset=tv[0]))
                    elif tfn == 4 and twt == 5:
                        float_vals.append(np.frombuffer(data, dtype="<f4", count=1, offset=tv[0]))
                if dtype == 1 and name:
                    if raw_span is not None:
                        arr = np.frombuffer(
                            data, dtype="<f4", count=(raw_span[1] - raw_span[0]) // 4, offset=raw_span[0]
                        ).copy()
                    elif float_vals:
                        arr = np.concatenate(float_vals).copy()
                    else:
                        continue
                    weights[name] = arr.reshape(dims) if dims else arr.reshape(())
    return weights, meta


# ---------------------------------------------------------------------------
# Native PyTorch GPU implementation (exact parity with hspe_offline.onnx)
# ---------------------------------------------------------------------------

def _harmonic_slice_spec(bpo: int, n_log: int, n_pitch: int, harmonics: Sequence[float]):
    offsets = [int(round(bpo * math.log2(float(h)))) for h in harmonics]
    pad_lo = max(0, -min(offsets))
    pad_hi = max(0, max(o + n_pitch for o in offsets) - n_log)
    starts = tuple(pad_lo + o for o in offsets)
    return pad_lo, pad_hi, starts


def _build_torch_hspe(model_path: str, device: str):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    weights, meta = _load_onnx_weights_and_meta(model_path)

    class _HarmoBlockTorch(nn.Module):
        def __init__(self, channels: int, fk: int, fd: int, tk: int, td: int, use_film: bool):
            super().__init__()
            self.dw_freq = nn.Conv2d(
                channels, channels, (fk, 1), padding=((fk // 2) * fd, 0), dilation=(fd, 1), groups=channels, bias=False
            )
            self.dw_time = nn.Conv2d(
                channels, channels, (1, tk), padding=(0, ((tk - 1) * td) // 2), dilation=(1, td), groups=channels, bias=True
            )
            self.pw = nn.Conv2d(channels, channels, 1, bias=True)
            self.use_film = use_film
            if use_film:
                self.film0 = nn.Conv1d(channels * 2, channels, 5, padding=2 * td, dilation=td, bias=True)
                self.film2 = nn.Conv1d(channels, channels * 2, 1, bias=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = F.relu(self.dw_time(self.dw_freq(x)))
            h = self.pw(h)
            if self.use_film:
                ctx = torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1)
                gb = self.film2(F.relu(self.film0(ctx)))
                gamma, beta = gb.chunk(2, dim=1)
                h = h * (1.0 + 0.5 * torch.tanh(gamma[:, :, None, :])) + beta[:, :, None, :]
            return F.relu(x + h)

    class _BiGRUTorch(nn.Module):
        def __init__(self, channels: int, pooled_f: int, hidden: int):
            super().__init__()
            self.channels = channels
            self.pooled_f = pooled_f
            self.down = nn.Conv2d(channels, 8, (5, 1), stride=(4, 1), padding=(2, 0), bias=True)
            self.gru = nn.GRU(8 * pooled_f, hidden, num_layers=1, batch_first=True, bidirectional=True)
            self.proj = nn.Linear(hidden * 2, channels * pooled_f, bias=True)
            self.bn = nn.BatchNorm2d(channels)

        def forward(self, x: torch.Tensor, frame_lengths: torch.Tensor | None = None) -> torch.Tensor:
            B, C, F_len, T = x.shape
            d = F.relu(self.down(x))
            seq = d.permute(0, 3, 1, 2).reshape(B, T, -1)
            if frame_lengths is not None and B > 1:
                t_idx = torch.arange(T, device=x.device)[None, :]
                valid_m = (t_idx < frame_lengths[:, None]).to(seq.dtype).unsqueeze(-1)
                seq = seq * valid_m
            out, _ = self.gru(seq)
            out = F.relu(self.proj(out)).reshape(B, T, self.channels, self.pooled_f).permute(0, 2, 3, 1)
            up = F.interpolate(out, size=(F_len, T), mode="bilinear", align_corners=False)
            return F.relu(x + self.bn(up))

    class _HSPETorchNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.hop_size = int(meta.get("hop_size", HOP))
            self.sample_rate = int(meta.get("sample_rate", SAMPLE_RATE))
            self.bpo = int(meta.get("bpo", _BPO))
            self.d_fifth = max(1, round(self.bpo * math.log2(1.5)))
            self.n_log = int(weights["lin2log_0"].shape[0])
            self.n_pitch = int(weights["pitch_bin_centers"].shape[0])

            for i, w in enumerate(_WINDOWS):
                win = torch.hann_window(w, periodic=True, dtype=torch.float64).float()
                self.register_buffer(f"window_{i}", win)
                self.register_buffer(f"lin2log_{i}", torch.from_numpy(weights[f"lin2log_{i}"]))

            # Compute exact shift-equivariant rotation phasors for the phase window (960)
            centers = FMIN * (2.0 ** (np.arange(self.n_log, dtype=np.float64) / float(self.bpo)))
            omega_log = 2.0 * math.pi * centers * (self.hop_size / float(self.sample_rate))
            self.register_buffer("rot_cos_1", torch.tensor(np.cos(omega_log), dtype=torch.float32))
            self.register_buffer("rot_sin_1", torch.tensor(np.sin(omega_log), dtype=torch.float32))

            self.register_buffer("band_pool", torch.from_numpy(weights["band_pool"]))
            self.register_buffer("pitch_bin_centers", torch.from_numpy(weights["pitch_bin_centers"]))
            self.register_buffer("log_pitch_centers", torch.from_numpy(weights["log_pitch_centers"]))

            self.h_pad_lo, self.h_pad_hi, self.h_starts = _harmonic_slice_spec(
                self.bpo, self.n_log, self.n_pitch, _HARMONICS
            )
            self.ph_pad_lo, self.ph_pad_hi, self.ph_starts = _harmonic_slice_spec(
                self.bpo, self.n_log, self.n_pitch, _PHASE_HARMONICS
            )

            in_ch = int(weights["stem_pw.weight"].shape[1])
            ch = int(weights["stem_pw.weight"].shape[0])
            proj_ch = int(weights["proj_pw.weight"].shape[0])
            conf_in = int(weights["conf1.conv.weight"].shape[1])
            conf_ch = int(weights["conf1.conv.weight"].shape[0])

            self.stem_pw = nn.Conv2d(in_ch, ch, 1, bias=True)
            self.stem_dwf = nn.Conv2d(ch, ch, (5, 1), padding=(2, 0), groups=ch, bias=False)
            self.stem_dwt = nn.Conv2d(ch, ch, (1, 3), padding=(0, 1), groups=ch, bias=True)

            self.blocks = nn.ModuleList(
                [_HarmoBlockTorch(ch, fk, fd, tk, td, uf) for fk, fd, tk, td, uf in _BLOCK_SPECS]
            )

            self.bigru = None
            if "bigru.down.0.weight" in weights:
                pooled_f = math.ceil(self.n_pitch / 4)
                # Find anonymous GRU W [2, 3*H, 8*pooled_f], R [2, 3*H, H], B [2, 6*H] and proj MatMul
                gru_w = next(
                    v for k, v in weights.items()
                    if v.ndim == 3 and v.shape[0] == 2 and v.shape[2] == 8 * pooled_f
                )
                hidden = int(gru_w.shape[1] // 3)
                self.bigru = _BiGRUTorch(ch, pooled_f, hidden)

            self.proj_pw = nn.Conv2d(ch, proj_ch, 1, bias=True)
            self.proj_dw = nn.Conv2d(proj_ch, proj_ch, (5, 1), padding=(2, 0), groups=proj_ch, bias=True)
            self.pitch_head = nn.Conv2d(proj_ch, 1, 1, bias=True)
            self.conf_freq_conv = nn.Conv2d(proj_ch, proj_ch, (5, 1), padding=(2, 0), bias=True)
            self.conf1 = nn.Conv1d(conf_in, conf_ch, 5, padding=2, dilation=1, bias=True)
            self.conf2 = nn.Conv1d(conf_ch, conf_ch, 5, padding=4, dilation=2, bias=True)
            self.conf3 = nn.Conv1d(conf_ch, conf_ch, 3, padding=4, dilation=4, bias=True)
            self.correctness_out = nn.Conv1d(conf_ch, 1, 1, bias=True)

            self._load_from_onnx_dict(weights)

        def _load_from_onnx_dict(self, w: Dict[str, np.ndarray]) -> None:
            def _copy(param: torch.Tensor, key: str):
                param.data.copy_(torch.from_numpy(w[key]))

            _copy(self.stem_pw.weight, "stem_pw.weight")
            _copy(self.stem_pw.bias, "stem_pw.bias")
            _copy(self.stem_dwf.weight, "stem_dwf.weight")
            _copy(self.stem_dwt.weight, "stem_dwt.conv.weight")
            _copy(self.stem_dwt.bias, "stem_dwt.conv.bias")

            for i, blk in enumerate(self.blocks):
                _copy(blk.dw_freq.weight, f"blocks.{i}.dw_freq.weight")
                _copy(blk.dw_time.weight, f"blocks.{i}.dw_time.conv.weight")
                _copy(blk.dw_time.bias, f"blocks.{i}.dw_time.conv.bias")
                _copy(blk.pw.weight, f"blocks.{i}.pw.weight")
                _copy(blk.pw.bias, f"blocks.{i}.pw.bias")
                if blk.use_film:
                    _copy(blk.film0.weight, f"blocks.{i}.film_net.0.conv.weight")
                    _copy(blk.film0.bias, f"blocks.{i}.film_net.0.conv.bias")
                    _copy(blk.film2.weight, f"blocks.{i}.film_net.2.weight")
                    _copy(blk.film2.bias, f"blocks.{i}.film_net.2.bias")

            if self.bigru is not None:
                _copy(self.bigru.down.weight, "bigru.down.0.weight")
                _copy(self.bigru.down.bias, "bigru.down.0.bias")
                _copy(self.bigru.proj.bias, "bigru.proj.0.bias")
                _copy(self.bigru.bn.weight, "bigru.bn.weight")
                _copy(self.bigru.bn.bias, "bigru.bn.bias")
                _copy(self.bigru.bn.running_mean, "bigru.bn.running_mean")
                _copy(self.bigru.bn.running_var, "bigru.bn.running_var")

                in_dim = 8 * self.bigru.pooled_f
                hidden = self.bigru.gru.hidden_size
                out_dim = self.bigru.channels * self.bigru.pooled_f

                gru_w = next(v for v in w.values() if v.ndim == 3 and v.shape == (2, 3 * hidden, in_dim))
                gru_r = next(v for v in w.values() if v.ndim == 3 and v.shape == (2, 3 * hidden, hidden))
                gru_b = next(v for v in w.values() if v.ndim == 2 and v.shape == (2, 6 * hidden))
                proj_w = next(v for v in w.values() if v.ndim == 2 and v.shape == (2 * hidden, out_dim))

                # ONNX GRU gate order is [z, r, h]; PyTorch nn.GRU gate order is [r, z, n].
                def _zrh_to_rzn(arr: np.ndarray) -> torch.Tensor:
                    z, r, h = np.split(arr, 3, axis=0)
                    return torch.from_numpy(np.concatenate([r, z, h], axis=0))

                self.bigru.gru.weight_ih_l0.data.copy_(_zrh_to_rzn(gru_w[0]))
                self.bigru.gru.weight_hh_l0.data.copy_(_zrh_to_rzn(gru_r[0]))
                self.bigru.gru.bias_ih_l0.data.copy_(_zrh_to_rzn(gru_b[0, : 3 * hidden]))
                self.bigru.gru.bias_hh_l0.data.copy_(_zrh_to_rzn(gru_b[0, 3 * hidden :]))

                self.bigru.gru.weight_ih_l0_reverse.data.copy_(_zrh_to_rzn(gru_w[1]))
                self.bigru.gru.weight_hh_l0_reverse.data.copy_(_zrh_to_rzn(gru_r[1]))
                self.bigru.gru.bias_ih_l0_reverse.data.copy_(_zrh_to_rzn(gru_b[1, : 3 * hidden]))
                self.bigru.gru.bias_hh_l0_reverse.data.copy_(_zrh_to_rzn(gru_b[1, 3 * hidden :]))

                self.bigru.proj.weight.data.copy_(torch.from_numpy(proj_w.T.copy()))

            _copy(self.proj_pw.weight, "proj_pw.weight")
            _copy(self.proj_pw.bias, "proj_pw.bias")
            _copy(self.proj_dw.weight, "proj_dw.weight")
            _copy(self.proj_dw.bias, "proj_dw.bias")
            _copy(self.pitch_head.weight, "pitch_head.weight")
            _copy(self.pitch_head.bias, "pitch_head.bias")
            _copy(self.conf_freq_conv.weight, "conf_freq_conv.weight")
            _copy(self.conf_freq_conv.bias, "conf_freq_conv.bias")
            _copy(self.conf1.weight, "conf1.conv.weight")
            _copy(self.conf1.bias, "conf1.conv.bias")
            _copy(self.conf2.weight, "conf2.conv.weight")
            _copy(self.conf2.bias, "conf2.conv.bias")
            _copy(self.conf3.weight, "conf3.conv.weight")
            _copy(self.conf3.bias, "conf3.conv.bias")
            _copy(self.correctness_out.weight, "correctness_out.weight")
            _copy(self.correctness_out.bias, "correctness_out.bias")

        def _phase_coh(self, re, im, mag, rot_cos, rot_sin, fb, warped):
            r0 = torch.cat([re[..., :1], re[..., :-1]], dim=-1)
            m0 = torch.cat([im[..., :1], im[..., :-1]], dim=-1)
            mag0 = torch.cat([mag[..., :1], mag[..., :-1]], dim=-1)
            cross_re = r0 * re + m0 * im
            cross_im = r0 * im - m0 * re
            max_mag = torch.maximum(mag0, mag)
            u_re = cross_re / (max_mag + _COH_EPS)
            u_im = cross_im / (max_mag + _COH_EPS)

            step_re = u_re[..., 1:]
            step_im = u_im[..., 1:]
            left_re = torch.cat([step_re[..., :1], step_re], dim=-1)
            right_re = torch.cat([step_re, step_re[..., -1:]], dim=-1)
            left_im = torch.cat([step_im[..., :1], step_im], dim=-1)
            right_im = torch.cat([step_im, step_im[..., -1:]], dim=-1)
            c_re = 0.5 * (left_re + right_re)
            c_im = 0.5 * (left_im + right_im)

            denom = warped + _COH_EPS
            w_re_raw = torch.matmul(fb, c_re) / denom
            w_im_raw = torch.matmul(fb, c_im) / denom
            rc = rot_cos[None, :, None]
            rs = rot_sin[None, :, None]
            w_re = w_re_raw * rc + w_im_raw * rs
            w_im = w_im_raw * rc - w_re_raw * rs
            return w_re.clamp(-1.0, 1.0), w_im.clamp(-1.0, 1.0)

        def _slice_harm(self, x: torch.Tensor, pad_lo: int, pad_hi: int, starts: Tuple[int, ...]) -> torch.Tensor:
            xp = F.pad(x, (0, 0, pad_lo, pad_hi), value=0.0)
            P = self.n_pitch
            return torch.cat([xp[:, :, s : s + P, :] for s in starts], dim=1)

        def forward(
            self,
            audio: torch.Tensor,
            fmin: float,
            fmax: float,
            frame_lengths: torch.Tensor | None = None,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            n_frames = audio.shape[-1] // self.hop_size
            norm_mags = []
            phase_feats = []
            aux_list = []
            flat_list = []
            coh_stats = []
            mid_log = None

            for i, w in enumerate(_WINDOWS):
                win = getattr(self, f"window_{i}")
                spec = torch.stft(
                    audio,
                    n_fft=w,
                    hop_length=self.hop_size,
                    win_length=w,
                    window=win,
                    center=True,
                    pad_mode="constant",
                    return_complex=True,
                )[..., :n_frames]
                re, im = spec.real, spec.imag
                mag = torch.sqrt(re * re + im * im + 1e-16)
                fb = getattr(self, f"lin2log_{i}")
                warped = torch.matmul(fb, mag)
                log_w = torch.log(warped + _SPEC_LOG_FLOOR)
                frame_rms = torch.sqrt((warped * warped).mean(dim=1, keepdim=True) + 1e-12)
                rel_mag = warped / (frame_rms + 1e-7)
                norm_mags.append(torch.log(rel_mag + 1e-4))
                aux_list.append(torch.log(frame_rms.squeeze(1) + _SPEC_LOG_FLOOR))

                geom = torch.exp(log_w.mean(dim=1))
                arith = warped.mean(dim=1) + _SPEC_LOG_FLOOR
                flat_list.append((geom / arith).clamp(0.0, 1.0))

                if w == 960:
                    mid_log = log_w
                    coh_re, coh_im = self._phase_coh(
                        re, im, mag, self.rot_cos_1, self.rot_sin_1, fb, warped + frame_rms * 1e-4
                    )
                    phase_feats.extend([coh_re, coh_im])
                    cm = torch.sqrt(coh_re * coh_re + coh_im * coh_im + 1e-12)
                    w_sum = warped.sum(dim=1) + _SPEC_LOG_FLOOR
                    coh_stats.append((warped * cm).sum(dim=1) / w_sum)
                    coh_stats.append((warped * coh_re).sum(dim=1) / w_sum)

            band_e = torch.matmul(self.band_pool, mid_log)
            aux_cues = torch.cat(
                [
                    torch.stack(aux_list, dim=1),
                    torch.stack(flat_list, dim=1),
                    band_e,
                    torch.stack(coh_stats, dim=1),
                ],
                dim=1,
            )

            mag_stack = torch.stack(norm_mags, dim=1)
            feats = self._slice_harm(mag_stack, self.h_pad_lo, self.h_pad_hi, self.h_starts)
            ph_h = self._slice_harm(torch.stack(phase_feats, dim=1), self.ph_pad_lo, self.ph_pad_hi, self.ph_starts)
            feats = torch.cat([feats, ph_h], dim=1)

            use_fp16 = audio.is_cuda
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
                if use_fp16:
                    feats = feats.to(memory_format=torch.channels_last)
                h = F.relu(self.stem_dwt(self.stem_dwf(F.relu(self.stem_pw(feats)))))
                for blk in self.blocks:
                    h = blk(h)
                if self.bigru is not None:
                    h = self.bigru(h, frame_lengths=frame_lengths)

                h = F.relu(self.proj_dw(F.relu(self.proj_pw(h))))[:, :, : self.n_pitch, :]
                z_map = self.pitch_head(h).squeeze(1)
                ch = self.conf_freq_conv(h)

            # Decode pitch & calibrated confidence in FP32 (prevents FP16 -1e9 / softmax underflow).
            z_map = z_map.float()
            ch = ch.float()
            ch_max = ch.amax(dim=2)
            log_p = F.log_softmax(z_map, dim=1)
            p = log_p.exp()
            ch_att = (ch * p.unsqueeze(1)).sum(dim=2)
            neg_ent = (p * log_p).sum(dim=1, keepdim=True)
            z_margin = (z_map.amax(dim=1, keepdim=True) - z_map.mean(dim=1, keepdim=True)) * 0.1
            oct_comp = (p[:, : -self.bpo, :] * p[:, self.bpo :, :]).sum(dim=1, keepdim=True)
            fifth_comp = (p[:, : -self.d_fifth, :] * p[:, self.d_fifth :, :]).sum(dim=1, keepdim=True)
            c_in = torch.cat([ch_att, ch_max, neg_ent, z_margin, oct_comp, fifth_comp, aux_cues], dim=1)

            with torch.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
                cf = F.relu(self.conf3(F.relu(self.conf2(F.relu(self.conf1(c_in))))))
                conf = torch.sigmoid(self.correctness_out(cf).squeeze(1).float())

            logits = z_map.transpose(1, 2)
            inside = (self.pitch_bin_centers >= float(fmin)) & (self.pitch_bin_centers <= float(fmax))
            best_all = logits.argmax(dim=-1)
            kept = inside[best_all]
            conf = torch.where(kept, conf, torch.zeros_like(conf))

            masked = logits.masked_fill(~inside[None, None, :], -1e9)
            W = 1
            off = torch.arange(-W, W + 1, device=logits.device, dtype=torch.int64)
            peak = masked.argmax(dim=-1, keepdim=True)
            pos = peak + off[None, None, :]
            padded = F.pad(masked, (W, W), value=-1e9)
            local_z = torch.gather(padded, dim=-1, index=pos + W)
            weights_loc = F.softmax(local_z, dim=-1)
            local_lc = self.log_pitch_centers[pos.clamp(0, self.n_pitch - 1)]
            pitch_hz = torch.exp((weights_loc * local_lc).sum(dim=-1))
            return pitch_hz, conf

    net = _HSPETorchNet().to(device).eval()
    if str(device).startswith("cuda"):
        net = net.to(memory_format=torch.channels_last)
    return net, meta


class HSPEPredictor:
    """Self-contained offline HSPE pitch predictor returning aligned 100 Hz ``(f0, conf)``.

    Automatically runs natively on PyTorch GPU (with batched variable-length
    support for extraction) when ``device`` is a CUDA/MPS/XPU device, and falls
    back to ONNX Runtime CPU on CPU-only environments.
    """

    def __init__(
        self,
        model_path: str,
        device: str = "cpu",
        threads: int = 2,
    ):
        try:
            import torch
        except ImportError:
            torch = None

        resolved = ensure_hspe_model(model_path)
        self.model_path = resolved
        self.device = str(device).lower()
        self._torch_net = None
        self.session = None

        use_torch_gpu = (
            torch is not None
            and self.device != "cpu"
            and (
                (self.device.startswith("cuda") and torch.cuda.is_available())
                or (self.device.startswith("mps") and hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
            )
        )

        if use_torch_gpu:
            self._torch_net, meta = _build_torch_hspe(resolved, self.device)
            self.hop = int(meta.get("hop_size", HOP))
            self.sample_rate = int(meta.get("sample_rate", SAMPLE_RATE))
            self.model_fmin = float(meta.get("fmin", FMIN))
            self.model_fmax = float(meta.get("fmax", FMAX))
            return

        import onnxruntime as ort

        opts = ort.SessionOptions()
        if threads > 0:
            opts.intra_op_num_threads = int(threads)
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")

        providers = ["CPUExecutionProvider"]
        if "cuda" in self.device and "CUDAExecutionProvider" in ort.get_available_providers():
            providers.insert(0, "CUDAExecutionProvider")

        self.session = ort.InferenceSession(resolved, opts, providers=providers)
        meta = self.session.get_modelmeta().custom_metadata_map or {}
        self.hop = int(meta.get("hop_size", HOP))
        self.sample_rate = int(meta.get("sample_rate", SAMPLE_RATE))
        self.model_fmin = float(meta.get("fmin", FMIN))
        self.model_fmax = float(meta.get("fmax", FMAX))

    def _clamp_range(self, f0_min: float, f0_max: float) -> Tuple[float, float]:
        lo = max(self.model_fmin, float(f0_min))
        hi = min(self.model_fmax, float(f0_max))
        if hi <= lo:
            lo, hi = self.model_fmin, self.model_fmax
        return lo, hi

    def _run_chunk(self, audio: np.ndarray, fmin: float, fmax: float) -> Tuple[np.ndarray, np.ndarray]:
        frames = max(1, len(audio) // self.hop)
        if len(audio) < 2 * self.hop:
            audio = np.pad(audio, (0, 2 * self.hop - len(audio)))

        if self._torch_net is not None:
            import torch

            with torch.inference_mode():
                t = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32)).to(self.device).unsqueeze(0)
                p_t, c_t = self._torch_net(t, fmin, fmax)
                pitch = p_t[0, :frames].detach().cpu().numpy().astype(np.float64, copy=False)
                conf = c_t[0, :frames].detach().cpu().numpy().astype(np.float64, copy=False)
        else:
            pitch, conf = self.session.run(
                ["pitch", "confidence"],
                {
                    "audio": audio[None, :].astype(np.float32, copy=False),
                    "fmin": np.asarray(fmin, dtype=np.float32),
                    "fmax": np.asarray(fmax, dtype=np.float32),
                },
            )
            pitch = np.asarray(pitch[0, :frames], dtype=np.float64)
            conf = np.asarray(conf[0, :frames], dtype=np.float64)

        n = len(conf)
        if n > 0 and len(audio) >= n * self.hop:
            hops = audio[: n * self.hop].reshape(n, self.hop)
            conf[np.abs(hops).max(axis=1) < SILENCE_PEAK] = 0.0
        return pitch, conf

    def infer_100hz(
        self,
        wav_16k,
        n_frames: int | None = None,
        f0_min: float = 50.0,
        f0_max: float = 2000.0,
        threshold: float = 0.5,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return aligned 100 Hz ``(f0_100hz, vuv_conf)`` for a 16 kHz mono float32 waveform."""
        if not isinstance(wav_16k, np.ndarray):
            import torch

            if torch.is_tensor(wav_16k):
                wav_16k = wav_16k.detach().cpu().numpy()
        wav = np.ascontiguousarray(wav_16k, dtype=np.float32)
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        if n_frames is None:
            n_frames = len(wav) // self.hop + 1
        if wav.size == 0 or n_frames <= 0:
            z = np.zeros(max(0, n_frames), dtype=np.float32)
            return z, z.copy()

        lo, hi = self._clamp_range(f0_min, f0_max)
        n = max(1, len(wav) // self.hop)
        if n <= OFFLINE_WINDOW_FRAMES:
            pitch, conf = self._run_chunk(wav, lo, hi)
        else:
            p_parts = []
            c_parts = []
            for start in range(0, n, OFFLINE_WINDOW_FRAMES):
                end = min(start + OFFLINE_WINDOW_FRAMES, n)
                left = max(0, start - OFFLINE_LEFT_FRAMES)
                right = min(len(wav), (end + OFFLINE_RIGHT_FRAMES) * self.hop) if end < n else len(wav)
                pw, cw = self._run_chunk(wav[left * self.hop : right], lo, hi)
                p_parts.append(pw[start - left : end - left])
                c_parts.append(cw[start - left : end - left])
            pitch = np.concatenate(p_parts)
            conf = np.concatenate(c_parts)

        conf_out = np.clip(conf, 0.0, 1.0).astype(np.float32)
        voiced = (conf_out >= threshold) & (pitch >= lo) & (pitch <= hi)
        f0_out = np.where(voiced, pitch, 0.0).astype(np.float32)

        if len(f0_out) < n_frames:
            pad = n_frames - len(f0_out)
            f0_out = np.pad(f0_out, (0, pad))
            conf_out = np.pad(conf_out, (0, pad))
        elif len(f0_out) > n_frames:
            f0_out = f0_out[:n_frames]
            conf_out = conf_out[:n_frames]
        return f0_out, conf_out

    def infer_from_audio_batch(
        self,
        audios,
        f0_min: float = 50.0,
        f0_max: float = 2000.0,
        threshold: float = 0.5,
    ) -> list[np.ndarray]:
        """Batched GPU (variable-length) F0 extraction for ``extract.py``.

        Accepts a list of 1D 16 kHz waveforms (either GPU ``torch.Tensor`` or
        ``np.ndarray``) and returns a list of 1D ``float32`` F0 arrays aligned
        to ``len(wav) // hop + 1`` frames, matching ``infer_100hz`` per clip.
        """
        if not audios:
            return []
        if self._torch_net is None or len(audios) == 1:
            return [
                self.infer_100hz(a, f0_min=f0_min, f0_max=f0_max, threshold=threshold)[0]
                for a in audios
            ]

        import torch

        lo, hi = self._clamp_range(f0_min, f0_max)
        tensors = []
        sample_lens = []
        for a in audios:
            if torch.is_tensor(a):
                t = a.to(self.device, dtype=torch.float32, non_blocking=True)
            else:
                t = torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(self.device, non_blocking=True)
            if t.ndim > 1:
                t = t.mean(dim=-1)
            tensors.append(t)
            sample_lens.append(int(t.shape[0]))

        # Any very long clip (> 30s = OFFLINE_WINDOW_FRAMES) falls back cleanly to windowed infer_100hz.
        max_samples = max(sample_lens)
        if max_samples == 0 or (max_samples // self.hop) > OFFLINE_WINDOW_FRAMES:
            return [
                self.infer_100hz(a, f0_min=f0_min, f0_max=f0_max, threshold=threshold)[0]
                for a in audios
            ]

        padded_len = max(2 * self.hop, max_samples)
        batch = torch.zeros((len(tensors), padded_len), device=self.device, dtype=torch.float32)
        frame_lens = []
        for i, (t, n_s) in enumerate(zip(tensors, sample_lens)):
            if n_s > 0:
                batch[i, :n_s] = t
            frame_lens.append(max(1, n_s // self.hop))

        frame_lens_t = torch.tensor(frame_lens, device=self.device, dtype=torch.int64)
        with torch.inference_mode():
            pitch_b, conf_b = self._torch_net(batch, lo, hi, frame_lengths=frame_lens_t)
            # Vectorized silence gate on GPU: mask frames whose hop peak < SILENCE_PEAK.
            n_hop_frames = padded_len // self.hop
            hop_peaks = batch[:, : n_hop_frames * self.hop].view(len(tensors), n_hop_frames, self.hop).abs().amax(dim=-1)
            conf_b = torch.where(hop_peaks[:, : conf_b.shape[1]] < SILENCE_PEAK, torch.zeros_like(conf_b), conf_b)
            conf_b = conf_b.clamp(0.0, 1.0)
            voiced = (conf_b >= threshold) & (pitch_b >= lo) & (pitch_b <= hi)
            f0_b = torch.where(voiced, pitch_b, torch.zeros_like(pitch_b))
            f0_cpu = f0_b.detach().cpu().numpy()

        results: list[np.ndarray] = []
        for i, n_s in enumerate(sample_lens):
            n_frames = n_s // self.hop + 1
            if n_s == 0 or n_frames <= 0:
                results.append(np.zeros(max(0, n_frames), dtype=np.float32))
                continue
            valid_n = frame_lens[i]
            f0_i = f0_cpu[i, :valid_n].astype(np.float32, copy=True)
            if len(f0_i) < n_frames:
                f0_i = np.pad(f0_i, (0, n_frames - len(f0_i)))
            elif len(f0_i) > n_frames:
                f0_i = f0_i[:n_frames]
            results.append(f0_i)
        return results
