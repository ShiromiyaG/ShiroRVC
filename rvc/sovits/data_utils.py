import os
import random

import numpy as np
import torch
import torch.utils.data

from rvc.sovits import utils
from rvc.sovits.modules.mel_processing import spectrogram_torch
from rvc.sovits.utils import load_filepaths_and_text, load_wav_to_torch

# import h5py


"""Multi speaker version"""


class TextAudioSpeakerLoader(torch.utils.data.Dataset):
    """
        1) loads audio, speaker_id, text pairs
        2) normalizes text and converts them to sequences of integers
        3) computes spectrograms from audio files.
    """

    def __init__(self, audiopaths, hparams, all_in_mem: bool = False, vol_aug: bool = True):
        self.audiopaths = load_filepaths_and_text(audiopaths)
        self.hparams = hparams
        self.max_wav_value = hparams.data.max_wav_value
        self.sampling_rate = hparams.data.sampling_rate
        self.filter_length = hparams.data.filter_length
        self.hop_length = hparams.data.hop_length
        self.win_length = hparams.data.win_length
        self.unit_interpolate_mode = hparams.data.unit_interpolate_mode
        self.sampling_rate = hparams.data.sampling_rate
        self.use_sr = hparams.train.use_sr
        self.spec_len = hparams.train.max_speclen
        self.spk_map = hparams.spk
        self.vol_emb = hparams.model.vol_embedding
        self.vol_aug = hparams.train.vol_aug and vol_aug
        random.seed(1234)
        random.shuffle(self.audiopaths)
        
        self.all_in_mem = all_in_mem
        if self.all_in_mem:
            self.cache = [self.get_audio(p[0]) for p in self.audiopaths]
        self.lengths = self._estimate_lengths()

    def _estimate_lengths(self):
        """Estimate frame lengths without decoding audio for length bucketing."""
        if self.all_in_mem:
            return [int(item[0].shape[1]) for item in self.cache]
        bytes_per_frame = max(1, 2 * int(self.hop_length))
        out = []
        for entry in self.audiopaths:
            try:
                sz = os.path.getsize(entry[0])
                out.append(max(1, sz // bytes_per_frame))
            except OSError:
                out.append(256)
        return out

    def get_audio(self, filename):
        filename = filename.replace("\\", "/")
        audio, sampling_rate = load_wav_to_torch(filename)
        if sampling_rate != self.sampling_rate:
            raise ValueError(
                "Sample Rate not match. Expect {} but got {} from {}".format(
                    self.sampling_rate, sampling_rate, filename))
        audio_norm = audio / self.max_wav_value
        audio_norm = audio_norm.unsqueeze(0)

        spk = os.path.basename(os.path.dirname(filename))
        spk = torch.LongTensor([self.spk_map[spk]])

        f0, uv = np.load(filename + ".f0.npy", allow_pickle=True)

        f0 = torch.FloatTensor(np.array(f0, dtype=float))
        uv = torch.FloatTensor(np.array(uv, dtype=float))

        from rvc.lib.feature_io import load_soft_tensor

        c = load_soft_tensor(filename + ".soft.pt")
        c = utils.repeat_expand_2d(c.squeeze(0), f0.shape[0], mode=self.unit_interpolate_mode)
        if self.vol_emb:
            volume_path = filename + ".vol.npy"
            volume = np.load(volume_path)
            volume = torch.from_numpy(volume).float()
        else:
            volume = None

        audio_frames = audio_norm.size(-1) // self.hop_length
        lmin = min(c.size(-1), audio_frames, f0.size(0))
        c, f0, uv = c[:, :lmin], f0[:lmin], uv[:lmin]
        audio_norm = audio_norm[:, : lmin * self.hop_length]
        if volume is not None:
            volume = volume[:lmin]
        min_frames = max(2, self.hparams.train.segment_size // self.hop_length + 1)
        if lmin < min_frames:
            pad = min_frames - lmin
            c = torch.nn.functional.pad(c, (0, pad))
            f0 = torch.nn.functional.pad(f0, (0, pad))
            uv = torch.nn.functional.pad(uv, (0, pad))
            audio_norm = torch.nn.functional.pad(audio_norm, (0, pad * self.hop_length))
            if volume is not None:
                volume = torch.nn.functional.pad(volume, (0, pad))
        return c, f0, audio_norm, spk, uv, volume

    def random_slice(self, c, f0, audio_norm, spk, uv, volume):
        n_frames = c.shape[1]
        if n_frames > 800:
            start = random.randint(0, n_frames - 800)
            end = start + 790
            c, f0, uv = c[:, start:end], f0[start:end], uv[start:end]
            audio_norm = audio_norm[:, start * self.hop_length : end * self.hop_length]
            if volume is not None:
                volume = volume[start:end]

        if random.choice([True, False]) and self.vol_aug and volume is not None:
            max_amp = float(torch.max(torch.abs(audio_norm))) + 1e-5
            max_shift = min(1, np.log10(1 / max_amp))
            log10_vol_shift = random.uniform(-1, max_shift)
            audio_norm = audio_norm * (10 ** log10_vol_shift)
            volume = volume * (10 ** log10_vol_shift)

        # Compute linear STFT spectrogram on-the-fly (matching Classic RVC, no .spec.pt on disk)
        spec = spectrogram_torch(
            audio_norm,
            self.filter_length,
            self.sampling_rate,
            self.hop_length,
            self.win_length,
            center=False,
        ).squeeze(0)
        lmin = min(c.size(-1), spec.size(-1), f0.size(0))
        if lmin != c.size(-1) or lmin != spec.size(-1):
            spec, c, f0, uv = spec[:, :lmin], c[:, :lmin], f0[:lmin], uv[:lmin]
            audio_norm = audio_norm[:, : lmin * self.hop_length]
            if volume is not None:
                volume = volume[:lmin]
        return c, f0, spec, audio_norm, spk, uv, volume

    def __getitem__(self, index):
        if self.all_in_mem:
            return self.random_slice(*self.cache[index])
        else:
            return self.random_slice(*self.get_audio(self.audiopaths[index][0]))

    def __len__(self):
        return len(self.audiopaths)


class TextAudioCollate:

    def __call__(self, batch):
        batch = [b for b in batch if b is not None]

        input_lengths, ids_sorted_decreasing = torch.sort(
            torch.LongTensor([x[0].shape[1] for x in batch]),
            dim=0, descending=True)

        max_c_len = max([x[0].size(1) for x in batch])
        max_wav_len = max([x[3].size(1) for x in batch])

        lengths = torch.LongTensor(len(batch))

        c_padded = torch.FloatTensor(len(batch), batch[0][0].shape[0], max_c_len)
        f0_padded = torch.FloatTensor(len(batch), max_c_len)
        spec_padded = torch.FloatTensor(len(batch), batch[0][2].shape[0], max_c_len)
        wav_padded = torch.FloatTensor(len(batch), 1, max_wav_len)
        spkids = torch.LongTensor(len(batch), 1)
        uv_padded = torch.FloatTensor(len(batch), max_c_len)
        volume_padded = torch.FloatTensor(len(batch), max_c_len)

        c_padded.zero_()
        spec_padded.zero_()
        f0_padded.zero_()
        wav_padded.zero_()
        uv_padded.zero_()
        volume_padded.zero_()

        for i in range(len(ids_sorted_decreasing)):
            row = batch[ids_sorted_decreasing[i]]

            c = row[0]
            c_padded[i, :, :c.size(1)] = c
            lengths[i] = c.size(1)

            f0 = row[1]
            f0_padded[i, :f0.size(0)] = f0

            spec = row[2]
            spec_padded[i, :, :spec.size(1)] = spec

            wav = row[3]
            wav_padded[i, :, :wav.size(1)] = wav

            spkids[i, 0] = row[4]

            uv = row[5]
            uv_padded[i, :uv.size(0)] = uv
            volume = row[6]
            if volume is not None:
                volume_padded[i, :volume.size(0)] = volume
            else :
                volume_padded = None
        return c_padded, f0_padded, spec_padded, wav_padded, spkids, lengths, uv_padded, volume_padded


class BucketBatchSampler(torch.utils.data.Sampler):
    """Group similarly sized clips into batches to cut padding waste.

    Works for both single-GPU and distributed (DDP) training without dropping
    clips outside fixed boundary ranges.
    """

    def __init__(
        self,
        lengths,
        batch_size: int,
        num_replicas: int = 1,
        rank: int = 0,
        shuffle: bool = True,
        drop_last: bool = True,
        boundaries=None,
    ):
        self.lengths = list(lengths)
        self.batch_size = max(1, int(batch_size))
        self.num_replicas = max(1, int(num_replicas))
        self.rank = int(rank)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self.epoch = 0
        self.boundaries = list(boundaries) if boundaries is not None else [
            64, 112, 160, 208, 256, 304, 384, 480, 640, 800,
        ]
        self._buckets = self._build_buckets()
        self._batches = self._make_batches(seed=0)

    def _bucket_id(self, length: int) -> int:
        for idx, bound in enumerate(self.boundaries):
            if length <= bound:
                return idx
        return len(self.boundaries)

    def _build_buckets(self):
        buckets = [[] for _ in range(len(self.boundaries) + 1)]
        for idx, length in enumerate(self.lengths):
            buckets[self._bucket_id(length)].append(idx)
        return [b for b in buckets if b]

    def _make_batches(self, seed: int):
        rng = random.Random(seed)
        batches = []
        leftover = []
        step = self.batch_size * self.num_replicas
        for bucket in self._buckets:
            ids = list(bucket)
            if self.shuffle:
                rng.shuffle(ids)
            full_end = (len(ids) // step) * step
            for i in range(0, full_end, step):
                batches.append(ids[i : i + step])
            leftover.extend(ids[full_end:])
        if leftover:
            # Sort remaining clips by length so mixed-bucket leftovers stay tight.
            leftover.sort(key=lambda idx: self.lengths[idx])
            full_end = (len(leftover) // step) * step
            for i in range(0, full_end, step):
                batches.append(leftover[i : i + step])
            rem = leftover[full_end:]
            if rem and not self.drop_last and self.num_replicas == 1:
                batches.append(rem)
        if not batches and self.lengths:
            batches.append(list(range(min(len(self.lengths), self.batch_size))))
        if self.shuffle:
            rng.shuffle(batches)
        if self.num_replicas == 1:
            return batches
        return [
            b[self.rank * self.batch_size : (self.rank + 1) * self.batch_size]
            for b in batches
        ]

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self):
        self._batches = self._make_batches(seed=1234 + self.epoch)
        return iter(self._batches)

    def __len__(self):
        return len(self._batches)
