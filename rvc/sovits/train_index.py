"""Build the FAISS feature retrieval index (``feature_and_index.pkl``) and/or
KMeans cluster model (``kmeans_10000.pt``) for a so-vits-svc 4.1 experiment.

Usage: ``python rvc/sovits/train_index.py <spec.json>``
"""

from __future__ import annotations

import json
import os
import pickle
import sys

sys.path.append(os.getcwd())

import numpy as np
import torch
from sklearn.cluster import MiniBatchKMeans

from rvc.lib.terminal import info, success
from rvc.sovits.common import dataset_dir, experiment_dir, gan_config_path
from rvc.sovits.utils import get_hparams_from_file, train_index as build_spk_index

TAG = "[SOVITS-INDEX]"


def build_feature_index(model_name: str) -> str:
    cfg = gan_config_path(model_name)
    if not cfg.is_file():
        raise FileNotFoundError(f"Missing {cfg}; preprocess and extract features first.")
    hps = get_hparams_from_file(str(cfg))
    root_dir = str(dataset_dir(model_name))
    out_path = str(experiment_dir(model_name) / "feature_and_index.pkl")
    result = {}
    for spk_name, spk_id in hps.spk.items():
        info(f"Building FAISS feature index for speaker '{spk_name}' (id={spk_id})...", tag=TAG)
        result[int(spk_id)] = build_spk_index(spk_name, root_dir)
    with open(out_path, "wb") as fh:
        pickle.dump(result, fh)
    success(f"Saved feature retrieval index to {out_path}.", tag=TAG)
    return out_path


def build_kmeans_cluster(model_name: str, n_clusters: int = 10000) -> str:
    cfg = gan_config_path(model_name)
    if not cfg.is_file():
        raise FileNotFoundError(f"Missing {cfg}; preprocess and extract features first.")
    hps = get_hparams_from_file(str(cfg))
    root_dir = str(dataset_dir(model_name))
    out_path = str(experiment_dir(model_name) / f"kmeans_{n_clusters}.pt")
    checkpoint = {}
    for spk_name in hps.spk.keys():
        spk_dir = os.path.join(root_dir, spk_name)
        softs = sorted(os.path.join(spk_dir, f) for f in os.listdir(spk_dir) if f.endswith(".wav.soft.pt"))
        if not softs:
            raise FileNotFoundError(f"No .wav.soft.pt files for speaker '{spk_name}' in {spk_dir}.")
        from rvc.lib.feature_io import load_soft_tensor

        feats = np.concatenate(
            [load_soft_tensor(p)[0].transpose(-1, -2).numpy() for p in softs],
            axis=0,
        ).astype(np.float32)
        k = min(int(n_clusters), max(1, feats.shape[0]))
        info(f"Training KMeans (k={k}) for speaker '{spk_name}' over {feats.shape[0]} frames...", tag=TAG)
        km = MiniBatchKMeans(n_clusters=k, batch_size=4096, random_state=1234, n_init="auto").fit(feats)
        checkpoint[spk_name] = {
            "n_features_in_": int(km.n_features_in_),
            "_n_threads": 1,
            "cluster_centers_": km.cluster_centers_.astype(np.float32),
        }
    torch.save(checkpoint, out_path)
    success(f"Saved KMeans cluster model to {out_path}.", tag=TAG)
    return out_path


def main(spec_path: str) -> None:
    with open(spec_path, encoding="utf-8") as fh:
        spec = json.load(fh)
    mode = spec.get("mode", "index")
    model_name = spec["model_name"]
    if mode in ("index", "both"):
        build_feature_index(model_name)
    if mode in ("cluster", "both"):
        build_kmeans_cluster(model_name, int(spec.get("n_clusters", 10000)))


if __name__ == "__main__":
    main(sys.argv[1])
