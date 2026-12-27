"""Integrated so-vits-svc 4.1 backend for ShiroRVC.

Public entrypoints:
- :class:`SoVitsConverter` — GAN, Shallow Diffusion, and Pure Diffusion inference
- :func:`preprocess_dataset` — 44.1 kHz resampling/slicing + config generation
- :func:`extract_features` — ContentVec / Spin v2, F0, spec, volume, diffusion mels
- :func:`build_feature_index`, :func:`build_kmeans_cluster` — retrieval/cluster builders
"""

from rvc.sovits.common import (
    DEFAULT_SAMPLE_RATE,
    DEFAULT_SPEECH_ENCODER,
    DIFFUSION_SAMPLERS,
    ENCODER_DIMS,
    F0_PREDICTORS,
    SOVITS_DEFAULT_PRETRAINS,
    SOVITS_DEFAULT_VOCODER,
    SOVITS_LOGS_DIR,
    SOVITS_PRETRAIN_DIR,
    SOVITS_SUBDIR,
    SPEECH_ENCODERS,
    DotDict,
    default_nsf_hifigan_path,
    default_pretrained,
    default_pretrained_path,
    load_yaml_config,
    save_yaml_config,
)

__all__ = [
    "DEFAULT_SAMPLE_RATE",
    "DEFAULT_SPEECH_ENCODER",
    "DIFFUSION_SAMPLERS",
    "ENCODER_DIMS",
    "F0_PREDICTORS",
    "SOVITS_DEFAULT_PRETRAINS",
    "SOVITS_DEFAULT_VOCODER",
    "SOVITS_LOGS_DIR",
    "SOVITS_PRETRAIN_DIR",
    "SOVITS_SUBDIR",
    "SPEECH_ENCODERS",
    "DotDict",
    "default_nsf_hifigan_path",
    "default_pretrained",
    "default_pretrained_path",
    "load_yaml_config",
    "save_yaml_config",
]
