import click
import json
import os
import sys

import atexit
import subprocess


from functools import lru_cache

from rvc.lib.paths import LOGS_DIR, ROOT
from rvc.lib.process import (
    describe_exit_code,
    run_stage,
    spawn_trainer,
    stop_trainer,
)
from rvc.lib.terminal import (
    DEFAULT_CPU_THREADS,
    error,
    info,
    install_rich_print,
    print_error_panel,
    print_settings_panel,
    success,
    warning,
)

install_rich_print()

from rvc.lib.extras.prerequisites_download import (
    download_rectified_pretraineds,
    download_sovits_pretraineds,
    download_vocoder_pretraineds,
    prequisites_download_pipeline,
)
from rvc.configs.vocoders import (
    RECTIFIED_EXTRACTION,
    get_vocoder_sample_rates,
    normalize_vocoder,
)
from rvc.train.run_spec import TrainRunSpec
from rvc.lib.model_bundle import RECTIFIED_KIND, RVC_KIND, VOCODER_KIND, is_model_bundle, wrong_kind_message
from rvc.cli_options import (
    AUDIO_ANALYZER_OWN,
    BATCH_INFER_DEFAULTS,
    BATCH_INFER_OWN,
    DOWNLOAD_OWN,
    EXTRACT_OWN,
    FORMANT_OPTIONS,
    INDEX_OWN,
    INFER_DEFAULTS,
    INFER_OWN,
    MODEL_BLENDER_OWN,
    MODEL_INFORMATION_OWN,
    PREPROCESS_OWN,
    PREREQUISITES_OWN,
    RECTIFIED_EXTRACT_OWN,
    RECTIFIED_INFER_OWN,
    RECTIFIED_PREPROCESS_OWN,
    RECTIFIED_TRAIN_FLOW_OWN,
    RECTIFIED_TRAIN_VOCODER_OWN,
    TRAIN_OWN,
    TTS_DEFAULTS,
    TTS_OWN,
    apply_options,
    inference_options,
    load_voices_data,
)
from rvc.train.messages import (
    TORCH_COMPILE_MODE_CLI_HELP,
    TORCH_COMPILE_MODES,
    VOCODER_COMPILE_CLI_HELP,
)

python = sys.executable
training_process = None

voices_data = load_voices_data()
locales = list({voice["ShortName"] for voice in voices_data})


@lru_cache(maxsize=None)
def import_voice_converter():
    from rvc.infer.infer import VoiceConverter

    return VoiceConverter()


@lru_cache(maxsize=1)
def get_config():
    from rvc.configs.config import Config

    return Config()


# Infer
def model_kind_problem(checks, tag: str) -> str | None:
    """The first ``wrong_kind_message`` of ``(path, kind, submodel)`` checks,
    printed; None when every model is of the kind asked for."""
    for path, kind, submodel in checks:
        problem = wrong_kind_message(path, kind, submodel)
        if problem:
            error(problem, tag=tag)
            return problem
    return None


def run_infer_script(
    pitch: int,
    filter_radius: int,
    index_rate: float,
    volume_envelope: int,
    protect: float,
    f0_method: str,
    input_path: str,
    output_path: str,
    pth_path: str,
    index_path: str,
    split_audio: bool,
    f0_autotune: bool,
    f0_autotune_strength: float,
    clean_audio: bool,
    clean_strength: float,
    export_format: str,
    f0_file: str,
    embedder_model: str,
    formant_shifting: bool = False,
    formant_qfrency: float = 1.0,
    formant_timbre: float = 1.0,
    sid: int = 0,
    seed: int = 0,
    bundle_submodel: str = None,
    index_k: int = 8,
    index_power: float = 2.0,
    index_continuity: float = 0.5,
    silence_gate_db: float = -60.0,
    *,
    noise_scale: float = None,
):
    problem = model_kind_problem([(pth_path, RVC_KIND, bundle_submodel)], "[INFER]")
    if problem:
        return problem, None
    kwargs = {
        "audio_input_path": input_path,
        "audio_output_path": output_path,
        "model_path": pth_path,
        "index_path": index_path,
        "pitch": pitch,
        "filter_radius": filter_radius,
        "index_rate": index_rate,
        "volume_envelope": volume_envelope,
        "silence_gate_db": silence_gate_db,
        "protect": protect,
        "f0_method": f0_method,
        "pth_path": pth_path,
        "index_path": index_path,
        "split_audio": split_audio,
        "f0_autotune": f0_autotune,
        "f0_autotune_strength": f0_autotune_strength,
        "clean_audio": clean_audio,
        "clean_strength": clean_strength,
        "export_format": export_format,
        "f0_file": f0_file,
        "embedder_model": embedder_model,
        "formant_shifting": formant_shifting,
        "formant_qfrency": formant_qfrency,
        "formant_timbre": formant_timbre,
        "sid": sid,
        "seed": seed,
        "bundle_submodel": bundle_submodel,
        "index_k": index_k,
        "index_power": index_power,
        "index_continuity": index_continuity,
        "noise_scale": noise_scale,
    }
    infer_pipeline = import_voice_converter()
    infer_pipeline.convert_audio(
        **kwargs,
    )

    export_path = output_path.replace(".wav", f".{export_format.lower()}")
    if not os.path.exists(export_path):
        export_path = output_path

    return f"File {input_path} inferred successfully. Saved to: {export_path}", export_path


# Batch infer
def run_batch_infer_script(
    pitch: int,
    filter_radius: int,
    index_rate: float,
    volume_envelope: int,
    protect: float,
    f0_method: str,
    input_folder: str,
    output_folder: str,
    pth_path: str,
    index_path: str,
    split_audio: bool,
    f0_autotune: bool,
    f0_autotune_strength: float,
    clean_audio: bool,
    clean_strength: float,
    export_format: str,
    f0_file: str,
    embedder_model: str,
    formant_shifting: bool = False,
    formant_qfrency: float = 1.0,
    formant_timbre: float = 1.0,
    sid: int = 0,
    seed: int = 0,
    index_k: int = 8,
    index_power: float = 2.0,
    index_continuity: float = 0.5,
    silence_gate_db: float = -60.0,
    *,
    noise_scale: float = None,
):
    problem = model_kind_problem([(pth_path, RVC_KIND, None)], "[INFER]")
    if problem:
        return problem
    kwargs = {
        "audio_input_paths": input_folder,
        "audio_output_path": output_folder,
        "model_path": pth_path,
        "index_path": index_path,
        "pitch": pitch,
        "filter_radius": filter_radius,
        "index_rate": index_rate,
        "volume_envelope": volume_envelope,
        "silence_gate_db": silence_gate_db,
        "protect": protect,
        "f0_method": f0_method,
        "pth_path": pth_path,
        "index_path": index_path,
        "split_audio": split_audio,
        "f0_autotune": f0_autotune,
        "f0_autotune_strength": f0_autotune_strength,
        "clean_audio": clean_audio,
        "clean_strength": clean_strength,
        "export_format": export_format,
        "f0_file": f0_file,
        "embedder_model": embedder_model,
        "formant_shifting": formant_shifting,
        "formant_qfrency": formant_qfrency,
        "formant_timbre": formant_timbre,
        "sid": sid,
        "seed": seed,
        "index_k": index_k,
        "index_power": index_power,
        "index_continuity": index_continuity,
        "noise_scale": noise_scale,
    }
    infer_pipeline = import_voice_converter()
    infer_pipeline.convert_audio_batch(
        **kwargs,
    )

    return f"Files from {input_folder} inferred successfully."


# TTS
def run_tts_script(
    tts_file: str,
    tts_text: str,
    tts_voice: str,
    tts_rate: int,
    pitch: int,
    filter_radius: int,
    index_rate: float,
    volume_envelope: int,
    protect: float,
    f0_method: str,
    output_tts_path: str,
    output_rvc_path: str,
    pth_path: str,
    index_path: str,
    split_audio: bool,
    f0_autotune: bool,
    f0_autotune_strength: float,
    clean_audio: bool,
    clean_strength: float,
    export_format: str,
    f0_file: str,
    embedder_model: str,
    sid: int = 0,
    seed: int = 0,
    index_k: int = 8,
    index_power: float = 2.0,
    index_continuity: float = 0.5,
    silence_gate_db: float = -60.0,
    *,
    noise_scale: float = None,
):
    problem = model_kind_problem([(pth_path, RVC_KIND, None)], "[TTS]")
    if problem:
        return problem, None

    tts_script_path = os.path.join(ROOT, "rvc", "lib", "extras", "tts.py")

    if os.path.exists(output_tts_path) and os.path.abspath(output_tts_path).startswith(os.path.abspath("assets")):
        os.remove(output_tts_path)

    command_tts = [
        *map(
            str,
            [
                python,
                tts_script_path,
                tts_file,
                tts_text,
                tts_voice,
                tts_rate,
                output_tts_path,
            ],
        ),
    ]
    run_stage(command_tts, "Text to speech")
    infer_pipeline = import_voice_converter()
    infer_pipeline.convert_audio(
        pitch=pitch,
        filter_radius=filter_radius,
        index_rate=index_rate,
        volume_envelope=volume_envelope,
        silence_gate_db=silence_gate_db,
        protect=protect,
        f0_method=f0_method,
        audio_input_path=output_tts_path,
        audio_output_path=output_rvc_path,
        model_path=pth_path,
        index_path=index_path,
        split_audio=split_audio,
        f0_autotune=f0_autotune,
        f0_autotune_strength=f0_autotune_strength,
        clean_audio=clean_audio,
        clean_strength=clean_strength,
        export_format=export_format,
        f0_file=f0_file,
        embedder_model=embedder_model,
        sid=sid,
        seed=seed,
        formant_shifting=None,
        formant_qfrency=None,
        formant_timbre=None,
        index_k=index_k,
        index_power=index_power,
        index_continuity=index_continuity,
        noise_scale=noise_scale,
    )

    return f"Text {tts_text} synthesized successfully.", output_rvc_path.replace(
        ".wav", f".{export_format.lower()}"
    )


# Preprocess
def run_preprocess_script(
    model_name: str,
    dataset_path: str,
    sample_rate: int,
    cpu_threads: int,
    cut_preprocess: str,
    process_effects: bool,
    noise_reduction: bool,
    clean_strength: float,
    chunk_len: float,
    overlap_len: float,
    normalization_mode: str = "pre_peak_rvc",
    loading_resampling: str = "ffmpeg",
    dataset_format: str = "WAV",
    rms_norm_db: float = -16.0,
    shard_audios: bool = False,
):
    preprocess_script_path = os.path.join(ROOT, "rvc", "train", "preprocess", "preprocess.py")
    command = [
        python,
        preprocess_script_path,
        *map(
            str,
            [
                os.path.join(LOGS_DIR, model_name),
                dataset_path,
                sample_rate,
                cpu_threads,
                cut_preprocess,
                process_effects,
                noise_reduction,
                clean_strength,
                chunk_len,
                overlap_len,
                normalization_mode,
                loading_resampling,
                dataset_format,
                rms_norm_db,
                shard_audios,
            ],
        ),
    ]
    run_stage(command, "Preprocessing")
    return f"Model {model_name} preprocessed successfully."


# Extract
def run_extract_script(
    model_name: str,
    f0_method: str,
    cpu_threads: int,
    gpu: int,
    sample_rate: int,
    vocoder_arch: str,
    embedder_model: str,
    include_mutes: int = 5,
    feature_precision: str = "fp32",
    shard_features: bool = False,
):
    if vocoder_arch != RECTIFIED_EXTRACTION:
        vocoder_arch = normalize_vocoder(vocoder_arch)
        if int(sample_rate) not in get_vocoder_sample_rates(vocoder_arch):
            raise ValueError(
                f"{vocoder_arch} does not provide a configuration for {sample_rate} Hz."
            )

    model_path = os.path.join(LOGS_DIR, model_name)
    extract = os.path.join(ROOT, "rvc", "train", "extract", "extract.py")

    command_1 = [
        python,
        extract,
        *map(
            str,
            [
                model_path,
                f0_method,
                cpu_threads,
                gpu,
                sample_rate,
                vocoder_arch,
                embedder_model,
                include_mutes,
                feature_precision,
                shard_features,
            ],
        ),
    ]

    run_stage(command_1, "Extraction")

    return f"Model {model_name} extracted successfully."


# Train
def _resolve_precision(precision) -> str:
    """``auto`` -> what this machine supports; an unsupported choice falls back."""
    from rvc.configs.config import resolve_training_precision

    return resolve_training_precision(precision, warn=True)


def run_train_script(
    model_name: str,
    epoch_save_frequency: int,
    save_only_latest_net_models: bool,
    save_weight_models: bool,
    total_epoch_count: int,
    sample_rate: int,
    batch_size: int,
    gpu: int,
    use_warmup: bool,
    warmup_duration: int,
    pretrained: bool,
    cleanup: bool,
    index_algorithm: str = "Auto",
    custom_pretrained: bool = False,
    g_pretrained_path: str = None,
    d_pretrained_path: str = None,
    vocoder: str = "hifi",
    use_checkpointing: bool = False,
    precision: str = "auto",
    compile_vocoder: bool = False,
    torch_compile_mode: str = "default",
    overtrain_detector: bool = False,
    stop_on_overtrain: bool = False,
):
    global training_process

    vocoder = normalize_vocoder(vocoder)
    if int(sample_rate) not in get_vocoder_sample_rates(vocoder):
        raise ValueError(
            f"{vocoder} does not provide a configuration for {sample_rate} Hz."
        )
    if pretrained == True:
        from rvc.lib.extras.pretrained_selector import pretrained_selector

        if custom_pretrained == False:
            # A link added after the app's startup download would otherwise be
            # missed, and a missing file silently means training from scratch.
            download_vocoder_pretraineds(vocoder, int(sample_rate))
            pg, pd = pretrained_selector(str(vocoder), int(sample_rate))
        else:
            pg = g_pretrained_path if g_pretrained_path is not None else ""
            pd = d_pretrained_path if d_pretrained_path is not None else ""
    else:
        pg, pd = "", ""

    # The trainer derives the training phase from the pretrained paths, so it
    # is not passed: two fields that must agree are one field too many.
    spec = TrainRunSpec(
        model_name=model_name,
        sample_rate=int(sample_rate),
        vocoder=str(vocoder),
        total_epoch_count=int(total_epoch_count),
        epoch_save_frequency=int(epoch_save_frequency),
        batch_size=int(batch_size),
        gpus=str(gpu),
        save_only_latest_net_models=bool(save_only_latest_net_models),
        save_weight_models=bool(save_weight_models),
        cleanup=bool(cleanup),
        pretrain_g=str(pg),
        pretrain_d=str(pd),
        use_warmup=bool(use_warmup),
        warmup_duration=int(warmup_duration),
        use_checkpointing=bool(use_checkpointing),
        precision=_resolve_precision(precision),
        compile_vocoder=bool(compile_vocoder),
        torch_compile_mode=str(torch_compile_mode),
        overtrain_detector=bool(overtrain_detector),
        stop_on_overtrain=bool(stop_on_overtrain),
    )
    # Written into the run's own log directory, so it survives the process and
    # answers "what was this trained with?" long after the fact.
    spec_path = spec.save(
        os.path.join(LOGS_DIR, model_name, "run_spec.json")
    )

    train_script_path = os.path.join(ROOT, "rvc", "train", "train.py")
    command = [python, train_script_path, str(spec_path)]
    training_process = spawn_trainer(command)
    training_process.wait()
    return f"Training has been successfully completed or stopped."


# Stopping the training
def stop_train_script():
    return stop_trainer(training_process)


def _stop_training_at_exit():
    """Take the trainer down when this interface exits normally."""
    if training_process is not None and training_process.poll() is None:
        info("Interface is exiting; stopping the training run.", tag="[TRAINING]")
        stop_train_script()


atexit.register(_stop_training_at_exit)


# Rectified flow
rectified_process = None


def run_rectified_preprocess_script(model_name: str, dataset_path: str, sample_rate: int, *args, **kwargs):
    """``run_preprocess_script`` for an experiment whose rectified config is
    the shipped one for ``sample_rate``; an experiment set up at another rate
    is refused."""
    from rvc.rectified.common import load_run_config

    try:
        load_run_config(model_name, int(sample_rate))
    except ValueError as problem:
        error(str(problem), tag="[RECTIFIED]")
        return str(problem)
    return run_preprocess_script(model_name, dataset_path, int(sample_rate), *args, **kwargs)


def run_rectified_extract_script(model_name: str, f0_method: str, cpu_threads: int, gpu: int, *args, **kwargs):
    """``run_extract_script`` at the sample rate of the experiment."""
    from rvc.rectified.common import load_run_config

    sample_rate = load_run_config(model_name)["data"]["sample_rate"]
    return run_extract_script(
        model_name, f0_method, cpu_threads, gpu, sample_rate, RECTIFIED_EXTRACTION, *args, **kwargs
    )


@lru_cache(maxsize=1)
def import_rectified_converter():
    from rvc.rectified.infer import RectifiedConverter

    return RectifiedConverter()


def run_rectified_infer_script(
    input_path: str,
    output_path: str,
    flow_path: str,
    vocoder_path: str,
    sid: int = 0,
    pitch: int = 0,
    f0_method: str = "rmvpe",
    steps: int = 8,
    cfg_scale: float = 1.0,
    midpoint: bool = False,
    f0_autotune: bool = False,
    f0_autotune_strength: float = 1.0,
    seed: int = 0,
    export_format: str = "WAV",
    index_path: str = "",
    index_rate: float = 0.5,
    index_k: int = 8,
    index_power: float = 2.0,
    index_continuity: float = 0.5,
    protect: float = 0.33,
    formant_shift: float = 0.0,
    split_audio: bool = False,
    silence_gate_db: float = -60.0,
    f0_median: int = 0,
    f0_octave_fix: bool = False,
    content_context: float = 2.0,
    flow_submodel: str = "",
    match_level: bool = True,
    restore_level: bool = False,
    normalize_loudness: bool = False,
    min_loudness: float = -18.0,
    peak_limiter: bool = False,
    tension_strength: float = 1.0,
    breathiness_strength: float = 0.5,
    embedder_model: str = "",
    style_match: float = 0.5,
):
    if not vocoder_path:
        from rvc.lib.catalog import relative
        from rvc.rectified.common import default_pretrained

        vocoder_path = default_pretrained("vocoder")
        vocoder_path = relative(vocoder_path) if vocoder_path else ""
    if not flow_path or not vocoder_path:
        problem = "Pick a flow model and a vocoder model."
        error(problem, tag="[RECTIFIED]")
        return problem, None
    problem = model_kind_problem(
        [
            (flow_path, RECTIFIED_KIND, flow_submodel if is_model_bundle(flow_path) else None),
            (vocoder_path, VOCODER_KIND, None),
        ],
        "[RECTIFIED]",
    )
    if problem:
        return problem, None
    from rvc.rectified.infer import IndexOptions, PitchOptions, SamplingOptions

    written = import_rectified_converter().convert(
        input_path,
        output_path,
        flow_path,
        vocoder_path,
        sid=int(sid),
        pitch=PitchOptions(
            f0_method, int(pitch), bool(f0_autotune), float(f0_autotune_strength),
            int(f0_median), bool(f0_octave_fix),
        ),
        sampling=SamplingOptions(steps=int(steps), cfg_scale=float(cfg_scale), midpoint=bool(midpoint)),
        index=IndexOptions(
            float(index_rate), int(index_k), float(index_power), float(index_continuity), float(protect)
        ),
        index_path=index_path or "",
        seed=int(seed),
        export_format=export_format,
        formant_shift=float(formant_shift),
        tension_strength=float(tension_strength),
        breathiness_strength=float(breathiness_strength),
        split_audio=bool(split_audio),
        silence_gate_db=float(silence_gate_db),
        content_context=float(content_context),
        flow_submodel=flow_submodel or "",
        match_level=bool(match_level),
        restore_level=bool(restore_level),
        normalize_loudness=bool(normalize_loudness),
        min_loudness=float(min_loudness),
        peak_limiter=bool(peak_limiter),
        embedder_model=embedder_model or "",
        style_match=float(style_match),
    )
    if written is None:
        return "Conversion failed; see the terminal for the error.", None
    return f"File {input_path} converted successfully.", written


def unload_rectified_models():
    import_rectified_converter().unload()


def _run_rectified_trainer(script: str, spec: dict) -> str:
    global rectified_process

    from rvc.rectified.common import run_dir, vocoder_run_dir

    if script == "train_vocoder":
        model_dir = vocoder_run_dir(spec["model_name"])
    else:
        model_dir = run_dir(spec["model_name"], "flow")
    os.makedirs(model_dir, exist_ok=True)
    spec_path = os.path.join(model_dir, "run_spec.json")
    with open(spec_path, "w", encoding="utf-8") as handle:
        json.dump(spec, handle, indent=4)
    command = [python, os.path.join(ROOT, "rvc", "rectified", f"{script}.py"), spec_path]
    rectified_process = spawn_trainer(command)
    code = rectified_process.wait()
    if code != 0:
        return (
            f"Training failed ({describe_exit_code(code)}). "
            "See the terminal for the error."
        )
    return "Training has been successfully completed or stopped."


def run_rectified_vocoder_train_script(
    model_name: str,
    total_epochs: int,
    save_every: int,
    batch_size: int,
    gpu: str = "0",
    pretrained_g: str = "",
    pretrained_d: str = "",
    checkpoints: str = "latest",
    fresh: bool = False,
    precision: str = "auto",
    mel_degradation: float = 0.0,
):
    return _run_rectified_trainer(
        "train_vocoder",
        {
            "model_name": model_name,
            "total_epochs": int(total_epochs),
            "save_every": int(save_every),
            "batch_size": int(batch_size),
            "gpu": str(gpu),
            "pretrained_g": pretrained_g or "",
            "pretrained_d": pretrained_d or "",
            "checkpoints": str(checkpoints),
            "fresh": bool(fresh),
            "precision": _resolve_precision(precision),
            "mel_degradation": float(mel_degradation or 0.0),
        },
    )


def run_rectified_flow_train_script(
    model_name: str,
    total_epochs: int,
    save_every: int,
    batch_size: int,
    gpu: str = "0",
    pretrained_flow: str = "",
    vocoder: str = "",
    learning_rate: float = 0.0,
    checkpoints: str = "latest",
    fresh: bool = False,
    precision: str = "auto",
    compile: bool = False,
    torch_compile_mode: str = "default",
    feature_cache: bool = True,
    mean_flow: bool = True,
    mean_flow_two_phase: bool = False,
    flow_version: str = "v2",
):
    if pretrained_flow == "auto":
        from rvc.lib import catalog as rvc_catalog

        embedder = rvc_catalog.experiment_embedder(model_name)
        pretrained_flow = rvc_catalog.default_flow_pretrain(embedder, flow_version=flow_version)
        if not pretrained_flow:
            download_rectified_pretraineds(
                flow_version=flow_version,
                embedder=embedder,
                include_vocoder=False,
            )
            pretrained_flow = rvc_catalog.default_flow_pretrain(embedder, flow_version=flow_version)
    if not vocoder:
        # The default vocoder, as every interface picks when left empty, among
        # those that render the experiment's mel. Download Nagi-STFT on demand
        # for v2/v3 if it is not present yet.
        from rvc.lib.catalog import RECTIFIED_DEFAULT_VOCODER, relative
        from rvc.rectified.common import VOCODER_DIR, default_pretrained, load_run_config

        if str(flow_version).lower() in ("v2", "v3", "v4") and not os.path.isfile(
            os.path.join(VOCODER_DIR, RECTIFIED_DEFAULT_VOCODER)
        ):
            download_rectified_pretraineds(include_vocoder=True)
        vocoder = default_pretrained("vocoder", load_run_config(model_name)["data"])
        vocoder = relative(vocoder) if vocoder else ""
    return _run_rectified_trainer(
        "train_flow",
        {
            "model_name": model_name,
            "total_epochs": int(total_epochs),
            "save_every": int(save_every),
            "batch_size": int(batch_size),
            "gpu": str(gpu),
            "pretrained_flow": pretrained_flow or "",
            "vocoder": vocoder or "",
            "learning_rate": float(learning_rate or 0.0),
            "checkpoints": str(checkpoints),
            "fresh": bool(fresh),
            "precision": _resolve_precision(precision),
            "compile": bool(compile),
            "torch_compile_mode": str(torch_compile_mode),
            "feature_cache": bool(feature_cache),
            "mean_flow": bool(mean_flow),
            "mean_flow_two_phase": bool(mean_flow and mean_flow_two_phase),
            "flow_version": str(flow_version),
        },
    )


def stop_rectified_train_script():
    if rectified_process is None or rectified_process.poll() is not None:
        return "No rectified training process is running."
    return stop_trainer(rectified_process)


def _stop_rectified_at_exit():
    if rectified_process is not None and rectified_process.poll() is None:
        info("Interface is exiting; stopping the rectified training run.", tag="[TRAINING]")
        stop_trainer(rectified_process)


atexit.register(_stop_rectified_at_exit)


# so-vits-svc 4.1
sovits_process = None


@lru_cache(maxsize=1)
def import_sovits_converter():
    from rvc.sovits.infer import SoVitsConverter

    return SoVitsConverter()


def _run_sovits_stage(script: str, spec: dict, tag: str) -> str:
    from rvc.sovits.common import experiment_dir

    exp_dir = experiment_dir(spec["model_name"])
    os.makedirs(exp_dir, exist_ok=True)
    spec_path = os.path.join(str(exp_dir), f"{script}_spec.json")
    with open(spec_path, "w", encoding="utf-8") as handle:
        json.dump(spec, handle, indent=4)
    command = [python, os.path.join(ROOT, "rvc", "sovits", f"{script}.py"), spec_path]
    result = subprocess.run(command, stdin=subprocess.DEVNULL)
    if result.returncode != 0:
        return (
            f"so-vits-svc {script} failed ({describe_exit_code(result.returncode)}). "
            "See the terminal for the error."
        )
    return f"so-vits-svc {script} completed successfully."


def _run_sovits_trainer(script: str, spec: dict) -> str:
    global sovits_process

    from rvc.sovits.common import diffusion_dir, experiment_dir

    model_dir = diffusion_dir(spec["model_name"]) if script == "train_diff" else experiment_dir(spec["model_name"])
    os.makedirs(model_dir, exist_ok=True)
    spec_path = os.path.join(str(model_dir), f"{script}_spec.json")
    with open(spec_path, "w", encoding="utf-8") as handle:
        json.dump(spec, handle, indent=4)
    command = [python, os.path.join(ROOT, "rvc", "sovits", f"{script}.py"), spec_path]
    sovits_process = spawn_trainer(command)
    code = sovits_process.wait()
    if code != 0:
        return (
            f"so-vits-svc training failed ({describe_exit_code(code)}). "
            "See the terminal for the error."
        )
    return "so-vits-svc training has been successfully completed or stopped."


def run_sovits_preprocess_script(
    model_name: str,
    dataset_path: str,
    speech_encoder: str = "vec768l12_tta2x",
    sample_rate: int = 44100,
    cut_preprocess: str = "Smart Automatic",
    process_effects: bool = True,
    noise_reduction: bool = False,
    clean_strength: float = 0.5,
    chunk_len: float = 3.0,
    overlap_len: float = 0.36,
    normalization_mode: str = "pre_peak_rvc",
    rms_norm_db: float = -16.0,
    loading_resampling: str = "ffmpeg",
    cpu_threads: int = DEFAULT_CPU_THREADS,
    vol_aug: bool = False,
    tiny: bool = False,
    vocoder_ckpt: str = "",
):
    return _run_sovits_stage(
        "preprocess",
        {
            "model_name": model_name,
            "dataset_path": dataset_path,
            "speech_encoder": str(speech_encoder),
            "sample_rate": int(sample_rate),
            "cut_preprocess": str(cut_preprocess),
            "process_effects": bool(process_effects),
            "noise_reduction": bool(noise_reduction),
            "clean_strength": float(clean_strength),
            "chunk_len": float(chunk_len),
            "overlap_len": float(overlap_len),
            "normalization_mode": str(normalization_mode),
            "rms_norm_db": float(rms_norm_db),
            "loading_resampling": str(loading_resampling),
            "cpu_threads": int(cpu_threads),
            "vol_aug": bool(vol_aug),
            "tiny": bool(tiny),
            "vocoder_ckpt": vocoder_ckpt or "",
        },
        "[SOVITS]",
    )


def run_sovits_extract_script(
    model_name: str,
    f0_predictor: str = "rmvpe",
    speech_encoder: str = "",
    use_diff: bool = True,
    gpu: str = "0",
    cpu_threads: int = DEFAULT_CPU_THREADS,
    feature_precision: str = "fp32",
    vocoder_ckpt: str = "",
    overwrite: bool = False,
):
    if use_diff and (not vocoder_ckpt or not os.path.isfile(vocoder_ckpt)):
        from rvc.sovits.common import SOVITS_DEFAULT_VOCODER
        from rvc.lib.paths import MODELS_DIR

        default_voc = MODELS_DIR / "vocoders" / SOVITS_DEFAULT_VOCODER
        if not default_voc.is_file():
            download_sovits_pretraineds("vocoder")
    return _run_sovits_stage(
        "extract",
        {
            "model_name": model_name,
            "f0_predictor": str(f0_predictor),
            "speech_encoder": str(speech_encoder or ""),
            "use_diff": bool(use_diff),
            "gpu": str(gpu),
            "cpu_threads": int(cpu_threads),
            "feature_precision": str(feature_precision or "fp32"),
            "vocoder_ckpt": vocoder_ckpt or "",
            "overwrite": bool(overwrite),
        },
        "[SOVITS]",
    )


def run_sovits_gan_train_script(
    model_name: str,
    total_epochs: int = 500,
    save_every: int = 10,
    batch_size: int = 6,
    learning_rate: float = 0.0001,
    gpu: str = "0",
    pretrained: bool = True,
    custom_pretrained: bool = False,
    pretrained_g: str = "",
    pretrained_d: str = "",
    keep_ckpts: int = 3,
    eval_interval: int = 0,
    all_in_mem: bool = False,
    fresh: bool = False,
    precision: str = "auto",
    use_lr_final_ratio: bool = True,
    lr_final_ratio: float = 0.25,
    save_weight_models: bool = True,
):
    if pretrained:
        if custom_pretrained or pretrained_g or pretrained_d:
            pg = pretrained_g or ""
            pd = pretrained_d or ""
        else:
            from rvc.lib.catalog import relative
            from rvc.sovits.common import default_pretrained_path

            download_sovits_pretraineds("gan")
            pg = relative(default_pretrained_path("gan_g"))
            pd = relative(default_pretrained_path("gan_d"))
    else:
        pg, pd = "", ""

    return _run_sovits_trainer(
        "train_gan",
        {
            "model_name": model_name,
            "total_epochs": int(total_epochs),
            "save_every": int(save_every),
            "batch_size": int(batch_size),
            "learning_rate": float(learning_rate or 0.0),
            "gpu": str(gpu),
            "pretrained": bool(pretrained),
            "pretrained_g": pg,
            "pretrained_d": pd,
            "keep_ckpts": int(keep_ckpts),
            "eval_interval": int(eval_interval),
            "all_in_mem": bool(all_in_mem),
            "fresh": bool(fresh),
            "precision": _resolve_precision(precision),
            "use_lr_final_ratio": bool(use_lr_final_ratio),
            "lr_final_ratio": float(lr_final_ratio),
            "save_weight_models": bool(save_weight_models),
        },
    )


def run_sovits_diffusion_train_script(
    model_name: str,
    total_epochs: int = 500,
    save_every: int = 10,
    batch_size: int = 16,
    learning_rate: float = 0.0001,
    gpu: str = "0",
    pretrained: bool = True,
    custom_pretrained: bool = False,
    pretrained_diffusion: str = "",
    vocoder_ckpt: str = "",
    k_step_max: int = 0,
    duration: float = 2.0,
    keep_ckpts: int = 3,
    eval_interval: int = 0,
    cache_all_data: bool = True,
    cache_device: str = "cpu",
    save_opt: bool = False,
    fresh: bool = False,
    precision: str = "auto",
    use_lr_final_ratio: bool = True,
    lr_final_ratio: float = 0.1,
    save_weight_models: bool = True,
):
    if pretrained:
        if custom_pretrained or pretrained_diffusion:
            pre_diff = pretrained_diffusion or ""
        else:
            from rvc.lib.catalog import relative
            from rvc.sovits.common import default_pretrained_path

            download_sovits_pretraineds("diffusion")
            pre_diff = relative(default_pretrained_path("diffusion"))
    else:
        pre_diff = ""

    if not vocoder_ckpt or not os.path.isfile(vocoder_ckpt):
        from rvc.lib.paths import MODELS_DIR
        from rvc.sovits.common import SOVITS_DEFAULT_VOCODER

        if not (MODELS_DIR / "vocoders" / SOVITS_DEFAULT_VOCODER).is_file():
            download_sovits_pretraineds("vocoder")

    return _run_sovits_trainer(
        "train_diff",
        {
            "model_name": model_name,
            "total_epochs": int(total_epochs),
            "save_every": int(save_every),
            "batch_size": int(batch_size),
            "learning_rate": float(learning_rate or 0.0),
            "gpu": str(gpu),
            "pretrained": bool(pretrained),
            "pretrained_diffusion": pre_diff,
            "vocoder_ckpt": vocoder_ckpt or "",
            "k_step_max": int(k_step_max),
            "duration": float(duration),
            "keep_ckpts": int(keep_ckpts),
            "eval_interval": int(eval_interval),
            "cache_all_data": bool(cache_all_data),
            "cache_device": str(cache_device),
            "save_opt": bool(save_opt),
            "fresh": bool(fresh),
            "precision": _resolve_precision(precision),
            "use_lr_final_ratio": bool(use_lr_final_ratio),
            "lr_final_ratio": float(lr_final_ratio),
            "save_weight_models": bool(save_weight_models),
        },
    )


def run_sovits_index_script(model_name: str, mode: str = "index", n_clusters: int = 10000):
    return _run_sovits_stage(
        "train_index",
        {"model_name": model_name, "mode": str(mode), "n_clusters": int(n_clusters)},
        "[SOVITS]",
    )


def stop_sovits_train_script():
    if sovits_process is None or sovits_process.poll() is not None:
        return "No so-vits-svc training process is running."
    return stop_trainer(sovits_process)


def _stop_sovits_at_exit():
    if sovits_process is not None and sovits_process.poll() is None:
        info("Interface is exiting; stopping the so-vits-svc training run.", tag="[TRAINING]")
        stop_trainer(sovits_process)


atexit.register(_stop_sovits_at_exit)


def run_sovits_infer_script(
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
):
    written = import_sovits_converter().convert(
        input_path=input_path,
        output_path=output_path,
        model_path=model_path or "",
        config_path=config_path or "",
        speaker=speaker or "",
        pitch=int(pitch),
        f0_method=str(f0_method),
        speech_encoder=str(speech_encoder or ""),
        mode=str(mode),
        diffusion_model_path=diffusion_model_path or "",
        diffusion_config_path=diffusion_config_path or "",
        k_step=int(k_step),
        diff_method=str(diff_method),
        diff_speedup=int(diff_speedup),
        second_encoding=bool(second_encoding),
        auto_predict_f0=bool(auto_predict_f0),
        noice_scale=float(noice_scale),
        cluster_model_path=cluster_model_path or "",
        cluster_infer_ratio=float(cluster_infer_ratio),
        feature_retrieval=bool(feature_retrieval),
        nsf_hifigan_enhance=bool(nsf_hifigan_enhance),
        enhancer_adaptive_key=int(enhancer_adaptive_key),
        loudness_envelope_adjustment=float(loudness_envelope_adjustment),
        split_audio=bool(split_audio),
        silence_gate_db=float(silence_gate_db),
        cr_threshold=float(cr_threshold),
        export_format=str(export_format),
    )
    if written is None:
        return "so-vits-svc conversion failed; see the terminal for the error.", None
    return f"File {input_path} converted successfully. Saved to: {written}", written


def unload_sovits_models():
    import_sovits_converter().unload()


# Index
def list_experiment_speakers(model_name: str):
    """Speaker ids with extracted features in ``logs/<model_name>/``.

    Imported lazily: the module reaches faiss and scikit-learn at import time,
    and this is called to populate a dropdown.
    """
    from rvc.train.process.extract_index import available_speakers

    return available_speakers(os.path.join(LOGS_DIR, model_name))


def run_index_script(
    model_name: str, index_algorithm: str, index_metric: str = "l2",
    index_speaker: int | str | None = None,
):
    index_script_path = os.path.join(ROOT, "rvc", "train", "process", "extract_index.py")
    # "all" travels as a word rather than as an empty argument, which a shell
    # can drop and which would otherwise be read back as speaker 0.
    speaker = "all" if index_speaker in (None, "", "all") else str(int(index_speaker))
    command = [
        python,
        index_script_path,
        os.path.join(LOGS_DIR, model_name),
        index_algorithm,
        index_metric,
        speaker,
    ]

    # Checked, because it has not always succeeded: the script's ``rvc.``
    # import failed under the subprocess's sys.path and this reported success
    # regardless, so a missing index looked like a working one.
    result = subprocess.run(command, stdin=subprocess.DEVNULL)
    if result.returncode != 0:
        return (
            f"Index generation for {model_name} failed "
            f"({describe_exit_code(result.returncode)}). "
            "See the terminal for the traceback."
        )
    return f"Index file for {model_name} generated successfully."


# Model information
def run_model_information_script(pth_path: str):
    from rvc.train.process.model_information import model_information

    # Loading the checkpoint is not free, so read it once and render the same
    # text the caller gets back.
    information = model_information(pth_path)
    print_settings_panel(
        (line.split(": ", 1) for line in information.splitlines() if ": " in line),
        title=os.path.basename(pth_path),
    )
    return information


# Model blender
def run_model_blender_script(
    model_name: str, pth_path_1: str, pth_path_2: str, ratio: float
):
    from rvc.train.process.model_blender import model_blender

    message, model_blended = model_blender(model_name, pth_path_1, pth_path_2, ratio)
    return message, model_blended


# Tensorboard
def run_tensorboard_script():
    from rvc.lib.extras.launch_tensorboard import launch_tensorboard_pipeline

    launch_tensorboard_pipeline()


# Download
def run_download_script(model_link: str):
    from rvc.lib.extras.model_download import DownloadError, model_download_pipeline

    # Checked, like run_index_script: this used to report success whatever the
    # pipeline returned, so a failed download looked like a finished one.
    try:
        folder = model_download_pipeline(model_link)
    except DownloadError as error:
        return f"Model download failed: {error}"
    return f"Model downloaded to {os.path.relpath(folder)}."


# Prerequisites
def run_prerequisites_script(
    pretraineds_hifigan: bool,
    models: bool,
    exe: bool,
):
    prequisites_download_pipeline(
        pretraineds_hifigan,
        models,
        exe,
    )
    return "Prerequisites installed successfully."


# Audio analyzer
def run_audio_analyzer_script(
    input_path: str, save_plot_path: str = "logs/audio_analysis.png"
):
    from rvc.lib.extras.analyzer import analyze_audio

    audio_info, plot_path = analyze_audio(input_path, save_plot_path)
    print_settings_panel(
        (line.split(": ", 1) for line in str(audio_info).splitlines() if ": " in line),
        title=os.path.basename(input_path),
    )
    success(f"Plot saved at '{plot_path}'.", tag="[ANALYZE]")
    return audio_info, plot_path


# Parse arguments
# =====================================================================
# Command line interface
# =====================================================================
# Options shared by several commands are declared once in rvc/cli_options.py
# and applied with @apply_options.  The previous argparse layer repeated them
# per subparser, which let the accepted ranges drift apart between commands.


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
def cli():
    """Command line interface for the RVC fork."""


@cli.command("infer")
@apply_options(INFER_OWN, inference_options(INFER_DEFAULTS), FORMANT_OPTIONS)
def infer(**kwargs):
    """Run inference on a single audio file."""
    _message, written = run_infer_script(**kwargs)
    if written is None:
        raise SystemExit(1)


@cli.command("batch_infer")
@apply_options(BATCH_INFER_OWN, inference_options(BATCH_INFER_DEFAULTS), FORMANT_OPTIONS)
def batch_infer(**kwargs):
    """Run inference on every audio file in a folder."""
    if model_kind_problem([(kwargs["pth_path"], RVC_KIND, None)], "[INFER]"):
        raise SystemExit(1)
    run_batch_infer_script(**kwargs)


@cli.command("tts")
@apply_options(TTS_OWN, inference_options(TTS_DEFAULTS))
def tts(**kwargs):
    """Synthesize speech with edge-tts and convert it."""
    _message, written = run_tts_script(**kwargs)
    if written is None:
        raise SystemExit(1)


@cli.command("preprocess")
@apply_options(PREPROCESS_OWN)
def preprocess(**kwargs):
    """Preprocess a dataset for training."""
    # run_preprocess_script names this argument differently from its flag:
    # the flag is --noise_reduction_strength, the parameter is clean_strength.
    kwargs["clean_strength"] = kwargs.pop("noise_reduction_strength")
    run_preprocess_script(**kwargs)


@cli.command("extract")
@apply_options(EXTRACT_OWN)
def extract(**kwargs):
    """Extract features and F0 from a preprocessed dataset."""
    run_extract_script(**kwargs)


@cli.command("train")
@apply_options(TRAIN_OWN)
def train(**kwargs):
    """Train a model."""
    run_train_script(**kwargs)


@cli.command("rectified_preprocess")
@apply_options(RECTIFIED_PREPROCESS_OWN)
def rectified_preprocess(**kwargs):
    """Preprocess a dataset for the rectified-flow recipe."""
    kwargs["clean_strength"] = kwargs.pop("noise_reduction_strength")
    kwargs["sample_rate"] = int(kwargs["sample_rate"])
    run_rectified_preprocess_script(**kwargs)


@cli.command("rectified_extract")
@apply_options(RECTIFIED_EXTRACT_OWN)
def rectified_extract(**kwargs):
    """Extract features and F0 for the rectified-flow recipe, at the
    experiment's sample rate."""
    run_rectified_extract_script(**kwargs)


@cli.command("rectified_train_flow")
@apply_options(RECTIFIED_TRAIN_FLOW_OWN)
def rectified_train_flow(**kwargs):
    """Train the rectified-flow voice model on an extracted experiment."""
    run_rectified_flow_train_script(**kwargs)


@cli.command("rectified_train_vocoder")
@apply_options(RECTIFIED_TRAIN_VOCODER_OWN)
def rectified_train_vocoder(**kwargs):
    """Train a rectified-flow vocoder on an extracted experiment."""
    run_rectified_vocoder_train_script(**kwargs)


@cli.command("rectified_infer")
@apply_options(RECTIFIED_INFER_OWN)
def rectified_infer(**kwargs):
    """Convert one audio file with a rectified-flow model and vocoder."""
    message, written = run_rectified_infer_script(**kwargs)
    print(message)
    if written is None:
        raise SystemExit(1)


@cli.command("sovits_preprocess")
@click.option("--model_name", required=True)
@click.option("--dataset_path", required=True)
@click.option("--speech_encoder", default="vec768l12_tta2x", show_default=True)
@click.option("--sample_rate", type=int, default=44100, show_default=True)
@click.option("--cut_preprocess", default="Smart Automatic", show_default=True)
@click.option("--process_effects", type=bool, default=True, show_default=True)
@click.option("--noise_reduction", type=bool, default=False, show_default=True)
@click.option("--clean_strength", type=float, default=0.5, show_default=True)
@click.option("--chunk_len", type=float, default=3.0, show_default=True)
@click.option("--overlap_len", type=float, default=0.36, show_default=True)
@click.option("--normalization_mode", default="pre_peak_rvc", show_default=True)
@click.option("--rms_norm_db", type=float, default=-16.0, show_default=True)
@click.option("--loading_resampling", default="ffmpeg", show_default=True)
@click.option("--vol_aug", type=bool, default=False, show_default=True)
@click.option("--tiny", type=bool, default=False, show_default=True)
@click.option("--cpu_threads", type=int, default=DEFAULT_CPU_THREADS, show_default=True)
def sovits_preprocess(**kwargs):
    """Preprocess a dataset for so-vits-svc 4.1 (using Classic RVC's preprocessing pipeline)."""
    print(run_sovits_preprocess_script(**kwargs))


@cli.command("sovits_extract")
@click.option("--model_name", required=True)
@click.option("--f0_predictor", default="rmvpe", show_default=True)
@click.option("--speech_encoder", default="", show_default=True)
@click.option("--use_diff", type=bool, default=True, show_default=True)
@click.option("--gpu", default="0", show_default=True)
@click.option("--cpu_threads", type=int, default=DEFAULT_CPU_THREADS, show_default=True)
@click.option("--feature_precision", type=click.Choice(["fp32", "fp16", "int8"]), default="fp32", show_default=True)
def sovits_extract(**kwargs):
    """Extract ContentVec, F0, spec, volume and diffusion mels for so-vits-svc 4.1."""
    print(run_sovits_extract_script(**kwargs))


@cli.command("sovits_train_gan")
@click.option("--model_name", required=True)
@click.option("--total_epochs", type=int, default=500, show_default=True)
@click.option("--save_every", type=int, default=10, show_default=True)
@click.option("--batch_size", type=int, default=6, show_default=True)
@click.option("--learning_rate", type=float, default=0.0001, show_default=True)
@click.option("--gpu", default="0", show_default=True)
@click.option("--pretrained", type=bool, default=True, show_default=True)
@click.option("--custom_pretrained", type=bool, default=False, show_default=True)
@click.option("--pretrained_g", default="")
@click.option("--pretrained_d", default="")
@click.option("--fresh", type=bool, default=False)
@click.option("--precision", default="auto", show_default=True)
@click.option("--use_lr_final_ratio", type=bool, default=True, show_default=True)
@click.option("--lr_final_ratio", type=float, default=0.25, show_default=True)
@click.option("--save_weight_models", type=bool, default=True, show_default=True)
def sovits_train_gan(**kwargs):
    """Train so-vits-svc 4.1 GAN model."""
    print(run_sovits_gan_train_script(**kwargs))


@cli.command("sovits_train_diffusion")
@click.option("--model_name", required=True)
@click.option("--total_epochs", type=int, default=500, show_default=True)
@click.option("--save_every", type=int, default=10, show_default=True)
@click.option("--batch_size", type=int, default=16, show_default=True)
@click.option("--learning_rate", type=float, default=0.0001, show_default=True)
@click.option("--gpu", default="0", show_default=True)
@click.option("--pretrained", type=bool, default=True, show_default=True)
@click.option("--custom_pretrained", type=bool, default=False, show_default=True)
@click.option("--pretrained_diffusion", default="")
@click.option("--k_step_max", type=int, default=0, show_default=True)
@click.option("--fresh", type=bool, default=False)
@click.option("--precision", default="auto", show_default=True)
@click.option("--use_lr_final_ratio", type=bool, default=True, show_default=True)
@click.option("--lr_final_ratio", type=float, default=0.1, show_default=True)
@click.option("--save_weight_models", type=bool, default=True, show_default=True)
def sovits_train_diffusion(**kwargs):
    """Train so-vits-svc 4.1 Shallow / Full Diffusion model."""
    print(run_sovits_diffusion_train_script(**kwargs))


@cli.command("sovits_infer")
@click.option("--input_path", required=True)
@click.option("--output_path", required=True)
@click.option("--model_path", default="")
@click.option("--config_path", default="")
@click.option("--speaker", default="")
@click.option("--pitch", type=int, default=0, show_default=True)
@click.option("--f0_method", default="rmvpe", show_default=True)
@click.option("--speech_encoder", type=click.Choice(["auto", "vec768l12_tta2x", "vec768l12"]), default="auto", show_default=True)
@click.option("--mode", type=click.Choice(["gan", "shallow_diffusion", "only_diffusion"]), default="gan", show_default=True)
@click.option("--diffusion_model_path", default="")
@click.option("--diffusion_config_path", default="")
@click.option("--k_step", type=int, default=100, show_default=True)
@click.option("--split_audio", type=bool, default=False, show_default=True)
@click.option("--silence_gate_db", type=float, default=-60.0, show_default=True)
@click.option("--export_format", default="WAV", show_default=True)
def sovits_infer(**kwargs):
    """Run so-vits-svc 4.1 inference."""
    message, written = run_sovits_infer_script(**kwargs)
    print(message)
    if written is None:
        raise SystemExit(1)


@cli.command("index")
@apply_options(INDEX_OWN)
def index(**kwargs):
    """Build the FAISS index for a trained model."""
    run_index_script(**kwargs)


@cli.command("model_information")
@apply_options(MODEL_INFORMATION_OWN)
def model_information(**kwargs):
    """Print the metadata stored in a .pth file."""
    run_model_information_script(**kwargs)


@cli.command("model_blender")
@apply_options(MODEL_BLENDER_OWN)
def model_blender(**kwargs):
    """Blend two models into one."""
    run_model_blender_script(**kwargs)


@cli.command("tensorboard")
def tensorboard():
    """Launch TensorBoard."""
    run_tensorboard_script()


@cli.command("download")
@apply_options(DOWNLOAD_OWN)
def download(**kwargs):
    """Download a model from a link."""
    from rvc.lib.extras.model_download import DownloadError, model_download_pipeline

    try:
        model_download_pipeline(kwargs["model_link"])
    except DownloadError:
        raise SystemExit(1)  # the pipeline has printed why


@cli.command("prerequisites")
@apply_options(PREREQUISITES_OWN)
def prerequisites(**kwargs):
    """Download the prerequisite models and executables."""
    run_prerequisites_script(**kwargs)


@cli.command("audio_analyzer")
@apply_options(AUDIO_ANALYZER_OWN)
def audio_analyzer(**kwargs):
    """Analyze an audio file and print a report."""
    run_audio_analyzer_script(**kwargs)


def main():
    try:
        cli.main(standalone_mode=False)
    except click.ClickException as error:
        error.show()
        sys.exit(error.exit_code)
    except click.Abort:
        print("Aborted.")
        sys.exit(1)
    except Exception as error:
        import traceback

        print_error_panel(
            error,
            title="Command failed",
            details=traceback.format_exc(),
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
