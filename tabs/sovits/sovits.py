"""Gradio tab for so-vits-svc 4.1: Inference (GAN / Shallow Diffusion / Pure Diffusion)
and Training (Preprocess, Feature Extraction, GAN, Diffusion, Retrieval/Cluster)."""

from __future__ import annotations

import os
from multiprocessing import cpu_count

import gradio as gr

from core import (
    run_sovits_diffusion_train_script,
    run_sovits_extract_script,
    run_sovits_gan_train_script,
    run_sovits_index_script,
    run_sovits_infer_script,
    run_sovits_preprocess_script,
    stop_sovits_train_script,
    unload_sovits_models,
)
from rvc.configs.config import get_gpu_info, get_number_of_gpus, get_training_precision
from rvc.lib import catalog
from rvc.lib.i18n import _
from rvc.lib.terminal import DEFAULT_CPU_THREADS
from rvc.sovits.common import (
    DEFAULT_SPEECH_ENCODER,
    DIFFUSION_SAMPLERS,
    F0_PREDICTORS,
    INFER_SPEECH_ENCODERS,
    SPEECH_ENCODERS,
    default_nsf_hifigan_path,
    guess_diffusion_for,
    guess_retrieval_for,
    list_cluster_or_index,
    list_diffusion_models,
    list_experiments,
    list_gan_models,
    list_pretrained,
    read_speakers_for_model,
)
from tabs.inference.inference import EXPORT_FORMATS, save_to_wav, save_to_wav2
from tabs.train.descs import (
    AUDIO_FILE_SLICING_INFO,
    NORMALIZATION_INFO,
    PITCH_EXTRACTION_INFO,
    PREPROCESS_RMS_VALUE_INFO,
    RESAMPLER_INFO,
)

TRAINING_STARTED = (
    "Training started. Epoch, step and loss progress is shown in the terminal window."
)


def _first(items):
    return items[0] if items else None


def sovits_inference_tab():
    gan_models = list_gan_models()
    diff_models = list_diffusion_models()
    retrievals = list_cluster_or_index()

    first_gan = _first(gan_models) or ""
    first_diff, _diff_cfg = guess_diffusion_for(first_gan)
    if not first_diff:
        first_diff = _first(diff_models) or ""
    first_ret, first_is_fr = guess_retrieval_for(first_gan)
    initial_speakers = (
        read_speakers_for_model(first_gan, "gan")
        or read_speakers_for_model(first_diff, "diffusion")
    )

    with gr.Column():
        mode = gr.Radio(
            label=_("Inference Mode"),
            info=_(
                "GAN uses the VITS/NSF-HiFiGAN model only. Shallow Diffusion refines the GAN output "
                "with the 4.1 diffusion model (k_step). Pure Diffusion runs the diffusion model alone."
            ),
            choices=[
                (_("So-VITS GAN"), "gan"),
                (_("Shallow Diffusion (GAN + Diffusion)"), "shallow_diffusion"),
                (_("Pure Diffusion"), "only_diffusion"),
            ],
            value="gan",
            interactive=True,
        )
        with gr.Row():
            gan_model = gr.Dropdown(
                label=_("GAN Model (G_*.pth)"),
                info=_("Trained so-vits-svc 4.1 generator checkpoint (config is embedded automatically)."),
                choices=gan_models,
                value=first_gan or None,
                interactive=True,
                allow_custom_value=True,
            )
            diff_model = gr.Dropdown(
                label=_("Diffusion Model (model_*.pt)"),
                info=_("Required for Shallow Diffusion and Pure Diffusion (config is embedded automatically)."),
                choices=diff_models,
                value=first_diff or None,
                interactive=True,
                allow_custom_value=True,
            )
        with gr.Row():
            speaker = gr.Dropdown(
                label=_("Speaker"),
                info=_("Target speaker name read from the checkpoint."),
                choices=initial_speakers,
                value=_first(initial_speakers),
                interactive=True,
                allow_custom_value=True,
            )
            cluster_file = gr.Dropdown(
                label=_("Retrieval Index / Cluster File"),
                info=_("Optional feature_and_index.pkl (FAISS) or kmeans_*.pt."),
                choices=retrievals,
                value=first_ret or None,
                interactive=True,
                allow_custom_value=True,
            )
        with gr.Row():
            unload_button = gr.Button(_("Unload models"))
            refresh_button = gr.Button(_("Refresh models and audios"))

    with gr.Column():
        upload_audio = gr.Audio(label=_("Upload Audio"), type="filepath", editable=False)
        audio_paths = catalog.list_audios()
        audio = gr.Dropdown(
            label=_("Select Audio Input"),
            info=_("Audio file to convert."),
            choices=audio_paths,
            value=_first(audio_paths) or "",
            interactive=True,
            allow_custom_value=True,
        )

    with gr.Tabs(elem_classes=["rvc-settings-tabs"]):
        with gr.Tab(_("Pitch & Voice")):
            with gr.Row():
                pitch = gr.Slider(
                    minimum=-24,
                    maximum=24,
                    step=1,
                    value=0,
                    label=_("Pitch Shift (semitones)"),
                    interactive=True,
                )
                f0_method = gr.Radio(
                    label=_("F0 Predictor"),
                    choices=list(F0_PREDICTORS),
                    value="rmvpe",
                    interactive=True,
                )
            with gr.Row():
                infer_speech_encoder = gr.Radio(
                    label=_("Embedder Model"),
                    info=_(
                        "auto uses the encoder stored in the checkpoint; vec768l12_tta2x runs 2x TTA "
                        "ContentVec at 100 Hz; vec768l12 runs standard 50 Hz ContentVec."
                    ),
                    choices=list(INFER_SPEECH_ENCODERS),
                    value="auto",
                    interactive=True,
                )
            with gr.Row():
                auto_predict_f0 = gr.Checkbox(
                    label=_("Auto Predict F0"),
                    info=_("Useful for speech; leave OFF for singing."),
                    value=False,
                    interactive=True,
                )
                noice_scale = gr.Slider(
                    minimum=0.0,
                    maximum=1.0,
                    step=0.05,
                    value=0.4,
                    label=_("Noise Scale"),
                    interactive=True,
                )
                loudness_adj = gr.Slider(
                    minimum=0.0,
                    maximum=1.0,
                    step=0.05,
                    value=1.0,
                    label=_("Loudness Envelope Adjustment"),
                    info=_("1.0 keeps output loudness; lower values follow input loudness."),
                    interactive=True,
                )

        with gr.Tab(_("Diffusion & Enhancer")):
            with gr.Row():
                k_step = gr.Slider(
                    minimum=10,
                    maximum=1000,
                    step=10,
                    value=100,
                    label=_("Shallow Diffusion k_step"),
                    info=_("Higher values rely more on the diffusion model."),
                    interactive=True,
                )
                diff_speedup = gr.Slider(
                    minimum=1,
                    maximum=100,
                    step=1,
                    value=10,
                    label=_("Diffusion Speedup"),
                    info=_("Sampling acceleration factor (10 = 10x faster)."),
                    interactive=True,
                )
                diff_method = gr.Dropdown(
                    label=_("Diffusion Sampler"),
                    choices=list(DIFFUSION_SAMPLERS),
                    value="dpm-solver++",
                    interactive=True,
                )
            with gr.Row():
                second_encoding = gr.Checkbox(
                    label=_("Second Encoding"),
                    info=_("Re-encode GAN audio with ContentVec before shallow diffusion."),
                    value=False,
                    interactive=True,
                )
                nsf_enhance = gr.Checkbox(
                    label=_("NSF-HiFiGAN Enhancer"),
                    info=_("Enhances GAN-only output (automatically off during diffusion)."),
                    value=False,
                    interactive=True,
                )
                enhancer_key = gr.Slider(
                    minimum=-12,
                    maximum=12,
                    step=1,
                    value=0,
                    label=_("Enhancer Adaptive Key"),
                    interactive=True,
                )

        with gr.Tab(_("Retrieval & Slicing")):
            with gr.Row():
                cluster_ratio = gr.Slider(
                    minimum=0.0,
                    maximum=1.0,
                    step=0.05,
                    value=0.0,
                    label=_("Retrieval / Cluster Ratio"),
                    info=_("0 disables feature retrieval / KMeans."),
                    interactive=True,
                )
                feature_retrieval = gr.Checkbox(
                    label=_("Feature Retrieval (FAISS)"),
                    info=_("Checked for feature_and_index.pkl; unchecked for kmeans_*.pt."),
                    value=first_is_fr or True,
                    interactive=True,
                )
            with gr.Row():
                split_audio = gr.Checkbox(
                    label=_("Split Audio"),
                    info=_("Split input at silence regions (same RVC pipeline as Classic RVC / Rectified)."),
                    value=False,
                    interactive=True,
                )
                silence_gate_db = gr.Slider(
                    minimum=-120,
                    maximum=0,
                    step=1,
                    value=-60,
                    label=_("Silence Gate"),
                    info=_(
                        "Fade the output out where the input is quieter than this, in dBFS. "
                        "Silence has no level for the content encoder, so the model fills it with hiss. -120 turns the gate off."
                    ),
                    interactive=True,
                )

        with gr.Tab(_("Output")):
            output_path = gr.Textbox(
                label=_("Output Path"),
                placeholder=os.path.join("assets", "audios", "filename_sovits_output.wav"),
                info=_("Optional output path. Empty saves into assets/audios."),
                value="",
                interactive=True,
            )
            export_format = gr.Radio(
                label=_("Export Format"),
                choices=EXPORT_FORMATS,
                value="WAV",
                interactive=True,
            )

    convert_button = gr.Button(_("Convert"), variant="primary")
    with gr.Row():
        output_info = gr.Textbox(label=_("Output Information"), interactive=False)
        output_audio = gr.Audio(label=_("Export Audio"))

    def convert(
        audio_in, out_path, m_mode, g_model, d_model, spk,
        p_shift, f0_m, sp_enc, auto_f0, n_scale, loud_adj, k_s, d_speed, d_meth,
        sec_enc, enh, enh_key, ret_file, ret_ratio, feat_ret, sp_aud, s_gate, exp_fmt,
    ):
        if not audio_in:
            return _("Pick an audio file to convert."), None
        if m_mode != "only_diffusion" and not g_model:
            return _("Pick a so-vits-svc GAN model (G_*.pth)."), None
        if m_mode in ("shallow_diffusion", "only_diffusion") and not d_model:
            return _("Pick a so-vits-svc diffusion model (model_*.pt)."), None
        if not out_path or not out_path.strip():
            out_path = catalog.default_output_path(audio_in)
        elif os.path.isdir(out_path):
            out_path = os.path.join(out_path, os.path.basename(catalog.default_output_path(audio_in)))
        return run_sovits_infer_script(
            input_path=audio_in,
            output_path=out_path,
            model_path=g_model or "",
            config_path="",
            speaker=spk or "",
            pitch=p_shift,
            f0_method=f0_m,
            speech_encoder=sp_enc or "auto",
            mode=m_mode,
            diffusion_model_path=d_model or "",
            diffusion_config_path="",
            k_step=k_s,
            diff_method=d_meth,
            diff_speedup=d_speed,
            second_encoding=sec_enc,
            auto_predict_f0=auto_f0,
            noice_scale=n_scale,
            cluster_model_path=ret_file or "",
            cluster_infer_ratio=ret_ratio,
            feature_retrieval=feat_ret,
            nsf_hifigan_enhance=enh,
            enhancer_adaptive_key=enh_key,
            loudness_envelope_adjustment=loud_adj,
            split_audio=sp_aud,
            silence_gate_db=s_gate,
            export_format=exp_fmt,
        )

    def refresh():
        return (
            gr.update(choices=list_gan_models()),
            gr.update(choices=list_diffusion_models()),
            gr.update(choices=list_cluster_or_index()),
            gr.update(choices=catalog.list_audios()),
        )

    def on_gan_change(path):
        d_m, _diff_cfg = guess_diffusion_for(path)
        ret, is_fr = guess_retrieval_for(path)
        spks = read_speakers_for_model(path, "gan")
        return (
            gr.update(value=d_m) if d_m else gr.update(),
            gr.update(choices=spks, value=spks[0] if spks else None),
            gr.update(value=ret) if ret else gr.update(),
            gr.update(value=is_fr) if ret else gr.update(),
        )

    def on_diff_change(path):
        spks = read_speakers_for_model(path, "diffusion")
        return gr.update(choices=spks, value=spks[0] if spks else None) if spks else gr.update()

    refresh_lists = [gan_model, diff_model, cluster_file, audio]
    refresh_button.click(fn=refresh, inputs=[], outputs=refresh_lists)
    unload_button.click(fn=unload_sovits_models, inputs=[], outputs=[])
    gan_model.change(
        fn=on_gan_change,
        inputs=[gan_model],
        outputs=[diff_model, speaker, cluster_file, feature_retrieval],
        show_progress="hidden",
    )
    diff_model.change(fn=on_diff_change, inputs=[diff_model], outputs=[speaker], show_progress="hidden")
    upload_audio.upload(fn=save_to_wav2, inputs=[upload_audio], outputs=[audio, output_path])
    upload_audio.stop_recording(fn=save_to_wav, inputs=[upload_audio], outputs=[audio, output_path])
    convert_button.click(
        fn=convert,
        inputs=[
            audio, output_path, mode, gan_model, diff_model, speaker,
            pitch, f0_method, infer_speech_encoder, auto_predict_f0, noice_scale, loudness_adj, k_step, diff_speedup,
            diff_method, second_encoding, nsf_enhance, enhancer_key, cluster_file, cluster_ratio,
            feature_retrieval, split_audio, silence_gate_db, export_format,
        ],
        outputs=[output_info, output_audio],
    )
    return refresh, refresh_lists


def sovits_training_tab():
    with gr.Row(equal_height=True):
        model_name = gr.Dropdown(
            label=_("Model Name"),
            info=_("Experiment stored under logs/<name>/sovits."),
            choices=list_experiments(),
            value="example-sovits-model",
            interactive=True,
            allow_custom_value=True,
            scale=4,
        )
        refresh_button = gr.Button(_("Refresh"), scale=1)

    with gr.Accordion(_("CPU / GPU settings"), open=False):
        with gr.Row():
            cpu_threads = gr.Slider(
                1, min(cpu_count(), 192), DEFAULT_CPU_THREADS, step=1,
                label=_("CPU Threads"), interactive=True,
            )
            gpu = gr.Textbox(
                label=_("GPU ID"),
                info=_("GPU IDs separated by '-' (e.g. 0 or 0-1)."),
                value=str(get_number_of_gpus()),
                interactive=True,
            )
            gr.Textbox(label=_("GPU Information"), value=get_gpu_info(), interactive=False)

    with gr.Tab(f"1. {_('Preprocessing')}"):
        dataset_path = gr.Dropdown(
            label=_("Dataset Path"),
            info=_("Folder with speaker subfolders (dataset/<spk>/*.wav or 0_spk/) or audio files directly inside."),
            choices=catalog.list_dataset_folders(),
            allow_custom_value=True,
            interactive=True,
        )
        with gr.Row(elem_classes=["rvc-preprocess-options"]):
            with gr.Column(min_width=0):
                loading_resampling = gr.Radio(
                    label=_("Resampling & Loading Handler"),
                    info=_(RESAMPLER_INFO),
                    choices=["ffmpeg", "librosa"],
                    value="ffmpeg",
                    interactive=True,
                )
            with gr.Column(min_width=0):
                normalization_mode = gr.Radio(
                    label=_("Loudness Normalization"),
                    info=_(NORMALIZATION_INFO),
                    choices=["none", "post_peak", "pre_peak_rvc", "pre_loudness"],
                    value="pre_peak_rvc",
                    interactive=True,
                )
            with gr.Column(min_width=0):
                sample_rate = gr.Radio(
                    label=_("Sampling Rate"),
                    choices=[44100],
                    value=44100,
                    interactive=True,
                )
        with gr.Row():
            rms_norm_db = gr.Slider(
                -24.0, -3.0, -16.0, step=1.0,
                label=_("Target Level (LUFS)"),
                info=_(PREPROCESS_RMS_VALUE_INFO),
                interactive=True,
                visible=False,
            )
        with gr.Row():
            cut_preprocess = gr.Radio(
                label=_("Audio cutting"),
                info=_(AUDIO_FILE_SLICING_INFO),
                choices=["Skip", "Simple", "Automatic", "New Automatic", "Smart Automatic"],
                value="Smart Automatic",
                interactive=True,
            )
        with gr.Row():
            chunk_len = gr.Slider(
                0.5, 30.0, 3.0, step=0.1,
                label=_("Chunk length (sec)"),
                info=_("Chunk length for Simple cutting."),
                interactive=True,
            )
            overlap_len = gr.Slider(
                0.0, 0.42, 0.36, step=0.01,
                label=_("Overlap length"),
                info=_("Overlap between Simple chunks, in seconds."),
                interactive=True,
            )
        with gr.Row():
            process_effects = gr.Checkbox(
                label=_("DC / high-pass filtering"),
                info=_("Remove DC offset and low-frequency noise."),
                value=True,
                interactive=True,
            )
            noise_reduction = gr.Checkbox(
                label=_("Noise Reduction"),
                info=_("Apply spectral-gating noise reduction."),
                value=False,
                interactive=True,
            )
        clean_strength = gr.Slider(
            minimum=0.0, maximum=1.0, value=0.5,
            label=_("Noise Reduction Strength"),
            info=_("Higher values apply stronger cleanup."),
            visible=False,
            interactive=True,
        )
        with gr.Accordion(_("so-vits-svc 4.1 options"), open=False):
            with gr.Row():
                vol_aug = gr.Checkbox(
                    label=_("Volume Embedding & Augmentation"),
                    info=_("Enable so-vits-svc 4.1 loudness embedding (vol_aug)."),
                    value=False,
                    interactive=True,
                )
                tiny = gr.Checkbox(
                    label=_("So-VITS Tiny"),
                    info=_("Smaller model config (filter_channels=512)."),
                    value=False,
                    interactive=True,
                )
            vocoder_ckpt = gr.Textbox(
                label=_("NSF-HiFiGAN Vocoder (for Diffusion)"),
                info=_("ShiroRVC pc_nsf_hifigan_44.1k_hop512_128bin_vocoder.pth (auto-downloaded if missing) or OpenVPI nsf_hifigan/model."),
                value=default_nsf_hifigan_path(),
                interactive=True,
            )

        normalization_mode.change(
            fn=lambda mode: gr.update(visible=mode == "pre_loudness"),
            inputs=[normalization_mode],
            outputs=[rms_norm_db],
            show_progress="hidden",
        )
        noise_reduction.change(
            fn=lambda enabled: gr.update(visible=bool(enabled)),
            inputs=[noise_reduction],
            outputs=[clean_strength],
            show_progress="hidden",
        )

        preprocess_btn = gr.Button(_("Preprocess Dataset"), variant="primary")
        preprocess_out = gr.Textbox(label=_("Output Information"), interactive=False, max_lines=6)

    with gr.Tab(f"2. {_('Feature Extraction')}"):
        with gr.Row():
            f0_predictor = gr.Radio(
                label=_("Pitch extraction algorithm"),
                info=_(PITCH_EXTRACTION_INFO),
                choices=list(F0_PREDICTORS),
                value="rmvpe",
                interactive=True,
            )
            speech_encoder = gr.Radio(
                label=_("Speech Encoder"),
                info=_("vec768l12_tta2x (default) runs 2x TTA ContentVec at 100 Hz (same feature space as vec768l12 pretrains)."),
                choices=list(SPEECH_ENCODERS),
                value=DEFAULT_SPEECH_ENCODER,
                interactive=True,
            )
        with gr.Row():
            feature_precision = gr.Radio(
                label=_("Feature Precision"),
                info=_("How the extracted embeddings are stored (fp32 keeps retrieval index crisp; fp16 halves disk size; int8 halves it again via per-channel quantization)."),
                choices=["fp32", "fp16", "int8"],
                value="fp32",
                interactive=True,
            )
            use_diff = gr.Checkbox(
                label=_("Extract Diffusion Mels & Augmented Mels"),
                info=_("Required to train the 4.1 Shallow/Full Diffusion model."),
                value=True,
                interactive=True,
            )
            overwrite_feats = gr.Checkbox(
                label=_("Overwrite Existing Features"),
                value=False,
                interactive=True,
            )
        extract_btn = gr.Button(_("Extract Features"), variant="primary")
        extract_out = gr.Textbox(label=_("Output Information"), interactive=False, max_lines=6)

        preprocess_btn.click(
            fn=run_sovits_preprocess_script,
            inputs=[
                model_name, dataset_path, speech_encoder, sample_rate,
                cut_preprocess, process_effects, noise_reduction, clean_strength,
                chunk_len, overlap_len, normalization_mode, rms_norm_db,
                loading_resampling, cpu_threads, vol_aug, tiny, vocoder_ckpt,
            ],
            outputs=[preprocess_out],
        )
        extract_btn.click(
            fn=run_sovits_extract_script,
            inputs=[
                model_name, f0_predictor, speech_encoder, use_diff,
                gpu, cpu_threads, feature_precision, vocoder_ckpt, overwrite_feats,
            ],
            outputs=[extract_out],
        )

    with gr.Tab(f"3. {_('Train GAN (4.1)')}"):
        gr.Markdown(_("Trains the so-vits-svc 4.1 VITS/NSF-HiFiGAN generator & discriminator (`G_*.pth` / `D_*.pth`)."))
        with gr.Row():
            gan_batch = gr.Slider(1, 64, 6, step=1, label=_("Batch Size"), interactive=True)
            gan_save = gr.Slider(1, 200, 10, step=1, label=_("Save Every N Epochs"), interactive=True)
            gan_epochs = gr.Slider(1, 10000, 500, step=1, label=_("Total Epochs"), interactive=True)
        with gr.Row():
            gan_lr = gr.Number(label=_("Learning Rate"), value=0.0001, minimum=0.0, interactive=True)
            gan_use_final_lr = gr.Checkbox(
                label=_("Final LR Ratio"),
                info=_("Decay LR to the final ratio by the last epoch (same schedule as Classic RVC / Rectified). Off uses fixed lr_decay."),
                value=True,
                interactive=True,
            )
            gan_final_lr_ratio = gr.Slider(
                0.01, 1.0, 0.25, step=0.01,
                label=_("Final LR Ratio Value"),
                info=_("Target fraction of the base LR at the final epoch (0.25 matches Classic RVC)."),
                interactive=True,
            )
        gan_use_final_lr.change(
            fn=lambda enabled: gr.update(visible=bool(enabled)),
            inputs=[gan_use_final_lr],
            outputs=[gan_final_lr_ratio],
            show_progress="hidden",
        )
        with gr.Row():
            gan_keep = gr.Slider(0, 20, 3, step=1, label=_("Keep Last N Checkpoints (0 = all)"), interactive=True)
            gan_eval_steps = gr.Number(label=_("Eval/Save Every N Steps (0 = epoch only)"), value=0, minimum=0, interactive=True)
        gr.Markdown(f"#### {_('Starting point')}")
        with gr.Row():
            with gr.Column(min_width=0):
                gan_pretrained = gr.Checkbox(
                    label=_("Pretrained"),
                    info=_(
                        "Use the default so-vits-svc 4.1 GAN pretrains (G_0.pth / D_0.pth in "
                        "rvc/models/pretraineds/sovits, auto-downloaded if missing)."
                    ),
                    value=True,
                    interactive=True,
                )
            with gr.Column(min_width=0):
                gan_custom_pretrained = gr.Checkbox(
                    label=_("Custom Pretrained"),
                    info=_("Pick custom G and D pretrained files."),
                    value=False,
                    interactive=True,
                )
            with gr.Column(min_width=0):
                gan_fresh = gr.Checkbox(label=_("Fresh Training"), value=False, interactive=True)
        with gr.Row():
            pretrained_g = gr.Dropdown(
                label=_("Custom Pretrained G (G_0.pth)"),
                choices=list_pretrained("gan_g"),
                value=None,
                interactive=True,
                allow_custom_value=True,
                visible="hidden",
            )
            pretrained_d = gr.Dropdown(
                label=_("Custom Pretrained D (D_0.pth)"),
                choices=list_pretrained("gan_d"),
                value=None,
                interactive=True,
                allow_custom_value=True,
                visible="hidden",
            )

        def _sync_gan_pre(use_pre, use_custom):
            show_custom = bool(use_pre) and bool(use_custom)
            return (
                gr.update(visible=bool(use_pre)),
                gr.update(visible=show_custom),
                gr.update(visible=show_custom),
            )

        for cb in (gan_pretrained, gan_custom_pretrained):
            cb.change(
                fn=_sync_gan_pre,
                inputs=[gan_pretrained, gan_custom_pretrained],
                outputs=[gan_custom_pretrained, pretrained_g, pretrained_d],
                show_progress="hidden",
            )

        with gr.Row():
            gan_save_small = gr.Checkbox(
                label=_("Save weight models"),
                info=_("Also export compact FP16 inference-only model (<name>_<e>e_<s>s.pth, without enc_q or optimizer), like Classic RVC."),
                value=True,
                interactive=True,
            )
            gan_all_in_mem = gr.Checkbox(label=_("Cache Dataset in RAM (all_in_mem)"), value=False, interactive=True)
        with gr.Row():
            gan_start = gr.Button(_("Start GAN Training"), variant="primary")
            gan_stop = gr.Button(_("Stop Training"), variant="stop")
        gan_out = gr.Textbox(label=_("Output Information"), interactive=False, max_lines=6)

        def start_gan(
            name, epochs, save, batch, lr, use_final_lr, final_lr_ratio, gpu_ids,
            use_pre, use_custom, pg, pd, keep, eval_i, save_small, mem, fresh,
        ):
            if use_pre and use_custom and not (pg or pd):
                return _("Pick custom pretrained G/D files, or turn off Custom Pretrained.")
            return run_sovits_gan_train_script(
                model_name=name,
                total_epochs=epochs,
                save_every=save,
                batch_size=batch,
                learning_rate=lr,
                gpu=gpu_ids,
                pretrained=bool(use_pre),
                custom_pretrained=bool(use_custom),
                pretrained_g=(pg or "") if use_custom else "",
                pretrained_d=(pd or "") if use_custom else "",
                keep_ckpts=keep,
                eval_interval=eval_i,
                all_in_mem=mem,
                fresh=fresh,
                precision=get_training_precision(),
                use_lr_final_ratio=bool(use_final_lr),
                lr_final_ratio=float(final_lr_ratio),
                save_weight_models=bool(save_small),
            )

        gan_start.click(fn=lambda: TRAINING_STARTED, inputs=[], outputs=[gan_out], show_progress="hidden").then(
            fn=start_gan,
            inputs=[
                model_name, gan_epochs, gan_save, gan_batch, gan_lr, gan_use_final_lr, gan_final_lr_ratio, gpu,
                gan_pretrained, gan_custom_pretrained, pretrained_g, pretrained_d,
                gan_keep, gan_eval_steps, gan_save_small, gan_all_in_mem, gan_fresh,
            ],
            outputs=[gan_out],
            show_progress="hidden",
        )
        gan_stop.click(fn=stop_sovits_train_script, inputs=[], outputs=[gan_out], show_progress="hidden")

    with gr.Tab(f"4. {_('Train Diffusion (4.1)')}"):
        gr.Markdown(_("Trains the so-vits-svc 4.1 Shallow / Full Diffusion model (`diffusion/model_*.pt`)."))
        with gr.Row():
            diff_batch = gr.Slider(1, 128, 16, step=1, label=_("Batch Size"), interactive=True)
            diff_save = gr.Slider(1, 200, 10, step=1, label=_("Save Every N Epochs"), interactive=True)
            diff_epochs = gr.Slider(1, 100000, 500, step=1, label=_("Total Epochs"), interactive=True)
        with gr.Row():
            diff_lr = gr.Number(label=_("Learning Rate"), value=0.0001, minimum=0.0, interactive=True)
            diff_use_final_lr = gr.Checkbox(
                label=_("Final LR Ratio"),
                info=_("Cosine-decay LR to the final ratio by the last epoch (same schedule as Rectified). Off uses fixed StepLR."),
                value=True,
                interactive=True,
            )
            diff_final_lr_ratio = gr.Slider(
                0.01, 1.0, 0.1, step=0.01,
                label=_("Final LR Ratio Value"),
                info=_("Target fraction of the base LR at the final epoch (0.1 matches Rectified)."),
                interactive=True,
            )
        diff_use_final_lr.change(
            fn=lambda enabled: gr.update(visible=bool(enabled)),
            inputs=[diff_use_final_lr],
            outputs=[diff_final_lr_ratio],
            show_progress="hidden",
        )
        with gr.Row():
            k_step_max = gr.Slider(
                0, 1000, 0, step=10,
                label=_("k_step_max (0 = Full 1000-step Diffusion)"),
                info=_("Set e.g. 100–400 for Shallow Diffusion only, or 0 for both Shallow and Pure Diffusion."),
                interactive=True,
            )
            diff_duration = gr.Slider(0.5, 5.0, 2.0, step=0.5, label=_("Segment Duration (s)"), interactive=True)
        gr.Markdown(f"#### {_('Starting point')}")
        with gr.Row():
            with gr.Column(min_width=0):
                diff_pretrained = gr.Checkbox(
                    label=_("Pretrained"),
                    info=_(
                        "Use the default so-vits-svc 4.1 Diffusion pretrain (model_0.pt in "
                        "rvc/models/pretraineds/sovits, auto-downloaded if missing)."
                    ),
                    value=True,
                    interactive=True,
                )
            with gr.Column(min_width=0):
                diff_custom_pretrained = gr.Checkbox(
                    label=_("Custom Pretrained"),
                    info=_("Pick a custom Diffusion pretrained file."),
                    value=False,
                    interactive=True,
                )
            with gr.Column(min_width=0):
                diff_fresh = gr.Checkbox(label=_("Fresh Training"), value=False, interactive=True)
        with gr.Row():
            pretrained_diff = gr.Dropdown(
                label=_("Custom Pretrained Diffusion (model_0.pt)"),
                choices=list_pretrained("diffusion"),
                value=None,
                interactive=True,
                allow_custom_value=True,
                visible="hidden",
            )

        def _sync_diff_pre(use_pre, use_custom):
            return (
                gr.update(visible=bool(use_pre)),
                gr.update(visible=bool(use_pre) and bool(use_custom)),
            )

        for cb in (diff_pretrained, diff_custom_pretrained):
            cb.change(
                fn=_sync_diff_pre,
                inputs=[diff_pretrained, diff_custom_pretrained],
                outputs=[diff_custom_pretrained, pretrained_diff],
                show_progress="hidden",
            )

        with gr.Row():
            diff_keep = gr.Slider(0, 20, 3, step=1, label=_("Keep Last N Checkpoints"), interactive=True)
            diff_eval_steps = gr.Number(label=_("Eval/Save Every N Steps (0 = epoch only)"), value=0, minimum=0, interactive=True)
        with gr.Row():
            diff_save_small = gr.Checkbox(
                label=_("Save weight models"),
                info=_("Also export compact FP16 inference-only model (<name>_diff_<e>e_<s>s.pt, without optimizer), like Classic RVC."),
                value=True,
                interactive=True,
            )
            diff_cache = gr.Checkbox(label=_("Cache All Data in Memory"), value=True, interactive=True)
            diff_cache_dev = gr.Radio(label=_("Cache Device"), choices=["cpu", "cuda"], value="cpu", interactive=True)
            diff_save_opt = gr.Checkbox(label=_("Save Optimizer in Checkpoints"), value=False, interactive=True)
        with gr.Row():
            diff_start = gr.Button(_("Start Diffusion Training"), variant="primary")
            diff_stop = gr.Button(_("Stop Training"), variant="stop")
        diff_out = gr.Textbox(label=_("Output Information"), interactive=False, max_lines=6)

        def start_diff(
            name, epochs, save, batch, lr, use_final_lr, final_lr_ratio, gpu_ids,
            use_pre, use_custom, pre_d, v_ckpt, kmax,
            dur, keep, eval_i, save_small, cache_all, cache_dev, save_opt, fresh,
        ):
            if use_pre and use_custom and not pre_d:
                return _("Pick a custom pretrained diffusion model, or turn off Custom Pretrained.")
            return run_sovits_diffusion_train_script(
                model_name=name,
                total_epochs=epochs,
                save_every=save,
                batch_size=batch,
                learning_rate=lr,
                gpu=gpu_ids,
                pretrained=bool(use_pre),
                custom_pretrained=bool(use_custom),
                pretrained_diffusion=(pre_d or "") if use_custom else "",
                vocoder_ckpt=v_ckpt or "",
                k_step_max=kmax,
                duration=dur,
                keep_ckpts=keep,
                eval_interval=eval_i,
                cache_all_data=cache_all,
                cache_device=cache_dev,
                save_opt=save_opt,
                fresh=fresh,
                precision=get_training_precision(),
                use_lr_final_ratio=bool(use_final_lr),
                lr_final_ratio=float(final_lr_ratio),
                save_weight_models=bool(save_small),
            )

        diff_start.click(fn=lambda: TRAINING_STARTED, inputs=[], outputs=[diff_out], show_progress="hidden").then(
            fn=start_diff,
            inputs=[
                model_name, diff_epochs, diff_save, diff_batch, diff_lr, diff_use_final_lr, diff_final_lr_ratio, gpu,
                diff_pretrained, diff_custom_pretrained, pretrained_diff, vocoder_ckpt, k_step_max, diff_duration,
                diff_keep, diff_eval_steps, diff_save_small, diff_cache, diff_cache_dev, diff_save_opt, diff_fresh,
            ],
            outputs=[diff_out],
            show_progress="hidden",
        )
        diff_stop.click(fn=stop_sovits_train_script, inputs=[], outputs=[diff_out], show_progress="hidden")

    with gr.Tab(f"5. {_('Retrieval / Cluster')}"):
        gr.Markdown(_("Build FAISS feature retrieval (`feature_and_index.pkl`) and/or KMeans cluster (`kmeans_10000.pt`)."))
        with gr.Row():
            idx_mode = gr.Radio(
                label=_("Build Mode"),
                choices=[(_("FAISS Feature Index"), "index"), (_("KMeans Cluster"), "cluster"), (_("Both"), "both")],
                value="index",
                interactive=True,
            )
            n_clusters = gr.Number(label=_("KMeans Clusters"), value=10000, minimum=10, interactive=True)
        idx_btn = gr.Button(_("Build Retrieval / Cluster"), variant="primary")
        idx_out = gr.Textbox(label=_("Output Information"), interactive=False, max_lines=6)
        idx_btn.click(fn=run_sovits_index_script, inputs=[model_name, idx_mode, n_clusters], outputs=[idx_out])

    def refresh():
        return (
            gr.update(choices=list_experiments()),
            gr.update(choices=catalog.list_dataset_folders()),
            gr.update(choices=list_pretrained("gan_g")),
            gr.update(choices=list_pretrained("gan_d")),
            gr.update(choices=list_pretrained("diffusion")),
        )

    list_outputs = [model_name, dataset_path, pretrained_g, pretrained_d, pretrained_diff]
    refresh_button.click(fn=refresh, inputs=[], outputs=list_outputs)
    return refresh, list_outputs


def sovits_tab(tab=None):
    with gr.Tab(_("Inference")):
        refresh_infer, infer_lists = sovits_inference_tab()
    with gr.Tab(_("Training")):
        refresh_train, train_lists = sovits_training_tab()
    if tab is not None:
        tab.select(
            fn=lambda: (*refresh_infer(), *refresh_train()),
            inputs=[],
            outputs=[*infer_lists, *train_lists],
            show_progress="hidden",
        )
