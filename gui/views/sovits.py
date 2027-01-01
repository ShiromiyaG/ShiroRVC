"""so-vits-svc 4.1: Inference (GAN / Shallow Diffusion / Pure Diffusion)
and Training (Preprocess, Extraction, GAN, Diffusion, Retrieval/Cluster)."""

from __future__ import annotations

import os

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import QHBoxLayout, QTabWidget, QVBoxLayout, QWidget

from ..i18n import _, N_
from ..services import catalog, paths
from ..widgets.audio import AudioPlayer
from ..widgets.forms import (
    Card,
    Collapsible,
    Field,
    PathPicker,
    SearchableCombo,
    SliderSpin,
    TabPage,
    Toggle,
    danger_button,
    fit_to_current_tab,
    ghost_button,
    primary_button,
)
from ..widgets.progress import TrainingProgress, progress_button
from .base import Page
from .inference import _AUDIO_FILTER, _input_suggestions, _remember_input, save_copy
from .training import _DEFAULT_CPU_THREADS, _MAX_CPU_THREADS, apply_precision_support

_EXPORT_EXTENSIONS = {"wav", "mp3", "flac", "ogg", "m4a"}


def _combo(items: list[str], value: str | None = None) -> SearchableCombo:
    combo = SearchableCombo(editable=False)
    combo.refresh_button.hide()
    combo.set_items(items)
    if value is not None:
        combo.set_text(value)
    return combo


class SoVitsPage(Page):
    title = N_("so-vits-svc 4.1")
    subtitle = N_("Convert with and train so-vits-svc 4.1 GAN and Shallow Diffusion models.")

    progressActive = Signal(bool)
    FINISHED_HOLD_MS = 8000

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._training_part: str | None = None
        self._progress_used = False

        self._progress_slot = QVBoxLayout()
        self._progress_slot.setContentsMargins(0, 0, 0, 0)
        self.progress = TrainingProgress()
        self.progress.hide()
        self.progress.stopRequested.connect(self._stop_training)
        self._progress_slot.addWidget(self.progress)
        self.content.addLayout(self._progress_slot)

        self._dismiss_timer = QTimer(self)
        self._dismiss_timer.setSingleShot(True)
        self._dismiss_timer.timeout.connect(self._dismiss_progress)
        self.engine.log.connect(self._on_engine_log)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_inference(), _("Inference"))
        self.tabs.addTab(self._build_training(), _("Training"))
        fit_to_current_tab(self.tabs)
        self.content.addWidget(self.tabs)
        self.content.addStretch(1)

        self._refresh_inference()
        self._refresh_training()

    @property
    def _training(self) -> bool:
        return self._training_part is not None

    # -- inference ---------------------------------------------------------

    def _build_inference(self) -> QWidget:
        page = TabPage()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 14, 0, 0)
        layout.setSpacing(18)

        source = Card(_("Source"), _("The audio you want converted."), icon="waveform")
        self.input_path = PathPicker(filters=_AUDIO_FILTER, placeholder=_("Drop an audio file here or browse…"))
        self.input_path.pathChanged.connect(self._on_input_changed)
        source.add(Field(_("Input file"), self.input_path, ""))
        self.input_player = AudioPlayer()
        self.input_player.accept_drops(catalog.AUDIO_EXTENSIONS)
        self.input_player.fileDropped.connect(self.input_path.set_path)
        source.add(self.input_player)
        layout.addWidget(source)

        models = Card(
            _("Models"),
            _("Pick a GAN checkpoint, a Diffusion checkpoint, or both for 4.1 Shallow Diffusion."),
            icon="mic",
        )
        self.mode = SearchableCombo(editable=False)
        self.mode.refresh_button.hide()
        self.mode.set_pairs([
            (_("So-VITS GAN"), "gan"),
            (_("Shallow Diffusion (GAN + Diffusion)"), "shallow_diffusion"),
            (_("Pure Diffusion"), "only_diffusion"),
        ])
        self.speaker = SearchableCombo(editable=True)
        self.speaker.refresh_button.hide()
        models.add_row(
            Field(_("Inference mode"), self.mode, _("Shallow Diffusion refines the GAN output with 4.1 diffusion.")),
            Field(_("Speaker"), self.speaker, _("Target speaker name read automatically from the checkpoint.")),
            stretch=[2, 1],
        )

        self.gan_model = SearchableCombo()
        self.gan_model.refreshRequested.connect(self._refresh_inference)
        self.gan_model.currentTextChanged.connect(self._on_gan_changed)
        self.diff_model = SearchableCombo()
        self.diff_model.refreshRequested.connect(self._refresh_inference)
        self.diff_model.currentTextChanged.connect(self._on_diff_changed)
        models.add_row(
            Field(_("GAN model (G_*.pth)"), self.gan_model, _("so-vits-svc 4.1 generator checkpoint (config embedded).")),
            Field(_("Diffusion model (model_*.pt)"), self.diff_model, _("Required for Shallow / Pure Diffusion (config embedded).")),
        )

        self.cluster_file = SearchableCombo()
        self.cluster_file.refreshRequested.connect(self._refresh_inference)
        models.add(
            Field(
                _("Retrieval index / cluster"),
                self.cluster_file,
                _("Optional feature_and_index.pkl (FAISS) or kmeans_*.pt."),
            )
        )
        self.unload_button = ghost_button(_("Unload models"))
        self.unload_button.clicked.connect(self._unload)
        models.add(self.unload_button)
        layout.addWidget(models)

        settings = Card(_("Settings"), _("Pitch, diffusion sampler, retrieval and slicing."), icon="sliders")
        self._build_inference_settings(settings)
        layout.addWidget(settings)

        output = Card(_("Output"), icon="download")
        self.output_path = PathPicker(mode="save", filters=_AUDIO_FILTER)
        self.output_path.set_path(str(paths.AUDIO_DIR / f"filename{catalog.OUTPUT_SUFFIX}.wav"))
        output.add(
            Field(_("Save to"), self.output_path, _("A file name or folder. The extension sets the format."))
        )
        self.convert_button = primary_button(_("Convert"))
        self.convert_button.clicked.connect(self._convert)
        output.add(self.convert_button)
        self.output_player = AudioPlayer()
        self.output_player.enable_saving()
        self.output_player.saveRequested.connect(lambda: save_copy(self, self.output_player.path()))
        output.add(self.output_player)
        layout.addWidget(output)
        layout.addStretch(1)
        return page

    def _build_inference_settings(self, card: Card) -> None:
        self.pitch = SliderSpin(-24, 24, 1, decimals=0, value=0)
        self.f0_method = _combo(catalog.F0_METHODS, "rmvpe")
        self.infer_speech_encoder = _combo(catalog.SOVITS_INFER_ENCODERS, "auto")
        self.k_step = SliderSpin(10, 1000, 10, decimals=0, value=100)
        self.diff_speedup = SliderSpin(1, 100, 1, decimals=0, value=10)
        self.diff_method = _combo(catalog.SOVITS_DIFF_SAMPLERS, "dpm-solver++")
        self.cluster_ratio = SliderSpin(0.0, 1.0, 0.05, decimals=2, value=0.0)

        card.add(Field(_("Pitch (semitones)"), self.pitch, _("12 = one octave up, -12 = one octave down.")))
        card.add_row(
            Field(_("F0 predictor"), self.f0_method, _("rmvpe is the recommended default.")),
            Field(
                _("Embedder model"),
                self.infer_speech_encoder,
                _("auto follows the checkpoint; vec768l12_tta2x uses 100 Hz 2x TTA ContentVec."),
            ),
        )
        card.add_row(
            Field(_("Shallow diffusion k_step"), self.k_step, _("Higher relies more on the diffusion model.")),
            Field(_("Diffusion speedup"), self.diff_speedup, _("Sampling acceleration factor.")),
        )
        card.add_row(
            Field(_("Diffusion sampler"), self.diff_method, ""),
            Field(_("Retrieval / cluster ratio"), self.cluster_ratio, _("0 disables retrieval / KMeans.")),
        )

        advanced = Collapsible(_("Advanced settings"), _("auto F0, noise, enhancer, retrieval, slicing, output"))
        card.add(advanced)

        advanced.add_group(_("Voice & Diffusion"))
        self.auto_predict_f0 = Toggle(_("Auto predict F0"), _("For speech only; keep off when converting singing."))
        self.second_encoding = Toggle(
            _("Second encoding"),
            _("Re-encode GAN output with ContentVec before shallow diffusion."),
        )
        self.nsf_enhance = Toggle(
            _("NSF-HiFiGAN enhancer"),
            _("Enhances GAN-only output (automatically off during diffusion)."),
        )
        self.enhancer_key = SliderSpin(-12, 12, 1, decimals=0, value=0)
        self.noice_scale = SliderSpin(0.0, 1.0, 0.05, decimals=2, value=0.4)
        self.loudness_adj = SliderSpin(0.0, 1.0, 0.05, decimals=2, value=1.0)
        advanced.add(self.auto_predict_f0, self.second_encoding, self.nsf_enhance)
        advanced.add_row(
            Field(_("Noise scale"), self.noice_scale, ""),
            Field(_("Loudness envelope adjustment"), self.loudness_adj, _("1.0 keeps output loudness.")),
            Field(_("Enhancer adaptive key"), self.enhancer_key, ""),
        )

        advanced.add_group(_("Retrieval & Slicing"))
        self.feature_retrieval = Toggle(
            _("Feature retrieval (FAISS)"),
            _("Checked for feature_and_index.pkl; unchecked for kmeans_*.pt."),
            checked=True,
        )
        self.split_audio = Toggle(
            _("Split long audio"),
            _("Split the input at silences (same RVC pipeline as Classic RVC / Rectified)."),
            checked=False,
        )
        self.silence_gate_db = SliderSpin(-120, 0, 1, decimals=0, value=-60)
        self.export_format = _combo(catalog.EXPORT_FORMATS, "WAV")
        advanced.add(self.feature_retrieval, self.split_audio)
        advanced.add_row(
            Field(
                _("Silence gate"),
                self.silence_gate_db,
                _(
                    "Fades out the output where the input is quieter than this, in dBFS. "
                    "Silence has no level for the content encoder, so the model fills it with hiss. -120 turns the gate off."
                ),
            ),
            Field(_("Export format"), self.export_format, ""),
        )

    def _refresh_inference(self) -> None:
        self.gan_model.set_items(catalog.list_sovits_gan_models())
        self.diff_model.set_items([""] + catalog.list_sovits_diffusion_models())
        self.cluster_file.set_items([""] + catalog.list_sovits_cluster_or_index())
        self.input_path.set_suggestions(_input_suggestions())
        if self.gan_model.text():
            self._on_gan_changed(self.gan_model.text())
        elif self.diff_model.text():
            self._on_diff_changed(self.diff_model.text())

    def _apply_speakers(self, spks: list[str]) -> None:
        if spks:
            self.speaker.set_items(spks)
            self.speaker.set_text(spks[0])

    def _load_speakers_for(self, path: str, kind: str) -> None:
        # Fast path when a sibling config file exists on disk; also query the
        # worker so standalone checkpoints with embedded config work anywhere.
        cfg = catalog.guess_sovits_config(path, kind)
        if cfg:
            spks = catalog.read_sovits_speakers(cfg)
            if spks:
                self._apply_speakers(spks)
                return

        def arrived(data: dict) -> None:
            current = self.gan_model.text() if kind == "gan" else self.diff_model.text()
            if current == path:
                self._apply_speakers(data.get("speakers") or [])

        self.engine.call(
            "sovits_model_info",
            {"model_path": path, "kind": kind},
            on_result=arrived,
            on_error=lambda _err: None,
        )

    def _on_gan_changed(self, path: str) -> None:
        if not path:
            return
        diff_m, _diff_cfg = catalog.guess_sovits_diffusion(path)
        if diff_m:
            self.diff_model.set_text(diff_m)
        ret, is_fr = catalog.guess_sovits_retrieval(path)
        if ret:
            self.cluster_file.set_text(ret)
            self.feature_retrieval.setChecked(is_fr)
        self._load_speakers_for(path, "gan")

    def _on_diff_changed(self, path: str) -> None:
        if not path:
            return
        if not self.speaker.text() or (self.mode.value() == "only_diffusion"):
            self._load_speakers_for(path, "diffusion")

    def _on_input_changed(self, path: str) -> None:
        if path and os.path.isfile(path):
            self.input_player.load(path)
            self.output_path.set_path(catalog.default_output_path(path))
        else:
            self.input_player.clear()

    def _unload(self) -> None:
        self.run("sovits_unload", {}, busy_text=_("Unloading models…"), buttons=[self.unload_button])

    def _convert(self) -> None:
        audio = self.input_path.path()
        mode = self.mode.value() or "gan"
        gan_path = self.gan_model.text()
        diff_path = self.diff_model.text()
        reqs = {_("An input file"): audio}
        if mode != "only_diffusion":
            reqs[_("A GAN model")] = gan_path
        if mode in ("shallow_diffusion", "only_diffusion"):
            reqs[_("A Diffusion model")] = diff_path
        if not self.require(**reqs):
            return
        if not os.path.isfile(audio):
            self.notify.emit("error", _("The input file does not exist."))
            return

        output = self.output_path.path().strip()
        export_format = self.export_format.text()
        if not output:
            output = catalog.default_output_path(audio)
        elif os.path.isdir(output):
            output = os.path.join(output, os.path.basename(catalog.default_output_path(audio)))
        else:
            stem, ext = os.path.splitext(output)
            if ext.lower().lstrip(".") in _EXPORT_EXTENSIONS:
                export_format = ext.lstrip(".").upper()
            output = stem + ".wav"

        _remember_input(audio)
        args = {
            "input_path": audio,
            "output_path": output,
            "model_path": gan_path,
            "config_path": "",
            "speaker": self.speaker.text(),
            "pitch": int(self.pitch.value()),
            "f0_method": self.f0_method.text(),
            "speech_encoder": self.infer_speech_encoder.text(),
            "mode": mode,
            "diffusion_model_path": diff_path,
            "diffusion_config_path": "",
            "k_step": int(self.k_step.value()),
            "diff_method": self.diff_method.text(),
            "diff_speedup": int(self.diff_speedup.value()),
            "second_encoding": self.second_encoding.isChecked(),
            "auto_predict_f0": self.auto_predict_f0.isChecked(),
            "noice_scale": self.noice_scale.value(),
            "cluster_model_path": self.cluster_file.text(),
            "cluster_infer_ratio": self.cluster_ratio.value(),
            "feature_retrieval": self.feature_retrieval.isChecked(),
            "nsf_hifigan_enhance": self.nsf_enhance.isChecked(),
            "enhancer_adaptive_key": int(self.enhancer_key.value()),
            "loudness_envelope_adjustment": self.loudness_adj.value(),
            "split_audio": self.split_audio.isChecked(),
            "silence_gate_db": self.silence_gate_db.value(),
            "export_format": export_format,
        }

        def done(data: dict) -> None:
            preview = data.get("preview")
            if preview and os.path.isfile(preview):
                self.output_player.load(preview)
            self.notify.emit("success", str(data.get("message") or _("Converted.")))

        self.run(
            "sovits_infer",
            args,
            busy_text=_("Converting with so-vits-svc 4.1…"),
            buttons=[self.convert_button],
            on_result=done,
        )

    # -- training ----------------------------------------------------------

    def _build_training(self) -> QWidget:
        page = TabPage()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 14, 0, 0)
        layout.setSpacing(18)

        layout.addWidget(self._build_experiment_card())
        layout.addWidget(self._build_preprocess_card())
        layout.addWidget(self._build_extract_card())
        layout.addWidget(self._build_gan_card())
        layout.addWidget(self._build_diff_card())
        layout.addWidget(self._build_index_card())
        layout.addStretch(1)
        return page

    def _build_experiment_card(self) -> Card:
        card = Card(
            _("1 · Experiment"),
            _("Stored under logs/<name>/sovits, separate from Classic RVC and Rectified."),
            icon="folder",
        )
        self.model_name = SearchableCombo(editable=True)
        self.model_name.refreshRequested.connect(self._refresh_training)
        self.model_name.set_text("example-sovits-model")
        self.gpu = SearchableCombo(editable=True)
        self.gpu.refresh_button.hide()
        self.gpu.set_items(["0"])
        self.precision = SearchableCombo(editable=False)
        self.precision.refresh_button.hide()
        self.precision.set_pairs([
            (_("Auto (BF16 / FP16)"), "auto"),
            ("BF16", "bf16"),
            ("FP16", "fp16"),
            ("FP32", "fp32"),
        ])
        self.cpu_threads = SliderSpin(1, _MAX_CPU_THREADS, 1, decimals=0, value=_DEFAULT_CPU_THREADS)
        card.add_row(
            Field(_("Model name"), self.model_name, _("Name of this so-vits-svc 4.1 experiment.")),
            Field(_("GPU ID"), self.gpu, _("GPU IDs separated by '-' (e.g. 0).")),
            stretch=[3, 1],
        )
        card.add_row(
            Field(_("Precision"), self.precision, _("Training precision for GAN and Diffusion.")),
            Field(_("CPU threads"), self.cpu_threads, _("Threads for resampling/slicing.")),
        )
        return card

    def _build_preprocess_card(self) -> Card:
        card = Card(
            _("2 · Preprocess"),
            _("Slice and normalise the dataset at 44.1 kHz (same pipeline as Classic RVC), then write config.json and diffusion/config.yaml."),
            icon="waveform",
        )
        self.dataset = PathPicker(mode="dir", placeholder=_("Folder with your training audio"))
        card.add(Field(_("Dataset folder"), self.dataset, _("Multi-speaker subfolders (0_spk/ or spk/) or flat single-speaker audio.")))

        self.cut_preprocess = _combo(catalog.CUT_PREPROCESS, "Smart Automatic")
        self.chunk_len = SliderSpin(0.5, 30.0, 0.1, decimals=1, value=3.0)
        self.overlap_len = SliderSpin(0.0, 0.42, 0.01, decimals=2, value=0.36)
        card.add_row(
            Field(_("Slicing"), self.cut_preprocess, _("Simple cuts on a fixed grid; Automatic detects silence by level, New Automatic by neural VAD, Smart Automatic adapts cuts/overlap by RMS without VAD.")),
            Field(_("Chunk length (s)"), self.chunk_len, ""),
            Field(_("Overlap (s)"), self.overlap_len, ""),
        )

        advanced = Collapsible(_("Advanced settings"), _("normalisation, cleanup, resampler, so-vits options"))
        card.add(advanced)

        self.normalization = _combo(catalog.NORMALIZATION_MODES, "pre_peak_rvc")
        self.rms_db = SliderSpin(-32, -6, 0.5, decimals=1, value=-16.0)
        self.resampling = _combo(catalog.LOADING_RESAMPLING, "ffmpeg")
        advanced.add_row(
            Field(_("Normalisation"), self.normalization, ""),
            Field(_("Target level (LUFS)"), self.rms_db, _("Used by pre_loudness; ignored by peak modes.")),
            Field(_("Resampler"), self.resampling, ""),
        )

        self.process_effects = Toggle(_("DC / high-pass filtering"), _("Remove DC offset and low-frequency rumble."), checked=True)
        self.noise_reduction = Toggle(_("Noise reduction"), _("Only worth it on genuinely noisy source material."))
        self.clean_strength = SliderSpin(0.0, 1.0, 0.01, decimals=2, value=0.5)
        self.noise_reduction.toggled.connect(self.clean_strength.setEnabled)
        self.clean_strength.setEnabled(False)
        advanced.add(
            self.process_effects,
            self.noise_reduction,
            Field(_("Noise reduction strength"), self.clean_strength, ""),
        )

        advanced.add_group(_("so-vits-svc 4.1"))
        self.vocoder_ckpt = PathPicker(filters="Vocoder (*)")
        self.vocoder_ckpt.set_path(catalog.default_sovits_vocoder())
        self.vol_aug = Toggle(_("Volume embedding & augmentation"), _("so-vits-svc 4.1 loudness conditioning."))
        self.tiny = Toggle(_("So-VITS Tiny"), _("Smaller architecture (filter_channels=512)."))
        advanced.add(
            Field(_("NSF-HiFiGAN vocoder"), self.vocoder_ckpt, _("Used by Diffusion extraction and training.")),
            self.vol_aug,
            self.tiny,
        )

        self.preprocess_button = progress_button(_("Run preprocessing"))
        self.preprocess_button.clicked.connect(self._preprocess)
        card.add(self.preprocess_button)
        return card

    def _build_extract_card(self) -> Card:
        card = Card(
            _("3 · Extract features"),
            _("Batched GPU pitch and ContentVec extraction, plus spectrograms, volume, and diffusion mels."),
            icon="search",
        )
        self.extract_f0 = _combo(catalog.F0_METHODS, "rmvpe")
        self.speech_encoder = _combo(catalog.SOVITS_ENCODERS, "vec768l12_tta2x")
        card.add_row(
            Field(_("Pitch algorithm"), self.extract_f0, _("Must match what you use at inference time.")),
            Field(_("Speech encoder"), self.speech_encoder, _("vec768l12_tta2x (100 Hz 2x TTA ContentVec) is default.")),
        )
        self.feature_precision = _combo(catalog.FEATURE_PRECISIONS, "fp32")
        self.use_diff = Toggle(
            _("Extract diffusion mels & augmented mels"),
            _("Required for training the 4.1 Diffusion model."),
            checked=True,
        )
        self.overwrite_feats = Toggle(_("Overwrite existing features"), "")
        card.add(
            Field(_("Feature precision"), self.feature_precision, _("fp32 keeps retrieval index crisp; fp16 halves disk size; int8 halves it again (per-channel).")),
            self.use_diff,
            self.overwrite_feats,
        )
        self.extract_button = progress_button(_("Run extraction"))
        self.extract_button.clicked.connect(self._extract)
        card.add(self.extract_button)
        return card

    def _start_stop(self, card: Card, label: str, on_start) -> tuple:
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(10)
        start = primary_button(label)
        start.clicked.connect(on_start)
        stop = danger_button(_("Stop training"))
        stop.clicked.connect(self._stop_training)
        stop.hide()
        row.addWidget(start)
        row.addWidget(stop)
        row.addStretch(1)
        container = QWidget()
        container.setLayout(row)
        card.add(container)
        return start, stop

    def _build_gan_card(self) -> Card:
        card = Card(
            _("4 · Train GAN (so-vits-svc 4.1)"),
            _("Trains SynthesizerTrn + MultiPeriodDiscriminator (G_*.pth / D_*.pth)."),
            icon="waveform",
        )
        self.gan_epochs = SliderSpin(1, 10000, 10, decimals=0, value=500)
        self.gan_batch = SliderSpin(1, 64, 1, decimals=0, value=6)
        self.gan_save = SliderSpin(1, 200, 1, decimals=0, value=10)
        card.add_row(
            Field(_("Total epochs"), self.gan_epochs, ""),
            Field(_("Batch size"), self.gan_batch, ""),
            Field(_("Save every (epochs)"), self.gan_save, ""),
        )
        self.gan_pretrained = Toggle(
            _("Start from a pretrained model"),
            _(
                "Uses the default so-vits-svc 4.1 GAN pretrains (G_0.pth / D_0.pth in "
                "rvc/models/pretraineds/sovits), downloading them automatically if missing. "
                "Off trains from scratch."
            ),
            checked=True,
        )
        self.gan_custom_pretrained = Toggle(_("Use my own pretrained files"), "")
        self.pretrained_g = PathPicker(filters="Generator (*.pth)")
        self.pretrained_d = PathPicker(filters="Discriminator (*.pth)")
        self.gan_custom_row = QWidget()
        gan_custom_layout = QHBoxLayout(self.gan_custom_row)
        gan_custom_layout.setContentsMargins(0, 0, 0, 0)
        gan_custom_layout.setSpacing(12)
        gan_custom_layout.addWidget(Field(_("Pretrained G (G_0.pth)"), self.pretrained_g, _("Custom starting generator.")), 1)
        gan_custom_layout.addWidget(Field(_("Pretrained D (D_0.pth)"), self.pretrained_d, _("Custom starting discriminator.")), 1)
        card.add(self.gan_pretrained, self.gan_custom_pretrained, self.gan_custom_row)
        self.gan_pretrained.toggled.connect(self._sync_gan_pretrained)
        self.gan_custom_pretrained.toggled.connect(self._sync_gan_pretrained)
        self._sync_gan_pretrained()
        adv = Collapsible(_("Advanced GAN settings"), _("learning rate, final LR ratio, step eval, checkpoint retention, RAM cache"))
        self.gan_lr = SliderSpin(0.0, 0.01, 0.00001, decimals=5, value=0.0001)
        self.gan_use_final_lr = Toggle(
            _("Use final LR ratio"),
            _("Decay LR smoothly to the final ratio by the last epoch (same schedule as Classic RVC / Rectified). Off uses fixed lr_decay."),
            checked=True,
        )
        self.gan_final_lr_ratio = SliderSpin(0.01, 1.0, 0.01, decimals=2, value=0.25)
        self.gan_use_final_lr.toggled.connect(self.gan_final_lr_ratio.setEnabled)
        self.gan_keep = SliderSpin(0, 20, 1, decimals=0, value=3)
        self.gan_eval_steps = SliderSpin(0, 20000, 100, decimals=0, value=0)
        self.gan_save_small = Toggle(
            _("Also export inference weights each save"),
            _("Exports a compact FP16 inference-only model (<name>_<e>e_<s>s.pth, without enc_q or optimizer), like Classic RVC."),
            checked=True,
        )
        self.gan_all_in_mem = Toggle(_("Cache dataset in RAM"), _("Faster on small datasets."))
        self.gan_fresh = Toggle(_("Fresh training"), _("Ignore existing checkpoints and start over."))
        adv.add_row(
            Field(_("Learning rate"), self.gan_lr, ""),
            Field(_("Final LR ratio"), self.gan_final_lr_ratio, _("0.25 matches Classic RVC.")),
            Field(_("Keep checkpoints"), self.gan_keep, _("0 keeps all.")),
        )
        adv.add(
            self.gan_use_final_lr,
            self.gan_save_small,
            Field(_("Eval every N steps"), self.gan_eval_steps, _("0 = epoch only.")),
            self.gan_all_in_mem,
            self.gan_fresh,
        )
        card.add(adv)
        self.gan_start_button, self.gan_stop_button = self._start_stop(card, _("Start GAN training"), self._start_gan)
        return card

    def _build_diff_card(self) -> Card:
        card = Card(
            _("5 · Train Diffusion (so-vits-svc 4.1)"),
            _("Trains Unit2Mel + GaussianDiffusion (diffusion/model_*.pt) for Shallow or Pure Diffusion."),
            icon="flow",
        )
        self.diff_epochs = SliderSpin(1, 100000, 10, decimals=0, value=500)
        self.diff_batch = SliderSpin(1, 128, 1, decimals=0, value=16)
        self.diff_save = SliderSpin(1, 200, 1, decimals=0, value=10)
        card.add_row(
            Field(_("Total epochs"), self.diff_epochs, ""),
            Field(_("Batch size"), self.diff_batch, ""),
            Field(_("Save every (epochs)"), self.diff_save, ""),
        )
        self.k_step_max = SliderSpin(0, 1000, 10, decimals=0, value=0)
        card.add(
            Field(_("k_step_max"), self.k_step_max, _("0 = full 1000-step diffusion; e.g. 200 for shallow only.")),
        )
        self.diff_pretrained = Toggle(
            _("Start from a pretrained model"),
            _(
                "Uses the default so-vits-svc 4.1 Diffusion pretrain (model_0.pt in "
                "rvc/models/pretraineds/sovits), downloading it automatically if missing. "
                "Off trains from scratch."
            ),
            checked=True,
        )
        self.diff_custom_pretrained = Toggle(_("Use my own pretrained file"), "")
        self.pretrained_diff = PathPicker(filters="Diffusion (*.pt)")
        self.pretrained_diff_field = Field(
            _("Pretrained diffusion (model_0.pt)"),
            self.pretrained_diff,
            _("Custom starting diffusion model."),
        )
        card.add(self.diff_pretrained, self.diff_custom_pretrained, self.pretrained_diff_field)
        self.diff_pretrained.toggled.connect(self._sync_diff_pretrained)
        self.diff_custom_pretrained.toggled.connect(self._sync_diff_pretrained)
        self._sync_diff_pretrained()
        adv = Collapsible(_("Advanced diffusion settings"), _("learning rate, final LR ratio, duration, cache, checkpoints"))
        self.diff_lr = SliderSpin(0.0, 0.01, 0.00001, decimals=5, value=0.0001)
        self.diff_use_final_lr = Toggle(
            _("Use final LR ratio"),
            _("Cosine-decay LR to the final ratio by the last epoch (same schedule as Rectified). Off uses fixed StepLR."),
            checked=True,
        )
        self.diff_final_lr_ratio = SliderSpin(0.01, 1.0, 0.01, decimals=2, value=0.10)
        self.diff_use_final_lr.toggled.connect(self.diff_final_lr_ratio.setEnabled)
        self.diff_duration = SliderSpin(0.5, 5.0, 0.5, decimals=1, value=2.0)
        self.diff_keep = SliderSpin(0, 20, 1, decimals=0, value=3)
        self.diff_eval_steps = SliderSpin(0, 20000, 100, decimals=0, value=0)
        self.diff_cache = Toggle(_("Cache all data in memory"), "", checked=True)
        self.diff_cache_dev = _combo(["cpu", "cuda"], "cpu")
        self.diff_save_small = Toggle(
            _("Also export inference weights each save"),
            _("Exports a compact FP16 inference-only model (<name>_diff_<e>e_<s>s.pt, without optimizer), like Classic RVC."),
            checked=True,
        )
        self.diff_save_opt = Toggle(_("Save optimizer state"), "")
        self.diff_fresh = Toggle(_("Fresh training"), _("Ignore existing diffusion checkpoints."))
        adv.add_row(
            Field(_("Learning rate"), self.diff_lr, ""),
            Field(_("Final LR ratio"), self.diff_final_lr_ratio, _("0.10 matches Rectified.")),
            Field(_("Segment duration (s)"), self.diff_duration, ""),
        )
        adv.add_row(
            Field(_("Keep checkpoints"), self.diff_keep, ""),
            Field(_("Eval every N steps"), self.diff_eval_steps, ""),
            Field(_("Cache device"), self.diff_cache_dev, ""),
        )
        adv.add(self.diff_use_final_lr, self.diff_save_small, self.diff_cache, self.diff_save_opt, self.diff_fresh)
        card.add(adv)
        self.diff_start_button, self.diff_stop_button = self._start_stop(
            card, _("Start Diffusion training"), self._start_diff
        )
        return card

    def _build_index_card(self) -> Card:
        card = Card(
            _("6 · Retrieval / Cluster (Optional)"),
            _("Builds FAISS feature retrieval (feature_and_index.pkl) and/or KMeans cluster (kmeans_10000.pt)."),
            icon="folder",
        )
        self.idx_mode = SearchableCombo(editable=False)
        self.idx_mode.refresh_button.hide()
        self.idx_mode.set_pairs([
            (_("FAISS Feature Index"), "index"),
            (_("KMeans Cluster"), "cluster"),
            (_("Both"), "both"),
        ])
        self.n_clusters = SliderSpin(10, 50000, 500, decimals=0, value=10000)
        card.add_row(
            Field(_("Build mode"), self.idx_mode, ""),
            Field(_("KMeans clusters"), self.n_clusters, ""),
        )
        self.index_button = primary_button(_("Build retrieval / cluster"))
        self.index_button.clicked.connect(self._build_index)
        card.add(self.index_button)
        return card

    def _sync_gan_pretrained(self) -> None:
        use_pre = self.gan_pretrained.isChecked()
        self.gan_custom_pretrained.setVisible(use_pre)
        self.gan_custom_row.setVisible(use_pre and self.gan_custom_pretrained.isChecked())

    def _sync_diff_pretrained(self) -> None:
        use_pre = self.diff_pretrained.isChecked()
        self.diff_custom_pretrained.setVisible(use_pre)
        self.pretrained_diff_field.setVisible(use_pre and self.diff_custom_pretrained.isChecked())

    def _refresh_training(self) -> None:
        self.model_name.set_items(catalog.list_sovits_experiments())
        self.dataset.set_suggestions(catalog.list_dataset_folders())
        self.pretrained_g.set_suggestions(catalog.list_sovits_pretrained("gan_g"))
        self.pretrained_d.set_suggestions(catalog.list_sovits_pretrained("gan_d"))
        self.pretrained_diff.set_suggestions(catalog.list_sovits_pretrained("diffusion"))

    def _model(self) -> str | None:
        name = self.model_name.text().strip()
        return name if self.require(**{_("A model name"): name}) else None

    def _preprocess(self) -> None:
        name = self._model()
        if name is None or not self.require(**{_("A dataset folder"): self.dataset.path()}):
            return
        if not os.path.isdir(self.dataset.path()):
            self.notify.emit("error", _("The dataset folder does not exist."))
            return
        self.run(
            "sovits_preprocess",
            {
                "model_name": name,
                "dataset_path": self.dataset.path(),
                "speech_encoder": self.speech_encoder.text(),
                "sample_rate": 44100,
                "cut_preprocess": self.cut_preprocess.text(),
                "process_effects": self.process_effects.isChecked(),
                "noise_reduction": self.noise_reduction.isChecked(),
                "clean_strength": self.clean_strength.value(),
                "chunk_len": self.chunk_len.value(),
                "overlap_len": self.overlap_len.value(),
                "normalization_mode": self.normalization.text(),
                "rms_norm_db": self.rms_db.value(),
                "loading_resampling": self.resampling.text(),
                "cpu_threads": int(self.cpu_threads.value()),
                "vol_aug": self.vol_aug.isChecked(),
                "tiny": self.tiny.isChecked(),
                "vocoder_ckpt": self.vocoder_ckpt.path(),
            },
            busy_text=_("Preprocessing so-vits-svc dataset…"),
            buttons=[self.preprocess_button],
            progress=self.preprocess_button,
        )

    def _extract(self) -> None:
        name = self._model()
        if name is None:
            return
        self.run(
            "sovits_extract",
            {
                "model_name": name,
                "f0_predictor": self.extract_f0.text(),
                "speech_encoder": self.speech_encoder.text(),
                "use_diff": self.use_diff.isChecked(),
                "gpu": self.gpu.text(),
                "cpu_threads": int(self.cpu_threads.value()),
                "feature_precision": self.feature_precision.text(),
                "vocoder_ckpt": self.vocoder_ckpt.path(),
                "overwrite": self.overwrite_feats.isChecked(),
            },
            busy_text=_("Extracting so-vits-svc features…"),
            buttons=[self.extract_button],
            progress=self.extract_button,
        )

    def _build_index(self) -> None:
        name = self._model()
        if name is None:
            return
        self.run(
            "sovits_index",
            {
                "model_name": name,
                "mode": self.idx_mode.value() or "index",
                "n_clusters": int(self.n_clusters.value()),
            },
            busy_text=_("Building so-vits-svc index / cluster…"),
            buttons=[self.index_button],
        )

    def _start_gan(self) -> None:
        name = self._model()
        if name is None:
            return
        use_pre = self.gan_pretrained.isChecked()
        use_custom = use_pre and self.gan_custom_pretrained.isChecked()
        pg = self.pretrained_g.path() if use_custom else ""
        pd = self.pretrained_d.path() if use_custom else ""
        if use_custom and not (pg or pd):
            self.notify.emit("error", _("Pick custom pretrained G/D files, or turn off custom pretrains."))
            return
        self._start_training({
            "part": "gan",
            "model_name": name,
            "total_epochs": int(self.gan_epochs.value()),
            "save_every": int(self.gan_save.value()),
            "batch_size": int(self.gan_batch.value()),
            "learning_rate": self.gan_lr.value(),
            "gpu": self.gpu.text(),
            "pretrained": use_pre,
            "custom_pretrained": use_custom,
            "pretrained_g": pg,
            "pretrained_d": pd,
            "keep_ckpts": int(self.gan_keep.value()),
            "eval_interval": int(self.gan_eval_steps.value()),
            "all_in_mem": self.gan_all_in_mem.isChecked(),
            "fresh": self.gan_fresh.isChecked(),
            "precision": self.precision.value(),
            "use_lr_final_ratio": self.gan_use_final_lr.isChecked(),
            "lr_final_ratio": self.gan_final_lr_ratio.value(),
            "save_weight_models": self.gan_save_small.isChecked(),
        })

    def _start_diff(self) -> None:
        name = self._model()
        if name is None:
            return
        use_pre = self.diff_pretrained.isChecked()
        use_custom = use_pre and self.diff_custom_pretrained.isChecked()
        pre_diff = self.pretrained_diff.path() if use_custom else ""
        if use_custom and not self.require(**{_("A custom pretrained diffusion model"): pre_diff}):
            return
        self._start_training({
            "part": "diffusion",
            "model_name": name,
            "total_epochs": int(self.diff_epochs.value()),
            "save_every": int(self.diff_save.value()),
            "batch_size": int(self.diff_batch.value()),
            "learning_rate": self.diff_lr.value(),
            "gpu": self.gpu.text(),
            "pretrained": use_pre,
            "custom_pretrained": use_custom,
            "pretrained_diffusion": pre_diff,
            "vocoder_ckpt": self.vocoder_ckpt.path(),
            "k_step_max": int(self.k_step_max.value()),
            "duration": self.diff_duration.value(),
            "keep_ckpts": int(self.diff_keep.value()),
            "eval_interval": int(self.diff_eval_steps.value()),
            "cache_all_data": self.diff_cache.isChecked(),
            "cache_device": self.diff_cache_dev.text(),
            "save_opt": self.diff_save_opt.isChecked(),
            "fresh": self.diff_fresh.isChecked(),
            "precision": self.precision.value(),
            "use_lr_final_ratio": self.diff_use_final_lr.isChecked(),
            "lr_final_ratio": self.diff_final_lr_ratio.value(),
            "save_weight_models": self.diff_save_small.isChecked(),
        })

    def _start_training(self, args: dict) -> None:
        self._training_part = args["part"]
        self._set_training_controls()
        self.busy.emit(True, _("Training so-vits-svc 4.1…"))
        self._dismiss_timer.stop()
        self.progress.title.setText(
            _("so-vits-svc 4.1 GAN") if args["part"] == "gan" else _("so-vits-svc 4.1 Diffusion")
        )
        self.progress.begin(args["total_epochs"])
        self._progress_used = True
        self.progress.reveal()
        self.progressActive.emit(True)

        def finish(level: str, message: str, card_text: str) -> None:
            self._training_part = None
            self._set_training_controls()
            self.busy.emit(False, "")
            self.progress.finish(card_text)
            self._dismiss_timer.start(self.FINISHED_HOLD_MS)
            self.notify.emit(level, message)

        self.engine.call(
            "sovits_train",
            args,
            on_result=lambda data: finish(
                "success",
                str(data.get("message") or _("Training finished.")),
                str(data.get("message") or _("Training finished.")),
            ),
            on_error=lambda err: finish("error", err, _("Stopped: {error}").format(error=err)),
        )

    def _on_engine_log(self, line: str) -> None:
        if self._training_part is not None:
            self.progress.consume(line)

    @property
    def has_progress(self) -> bool:
        return self._progress_used

    def reclaim_progress(self) -> None:
        if self.progress.parentWidget() is not self._progress_slot.parentWidget():
            self._progress_slot.insertWidget(0, self.progress)
        self.progress.setVisible(self._progress_used)

    def _dismiss_progress(self) -> None:
        if self._training_part is not None:
            return
        self._progress_used = False
        self.progress.dismiss(on_done=lambda: self.progressActive.emit(False))

    def _set_training_controls(self) -> None:
        running = self._training_part
        for part, start, stop in (
            ("gan", self.gan_start_button, self.gan_stop_button),
            ("diffusion", self.diff_start_button, self.diff_stop_button),
        ):
            start.setVisible(running != part)
            start.setEnabled(running is None)
            stop.setVisible(running == part)
            stop.setEnabled(running == part)
            stop.setText(_("Stop training"))
        self.progress.set_stoppable(running is not None)

    def _stop_training(self) -> None:
        for stop in (self.gan_stop_button, self.diff_stop_button):
            stop.setEnabled(False)
            stop.setText(_("Stopping…"))
        self.log.emit(_("Stop requested; waiting for the current checkpoint to finish writing."))
        self.engine.call(
            "stop_sovits_train",
            {},
            on_result=lambda data: self.notify.emit("info", str(data.get("message") or _("Stop requested."))),
            on_error=lambda err: self.notify.emit("error", err),
        )

    def on_shown(self) -> None:
        self._refresh_inference()
        self._refresh_training()

    def populate_gpus(self, devices: list[dict]) -> None:
        apply_precision_support(self.precision, devices)
        if not devices:
            return
        self.gpu.set_items([str(device["index"]) for device in devices])
        for position, device in enumerate(devices):
            self.gpu.combo.setItemData(
                position,
                f"{device['name']} · {device['total_vram'] / 2**30:.0f} GB",
                Qt.ToolTipRole,
            )
