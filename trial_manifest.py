"""Shared, explicit CSV schema for exported scored trials.

The wide manifest keeps one row per presented trial.  Its model columns spell
out the training history in the header (for example,
``model_2_trained_at_80_bps_then_fine_tuned_at_15_bps_chose_phoneme``), so a
reader does not have to decode ``pred_<internal key>``.

Two stimulus paths are recorded separately:

* the mixed/vocoded trial actually presented to and scored by the models;
* the clean source stimulus from the project tree.

The presented-trial path is given both from the export-folder root and from
the folder containing the particular CSV being read.  The second form is
important because the per-condition CSV lives beside its WAV files, whereas
the combined CSV lives at the export root.
"""
import csv
import json
import os
import re
import tempfile
from pathlib import Path, PurePosixPath


SOURCE_CLEAN_STIMULUS_DIR_FROM_PROJECT_ROOT = (
    "Stimuli/Shannon VCV/new_w3_and_w5rs"
)

MODEL_INFO = {
    "trained_80bps": {
        "model_number": 1,
        "model_id": "model_1_trained_at_80_bps_only",
        "model_display_name": "Model 1 - trained at 80 bps only",
        "model_description": (
            "Trained from scratch on unprocessed bubble noise at -28 dB SNR "
            "and 80 bubbles per second (80_bps_unfreeze)."
        ),
        "model_checkpoint_path": "model.pt",
        "model_checkpoint_path_is_relative_to": "phoneme-classification-main project root",
        "column_prefix": "model_1_trained_at_80_bps_only",
        "subject_code": "model_1",
    },
    "trained_80bps_then_15bps": {
        "model_number": 2,
        "model_id": "model_2_trained_at_80_bps_then_fine_tuned_at_15_bps",
        "model_display_name": "Model 2 - trained at 80 bps, then fine-tuned at 15 bps",
        "model_description": (
            "Initialized from Model 1 and fine-tuned on unprocessed bubble "
            "noise at -28 dB SNR and 15 bubbles per second."
        ),
        "model_checkpoint_path": (
            "models/cfa3369a-1993-4e0b-841c-917bcc80d6eb/results/v3/"
            "base-plus_full/11_bps_unfreeze_previous_trained_80/"
            "2026-10-31_20-34-35/model.pt"
        ),
        "model_checkpoint_path_is_relative_to": "Lab_Drive root",
        "column_prefix": "model_2_trained_at_80_bps_then_fine_tuned_at_15_bps",
        "subject_code": "cfa3369a",
    },
    "trained_80bps_then_12bps": {
        "model_number": 3,
        "model_id": "model_3_trained_at_80_bps_then_fine_tuned_at_12_bps",
        "model_display_name": "Model 3 - trained at 80 bps, then fine-tuned at 12 bps",
        "model_description": (
            "Initialized from Model 1 and fine-tuned on unprocessed bubble "
            "noise at -28 dB SNR and 12 bubbles per second."
        ),
        "model_checkpoint_path": (
            "models/ee43b824-26cd-42b8-a546-8e1ae7380f6c/results/v3/"
            "base-plus_full/12_bps_unfreeze_previous_trained_80/"
            "2026-10-31_18-47-48/model.pt"
        ),
        "model_checkpoint_path_is_relative_to": "Lab_Drive root",
        "column_prefix": "model_3_trained_at_80_bps_then_fine_tuned_at_12_bps",
        "subject_code": "ee43b824",
    },
    "libri_snr-all": {
        "model_number": 4,
        "model_id": "model_4_trained_on_librispeech_mix_at_minus_10_0_plus_10_db",
        "model_display_name": "Model 4 - trained on LibriSpeech mixes at -10/0/+10 dB SNR",
        "model_description": (
            "Trained from scratch on unprocessed LibriSpeech dev-clean masker "
            "mixes pooled over -10/0/+10 dB SNR (no bubble noise)."
        ),
        "model_checkpoint_path": (
            "models/0dad051d-2587-4d1a-8a16-a1ba86e21380/results/v3/"
            "base-plus_full/libri_snr-all/2026-11-04_01-32-40/model.pt"
        ),
        "model_checkpoint_path_is_relative_to": "Lab_Drive root",
        "column_prefix": "model_4_trained_on_librispeech_mix_at_minus_10_0_plus_10_db",
        "subject_code": "0dad051d",
    },
    "libri_snr-all_extra": {
        "model_number": 5,
        "model_id": "model_5_trained_on_librispeech_mix_at_minus_20_to_plus_20_db",
        "model_display_name": "Model 5 - trained on LibriSpeech mixes at -20/-10/0/+10/+20 dB SNR",
        "model_description": (
            "Same as Model 4, pooled over -20/-10/0/+10/+20 dB SNR "
            "(unprocessed LibriSpeech dev-clean masker mixes, no bubble noise)."
        ),
        "model_checkpoint_path": (
            "models/e6365c01-447b-4dc8-99ba-a552cd7fc28b/results/v3/"
            "base-plus_full/libri_snr-all_extra/2026-11-04_03-10-25/model.pt"
        ),
        "model_checkpoint_path_is_relative_to": "Lab_Drive root",
        "column_prefix": "model_5_trained_on_librispeech_mix_at_minus_20_to_plus_20_db",
        "subject_code": "e6365c01",
    },
    "libri_snr-all_proper": {
        "model_number": 6,
        "model_id": "model_6_trained_on_librispeech_mix_at_minus_10_to_plus_10_db_by_5",
        "model_display_name": "Model 6 - trained on LibriSpeech mixes at -10/-5/0/+5/+10 dB SNR",
        "model_description": (
            "Same as Model 4, pooled over -10/-5/0/+5/+10 dB SNR "
            "(unprocessed LibriSpeech dev-clean masker mixes, no bubble noise)."
        ),
        "model_checkpoint_path": (
            "models/7420b8d9-5fe6-4a40-a487-1090814066ef/results/v3/"
            "base-plus_full/libri_snr-all_proper/2026-11-05_14-49-09/model.pt"
        ),
        "model_checkpoint_path_is_relative_to": "Lab_Drive root",
        "column_prefix": "model_6_trained_on_librispeech_mix_at_minus_10_to_plus_10_db_by_5",
        "subject_code": "7420b8d9",
    },
    "libri_snr-all_proper_maskd_len_5": {
        "model_number": 7,
        "model_id": "model_7_trained_on_librispeech_mix_at_minus_10_0_plus_10_db_mask_5",
        "model_display_name": "Model 7 - trained on LibriSpeech mixes at -10/0/+10 dB SNR, 5-frame SpecAugment masks",
        "model_description": (
            "Same data as Model 4 (unprocessed LibriSpeech dev-clean masker mixes at -10/0/+10 dB SNR), "
            "trained with SpecAugment time masks of 5 frames instead of WavLM's default 10."
        ),
        "model_checkpoint_path": (
            "models/a48c8b1f-eb86-4ac4-a5b8-716ea757008f/results/v3/"
            "base-plus_full/libri_snr-all_proper_maskd_len_5/2026-11-05_21-06-40/model.pt"
        ),
        "model_checkpoint_path_is_relative_to": "Lab_Drive root",
        "column_prefix": "model_7_trained_on_librispeech_mix_at_minus_10_0_plus_10_db_mask_5",
        "subject_code": "a48c8b1f",
    },
    "libri-all_masked_len_5_vocoder": {
        "model_number": 8,
        "model_id": "model_8_trained_on_spiral_40_vocoded_librispeech_mix_at_minus_10_0_plus_10_db_mask_5",
        "model_display_name": ("Model 8 - trained on Spiral -40 dB/oct vocoded LibriSpeech mixes at "
                               "-10/0/+10 dB SNR, 5-frame SpecAugment masks"),
        "model_description": (
            "Same as Model 7, but the final speech + masker mixture was vocoded with Spiral "
            "(-40 dB/oct, 16 electrodes, 50 carriers) during training."
        ),
        "model_checkpoint_path": (
            "models/8d0fbca1-1a15-40f6-933c-a926f2cd213b/results/v3/"
            "base-plus_full/libri_snr-all_proper_maskd_len_5_vocoder/2026-11-05_21-49-46/model.pt"
        ),
        "model_checkpoint_path_is_relative_to": "Lab_Drive root",
        "column_prefix": "model_8_trained_on_spiral_40_vocoded_librispeech_mix_at_minus_10_0_plus_10_db_mask_5",
        "subject_code": "8d0fbca1",
    },
    "libri_droput": {
        "model_number": 9,
        "model_id": "model_9_trained_on_librispeech_mix_at_minus_10_0_plus_10_db_pooled_dropout_0_2",
        "model_display_name": ("Model 9 - trained on LibriSpeech mixes at -10/0/+10 dB SNR, "
                               "pooled dropout 0.2, no SpecAugment"),
        "model_description": (
            "Unprocessed LibriSpeech dev-clean masker mixes at -10/0/+10 dB SNR, trained with SpecAugment "
            "off and dropout of 0.2 on the attentive-pooled embedding."
        ),
        "model_checkpoint_path": (
            "models/507951e2-1c31-49e0-b5ff-2b5fbb077649/results/v3/"
            "base-plus_full/libri_snr-all_proper_maskd_len_5/2026-11-07_04-44-36/model.pt"
        ),
        "model_checkpoint_path_is_relative_to": "Lab_Drive root",
        "column_prefix": "model_9_trained_on_librispeech_mix_at_minus_10_0_plus_10_db_pooled_dropout_0_2",
        "subject_code": "507951e2",
    },
    "80_nMixes_16_batch_129_masktime_10_broad": {
        "model_number": 10,
        "model_id": "model_10_trained_on_spiral_12_vocoded_bubble_mix_at_80_bps_minus_13_db_mask_10",
        "model_display_name": ("Model 10 - trained on Spiral -12 dB/oct vocoded bubble mixes at 80 bps, "
                               "-13 dB SNR, 10-frame SpecAugment masks"),
        "model_description": (
            "Bubble noise at -13 dB SNR and 80 bubbles per second (16 mixes per clip); the final speech + "
            "noise mixture was vocoded with Spiral (-12 dB/oct, 16 electrodes, 50 carriers) during training."
        ),
        "model_checkpoint_path": (
            "models/b63c19d5-98ff-4180-9651-a8e418547316/results/v3/"
            "base-plus_full/80_nMixes_16_batch_129_masktime_10_broad/2026-11-06_09-11-47/model.pt"
        ),
        "model_checkpoint_path_is_relative_to": "Lab_Drive root",
        "column_prefix": "model_10_trained_on_spiral_12_vocoded_bubble_mix_at_80_bps_minus_13_db_mask_10",
        "subject_code": "b63c19d5",
    },
    # its run folder also says "_broad", but its config has Spiral -40 (narrow)
    "80_nMixes_16_batch_129_masktime_10_narrow": {
        "model_number": 11,
        "model_id": "model_11_trained_on_spiral_40_vocoded_bubble_mix_at_80_bps_minus_16_db_mask_10",
        "model_display_name": ("Model 11 - trained on Spiral -40 dB/oct vocoded bubble mixes at 80 bps, "
                               "-16 dB SNR, 10-frame SpecAugment masks"),
        "model_description": (
            "Bubble noise at -16 dB SNR and 80 bubbles per second (16 mixes per clip); the final speech + "
            "noise mixture was vocoded with Spiral (-40 dB/oct, 16 electrodes, 50 carriers) during training."
        ),
        "model_checkpoint_path": (
            "models/c0914a02-4312-4a65-9bc1-9fef7ca7e0ee/results/v3/"
            "base-plus_full/80_nMixes_16_batch_129_masktime_10_broad/2026-11-06_09-42-15/model.pt"
        ),
        "model_checkpoint_path_is_relative_to": "Lab_Drive root",
        "column_prefix": "model_11_trained_on_spiral_40_vocoded_bubble_mix_at_80_bps_minus_16_db_mask_10",
        "subject_code": "c0914a02",
    },
}

# The 2026-11-02 exports (and update_trial_manifests.py) cover Models 1-3, so
# they stay the default; newer exports pass model_keys=ALL_MODEL_KEYS (the
# n=600 2026-11-05 export has Models 1-5, the n=602 one Models 1-6; the
# 2026-11-06 trained-only export Models 1-8).
MODEL_KEYS = ("trained_80bps", "trained_80bps_then_15bps", "trained_80bps_then_12bps")

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
LAB_DRIVE = "/Volumes/Lab_Drive"
TRIAL_EXPORT_PARENT = os.path.join(LAB_DRIVE, "AEPO")
TRIAL_EXPORT_DATE = "2026-11-10"  # 2026-11-06: same trials, older RBTn names
# models added from the org models table by register_model (org_tables.score_models), after the
# hand-written MODEL_INFO above; numbers are assigned once and kept
REGISTERED_MODELS_FILE = os.path.join(PROJECT_ROOT, "trial_models.json")


def trial_export_folder(noise_type, n_trials):
    """<noise>_eval_modeA_trained_n<n>_<date> folder name of the current trained-only trial export."""
    return f"{noise_type}_eval_modeA_trained_n{n_trials}_{TRIAL_EXPORT_DATE}"


def checkpoint_path(key):
    """Absolute checkpoint path of a MODEL_INFO model."""
    info = MODEL_INFO[key]
    root = LAB_DRIVE if info["model_checkpoint_path_is_relative_to"] == "Lab_Drive root" else PROJECT_ROOT
    return os.path.abspath(os.path.join(root, info["model_checkpoint_path"]))


def _load_registered():
    if os.path.isfile(REGISTERED_MODELS_FILE):
        with open(REGISTERED_MODELS_FILE, encoding="utf-8") as f:
            MODEL_INFO.update(json.load(f))


def model_key_for_checkpoint(path):
    """MODEL_INFO key whose checkpoint is the file at path, or None."""
    real = os.path.realpath(path)
    return next((k for k in MODEL_INFO if os.path.realpath(checkpoint_path(k)) == real), None)


def _training_summary(config):
    if not config:
        return "unprocessed bubble noise (no config.json)"
    noise = "LibriSpeech mixes" if config.get("mode") == "librispeech" else "bubble noise"
    snrs = "/".join(f"{float(x):g}" for x in config.get("snr_db") or [])
    bps = "/".join(str(x) for x in config.get("bubbles_per_sec") or []) if noise == "bubble noise" else ""
    sp = config.get("spiral") if config.get("vocoder") in ("spyral", "spiral") else None
    return (f"{noise} at {snrs} dB SNR" + (f", {bps} bps" if bps else "")
            + (f"; final mixture vocoded with Spiral ({float(sp['spread']):g} dB/oct)" if sp else ", unprocessed"))


def register_model(key, label, checkpoint):
    """MODEL_INFO key for an org models-table row, adding the model (next model number, subject code =
    its job ID) to REGISTERED_MODELS_FILE when no MODEL_INFO model has that checkpoint file."""
    found = model_key_for_checkpoint(checkpoint)
    if found:
        return found
    if key in MODEL_INFO:
        raise ValueError(f"{key} is already a MODEL_INFO key with a different checkpoint")
    job = re.search(r"([0-9a-f]{8})-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", checkpoint)
    if not job:
        raise ValueError(f"{checkpoint} has no job UUID to name the model by")
    number = max(i["model_number"] for i in MODEL_INFO.values()) + 1
    real = os.path.realpath(checkpoint)
    on_drive = real.startswith(os.path.realpath(LAB_DRIVE) + os.sep)
    config_path = os.path.join(os.path.dirname(real), "config.json")
    config = json.load(open(config_path)) if os.path.isfile(config_path) else None
    model_id = f"model_{number}_" + re.sub(r"[^a-z0-9]+", "_", key.lower()).strip("_")
    entry = {
        "model_number": number,
        "model_id": model_id,
        "model_display_name": f"Model {number} - {label}",
        "model_description": f"Org models-table key {key}; trained on {_training_summary(config)}.",
        "model_checkpoint_path": os.path.relpath(real, os.path.realpath(LAB_DRIVE if on_drive else PROJECT_ROOT)),
        "model_checkpoint_path_is_relative_to": "Lab_Drive root" if on_drive else "phoneme-classification-main project root",
        "column_prefix": model_id,
        "subject_code": job.group(1),
    }
    registered = {}
    if os.path.isfile(REGISTERED_MODELS_FILE):
        with open(REGISTERED_MODELS_FILE, encoding="utf-8") as f:
            registered = json.load(f)
    registered[key] = entry
    tmp = REGISTERED_MODELS_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(registered, f, indent=2)
    os.replace(tmp, REGISTERED_MODELS_FILE)
    MODEL_INFO[key] = entry
    return key


_load_registered()
ALL_MODEL_KEYS = tuple(MODEL_INFO)

_CLEAN_STEM_RE = re.compile(r"^aa[A-Z]aa_w[35]_resamp$")


def snr_code(snr_db):
    """Signed two-digit SNR code for trial names: -28 -> '-28', 0 -> '00',
    +10 -> '10'. Raises ValueError for a non-integer SNR."""
    value = float(snr_db)
    if value != int(value):
        raise ValueError(f"SNR must be a whole number of dB for trial naming, got {snr_db!r}")
    v = int(value)
    return f"-{abs(v):02d}" if v < 0 else f"{v:02d}"


def proc_code(vocoder):
    """'Unp' (unprocessed) or 'Pro' (Spyral-processed) for trial names."""
    name = str(vocoder).strip().lower()
    if name in ("none", ""):
        return "Unp"
    if name.startswith(("spiral", "spyral")):
        return "Pro"
    raise ValueError(f"Unknown vocoder for trial naming: {vocoder!r}")


def _clean_stem(clean_file):
    stem = PurePosixPath(_posix_path(clean_file)).stem
    if not _CLEAN_STEM_RE.match(stem):
        raise ValueError(
            f"Clean file {clean_file!r} does not match aa[A-Z]aa_w[35]_resamp; refusing to name a trial from it"
        )
    return stem


def _trial_stem(clean_file, vocoder, snr_db, trial_number, subject=""):
    n = int(trial_number)
    if not 1 <= n <= 999:
        raise ValueError(f"Trial number must fit [0-9]{{3}} (1..999), got {trial_number!r}")
    return f"{_clean_stem(clean_file)}_{subject}{proc_code(vocoder)}_snr_{snr_code(snr_db)}_{n:03d}"


# test-audio code in result filenames, by evaluation vocoder
EVAL_AUDIO_CODE = {"none": "UNP", "spiral-40": "NSIE", "spiral-12": "BSIE"}


def result_csv_name(subject, vocoder, snr_db, noise_type, bps, kind):
    """<subject code><UNP|NSIE|BSIE>_SNR<snr>_<bps<n>|libri>_<kind>.csv, kind = 'confusion_matrix'
    or 'eval_results'; subject = job ID (or model_1); the audio code and SNR describe the test
    condition, not training."""
    noise = f"bps{int(bps)}" if noise_type == "bubble" else "libri"
    return (f"{subject}{EVAL_AUDIO_CODE[vocoder]}"
            f"_SNR{float(snr_db):g}_{noise}_{kind}.csv")


def trial_wav_name(clean_file, vocoder, snr_db, trial_number):
    """Shared presented-trial WAV filename (one file serves all model
    subjects, so no subject code): aa[A-Z]aa_w[35]_resamp_[Unp|Pro]_snr_<signed 2-digit>_<NNN>.wav"""
    return _trial_stem(clean_file, vocoder, snr_db, trial_number) + ".wav"


def subject_trial_id(clean_file, model_key, vocoder, snr_db, trial_number):
    """Per-subject manifest trial ID: aa[A-Z]aa_w[35]_resamp_<subject code>[Unp|Pro]_snr_<signed 2-digit>_<NNN>."""
    return _trial_stem(clean_file, vocoder, snr_db, trial_number,
                        subject=MODEL_INFO[model_key]["subject_code"])


def _trial_number_of(wide_row):
    """Trial index within its condition, from the wide row's trial_id or WAV name."""
    for text in (wide_row.get("trial_id", ""), wide_row.get("presented_trial_audio_file_name", "")):
        m = re.search(r"(\d+)(?:\.wav)?$", str(text))
        if m:
            return int(m.group(1))
    raise ValueError(f"Cannot recover a trial number from row {wide_row.get('trial_id')!r}")

_BASE_FIELDS = (
    "trial_id",
    "condition",
    "presented_stimulus_true_phoneme",
    "presented_trial_audio_file_name",
    "presented_trial_audio_path_from_export_root",
    "presented_trial_audio_path_from_this_csv",
    "source_clean_stimulus_file_name",
    "source_clean_stimulus_path_from_project_root",
    "vocoder",
    "spiral_spread_db_oct",
    "snr_db",
    "bubbles_per_sec",
)

_LEGACY_FIELDS = {
    "wav_file",
    "clean_file",
    "presented_stimulus",
    *(f"pred_{key}" for key in MODEL_KEYS),
    *(f"correct_{key}" for key in MODEL_KEYS),
}


def _posix_path(value):
    return str(value).replace("\\", "/")


def _model_choice(row, model_key):
    info = MODEL_INFO[model_key]
    prefix = info["column_prefix"]
    choice = row.get(f"{prefix}_chose_phoneme", row.get(f"pred_{model_key}", ""))
    correct = row.get(
        f"{prefix}_choice_was_correct_1_yes_0_no",
        row.get(f"correct_{model_key}", ""),
    )
    return choice, correct


def clarify_wide_row(row, *, audio_path_from_this_csv=None, model_keys=MODEL_KEYS):
    """Convert a legacy or already-clear manifest row to the clear schema."""
    audio_from_root = _posix_path(
        row.get("presented_trial_audio_path_from_export_root")
        or row.get("wav_file")
        or ""
    )
    if not audio_from_root:
        raise ValueError(f"Manifest row has no presented-trial audio path: {row!r}")

    clean_file = _posix_path(
        row.get("source_clean_stimulus_file_name")
        or row.get("clean_file")
        or ""
    )
    clean_file = PurePosixPath(clean_file).name
    if not clean_file:
        raise ValueError(f"Manifest row has no clean stimulus file: {row!r}")

    presented = (
        row.get("presented_stimulus_true_phoneme")
        or row.get("presented_stimulus")
        or clean_file[:5]
    )
    clear = {
        "trial_id": row.get("trial_id", ""),
        "condition": row.get("condition", ""),
        "presented_stimulus_true_phoneme": presented,
        "presented_trial_audio_file_name": (
            row.get("presented_trial_audio_file_name")
            or PurePosixPath(audio_from_root).name
        ),
        "presented_trial_audio_path_from_export_root": audio_from_root,
        "presented_trial_audio_path_from_this_csv": _posix_path(
            audio_path_from_this_csv
            or row.get("presented_trial_audio_path_from_this_csv")
            or audio_from_root
        ),
        "source_clean_stimulus_file_name": clean_file,
        "source_clean_stimulus_path_from_project_root": _posix_path(
            row.get("source_clean_stimulus_path_from_project_root")
            or f"{SOURCE_CLEAN_STIMULUS_DIR_FROM_PROJECT_ROOT}/{clean_file}"
        ),
        "vocoder": row.get("vocoder", ""),
        "spiral_spread_db_oct": row.get("spiral_spread_db_oct", ""),
        "snr_db": row.get("snr_db", ""),
    }
    if "bubbles_per_sec" in row:
        clear["bubbles_per_sec"] = row["bubbles_per_sec"]

    for model_key in model_keys:
        info = MODEL_INFO[model_key]
        prefix = info["column_prefix"]
        choice, recorded_correct = _model_choice(row, model_key)
        if choice == "":
            raise ValueError(f"Missing choice for {model_key} in row {row.get('trial_id')!r}")
        calculated_correct = int(choice == presented)
        if recorded_correct not in ("", None) and int(recorded_correct) != calculated_correct:
            raise ValueError(
                f"Recorded correctness disagrees with choice for {model_key} "
                f"in row {row.get('trial_id')!r}"
            )
        clear[f"{prefix}_chose_phoneme"] = choice
        clear[f"{prefix}_choice_was_correct_1_yes_0_no"] = calculated_correct

    known = set(_BASE_FIELDS) | _LEGACY_FIELDS | set(clear)
    for key, value in row.items():
        if key not in known and not key.startswith("model_"):
            clear[key] = value
    return clear


def rows_for_csv_location(rows, export_root, csv_path):
    """Copy clear rows with audio paths resolved from ``csv_path``'s folder."""
    export_root = Path(export_root).resolve()
    csv_dir = Path(csv_path).resolve().parent
    located = []
    for row in rows:
        audio_path = export_root / row["presented_trial_audio_path_from_export_root"]
        item = dict(row)
        item["presented_trial_audio_path_from_this_csv"] = _posix_path(
            os.path.relpath(audio_path, csv_dir)
        )
        located.append(item)
    return located


def wide_fieldnames(rows, model_keys=MODEL_KEYS):
    fields = [field for field in _BASE_FIELDS if any(field in row for row in rows)]
    for model_key in model_keys:
        prefix = MODEL_INFO[model_key]["column_prefix"]
        fields.extend((
            f"{prefix}_chose_phoneme",
            f"{prefix}_choice_was_correct_1_yes_0_no",
        ))
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    return fields


def write_csv(path, rows, fieldnames=None):
    """Atomically write rows to ``path`` using a temporary sibling file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(fieldnames or (list(rows[0]) if rows else []))
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="raise")
            writer.writeheader()
            writer.writerows(rows)
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass
        raise
    return path


def long_rows(wide_rows, model_keys=MODEL_KEYS):
    """One row per trial and model, explicitly naming who chose what.

    Each row keeps the shared ``trial_id`` (join key to the wide manifest)
    and adds ``model_subject_code`` (job ID, or model_1) plus the full
    per-subject ``subject_trial_id``
    (``aa[A-Z]aa_w[35]_resamp_<subject code>[Unp|Pro]_snr_<signed 2-digit>_<NNN>``).
    """
    rows = []
    for wide in wide_rows:
        clean_file = wide.get("source_clean_stimulus_file_name") or wide.get("clean_file", "")
        trial_number = _trial_number_of(wide)
        for model_key in model_keys:
            info = MODEL_INFO[model_key]
            prefix = info["column_prefix"]
            row = {
                field: wide.get(field, "")
                for field in _BASE_FIELDS
                if field in wide
            }
            row.update({
                "model_number": info["model_number"],
                "model_subject_code": info["subject_code"],
                "subject_trial_id": subject_trial_id(
                    clean_file, model_key, wide.get("vocoder", ""),
                    wide.get("snr_db", ""), trial_number),
                "model_id": info["model_id"],
                "model_display_name": info["model_display_name"],
                "model_description": info["model_description"],
                "model_checkpoint_path": info["model_checkpoint_path"],
                "model_checkpoint_path_is_relative_to": (
                    info["model_checkpoint_path_is_relative_to"]
                ),
                "model_chose_phoneme": wide[f"{prefix}_chose_phoneme"],
                "model_choice_was_correct_1_yes_0_no": (
                    wide[f"{prefix}_choice_was_correct_1_yes_0_no"]
                ),
            })
            rows.append(row)
    return rows


def long_fieldnames(rows):
    fields = [field for field in _BASE_FIELDS if any(field in row for row in rows)]
    fields.extend((
        "model_number",
        "model_subject_code",
        "subject_trial_id",
        "model_id",
        "model_display_name",
        "model_description",
        "model_checkpoint_path",
        "model_checkpoint_path_is_relative_to",
        "model_chose_phoneme",
        "model_choice_was_correct_1_yes_0_no",
    ))
    return fields


def model_legend_rows(model_keys=MODEL_KEYS):
    fields = (
        "model_number",
        "model_subject_code",
        "model_id",
        "model_display_name",
        "model_description",
        "model_checkpoint_path",
        "model_checkpoint_path_is_relative_to",
        "wide_manifest_choice_column",
        "wide_manifest_correctness_column",
    )
    rows = []
    for model_key in model_keys:
        info = MODEL_INFO[model_key]
        prefix = info["column_prefix"]
        row = {field: info[field] for field in fields[:7] if field in info}
        row["model_subject_code"] = info["subject_code"]
        row["wide_manifest_choice_column"] = f"{prefix}_chose_phoneme"
        row["wide_manifest_correctness_column"] = (
            f"{prefix}_choice_was_correct_1_yes_0_no"
        )
        rows.append(row)
    return rows, list(fields)


def manifest_readme_section(model_keys=MODEL_KEYS):
    """Markdown inserted into each export README; markers make it replaceable.
    The default (Models 1-3) text is what the 2026-11-02 exports carry."""
    guide = _README_GUIDE
    if tuple(model_keys) == MODEL_KEYS:
        return guide
    infos = [MODEL_INFO[k] for k in model_keys]
    names = [f"Model {i['model_number']}" for i in infos]
    columns = "".join(f"- `{i['column_prefix']}_chose_phoneme`\n" for i in infos)
    codes = ", ".join(f"Model {i['model_number']} = `{i['subject_code']}`" for i in infos)
    for old, new in (
        ("defines Model 1, Model 2, and Model 3 and gives their\n  checkpoint location.",
         f"defines {', '.join(names[:-1])}, and {names[-1]} and gives their\n  checkpoint location."),
        ("- `model_1_trained_at_80_bps_only_chose_phoneme`\n"
         "- `model_2_trained_at_80_bps_then_fine_tuned_at_15_bps_chose_phoneme`\n"
         "- `model_3_trained_at_80_bps_then_fine_tuned_at_12_bps_chose_phoneme`\n", columns),
        ("(`model_subject_code`: Model 1 = `model_1`, Model 2 = `cfa3369a`,\n  Model 3 = `ee43b824`)",
         f"(`model_subject_code`: {codes})"),
    ):
        assert guide.count(old) == 1, old
        guide = guide.replace(old, new)
    return guide


_README_GUIDE = """<!-- BEGIN GENERATED CSV GUIDE -->
## How to read the CSV files

- `manifest.csv` has **one row per presented trial**.
- `model_choices_long.csv` has **one row per trial per model**. Use this when
  filtering by model; the `model_chose_phoneme` column is always the choice
  made by the model named on that same row.
- A matching `model_choices_<condition>.csv` is stored beside each
  per-condition wide manifest.
- `model_legend.csv` defines Model 1, Model 2, and Model 3 and gives their
  checkpoint location.

### Which model chose which phoneme?

In the wide manifests, use these columns:

- `model_1_trained_at_80_bps_only_chose_phoneme`
- `model_2_trained_at_80_bps_then_fine_tuned_at_15_bps_chose_phoneme`
- `model_3_trained_at_80_bps_then_fine_tuned_at_12_bps_chose_phoneme`

Each has a matching `..._choice_was_correct_1_yes_0_no` column (`1` = correct,
`0` = incorrect). The true label is `presented_stimulus_true_phoneme`.

### Trial naming

- Presented-trial WAVs are shared by all models and named
  `aa[A-Z]aa_w[35]_resamp_[Unp|Pro]_snr_<signed 2-digit SNR>_<NNN>.wav`
  (e.g. `aaBaa_w3_resamp_Unp_snr_-28_001.wav`): `Unp` = unprocessed,
  `Pro` = Spyral-processed; SNR 0 dB is written `00` and +10 dB as `10`.
  `NNN` is the trial number (001-600) within its condition folder.
- In the long CSVs each model is also named by its subject code
  (`model_subject_code`: Model 1 = `model_1`, Model 2 = `cfa3369a`,
  Model 3 = `ee43b824`), and `subject_trial_id` gives the full per-subject
  trial name, e.g. `aaBaa_w3_resamp_cfa3369aPro_snr_-16_600`. The wide
  `trial_id` remains the shared join key across CSVs.

### Stimulus paths

- `presented_trial_audio_path_from_export_root`: the exact mixed/vocoded WAV
  presented to the models, relative to this export folder (the folder
  containing `manifest.csv`).
- `presented_trial_audio_path_from_this_csv`: the same WAV, relative to the
  folder containing the CSV currently being read. In the root CSVs it begins
  with `trials/...`; in a per-condition CSV stored beside its WAVs it is just
  the WAV filename.
- `source_clean_stimulus_path_from_project_root`: the clean source recording
  used to make the presented mix, relative to the
  `phoneme-classification-main` project root.
<!-- END GENERATED CSV GUIDE -->
"""

