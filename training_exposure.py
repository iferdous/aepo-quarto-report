"""Which test conditions a model is evaluated on, from the training config saved next to it.

Shared by evaluate_bubble.py (what to score) and org_tables.py (what to tabulate and chart).

"trained" (the default) keeps only what the model was exposed to in training:
  - vocoder: unprocessed models on unprocessed audio ("none") only; Spiral-trained models
    on every Spiral set (spiral-40 and spiral-12, whatever spread they were trained at), so
    vocoded models are not scored on unprocessed audio or vice versa;
  - noise: bubble-trained models on bubble noise only; LibriSpeech-trained models on
    LibriSpeech mixes and on bubble noise.
The bps / SNR sweeps are not restricted. "all" scores every condition.

A checkpoint without a config.json (e.g. the original 80 bps model.pt) is taken to be
an unprocessed bubble-noise model.
"""
CONDITION_MODES = ("trained", "all")


def trained_vocoder(training_config):
    """evaluate_bubble.py vocoder name the model was trained with ("none", "spiral-40", ...)."""
    c = training_config or {}
    if c.get("vocoder") in (None, "none"):
        return "none"
    spread = (c.get("spiral") or {}).get("spread")
    return "spiral" if spread is None else f"spiral{float(spread):g}"


def trained_noise_types(training_config):
    """Noise types a model may be evaluated on in "trained" mode."""
    mode = (training_config or {}).get("mode", "bubble")
    return {"bubble", "librispeech"} if mode == "librispeech" else {"bubble"}


def allowed(training_config, noise_type, vocoder, mode="trained"):
    """True if a model with this training config is evaluated on (noise_type, vocoder)."""
    if mode == "all":
        return True
    if mode != "trained":
        raise ValueError(f"unknown condition mode {mode!r}; one of {CONDITION_MODES}")
    if noise_type not in trained_noise_types(training_config):
        return False
    if trained_vocoder(training_config) == "none":
        return vocoder == "none"
    return vocoder.startswith("spiral")


def describe(training_config, mode="trained"):
    """Short text of what a model is evaluated on, for logs and notes."""
    if mode == "all":
        return "every condition"
    noises = " + ".join(sorted(trained_noise_types(training_config)))
    note = "" if training_config else " (no config.json: assumed unprocessed bubble noise)"
    trained = trained_vocoder(training_config)
    vocoders = "vocoder none only" if trained == "none" else f"every Spiral vocoder (trained on {trained})"
    return f"{noises}, {vocoders}{note}"
