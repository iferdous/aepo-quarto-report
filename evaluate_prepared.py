"""Score an intact bubble-noise WAV set with the lab's existing evaluator."""

import argparse
import os
import sys
from pathlib import Path
from types import SimpleNamespace

from org_tables import LABELS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab-project", type=Path, required=True,
                        help="Folder containing evaluate_bubble.py and its lab dependencies")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--trials-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--snr-db", type=float, default=-28.0)
    parser.add_argument("--bps", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    args = parser.parse_args()

    lab_project = args.lab_project.resolve()
    if not (lab_project / "evaluate_bubble.py").is_file():
        parser.error(f"No evaluate_bubble.py in {lab_project}")
    if args.bps < 1 or args.batch_size < 1:
        parser.error("--bps and --batch-size must be positive")
    paths = sorted(path for path in args.trials_dir.iterdir()
                   if path.is_file() and path.suffix.lower() == ".wav")
    if not paths:
        parser.error(f"No WAV files in {args.trials_dir}")

    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    sys.path.insert(0, str(lab_project))
    import evaluate_bubble as evaluator
    import soundfile
    import torch
    import train4_common

    if args.device != "auto":
        device = torch.device(args.device)
        if device.type == "mps" and not torch.backends.mps.is_available():
            parser.error("MPS is unavailable; choose --device cpu")
        evaluator.DEVICE = train4_common.DEVICE = device

    checkpoint, training_config = evaluator.resolve_entry(str(args.checkpoint.resolve()))
    if not evaluator.allowed(training_config, "bubble", "none"):
        parser.error("Choose a checkpoint trained on intact bubble-noise audio")
    stems = {path.name[:5] for path in paths}
    if stems != set(LABELS):
        parser.error(f"The WAV filenames should cover these seven phonemes: {', '.join(LABELS)}")

    waveforms = []
    for path in paths:
        audio, rate = soundfile.read(path, dtype="float32")
        if audio.ndim != 1 or rate != train4_common.SAMPLE_RATE or not audio.size:
            parser.error(f"Expected a non-empty, mono, {train4_common.SAMPLE_RATE} Hz WAV: {path}")
        waveforms.append(evaluator.prep(audio, rate))

    condition = ("none", args.snr_db, args.bps)
    settings = {"noise_type": "bubble", "n_trials": len(paths), "input": "prepared_wavs"}
    options = SimpleNamespace(out_dir=str(args.out_dir.resolve()), batch_size=args.batch_size,
                              noise_type="bubble", vocoder=["none"], conditions="trained")
    print(f"Scoring {len(paths)} prepared WAVs on {evaluator.DEVICE}.", flush=True)
    folder = evaluator.evaluate_model(checkpoint, {condition: (waveforms, [p.name for p in paths])},
                                      LABELS, settings, options, training_config)
    print(f"Saved run: {Path(folder) / 'results.json'}")


if __name__ == "__main__":
    main()
