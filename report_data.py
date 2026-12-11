"""Bridge the existing evaluation-result reader to the Quarto report."""

import argparse
import csv
import importlib.util
import json
import math
import os
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True


def chart_rows(report, noise, registry, selected):
    rows = []
    panels = report._charted_panels(registry, noise)
    for vocoder, models in panels.items():
        for x, condition in report._axis(noise, vocoder):
            for model in models:
                result, folder = report._get(selected, model, condition)
                rows.append({
                    "model": model["key"],
                    "label": model["label"],
                    "vocoder": vocoder,
                    "x": x,
                    "accuracy": report._pct(result["accuracy"]),
                    "n": result["n"],
                    "folder": folder,
                })
    return rows


def matrix_entry(report, result, condition, run_dir, vocoder):
    counts = result["confusion_counts"]
    matrix = [[counts[actual][predicted] for predicted in report.LABELS]
              for actual in report.LABELS]
    totals = [sum(row) for row in matrix]
    percentages = [[round(100 * count / total, 1) if total else None for count in row]
                   for row, total in zip(matrix, totals)]
    image = run_dir / f"{condition}_cm.png"
    return {
        "condition": condition,
        "vocoder": vocoder,
        "snr": float(result["snr_db"]),
        "accuracy": report._pct(result["accuracy"]),
        "folder": run_dir.name,
        "counts": matrix,
        "percentages": percentages,
        "image": str(image.resolve()) if image.is_file() else None,
    }


def confusion_rows(report, registry, selected, eval_dir):
    groups = []
    for model, rate, conditions in report._confusions("bubble", registry, selected):
        matrices = [matrix_entry(report, result, name, eval_dir / folder, vocoder)
                    for vocoder, name, result, folder, _ in conditions]
        groups.append({"model": model["key"], "rate": rate, "matrices": matrices})
    return groups


def pilot_payload(report, path):
    evaluation = json.loads(path.read_text(encoding="utf-8"))
    conditions = evaluation["conditions"]
    if (len(conditions) != 1 or report._noise(evaluation) != "bubble"
            or evaluation.get("spec_augment_eval") or evaluation["labels"] != report.LABELS):
        raise ValueError("Expected one standard bubble-noise evaluation with the lab's seven labels.")
    name, result = next(iter(conditions.items()))
    rate = result["bubbles_per_sec"]
    if (result["vocoder"] != "none" or
            name != f"none_snr{result['snr_db']:g}_bps{rate}"):
        raise ValueError("The pilot expects one intact bubble-noise result.")

    entry = matrix_entry(report, result, name, path.parent, "none")
    n = result["n"]
    correct = sum(row[i] for i, row in enumerate(entry["counts"]))
    if (n <= 0 or sum(map(sum, entry["counts"])) != n
            or not math.isclose(correct / n, result["accuracy"])):
        raise ValueError("The pilot's confusion counts, trial count and accuracy disagree.")

    checkpoint = Path(evaluation["model_path"])
    label = f"Baseline checkpoint ({checkpoint.parent.name}/{checkpoint.name})"
    registry = [{"key": "pilot", "path": str(checkpoint), "number": 1}]
    settings = evaluation.get("test_set") or {}
    input_source = "saved evaluation results"
    if settings.get("input") == "prepared_wavs":
        input_source = "prepared WAV clips"
    elif settings.get("n_mixes"):
        input_source = "generated bubble-noise mixes"
    return {
        "pilot": {"n": n, "correct": correct, "rate": rate, "snr": result["snr_db"],
                  "accuracy": entry["accuracy"], "run": path.parent.name,
                  "input_source": input_source},
        "models": [{"key": "pilot", "short": "Baseline", "label": label}],
        "labels": report.LABELS,
        "configurations": {"pilot": report._config_rows(
            evaluation.get("training_config"), None, registry, str(checkpoint.parent))},
        "confusion": [{"model": "pilot", "rate": rate, "matrices": [entry]}],
    }


def recover_training_configs(report, eval_dir, registry):
    """Use evaluation-time configs when the checkpoint's training folder is unavailable."""
    archived = {}
    for folder, result, model in report._runs(eval_dir, registry):
        config = result.get("training_config")
        key = model["key"]
        if model["training_config"] is not None or not config:
            continue
        previous = archived.get(key)
        if previous and previous[0] != config:
            raise ValueError(f"{key}: conflicting archived training settings in "
                             f"{previous[1]} and {folder}. Supply the checkpoint's config.json.")
        archived[key] = (config, folder)
    for model in registry:
        if model["key"] in archived:
            model["training_config"] = archived[model["key"]][0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, required=True)
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--models-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pilot-result", type=Path,
                        help="A results.json with one intact bubble-noise condition")
    args = parser.parse_args()

    if args.pilot_result is not None:
        import org_tables as report

        try:
            payload = pilot_payload(report, args.pilot_result.resolve())
        except (OSError, ValueError, KeyError) as exc:
            parser.exit(2, f"Unable to read pilot result: {exc}\n")
        args.output.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False),
                               encoding="utf-8")
        return

    project_dir = args.project_dir.absolute()
    eval_dir = project_dir / args.eval_dir
    sys.path.append(str(project_dir))
    missing = []
    if not project_dir.is_dir():
        missing.append(f"Python project directory: {project_dir}")
    if not any(eval_dir.glob("*/results.json")):
        missing.append(f"Evaluation inputs: expected {eval_dir}/<run>/results.json")
    for module in ("trial_manifest", "training_exposure"):
        if importlib.util.find_spec(module) is None:
            missing.append(f"Python module: {module}.py in the project or Python environment")
    if missing:
        parser.exit(2, "Report inputs missing:\n  - " + "\n  - ".join(missing) + "\n")

    with args.models_file.open(newline="", encoding="utf-8-sig") as handle:
        models = list(csv.reader(handle))
    required_columns = {"key", "short", "label", "checkpoint", "on_charts"}
    if len(models) < 2 or not required_columns.issubset(models[0]):
        parser.error("The models CSV needs the original five columns and at least one model.")

    output = args.output.absolute()
    os.chdir(project_dir)
    import org_tables as report

    try:
        registry = report.registry(models)
        recover_training_configs(report, eval_dir, registry)
        selected = report.load_conditions(eval_dir, registry)
        if not selected:
            parser.exit(2, "No reportable results matched the model registry. Check the checkpoint "
                           "paths against model_path in the evaluation JSON and the evaluation mode.\n")
        with tempfile.TemporaryDirectory(prefix="aepo-report-") as scratch:
            test_grid = report.test_conditions("test-conditions", models, eval_dir, scratch)
        configurations = {
            model["key"]: report._config_rows(
                model["training_config"], report._training_run(model)[1], registry,
                os.path.dirname(model["path"])
            )
            for model in registry
        }
        charts = {noise: chart_rows(report, noise, registry, selected)
                  for noise in ("bubble", "librispeech")}
        confusion = confusion_rows(report, registry, selected, eval_dir)
    except SystemExit as exc:
        if isinstance(exc.code, str):
            parser.exit(2, f"Unable to prepare report data: {exc.code} "
                           "Check the saved evaluations and model metadata.\n")
        raise
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(2, f"Unable to read report data: {exc}\n")

    payload = {
        "test_grid": [test_grid[0], *test_grid[2:]],
        "configurations": configurations,
        "models": [{key: model[key] for key in ("key", "short", "label")}
                   for model in registry],
        "labels": report.LABELS,
        "chance": report.CHANCE_PCT,
        "charts": charts,
        "confusion": confusion,
    }
    output.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
