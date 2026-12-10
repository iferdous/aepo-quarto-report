"""Bridge the existing evaluation-result reader to the Quarto report."""

import argparse
import csv
import importlib.util
import json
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


def confusion_rows(report, registry, selected):
    groups = []
    for model, rate, conditions in report._confusions("bubble", registry, selected):
        matrices = []
        for vocoder, name, result, folder, key in conditions:
            counts = result["confusion_counts"]
            matrix = [[counts[actual][predicted] for predicted in report.LABELS]
                      for actual in report.LABELS]
            percentages = [[round(100.0 * count / sum(row), 1) if sum(row) else None
                            for count in row] for row in matrix]
            matrices.append({
                "condition": name,
                "vocoder": vocoder,
                "snr": key[2],
                "accuracy": report._pct(result["accuracy"]),
                "folder": folder,
                "counts": matrix,
                "percentages": percentages,
            })
        groups.append({"model": model["key"], "rate": rate, "matrices": matrices})
    return groups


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
    args = parser.parse_args()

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
        confusion = confusion_rows(report, registry, selected)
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
