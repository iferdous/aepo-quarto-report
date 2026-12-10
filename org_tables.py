"""Tables, figures and model scoring for the Org-Babel blocks in SPYRAL_COMPARISON.org.

Everything is driven by the org file's ``models`` table, passed to every Python
block as ``:var models=models`` (with ``:colnames no``, so its header row comes
along). Columns:

    key        short name used in table/CSV names, e.g. trained_80bps
    short      column header in the overall accuracy tables, e.g. 80bps
    label      legend text in the figures, e.g. "Trained @ 80 bps"
    checkpoint model.pt path (absolute, or relative to the project root)
    on_charts  yes/no: whether the model is drawn in the figures

Results are matched to models by checkpoint path. Conditions are keyed by
model, noise type, vocoder/spread, SNR and bps; the newest folder wins. Vocoded
conditions are only taken from runs whose ``test_set.spiral.applied_to`` is
``"mixture"`` (the final speech+noise mixture vocoded); earlier runs vocoded only
the clean speech and are skipped.

Each table is also written to ``<csv_dir>/<table name>.csv`` with descriptive
column names and described in ``<csv_dir>/index.csv``. The org files set
``csv_dir`` to ``<org file name>_tables/`` next to the org file being evaluated.

Relative paths resolve against the current directory, which is the blocks'
``:dir`` (the project root). Standard library only, so any Python Emacs runs
works; scoring runs evaluate_bubble.py with the project's pixi Python in the
background.

Trials per condition come from the org file's ``#+N_TRIALS:`` line (passed to the
blocks as ``:var n_trials``; DEFAULT_N_TRIALS when absent). A model counts as
scored only when its newest runs used that many trials; figure titles show the
count found in the results.

Command line (same scoring as the org block, without Emacs):
    pixi run python org_tables.py status   SPYRAL_COMPARISON.org
    pixi run python org_tables.py evaluate SPYRAL_COMPARISON.org [--wait]
"""
import csv
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import tempfile
from datetime import datetime

from trial_manifest import TRIAL_EXPORT_PARENT, register_model, result_csv_name, trial_export_folder
import trial_manifest
from training_exposure import CONDITION_MODES, allowed as _exposure_allows, describe

LABELS = ["aaBaa", "aaGaa", "aaKaa", "aaLaa", "aaMaa", "aaPaa", "aaVaa"]
BUBBLE_BPS = [15, 30, 40, 50, 80]
LIBRI_SNRS = [-10.0, 0.0, 10.0]
CHANCE_PCT = 14.3
VOCODERS = ["none", "spiral-40", "spiral-12"]
BUBBLE_SNR = {"none": -28.0, "spiral-40": -16.0, "spiral-12": -13.0}
VOCODER_LABEL = {"none": "Intact", "spiral-40": "Spyral -40", "spiral-12": "Spyral -12"}
INDEX_FIELDS = ["table", "csv_file", "kind", "noise_type", "vocoder", "vocoded_signal",
                "snr_db", "model", "values", "source_result_folders"]
REGISTRY_FIELDS = ["key", "short", "label", "checkpoint", "on_charts"]
# Optional models-table column: what each model is evaluated / tabulated / charted on,
# "trained" (default: its training vocoder and noise types, see training_exposure.py) or "all".
EVALUATE_ON = "evaluate_on"

# The evaluate_bubble.py settings every table expects (the paired configuration);
# --n-trials is added from the org file's #+N_TRIALS (602 = 43 mixes x 14 clean files).
DEFAULT_N_TRIALS = 602
EVAL_FLAGS = {
    "bubble": ["--vocoder", "none", "spiral-40", "spiral-12", "--snr-db", "-28",
               "--bubbles-per-sec", "15", "30", "40", "50", "80"],
    "librispeech": ["--noise-type", "librispeech", "--vocoder", "none", "spiral-40", "spiral-12",
                    "--snr-db", "-10", "0", "10"],
}
EXPECTED_CONDITIONS = {
    "bubble": {f"{v}_snr{BUBBLE_SNR[v]:g}_bps{b}" for v in VOCODERS for b in BUBBLE_BPS},
    "librispeech": {f"librispeech_{v}_snr{s:g}" for v in VOCODERS for s in LIBRI_SNRS},
}


def expected_conditions(m, noise):
    """The EXPECTED_CONDITIONS[noise] a model is evaluated on (empty: not evaluated on that noise)."""
    return {c for c in EXPECTED_CONDITIONS[noise]
            if allowed(m, noise, c.split("_")[1] if noise == "librispeech" else c.split("_")[0])}
STATE_FILE = ".org_scoring.json"

# figure colours/point types, by row position in the models table
STYLES = [("#1f77b4", 7, 1.3), ("#ff7f0e", 5, 1.3), ("#2ca02c", 9, 1.4), ("#9467bd", 13, 1.3),
          ("#d62728", 11, 1.4), ("#8c564b", 15, 1.3), ("#e377c2", 3, 1.3), ("#17becf", 1, 1.3),
          ("#bcbd22", 2, 1.3), ("#7f7f7f", 4, 1.3)]


# ---------------------------------------------------------------------------
# Models table
# ---------------------------------------------------------------------------

def _checkpoint_file(path):
    """A run folder -> the .pt file inside it, as evaluate_bubble.resolve_entry picks (results.json records that file)."""
    if not os.path.isdir(path):
        return path
    if os.path.isfile(os.path.join(path, "model.pt")):
        return os.path.join(path, "model.pt")
    pts = [f for f in os.listdir(path) if f.endswith((".pt", ".pth"))]
    return os.path.join(path, pts[0]) if len(pts) == 1 else os.path.join(path, "model.pt")


def registry(models):
    """Models table (rows, header first) -> list of dicts in table order."""
    rows = [list(r) for r in models if r is not None and r != "hline"]
    header = [str(h).strip() for h in rows[0]]
    missing = [f for f in REGISTRY_FIELDS if f not in header]
    if missing:
        raise SystemExit(f"models table is missing column(s) {missing}; it needs {REGISTRY_FIELDS} "
                         "and the blocks need :colnames no")
    out = []
    for i, r in enumerate(rows[1:]):
        if len(r) < len(header):
            raise SystemExit(f"models table row {i + 1} has {len(r)} cells but the header has {len(header)} "
                             f"({', '.join(header)}); is a cell missing? Row: {' | '.join(map(str, r))}")
        m = {f: str(r[header.index(f)]).strip() for f in REGISTRY_FIELDS}
        m["number"] = i + 1
        m["path"] = _checkpoint_file(os.path.abspath(os.path.expanduser(m["checkpoint"])))
        m["charted"] = m["on_charts"].lower() in ("yes", "y", "true", "1", "t")
        m["style"] = STYLES[i % len(STYLES)]
        m["evaluate_on"] = (str(r[header.index(EVALUATE_ON)]).strip().lower() if EVALUATE_ON in header else "") \
            or "trained"
        if m["evaluate_on"] not in CONDITION_MODES:
            raise SystemExit(f"models table row {i + 1}: {EVALUATE_ON} must be one of {CONDITION_MODES}, "
                             f"not {m['evaluate_on']!r}")
        m["training_config"] = _training_run(m)[0]
        out.append(m)
    keys = [m["key"] for m in out]
    if len(set(keys)) != len(keys):
        raise SystemExit(f"duplicate key in models table: {keys}")
    return out


def allowed(m, noise, vocoder):
    """True if registry model m is evaluated on (noise, vocoder) under its evaluate_on setting."""
    return _exposure_allows(m["training_config"], noise, vocoder, m["evaluate_on"])


def evaluated_on(m):
    return describe(m["training_config"], m["evaluate_on"])


def _panels(noise, models):
    """{vocoder: [models evaluated on it]} for the vocoders at least one of models is evaluated on."""
    panels = {v: [m for m in models if allowed(m, noise, v)] for v in VOCODERS}
    return {v: ms for v, ms in panels.items() if ms}


def read_org_keyword(org_path, name):
    """Value of an org file's #+NAME: keyword line, or None."""
    for line in open(org_path, encoding="utf-8"):
        m = re.match(rf"#\+{re.escape(name)}:\s*(.*?)\s*$", line, re.I)
        if m:
            return m.group(1)
    return None


def read_org_table(org_path, name="models"):
    """A named table from an org file as rows (header first), for command-line use."""
    lines = open(org_path, encoding="utf-8").read().split("\n")
    start = next(i for i, l in enumerate(lines) if l.strip() == f"#+NAME: {name}")
    rows, i = [], start + 1
    while i < len(lines) and lines[i].lstrip().startswith("|"):
        if not lines[i].lstrip().startswith("|-"):
            rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
        i += 1
    return rows


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

def _runs(eval_dir, reg):
    """(folder, results.json, model dict) for Mode A runs of listed models, oldest name first."""
    by_path = {m["path"]: m for m in reg}
    for name in sorted(os.listdir(eval_dir)) if os.path.isdir(eval_dir) else []:
        path = os.path.join(eval_dir, name, "results.json")
        if not os.path.isfile(path):
            continue
        with open(path) as f:
            d = json.load(f)
        m = by_path.get(os.path.abspath(d["model_path"]))
        if m is not None and not d.get("spec_augment_eval"):
            yield name, d, m


def _mixture_vocoded(d):
    return ((d.get("test_set") or {}).get("spiral") or {}).get("applied_to") == "mixture"


def _noise(d):
    return (d.get("test_set") or {}).get("noise_type", "bubble")


def load_conditions(eval_dir, reg):
    """{(model key, noise, vocoder, snr_db, bps): (condition dict, folder)}, newest folder wins."""
    data = {}
    for name, d, m in _runs(eval_dir, reg):
        ts = d.get("test_set") or {}
        mixture = _mixture_vocoded(d)
        for c in d["conditions"].values():
            if c["vocoder"] != "none" and not mixture:
                continue  # pre-2026-11-05 runs vocoded only the clean speech
            spread = c.get("spread", (ts.get("spiral") or {}).get("spread"))
            vocoder = "none" if c["vocoder"] == "none" else f"spiral{float(spread):g}"
            data[(m["key"], _noise(d), vocoder, float(c["snr_db"]), int(c["bubbles_per_sec"]))] = (c, name)
    return data


def _get(data, model, key):
    if not allowed(model, key[0], key[1]):
        raise SystemExit(f"Model {model['number']} ({model['key']}) is not evaluated on {key[0]} / {key[1]} "
                         f"({evaluated_on(model)}); set its {EVALUATE_ON} column to all to include it.")
    try:
        return data[(model["key"], *key)]
    except KeyError:
        raise SystemExit(f"Model {model['number']} ({model['key']}) has no mixture-vocoded result for "
                         f"{key}. Run the score-models block (or wait for it to finish), then re-run.") from None


def _newest_folders(eval_dir, reg):
    newest = {}
    for name, d, m in _runs(eval_dir, reg):
        if _mixture_vocoded(d):
            newest[(m["key"], _noise(d))] = (name, d)
    return newest


# ---------------------------------------------------------------------------
# CSV output and Org table text
# ---------------------------------------------------------------------------

def _write_csv(path, header, rows):
    """Write rows to path atomically; header None writes no header row."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp_", suffix=".csv", dir=os.path.dirname(path) or ".")
    with os.fdopen(fd, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if header is not None:
            w.writerow(header)
        w.writerows(rows)
    os.replace(tmp, path)


def _job_id(m):
    """First 8 characters of the training job UUID in a model's checkpoint path, or None."""
    found = _UUID.search(m["path"])
    return found.group(0)[:8] if found else None


def _subject(m):
    """Model code in result filenames: the job ID, or model_<n> for a local checkpoint (Model 1)."""
    return _job_id(m) or f"model_{m['number']}"


def _save(table, csv_dir, header, rows, job_id=None, csv_file=None, **meta):
    """Write <csv_dir>/<table>.csv (<table>_<job_id>.csv for one model's table, job_id = first 8
    characters of its job UUID; csv_file overrides the name) and update its row in
    <csv_dir>/index.csv; a file the table was saved under before (e.g. without the job ID) is removed."""
    csv_file = csv_file or (f"{table}_{job_id}.csv" if job_id else f"{table}.csv")
    _write_csv(os.path.join(csv_dir, csv_file), header, rows)
    index_path = os.path.join(csv_dir, "index.csv")
    entries = {}
    if os.path.isfile(index_path):
        with open(index_path, newline="", encoding="utf-8") as f:
            entries = {r["table"]: r for r in csv.DictReader(f)}
    for old in {entries.get(table, {}).get("csv_file") or "", f"{table}.csv"} - {"", csv_file}:
        if os.path.isfile(os.path.join(csv_dir, old)):
            os.remove(os.path.join(csv_dir, old))
    entries[table] = {"table": table, "csv_file": csv_file, **{k: meta.get(k, "") for k in INDEX_FIELDS[2:]}}
    _write_csv(index_path, INDEX_FIELDS, [[e.get(k, "") for k in INDEX_FIELDS] for _, e in sorted(entries.items())])


def _pct(x):
    return round(100 * x, 1)


def _signal(vocoder):
    return "none" if vocoder == "none" else "final speech+noise mixture"


_NUM = re.compile(r"^[-+]?(\d+(\.\d*)?|\.\d+)([eE][-+]?\d+)?$")


# rough header width (characters plus column padding) past which a table no longer fits the page
WIDE_TABLE_CHARS = 70


def latex_fit(header):
    """#+ATTR_LATEX line that keeps a wide table on the page: tabularx at \\textwidth, so long
    column headers wrap (at hyphens, and at underscores with the report's \\_ patch) instead of
    running off the right edge. Empty for tables that already fit."""
    if sum(len(str(h)) + 2 for h in header) <= WIDE_TABLE_CHARS:
        return ""
    cols = "l" + ">{\\raggedleft\\arraybackslash}X" * (len(header) - 1)
    return f"#+ATTR_LATEX: :environment tabularx :width \\textwidth :align {cols} :font \\small\n"


def org_table(rows):
    """Org table text for rows (None = rule), aligned like Org (numeric columns right)."""
    body = [["" if v is None else str(v) for v in r] for r in rows if r is not None]
    ncol = max(len(r) for r in body)
    body = [r + [""] * (ncol - len(r)) for r in body]
    widths = [max(len(r[c]) for r in body) for c in range(ncol)]
    numeric = []
    for c in range(ncol):
        cells = [r[c] for r in body if r[c]]
        numeric.append(sum(bool(_NUM.match(x)) for x in cells) >= 0.5 * len(cells))
    out, k = [], 0
    for r in rows:
        if r is None:
            out.append("|" + "+".join("-" * (w + 2) for w in widths) + "|")
            continue
        out.append("| " + " | ".join(x.rjust(w) if numeric[c] else x.ljust(w)
                                     for c, (x, w) in enumerate(zip(body[k], widths))) + " |")
        k += 1
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

def _axis(noise, vocoder, snr=None):
    """[(x value shown, condition key without model)] for one vocoder."""
    if noise == "bubble":
        snr = BUBBLE_SNR[vocoder] if snr is None else float(snr)
        return [(b, (noise, vocoder, snr, b)) for b in BUBBLE_BPS]
    return [(int(s), (noise, vocoder, s, 0)) for s in LIBRI_SNRS]


def overall_accuracy(table, noise, vocoder, snr=None, models=None, eval_dir="eval_results",
                     csv_dir="SPYRAL_COMPARISON_tables"):
    """Accuracy (%) of every model in the models table, per bps (bubble) or per SNR (librispeech)."""
    reg = [m for m in registry(models) if allowed(m, noise, vocoder)]
    if not reg:
        return [[f"No model in the models table is evaluated on {noise} / {vocoder}"]]
    data = load_conditions(eval_dir, reg)
    axis = _axis(noise, vocoder, snr)
    x_name = "test_bps" if noise == "bubble" else "test_SNR_dB"
    rows, folders = [], set()
    for x, key in axis:
        cells = []
        for m in reg:
            c, folder = _get(data, m, key)
            cells.append(_pct(c["accuracy"]))
            folders.add(folder)
        rows.append([x] + cells)
    _save(table, csv_dir, [x_name.lower()] + [f"{m['key']}_accuracy_pct" for m in reg], rows,
          kind="overall accuracy (%)", noise_type=noise, vocoder=vocoder, vocoded_signal=_signal(vocoder),
          snr_db=f"{axis[0][1][2]:g}" if noise == "bubble" else "", model=";".join(m["key"] for m in reg),
          values="percent correct", source_result_folders=";".join(sorted(folders)))
    return [[x_name] + [m["short"] for m in reg], None] + rows


def phoneme_table_name(noise, model_key, vocoder):
    return f"tbl-{'phoneme' if noise == 'bubble' else 'libri-phoneme'}-{model_key}-{vocoder}"


def phoneme_accuracy(table, model, noise, vocoder, snr=None, models=None, eval_dir="eval_results",
                     csv_dir="SPYRAL_COMPARISON_tables", data=None):
    """Per-phoneme accuracy (%) of one model (its key) per bps (bubble) or per SNR (librispeech)."""
    reg = registry(models)
    m = next((r for r in reg if r["key"] == model), None)
    if m is None:
        raise SystemExit(f"{model!r} is not in the models table")
    data = data if data is not None else load_conditions(eval_dir, reg)
    axis = _axis(noise, vocoder, snr)
    if noise == "bubble":
        heads, csv_heads = [f"{b} bps" for b, _ in axis], [f"bps_{b}_accuracy_pct" for b, _ in axis]
    else:
        heads = [f"{s:+g} dB" if s else "0 dB" for s in LIBRI_SNRS]
        csv_heads = [f"snr_{s:g}_db_accuracy_pct" for s in LIBRI_SNRS]
    conds = [_get(data, m, key) for _, key in axis]
    rows = [[lab] + [_pct(c["per_class_accuracy"][lab]) for c, _ in conds] for lab in LABELS]
    _save(table, csv_dir, ["phoneme"] + csv_heads, rows,
          kind="per-phoneme accuracy (%)", noise_type=noise, vocoder=vocoder, vocoded_signal=_signal(vocoder),
          snr_db=f"{axis[0][1][2]:g}" if noise == "bubble" else "", model=m["key"], values="percent correct",
          source_result_folders=";".join(sorted({f for _, f in conds})))
    return [[f"Phoneme ({VOCODER_LABEL[vocoder]})"] + heads, None] + rows


def phoneme_tables(noise, models, eval_dir="eval_results", csv_dir="SPYRAL_COMPARISON_tables"):
    """Org text: a captioned, named per-phoneme table for every model x vocoder (for :results raw)."""
    reg = registry(models)
    data = load_conditions(eval_dir, reg)
    out = []
    for m in reg:
        out.append(f"*Model {m['number']}: ={m['key']}= ({m['label']})*\n")
        vocoders = [v for v in VOCODERS if allowed(m, noise, v)]
        if not vocoders:
            out.append(f"Not evaluated on {noise} (evaluated on {evaluated_on(m)}).\n")
        for v in vocoders:
            name = phoneme_table_name(noise, m["key"], v)
            rows = phoneme_accuracy(name, m["key"], noise, v, models=models, eval_dir=eval_dir,
                                    csv_dir=csv_dir, data=data)
            if noise == "bubble":
                what = "Intact at -28 dB" if v == "none" else f"SPYRAL {v[6:]} at paired {BUBBLE_SNR[v]:g} dB"
            else:
                what = "LIBRISPEECH MIX, " + ("INTACT" if v == "none" else f"SPYRAL {v[6:]}")
            out.append(f"#+CAPTION: [{what} | Mode A | Model {m['number']} (={m['key']}=)] Per-Phoneme Accuracy (%)\n"
                       f"#+NAME: {name}\n{org_table(rows)}\n")
    return "\n".join(out)


def condition_name(noise, vocoder, x):
    """evaluate_bubble.py's condition name (results.json key and <name>_cm.png stem)."""
    if noise == "bubble":
        return f"{vocoder}_snr{BUBBLE_SNR[vocoder]:g}_bps{x}"
    return f"librispeech_{vocoder}_snr{x:g}"


VOC_CAPTION = {"none": "INTACT (vocoder=none)",
               "spiral-40": "SPYRAL-VOCODED (vocoder=spiral-40, spread=-40 dB/oct, final mixture vocoded)",
               "spiral-12": "SPYRAL-VOCODED (vocoder=spiral-12, spread=-12 dB/oct, final mixture vocoded)"}


def _confusions(noise, reg, data):
    """[(model, x, [(vocoder, condition name, condition dict, folder) per vocoder])] in document order."""
    xs = BUBBLE_BPS if noise == "bubble" else LIBRI_SNRS
    out = []
    for m in reg:
        vocoders = [v for v in VOCODERS if allowed(m, noise, v)]
        if not vocoders:
            out.append((m, None, []))
            continue
        for i, x in enumerate(xs):
            per_voc = []
            for v in vocoders:
                shown, key = _axis(noise, v)[i]
                c, folder = _get(data, m, key)
                per_voc.append((v, condition_name(noise, v, shown), c, folder, key))
            out.append((m, x, per_voc))
    return out


def confusion_matrices(noise, models, eval_dir="eval_results", csv_dir="SPYRAL_COMPARISON_tables"):
    """Org text in the earlier documents' style, for :results raw: for every model and bps (bubble)
    or SNR (librispeech), a captioned row-normalised confusion table (%) and the heatmap drawn by
    evaluate_bubble.py, per vocoder. Also writes each matrix's trial counts to
    <csv_dir>/<job ID><UNP|NSIE|BSIE>_SNR<snr>_<bps<n>|libri>_confusion_matrix.csv and all of them, exactly as stored in
    results.json, to <csv_dir>/confusion_<noise>.json."""
    reg = registry(models)
    data = load_conditions(eval_dir, reg)
    out, as_json, last_model = [], {}, None
    for m, x, per_voc in _confusions(noise, reg, data):
        if m is not last_model:
            out.append(f"*Model {m['number']}: ={m['key']}= ({m['label']})*\n")
            last_model = m
        if not per_voc:
            out.append(f"Not evaluated on {noise} (evaluated on {evaluated_on(m)}).\n")
            continue
        parts = []
        for v, cond, c, folder, key in per_voc:
            where = f"@ {key[2]:g} dB" if noise == "bubble" else ""
            parts.append(f"{VOCODER_LABEL[v]} {where} ({100 * c['accuracy']:.1f}%)".replace("  ", " "))
        axis = f"{x} bps" if noise == "bubble" else f"{x:+g} dB SNR (LibriSpeech mix)" if x else "0 dB SNR (LibriSpeech mix)"
        out.append(f"*Model {m['number']} (={m['key']}=), {axis} --- " + " vs. ".join(parts) + "*\n")
        for v, cond, c, folder, key in per_voc:
            counts, acc = c["confusion_counts"], 100 * c["accuracy"]
            where = f"at {key[3]} bps, {key[2]:g} dB SNR" if noise == "bubble" else f"at {key[2]:g} dB SNR, LibriSpeech mix"
            head = f"[{VOC_CAPTION[v]} | Mode A (Standard model.eval()) | Model {m['number']} (={m['key']}=)]"
            rows = [["True \\ Pred"] + LABELS + ["N"], None]
            for t in LABELS:
                n = sum(counts[t].values())
                rows.append([t] + [round(100.0 * counts[t][p] / n, 1) for p in LABELS] + [n])
            out.append(f"#+CAPTION: {head} Confusion Matrix (%) {where} (Overall = {acc:.1f}%)\n"
                       f"#+ATTR_LATEX: :placement [H]\n#+NAME: tbl-cm-{m['key']}-{cond}\n{org_table(rows)}\n")
            png = os.path.abspath(os.path.join(eval_dir, folder, f"{cond}_cm.png"))
            if os.path.isfile(png):
                out.append(f"#+CAPTION: {head} Confusion Matrix Heatmap {where} (Overall = {acc:.1f}%)\n"
                           f"#+ATTR_LATEX: :width 0.65\\textwidth :placement [H]\n[[file:{png}]]\n")
            name = f"tbl-confusion-{m['key']}-{cond}"
            # bare matrix: no header row or label column; rows = true phoneme, columns = predicted
            # phoneme then n_trials (both in LABELS order), last row = column sums
            matrix = [[counts[t][p] for p in LABELS] + [sum(counts[t].values())] for t in LABELS]
            matrix.append([sum(col) for col in zip(*matrix)])
            _save(name, csv_dir, None, matrix,
                  kind=(f"confusion matrix (trial counts, no headers; rows true {'/'.join(LABELS)} then a "
                        f"column-sum row; columns predicted {'/'.join(LABELS)} then n_trials)"),
                  noise_type=noise,
                  vocoder=v, vocoded_signal=_signal(v), snr_db=f"{key[2]:g}", model=m["key"],
                  values="trial counts", source_result_folders=folder, job_id=_job_id(m),
                  csv_file=result_csv_name(_subject(m), v, key[2], noise, key[3], "confusion_matrix"))
            as_json.setdefault(m["key"], {})[cond] = {
                "result_folder": folder, "vocoder": v, "vocoded_signal": _signal(v), "snr_db": key[2],
                "bubbles_per_sec": key[3], "n": c["n"], "accuracy": c["accuracy"], "confusion_counts": counts}
    os.makedirs(csv_dir, exist_ok=True)
    with open(os.path.join(csv_dir, f"confusion_{noise}.json"), "w") as f:
        json.dump(as_json, f, indent=2)
    return "\n".join(out)


def confusion_counts_json(noise, models, eval_dir="eval_results"):
    """The raw confusion_counts of every model x condition as JSON, in the earlier documents'
    layout (each true-phoneme row wrapped over two lines so it fits the page), for :wrap src json."""
    reg = registry(models)
    data = load_conditions(eval_dir, reg)
    entries = {}
    for m, _x, per_voc in _confusions(noise, reg, data):
        for v, cond, c, folder, _key in per_voc:
            entries.setdefault(m["key"], []).append((cond, c, folder))
    lines = ["{"]
    for m_idx, (key, conds) in enumerate(entries.items()):
        lines.append(f'  "{key}": {{')
        for c_idx, (cond, c, folder) in enumerate(conds):
            cm = c["confusion_counts"]
            lines += [f'    "{cond}": {{', f'      "result_folder": "{folder}",',
                      f'      "accuracy": {round(c["accuracy"], 4)},', '      "confusion_counts": {']
            for l_idx, lbl in enumerate(cm):
                items = [f'"{k}": {n}' for k, n in cm[lbl].items()]
                comma = "," if l_idx + 1 < len(cm) else ""
                lines.append(f'        "{lbl}": {{{", ".join(items[:4])},')
                lines.append(f'                  {", ".join(items[4:])}}}{comma}')
            lines += ["      }", "    }" + ("," if c_idx + 1 < len(conds) else "")]
        lines.append("  }" + ("," if m_idx + 1 < len(entries) else ""))
    lines.append("}")
    return "\n".join(lines)


def test_conditions(table, models=None, eval_dir="eval_results", csv_dir="SPYRAL_COMPARISON_tables"):
    """The bubble test grid as scored by the newest mixture-vocoded bubble run."""
    reg = registry(models)
    newest = {k: v for k, v in _newest_folders(eval_dir, reg).items() if k[1] == "bubble"}
    if not newest:
        raise SystemExit("no model has a mixture-vocoded bubble result yet; run the score-models block")
    folder = ";".join(sorted(n for n, _d in newest.values()))
    grid = {}
    for c in (c for _n, d in newest.values() for c in d["conditions"].values()):
        g = grid.setdefault(c["vocoder"], {"spread": c.get("spread"), "snr": set(), "bps": set(), "n": set()})
        g["snr"].add(c["snr_db"]); g["bps"].add(c["bubbles_per_sec"]); g["n"].add(c["n"])
    label = {"none": "Intact (=none=)", "spiral-40": "Spyral (=spiral-40=)", "spiral-12": "Spyral (=spiral-12=)"}
    rows = []
    for v in (v for v in VOCODERS if v in grid):
        g = grid[v]
        rows.append([label[v], "---" if g["spread"] is None else f"{g['spread']:g}",
                     ", ".join(f"{s:g}" for s in sorted(g["snr"])), ", ".join(str(b) for b in sorted(g["bps"])),
                     "---" if v == "none" else "final speech+noise mixture", ", ".join(str(n) for n in sorted(g["n"]))])
    _save(table, csv_dir, ["vocoder_condition", "spyral_spread_db_per_oct", "snr_db", "bubbles_per_sec",
                           "vocoded_signal", "trials_per_condition"],
          [[r[0].replace("=", "")] + r[1:] for r in rows],
          kind="bubble test conditions", noise_type="bubble", values="test-set settings",
          source_result_folders=folder)
    return [["Vocoder condition", "Spyral spread (dB/oct)", "SNR (dB)", "Bubbles per second",
             "Vocoded signal", "Trials per condition"], None] + rows


def _training_run(m):
    """(config.json, results.json history) saved next to a model's checkpoint; None where missing."""
    folder = os.path.dirname(m["path"])
    config = history = None
    if os.path.isfile(os.path.join(folder, "config.json")):
        with open(os.path.join(folder, "config.json")) as f:
            config = json.load(f)
    if os.path.isfile(os.path.join(folder, "results.json")):
        with open(os.path.join(folder, "results.json")) as f:
            history = json.load(f).get("history")
    return config, history


def _list(values, unit=""):
    return "/".join((f"{float(v):+g}" if float(v) else "0") if unit == " dB" else f"{v:g}" if isinstance(v, float)
                    else str(v) for v in values) + unit


NO_CONFIG = "none found next to the checkpoint"


def _config_rows(c, h, reg, folder):
    """[(setting, value)] for one model's training config c and history h, saved in folder."""
    if c is None:
        return None
    train4 = "lr" in c and "head_lr" not in c
    by_path = {m["path"]: m for m in reg}
    init = c.get("init_checkpoint")
    if init:
        src = by_path.get(os.path.abspath(init)) or by_path.get(os.path.abspath(os.path.join(init, "model.pt")))
        init = f"Model {src['number']} ({src['key']})" if src else init
    if c.get("mode") == "bubble":
        noise = f"bubble noise, {_list(c.get('snr_db', []), ' dB')} SNR, {_list(c.get('bubbles_per_sec', []))} bps"
    elif c.get("mode") == "librispeech":
        noise = f"LibriSpeech dev-clean, {_list(c.get('snr_db', []), ' dB')} SNR"
    else:
        noise = f"{c.get('mode')} ({c.get('dataset_name')})"
    if "vocoder" not in c:
        vocoder = "not recorded"
    elif c.get("vocoder") in (None, "none"):
        vocoder = "none"
    else:
        sp = c.get("spiral") or {}
        vocoder = (f"spiral {sp.get('spread', '?'):g} dB/oct ({sp.get('n_electrodes')} electrodes, "
                   f"{sp.get('n_carriers')} carriers), on the {sp.get('applied_to', 'speech')}")
    spec = c.get("spec_augment")
    spec = ("not recorded (WavLM default: on)" if spec is None else "off" if not spec else
            f"on, {c.get('mask_time_length') or 10}-frame time masks"
            + (f", mask prob {c['mask_time_prob']:g}" if c.get("mask_time_prob") is not None else ""))
    es = c.get("early_stop") or {}
    ran = len(h["train_loss"]) if h else None
    stopped = h.get("early_stopped_epoch") if h else None
    epochs = f"{c.get('epochs')}" + (f" (early-stopped after {stopped})" if stopped else
                                     f" (ran {ran})" if ran is not None and ran != c.get("epochs") else "")
    if train4:
        lr = f"{c.get('lr'):g} ({c.get('lr_schedule', 'none')} schedule)"
        warmup = f"{c.get('warmup_steps')} steps (backbone frozen)"
        head = c.get("head", "linear")
    else:
        lr = f"head {c.get('head_lr'):g}, WavLM {c.get('wavlm_lr'):g} (cosine)"
        warmup = f"{c.get('warmup_epochs')} epochs (backbone frozen)"
        head = "cosine" if c.get("cosine_head") else "linear MLP"
    return [
        ("Run folder", folder),
        ("Script", "train4.py" if train4 else "train3.py"),
        ("Run name", c.get("dataset_name")),
        ("Backbone", c.get("wavlm_model")),
        ("Head", head + (", layer weights" if c.get("layer_weights") else "")
                 + (f", pooled dropout {c['pooled_dropout']:g}" if c.get("pooled_dropout") else "")),
        ("Trainable layers", "all transformer layers" if c.get("unfreeze_all")
         else f"top {c.get('n_unfrozen_layers')} transformer layers"),
        ("Initialized from", init or "pretrained WavLM (new head)"),
        ("Training noise", noise),
        ("Mixes per file and condition", f"{c.get('n_mixes')} x {c.get('dur_s'):g} s"
         + (" (fresh mix every epoch)" if not train4 or c.get("fresh_mixes_each_epoch") else " (built once)")),
        ("Vocoder", vocoder),
        ("SpecAugment", spec),
        ("Epochs", epochs),
        ("Early stopping", f"patience {es['patience']}" if es.get("patience") else "off"),
        ("Warm-up", warmup),
        ("Batch size", c.get("batch_size")),
        ("Learning rate", lr),
        ("Weight decay / grad clip", f"{c.get('weight_decay'):g} / {c.get('grad_clip'):g}"),
        ("Seed", c.get("seed")),
        ("Final train loss / acc", f"{h['train_loss'][-1]:.4f} / {100 * h['train_acc'][-1]:.1f}%" if h else "not recorded"),
    ]


def model_configurations(table, models=None, csv_dir="SPYRAL_COMPARISON_tables"):
    """Training configuration of every model in the models table, one column per model, read from
    the config.json and results.json saved next to each checkpoint ("not recorded" where absent)."""
    reg = registry(models)
    per_model = [_config_rows(*_training_run(m), reg, os.path.dirname(m["path"])) for m in reg]
    settings = next((r for r in per_model if r), None)
    if settings is None:
        raise SystemExit("no model in the models table has a config.json next to its checkpoint")
    rows = []
    for i, (setting, _v) in enumerate(settings):
        rows.append([setting] + [str(r[i][1]) if r else NO_CONFIG if i == 0 else "---"
                                 for r in per_model])
    header = ["Setting"] + [f"Model {m['number']} ({m['short']})" for m in reg]
    _save(table, csv_dir, ["setting"] + [m["key"] for m in reg], rows, kind="model training configuration",
          model=";".join(m["key"] for m in reg), values="text",
          source_result_folders=";".join(os.path.dirname(m["path"]) for m in reg))
    return [header, None] + rows


_RUN_STAMP = re.compile(r"\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}")
_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


def run_folder_link(path):
    """Org link to a run folder, described by the first 8 characters of the job UUID in its path
    (e.g. [[file:/Volumes/Lab_Drive/models/cfa3369a-.../2026-10-31_20-34-35][cfa3369a]])."""
    m = _UUID.search(path)
    return f"[[file:{path}][{m.group(0)[:8]}]]" if m else f"[[file:{path}]]"


def model_configuration_tables(models, csv_dir="SPYRAL_COMPARISON_tables"):
    """Org text: one captioned two-column (Setting | Value) table per model, narrow enough for a
    LaTeX page (the value column wraps), named tbl-model-config-<key>; for :results raw.
    The side-by-side version of all models is written to <csv_dir>/tbl-model-config.csv."""
    reg = registry(models)
    wide = model_configurations("tbl-model-config", models=models, csv_dir=csv_dir)
    out = []
    for col, m in enumerate(reg, start=1):
        rows = [[r[0], r[col]] for r in wide[2:]]
        if rows[0][1] == NO_CONFIG:
            out.append(f"Model {m['number']} (={m['key']}=, {m['label']}): had no =config.json=. Could have been deleted.")
            continue
        name = f"tbl-model-config-{m['key']}"
        _save(name, csv_dir, ["setting", "value"], rows, kind="model training configuration", model=m["key"],
              values="text", source_result_folders=os.path.dirname(m["path"]), job_id=_job_id(m))
        shown = [[s, run_folder_link(v) if s == "Run folder" else v] for s, v in rows]
        out.append(f"#+CAPTION: Model {m['number']} (={m['key']}=, {m['label']}): training configuration\n"
                   f"#+NAME: {name}\n"
                   "#+ATTR_LATEX: :align lp{0.62\\textwidth} :placement [H]\n"
                   + org_table([["Setting", "Value"], None] + shown) + "\n")
    return "\n".join(out)


def result_folders(table, models=None, eval_dir="eval_results", csv_dir="SPYRAL_COMPARISON_tables"):
    """Newest mixture-vocoded Mode A result folder per model and noise type."""
    reg = registry(models)
    newest = _newest_folders(eval_dir, reg)
    rows = []
    for m in reg:
        for nt in ["bubble", "librispeech"]:
            if not expected_conditions(m, nt):
                rows.append([f"={m['key']}=", nt, f"(not evaluated: {evaluated_on(m)})", "", 0, 0])
                continue
            if (m["key"], nt) not in newest:
                rows.append([f"={m['key']}=", nt, "(not scored yet)", "", 0, 0])
                continue
            name, d = newest[(m["key"], nt)]
            rows.append([f"={m['key']}=", nt, f"={name}=", "final mixture", len(d["conditions"]),
                         sum(c["n"] for c in d["conditions"].values())])
    _save(table, csv_dir, ["model", "noise_type", "result_folder", "vocoded_signal", "conditions", "trials"],
          [[r[0].strip("="), r[1], str(r[2]).strip("="), r[3], r[4], r[5]] for r in rows],
          kind="result folders", values="folder names and counts",
          source_result_folders=";".join(sorted(n for n, _ in newest.values())))
    return [["Model", "Noise", "Result folder (eval_results/)", "Vocoded signal", "Conditions", "Trials"], None] + rows


def newest_runs_json(models=None, eval_dir="eval_results"):
    """JSON slice of the newest mixture-vocoded Mode A folder per model and noise type."""
    reg = registry(models)
    sliced = {}
    for (key, nt), (name, d) in sorted(_newest_folders(eval_dir, reg).items()):
        sliced.setdefault(key, {})[nt] = {
            "folder": name,
            "spec_augment_eval": d.get("spec_augment_eval"),
            "vocoded_signal": "final speech+noise mixture",
            "training_bps": (d.get("training_config") or {}).get("bubbles_per_sec"),
            "accuracy_by_condition": {k: round(v["accuracy"], 4) for k, v in d["conditions"].items()},
        }
    return json.dumps(sliced, indent=2)


# ---------------------------------------------------------------------------
# Figures: a gnuplot script is written for the charted models, then run
# ---------------------------------------------------------------------------

FIGURES = ("spyral_comparison_curve", "spyral_comparison_bars", "all_models_accuracy_modeA",
           "librispeech_modeA_curve")
# Condition colour code (gnuplot "#RRGGBB"; the lab's #RRGGBBAA values are fully opaque):
# Intact/unprocessed = red, NSIE (Spiral -40 dB/oct @ -16 dB) = green, BSIE (Spiral -12 dB/oct @ -13 dB) = purple.
VOC_COLOR = {"none": "#FF0066", "spiral-40": "#107F80", "spiral-12": "#40007F"}
BUBBLE_PANEL = {"none": "Intact (vocoder=none, -28 dB SNR)",
                "spiral-40": "NSIE: Spiral (-40 dB/oct, paired -16 dB SNR)",
                "spiral-12": "BSIE: Spiral (-12 dB/oct, paired -13 dB SNR)"}
LIBRI_PANEL = {"none": "Intact (vocoder=none)", "spiral-40": "NSIE: Spiral (spread = -40 dB/oct)",
               "spiral-12": "BSIE: Spiral (spread = -12 dB/oct)"}
VOC_LINE = {"none": (VOC_COLOR["none"], 7, 1.3, "Intact @ -28 dB"),
            "spiral-40": (VOC_COLOR["spiral-40"], 5, 1.3, "NSIE (Spiral -40) @ -16 dB"),
            "spiral-12": (VOC_COLOR["spiral-12"], 9, 1.4, "BSIE (Spiral -12) @ -13 dB")}
BUBBLE_TITLE = "Mode A (Standard model.eval()): {conds} (paired SNRs, {n})"
LIBRI_TITLE = "LibriSpeech Mix, Mode A (Standard model.eval()): {conds} ({n})"
TITLE_COND = {"bubble": {"none": "Intact @ -28 dB", "spiral-40": "NSIE (Spiral -40 dB/oct) @ -16 dB",
                         "spiral-12": "BSIE (Spiral -12 dB/oct) @ -13 dB"},
              "librispeech": {"none": "Intact", "spiral-40": "NSIE (Spiral -40 dB/oct)",
                              "spiral-12": "BSIE (Spiral -12 dB/oct)"}}


def _panel_title(v, text):
    """gnuplot set title for one vocoder's panel, in that condition's colour."""
    return f'set title "{text}" textcolor rgb "{VOC_COLOR[v]}" font ",13"'


def _title(noise, panels, n_label):
    conds = " vs. ".join(TITLE_COND[noise][v] for v in panels)
    return (BUBBLE_TITLE if noise == "bubble" else LIBRI_TITLE).format(conds=conds, n=n_label)
Y_AXIS = ['set yrange [0:105]', 'set ytics 0,10,100', 'set grid xtics ytics lw 1 lc rgb "#dddddd"']


def _gp_str(s):
    """gnuplot double-quoted string; underscores escaped so enhanced text shows them literally."""
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"').replace("_", "\\\\_") + '"'


def _gnuplot():
    for exe in (shutil.which("gnuplot"), "/opt/homebrew/bin/gnuplot", "/usr/local/bin/gnuplot", "/usr/bin/gnuplot"):
        if exe and os.path.exists(exe):
            return exe
    raise SystemExit("gnuplot not found (looked on PATH, /opt/homebrew/bin, /usr/local/bin, /usr/bin)")


def _n_label(data, panels, noise):
    """"n=602" (trials per condition in the plotted results), or "n=600-602" if they differ."""
    ns = sorted({_get(data, m, key)[0]["n"] for v, ms in panels.items() for m in ms for _x, key in _axis(noise, v)})
    return f"n={ns[0]}" if len(ns) == 1 else f"n={ns[0]}-{ns[-1]}"


def _plot_rows(noise, panels, data):
    """{vocoder: [[x, accuracy % per model in that panel...]]}: what each figure panel plots (plus the
    chance line); panels = _panels(noise, charted models)."""
    return {v: [[x] + [_pct(_get(data, m, key)[0]["accuracy"]) for m in ms]
                for x, key in _axis(noise, v)] for v, ms in panels.items()}


def _charted_panels(reg, noise):
    charted = [m for m in reg if m["charted"]]
    if not charted:
        raise SystemExit("no model has on_charts = yes")
    panels = _panels(noise, charted)
    if not panels:
        raise SystemExit(f"no model with on_charts = yes is evaluated on {noise} "
                         f"(set a model's {EVALUATE_ON} column to all to include it)")
    return panels


def model_run_id(m):
    """(first 8 characters of the job UUID or None, run name) for a registry model; the run name is the
    dataset_name in its config.json, else the folder above a timestamped run folder, else the file name."""
    m_uuid = _UUID.search(m["path"])
    config, _h = _training_run(m)
    folder = os.path.dirname(m["path"])
    run = (config or {}).get("dataset_name") or (
        os.path.basename(os.path.dirname(folder)) if _RUN_STAMP.fullmatch(os.path.basename(folder))
        else os.path.basename(m["path"]))
    return (m_uuid.group(0)[:8] if m_uuid else None), run


def _column_id(m):
    """Raw-data column header for a model: its job ID (first 8 characters), else its short name."""
    return model_run_id(m)[0] or m["short"]


def _id_caption(charted, link=True):
    """" Columns: cfa3369a = 80->15bps; ..." for a caption, keying each column header (_column_id) to
    its model. With link, the header links to that model's training-configuration table
    (tbl-model-config-<key>, from model_configuration_tables), which has the run name and folder; without
    a link the run name follows in parentheses. Models without a job ID are keyed to their run name."""
    parts = []
    for m in charted:
        uid, run = model_run_id(m)
        linked = link and _training_run(m)[0] is not None
        col = f"[[tbl-model-config-{m['key']}][{_column_id(m)}]]" if linked else f"={_column_id(m)}="
        if not uid:
            parts.append(f"{col} = ={run}=")
        else:
            parts.append(f"{col} = {m['short']}" + ("" if linked else f" (={run}=)"))
    return " Columns: " + "; ".join(parts) + "."


def figure_data(noise, models, eval_dir="eval_results", fig_dir="eval_results", csv_dir="SPYRAL_COMPARISON_tables",
                run_ids=True, link_configs=True):
    """Org text: the data gnuplot plots for the noise type's figures, one named table per vocoder
    (=tbl-gnuplot-<noise>-<vocoder>=, also written to csv_dir), for :results raw. With run_ids the
    caption names each model column's job UUID (first 8 characters), linked to the model's
    tbl-model-config-<key> table when link_configs (the document must include model_configuration_tables),
    else followed by the run name; the column headers are then those job IDs (short names otherwise)."""
    reg = registry(models)
    panels = _charted_panels(reg, noise)
    data = load_conditions(eval_dir, reg)
    x_name = "test_bps" if noise == "bubble" else "test_SNR_dB"
    out = []
    for v, rows in _plot_rows(noise, panels, data).items():
        charted = panels[v]
        name = f"tbl-gnuplot-{noise}-{v}"
        folders = sorted({_get(data, m, key)[1] for m in charted for _x, key in _axis(noise, v)})
        _save(name, csv_dir, [x_name.lower()] + [f"{m['key']}_accuracy_pct" for m in charted],
              rows, kind="figure data: overall accuracy (%)", noise_type=noise, vocoder=v,
              vocoded_signal=_signal(v), snr_db=f"{BUBBLE_SNR[v]:g}" if noise == "bubble" else "",
              model=";".join(m["key"] for m in charted), values="percent correct",
              source_result_folders=";".join(folders))
        panel = (BUBBLE_PANEL if noise == "bubble" else LIBRI_PANEL)[v]
        tsv = os.path.join(fig_dir, "gnuplot_src", f"{noise}_{v}.tsv")
        header = [x_name] + [_column_id(m) if run_ids else m["short"] for m in charted]
        out.append(f"#+CAPTION: [{panel} | Mode A | models with =on_charts= = yes] Plotted accuracy (%), "
                   f"gnuplot data file ={tsv}=." + (_id_caption(charted, link_configs) if run_ids else "") + "\n"
                   + latex_fit(header) + f"#+NAME: {name}\n" + org_table([header, None] + rows) + "\n")
    return "\n".join(out)


def make_figure(figure, models, eval_dir="eval_results", fig_dir="eval_results"):
    """Write <fig_dir>/<figure>.png for the models marked on_charts (the .gp script and its data
    go to <fig_dir>/gnuplot_src/) and return the PNG's absolute path, for :results file."""
    if figure not in FIGURES:
        raise SystemExit(f"unknown figure {figure!r}; one of {FIGURES}")
    reg = registry(models)
    noise = "librispeech" if figure == "librispeech_modeA_curve" else "bubble"
    panels = _charted_panels(reg, noise)
    charted = [m for m in reg if any(m in ms for ms in panels.values())]
    data = load_conditions(eval_dir, reg)
    src_dir = os.path.join(fig_dir, "gnuplot_src")
    os.makedirs(src_dir, exist_ok=True)
    png = os.path.abspath(os.path.join(fig_dir, f"{figure}.png"))

    # one data file per panel (vocoder): x, one accuracy column per model in that panel, chance
    files, chance_col = {}, {}
    for v, rows in _plot_rows(noise, panels, data).items():
        path = os.path.abspath(os.path.join(src_dir, f"{noise}_{v}.tsv"))
        with open(path, "w") as f:
            f.write("\t".join(["x"] + [m["key"] for m in panels[v]] + ["chance"]) + "\n")
            for r in rows:
                f.write("\t".join(str(c) for c in r + [CHANCE_PCT]) + "\n")
        files[v], chance_col[v] = path, len(panels[v]) + 2
    n_label = _n_label(data, panels, noise)
    n_panels = len(panels)
    width = 600 * n_panels

    def model_lines(v, bars=False):
        lines = []
        for i, m in enumerate(panels[v]):
            color, pt, ps = m["style"]
            if bars:
                using = f"{i + 2}:xtic(1)" if i == 0 else f"{i + 2}"
                lines.append(f'    "{files[v]}" every ::1 using {using} lc rgb "{color}" title {_gp_str(m["label"])}')
            else:
                lines.append(f'    "{files[v]}" using 1:{i + 2} with linespoints lw 2.5 pt {pt} ps {ps} '
                             f'lc rgb "{color}" title {_gp_str(m["label"])}')
        return lines

    def plot(lines):
        return "plot \\\n" + ", \\\n".join(lines)

    if figure in ("spyral_comparison_curve", "librispeech_modeA_curve"):
        bubble = figure == "spyral_comparison_curve"
        # LibriSpeech: legend below each panel, one entry per row (models + chance), the bottom margin
        # sized to its rows so it clears the tick labels and the x label however many models are charted
        key_rows = max(len(ms) for ms in panels.values()) + 1
        size = f"{width},580" if bubble else f"{width},{520 + 22 * key_rows}"
        gp = [f'set multiplot layout 1,{n_panels} title "{_title(noise, panels, n_label)}" '
              f'font "Helvetica-Bold,{13 if bubble else 14}"', ""]
        if bubble:
            gp += ['set xlabel "Test Bubbles Per Second (bps)"', 'set ylabel "Accuracy (%)"',
                   "set logscale x", "set xrange [12:100]", "set xtics (15, 30, 40, 50, 80)", *Y_AXIS,
                   "set key top left box opaque spacing 1.1", ""]
        else:
            gp += ['set xlabel "Test SNR (dB)"', 'set ylabel "Accuracy (%)"', "set xrange [-12:12]",
                   "set xtics (-10, 0, 10)", *Y_AXIS,
                   f"set key outside below center vertical maxrows {key_rows} box opaque spacing 1.1",
                   f"set bmargin {5 + math.ceil(1.15 * key_rows)}", ""]
        for v in panels:
            chance = (f'    "{files[v]}" using 1:{chance_col[v]} with lines lw 1.5 dt 3 lc rgb "#7f7f7f" '
                      'title "Chance (14.3%)"')
            gp += [_panel_title(v, (BUBBLE_PANEL if bubble else LIBRI_PANEL)[v]), plot(model_lines(v) + [chance]), ""]
    elif figure == "spyral_comparison_bars":
        size = f"{width},580"
        gp = [f'set multiplot layout 1,{n_panels} title "{_title(noise, panels, n_label)}" font "Helvetica-Bold,13"', "",
              'set xlabel "Test Bubbles Per Second (bps)"', 'set ylabel "Accuracy (%)"', "set yrange [0:110]",
              "set ytics 0,10,100", 'set grid ytics lw 1 lc rgb "#dddddd"', "set style data histogram",
              "set style histogram cluster gap 1.5", "set style fill solid 0.85 border -1", "set boxwidth 0.9",
              "set key top left box opaque", "", "# 50% reference line",
              'set arrow 1 from graph 0, first 50 to graph 1, first 50 nohead lw 1.5 dt 3 lc rgb "#666666"', ""]
        for v in panels:
            gp += [_panel_title(v, BUBBLE_PANEL[v]), plot(model_lines(v, bars=True)), ""]
        gp += ["unset arrow 1"]
    else:  # all_models_accuracy_modeA: one panel per charted model
        cols = 2 if len(charted) <= 4 else 3
        rows = math.ceil(len(charted) / cols)
        size = f"{625 * cols},{580 * rows}"
        gp = [f'set multiplot layout {rows},{cols} title "Mode A (Standard model.eval()): All Models Across '
              f'Vocoder Conditions (paired SNRs, {n_label})" font "Helvetica-Bold,14"', "",
              'set xlabel "Test Bubbles Per Second (bps)"', 'set ylabel "Accuracy (%)"', "set logscale x",
              "set xrange [12:100]", "set xtics (15, 30, 40, 50, 80)", *Y_AXIS,
              "set key top left box opaque spacing 1.1", ""]
        for m in charted:
            lines = [f'    "{files[v]}" using 1:{panels[v].index(m) + 2} with linespoints lw 2.5 pt {pt} ps {ps} '
                     f'lc rgb "{c}" title "{label}"' for v, (c, pt, ps, label) in VOC_LINE.items()
                     if v in panels and m in panels[v]]
            lines.append('    50 with lines lw 1.5 dt 2 lc rgb "#7f7f7f" title "50%"')
            title = f"Model {m['number']}: {m['key']}"
            gp += [f"set title {_gp_str(title)}", plot(lines), ""]

    script = "\n".join([f'set terminal pngcairo size {size} enhanced font "Helvetica,12"',
                        f'set output "{png}"', "", *gp, "unset multiplot", "set output", ""])
    gp_path = os.path.join(src_dir, f"{figure}.gp")
    with open(gp_path, "w") as f:
        f.write(script)
    r = subprocess.run([_gnuplot(), gp_path], capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"gnuplot failed on {gp_path}:\n{r.stderr}")
    return png


# ---------------------------------------------------------------------------
# Scoring models in the background
# ---------------------------------------------------------------------------

def _scored(eval_dir, reg, n_trials):
    """{(model key, noise)} with a mixture-vocoded Mode A run of n_trials trials covering every condition
    the model is evaluated on (expected_conditions)."""
    done = set()
    for _name, d, m in _runs(eval_dir, reg):
        if (_mixture_vocoded(d) and expected_conditions(m, _noise(d)) <= set(d["conditions"])
                and (d.get("test_set") or {}).get("n_trials") == n_trials):
            done.add((m["key"], _noise(d)))
    return done


def _project_python():
    env_py = os.path.join(os.getcwd(), ".pixi", "envs", "default", "bin", "python")
    if os.path.exists(env_py):
        return [env_py]
    return [shutil.which("pixi") or os.path.expanduser("~/.pixi/bin/pixi"), "run", "python"]


def _running(eval_dir):
    path = os.path.join(eval_dir, STATE_FILE)
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        state = json.load(f)
    try:
        os.kill(state["pid"], 0)
        return state
    except (OSError, KeyError):
        return None


def _launch(commands, names, task, eval_dir):
    """Run commands one after another in the background, logged; STATE_FILE marks the job as running.
    Returns (pid, log path)."""
    log = os.path.abspath(os.path.join(eval_dir, f"org_{task.replace(' ', '_')}_{datetime.now():%Y-%m-%d_%H-%M-%S}.log"))
    shell = " && ".join(" ".join(shlex.quote(a) for a in c) for c in commands)
    with open(log, "w") as f:
        f.write(f"$ {shell}\n\n")
        f.flush()
        proc = subprocess.Popen(["/bin/sh", "-c", shell], cwd=os.getcwd(), stdout=f, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, start_new_session=True)
    with open(os.path.join(eval_dir, STATE_FILE), "w") as f:
        json.dump({"pid": proc.pid, "log": log, "started": f"{datetime.now():%Y-%m-%d %H:%M}", "models": names,
                   "task": task}, f)
    return proc.pid, log


def missing_trial_exports(reg, n_trials, register=True):
    """{noise type: [MODEL_INFO keys]} of the models table's models with no per-trial CSV folder yet in
    that noise type's current trial export. register: add models not yet in MODEL_INFO to
    trial_models.json (otherwise they are listed under their org key and job ID). A local checkpoint
    outside MODEL_INFO (no job ID) is skipped."""
    missing = {}
    for m in reg:
        noises = [nt for nt in ("bubble", "librispeech") if expected_conditions(m, nt)]
        if not noises:
            continue
        key = trial_manifest.model_key_for_checkpoint(m["path"])
        if key is None and not _job_id(m):
            continue  # a local checkpoint outside MODEL_INFO has no job ID to name its CSVs by
        if key is None and register:
            key = register_model(m["key"], m["label"], m["path"])
        subject = trial_manifest.MODEL_INFO[key]["subject_code"] if key else _job_id(m)
        key = key or m["key"]
        for nt in noises:
            if not os.path.isdir(os.path.join(TRIAL_EXPORT_PARENT, trial_export_folder(nt, n_trials), "models", subject)):
                missing.setdefault(nt, []).append(key)
    return missing


def _trial_export_commands(missing, n_trials):
    return [_project_python() + ["export_trained_trials.py", "--parent", TRIAL_EXPORT_PARENT,
                                 "--noise-type", nt, "--n-trials", str(n_trials), "--models", *keys]
            for nt, keys in missing.items()]


def score_models(models, eval_dir="eval_results", start=True, wait=False, n_trials=None, export_trials=True):
    """Status of every model; starts evaluate_bubble.py for unscored ones (background unless wait).
    Once every model is scored, starts export_trained_trials.py for models without per-trial CSVs in the
    current trial export on the Lab Drive (export_trials=False skips this).
    n_trials: trials per condition (the org file's #+N_TRIALS); None/0 -> DEFAULT_N_TRIALS."""
    n_trials = int(n_trials) if n_trials else DEFAULT_N_TRIALS
    reg = registry(models)
    done = _scored(eval_dir, reg, n_trials)
    lines = [f"Trials per condition: {n_trials}", "",
             f"{'model':28} {'bubble':10} {'librispeech':12} checkpoint"]
    todo = {}
    for m in reg:
        status = []
        for nt in ("bubble", "librispeech"):
            if not expected_conditions(m, nt):
                status.append("n/a")
            elif (m["key"], nt) in done:
                status.append("scored")
            else:
                status.append("MISSING")
                todo.setdefault((nt, m["evaluate_on"]), []).append(m)
        flag = "" if os.path.exists(m["path"]) else "  (checkpoint not found)"
        lines.append(f"{m['key']:28} {status[0]:10} {status[1]:12} {m['checkpoint']}{flag}")
    todo = list(todo.items())
    state = _running(eval_dir)
    if state:
        return "\n".join(lines + ["", f"{state.get('task', 'scoring').capitalize()} is running "
                                      f"(pid {state['pid']}, started {state['started']}): "
                                      f"{state['models']}", f"Log: {state['log']}",
                                  "Re-run this block to check; when it finishes run C-c C-v b."])
    if not todo:
        lines += ["", "Every model is scored (n/a = not evaluated on that noise: see the "
                      f"{EVALUATE_ON} column). Run C-c C-v b to rebuild the tables and figures."]
        if not export_trials:
            return "\n".join(lines)
        if not os.path.isdir(TRIAL_EXPORT_PARENT):
            return "\n".join(lines + [f"Per-trial CSVs not checked: {TRIAL_EXPORT_PARENT} is not mounted."])
        missing = missing_trial_exports(reg, n_trials, register=start)
        if not missing:
            return "\n".join(lines + [f"Every model has per-trial CSVs in {TRIAL_EXPORT_PARENT}/"
                                       f"{trial_export_folder('<noise>', n_trials)}/."])
        commands = _trial_export_commands(missing, n_trials)
        todo_text = "; ".join(f"{nt}: {', '.join(keys)}" for nt, keys in missing.items())
        if not start:
            return "\n".join(lines + ["", "Would export per-trial CSVs:"]
                              + ["  " + " ".join(shlex.quote(a) for a in c) for c in commands])
        if wait:
            for c in commands:
                subprocess.run(c, check=True)
            return score_models(models, eval_dir, start=False, n_trials=n_trials)
        pid, log = _launch(commands, sorted({k for ks in missing.values() for k in ks}), "trial export", eval_dir)
        return "\n".join(lines + [f"Started exporting per-trial CSVs ({todo_text}) in the background (pid {pid}).",
                                   f"Log: {log}", "Re-run this block to check."])
    absent = sorted({m["key"] for _k, ms in todo for m in ms if not os.path.exists(m["path"])})
    if absent:
        return "\n".join(lines + ["", f"Not starting: checkpoint missing for {absent} (Lab Drive mounted?)."])
    commands = [_project_python() + ["evaluate_bubble.py", *[m["path"] for m in ms], *EVAL_FLAGS[nt],
                                     "--n-trials", str(n_trials), "--conditions", mode,
                                     "--out-dir", eval_dir] for (nt, mode), ms in todo]
    names = sorted({m["key"] for _k, ms in todo for m in ms})
    # the per-trial export runs after scoring, in the same background job
    exporting = export_trials and os.path.isdir(TRIAL_EXPORT_PARENT)
    if exporting:
        commands += _trial_export_commands(missing_trial_exports(reg, n_trials, register=start), n_trials)
    if not start:
        return "\n".join(lines + ["", "Would run:"] + ["  " + " ".join(shlex.quote(a) for a in c) for c in commands])
    if wait:
        for c in commands:
            subprocess.run(c, check=True)
        return score_models(models, eval_dir, start=False, n_trials=n_trials)
    pid, log = _launch(commands, names, "scoring", eval_dir)
    then = ("then exporting per-trial CSVs" if exporting
            else f"per-trial CSVs not exported: {TRIAL_EXPORT_PARENT} is not mounted")
    return "\n".join(lines + ["", f"Started scoring {names} in the background (pid {pid}), {then}; "
                                  "Emacs stays usable.",
                              f"Log: {log}",
                              "About 1-2 minutes per model while the test sets are cached (they are for the "
                              "current conditions).", "Re-run this block to check; when it finishes run C-c C-v b."])


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Score the org file's models table without Emacs.")
    ap.add_argument("command", choices=["status", "evaluate"])
    ap.add_argument("org_file")
    ap.add_argument("--table", default="models", help="#+NAME of the models table")
    ap.add_argument("--eval-dir", default="eval_results")
    ap.add_argument("--wait", action="store_true", help="evaluate: run in the foreground instead of the background")
    ap.add_argument("--n-trials", type=int, default=None,
                    help=f"trials per condition (default: the org file's #+N_TRIALS, else {DEFAULT_N_TRIALS})")
    args = ap.parse_args(argv)
    n_trials = args.n_trials or read_org_keyword(args.org_file, "N_TRIALS")
    print(score_models(read_org_table(args.org_file, args.table), args.eval_dir,
                       start=args.command == "evaluate", wait=args.wait, n_trials=n_trials))


if __name__ == "__main__":
    main()
