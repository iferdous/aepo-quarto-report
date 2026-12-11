# AEPO model evaluation report

Generate the lab's model evaluation PDF in RStudio from saved evaluation runs.

## Start here

| What you need | Where to go |
| --- | --- |
| See the full lab report | [Quarto PDF with original heatmaps](reports/model-evaluations-quarto.pdf) |
| See the 602-trial Mac test | [Mac pilot PDF](reports/mac-evaluation-602.pdf) |
| Browse Sam's test clips and the lab source recordings | [Evaluation audio](audio/README.md) |
| Edit the report in RStudio | [Quarto source](11_5_report.qmd) |
| Choose models and chart flags | [Model list](models.csv) |
| Edit charts or heatmaps | [R plotting functions](report_plots.R) |
| Score prepared clips and render a test PDF | [Mac pilot](#mac-pilot) |
| See what changed and how it was checked | [Quarto conversion and validation](docs/quarto-conversion-and-validation.md) |
| Compare with Tristan's original | [Original Org source](11_5_report.org) · [Original PDF](11_9_report.pdf) |

## Render in RStudio

1. Have the lab's saved `eval_results` folder available. Keep the original run subfolders, including each `results.json`.
2. Open [11_5_report.qmd](11_5_report.qmd) in RStudio. In the YAML at the top, set `eval_dir` to the evaluation folder, using an absolute path if it is outside the project. If the archived result paths need updating, edit the `checkpoint` values in [models.csv](models.csv) to match `model_path` in the relevant evaluation JSON.
3. Click **Render**. The generated file is `11_5_report.pdf`. Use `project_dir` to change the root for relative model paths or load training metadata from the lab project. Set the `python` parameter if your Python executable has a different name or location.

The build needs Python 3, Quarto, LaTeX, and the R packages `knitr`, `rmarkdown`, `jsonlite`, and `ggplot2`. To install the R packages, run `install.packages(c("knitr", "rmarkdown", "jsonlite", "ggplot2"))` in R. Use `quarto install tinytex` to install LaTeX if needed.

The equivalent terminal command, run from the repo, is:

```sh
quarto render 11_5_report.qmd --to pdf -P "eval_dir:/path/to/eval_results"
```

The report uses completed evaluations. The [Quarto conversion and validation guide](docs/quarto-conversion-and-validation.md) explains how the Python result reader and R plotting functions fit together.

## Mac pilot

The [602-trial Mac pilot](reports/mac-evaluation-602.pdf) used the two-epoch smoke checkpoint and 43 fresh noise mixes per lab recording across 14 recordings. It scored 85 out of 602 (14.1%) and verified that Quarto could render a fresh local evaluation.

[evaluate_prepared.py](evaluate_prepared.py) scores one checkpoint on intact bubble-noise WAVs that have already been mixed. It uses the lab's `evaluate_bubble.py` for prediction and saves the usual `results.json` and confusion matrix PNG.

Use the lab's Python environment for model scoring. On Apple Silicon, this Python 3.12 setup worked with the bundled lab evaluator and baseline checkpoint:

```sh
python3.12 -m venv .pilot-venv
source .pilot-venv/bin/activate
python -m pip install torch==2.10.0 torchaudio==2.10.0 transformers==5.0.0 \
  soundfile==0.13.1 matplotlib==3.10.8 scikit-learn==1.8.0 "scipy>=1.17,<2" cffi tqdm
python -B evaluate_prepared.py --lab-project "/path/to/lab-project" \
  --checkpoint "/path/to/model.pt" --trials-dir "/path/to/prepared-wavs" \
  --out-dir pilot-results --snr-db -28 --bps 40
```

The filenames must start with the seven lab phoneme labels, and the audio must be mono at 16 kHz. The scorer uses the available accelerator by default, and `--device cpu` selects the CPU. Transformers needs access to the WavLM config and feature extractor for the checkpoint. A local cache can supply both.

In RStudio, set `pilot_result` to the exact `results.json` path printed by the scorer and set `pilot_author` to the name of the person preparing the pilot. Click **Render** to see the test condition, trial count, accuracy, and confusion matrix. For the full report, clear `pilot_result` and set `eval_dir` to the full run archive.

To save the pilot under a separate filename from the terminal:

```sh
quarto render 11_5_report.qmd --to pdf -P "pilot_result:/path/to/results.json" \
  -P "pilot_author:Your Name" \
  -M "title:Mac Model Evaluation Pilot" --output sam-mac-pilot.pdf
```
