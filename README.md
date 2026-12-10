# AEPO model evaluation report

Generate the lab's model evaluation PDF in RStudio from saved evaluation runs.

## Start here

| What you need | Where to go |
| --- | --- |
| See the finished report | [New Quarto PDF](reports/model-evaluations-quarto.pdf) |
| Edit the report in RStudio | [Quarto source](11_5_report.qmd) |
| Choose models and chart flags | [Model list](models.csv) |
| Edit charts or heatmaps | [R plotting functions](report_plots.R) |
| See what changed and how it was checked | [Conversion and validation notes](docs/conversion-notes.md) |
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

The report uses completed evaluations. [The conversion notes](docs/conversion-notes.md) explain how the Python result reader and R plotting functions fit together.
