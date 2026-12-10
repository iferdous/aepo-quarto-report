# Conversion notes

[Project home](../README.md) · [Editable Quarto report](../11_5_report.qmd) · [Generated PDF](../reports/model-evaluations-quarto.pdf)

## What changed

- The report layout and render settings moved from the [Org file](../11_5_report.org) to a Quarto document. The document uses knitr with LaTeX PDF output. The report text, section order, figure sizes, and input paths can be changed in RStudio.
- The models table moved to [models.csv](../models.csv). [report_data.py](../report_data.py) calls the original [org_tables.py](../org_tables.py) and [training exposure rules](../training_exposure.py) to match saved runs to models and select the eligible conditions.
- [report_plots.R](../report_plots.R) draws the comparison charts and heatmaps from the values in the evaluation files. Comparison chart legends sit below the plots. The bubble bar panels are stacked vertically. The heatmaps show row percentages on a shared 0–100% scale and group vocoder conditions side by side when a model has multiple conditions.

## What we checked

The [Quarto PDF](../reports/model-evaluations-quarto.pdf) was built with the lab's supplied evaluation archive. It covers 14 models and contains 90 bubble-noise confusion matrices. Each matrix totals 602 trials, and its diagonal reproduces the reported accuracy. We checked all 96 plotted values against their source evaluation files.

The [original PDF](../11_9_report.pdf) covers 12 models. Use it to compare the report structure and any overlapping runs. For example, both PDFs report 19.8% accuracy for the 80-bps-trained model at 15 bubbles per second and −28 dB SNR with intact speech.

Training configurations can come from the evaluation JSON when the original checkpoint folder is unavailable. Training history fields appear as unavailable if the original training history was absent.
