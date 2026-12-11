# Quarto conversion and validation

[Project home](../README.md) · [Editable Quarto report](../11_5_report.qmd) · [Generated PDF](../reports/model-evaluations-quarto.pdf)

## What changed

- The report layout and render settings moved from the [Org file](../11_5_report.org) to a Quarto document. The document uses knitr with LaTeX PDF output. The report text, section order, figure sizes, and input paths can be changed in RStudio.
- The models table moved to [models.csv](../models.csv). [report_data.py](../report_data.py) calls the original [org_tables.py](../org_tables.py) and [training exposure rules](../training_exposure.py) to match saved runs to models and select the eligible conditions.
- [report_plots.R](../report_plots.R) draws the comparison charts from the evaluation files. The legends sit below the plots, and the bubble bar panels are stacked vertically.
- Quarto uses the original purple-to-yellow confusion heatmap PNG from the same run and condition as each numeric table. When the PNG is absent, R draws a heatmap from that run's confusion counts in the same color style. The images show row proportions, and the tables show row percentages.
- The [Mac pilot](../README.md#mac-pilot) uses the same Quarto document to render one evaluation condition. The lab's evaluator writes its result and heatmap from the prepared WAVs.

## What we checked

The [Quarto PDF](../reports/model-evaluations-quarto.pdf) was built with the lab's supplied evaluation archive. It covers 14 models and contains 90 bubble-noise confusion matrices. Each matrix totals 602 trials, and its diagonal reproduces the reported accuracy. We checked all 96 plotted values against their source evaluation files.

The [original PDF](../11_9_report.pdf) covers 12 models. Use it to compare the report structure and any overlapping runs. For example, both PDFs report 19.8% accuracy for the 80-bps-trained model at 15 bubbles per second and −28 dB SNR with intact speech.

The full report was rendered again using all 90 original heatmap images. The embedded images match the evaluator's PNGs, and the selected chart values and confusion counts match the earlier Quarto report.

The Mac pilot scored 70 prepared trials on Apple Silicon using the lab's bundled baseline checkpoint. The new run scored 13 of 70 correctly (18.6%), and the pilot PDF reports those same values. Each true-phoneme row totals 10 trials.

Training configurations can come from the evaluation JSON when the original checkpoint folder is unavailable. Training history fields appear as unavailable if the original training history was absent.
