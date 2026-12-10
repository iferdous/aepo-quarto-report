library(ggplot2)

vocoder_labels <- c(none = "Intact", "spiral-40" = "Spyral -40", "spiral-12" = "Spyral -12")
vocoder_colors <- c(Intact = "#234F83", "Spyral -40" = "#007D68", "Spyral -12" = "#8B3C68")

report_theme <- function() {
  theme_minimal(base_size = 11) +
    theme(
      panel.grid.minor = element_blank(),
      panel.grid.major.x = element_blank(),
      strip.text = element_text(face = "bold", margin = margin(b = 5)),
      legend.position = "bottom",
      legend.title = element_blank()
    )
}

prepare_chart <- function(records, models, noise) {
  data <- do.call(rbind, lapply(records, as.data.frame, stringsAsFactors = FALSE))
  data$model <- factor(data$model, levels = vapply(models, `[[`, "", "key"))
  panels <- unname(vocoder_labels[data$vocoder])
  data$panel <- factor(panels, levels = unname(vocoder_labels))
  if (noise == "bubble") {
    data$condition <- factor(paste0(panels, " (", c(none = -28, "spiral-40" = -16,
                              "spiral-12" = -13)[data$vocoder], " dB)"),
                             levels = c("Intact (-28 dB)", "Spyral -40 (-16 dB)",
                                        "Spyral -12 (-13 dB)"))
  } else {
    data$condition <- data$panel
  }
  data
}

accuracy_plot <- function(data, noise, view = "lines", reference) {
  axis_label <- if (noise == "bubble") "Test bubbles per second" else "Test SNR (dB)"
  breaks <- sort(unique(data$x))
  model_keys <- levels(data$model)
  plotted_models <- model_keys[model_keys %in% data$model]
  trials <- range(data$n)
  trial_label <- if (trials[1] == trials[2]) {
    sprintf("%s trials per condition", trials[1])
  } else {
    sprintf("%s–%s trials per condition", trials[1], trials[2])
  }
  model_labels <- setNames(data$label, data$model)[model_keys]
  legend_labels <- function(keys) unname(model_labels[keys])
  reference_line <- geom_hline(yintercept = reference, linetype = "dashed",
                               colour = "#637083", linewidth = 0.45)
  p <- ggplot(data, aes(x, accuracy)) +
    scale_y_continuous(breaks = seq(0, 100, 20), limits = c(0, 100)) +
    labs(x = axis_label, y = "Accuracy (%)", subtitle = trial_label,
         caption = sprintf("Dashed line = %g%% reference", reference)) +
    report_theme()

  if (view == "bars") {
    return(p + aes(x = factor(x, levels = breaks), fill = model) +
             geom_col(position = "dodge", width = 0.82) + reference_line +
             facet_wrap(vars(condition), ncol = 1) +
             scale_fill_viridis_d(end = 0.8, limits = model_keys, breaks = plotted_models,
                                  labels = legend_labels, guide = guide_legend(ncol = 3)))
  }

  x_scale <- if (noise == "bubble") scale_x_log10(breaks = breaks) else scale_x_continuous(breaks = breaks)
  if (view == "models") {
    return(p + reference_line + aes(colour = panel, group = panel) +
             geom_line(linewidth = 0.75) + geom_point(size = 1.7) +
             x_scale + facet_wrap(vars(model), ncol = 3,
                                  labeller = as_labeller(model_labels, label_wrap_gen(26))) +
             scale_colour_manual(values = vocoder_colors))
  }

  shapes <- c(16, 17, 15, 18, 1, 2, 0, 5, 3, 4, 6, 7, 8, 9)
  p + reference_line + aes(colour = model, shape = model, group = model) +
    geom_line(linewidth = 0.75) + geom_point(size = 2) + x_scale +
    facet_wrap(vars(condition), ncol = 3) +
    scale_colour_viridis_d(end = 0.8, limits = model_keys,
                           breaks = plotted_models, labels = legend_labels,
                           guide = guide_legend(ncol = 3)) +
    scale_shape_manual(values = rep(shapes, length.out = length(model_keys)),
                       limits = model_keys, breaks = plotted_models, labels = legend_labels,
                       guide = guide_legend(ncol = 3))
}

figure_table <- function(data, short_names) {
  rates <- sort(unique(data$x))
  models <- unique(as.character(data$model))
  values <- data$accuracy[match(
    paste(rep(models, times = length(rates)), rep(rates, each = length(models))),
    paste(data$model, data$x)
  )]
  table <- data.frame(Model = unname(short_names[models]),
                      matrix(values, nrow = length(models)), check.names = FALSE)
  names(table)[-1] <- rates
  table
}

matrix_values <- function(entry, labels) {
  percentages <- unlist(lapply(entry$percentages, function(row) {
    vapply(row, function(value) if (is.null(value)) NA_real_ else value, 0.0)
  }))
  matrix(percentages, nrow = length(labels), byrow = TRUE,
         dimnames = list(labels, labels))
}

confusion_table <- function(entry, labels) {
  values <- matrix_values(entry, labels)
  totals <- vapply(entry$counts, function(row) sum(unlist(row)), 0.0)
  data.frame(`True / Predicted` = labels, values, N = totals, check.names = FALSE)
}

confusion_plot <- function(entries, labels) {
  panels <- vapply(entries, function(entry) {
    sprintf("%s (%g dB)\n%.1f%% accuracy", vocoder_labels[[entry$vocoder]],
            entry$snr, entry$accuracy)
  }, "")
  frames <- lapply(seq_along(entries), function(index) {
    values <- matrix_values(entries[[index]], labels)
    data.frame(true = rep(labels, times = length(labels)),
               predicted = rep(labels, each = length(labels)),
               percentage = as.vector(values), panel = panels[index])
  })
  data <- do.call(rbind, frames)
  data$panel <- factor(data$panel, levels = panels)
  data$annotation <- ifelse(is.na(data$percentage), "-", sprintf("%.1f", data$percentage))
  data$text_colour <- ifelse(!is.na(data$percentage) & data$percentage >= 58, "white", "#26364A")
  ggplot(data, aes(predicted, true, fill = percentage)) +
    geom_tile(colour = "white", linewidth = 0.25) +
    geom_text(aes(label = annotation, colour = text_colour), size = 2.45) +
    scale_colour_identity() +
    scale_fill_gradient(low = "#EDF5FB", high = "#123B62", limits = c(0, 100),
                        na.value = "#DDE4EA", name = "Row %") +
    scale_x_discrete(limits = labels) + scale_y_discrete(limits = rev(labels)) +
    facet_wrap(vars(panel), nrow = 1) + coord_fixed() +
    labs(x = "Predicted phoneme", y = "True phoneme") +
    report_theme() +
    theme(panel.grid = element_blank(), axis.text.x = element_text(angle = 40, hjust = 1),
          axis.text = element_text(size = 8), legend.title = element_text())
}
