## plot_shared_vs_convergence.R
## Per segment: gaze convergence (pairwise, mean over participants) vs (A) the shared part of the all-three model, % of
## ceiling, and (B) shared as a fraction of the all-three model's IG; Spearman rho with convergence, 95% CI from a clip
## bootstrap, laid out like ig_ci_waterfall: (C) each model, (D) shared and unique parts. Data from shared_vs_convergence.py.
##
## Output: figures/information_gain/adults/shared_vs_convergence_<set>_<variant>.png
## Usage:  Rscript scripts/analysis/information_gain/plot_shared_vs_convergence.R [--set slow_chopped --variant knots_floor]

suppressPackageStartupMessages({
  library(dplyr)
  library(readr)
  library(ggplot2)
  library(patchwork)
  library(here)
})
source(here("scripts", "analysis", "block_colors.R"))  # BLOCK_COLORS

a <- commandArgs(trailingOnly = TRUE)
SET <- if ("--set" %in% a) a[match("--set", a) + 1] else "slow_chopped"
VARIANT <- if ("--variant" %in% a) a[match("--variant", a) + 1] else "knots_floor"
DATA <- here("data", "results", "information_gain")
OUT <- here("figures", "information_gain", "adults", sprintf("shared_vs_convergence_%s_%s.png", SET, VARIANT))
INK <- "#0b0b0b"; INK2 <- "#52514e"
FEAT <- c(shared = "#8a8984", salience = "#1e4c7c", motion = "#357a76", semantics = "#f09937")

d <- read_csv(file.path(DATA, sprintf("shared_vs_convergence_%s_%s.csv", SET, VARIANT)), show_col_types = FALSE)
st <- read_csv(file.path(DATA, sprintf("shared_vs_convergence_stats_%s_%s.csv", SET, VARIANT)), show_col_types = FALSE) |>
  filter(convergence == "mean_pair_r")
rho_of <- function(m) with(filter(st, measure == m, block == "all"), sprintf("Spearman rho = %.2f [%.2f, %.2f], %d segments", rho, lo, hi, n_segments))

theme_ig <- theme_classic(base_size = 13) +
  theme(axis.text = element_text(color = INK2), axis.title = element_text(color = INK2),
        plot.title = element_text(size = 14, face = "bold"), plot.subtitle = element_text(color = INK2, size = 11),
        legend.title = element_blank(), legend.text = element_text(color = INK, size = 11))

scatter <- function(df, y, title, ylab, sub) {
  ggplot(df, aes(mean_pair_r, .data[[y]])) +
    geom_hline(yintercept = 0, color = INK2, linewidth = 0.3) +
    geom_point(aes(color = block, size = seg_dur_s), alpha = 0.7) +
    geom_smooth(method = "lm", formula = y ~ x, color = INK, linewidth = 0.8, se = FALSE) +
    scale_color_manual(values = BLOCK_COLORS) + scale_size_area(max_size = 3.5, guide = "none") +
    scale_y_continuous(labels = function(x) paste0(x, "%")) +
    labs(title = title, subtitle = sub, x = "gaze convergence (mean pairwise r)", y = ylab) + theme_ig
}

pA <- scatter(mutate(d, y = 100 * shared_prop), "y", "A. Shared IG vs. convergence", "shared (% of ceiling)", rho_of("shared_prop"))
pB <- scatter(filter(d, !is.na(shared_frac_of_all)) |> mutate(y = 100 * shared_frac_of_all), "y",
              "B. Share of the all-three model that is shared", "shared / all three (% of its IG)",
              paste0(rho_of("shared_frac_of_all"), " (all three > 0.05 bits)"))

rho_bars <- function(measures, labels, keys, title) {
  df <- tibble(measure = measures, label = factor(labels, labels), key = keys) |>
    left_join(filter(st, block == "all"), by = "measure")
  ggplot(df, aes(label, rho, fill = key)) +
    geom_hline(yintercept = 0, color = INK2, linewidth = 0.3) +
    geom_col(aes(color = key == "all"), width = 0.6, linewidth = 0.7) +
    geom_errorbar(aes(ymin = lo, ymax = hi), width = 0.18, linewidth = 0.6, color = INK) +
    geom_text(aes(y = ifelse(rho >= 0, hi, lo), label = sprintf("%.2f", rho), vjust = ifelse(rho >= 0, -0.7, 1.6)),
              size = 4, color = INK) +
    scale_fill_manual(values = c(FEAT, all = "white")) +
    scale_color_manual(values = c(`TRUE` = INK, `FALSE` = NA), guide = "none") +
    scale_y_continuous(limits = c(-0.62, 0.72), breaks = seq(-0.5, 0.75, 0.25)) +
    labs(title = title, x = NULL, y = "Spearman rho with convergence\n(across segments)") +
    theme_ig + theme(legend.position = "none", axis.text.x = element_text(color = INK, size = 11))
}
pC <- rho_bars(c("saliency_prop", "motion_prop", "meaning_prop", "all_prop"), c("salience", "motion", "semantics", "all three"),
               c("salience", "motion", "semantics", "all"), "C. Each model (as in the waterfall's A)")
pD <- rho_bars(c("shared_prop", "unique_saliency_prop", "unique_motion_prop", "unique_meaning_prop"),
               c("shared", "unique\nsalience", "unique\nmotion", "unique\nsemantics"),
               c("shared", "salience", "motion", "semantics"), "D. Breakdown of all three (as in the waterfall's B)")

ceil_rho <- filter(st, measure == "ig_ceiling", block == "all")
cap <- sprintf(paste0(
  "Segments: %s (cuts; slow clips in 5 equal chunks). Convergence: calc_gaze_convergence.py (its own exclusions), mean over ",
  "participants.\nIG: %s, 63 adults, group average per segment. Dot area = segment length. CIs: bootstrap over clips (2,000 draws).\n",
  "C-D: each bar = rank correlation, across segments, between that IG quantity (%% of the segment's ceiling) and convergence. ",
  "Ceiling (bits) vs convergence: rho = %.2f [%.2f, %.2f]."),
  SET, VARIANT, ceil_rho$rho, ceil_rho$lo, ceil_rho$hi)
p <- ((pA | pB) / (pC | pD)) + plot_layout(heights = c(1, 0.8), guides = "collect") +
  plot_annotation(caption = cap, theme = theme(plot.caption = element_text(color = INK2, size = 10, hjust = 0)))
ggsave(OUT, p, width = 13, height = 10, dpi = 200, bg = "white")
cat("Saved", OUT, "\n")
