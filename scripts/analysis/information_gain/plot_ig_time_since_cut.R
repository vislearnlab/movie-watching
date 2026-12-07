## plot_ig_time_since_cut.R
## ig_ci_waterfall by time since cut (500 ms windows): (A) each model's information gain explained (% of that window's
## ceiling), (B) shared and unique components, (C) the ceiling in bits; ribbons = 95% CI, segment bootstrap.
## Data from time_since_cut.py.
##
## Output: figures/information_gain/adults/ig_time_since_cut_cuts_<variant>.png
## Usage:  Rscript scripts/analysis/information_gain/plot_ig_time_since_cut.R [--variant knots_floor]

suppressPackageStartupMessages({
  library(dplyr)
  library(readr)
  library(ggplot2)
  library(patchwork)
  library(here)
})

a <- commandArgs(trailingOnly = TRUE)
VARIANT <- if ("--variant" %in% a) a[match("--variant", a) + 1] else "knots_floor"
OUT <- here("figures", "information_gain", "adults", sprintf("ig_time_since_cut_cuts_%s.png", VARIANT))
COLORS <- c(salience = "#1e4c7c", motion = "#357a76", semantics = "#f09937", shared = "#8a8984", `all three` = "#0b0b0b")
INK <- "#0b0b0b"; INK2 <- "#52514e"

d <- read_csv(here("data", "results", "information_gain", sprintf("time_since_cut_cuts_%s.csv", VARIANT)), show_col_types = FALSE) |>
  mutate(t = (t_start_s + t_end_s) / 2)
pct <- function(q, labels) d |> filter(quantity %in% q) |>
  mutate(label = factor(labels[match(quantity, q)], labels), across(c(estimate, lo, hi), ~ 100 * .x))

theme_ig <- theme_classic(base_size = 13) +
  theme(axis.text = element_text(color = INK2), axis.title = element_text(color = INK2),
        plot.title = element_text(size = 14, face = "bold"), legend.title = element_blank(),
        legend.position = "right", legend.text = element_text(color = INK, size = 11))
breaks <- seq(0, max(d$t_end_s), by = 1)
x_scale <- scale_x_continuous(breaks = breaks, limits = c(0, max(d$t_end_s)), expand = c(0, 0.05))

lines <- function(df, title, ylab) {
  ggplot(df, aes(t, estimate, color = label, fill = label)) +
    geom_hline(yintercept = 0, color = INK2, linewidth = 0.3) +
    geom_ribbon(aes(ymin = lo, ymax = hi), alpha = 0.15, color = NA) +
    geom_line(linewidth = 0.9) + geom_point(size = 1.6) +
    scale_color_manual(values = COLORS) + scale_fill_manual(values = COLORS) + x_scale +
    scale_y_continuous(labels = function(x) paste0(x, "%")) +
    labs(title = title, x = NULL, y = ylab) + theme_ig
}

pA <- lines(pct(c("prop_S", "prop_M", "prop_X", "prop_SMX"), c("salience", "motion", "semantics", "all three")),
            "A. Each model", "information gain explained\n(% of ceiling)")
pB <- lines(pct(c("shared", "unique_saliency", "unique_motion", "unique_meaning"), c("shared", "salience", "motion", "semantics")),
            "B. How the all three model breaks down (shared and unique)", "% of ceiling")
ceil <- d |> filter(quantity == "ceiling_bits")
pC <- ggplot(ceil, aes(t, estimate)) +
  geom_ribbon(aes(ymin = lo, ymax = hi), fill = INK, alpha = 0.12) +
  geom_line(color = INK, linewidth = 0.9) + geom_point(color = INK, size = 1.6) +
  geom_text(aes(y = min(lo) - 0.12, label = n_segments), size = 3.2, color = INK2) +
  x_scale + scale_y_continuous(limits = c(min(ceil$lo) - 0.2, NA)) +
  labs(title = "C. Ceiling (other viewers' gaze)", x = "time since cut (s; 500 ms windows, plotted at their centers)",
       y = "bits") + theme_ig

cap <- sprintf(paste0(
  "Main cuts models (floor and fitted curves, leave-one-clip-out) evaluated on each window's features; ceiling rebuilt per window.\n",
  "Ribbons = 95%% CI, bootstrap over cut segments (2,000 draws). Numbers in C = cut segments reaching that window (shown if >= 20);\n",
  "later windows include only longer segments. Clip onsets excluded. %d adults; >= 1 fixation per participant x window."),
  max(d$n_participants))
p <- (pA / pB / pC) + plot_layout(heights = c(1, 1, 0.7)) +
  plot_annotation(caption = cap, theme = theme(plot.caption = element_text(color = INK2, size = 10, hjust = 0)))
ggsave(OUT, p, width = 11, height = 11, dpi = 200, bg = "white")
cat("Saved", OUT, "\n")
