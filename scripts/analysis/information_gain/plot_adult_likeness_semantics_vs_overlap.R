## plot_adult_likeness_semantics_vs_overlap.R
## What makes kids' gaze adult-like: semantics, salience, or the semantics-salience overlap? Standardized coefficients
## of kid-to-adult similarity (+ clip intercepts) on each part alone (A) and all three together (B), all blocks and per
## block. Parts from the adults' IG.
## Data from adult_likeness_semantics_vs_overlap.py.
##
## Output: figures/information_gain/kids-adultref/adult_likeness_semantics_vs_overlap_<set>_<variant>.png
## Usage:  Rscript scripts/analysis/information_gain/plot_adult_likeness_semantics_vs_overlap.R [--set slow_chopped --variant knots_floor]

suppressPackageStartupMessages({
  library(dplyr)
  library(readr)
  library(ggplot2)
  library(patchwork)
  library(here)
})

a <- commandArgs(trailingOnly = TRUE)
SET <- if ("--set" %in% a) a[match("--set", a) + 1] else "slow_chopped"
VARIANT <- if ("--variant" %in% a) a[match("--variant", a) + 1] else "knots_floor"
DATA <- here("data", "results", "information_gain", "kids")
OUT <- here("figures", "information_gain", "kids-adultref", sprintf("adult_likeness_semantics_vs_overlap_%s_%s.png", SET, VARIANT))
INK <- "#0b0b0b"; INK2 <- "#52514e"
source(here("scripts", "analysis", "block_colors.R"))  # BLOCK_COLORS
FILL <- c(BLOCK_COLORS, `all blocks` = "white")
THEME <- theme_classic(base_size = 13) +
  theme(plot.subtitle = element_text(color = INK2), axis.text = element_text(color = INK2), axis.title = element_text(color = INK2),
        plot.title = element_text(size = 14, face = "bold"), legend.text = element_text(size = 11, color = INK),
        legend.title = element_text(size = 11, color = INK2))

LABELS <- c(unique_semantics = "unique\nsemantics", unique_salience = "unique\nsalience", overlap = "semantics-salience\noverlap")
co <- read_csv(file.path(DATA, sprintf("adult_likeness_semantics_vs_overlap_coefs_%s_%s.csv", SET, VARIANT)), show_col_types = FALSE) |>
  mutate(label = factor(LABELS[predictor], LABELS), block = factor(ifelse(block == "all", "all blocks", block), names(FILL)))
n_seg <- co |> distinct(block, n_segments) |> arrange(block)
DODGE <- position_dodge(width = 0.82)
panel <- function(k, title, ylab) {
  ggplot(filter(co, kind == k), aes(label, beta, fill = block, color = block == "all blocks")) +
    annotate("rect", xmin = 1.5, xmax = 2.5, ymin = -Inf, ymax = Inf, fill = "#f1f0ec") +
    geom_hline(yintercept = 0, color = INK2, linewidth = 0.3) +
    geom_col(position = DODGE, width = 0.78, linewidth = 0.6) +
    geom_errorbar(aes(ymin = lo, ymax = hi), position = DODGE, width = 0.25, linewidth = 0.5, color = INK) +
    scale_fill_manual(values = FILL, labels = sprintf("%s (%d segments)", n_seg$block, n_seg$n_segments)) +
    scale_color_manual(values = c(`TRUE` = INK, `FALSE` = NA), guide = "none") +
    guides(fill = guide_legend(override.aes = list(color = c(NA, NA, NA, NA, INK)))) +
    labs(title = title, x = NULL, y = ylab, fill = NULL) +
    THEME + theme(axis.text.x = element_text(color = INK, size = 12))
}
pA <- panel("alone", "A. Each part alone", "standardized coefficient\n(kid-to-adult similarity ~ that part)")
pB <- panel("joint", "B. All three together", "standardized coefficient\n(kid-to-adult similarity ~ all three parts)")

p <- (pA | pB) + plot_layout(guides = "collect") &
  theme(legend.position = "top", legend.justification = "left")
p <- p + plot_annotation(
    title = "What makes kids' gaze adult-like: semantics, salience, or where semantics and salience overlap?",
    caption = paste0("Parts: adults' IG per ", SET, " segment, split over salience and semantics only (motion left out): ",
                     "unique semantics = IG(both) - IG(salience), unique salience = IG(both) - IG(semantics),\n",
                     "overlap = IG(salience) + IG(semantics) - IG(both); each as % of the adult ceiling. Outcome: kid-to-adult ",
                     "similarity, mean over kids of r(kid's map, adult group map). All fits z-scored with clip intercepts.\n",
                     "B: unique salience correlates -.8 with each of the other two parts, so the joint estimates are unstable (wide CIs). ",
                     "95% CI: bootstrap over clips (all blocks) or segments within a block (2,000 draws)."),
    theme = theme(plot.title = element_text(size = 15, face = "bold"), plot.caption = element_text(color = INK2, size = 9.5, hjust = 0)))
ggsave(OUT, p, width = 15, height = 7.5, dpi = 200, bg = "white")
cat("Saved", OUT, "\n")
