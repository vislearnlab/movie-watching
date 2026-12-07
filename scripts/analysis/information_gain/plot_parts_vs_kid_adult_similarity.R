## plot_parts_vs_kid_adult_similarity.R
## Per segment, 2 x 2: kid-to-adult similarity (adult_r, mean over kids +/- 1 SE across kids) vs each part of the all-three
## model in the kids' own IG (shared, unique salience, unique motion, unique semantics; % of the kid ceiling, or --units bits),
## colored by block.
## Spearman rho per panel (all segments: clip bootstrap CI; per block: segment bootstrap). Data from IG_GROUP=kids
## shared_vs_convergence.py --conv adults.
##
## Output: figures/information_gain/kids/parts_vs_kid_adult_similarity_<set>_<variant>[_bits].png
## Usage:  Rscript scripts/analysis/information_gain/plot_parts_vs_kid_adult_similarity.R [--set slow_chopped --variant knots_floor --units bits]

suppressPackageStartupMessages({
  library(dplyr)
  library(readr)
  library(ggplot2)
  library(patchwork)
  library(here)
})
source(here("scripts", "analysis", "block_colors.R"))

a <- commandArgs(trailingOnly = TRUE)
SET <- if ("--set" %in% a) a[match("--set", a) + 1] else "slow_chopped"
VARIANT <- if ("--variant" %in% a) a[match("--variant", a) + 1] else "knots_floor"
INK <- "#0b0b0b"; INK2 <- "#52514e"
DATA <- here("data", "results", "information_gain", "kids")
BITS <- "--units" %in% a && a[match("--units", a) + 1] == "bits"
PARTS <- c(shared_prop = "shared", unique_saliency_prop = "unique salience", unique_motion_prop = "unique motion",
           unique_meaning_prop = "unique semantics")
if (BITS) names(PARTS) <- c("shared_bits", "unique_saliency", "unique_motion", "unique_meaning")

d <- read_csv(file.path(DATA, sprintf("shared_vs_convergence_to_adults_%s_%s.csv", SET, VARIANT)), show_col_types = FALSE)
st <- read_csv(file.path(DATA, sprintf("shared_vs_convergence_to_adults_stats_%s_%s.csv", SET, VARIANT)), show_col_types = FALSE) |>
  filter(convergence == "adult_r", measure %in% names(PARTS))

panel <- function(m) {
  x <- if (BITS) d[[m]] else 100 * d[[m]]
  lim <- if (BITS) range(x) else if (m == "shared_prop") c(-25, max(x)) else quantile(x, c(0.02, 0.98))  # display only
  s <- filter(st, measure == m)
  sa <- filter(s, block == "all")
  blk <- filter(s, block != "all")
  txt <- sprintf("all: rho %.2f [%.2f, %.2f]\n%s", sa$rho, sa$lo, sa$hi,
                 paste(sprintf("%s %.2f [%.2f, %.2f]", blk$block, blk$rho, blk$lo, blk$hi), collapse = "\n"))
  ggplot(d |> mutate(x = x), aes(x, adult_r, color = block)) +
    geom_vline(xintercept = 0, color = INK2, linewidth = 0.3) +
    geom_errorbar(aes(ymin = adult_r - adult_r_se, ymax = adult_r + adult_r_se), width = 0, linewidth = 0.3, alpha = 0.45) +
    geom_point(size = 1.5, alpha = 0.8) +
    geom_smooth(method = "lm", formula = y ~ x, se = FALSE, linewidth = 0.7) +
    geom_smooth(aes(group = 1), method = "lm", formula = y ~ x, se = FALSE, linewidth = 0.9, color = INK, linetype = "dashed") +
    annotate("label", x = -Inf, y = -Inf, label = txt, hjust = -0.03, vjust = -0.05, size = 2.9, color = INK,
             fill = "white", label.size = 0, alpha = 0.85) +
    scale_color_manual(values = BLOCK_COLORS, name = NULL) +
    scale_x_continuous(labels = function(v) if (BITS) v else paste0(v, "%")) +
    coord_cartesian(xlim = lim) +
    labs(title = if (BITS) PARTS[[m]] else sprintf("%s (%d off-axis)", PARTS[[m]], sum(x < lim[1] | x > lim[2])),
         x = if (BITS) "bits" else "% of kid ceiling",
         y = "kid-to-adult similarity (r)") +
    theme_classic(base_size = 12) +
    theme(axis.text = element_text(color = INK2), axis.title = element_text(color = INK2),
          plot.title = element_text(size = 13, face = "bold"))
}

p <- wrap_plots(lapply(names(PARTS), panel), ncol = 2) + plot_layout(guides = "collect") &
  theme(legend.position = "top", legend.justification = "left")
p <- p + plot_annotation(caption = paste0(
  "Dot = one ", SET, " segment (", nrow(d), "). x: shared or unique part of the all-three model in the kids' own IG (kid floor, kid curves, ",
  "ceiling = other kids), ", if (BITS) "in bits" else "% of the segment's kid ceiling", ".\n",
  "y: mean over kids of the Pearson r across 120 tiles between the kid's map and the adult group mean map; whiskers = +/- 1 SE across kids.\n",
  "Spearman rho [95% CI]: all segments, clip bootstrap; per block, segment bootstrap. Lines = least-squares fits per block (solid), all segments (dashed).\n",
  if (BITS) "All segments shown." else "x axis shows shared from -25% and the unique parts between their 2nd and 98th percentiles; off-axis segments are still in rho and the lines."),
  theme = theme(plot.caption = element_text(color = INK2, size = 9.5, hjust = 0)))
out <- here("figures", "information_gain", "kids", sprintf("parts_vs_kid_adult_similarity_%s_%s%s.png", SET, VARIANT, if (BITS) "_bits" else ""))
dir.create(dirname(out), recursive = TRUE, showWarnings = FALSE)
ggsave(out, p, width = 13, height = 11, dpi = 200, bg = "white")
cat("Saved", out, "\n")
