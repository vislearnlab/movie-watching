## plot_shared_vs_kid_adult_similarity_adultref.R
## Per segment, kids scored against the adult map: shared part of the all-three model (left: bits; right: % of the segment's
## adult-map ceiling), or with --parts unique the unique semantics and unique salience parts (% of ceiling), vs kid-to-adult similarity (adult_r, mean +/- 1 SE over kids), colored by block; all-three-negative
## segments excluded. Data from shared_vs_kid_adult_similarity_adultref.py.
##
## Output: figures/information_gain/kids/{shared,unique}_vs_kid_adult_similarity_<set>_kids_adultref_excl_all3neg.png
## Usage:  Rscript scripts/analysis/information_gain/plot_shared_vs_kid_adult_similarity_adultref.R [--set cuts --parts unique]

suppressPackageStartupMessages({
  library(dplyr)
  library(readr)
  library(ggplot2)
  library(patchwork)
  library(here)
})
source(here("scripts", "analysis", "block_colors.R"))

a <- commandArgs(trailingOnly = TRUE)
SET <- if ("--set" %in% a) a[match("--set", a) + 1] else "cuts"
UNIQUE <- "--parts" %in% a && a[match("--parts", a) + 1] == "unique"
INK <- "#0b0b0b"; INK2 <- "#52514e"
DATA <- here("data", "results", "information_gain", "kids")

d_all <- read_csv(file.path(DATA, sprintf("shared_vs_kid_adult_similarity_segments_%s_kids_adultref.csv", SET)), show_col_types = FALSE)
d <- d_all |> filter(!all3_negative) |> mutate(block = factor(block, names(BLOCK_COLORS)))
st <- read_csv(file.path(DATA, sprintf("shared_vs_kid_adult_similarity_stats_%s_kids_adultref.csv", SET)), show_col_types = FALSE)

panel <- function(m, xlab, pct) {
  s <- filter(st, measure == m)
  sa <- filter(s, block == "all"); blk <- filter(s, block != "all")
  txt <- sprintf("all: rho %.2f [%.2f, %.2f]\n%s", sa$rho, sa$lo, sa$hi,
                 paste(sprintf("%s %.2f [%.2f, %.2f]", blk$block, blk$rho, blk$lo, blk$hi), collapse = "\n"))
  ggplot(d |> mutate(x = if (pct) 100 * .data[[m]] else .data[[m]]), aes(x, adult_r, color = block)) +
    geom_vline(xintercept = 0, color = INK2, linewidth = 0.3) +
    geom_errorbar(aes(ymin = adult_r - adult_r_se, ymax = adult_r + adult_r_se), width = 0, linewidth = 0.35, alpha = 0.5) +
    geom_point(size = 1.9, alpha = 0.85) +
    geom_smooth(method = "lm", formula = y ~ x, se = FALSE, linewidth = 0.8) +
    geom_smooth(aes(group = 1), method = "lm", formula = y ~ x, se = FALSE, linewidth = 1, color = INK, linetype = "dashed") +
    annotate("label", x = Inf, y = -Inf, label = txt, hjust = 1.02, vjust = -0.05, size = 3, color = INK, fill = "white",
             label.size = 0, alpha = 0.85) +
    scale_color_manual(values = BLOCK_COLORS, name = NULL) +
    scale_x_continuous(labels = function(v) if (pct) paste0(v, "%") else v) +
    labs(x = xlab, y = "kid-to-adult similarity (r with adult mean map)") +
    theme_classic(base_size = 13) +
    theme(axis.text = element_text(color = INK2), axis.title = element_text(color = INK2))
}

p <- (if (UNIQUE) panel("unique_meaning_prop", "unique semantics (% of the segment's ceiling)", TRUE) |
        panel("unique_saliency_prop", "unique salience (% of the segment's ceiling)", TRUE)
      else panel("shared_bits", "shared information (bits above the kid floor)", FALSE) |
        panel("shared_prop", "shared information (% of the segment's ceiling)", TRUE)) +
  plot_layout(guides = "collect") +
  plot_annotation(caption = sprintf(paste0(
    "Dot = one %s segment (%d; the %d where salience, motion and semantics IG are all negative are excluded, as in the slide waterfall).\n",
    "x: %s, kids scored against the adult map (kid floor, adult curves refit on the kid floor, ceiling = adult mean gaze); ",
    "segment means over kids.\n",
    "y: mean over the segment's kids of the Pearson r across 120 tiles between the kid's map and the adult group mean map; whiskers = +/- 1 SE across kids.\n",
    "Spearman rho [95%% CI]: all segments, clip bootstrap; per block, segment bootstrap. Lines = least-squares fits per block (solid), all segments (dashed)."),
    if (SET == "cuts") "unchopped" else "slow_chopped (slow clips chopped into ~3 s)", nrow(d), sum(d_all$all3_negative),
    if (UNIQUE) "unique part = all-three model minus the model without that feature, / the segment's ceiling" else "shared part of the all-three model"),
    theme = theme(plot.caption = element_text(color = INK2, size = 9.5, hjust = 0))) &
  theme(legend.position = "top", legend.justification = "left")
out <- here("figures", "information_gain", "kids", sprintf("%s_vs_kid_adult_similarity_%s_kids_adultref_excl_all3neg.png", if (UNIQUE) "unique" else "shared", SET))
dir.create(dirname(out), recursive = TRUE, showWarnings = FALSE)
ggsave(out, p, width = 14, height = 7, dpi = 200, bg = "white")
cat("Saved", out, "\n")
