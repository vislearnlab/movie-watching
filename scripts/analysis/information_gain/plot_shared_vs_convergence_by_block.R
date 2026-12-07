## plot_shared_vs_convergence_by_block.R
## Panel D of plot_shared_vs_convergence.R within each block: Spearman rho, across the block's segments, between gaze
## convergence and the shared / unique parts of the all-three model (% of each segment's ceiling); all blocks for
## reference. Data from shared_vs_convergence.py.
##
## Kids (--group kids): the kids' own IG vs kid-to-kid convergence (--conv self) or each kid's similarity to the adult
## group map (--conv adults).
##
## Output: figures/information_gain/<adults|kids-kidref>/shared_vs_convergence[_to_adults]_by_block_<set>_<variant>.png
## Usage:  Rscript scripts/analysis/information_gain/plot_shared_vs_convergence_by_block.R [--set slow_chopped --variant knots_floor
##           --group adults|kids --conv self|adults]

suppressPackageStartupMessages({
  library(dplyr)
  library(readr)
  library(ggplot2)
  library(here)
})

a <- commandArgs(trailingOnly = TRUE)
SET <- if ("--set" %in% a) a[match("--set", a) + 1] else "slow_chopped"
VARIANT <- if ("--variant" %in% a) a[match("--variant", a) + 1] else "knots_floor"
GROUP <- if ("--group" %in% a) a[match("--group", a) + 1] else "adults"
CONV <- if ("--conv" %in% a) a[match("--conv", a) + 1] else "self"
TAG <- paste0("shared_vs_convergence", if (CONV == "adults") "_to_adults" else "")
CONV_COL <- if (CONV == "adults") "adult_r" else "mean_pair_r"
CONV_LABEL <- c(adults_self = "gaze convergence (mean pairwise r)", kids_self = "kid-to-kid convergence (mean pairwise r among kids)",
                kids_adults = "kid-to-adult similarity (r between each kid's map and the adult group map)")[[paste0(GROUP, "_", CONV)]]
DATA <- here("data", "results", "information_gain", if (GROUP == "adults") "" else GROUP)
OUT <- here("figures", "information_gain", if (GROUP == "adults") "adults" else "kids-kidref",
            sprintf("%s_by_block_%s_%s.png", TAG, SET, VARIANT))
INK <- "#0b0b0b"; INK2 <- "#52514e"
source(here("scripts", "analysis", "block_colors.R"))  # BLOCK_COLORS
FILL <- c(BLOCK_COLORS, `all blocks` = "white")

st <- read_csv(file.path(DATA, sprintf("%s_stats_%s_%s.csv", TAG, SET, VARIANT)), show_col_types = FALSE) |>
  filter(convergence == CONV_COL)
parts <- tibble(measure = c("shared_prop", "unique_saliency_prop", "unique_motion_prop", "unique_meaning_prop"),
                label = c("shared", "unique\nsalience", "unique\nmotion", "unique\nsemantics"),
                key = c("shared", "salience", "motion", "semantics"))
d <- parts |> left_join(st, by = "measure") |>
  mutate(label = factor(label, parts$label), block = factor(ifelse(block == "all", "all blocks", block), names(FILL)))
n_seg <- d |> distinct(block, n_segments) |> arrange(block)
DODGE <- position_dodge(width = 0.82)

p <- ggplot(d, aes(label, rho, fill = block, color = block == "all blocks")) +
  annotate("rect", xmin = seq(0.5, 3.5, 2), xmax = seq(1.5, 4.5, 2), ymin = -Inf, ymax = Inf, fill = "#f1f0ec") +
  geom_hline(yintercept = 0, color = INK2, linewidth = 0.3) +
  geom_col(position = DODGE, width = 0.78, linewidth = 0.6) +
  geom_errorbar(aes(ymin = lo, ymax = hi), position = DODGE, width = 0.25, linewidth = 0.5, color = INK) +
  scale_fill_manual(values = FILL, labels = sprintf("%s (%d segments)", n_seg$block, n_seg$n_segments)) +
  scale_color_manual(values = c(`TRUE` = INK, `FALSE` = NA), guide = "none") +
  guides(fill = guide_legend(override.aes = list(color = c(NA, NA, NA, NA, INK)))) +
  scale_y_continuous(limits = c(-0.8, 0.8), breaks = seq(-0.75, 0.75, 0.25)) +
  labs(title = sprintf("Breakdown of the all-three model vs. %s, by block%s",
                       if (CONV == "adults") "kid-to-adult similarity" else "convergence", if (GROUP == "kids") " (kids)" else ""),
       x = NULL, y = sprintf("Spearman rho with %s\n(across segments)", if (CONV == "adults") "similarity to adults" else "convergence"),
       fill = NULL,
       caption = paste0("Each bar = rank correlation, across the block's ", SET, " segments, between that IG quantity ",
                        "(% of the segment's ceiling)\nand ", CONV_LABEL, ".",
                        if (GROUP == "kids") " IG: kids' own floor, ceiling and fitted curves." else "", "\n95% CI: bootstrap over ",
                        "segments within a block (2,000 draws; too few clips per block to resample clips, so these are ",
                        "narrower than a clip bootstrap);\nall blocks: bootstrap over clips.")) +
  theme_classic(base_size = 13) +
  theme(axis.text = element_text(color = INK2), axis.text.x = element_text(color = INK, size = 12),
        axis.title = element_text(color = INK2), plot.title = element_text(size = 14, face = "bold"),
        legend.position = "top", legend.justification = "left", legend.text = element_text(size = 11, color = INK),
        plot.caption = element_text(color = INK2, size = 10, hjust = 0))
ggsave(OUT, p, width = 12, height = 6.5, dpi = 200, bg = "white")
cat("Saved", OUT, "\n")
