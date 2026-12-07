## plot_adult_similarity_by_block.R
## Kid-to-adult similarity by block, unchopped segments (left) vs slow clips chopped into ~3 s (right): bar = mean over kids, dot =
## one kid's mean over their segments in that block, thin lines join each kid across blocks. All-three-negative segments excluded
## (as the slide waterfall). Data from adult_similarity_by_block.py --set cuts and --set slow_chopped.
##
## Output: figures/information_gain/kids/adult_similarity_by_block_cuts_vs_slow_chopped_kids_adultref.png
## Usage:  Rscript scripts/analysis/information_gain/plot_adult_similarity_by_block.R

suppressPackageStartupMessages({
  library(dplyr)
  library(readr)
  library(ggplot2)
  library(patchwork)
  library(here)
})
source(here("scripts", "analysis", "block_colors.R"))

INK <- "#0b0b0b"; INK2 <- "#52514e"
TITLES <- c(cuts = "Unchopped segments (slow ~15 s)", slow_chopped = "Slow clips chopped into ~3 s")

panel <- function(set) {
  d <- read_csv(here("data", "results", "information_gain", "kids", sprintf("adult_similarity_by_kid_block_%s_kids_adultref.csv", set)),
                show_col_types = FALSE) |> mutate(block = factor(block, names(BLOCK_COLORS)))
  set.seed(0)
  d <- d |> mutate(x = as.integer(block) + runif(n(), -0.15, 0.15))
  bm <- d |> group_by(block) |> summarise(m = mean(adult_r), n = n(), .groups = "drop")
  ggplot(d) +
    geom_col(data = bm, aes(block, m, fill = block), width = 0.65, alpha = 0.35) +
    geom_line(aes(x, adult_r, group = participant), color = INK2, linewidth = 0.2, alpha = 0.3) +
    geom_point(aes(x, adult_r, color = block), size = 2.1, alpha = 0.9) +
    scale_fill_manual(values = BLOCK_COLORS, guide = "none") + scale_color_manual(values = BLOCK_COLORS, guide = "none") +
    scale_x_discrete(labels = sprintf("%s\nmean %.2f\n%d kids", bm$block, bm$m, bm$n)) +
    scale_y_continuous(limits = c(0, 1), expand = c(0, 0)) +
    labs(x = NULL, y = "kid-to-adult similarity (r with adult mean map)", title = TITLES[[set]]) +
    theme_classic(base_size = 13) +
    theme(axis.text = element_text(color = INK2), axis.text.x = element_text(color = INK, size = 11.5), axis.title = element_text(color = INK2),
          plot.title = element_text(size = 13, face = "bold", color = INK))
}

p <- (panel("cuts") | panel("slow_chopped") + theme(axis.title.y = element_blank())) +
  plot_annotation(title = "How adult-like kids' looking is, by block",
    caption = paste0("Dot = one kid: mean over their segments in that block of the Pearson r across 120 tiles between the kid's map and the adult ",
                     "group mean map.\nBar = mean over kids; thin lines join each kid across blocks. Segments with IG scores in the ",
                     "kids-against-adult-map pipeline, without the all-three-negative\nsegments (as the slide waterfall). Only the slow block ",
                     "differs between panels. Kids saw different clips, so not every kid is in every block."),
    theme = theme(plot.title = element_text(size = 15, face = "bold", color = INK),
                  plot.caption = element_text(color = INK2, size = 9.5, hjust = 0)))
out <- here("figures", "information_gain", "kids", "adult_similarity_by_block_cuts_vs_slow_chopped_kids_adultref.png")
dir.create(dirname(out), recursive = TRUE, showWarnings = FALSE)
ggsave(out, p, width = 14, height = 7, dpi = 200, bg = "white")
cat("Saved", out, "\n")
