## plot_negative_ig_all3_by_clip.R
## Per clip: segments whose salience, motion and semantics IG (segment mean over kids) are all negative, kids scored against
## the adult map. Data from negative_ig_by_clip.py.
##
## Output: figures/checks/negative_ig_all3_by_clip_<set>_kids_adultref.png
## Usage:  Rscript scripts/analysis/information_gain/plot_negative_ig_all3_by_clip.R [--set slow_chopped]

suppressPackageStartupMessages({
  library(dplyr)
  library(readr)
  library(ggplot2)
  library(here)
})
source(here("scripts", "analysis", "block_colors.R"))

a <- commandArgs(trailingOnly = TRUE)
SET <- if ("--set" %in% a) a[match("--set", a) + 1] else "slow_chopped"
INK <- "#0b0b0b"; INK2 <- "#52514e"

d <- read_csv(here("data", "results", "information_gain", "kids", sprintf("negative_ig_all3_by_clip_%s_kids_adultref.csv", SET)),
              show_col_types = FALSE) |>
  mutate(block = factor(block, names(BLOCK_COLORS)), video = factor(video, unique(video[order(block, video)])))

p <- ggplot(d, aes(video, pct_negative, fill = block)) +
  geom_col(width = 0.75) +
  geom_text(aes(label = sprintf("%d of %d", n_negative, n_segments)), vjust = -0.5, size = 3.4, color = INK) +
  facet_grid(~block, scales = "free_x", space = "free_x") +
  scale_fill_manual(values = BLOCK_COLORS, guide = "none") +
  scale_y_continuous(labels = function(x) paste0(x, "%"), limits = c(0, max(25, 5 * ceiling((max(d$pct_negative) + 3) / 5))), expand = expansion(mult = c(0, 0.02))) +
  labs(x = NULL, y = "segments negative on all three features",
       caption = sprintf(paste0("Per clip, %% of %s segments where salience, motion and semantics information gain (each the mean over kids) ",
                                "are all below 0.\nKids scored against the adult map (kid floor, adult curves refit on the kid floor). ",
                                "Label = segments negative on all three / segments in the clip (%d of %d overall)."),
                         SET, sum(d$n_negative), sum(d$n_segments))) +
  theme_classic(base_size = 13) +
  theme(axis.text = element_text(color = INK2), axis.text.x = element_text(angle = 30, hjust = 1, color = INK),
        axis.title = element_text(color = INK2), strip.background = element_blank(), strip.text = element_text(size = 13, face = "bold"),
        plot.caption = element_text(color = INK2, size = 9.5, hjust = 0))
out <- here("figures", "checks", sprintf("negative_ig_all3_by_clip_%s_kids_adultref.png", SET))
dir.create(dirname(out), recursive = TRUE, showWarnings = FALSE)
ggsave(out, p, width = 12, height = 5.5, dpi = 200, bg = "white")
cat("Saved", out, "\n")
