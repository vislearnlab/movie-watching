## plot_meaning_saliency_by_segment.R
## Mean meaning-saliency correlation per cut segment, by clip; block hue with clip shades, dot area = segment length.
## Black line = clip's within-clip time-shuffled baseline (frame-weighted mean of r_shuffled).
##
## Output: figures/feature-correlation/meaning_saliency_by_segment.png
## Usage: Rscript scripts/analysis/plot_meaning_saliency_by_segment.R [segment_csv]

suppressPackageStartupMessages({
  library(dplyr)
  library(readr)
  library(ggplot2)
  library(here)
})

source(here("scripts", "analysis", "block_colors.R"))  # BLOCK_COLORS
args <- commandArgs(trailingOnly = TRUE)
in_csv <- if (length(args)) args[1] else here("data", "results", "feature_correlation", "meaning_saliency_by_segment.csv")
mix <- function(col, with, f) rgb(t((1 - f) * col2rgb(col) + f * col2rgb(with)), maxColorValue = 255)
shades <- function(base, n) if (n == 1) base else colorRampPalette(c(mix(base, "black", 0.4), mix(base, "white", 0.42)))(n)

s <- read_csv(in_csv, show_col_types = FALSE) |> filter(n_frames > 0)
clip_levels <- s |> distinct(block, video) |> arrange(block, video)
clip_cols <- clip_levels |> group_by(block) |> mutate(col = shades(BLOCK_COLORS[[first(block)]], n())) |> ungroup()
clip_cols <- setNames(clip_cols$col, clip_cols$video)
s <- s |> mutate(video = factor(video, levels = clip_levels$video))
base <- s |> group_by(video) |> summarise(base = weighted.mean(r_shuffled, n_frames), .groups = "drop") |>
  mutate(x = as.numeric(video))

p <- ggplot(s, aes(video, r, color = video, size = seg_dur_s)) +
  geom_hline(yintercept = 0, color = "#52514e", linewidth = 0.3) +
  geom_point(alpha = 0.75, position = position_jitter(width = 0.2, height = 0, seed = 1)) +
  geom_segment(data = base, aes(x = x - 0.38, xend = x + 0.38, y = base, yend = base), inherit.aes = FALSE,
               color = "black", linewidth = 0.9) +
  scale_color_manual(values = clip_cols, guide = "none") +
  scale_size_area(max_size = 9, name = "Segment\nlength (s)", breaks = c(2, 5, 10, 15)) +
  scale_y_continuous(limits = c(min(0, min(s$r)), 1)) +
  labs(x = NULL, y = "Meaning-saliency correlation (r)",
       subtitle = "Each dot = one cut segment (mean over its frames)\nblack line = shuffled baseline (same clip, ≥2 s apart)") +
  theme_classic(base_size = 12) +
  theme(axis.text.x = element_text(angle = 45, hjust = 1, color = clip_cols[clip_levels$video]))

out_dir <- here("figures", "feature-correlation")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
ggsave(file.path(out_dir, "meaning_saliency_by_segment.png"), p, width = 7, height = 4.6, dpi = 300)
