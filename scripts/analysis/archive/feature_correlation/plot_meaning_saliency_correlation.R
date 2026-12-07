## plot_meaning_saliency_correlation.R
## Mean per-frame meaning-saliency spatial correlation by block (bar = mean over frames; dots = clip means).
## Black/fade frames (excluded) and flat-saliency frames (r undefined) are dropped. Black lines = within-clip time-shuffled baseline (r_shuffled).
##
## Output: figures/feature-correlation/meaning_saliency_by_{block,clip}.png
## Usage: Rscript scripts/analysis/plot_meaning_saliency_correlation.R [results_csv]

suppressPackageStartupMessages({
  library(dplyr)
  library(readr)
  library(ggplot2)
  library(here)
})

source(here("scripts", "analysis", "block_colors.R"))  # BLOCK_COLORS
args <- commandArgs(trailingOnly = TRUE)
in_csv <- if (length(args)) args[1] else here("data", "results", "feature_correlation", "meaning_saliency_by_frame.csv")

d <- read_csv(in_csv, show_col_types = FALSE) |> filter(!excluded, !is.na(r))
blocks <- d |> group_by(block) |> summarise(r = mean(r), base = mean(r_shuffled), n = n(), .groups = "drop")
clips <- d |> group_by(block, video) |> summarise(sd = sd(r), r = mean(r), base = mean(r_shuffled), .groups = "drop")
print(blocks)

p <- ggplot(blocks, aes(block, r, fill = block)) +
  geom_col(width = 0.65) +
  geom_errorbar(aes(ymin = base, ymax = base), width = 0.65, linewidth = 0.9, color = "black") +
  geom_point(data = clips, shape = 21, size = 2.2, fill = "white", color = "#52514e",
             position = position_jitter(width = 0.12, height = 0, seed = 1)) +
  geom_text(aes(y = 0.15, label = sprintf("%.2f", r)), color = "white", fontface = "bold", size = 3.6) +
  scale_fill_manual(values = BLOCK_COLORS, guide = "none") +
  scale_y_continuous(limits = c(0, 1), expand = expansion(mult = c(0, 0.02))) +
  labs(x = NULL, y = "Meaning-saliency correlation (r)",
       subtitle = "Mean over frames (6 fps); dots = clip means\nblack line = shuffled baseline (same clip, ≥2 s apart)") +
  theme_classic(base_size = 12)

out_dir <- here("figures", "feature-correlation")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
ggsave(file.path(out_dir, "meaning_saliency_by_block.png"), p, width = 4.2, height = 3.6, dpi = 300)

# Clip level, highest r on the left; points = individual frames.
clip_order <- clips |> arrange(desc(r)) |> pull(video)
p_clip <- ggplot(clips, aes(factor(video, levels = clip_order), r, fill = block)) +
  geom_col(width = 0.7) +
  geom_hline(yintercept = 0, color = "black", linewidth = 0.4) +
  geom_point(data = d, aes(factor(video, levels = clip_order), r), inherit.aes = FALSE, color = "#2b2a28",
             alpha = 0.25, size = 0.35, position = position_jitter(width = 0.25, height = 0, seed = 1)) +
  geom_errorbar(aes(ymin = base, ymax = base), width = 0.7, linewidth = 0.9, color = "black") +
  geom_text(aes(y = 1.06, label = sprintf("%.2f", r)), color = "#52514e", size = 3.2) +
  scale_fill_manual(values = BLOCK_COLORS, name = NULL) +
  scale_y_continuous(limits = c(-0.55, 1.08), breaks = seq(-0.5, 1, 0.25), expand = expansion(mult = c(0, 0.02))) +
  labs(x = NULL, y = "Meaning-saliency correlation (r)", subtitle = "Bar = mean over frames (6 fps); points = frames\nblack line = shuffled baseline (same clip, ≥2 s apart)") +
  theme_classic(base_size = 12)
p_clip <- p_clip + theme(axis.text.x = element_text(angle = 45, hjust = 1))
ggsave(file.path(out_dir, "meaning_saliency_by_clip.png"), p_clip, width = 6, height = 4.4, dpi = 300)
