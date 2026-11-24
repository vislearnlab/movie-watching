## plot_convergence_meaning_saliency_by_clip.R
## Per clip: correlation (across segments) between pairwise gaze convergence and the segment's meaning-saliency r.
## Dots = participants (their own mean_pair_r per segment; >= MIN_SEGMENTS segments in the clip); bar = mean across
## participants; diamond = group-level r (segment means). Slow clips chopped into ~3 s chunks.
##
## Output: figures/feature-correlation/convergence_meaning_saliency_r_by_clip.png
## Usage: Rscript scripts/analysis/plot_convergence_meaning_saliency_by_clip.R

suppressPackageStartupMessages({
  library(dplyr)
  library(readr)
  library(ggplot2)
  library(here)
})

source(here("scripts", "analysis", "block_colors.R"))  # BLOCK_COLORS
MIN_SEGMENTS <- 5

segs <- read_csv(here("data", "results", "feature_correlation", "meaning_saliency_by_segment_slow_chopped.csv"),
                 show_col_types = FALSE) |> filter(n_frames > 0) |> select(video, block, seg_idx, ms_r = r)
conv <- read_csv(here("data", "results", "gaze_convergence", "convergence_by_participant_segment_slow_chopped.csv"),
                 show_col_types = FALSE) |> inner_join(segs, by = c("video", "seg_idx"))

pid <- conv |> group_by(block, video, participant) |> filter(n() >= MIN_SEGMENTS) |>
  summarise(r = cor(mean_pair_r, ms_r), .groups = "drop") |> filter(!is.na(r))
group_r <- conv |> group_by(block, video, seg_idx, ms_r) |> summarise(conv = mean(mean_pair_r), .groups = "drop") |>
  group_by(video) |> summarise(group_r = cor(conv, ms_r), .groups = "drop")
clip <- pid |> group_by(block, video) |>
  summarise(mean_r = mean(r), sem = sd(r) / sqrt(n()), n_pid = n(), .groups = "drop") |>
  left_join(group_r, by = "video") |> arrange(desc(mean_r))
print(clip |> mutate(across(where(is.double), \(x) round(x, 3))), n = Inf)
lv <- clip$video
pid <- pid |> mutate(video = factor(video, levels = lv))
clip <- clip |> mutate(video = factor(video, levels = lv))

p <- ggplot(clip, aes(video, mean_r, fill = block)) +
  geom_col(width = 0.75, alpha = 0.85) +
  geom_hline(yintercept = 0, linewidth = 0.4) +
  geom_jitter(data = pid, aes(y = r), width = 0.18, height = 0, size = 1.1, alpha = 0.35, color = "grey20", show.legend = FALSE) +
  geom_point(aes(y = group_r), shape = 23, size = 3, fill = "white", color = "black") +
  geom_text(aes(y = 1.06, label = sprintf("n=%d", n_pid)), size = 3) +
  scale_fill_manual(values = BLOCK_COLORS, name = NULL) +
  scale_y_continuous(limits = c(-1, 1.08), breaks = seq(-1, 1, 0.5)) +
  labs(x = NULL, y = "r (pairwise convergence vs meaning-saliency r)",
       subtitle = sprintf(paste0("Across segments within each clip (slow clips: ~3 s chunks)\n",
                                 "Bar = mean of participants (dots, >= %d segments); diamond = group-level r"), MIN_SEGMENTS)) +
  theme_classic(base_size = 12) +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))
out_dir <- here("figures", "feature-correlation")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
ggsave(file.path(out_dir, "convergence_meaning_saliency_r_by_clip.png"), p, width = 9, height = 5.5, dpi = 300)
