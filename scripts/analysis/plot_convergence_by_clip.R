## plot_convergence_by_clip.R
## Gaze convergence per clip. Dots = segments (mean across participants), sized by segment duration.
## One figure for pairwise convergence, one for leave-one-out; each for cut-to-cut segments and with slow clips chopped.
##
## Output: figures/gaze-convergence/convergence_by_clip_{pairwise,loo}[_slow_chopped].png
## Usage: Rscript scripts/analysis/plot_convergence_by_clip.R

suppressPackageStartupMessages({
  library(dplyr)
  library(readr)
  library(ggplot2)
  library(here)
})

source(here("scripts", "analysis", "block_colors.R"))  # BLOCK_COLORS
measures <- c(mean_pair_r = "Pairwise convergence (mean r with each other participant)",
              loo_r = "Leave-one-out convergence (r with rest of group)")
file_tags <- c(mean_pair_r = "pairwise", loo_r = "loo")
segment_sets <- c(cuts = "Dots = cut-to-cut segments (mean across participants); %d participants, %d segments",
                  slow_chopped = "Dots = segments (mean across participants); %d participants, %d segments (Slow TV clips chopped into 3s)")

out_dir <- here("figures", "gaze-convergence")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
for (s in names(segment_sets)) {
  suffix <- if (s == "cuts") "" else paste0("_", s)
  conv <- read_csv(here("data", "results", "gaze_convergence", paste0("convergence_by_participant_segment", suffix, ".csv")),
                   show_col_types = FALSE)
  segs <- conv |>
    group_by(video, seg_idx, seg_dur_s) |>
    summarise(mean_pair_r = mean(mean_pair_r), loo_r = mean(loo_r), n_pid = n(), .groups = "drop") |>
    mutate(block = sub("^(frank|pixar|sesame|slow).*", "\\1", video))
  lv <- segs |> distinct(block, video) |> arrange(block, video) |> pull(video)
  segs <- segs |> mutate(video = factor(video, levels = lv))

  for (m in names(measures)) {
    p <- ggplot(segs, aes(video, .data[[m]], color = block, size = seg_dur_s)) +
      geom_point(position = position_jitter(width = 0.2, height = 0, seed = 1), alpha = 0.6) +
      scale_color_manual(values = BLOCK_COLORS, name = NULL) +
      scale_size(range = c(0.8, 7), name = "Segment\nduration (s)") +
      labs(x = NULL, y = measures[[m]],
           subtitle = sprintf(segment_sets[[s]], n_distinct(conv$participant), nrow(segs))) +
      theme_classic(base_size = 12) +
      theme(axis.text.x = element_text(angle = 45, hjust = 1)) +
      guides(color = guide_legend(override.aes = list(size = 3)))
    ggsave(file.path(out_dir, sprintf("convergence_by_clip_%s%s.png", file_tags[[m]], suffix)), p,
           width = 9, height = 5.5, dpi = 300)
  }
}
