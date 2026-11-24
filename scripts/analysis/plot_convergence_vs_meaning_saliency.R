## plot_convergence_vs_meaning_saliency.R
## Per segment: meaning-saliency correlation (x) vs gaze convergence (y, mean over participants; error bars = ±1 SEM
## across participants), for each convergence measure (A pairwise, B leave-one-out) and segment set (cuts; slow clips
## chopped into ~3 s chunks). Block hue with clip shades, dot area = segment length.
##
## Output: figures/feature-correlation/convergence_{pairwise,loo}_vs_meaning_saliency[_slow_chopped].png (one each)
##         figures/feature-correlation/convergence_vs_meaning_saliency_grid.png (all four)
##         figures/feature-correlation/convergence_pairwise_vs_meaning_saliency_slow_chopped_by_block.png
## Usage: Rscript scripts/analysis/plot_convergence_vs_meaning_saliency.R

suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(readr)
  library(ggplot2)
  library(here)
})

source(here("scripts", "analysis", "block_colors.R"))  # BLOCK_COLORS
mix <- function(col, with, f) rgb(t((1 - f) * col2rgb(col) + f * col2rgb(with)), maxColorValue = 255)
shades <- function(base, n) if (n == 1) base else colorRampPalette(c(mix(base, "black", 0.4), mix(base, "white", 0.42)))(n)

segment_sets <- c(cuts = "Slow clips unchopped", slow_chopped = "Slow clips chopped (~3 s chunks)")
measures <- c(mean_pair_r = "Pairwise (mean r with each other participant)",
              loo_r = "Leave-one-out (r with rest of group)")
row_labs <- c(mean_pair_r = "Pairwise", loo_r = "Leave-one-out")
file_tags <- c(mean_pair_r = "pairwise", loo_r = "loo")

d <- bind_rows(lapply(names(segment_sets), function(s) {
  suffix <- if (s == "cuts") "" else paste0("_", s)
  segs <- read_csv(here("data", "results", "feature_correlation", paste0("meaning_saliency_by_segment", suffix, ".csv")),
                   show_col_types = FALSE) |> filter(n_frames > 0)
  read_csv(here("data", "results", "gaze_convergence", paste0("convergence_by_participant_segment", suffix, ".csv")),
           show_col_types = FALSE) |>
    pivot_longer(c(mean_pair_r, loo_r), names_to = "measure", values_to = "value") |>
    group_by(video, seg_idx, measure) |>
    summarise(conv = mean(value), sem = sd(value) / sqrt(n()), n_pid = n(), .groups = "drop") |>
    inner_join(segs, by = c("video", "seg_idx")) |>
    mutate(segment_set = s)
}))
clip_levels <- d |> distinct(block, video) |> arrange(block, video)
clip_cols <- clip_levels |> group_by(block) |> mutate(col = shades(BLOCK_COLORS[[first(block)]], n())) |> ungroup()
clip_cols <- setNames(clip_cols$col, clip_cols$video)
d <- d |> mutate(video = factor(video, levels = clip_levels$video),
                 set_lab = factor(segment_sets[segment_set], levels = segment_sets),
                 measure_lab = factor(measures[measure], levels = measures))
stats <- d |> group_by(segment_set, measure, set_lab, measure_lab) |>
  summarise(n = n(), r = cor(r, conv), med_pid = as.integer(median(n_pid)), min_pid = min(n_pid), .groups = "drop") |>
  mutate(label = sprintf("r = %.2f, n = %d segments", r, n), measure_lab = factor(row_labs[measure], levels = row_labs))
for (i in seq_len(nrow(stats))) with(stats[i, ], cat(sprintf(
  "%s %s: %d segments; participants per segment median %d, min %d; r(x, y) = %.2f\n",
  segment_set, measure, n, med_pid, min_pid, r)))

out_dir <- here("figures", "feature-correlation")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
base_plot <- function(dd) {
  ggplot(dd, aes(r, conv, color = video)) +
    geom_errorbar(aes(ymin = conv - sem, ymax = conv + sem), width = 0, linewidth = 0.4, alpha = 0.6) +
    geom_point(aes(size = seg_dur_s), alpha = 0.75) +
    scale_color_manual(values = clip_cols, name = NULL) +
    scale_size_area(max_size = 8, name = "Segment\nlength (s)", breaks = c(2, 5, 10, 15)) +
    scale_y_continuous(limits = c(0, 1)) +
    theme_classic(base_size = 12) +
    guides(color = guide_legend(override.aes = list(size = 3)))
}

# One figure per measure x segment set.
for (i in seq_len(nrow(stats))) {
  s <- stats$segment_set[i]; m <- stats$measure[i]
  p <- base_plot(filter(d, segment_set == s, measure == m)) +
    labs(x = "Meaning-saliency correlation (r)", y = paste0("Gaze convergence\n", measures[[m]]),
         subtitle = sprintf("Each dot = one cut segment%s\nError bars = ±1 SEM across participants",
                            if (s == "cuts") "" else " (slow clips: ~3 s chunks)"))
  ggsave(file.path(out_dir, sprintf("convergence_%s_vs_meaning_saliency%s.png", file_tags[[m]],
                                    if (s == "cuts") "" else paste0("_", s))), p, width = 7.5, height = 5, dpi = 300)
}

# All four: rows = measure, columns = segment set.
p <- base_plot(mutate(d, measure_lab = factor(row_labs[measure], levels = row_labs))) +
  geom_text(data = stats, aes(x = -Inf, y = 1, label = label), inherit.aes = FALSE, hjust = -0.05, vjust = 1, size = 3.6) +
  facet_grid(measure_lab ~ set_lab, labeller = label_wrap_gen(width = 45)) +
  labs(x = "Meaning-saliency correlation (r)", y = "Gaze convergence",
       subtitle = "Each dot = one segment; error bars = ±1 SEM across participants") +
  theme(strip.background = element_blank(), strip.text = element_text(face = "bold", size = 11),
        panel.border = element_rect(fill = NA, color = "grey70"))
ggsave(file.path(out_dir, "convergence_vs_meaning_saliency_grid.png"), p, width = 12, height = 9, dpi = 300)

# Pairwise, slow clips chopped, one panel per block.
db <- filter(d, segment_set == "slow_chopped", measure == "mean_pair_r")
block_stats <- db |> group_by(block) |>
  summarise(label = sprintf("r = %.2f, n = %d segments", cor(r, conv), n()), .groups = "drop")
print(block_stats, n = Inf)
p <- base_plot(db) +
  geom_text(data = block_stats, aes(x = -Inf, y = 1, label = label), inherit.aes = FALSE, hjust = -0.05, vjust = 1, size = 3.6) +
  facet_wrap(~block, nrow = 2) +
  labs(x = "Meaning-saliency correlation (r)", y = "Gaze convergence (mean pairwise r)",
       subtitle = "Each dot = one cut segment (slow clips: ~3 s chunks); error bars = ±1 SEM across participants") +
  theme(strip.background = element_blank(), strip.text = element_text(face = "bold", size = 11),
        panel.border = element_rect(fill = NA, color = "grey70"))
ggsave(file.path(out_dir, "convergence_pairwise_vs_meaning_saliency_slow_chopped_by_block.png"), p, width = 12, height = 9, dpi = 300)
