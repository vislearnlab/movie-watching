## plot_convergence_vs_meaning_saliency.R
## Per segment: meaning-saliency correlation (x) vs gaze convergence (y, mean over participants; error bars = ±1 SEM
## across participants), for each convergence measure (A pairwise, B leave-one-out) and segment set (cuts; slow clips
## chopped into ~3 s chunks). Block hue with clip shades, dot area = segment length.
##
## Output: figures/feature-correlation/convergence_{pairwise,loo}_vs_meaning_saliency[_slow_chopped].png (one each)
##         figures/feature-correlation/convergence_vs_meaning_saliency_grid.png (all four)
##         figures/feature-correlation/convergence_pairwise_vs_meaning_saliency_slow_chopped_by_block[_kids].png (line per clip)
##         figures/feature-correlation/convergence_pairwise_vs_meaning_saliency_slow_chopped_all_clips.png (one fit)
##         figures/feature-correlation/convergence_pairwise_vs_{kendall_w,spearman}_slow_chopped_{by_block,all_clips}.png
##         figures/feature-correlation/convergence_loo_vs_kendall_w_slow_chopped_all_clips.png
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
base_plot <- function(dd, hollow = FALSE) {  # hollow: white dots with clip-colored borders (kids)
  pts <- if (hollow) geom_point(aes(size = seg_dur_s), shape = 21, fill = "white", stroke = 0.9) else
    geom_point(aes(size = seg_dur_s), alpha = 0.75)
  ggplot(dd, aes(r, conv, color = video)) +
    geom_errorbar(aes(ymin = conv - sem, ymax = conv + sem), width = 0, linewidth = 0.4, alpha = 0.6) +
    pts +
    scale_color_manual(values = clip_cols, name = NULL) +
    scale_size_area(max_size = 8, name = "Segment\nlength (s)", breaks = c(2, 5, 10, 15)) +
    scale_y_continuous(limits = c(0, 1)) +
    theme_classic(base_size = 12) +
    guides(color = guide_legend(override.aes = list(size = 3, shape = if (hollow) 21 else 19)),
           size = guide_legend(override.aes = list(shape = if (hollow) 21 else 19)))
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

# Pairwise convergence per segment, joined to that segment set's semantics-salience r (suffix e.g. "_slow_chopped_kids").
load_pairwise <- function(conv_suffix, seg_suffix) {
  segs <- read_csv(here("data", "results", "feature_correlation", paste0("meaning_saliency_by_segment", seg_suffix, ".csv")),
                   show_col_types = FALSE) |> filter(n_frames > 0)
  conv <- read_csv(here("data", "results", "gaze_convergence", paste0("convergence_by_participant_segment", conv_suffix, ".csv")),
                   show_col_types = FALSE)
  conv |> group_by(video, seg_idx) |>
    summarise(conv = mean(mean_pair_r), sem = sd(mean_pair_r) / sqrt(n()), n_pid = n(), .groups = "drop") |>
    inner_join(segs, by = c("video", "seg_idx")) |>
    mutate(video = factor(video, levels = clip_levels$video)) |>
    structure(n_participants = n_distinct(conv$participant))
}
chopped_desc <- "Each dot = one segment (Slow TV clips chopped into 3s)"

# One panel per block, least-squares line per clip.
by_block_plot <- function(db, title, out_name, desc, hollow = FALSE, xlab = "Semantics-salience correlation (r)") {
  clip_stats <- db |> group_by(block, video) |>
    summarise(r_clip = cor(r, conv), n = n(), .groups = "drop")
  print(clip_stats |> mutate(r_clip = round(r_clip, 2)), n = Inf)
  block_stats <- db |> group_by(block) |>
    summarise(r_block = cor(r, conv), n = n(), .groups = "drop") |>
    left_join(clip_stats |> group_by(block) |>
                summarise(clips = paste(sprintf("%s: r = %.2f (n = %d)", video, r_clip, n), collapse = "\n")), by = "block") |>
    mutate(label = sprintf("all: r = %.2f (n = %d)\n%s", r_block, n, clips))
  p <- base_plot(db, hollow) +
    geom_smooth(aes(group = video), method = "lm", formula = y ~ x, se = FALSE, linewidth = 0.9, show.legend = FALSE) +
    geom_text(data = block_stats, aes(x = -Inf, y = 1, label = gsub("(^|\n)", "\\1  ", label)), inherit.aes = FALSE,
              hjust = 0, vjust = 1, size = 3.2, lineheight = 0.95) +
    facet_wrap(~block, nrow = 2) +
    labs(x = xlab, y = "Gaze convergence (mean pairwise r)", title = title,
         subtitle = paste0(desc, "; line = least-squares fit per clip\nError bars = ±1 SEM across participants")) +
    theme(strip.background = element_blank(), strip.text = element_text(face = "bold", size = 11),
          panel.border = element_rect(fill = NA, color = "grey70"))
  ggsave(file.path(out_dir, out_name), p, width = 12, height = 9, dpi = 300)
}

# All clips in one panel, one least-squares fit across all segments.
all_clips_plot <- function(da, title, out_name, desc, xlab = "Semantics-salience correlation (r)", ylab = "Gaze convergence (mean pairwise r)") {
  ct <- cor.test(da$r, da$conv)
  cat(sprintf("%s: r = %.3f, n = %d, p = %.3g\n", out_name, ct$estimate, nrow(da), ct$p.value))
  p <- base_plot(da) +
    geom_smooth(aes(group = 1), method = "lm", formula = y ~ x, se = FALSE, color = "black", linewidth = 1) +
    annotate("text", x = -Inf, y = 1, hjust = -0.05, vjust = 1, size = 3.6,
             label = sprintf("r = %.2f, n = %d segments", ct$estimate, nrow(da))) +
    labs(x = xlab, y = ylab, title = title,
         subtitle = paste0(desc, "; line = least-squares fit across all\nError bars = ±1 SEM across participants"))
  ggsave(file.path(out_dir, out_name), p, width = 9, height = 6.5, dpi = 300)
}

da <- filter(d, segment_set == "slow_chopped", measure == "mean_pair_r")
by_block_plot(da, NULL, "convergence_pairwise_vs_meaning_saliency_slow_chopped_by_block.png", chopped_desc)
all_clips_plot(da, NULL, "convergence_pairwise_vs_meaning_saliency_slow_chopped_all_clips.png", chopped_desc)

# Same, x = Kendall's W across semantics, salience and motion.
dw <- mutate(da, r = kendall_w)
w_xlab <- "Semantics-salience-motion agreement (Kendall's W)"
by_block_plot(dw, NULL, "convergence_pairwise_vs_kendall_w_slow_chopped_by_block.png", chopped_desc, xlab = w_xlab)
all_clips_plot(dw, NULL, "convergence_pairwise_vs_kendall_w_slow_chopped_all_clips.png", chopped_desc, xlab = w_xlab)
all_clips_plot(filter(d, segment_set == "slow_chopped", measure == "loo_r") |> mutate(r = kendall_w), NULL,
               "convergence_loo_vs_kendall_w_slow_chopped_all_clips.png", chopped_desc, xlab = w_xlab,
               ylab = "Gaze convergence (leave-one-out r)")

# Same, x = semantics-salience Spearman correlation.
ds <- mutate(da, r = rho)
s_xlab <- "Semantics-salience Spearman correlation (rho)"
by_block_plot(ds, NULL, "convergence_pairwise_vs_spearman_slow_chopped_by_block.png", chopped_desc, xlab = s_xlab)
all_clips_plot(ds, NULL, "convergence_pairwise_vs_spearman_slow_chopped_all_clips.png", chopped_desc, xlab = s_xlab)

if (file.exists(here("data", "results", "gaze_convergence", "convergence_by_participant_segment_slow_chopped_kids.csv"))) {
  dk <- load_pairwise("_slow_chopped_kids", "_slow_chopped")
  by_block_plot(dk, sprintf("Kids (%d participants)", attr(dk, "n_participants")),
                "convergence_pairwise_vs_meaning_saliency_slow_chopped_by_block_kids.png", chopped_desc, hollow = TRUE)
}
