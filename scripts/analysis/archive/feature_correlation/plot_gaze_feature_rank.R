## plot_gaze_feature_rank.R
## One dot per segment (slow clips chopped into 3 s, or unchopped cut-to-cut): density-weighted mean semantics rank (x) and salience rank (y; 1 = highest
## of 120, axes reversed) of the
## tiles the adult group looked at; dot size = pairwise (or leave-one-out) gaze convergence (smaller = more convergent); color = block.
##
## Output: figures/feature-correlation/gaze_feature_rank_{slow_chopped,cuts}[_loo].png (_loo: leave-one-out convergence)
##         figures/feature-correlation/gaze_feature_rank_slow_chopped_by_block[_kids].png (pairwise, faceted by block)
##         figures/feature-correlation/gaze_feature_rank_slow_chopped_by_block_kid_adult.png (size = kid-to-adult similarity)
## Usage: Rscript scripts/analysis/plot_gaze_feature_rank.R

suppressPackageStartupMessages({
  library(dplyr)
  library(readr)
  library(ggplot2)
  library(here)
})

source(here("scripts", "analysis", "block_colors.R"))  # BLOCK_COLORS

desc <- c(slow_chopped = "Each dot = one segment (Slow TV clips chopped into 3s)",
          cuts = "Each dot = one cut-to-cut segment (Slow TV clips unchopped)")
out_dir <- here("figures", "feature-correlation")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
measures <- c(mean_pair_r = "mean pairwise r", loo_r = "leave-one-out r")
for (s in names(desc)) for (m in names(measures)) {
  conv_suffix <- if (s == "cuts") "" else paste0("_", s)
  conv_pid <- read_csv(here("data", "results", "gaze_convergence", paste0("convergence_by_participant_segment", conv_suffix, ".csv")),
                       show_col_types = FALSE)
  conv <- conv_pid |>
    group_by(video, seg_idx) |> summarise(conv = mean(.data[[m]]), .groups = "drop")
  d <- read_csv(here("data", "results", "feature_correlation", paste0("gaze_feature_rank_", s, ".csv")), show_col_types = FALSE) |>
    inner_join(conv, by = c("video", "seg_idx")) |>
    mutate(across(c(sem_rank, sal_rank), \(x) 120 - 119 * x))  # 0-1 (1 = highest) -> 1-120 (1 = highest)
  lims <- range(c(d$sem_rank, d$sal_rank))

  p <- ggplot(d, aes(sem_rank, sal_rank, color = block, size = conv)) +
    geom_point(alpha = 0.6) +
    scale_color_manual(values = BLOCK_COLORS, name = NULL) +
    scale_size_continuous(range = c(6, 0.8), name = paste0("Gaze convergence\n(", measures[[m]], ";\nsmaller = tighter)")) +
    scale_x_reverse() + scale_y_reverse() +
    coord_equal(xlim = rev(lims), ylim = rev(lims)) +
    labs(x = "Semantics rank of looked-at tiles", y = "Salience rank of looked-at tiles",
         subtitle = sprintf(paste0(desc[[s]], "; %d segments, %d adults\n",
                                   "Mean rank of looked-at tiles (1 = highest of 120 tiles per frame), weighted by group gaze density"),
                            nrow(d), n_distinct(conv_pid$participant))) +
    theme_classic(base_size = 12) +
    guides(color = guide_legend(override.aes = list(size = 3, alpha = 1)))
  ggsave(file.path(out_dir, paste0("gaze_feature_rank_", s, if (m == "loo_r") "_loo" else "", ".png")), p, width = 8, height = 6.5, dpi = 300)
  if (s == "slow_chopped" && m == "mean_pair_r") {
    pf <- p + facet_wrap(~block, nrow = 2) + guides(color = "none") +
      theme(strip.background = element_blank(), strip.text = element_text(face = "bold", size = 11),
            panel.border = element_rect(fill = NA, color = "grey70"))
    ggsave(file.path(out_dir, "gaze_feature_rank_slow_chopped_by_block.png"), pf, width = 9, height = 8.5, dpi = 300)
  }
}

# Kids, slow chopped, pairwise, faceted by block; hollow dots with block-colored borders.
kconv <- read_csv(here("data", "results", "gaze_convergence", "convergence_by_participant_segment_slow_chopped_kids.csv"),
                  show_col_types = FALSE)
dk <- read_csv(here("data", "results", "feature_correlation", "gaze_feature_rank_slow_chopped_kids.csv"), show_col_types = FALSE) |>
  inner_join(kconv |> group_by(video, seg_idx) |> summarise(conv = mean(mean_pair_r), .groups = "drop"), by = c("video", "seg_idx")) |>
  mutate(across(c(sem_rank, sal_rank), \(x) 120 - 119 * x))
klims <- range(c(dk$sem_rank, dk$sal_rank))
pk <- ggplot(dk, aes(sem_rank, sal_rank, color = block, size = conv)) +
  geom_point(shape = 21, fill = "white", stroke = 0.9) +
  scale_color_manual(values = BLOCK_COLORS, guide = "none") +
  scale_size_continuous(range = c(6, 0.8), name = "Gaze convergence\n(mean pairwise r;\nsmaller = tighter)") +
  scale_x_reverse() + scale_y_reverse() +
  coord_equal(xlim = rev(klims), ylim = rev(klims)) +
  facet_wrap(~block, nrow = 2) +
  labs(x = "Semantics rank of looked-at tiles", y = "Salience rank of looked-at tiles", title = "Kids",
       subtitle = sprintf(paste0(desc[["slow_chopped"]], "; %d segments, %d kids\n",
                                 "Mean rank of looked-at tiles (1 = highest of 120 tiles per frame), weighted by group gaze density"),
                          nrow(dk), n_distinct(kconv$participant))) +
  theme_classic(base_size = 12) +
  theme(strip.background = element_blank(), strip.text = element_text(face = "bold", size = 11),
        panel.border = element_rect(fill = NA, color = "grey70"))
ggsave(file.path(out_dir, "gaze_feature_rank_slow_chopped_by_block_kids.png"), pk, width = 9, height = 8.5, dpi = 300)

# Same kids plot, dot size = kid-to-adult similarity (each kid's map vs the adult group's mean map; calc_kid_adult_similarity.py).
ka <- read_csv(here("data", "results", "gaze_convergence", "kid_adult_similarity_by_participant_segment_slow_chopped.csv"),
               show_col_types = FALSE)
dka <- read_csv(here("data", "results", "feature_correlation", "gaze_feature_rank_slow_chopped_kids.csv"), show_col_types = FALSE) |>
  inner_join(ka |> group_by(video, seg_idx) |> summarise(sim = mean(adult_r), .groups = "drop"), by = c("video", "seg_idx")) |>
  mutate(across(c(sem_rank, sal_rank), \(x) 120 - 119 * x))
pka <- pk %+% dka + aes(size = sim) +
  scale_size_continuous(range = c(6, 0.8), name = "Kid-to-adult similarity\n(r with adult group map;\nsmaller = more adult-like)") +
  labs(title = "Kids, compared with adults",
       subtitle = sprintf(paste0(desc[["slow_chopped"]], "; %d segments, %d kids\n",
                                 "Mean rank of kids' looked-at tiles (1 = highest of 120 tiles per frame), weighted by kids' gaze density"),
                          nrow(dka), n_distinct(ka$participant)))
ggsave(file.path(out_dir, "gaze_feature_rank_slow_chopped_by_block_kid_adult.png"), pka, width = 9, height = 8.5, dpi = 300)
