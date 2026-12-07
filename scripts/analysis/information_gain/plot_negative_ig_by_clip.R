## plot_negative_ig_by_clip.R
## Per clip, grouped bars: % of segments with negative single-feature IG (segment mean over kids), kids scored against the
## adult map, plus a summary panel (bar = pooled %, 95% clip-bootstrap CI, dot = clip). Data from negative_ig_by_clip.py.
##
## Output: figures/checks/negative_ig_by_clip_<set>_kids_adultref.png
##         figures/checks/negative_ig_by_block_<set>_kids_adultref.png (pooled % per block, CI from resampling clips within block)
## Usage:  Rscript scripts/analysis/information_gain/plot_negative_ig_by_clip.R [--set slow_chopped]

suppressPackageStartupMessages({
  library(dplyr)
  library(readr)
  library(ggplot2)
  library(patchwork)
  library(here)
})

a <- commandArgs(trailingOnly = TRUE)
SET <- if ("--set" %in% a) a[match("--set", a) + 1] else "slow_chopped"
COLORS <- c(salience = "#1e4c7c", motion = "#357a76", semantics = "#f09937")  # slide colors
INK <- "#0b0b0b"; INK2 <- "#52514e"

d <- read_csv(here("data", "results", "information_gain", "kids", sprintf("negative_ig_by_clip_%s_kids_adultref.csv", SET)),
              show_col_types = FALSE) |>
  mutate(feature = factor(feature, names(COLORS)), block = factor(block, c("frank", "pixar", "sesame", "slow")),
         video = factor(video, unique(video[order(block, video)])))
n <- d |> distinct(block, video, n_segments)

pc <- ggplot(d, aes(video, pct_negative, fill = feature)) +
  geom_col(position = position_dodge(width = 0.8), width = 0.75) +
  geom_text(data = n, aes(video, -4, label = sprintf("n=%d", n_segments)), inherit.aes = FALSE, size = 3, color = INK2) +
  facet_grid(~block, scales = "free_x", space = "free_x") +
  scale_fill_manual(values = COLORS, name = NULL) +
  scale_y_continuous(labels = function(x) paste0(x, "%"), limits = c(-6, 100), breaks = seq(0, 100, 25)) +
  labs(x = NULL, y = "segments with negative IG", title = "A. By clip") +
  theme_classic(base_size = 13) +
  theme(axis.text = element_text(color = INK2), axis.text.x = element_text(angle = 30, hjust = 1, color = INK),
        axis.title = element_text(color = INK2), legend.position = "top", legend.justification = "left",
        strip.background = element_blank(), strip.text = element_text(size = 13, face = "bold"),
        plot.title = element_text(size = 14, face = "bold"))

N_BOOT <- 10000
clips <- as.character(unique(d$video))
set.seed(0)
boot <- replicate(N_BOOT, sample(clips, replace = TRUE))  # same clip resamples for every feature
sm <- d |> group_by(feature) |> group_modify(function(g, k) {
  neg <- setNames(g$n_negative, g$video); tot <- setNames(g$n_segments, g$video)
  b <- apply(boot, 2, function(v) 100 * sum(neg[v]) / sum(tot[v]))
  tibble(pooled = 100 * sum(neg) / sum(tot), lo = quantile(b, 0.025), hi = quantile(b, 0.975))
}) |> ungroup()
ps <- ggplot(sm, aes(feature, pooled, fill = feature)) +
  geom_col(width = 0.7, alpha = 0.85) +
  geom_errorbar(aes(ymin = lo, ymax = hi), width = 0, linewidth = 0.6, color = INK) +
  geom_jitter(data = d, aes(feature, pct_negative), width = 0.12, height = 0, size = 1.8, color = INK2, alpha = 0.7, inherit.aes = FALSE) +
  geom_text(aes(y = 97, label = sprintf("%.0f%%\n[%.0f, %.0f]", pooled, lo, hi)), size = 3.3, color = INK, vjust = 1) +
  scale_fill_manual(values = COLORS, guide = "none") +
  scale_y_continuous(labels = function(x) paste0(x, "%"), limits = c(-6, 100), breaks = seq(0, 100, 25)) +
  labs(x = NULL, y = NULL, title = "B. Across clips") +
  theme_classic(base_size = 13) +
  theme(axis.text = element_text(color = INK2), axis.text.x = element_text(color = INK, angle = 30, hjust = 1),
        plot.title = element_text(size = 14, face = "bold"))

p <- pc + ps + plot_layout(widths = c(4.2, 1)) +
  plot_annotation(caption = sprintf(paste0("Per clip, %% of %s segments whose single-feature information gain (mean over kids) is below 0, i.e. the model ",
                                "predicts kids' gaze worse than the kid floor.\nKids scored against the adult map (kid floor, adult curves ",
                                "refit on the kid floor). n = segments per clip.\nB: bar = %% of all segments pooled over clips, 95%% CI from resampling the 12 clips (%d resamples); dot = one clip."), SET, N_BOOT),
                  theme = theme(plot.caption = element_text(color = INK2, size = 9.5, hjust = 0)))
out <- here("figures", "checks", sprintf("negative_ig_by_clip_%s_kids_adultref.png", SET))
dir.create(dirname(out), recursive = TRUE, showWarnings = FALSE)
ggsave(out, p, width = 15, height = 6, dpi = 200, bg = "white")
cat("Saved", out, "\n")

bl <- d |> group_by(block, feature) |> group_modify(function(g, k) {
  neg <- setNames(g$n_negative, g$video); tot <- setNames(g$n_segments, g$video)
  pooled <- 100 * sum(neg) / sum(tot)
  if (nrow(g) < 2) return(tibble(pooled = pooled, lo = NA_real_, hi = NA_real_, n_clips = nrow(g)))
  b <- replicate(N_BOOT, { v <- sample(as.character(g$video), replace = TRUE); 100 * sum(neg[v]) / sum(tot[v]) })
  tibble(pooled = pooled, lo = quantile(b, 0.025), hi = quantile(b, 0.975), n_clips = nrow(g))
}) |> ungroup()
DODGE <- position_dodge(width = 0.8)
pb <- ggplot(bl, aes(block, pooled, fill = feature)) +
  geom_col(position = DODGE, width = 0.75, alpha = 0.85) +
  geom_point(data = d, aes(block, pct_negative, group = feature), position = position_jitterdodge(jitter.width = 0.12, dodge.width = 0.8, seed = 0),
             size = 1.8, color = INK2, alpha = 0.7, inherit.aes = FALSE) +
  geom_errorbar(aes(ymin = lo, ymax = hi), position = DODGE, width = 0, linewidth = 0.6, color = INK, na.rm = TRUE) +
  geom_text(aes(y = -4, label = sprintf("%.0f%%", pooled)), position = DODGE, size = 3.2, color = INK) +
  scale_fill_manual(values = COLORS, name = NULL) +
  scale_x_discrete(labels = function(b) sprintf("%s\n(%d clip%s)", b, n <- bl$n_clips[match(b, bl$block)], ifelse(n == 1, "", "s"))) +
  scale_y_continuous(labels = function(x) paste0(x, "%"), limits = c(-6, 100), breaks = seq(0, 100, 25)) +
  labs(x = NULL, y = "segments with negative IG",
       caption = sprintf(paste0("Per block, %% of %s segments (pooled over the block's clips) whose single-feature information gain (mean over kids) is below 0.\n",
                                "Kids scored against the adult map (kid floor, adult curves refit on the kid floor). Dot = one clip. Whiskers = 95%% CI from ",
                                "resampling\nthe block's clips (%d resamples); with 3-4 clips per block these are rough, and pixar (1 clip) has none."), SET, N_BOOT)) +
  theme_classic(base_size = 13) +
  theme(axis.text = element_text(color = INK2), axis.text.x = element_text(color = INK, size = 12), axis.title = element_text(color = INK2),
        legend.position = "top", legend.justification = "left", plot.caption = element_text(color = INK2, size = 9.5, hjust = 0))
out <- here("figures", "checks", sprintf("negative_ig_by_block_%s_kids_adultref.png", SET))
ggsave(out, pb, width = 9, height = 6, dpi = 200, bg = "white")
cat("Saved", out, "\n")
