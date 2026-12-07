## plot_duration_vs_adult_similarity.R
## Per segment, Frank, Pixar and Sesame: segment length vs kid-to-adult similarity (adult_r, mean +/- 1 SE over kids), one panel
## per block plus all three pooled. Spearman rho: pooled with a clip bootstrap CI, per block with a segment bootstrap CI.
## All-three-negative segments excluded (as the slide waterfall), and segments over MAX_DUR s. Data from shared_vs_kid_adult_similarity_adultref.py.
##
## Output: figures/checks/duration_vs_adult_similarity_cuts_kids_adultref.png
## Usage:  Rscript scripts/analysis/information_gain/plot_duration_vs_adult_similarity.R

suppressPackageStartupMessages({
  library(dplyr)
  library(readr)
  library(ggplot2)
  library(here)
})
source(here("scripts", "analysis", "block_colors.R"))

INK <- "#0b0b0b"; INK2 <- "#52514e"; NBOOT <- 2000
MAX_DUR <- 20  # drops one 27 s Pixar segment
BLOCKS <- c("frank", "pixar", "sesame")

d <- read_csv(here("data", "results", "information_gain", "kids", "shared_vs_kid_adult_similarity_segments_cuts_kids_adultref.csv"),
              show_col_types = FALSE) |> filter(block %in% BLOCKS, !all3_negative)
long <- d |> filter(seg_dur_s > MAX_DUR)
d <- d |> filter(seg_dur_s <= MAX_DUR)
sp <- function(x) cor(x$seg_dur_s, x$adult_r, method = "spearman")
set.seed(0)
boot <- function(x, by_clip) quantile(replicate(NBOOT, {
  b <- if (by_clip) bind_rows(lapply(sample(unique(x$video), replace = TRUE), function(v) filter(x, video == v))) else x[sample(nrow(x), replace = TRUE), ]
  sp(b)
}), c(0.025, 0.975))
pan <- bind_rows(d |> mutate(panel = block), d |> mutate(panel = "all three blocks")) |>
  mutate(panel = factor(panel, c(BLOCKS, "all three blocks")))
st <- pan |> group_by(panel) |> group_modify(function(x, k) {
  ci <- boot(x, k$panel == "all three blocks")
  tibble(n = nrow(x), rho = sp(x), lo = ci[1], hi = ci[2])
}) |> ungroup() |> mutate(label = sprintf("rho %.2f [%.2f, %.2f]\n%d segments%s", rho, lo, hi, n, if_else(panel == "all three blocks", ", clip CI", "")))
print(st)

p <- ggplot(pan, aes(seg_dur_s, adult_r, color = block)) +
  geom_errorbar(aes(ymin = adult_r - adult_r_se, ymax = adult_r + adult_r_se), width = 0, linewidth = 0.35, alpha = 0.5) +
  geom_point(size = 1.9, alpha = 0.85) +
  geom_smooth(aes(group = 1), method = "lm", formula = y ~ x, se = FALSE, color = INK, linetype = "dashed", linewidth = 0.8) +
  geom_label(data = st, aes(x = Inf, y = -Inf, label = label), inherit.aes = FALSE, hjust = 1.03, vjust = -0.1, size = 3.3,
             color = INK, fill = "white", linewidth = 0, alpha = 0.85) +
  facet_wrap(~panel, nrow = 1, scales = "free_x") +
  scale_color_manual(values = BLOCK_COLORS, guide = "none") +
  labs(x = "segment length (s)", y = "kid-to-adult similarity (r with adult mean map)",
       title = "Segment length vs adult-likeness, Frank, Pixar and Sesame",
       caption = sprintf(paste0("Dot = one unchopped segment (same segments in both segment sets for these blocks), without the all-three-negative segments. ",
                        "y: mean over the segment's kids of the Pearson r\nacross 120 tiles between the kid's map and the adult group mean map; ",
                        "whiskers = +/- 1 SE across kids. Spearman rho [95%% CI]: per block, segment bootstrap; pooled, clip bootstrap.\n",
                        "Dashed = least-squares line. Left out: %s seg %d (%.0f s, the only segment over %d s)."),
                         long$video, long$seg_idx, long$seg_dur_s, MAX_DUR)) +
  theme_classic(base_size = 13) +
  theme(axis.text = element_text(color = INK2), axis.title = element_text(color = INK2), strip.background = element_blank(), panel.spacing = unit(16, "pt"),
        strip.text = element_text(size = 13, face = "bold"), plot.title = element_text(size = 14, face = "bold", color = INK),
        plot.caption = element_text(color = INK2, size = 9.5, hjust = 0))
out <- here("figures", "checks", "duration_vs_adult_similarity_cuts_kids_adultref.png")
ggsave(out, p, width = 15, height = 5.5, dpi = 200, bg = "white")
cat("Saved", out, "\n")
