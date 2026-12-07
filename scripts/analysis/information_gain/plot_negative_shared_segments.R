## plot_negative_shared_segments.R
## Segments with negative kids' shared (kids' own IG): kid ceiling (top) and shared (bottom), in bits, in separate panels since
## their zeros differ; label = shared as % of the ceiling; dashed line = median kid ceiling over all segments. Data from shared_vs_kid_adult_similarity_robust.py (kid ceiling <= 0 already dropped).
##
## Output: figures/checks/negative_shared_segments_<set>_<variant>.png
## Usage:  Rscript scripts/analysis/information_gain/plot_negative_shared_segments.R [--set slow_chopped --variant knots_floor]

suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(readr)
  library(ggplot2)
  library(patchwork)
  library(here)
})

a <- commandArgs(trailingOnly = TRUE)
SET <- if ("--set" %in% a) a[match("--set", a) + 1] else "slow_chopped"
VARIANT <- if ("--variant" %in% a) a[match("--variant", a) + 1] else "knots_floor"
INK <- "#0b0b0b"; INK2 <- "#52514e"

d <- read_csv(here("data", "results", "information_gain", "kids", sprintf("shared_vs_kid_adult_similarity_segments_%s_%s.csv", SET, VARIANT)),
              show_col_types = FALSE)
MED <- median(d$ig_ceiling)
d <- d |> filter(shared_prop < 0) |> arrange(shared_prop) |>
  mutate(seg = factor(sprintf("%s %d%s", video, seg_idx, if_else(all3_negative, " *", "")), unique(sprintf("%s %d%s", video, seg_idx, if_else(all3_negative, " *", "")))))
FILLS <- c(`kid ceiling` = "#a9c8ea", shared = "#1f4e8c",
           `kid ceiling (all 3 negative)` = "white", `shared (all 3 negative)` = "#8a8984")
d <- d |> mutate(fill_c = factor(if_else(all3_negative, "kid ceiling (all 3 negative)", "kid ceiling"), names(FILLS)),
                 fill_s = factor(if_else(all3_negative, "shared (all 3 negative)", "shared"), names(FILLS)))
fill_scale <- function(guide) scale_fill_manual(values = FILLS, name = NULL, drop = FALSE, guide = guide,
                                                labels = c("kid ceiling", "shared", "", "all 3 single-feature IG values negative"))
theme_neg <- theme_classic(base_size = 13) +
  theme(axis.text = element_text(color = INK2), axis.title = element_text(color = INK2, size = 11))

pc <- ggplot(d, aes(seg, ig_ceiling, fill = fill_c)) +
  geom_col(width = 0.7, color = INK, linewidth = 0.3) +
  geom_col(data = tibble(seg = d$seg[1], ig_ceiling = 0, fill_c = factor(names(FILLS), names(FILLS))), width = 0, color = INK,
           linewidth = 0.3) +  # zero-width bars so all four keys appear in the legend
  geom_hline(yintercept = MED, color = INK, linewidth = 0.5, linetype = "dashed") +
  annotate("label", x = 0.6, y = MED, label = sprintf("median kid ceiling, all segments: %.2f bits", MED), hjust = 0, vjust = -0.3, label.size = 0,
           size = 3.4, color = INK) +
  fill_scale(guide_legend(nrow = 2, byrow = TRUE)) +
  scale_y_continuous(expand = expansion(mult = c(0, 0.05))) +
  labs(x = NULL, y = "kid ceiling\n(bits above the kid floor)", title = "What is up with these negative values") +
  theme_neg +
  theme(axis.text.x = element_blank(), axis.ticks.x = element_blank(),
        legend.position = "inside", legend.position.inside = c(1, 1.02), legend.justification = c(1, 0),
        plot.title = element_text(size = 16, face = "bold", color = INK, margin = margin(b = 40)))

ps <- ggplot(d, aes(seg, shared_bits, fill = fill_s)) +
  geom_hline(yintercept = 0, color = INK2, linewidth = 0.3) +
  geom_col(width = 0.7, color = INK, linewidth = 0.3) +
  geom_text(aes(y = shared_bits - 0.02, label = sprintf("%.0f%%", 100 * shared_prop)), size = 3, color = INK, angle = 90, hjust = 1) +
  fill_scale("none") +
  scale_y_continuous(expand = expansion(mult = c(0.35, 0.05))) +
  labs(x = NULL, y = "shared (bits)\n0 = no redundant information;\nlabel = % of kid ceiling") +
  theme_neg +
  theme(axis.text.x = element_text(angle = 60, hjust = 1, color = INK, size = 10))

p <- pc / ps + plot_layout(heights = c(1.6, 1))
out <- here("figures", "checks", sprintf("negative_shared_segments_%s_%s.png", SET, VARIANT))
dir.create(dirname(out), recursive = TRUE, showWarnings = FALSE)
ggsave(out, p, width = 15, height = 8, dpi = 200, bg = "white")
cat("Saved", out, "\n")
