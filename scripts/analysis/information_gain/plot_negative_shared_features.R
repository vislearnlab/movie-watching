## plot_negative_shared_features.R
## Segments with negative kids' shared (kids' own IG): salience, motion and semantics IG on their own (top, grouped bars; 0 = kid
## floor; white with colored outline where all three are negative) and shared (bottom; 0 = no redundant information), in bits, same order as plot_negative_shared_segments.R.
## Data from shared_vs_kid_adult_similarity_robust.py (kid ceiling <= 0 already dropped).
##
## Output: figures/checks/negative_shared_features_<set>_<variant>.png
## Usage:  Rscript scripts/analysis/information_gain/plot_negative_shared_features.R [--set slow_chopped --variant knots_floor]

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
COLORS <- c(salience = "#1e4c7c", motion = "#357a76", semantics = "#f09937")  # slide colors
SHARED <- "#8a8984"
INK <- "#0b0b0b"; INK2 <- "#52514e"

d <- read_csv(here("data", "results", "information_gain", "kids", sprintf("shared_vs_kid_adult_similarity_segments_%s_%s.csv", SET, VARIANT)),
              show_col_types = FALSE) |>
  filter(shared_prop < 0) |> arrange(shared_prop) |>
  mutate(label = sprintf("%s %d%s", video, seg_idx, if_else(all3_negative, " *", "")), seg = factor(label, unique(label)))
long <- d |> select(seg, all3_negative, salience = ig_S, motion = ig_M, semantics = ig_X) |>
  pivot_longer(c(salience, motion, semantics), names_to = "feature", values_to = "bits") |>
  mutate(feature = factor(feature, names(COLORS)), fill = if_else(all3_negative, "white", COLORS[as.character(feature)]))
theme_neg <- theme_classic(base_size = 13) +
  theme(axis.text = element_text(color = INK2), axis.title = element_text(color = INK2, size = 11))

pf <- ggplot(long, aes(seg, bits, color = feature, fill = I(fill))) +
  geom_hline(yintercept = 0, color = INK2, linewidth = 0.3) +
  geom_col(position = position_dodge(width = 0.85), width = 0.8, linewidth = 0.4) +
  scale_color_manual(values = COLORS, name = NULL, guide = guide_legend(override.aes = list(fill = unname(COLORS)))) +
  labs(x = NULL, y = "single-feature IG\n(bits above the kid floor)") +
  theme_neg +
  theme(axis.text.x = element_blank(), axis.ticks.x = element_blank(), legend.position = "top", legend.justification = "right")

ps <- ggplot(d, aes(seg, shared_bits)) +
  geom_hline(yintercept = 0, color = INK2, linewidth = 0.3) +
  geom_col(width = 0.7, fill = SHARED) +
  labs(x = NULL, y = "shared (bits)\n0 = no redundant information") +
  theme_neg +
  theme(axis.text.x = element_text(angle = 60, hjust = 1, color = INK, size = 10))

p <- pf / ps + plot_layout(heights = c(1.6, 1)) +
  plot_annotation(caption = "* and white bars = salience, motion and semantics IG all negative. Sorted as in negative_shared_segments (shared as % of the kid ceiling).",
                  theme = theme(plot.caption = element_text(color = INK2, size = 9.5, hjust = 0)))
out <- here("figures", "checks", sprintf("negative_shared_features_%s_%s.png", SET, VARIANT))
dir.create(dirname(out), recursive = TRUE, showWarnings = FALSE)
ggsave(out, p, width = 15, height = 8, dpi = 200, bg = "white")
cat("Saved", out, "\n")
