## plot_shared_ceiling_pairs.R
## Per segment, by block: the ceiling and the shared part of the all-three model, both in bits, joined by a line; kids scored
## against the adult map (ceiling = adult mean gaze). Segments sorted by shared within each block. Dashed = salience, motion and
## semantics IG all negative. Black line = block mean shared, without those segments (as the slide waterfall). Data from segment_ceilings.py.
##
## Output: figures/checks/shared_ceiling_pairs_<set>_kids_adultref.png
## Usage:  Rscript scripts/analysis/information_gain/plot_shared_ceiling_pairs.R [--set cuts]

suppressPackageStartupMessages({
  library(dplyr)
  library(readr)
  library(ggplot2)
  library(here)
})
source(here("scripts", "analysis", "block_colors.R"))

a <- commandArgs(trailingOnly = TRUE)
SET <- if ("--set" %in% a) a[match("--set", a) + 1] else "cuts"
INK <- "#0b0b0b"; INK2 <- "#52514e"
HALF <- 0.4  # half-width of each block's column

d <- read_csv(here("data", "results", "information_gain", "kids", sprintf("ceiling_by_segment_%s_kids_adultref.csv", SET)), show_col_types = FALSE) |>
  mutate(block = factor(block, names(BLOCK_COLORS))) |>
  group_by(block) |> arrange(shared_bits, .by_group = TRUE) |>
  mutate(x = as.integer(block) - HALF + 2 * HALF * (row_number() - 0.5) / n()) |> ungroup()
n <- d |> count(block)
bm <- d |> filter(!all3_negative) |> group_by(block) |>
  summarise(shared = mean(shared_bits), pct = 100 * shared / mean(ig_ceiling), .groups = "drop") |>
  mutate(x0 = as.integer(block) - HALF, x1 = as.integer(block) + HALF)

p <- ggplot(d) +
  geom_hline(yintercept = 0, color = INK2, linewidth = 0.3) +
  geom_segment(aes(x = x, xend = x, y = shared_bits, yend = ig_ceiling, color = block, linetype = all3_negative), linewidth = 0.35, alpha = 0.6) +
  geom_point(aes(x, ig_ceiling, color = block), size = 1.6) +
  geom_point(aes(x, shared_bits), size = 1.3, color = INK2) +
  geom_segment(data = bm, aes(x = x0, xend = x1, y = shared, yend = shared), color = INK, linewidth = 0.9) +
  scale_color_manual(values = BLOCK_COLORS, guide = "none") +
  scale_linetype_manual(values = c(`FALSE` = "solid", `TRUE` = "22"), guide = "none") +
  scale_x_continuous(breaks = seq_along(levels(d$block)), labels = sprintf("%s\n%d segments\nmean shared %.2f bits (%.1f%%)", n$block, n$n, bm$shared, bm$pct)) +
  labs(x = NULL, y = "bits above the kid floor", title = "Ceiling (colored) and shared information (gray), every segment",
       caption = sprintf(paste0("Kids scored against the adult map (kid floor, adult curves refit on the kid floor, ceiling = adult mean gaze); %d unchopped segments.\n",
                                "Each vertical line = one segment, from its shared bits (gray dot) to its ceiling (colored dot); segments sorted by shared within each block.\n",
                                "Shared = the part of the all-three model's gain over the floor that no single feature accounts for. ",
                                "Dashed = the %d segments where salience, motion and semantics IG are all negative.\n",
                                "Black line = block mean shared bits over segments, without the dashed ones; %% = mean shared / mean ceiling of those segments."),
                         nrow(d), sum(d$all3_negative))) +
  theme_classic(base_size = 13) +
  theme(axis.text = element_text(color = INK2), axis.text.x = element_text(color = INK, size = 12), axis.ticks.x = element_blank(),
        axis.title = element_text(color = INK2), plot.title = element_text(size = 14, face = "bold", color = INK),
        plot.caption = element_text(color = INK2, size = 9.5, hjust = 0))
out <- here("figures", "checks", sprintf("shared_ceiling_pairs_%s_kids_adultref.png", SET))
dir.create(dirname(out), recursive = TRUE, showWarnings = FALSE)
ggsave(out, p, width = 13, height = 7.3, dpi = 200, bg = "white")
cat("Saved", out, "\n")
