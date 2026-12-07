## plot_segment_all3_shared.R
## Every segment: the all-three model's information gain explained (white bar, block-colored outline) with its shared part overlaid (block color),
## each as % of the segment's ceiling; kids scored against the adult map (ceiling = adult mean gaze). One row per block, sorted by all three.
## Data from segment_ceilings.py.
##
## Output: figures/checks/all3_shared_by_segment_<set>_kids_adultref.png
## Usage:  Rscript scripts/analysis/information_gain/plot_segment_all3_shared.R [--set cuts]

suppressPackageStartupMessages({
  library(dplyr)
  library(readr)
  library(ggplot2)
  library(here)
})
source(here("scripts", "analysis", "block_colors.R"))

a <- commandArgs(trailingOnly = TRUE)
SET <- if ("--set" %in% a) a[match("--set", a) + 1] else "cuts"
INK <- "#0b0b0b"; INK2 <- "#52514e"; SHARED <- "#8a8984"
YMIN <- -60  # display only; segments below are listed in the caption

d <- read_csv(here("data", "results", "information_gain", "kids", sprintf("ceiling_by_segment_%s_kids_adultref.csv", SET)), show_col_types = FALSE) |>
  mutate(all = 100 * all_prop, shared = 100 * shared_prop, block = factor(block, names(BLOCK_COLORS))) |>
  arrange(desc(all)) |>
  mutate(label = sprintf("%s %d%s", video, seg_idx, if_else(all3_negative, " *", "")), seg = factor(label, label))
clipped <- d |> filter(pmin(all, shared) < YMIN) |>
  mutate(txt = sprintf("%s (all %.0f%%, shared %.0f%%)", label, all, shared))

p <- ggplot(d, aes(seg)) +
  geom_hline(yintercept = 0, color = INK2, linewidth = 0.3) +
  geom_col(aes(y = all, color = block), width = 0.85, fill = "white", linewidth = 0.35) +
  geom_col(aes(y = shared, fill = block), width = 0.45) +
  scale_color_manual(values = BLOCK_COLORS, guide = "none") +
  scale_fill_manual(values = BLOCK_COLORS, guide = "none") +
  facet_wrap(~block, ncol = 1, scales = "free_x") +
  scale_y_continuous(labels = function(x) paste0(x, "%"), breaks = seq(-50, 100, 25)) +
  coord_cartesian(ylim = c(YMIN, NA)) +
  labs(x = NULL, y = "information gain explained (% of the segment's ceiling)",
       title = "All-three model (outlined) and its shared part (filled), every segment",
       caption = sprintf(paste0("%d unchopped segments (slow clips not chopped), one row per block, each sorted by the all-three model. Kids scored against the adult map ",
                                "(kid floor, adult curves refit on the kid floor, ceiling = adult mean gaze); each value = the segment's mean over kids / its mean ceiling.\n",
                                "* = salience, motion and semantics IG all negative (excluded from the slide waterfall). Median: all three %.0f%%, shared %.0f%%.\n",
                                "y axis cut at %d%%; below it: %s."), nrow(d), median(d$all), median(d$shared), YMIN, paste(clipped$txt, collapse = "; "))) +
  theme_classic(base_size = 13) +
  theme(axis.text = element_text(color = INK2), axis.text.x = element_text(angle = 90, hjust = 1, vjust = 0.5, size = 7, color = INK),
        axis.ticks.x = element_blank(), axis.title = element_text(color = INK2), strip.background = element_blank(), strip.text = element_text(size = 13, face = "bold", hjust = 0),
        plot.title = element_text(size = 15, face = "bold", color = INK), plot.caption = element_text(color = INK2, size = 9.5, hjust = 0))
out <- here("figures", "checks", sprintf("all3_shared_by_segment_%s_kids_adultref.png", SET))
dir.create(dirname(out), recursive = TRUE, showWarnings = FALSE)
ggsave(out, p, width = 18, height = 16, dpi = 200, bg = "white")
cat("Saved", out, "\n")
