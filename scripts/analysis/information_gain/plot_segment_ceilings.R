## plot_segment_ceilings.R
## Every segment's ceiling (mean over kids; kids scored against the adult map, ceiling = adult mean gaze), sorted, colored by
## block; white bars = salience, motion and semantics IG all negative; dashed = median. Data from segment_ceilings.py.
##
## Output: figures/checks/ceiling_by_segment_<set>_kids_adultref.png
##         figures/checks/ceiling_by_block_<set>_kids_adultref.png (bar = block mean over segments, dot = segment)
## Usage:  Rscript scripts/analysis/information_gain/plot_segment_ceilings.R [--set cuts]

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

d <- read_csv(here("data", "results", "information_gain", "kids", sprintf("ceiling_by_segment_%s_kids_adultref.csv", SET)), show_col_types = FALSE) |>
  arrange(desc(ig_ceiling)) |>
  mutate(label = sprintf("%s %d%s", video, seg_idx, if_else(all3_negative, " *", "")), seg = factor(label, label),
         block = factor(block, names(BLOCK_COLORS)), fill = if_else(all3_negative, "white", BLOCK_COLORS[as.character(block)]))
MED <- median(d$ig_ceiling)

p <- ggplot(d, aes(seg, ig_ceiling, color = block, fill = I(fill))) +
  geom_col(width = 0.8, linewidth = 0.3) +
  geom_hline(yintercept = MED, color = INK, linewidth = 0.5, linetype = "dashed") +
  annotate("label", x = nrow(d), y = MED, label = sprintf("median %.2f bits", MED), hjust = 1, vjust = -0.3, label.size = 0, size = 3.6, color = INK) +
  scale_color_manual(values = BLOCK_COLORS, name = NULL, guide = guide_legend(override.aes = list(fill = unname(BLOCK_COLORS)))) +
  scale_y_continuous(expand = expansion(mult = c(0, 0.04))) +
  labs(x = NULL, y = "ceiling (bits above the kid floor)",
       title = sprintf("Ceiling for every segment: adult group map predicting the %d kids", d$n_kids_total[1]),
       caption = sprintf(paste0("%d unchopped segments (slow clips not chopped), sorted. Ceiling = how much better the adult mean gaze map predicts each kid's gaze ",
                                "than the kid floor, averaged over the segment's kids (%d-%d per segment).\nWhite bars and * = salience, motion and semantics IG all negative ",
                                "(%d segments, excluded from the slide waterfall)."), nrow(d), min(d$n_kids), max(d$n_kids), sum(d$all3_negative))) +
  theme_classic(base_size = 13) +
  theme(axis.text = element_text(color = INK2), axis.text.x = element_text(angle = 90, hjust = 1, vjust = 0.5, size = 6.5, color = INK),
        axis.ticks.x = element_blank(), axis.title = element_text(color = INK2), legend.position = "top", legend.justification = "right",
        plot.title = element_text(size = 15, face = "bold", color = INK), plot.caption = element_text(color = INK2, size = 9.5, hjust = 0))
out <- here("figures", "checks", sprintf("ceiling_by_segment_%s_kids_adultref.png", SET))
dir.create(dirname(out), recursive = TRUE, showWarnings = FALSE)
ggsave(out, p, width = 24, height = 7.5, dpi = 200, bg = "white")
cat("Saved", out, "\n")

bm <- d |> group_by(block) |> summarise(mean = mean(ig_ceiling), n = n(), .groups = "drop")
set.seed(0)
pb <- ggplot(bm, aes(block, mean, fill = block)) +
  geom_col(width = 0.65, alpha = 0.35) +
  geom_jitter(data = d, aes(block, ig_ceiling, color = block, fill = I(fill)), inherit.aes = FALSE, shape = 21, size = 2.2, stroke = 0.7,
              width = 0.18, height = 0) +
  scale_x_discrete(labels = function(b) sprintf("%s\nmean %.2f bits\n%d segments", b, bm$mean[match(b, bm$block)], bm$n[match(b, bm$block)])) +
  scale_fill_manual(values = BLOCK_COLORS, guide = "none") + scale_color_manual(values = BLOCK_COLORS, guide = "none") +
  scale_y_continuous(expand = expansion(mult = c(0, 0.04))) +
  labs(x = NULL, y = "ceiling (bits above the kid floor)", title = sprintf("Ceiling by block: adult group map predicting the %d kids", d$n_kids_total[1]),
       caption = sprintf(paste0("Bar = mean over the block's unchopped segments (slow clips not chopped); dot = one segment (mean over its kids).\n",
                                "Open white dots = salience, motion and semantics IG all negative (%d segments, excluded from the slide waterfall)."),
                         sum(d$all3_negative))) +
  theme_classic(base_size = 13) +
  theme(axis.text = element_text(color = INK2), axis.text.x = element_text(color = INK, size = 13), axis.title = element_text(color = INK2),
        plot.title = element_text(size = 14, face = "bold", color = INK), plot.caption = element_text(color = INK2, size = 9.5, hjust = 0))
out <- here("figures", "checks", sprintf("ceiling_by_block_%s_kids_adultref.png", SET))
ggsave(out, pb, width = 8.5, height = 6.5, dpi = 200, bg = "white")
cat("Saved", out, "\n")
