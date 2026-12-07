## plot_shared_by_block.R
## Shared part of the all-three model by block, kids scored against the adult map (ceiling = adult mean gaze). Bar = the block's
## mean shared bits / its mean ceiling over segments, without the all-three-negative segments (as the slide waterfall);
## dot = one segment's shared / its own ceiling (open = all three negative, not in the bar). Data from segment_ceilings.py.
##
## Output: figures/checks/shared_by_block_<set>_kids_adultref.png
## Usage:  Rscript scripts/analysis/information_gain/plot_shared_by_block.R [--set cuts]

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
YMIN <- -60  # display only

d <- read_csv(here("data", "results", "information_gain", "kids", sprintf("ceiling_by_segment_%s_kids_adultref.csv", SET)), show_col_types = FALSE) |>
  mutate(block = factor(block, names(BLOCK_COLORS)), shared = 100 * shared_prop,
         fill = if_else(all3_negative, "white", BLOCK_COLORS[as.character(block)]))
bm <- d |> filter(!all3_negative) |> group_by(block) |>
  summarise(value = 100 * mean(shared_bits) / mean(ig_ceiling), n = n(), .groups = "drop")
off <- d |> filter(shared < YMIN)

set.seed(0)
p <- ggplot(bm, aes(block, value, fill = block)) +
  geom_hline(yintercept = 0, color = INK2, linewidth = 0.3) +
  geom_col(width = 0.65, alpha = 0.35) +
  geom_jitter(data = d, aes(block, pmax(shared, YMIN), color = block, fill = I(fill)), inherit.aes = FALSE, shape = 21, size = 2.2,
              stroke = 0.7, width = 0.18, height = 0) +
  scale_fill_manual(values = BLOCK_COLORS, guide = "none") + scale_color_manual(values = BLOCK_COLORS, guide = "none") +
  scale_x_discrete(labels = function(b) sprintf("%s\nshared %.1f%%\n%d segments", b, bm$value[match(b, bm$block)], bm$n[match(b, bm$block)])) +
  scale_y_continuous(labels = function(x) paste0(x, "%")) +
  coord_cartesian(ylim = c(YMIN, NA)) +
  labs(x = NULL, y = "shared information (% of ceiling)", title = "Shared information by block",
       caption = sprintf(paste0("Kids scored against the adult map (kid floor, adult curves refit on the kid floor, ceiling = adult mean gaze); unchopped segments.\n",
                                "Bar = the block's mean shared bits / its mean ceiling, without the %d segments where salience, motion and semantics IG are all negative.\n",
                                "Dot = one segment's shared / its own ceiling; open dots = those %d segments. %d dots below %d%% are drawn at the bottom edge."),
                         sum(d$all3_negative), sum(d$all3_negative), nrow(off), YMIN)) +
  theme_classic(base_size = 13) +
  theme(axis.text = element_text(color = INK2), axis.text.x = element_text(color = INK, size = 12), axis.title = element_text(color = INK2),
        plot.title = element_text(size = 14, face = "bold", color = INK), plot.caption = element_text(color = INK2, size = 9.5, hjust = 0))
out <- here("figures", "checks", sprintf("shared_by_block_%s_kids_adultref.png", SET))
dir.create(dirname(out), recursive = TRUE, showWarnings = FALSE)
ggsave(out, p, width = 9, height = 7, dpi = 200, bg = "white")
cat("Saved", out, "\n")
print(bm)
