## plot_shared_vs_kid_adult_similarity.R
## Per segment: the kids' shared part of the all-three model (kids' own IG, % of the kid ceiling) vs kid-to-adult similarity
## (adult_r, mean over kids +/- 1 SE across kids), colored by block; segments with kid ceiling <= 0 dropped. --exclude all3neg:
## segments with all three single-feature IGs negative drawn hollow and left out of rho and the lines.
## Data from shared_vs_kid_adult_similarity_robust.py.
##
## Output: figures/information_gain/kids/shared_vs_kid_adult_similarity_<set>_<variant>[_excl_all3neg].png
## Usage:  Rscript scripts/analysis/information_gain/plot_shared_vs_kid_adult_similarity.R [--set slow_chopped --variant knots_floor --exclude all3neg]

suppressPackageStartupMessages({
  library(dplyr)
  library(readr)
  library(ggplot2)
  library(here)
})
source(here("scripts", "analysis", "block_colors.R"))

a <- commandArgs(trailingOnly = TRUE)
SET <- if ("--set" %in% a) a[match("--set", a) + 1] else "slow_chopped"
VARIANT <- if ("--variant" %in% a) a[match("--variant", a) + 1] else "knots_floor"
INK <- "#0b0b0b"; INK2 <- "#52514e"
DATA <- here("data", "results", "information_gain", "kids")
EXCL <- "--exclude" %in% a && a[match("--exclude", a) + 1] == "all3neg"

d_all <- read_csv(file.path(DATA, sprintf("shared_vs_kid_adult_similarity_segments_%s_%s.csv", SET, VARIANT)), show_col_types = FALSE)
d <- if (EXCL) filter(d_all, !all3_negative) else d_all
hollow <- if (EXCL) filter(d_all, all3_negative) else d_all[0, ]
st <- read_csv(file.path(DATA, sprintf("shared_vs_kid_adult_similarity_stats_%s_%s.csv", SET, VARIANT)), show_col_types = FALSE) |>
  filter(version == if (EXCL) "excl_all3_negative" else "all")
s_all <- filter(st, block == "all")
n_blk <- d |> count(block)
XMIN <- -25  # display only; rho uses all segments
n_off <- sum(100 * d$shared_prop < XMIN); n_off_h <- sum(100 * hollow$shared_prop < XMIN)

p <- ggplot(d, aes(100 * shared_prop, adult_r, color = block)) +
  geom_vline(xintercept = 0, color = INK2, linewidth = 0.3) +
  geom_errorbar(aes(ymin = adult_r - adult_r_se, ymax = adult_r + adult_r_se), width = 0, linewidth = 0.35, alpha = 0.5) +
  geom_point(size = 1.9, alpha = 0.85) +
  geom_point(data = hollow, shape = 21, size = 2.2, stroke = 0.7, color = INK2, fill = NA) +
  geom_smooth(method = "lm", formula = y ~ x, se = FALSE, linewidth = 0.8, fullrange = FALSE) +
  geom_smooth(aes(group = 1), method = "lm", formula = y ~ x, se = FALSE, linewidth = 1, color = INK, linetype = "dashed") +
  scale_color_manual(values = BLOCK_COLORS, name = NULL,
                     labels = sprintf("%s (%d, rho %.2f [%.2f, %.2f])", n_blk$block, n_blk$n, st$rho[match(n_blk$block, st$block)],
                                      st$lo[match(n_blk$block, st$block)], st$hi[match(n_blk$block, st$block)]),
                     guide = guide_legend(nrow = 2)) +
  scale_x_continuous(labels = function(x) paste0(x, "%")) +
  coord_cartesian(xlim = c(XMIN, NA)) +
  labs(x = "shared information (kids' own IG, % of kid ceiling)", y = "kid-to-adult similarity (r with adult mean map)",
       caption = sprintf(paste0(
         "Dot = one %s segment. Legend: block, n segments, Spearman rho [95%% CI, segment bootstrap within block].\n",
         "x: shared part of the all-three model in the kids' own IG (kid floor, kid curves, ceiling = other kids).\n",
         "y: mean over kids of the Pearson r across 120 tiles between the kid's map and the adult group mean map; whiskers = +/- 1 SE across kids.\n",
         "All segments: Spearman rho = %.2f [%.2f, %.2f] (95%% CI, clip bootstrap). Lines = least-squares fits per block (solid), all segments (dashed).\n",
         "%d segments with shared < %d%% are off the left edge but included in rho and the lines. %d segments with kid ceiling <= 0 dropped.%s"),
         SET, s_all$rho, s_all$lo, s_all$hi, n_off, XMIN, 2L,
         if (EXCL) sprintf("\nHollow gray = %d segments where salience, motion and semantics IG are all negative; not in rho or the lines (%d of them off the left edge).",
                           nrow(hollow), n_off_h) else "")) +
  theme_classic(base_size = 13) +
  theme(axis.text = element_text(color = INK2), axis.title = element_text(color = INK2),
        plot.title = element_text(size = 13, face = "bold"), legend.position = "top", legend.justification = "left",
        plot.caption = element_text(color = INK2, size = 9.5, hjust = 0))
out <- here("figures", "information_gain", "kids", sprintf("shared_vs_kid_adult_similarity_%s_%s%s.png", SET, VARIANT, if (EXCL) "_excl_all3neg" else ""))
dir.create(dirname(out), recursive = TRUE, showWarnings = FALSE)
ggsave(out, p, width = 10, height = 7, dpi = 200, bg = "white")
cat("Saved", out, "\n")
