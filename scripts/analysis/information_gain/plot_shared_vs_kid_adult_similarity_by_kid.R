## plot_shared_vs_kid_adult_similarity_by_kid.R
## Per kid: the kid's shared part of the all-three model (kids' own IG, % of the kid's ceiling) vs kid-to-adult similarity
## (adult_r, mean over the kid's segments +/- 1 SE across segments), colored by age. Data from shared_vs_adult_similarity_by_kid.py.
##
## Output: figures/information_gain/kids/shared_vs_kid_adult_similarity_by_kid_<set>_<variant>.png
## Usage:  Rscript scripts/analysis/information_gain/plot_shared_vs_kid_adult_similarity_by_kid.R [--set slow_chopped --variant knots_floor]

suppressPackageStartupMessages({
  library(dplyr)
  library(readr)
  library(ggplot2)
  library(here)
})

a <- commandArgs(trailingOnly = TRUE)
SET <- if ("--set" %in% a) a[match("--set", a) + 1] else "slow_chopped"
VARIANT <- if ("--variant" %in% a) a[match("--variant", a) + 1] else "knots_floor"
INK <- "#0b0b0b"; INK2 <- "#52514e"

d <- read_csv(here("data", "results", "information_gain", "kids", sprintf("shared_vs_adult_similarity_by_kid_%s_%s.csv", SET, VARIANT)),
              show_col_types = FALSE) |> mutate(shared = 100 * shared_prop)
ct <- suppressWarnings(cor.test(d$shared, d$adult_r, method = "spearman", exact = FALSE))

p <- ggplot(d, aes(shared, adult_r)) +
  geom_smooth(method = "lm", formula = y ~ x, se = FALSE, linewidth = 0.8, color = INK, linetype = "dashed") +
  geom_errorbar(aes(ymin = adult_r - adult_r_se, ymax = adult_r + adult_r_se, color = age_years), width = 0, linewidth = 0.5) +
  geom_point(aes(fill = age_years, size = n_segments_ig), shape = 21, color = "white", stroke = 0.4) +
  scale_fill_viridis_c(option = "D", end = 0.9, name = "age (years)") +
  scale_color_viridis_c(option = "D", end = 0.9, guide = "none") +
  scale_size_area(max_size = 5, name = "segments", guide = guide_legend(override.aes = list(fill = "#8a8984"))) +
  scale_x_continuous(labels = function(x) paste0(x, "%")) +
  labs(x = "shared information (kid's own IG, % of the kid's ceiling)", y = "kid-to-adult similarity (r with adult mean map)",
       caption = sprintf(paste0(
         "Dot = one kid (n = %d), %s segments. x: shared part of the all-three model from the kid's mean IGs, kids' own pipeline\n",
         "(kid floor, kid curves, ceiling = other kids). y: mean over the kid's segments of the Pearson r across 120 tiles between the kid's map\n",
         "and the adult group mean map; whiskers = +/- 1 SE across the kid's segments. Spearman rho = %.2f, p = %.2f. Dashed = least-squares line.\n",
         "Kids saw different clip sets, so part of the spread is which clips they saw."), nrow(d), SET, ct$estimate, ct$p.value)) +
  theme_classic(base_size = 13) +
  theme(axis.text = element_text(color = INK2), axis.title = element_text(color = INK2), legend.position = "right",
        plot.caption = element_text(color = INK2, size = 9.5, hjust = 0))
out <- here("figures", "information_gain", "kids", sprintf("shared_vs_kid_adult_similarity_by_kid_%s_%s.png", SET, VARIANT))
dir.create(dirname(out), recursive = TRUE, showWarnings = FALSE)
ggsave(out, p, width = 10, height = 7, dpi = 200, bg = "white")
cat("Saved", out, "\n")
