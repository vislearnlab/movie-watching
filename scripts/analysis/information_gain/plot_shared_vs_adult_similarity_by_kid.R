## plot_shared_vs_adult_similarity_by_kid.R
## One dot per kid: kid-to-adult similarity (x, mean adult_r over the kid's segments) vs the shared part of the all-three
## model (y: A % of the kid's ceiling, B bits), from the kids' own IG (--ref kids) or the adult models and adult-gaze
## ceiling (--ref adults); colored by age at session (whole years; gray = DOB missing), dot area = segments.
## Data from shared_vs_adult_similarity_by_kid.py.
##
## Output: figures/information_gain/<kids-kidref|kids-adultref>/shared_vs_adult_similarity_by_kid_<set>_<variant|kids_adultref>.png
## Usage:  Rscript scripts/analysis/information_gain/plot_shared_vs_adult_similarity_by_kid.R [--set slow_chopped --ref kids|adults]

suppressPackageStartupMessages({
  library(dplyr)
  library(readr)
  library(ggplot2)
  library(patchwork)
  library(here)
})

a <- commandArgs(trailingOnly = TRUE)
SET <- if ("--set" %in% a) a[match("--set", a) + 1] else "slow_chopped"
VARIANT <- if ("--variant" %in% a) a[match("--variant", a) + 1] else "knots_floor"
REF <- if ("--ref" %in% a) a[match("--ref", a) + 1] else "kids"
TAG <- if (REF == "kids") VARIANT else "kids_adultref"
OUT <- here("figures", "information_gain", if (REF == "kids") "kids-kidref" else "kids-adultref",
            sprintf("shared_vs_adult_similarity_by_kid_%s_%s.png", SET, TAG))
REF_TEXT <- if (REF == "kids") "kids' own floor, ceiling and fitted curves" else
  "adult floor and fitted curves; ceiling = the adult group's gaze (kids_adult_reference.py)"
INK <- "#0b0b0b"; INK2 <- "#52514e"
AGE_COLORS <- c(`5` = "#fdc77a", `6` = "#f08a3c", `7` = "#c4423c", `8` = "#6e1f4f", unknown = "#b5b3ae")  # light = young

d <- read_csv(here("data", "results", "information_gain", "kids", sprintf("shared_vs_adult_similarity_by_kid_%s_%s.csv", SET, TAG)),
              show_col_types = FALSE) |>
  mutate(age = factor(ifelse(is.na(age_years), "unknown", floor(age_years)), names(AGE_COLORS)), shared_bits = shared, shared = 100 * shared_prop)
n_age <- d |> count(age, .drop = FALSE)

panel <- function(y, ylab, title, fmt) {
  rho <- cor(d$adult_r, d[[y]], method = "spearman")
  ggplot(d, aes(adult_r, .data[[y]])) +
    geom_point(aes(fill = age, size = n_segments_ig), shape = 21, color = INK, stroke = 0.4) +
    geom_text(aes(label = participant), size = 2.6, color = INK2, vjust = -1.3) +
    scale_fill_manual(values = AGE_COLORS, labels = sprintf("%s (n = %d)", n_age$age, n_age$n), drop = FALSE,
                      name = "age at session (years)") +
    scale_size_area(max_size = 6, name = "segments") +
    scale_y_continuous(labels = fmt) +
    labs(title = title, subtitle = sprintf("Spearman rho = %.2f, %d kids", rho, nrow(d)),
         x = "kid-to-adult similarity\n(mean r between the kid's map and the adult group map)", y = ylab) +
    theme_classic(base_size = 13) +
    theme(axis.text = element_text(color = INK2), axis.title = element_text(color = INK2),
          plot.title = element_text(size = 14, face = "bold"), plot.subtitle = element_text(color = INK2),
          legend.title = element_text(size = 11, color = INK2), legend.text = element_text(size = 11, color = INK)) +
    guides(fill = guide_legend(override.aes = list(size = 4), order = 1))
}
pA <- panel("shared", "shared (% of the kid's ceiling)", "A. Shared, % of ceiling", function(x) paste0(x, "%"))
pB <- panel("shared_bits", "shared (bits)", "B. Shared, bits", function(x) x)
p <- (pA | pB) + plot_layout(guides = "collect") +
  plot_annotation(
    title = sprintf("Shared IG vs. kid-to-adult similarity, per kid (%s reference)", REF),
    caption = paste0("IG: ", REF_TEXT, " (", SET, "); per kid, mean IG of each model and mean ceiling over their segments, ",
                     "then partitioned.\nSimilarity: calc_kid_adult_similarity.py, its own exclusions. ",
                     "Age at session from DOB (month-only DOBs: 15th)."),
    theme = theme(plot.title = element_text(size = 15, face = "bold"), plot.caption = element_text(color = INK2, size = 9.5, hjust = 0)))
ggsave(OUT, p, width = 16, height = 7.5, dpi = 200, bg = "white")
cat("Saved", OUT, "\n")
