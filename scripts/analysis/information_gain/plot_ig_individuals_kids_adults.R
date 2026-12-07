## plot_ig_individuals_kids_adults.R
## Adults vs kids, all blocks combined, one dot per participant: (A) each model's information gain explained and (B) the
## shared and unique components of the all-three model. Each dot = the participant's mean IG / the group's ceiling, so
## the dots average to the group value (black line). --ref adults = kids scored against the adult map (kids_adult_reference.py).
## Data from plot_data.py (plotdata_participants_<tag>.csv).
##
## Output: figures/information_gain/kids_vs_adults/ig_individuals_kids_adults_<set>_<variant>[_adultref].png
## Usage:  Rscript scripts/analysis/information_gain/plot_ig_individuals_kids_adults.R [--set cuts --variant knots_floor --ref adults]

suppressPackageStartupMessages({
  library(dplyr)
  library(readr)
  library(ggplot2)
  library(patchwork)
  library(here)
})

a <- commandArgs(trailingOnly = TRUE)
SET <- if ("--set" %in% a) a[match("--set", a) + 1] else "cuts"
VARIANT <- if ("--variant" %in% a) a[match("--variant", a) + 1] else "knots_floor"
REF <- if ("--ref" %in% a) a[match("--ref", a) + 1] else "kids"
RTAG <- if (REF == "adults") "_adultref" else ""
OUT_DIR <- here("figures", "information_gain", "kids_vs_adults")
COLORS <- c(saliency = "#1e4c7c", motion = "#357a76", meaning = "#f09937", shared = "#8a8984", all = "#52514e")  # slide colors
INK <- "#0b0b0b"; INK2 <- "#52514e"
ALPHA <- c(adults = 0.75, kids = 0.35)
DX <- 0.19

res <- here("data", "results", "information_gain")
path_of <- function(g) {
  if (g == "adults") return(file.path(res, sprintf("plotdata_participants_%s_%s.csv", SET, VARIANT)))
  if (REF == "adults") file.path(res, sprintf("plotdata_participants_%s_kids_adultref.csv", SET))
  else file.path(res, "kids", sprintf("plotdata_participants_%s_%s.csv", SET, VARIANT))
}
d <- bind_rows(lapply(c("adults", "kids"), function(g) read_csv(path_of(g), show_col_types = FALSE) |> mutate(who = g))) |>
  mutate(prop = 100 * prop, who = factor(who, c("adults", "kids")), off = if_else(who == "adults", -DX, DX))
n <- d |> distinct(who, participant) |> count(who)

theme_ig <- theme_classic(base_size = 13) +
  theme(axis.text = element_text(color = INK2), axis.text.x = element_text(color = INK, size = 12),
        axis.title = element_text(color = INK2), plot.title = element_text(size = 14, face = "bold"),
        legend.position = "top", legend.justification = "left", legend.text = element_text(size = 12, color = INK))
pct <- function(x) paste0(x, "%")
YLIM <- c(min(0, 5 * floor(min(d$prop) / 5)), 5 * ceiling(max(d$prop) / 5))

dots <- function(items, title, ylab = NULL) {
  dd <- d |> inner_join(items, by = "quantity")
  mu <- dd |> group_by(i, label, key, who, off) |> summarise(m = mean(prop), .groups = "drop")
  set.seed(0)
  ggplot(dd, aes(i + off, prop)) +
    geom_hline(yintercept = 0, color = INK2, linewidth = 0.3) +
    geom_jitter(aes(color = key, alpha = who), width = 0.07, height = 0, size = 1.8, stroke = 0) +
    geom_segment(data = mu, aes(x = i + off - 0.13, xend = i + off + 0.13, y = m, yend = m), linewidth = 0.9, color = INK) +
    geom_text(data = mu, aes(x = i + off, y = YLIM[2], label = sprintf("%.1f", m)), vjust = 1, size = 3.4, color = INK) +
    scale_color_manual(values = COLORS, guide = "none") +
    scale_alpha_manual(values = ALPHA, name = NULL, guide = guide_legend(override.aes = list(color = INK2, size = 3))) +
    scale_x_continuous(breaks = items$i, labels = items$label, expand = expansion(add = 0.4)) +
    scale_y_continuous(limits = YLIM, labels = pct) +
    labs(title = title, x = NULL, y = ylab) + theme_ig
}
pA <- dots(tibble(quantity = c("prop_S", "prop_M", "prop_X", "prop_SMX"), label = c("salience", "motion", "semantics", "all\nthree"),
                  key = c("saliency", "motion", "meaning", "all"), i = 1:4),
           "A. Each model", "information gain explained (% of group ceiling)")
pB <- dots(tibble(quantity = c("shared", "unique_saliency", "unique_motion", "unique_meaning"),
                  label = c("shared", "unique\nsalience", "unique\nmotion", "unique\nsemantics"),
                  key = c("shared", "saliency", "motion", "meaning"), i = 1:4),
           "B. Components of the all three model")

PIPE <- if (REF == "adults") "adults on their own pipeline; kids scored against the adult map (kid floor, adult curves refit on the kid floor, ceiling = adult mean gaze)" else "each group scored on its own pipeline (own floor, curves and ceiling)"
p <- pA + pB + plot_layout(guides = "collect") & theme(legend.position = "top", legend.justification = "left")
p <- p + plot_annotation(caption = sprintf(paste0(
  "Left = adults (%d), right = kids (%d); %s,\nall blocks combined. Dot = one participant's mean information gain / the group's average ceiling; ",
  "line and number = group mean (= the bar value in the waterfall). Unchopped segments."), n$n[n$who == "adults"], n$n[n$who == "kids"], PIPE),
  theme = theme(plot.caption = element_text(color = INK2, size = 10, hjust = 0)))
dir.create(OUT_DIR, recursive = TRUE, showWarnings = FALSE)
out <- file.path(OUT_DIR, sprintf("ig_individuals_kids_adults_%s_%s%s.png", SET, VARIANT, RTAG))
ggsave(out, p, width = 13, height = 5.8, dpi = 200, bg = "white")
cat("Saved", out, "\n")
