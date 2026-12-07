## plot_ig_ci_waterfall.R
## Alternative to the violin "overall" figure: (A) each model's information gain explained (% of ceiling) with
## bootstrap 95% CIs (default: resampling segments); (B) waterfall from 0 through shared and each unique component to the all-three model.
## Data from bootstrap_ci.py.
##
## Output: figures/information_gain/<adults|kids>/ig_ci_waterfall_<set>_<variant>[_faceclips].png
## Usage:  Rscript scripts/analysis/information_gain/plot_ig_ci_waterfall.R [--set cuts --variant knots_floor --unit segment|participant|clip --q 0.4|0.5 --subset faceclips --group kids --exclude all3neg --dots --ref adults]
## --ref adults (with --group kids): kids scored against the adult map (kids_adult_reference.py; bootstrap_ci.py IG_GROUP=adults --variant kids_adultref).
## --dots (with --unit participant): one dot per participant instead of whiskers (bootstrap_ci.py ..._participants.csv).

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
UNIT <- if ("--unit" %in% a) a[match("--unit", a) + 1] else "segment"
Q <- if ("--q" %in% a) as.numeric(a[match("--q", a) + 1]) else 0.4  # quadrant split quantile
QTAG <- if (Q == 0.4) "" else sprintf("_q%d", round(100 * Q))
SUBSET <- if ("--subset" %in% a) a[match("--subset", a) + 1] else "all"
STAG <- if (SUBSET == "all") "" else paste0("_", SUBSET)  # bootstrap_ci.py --subset
FEATS <- if (SUBSET == "all") "SMX" else "SMXF"
ALL_LABEL <- if (FEATS == "SMX") "all three" else "all four"
SEGTXT <- if (SET == "cuts") "Unchopped segments" else "Slow clips chopped into ~3 s segments"
XTAG <- if ("--exclude" %in% a) paste0("_excl_", a[match("--exclude", a) + 1]) else ""  # bootstrap_ci.py --exclude
GROUP <- if ("--group" %in% a) a[match("--group", a) + 1] else "adults"  # kids: the kids-only pipeline (IG_GROUP=kids)
ADULTREF <- GROUP == "kids" && "--ref" %in% a && a[match("--ref", a) + 1] == "adults"
if (ADULTREF) VARIANT <- "kids_adultref"
DATA_DIR <- here("data", "results", "information_gain", if (GROUP == "adults" || ADULTREF) "" else GROUP)
OUT_DIR <- here("figures", "information_gain", GROUP)
dir.create(OUT_DIR, recursive = TRUE, showWarnings = FALSE)
COLORS <- c(saliency = "#1e4c7c", motion = "#357a76", meaning = "#f09937", face = "#b5459b", shared = "#8a8984", all = "white")  # slide colors (face as in plot_information_gain.R); all = outlined
INK <- "#0b0b0b"; INK2 <- "#52514e"
FACE_CLIPS <- c("frank_complex", "frank_play", "pixar_birds", "sesameindia_1", "sesameindia_2", "sesameus_1", "sesameus_2", "slow_people")  # config.FACE_CLIPS

b <- read_csv(file.path(DATA_DIR, sprintf("bootstrap_%s_%s%s%s%s.csv", SET, VARIANT, STAG, XTAG, if (UNIT == "participant") "" else paste0("_", UNIT))), show_col_types = FALSE) |>
  mutate(across(c(estimate, lo, hi), ~ 100 * .x))
DOTS <- "--dots" %in% a && UNIT == "participant"
pp <- if (DOTS) read_csv(file.path(DATA_DIR, sprintf("bootstrap_%s_%s%s%s_participants.csv", SET, VARIANT, STAG, XTAG)), show_col_types = FALSE) |>
  mutate(value = 100 * value) else NULL
get <- function(q) filter(b, quantity == q)
YMAX <- max(35, 5 * ceiling((max(if (DOTS) pp$value else b$hi[startsWith(b$quantity, "prop_")]) + 4) / 5))  # room for the top whisker + label
counts <- read_csv(file.path(DATA_DIR, sprintf("plotdata_groups_%s_%s%s.csv", SET, VARIANT, STAG)),
                   show_col_types = FALSE)
N_ADULTS <- counts$n_participants[counts$facet_type == "overall"][1]
WHICH <- paste0(if (ADULTREF) "\nKids scored against the adult map: kid floor, adult curves refit on the kid floor, ceiling = adult mean gaze." else "", c(all = "", faceclips = sprintf(" Face clips only (%d).", length(FACE_CLIPS)), allclips4 = " All 12 clips (face = 0 in the 4 no-face clips).")[[SUBSET]])

theme_ig <- theme_classic(base_size = 13) +
  theme(axis.text = element_text(color = INK2), axis.text.x = element_text(color = INK, size = 12),
        axis.title = element_text(color = INK2), plot.title = element_text(size = 14, face = "bold"),
        legend.position = "none")

## ---- A: single models + all three ---------------------------------------------------------------------
models <- tibble(quantity = c("prop_S", "prop_M", "prop_X", "prop_F", paste0("prop_", FEATS)),
                 label = c("salience", "motion", "semantics", "face", ALL_LABEL),
                 key = c("saliency", "motion", "meaning", "face", "all")) |>
  filter(quantity %in% b$quantity) |>
  left_join(b, by = "quantity") |> mutate(label = factor(label, label))
pA <- ggplot(models, aes(label, estimate, fill = key)) +
  geom_col(aes(color = key == "all"), width = 0.6, linewidth = 0.7) +
  scale_color_manual(values = c(`TRUE` = INK, `FALSE` = NA), guide = "none") +
  {if (DOTS) geom_jitter(data = inner_join(pp, select(models, quantity, label), by = "quantity"), aes(label, value), inherit.aes = FALSE,
                         width = 0.12, height = 0, size = 1.6, color = INK2, alpha = 0.6, stroke = 0)
   else geom_errorbar(aes(ymin = lo, ymax = hi), width = 0.18, linewidth = 0.6, color = INK)} +
  geom_text(aes(y = if (DOTS) YMAX else hi, label = sprintf("%.1f%%", estimate)), vjust = if (DOTS) 1.2 else -0.7, size = 4.2, color = INK) +
  scale_fill_manual(values = COLORS) +
  scale_y_continuous(limits = c(0, YMAX), expand = c(0, 0), labels = function(x) paste0(x, "%")) +
  labs(title = "A. Each model", x = NULL, y = "information gain explained (% of ceiling)") +
  theme_ig

## ---- B: waterfall 0 -> shared -> uniques -> all features --------------------------------------------------
waterfall <- function(bb, title, ymax = YMAX, ylab = NULL, ymin = NULL) {
  total <- filter(bb, quantity == paste0("prop_", FEATS))
  steps <- tibble(quantity = c("shared", "unique_saliency", "unique_motion", "unique_meaning", "unique_face"),
                  label = c("shared", "+ unique\nsalience", "+ unique\nmotion", "+ unique\nsemantics", "+ unique\nface"),
                  key = c("shared", "saliency", "motion", "meaning", "face")) |>
    inner_join(bb, by = "quantity") |>
    mutate(end = cumsum(estimate), start = lag(end, default = 0), i = row_number())
  wf <- bind_rows(steps, tibble(label = paste0("= ", sub(" ", "\n", ALL_LABEL)), key = "all", start = 0, end = total$estimate,
                                estimate = total$estimate, lo = total$lo, hi = total$hi, i = nrow(steps) + 1)) |>
    mutate(label = factor(label, label), ci_lo = start + lo, ci_hi = start + hi,
           ci_lo = if_else(key == "all", lo, ci_lo), ci_hi = if_else(key == "all", hi, ci_hi),
           txt = if_else(key %in% c("shared", "all"), sprintf("%.1f%%", estimate), sprintf("%+.1f%%", estimate)))
  dots <- if (DOTS) inner_join(pp, select(wf, quantity, i, start, key) |> mutate(quantity = if_else(key == "all", paste0("prop_", FEATS), quantity)),
                               by = "quantity") |>
    mutate(y = if_else(key %in% c("shared", "all"), value, start + value)) else NULL
  ggplot(wf) +
    geom_hline(yintercept = 0, color = INK, linewidth = 0.4) +
    geom_segment(data = filter(wf, i < max(i)), aes(x = i + 0.3, xend = i + 0.7, y = end, yend = end),
                 color = INK2, linewidth = 0.4, linetype = "dotted") +
    geom_rect(aes(xmin = i - 0.3, xmax = i + 0.3, ymin = start, ymax = end, fill = key, color = key == "all"), linewidth = 0.7) +
    scale_color_manual(values = c(`TRUE` = INK, `FALSE` = NA), guide = "none") +
    {if (DOTS) geom_jitter(data = dots, aes(i, y), width = 0.1, height = 0, size = 1.6, color = INK2, alpha = 0.6, stroke = 0)
     else geom_errorbar(aes(x = i, ymin = ci_lo, ymax = ci_hi), width = 0.14, linewidth = 0.6, color = INK)} +
    geom_text(aes(x = i, y = if (DOTS) ymax else pmax(start, end, ci_hi), label = txt), vjust = if (DOTS) 1.2 else -0.7, size = 4.2, color = INK) +
    scale_fill_manual(values = COLORS) +
    scale_x_continuous(breaks = wf$i, labels = levels(wf$label), expand = expansion(add = 0.4)) +
    scale_y_continuous(expand = c(0, 0), labels = function(x) paste0(x, "%")) +
    coord_cartesian(ylim = c(if (!is.null(ymin)) ymin else if (DOTS) min(0, dots$y) else min(0, wf$ci_lo), ymax)) +
    labs(title = title, x = NULL, y = ylab) +
    theme_ig
}
pB <- waterfall(b, sprintf("B. How the %s model breaks down", ALL_LABEL))

p <- pA + pB + plot_layout(widths = c(if (FEATS == "SMX") 1 else 1.2, 1.3)) +
  plot_annotation(caption = sprintf("Bars = group value (participants weighted equally); %s. %s, %d %s.%s%s", if (DOTS) "dots = participants (each one's mean information gain / the group's ceiling)" else sprintf("whiskers = 95%% CI, bootstrap over %ss (2,000 draws)", UNIT), SEGTXT, N_ADULTS, GROUP, WHICH,
                                    if (XTAG == "") "" else sprintf("\nExcluding the %d segments where salience, motion and semantics IG are all negative (%d segments left).",
                                                                    counts$n_segments[counts$facet_type == "overall"][1] - b$n_segments[1], b$n_segments[1])),
                  theme = theme(plot.caption = element_text(color = INK2, size = 10, hjust = 0)))
out <- file.path(OUT_DIR, sprintf("ig_ci_waterfall_%s_%s%s%s%s.png", SET, VARIANT, STAG, XTAG, if (UNIT == "segment") "" else paste0("_", UNIT)))
ggsave(out, p, width = if (FEATS == "SMX") 12 else 14, height = 5.2, dpi = 200, bg = "white")
cat("Saved", out, "\n")

## ---- Waterfall per block / per quadrant, 2 x 2 (bootstrap_ci.py --by block|quadrant) -----------------------
GROUPINGS <- list(block = c("frank", "pixar", "sesame", "slow"),
                  quadrant = c("selective", "scattered", "concentrated", "coordinated"),  # quadrant layout as the schematic
                  face = c("face", "no_face"))
TITLES <- c(face = "Face clips", no_face = "No-face clips")
for (by in names(GROUPINGS)) {
  path <- file.path(DATA_DIR, sprintf("bootstrap_%s_%s%s%s_by_%s%s.csv", SET, VARIANT, STAG,
                                                             if (UNIT == "participant") "" else paste0("_", UNIT), by, if (by == "quadrant") QTAG else ""))
  if (!file.exists(path)) next
  bb <- read_csv(path, show_col_types = FALSE) |> mutate(across(c(estimate, lo, hi), ~ 100 * .x))
  n_seg <- if ("n_segments" %in% names(bb)) distinct(bb, facet = group, n_segments) else counts |> filter(facet_type == by)
  ymax <- 5 * ceiling((max(bb$hi[bb$quantity == paste0("prop_", FEATS)], bb$estimate[bb$quantity == "shared"] + 12) + 4) / 5)
  ymin <- min(0, 5 * floor(min(bb$lo[bb$quantity == "shared"]) / 5))
  levs <- GROUPINGS[[by]]
  panels <- lapply(levs, function(g)
    waterfall(filter(bb, group == g), sprintf("%s (%d segments)", if (g %in% names(TITLES)) TITLES[[g]] else tools::toTitleCase(g), n_seg$n_segments[n_seg$facet == g]),
              ymax, if (g %in% levs[c(1, 3)]) "information gain explained (% of ceiling)" else NULL, ymin))
  cap <- sprintf("%% of ceiling = group's average information gain / group's average ceiling (ceiling measured per segment).\nWhiskers = 95%% CI, bootstrap over %ss within the group (2,000 draws). %s, %d %s.%s", UNIT, SEGTXT, N_ADULTS, GROUP, WHICH)
  if (by == "quadrant") cap <- paste0(cap, if (Q == 0.5) "\nQuadrants: pooled median (50/50) split on within/between distance; every segment with a within/between value classified."
                                       else sprintf("\nQuadrants: pooled %.0f/%.0f split on within/between distance; middle-band segments unclassified and left out.", 100 * Q, 100 * (1 - Q)))
  p4 <- wrap_plots(panels, ncol = 2) +
    plot_annotation(caption = cap, theme = theme(plot.caption = element_text(color = INK2, size = 10, hjust = 0)))
  out4 <- file.path(OUT_DIR, sprintf("ig_waterfall_by_%s_%s_%s%s%s%s.png", by, SET, VARIANT, STAG, if (UNIT == "segment") "" else paste0("_", UNIT),
                                     if (by == "quadrant") QTAG else ""))
  if (by == "face") p4 <- p4 + plot_annotation(caption = paste0(cap, sprintf("\nFace clips: %s. Same %s-feature (%s) models in both.", paste(FACE_CLIPS, collapse = ", "), if (FEATS == "SMX") "three" else "four", FEATS)))
  ggsave(out4, p4, width = 13, height = if (length(levs) == 2) 5.6 else 10, dpi = 200, bg = "white")
  cat("Saved", out4, "\n")
}
