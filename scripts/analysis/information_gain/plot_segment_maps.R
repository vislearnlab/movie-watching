## plot_segment_maps.R
## Rows = segments, columns = raw salience, motion and semantics maps, kids' gaze and adults' gaze, as 240 px tile
## circles over the segment's mid frame (each map scaled to its own max), kids scored against the adult map. Row labels give
## unique semantics, unique salience and kid-to-adult similarity. Data from pixar_unique_semantics_maps.py.
##
## Output: figures/checks/segment_maps_<clip>_kids_adultref.png
## Usage:  Rscript scripts/analysis/information_gain/plot_segment_maps.R [--clip pixar_birds]

suppressPackageStartupMessages({
  library(dplyr)
  library(readr)
  library(ggplot2)
  library(png)
  library(here)
})

# annotation_custom limited to one facet panel
annotation_custom2 <- function(grob, xmin, xmax, ymin, ymax, data) {
  layer(data = data, stat = StatIdentity, position = PositionIdentity, geom = ggplot2:::GeomCustomAnn, inherit.aes = FALSE,
        params = list(grob = grob, xmin = xmin, xmax = xmax, ymin = ymin, ymax = ymax))
}

a <- commandArgs(trailingOnly = TRUE)
CLIP <- if ("--clip" %in% a) a[match("--clip", a) + 1] else "pixar_birds"
INK <- "#0b0b0b"; INK2 <- "#52514e"
COLS <- c(saliency = "salience map", motion = "motion map", meaning = "semantics map", kids = "kids' gaze", adults = "adults' gaze")
FILL <- c(saliency = "#1e4c7c", motion = "#357a76", meaning = "#f09937", kids = "#d6336c", adults = "#d6336c")  # slide feature colors

DATA <- here("data", "results", "information_gain", "kids")
m <- read_csv(file.path(DATA, sprintf("segment_maps_%s_kids_adultref.csv", CLIP)), show_col_types = FALSE)
seg <- read_csv(file.path(DATA, "shared_vs_kid_adult_similarity_segments_cuts_kids_adultref.csv"), show_col_types = FALSE) |>
  filter(video == CLIP)
segs <- unique(m$seg_idx)
lab <- seg |> filter(seg_idx %in% segs) |>
  mutate(row = sprintf("seg %d\nunique sem %+.0f%%\nunique sal %+.0f%%\nadult r %.2f", seg_idx, 100 * unique_meaning_prop,
                       100 * unique_saliency_prop, adult_r))
m <- m |> group_by(seg_idx, map) |> mutate(v = (value - min(value)) / (max(value) - min(value))) |> ungroup() |>
  left_join(lab |> select(seg_idx, row), by = "seg_idx") |>
  mutate(row = factor(row, lab$row[match(segs, lab$seg_idx)]), col = factor(COLS[map], COLS))
th <- seq(0, 2 * pi, length.out = 33)[-33]
circ <- m |> mutate(id = interaction(seg_idx, map, tile)) |>
  tidyr::crossing(t = th) |> mutate(px = x + 120 * cos(t), py = -(y + 120 * sin(t)))  # tile = 240 px circle

frames <- lapply(segs, function(s) readPNG(here("figures", "checks", "frames", sprintf("%s_seg%d.png", CLIP, s))))
bg <- lapply(seq_along(segs), function(i) annotation_custom2(grid::rasterGrob(frames[[i]]), 0, 1920, -1080, 0,
                                                              data = expand.grid(row = levels(m$row)[i], col = levels(m$col))))
p <- ggplot(m) + bg +
  geom_polygon(data = circ, aes(px, py, group = id, fill = map, alpha = 0.85 * v^1.5), color = NA) +
  scale_fill_manual(values = FILL, guide = "none") + scale_alpha_identity() +
  facet_grid(row ~ col, switch = "y") +
  coord_fixed(xlim = c(0, 1920), ylim = c(-1080, 0), expand = FALSE) +
  labs(title = sprintf("%s: where each map puts its weight", CLIP),
       caption = paste0("Kids scored against the adult map (kid floor, adult curves refit on the kid floor). Each panel: one map's 120 tiles as ",
                        "240 px circles over the segment's mid frame;\nopacity = (value - min) / (max - min) within that map. Feature maps = the segment's tile values fed to the models.",
                        " Rows: top 3 Pixar segments by unique semantics,\nthen 2 at the bottom; % = of the segment's ceiling; ",
                        "adult r = kids' mean correlation with the adult mean map.")) +
  theme_void(base_size = 12) +
  theme(strip.text.x = element_text(face = "bold", size = 12, margin = margin(b = 4)),
        strip.text.y.left = element_text(size = 10, angle = 0, hjust = 1, color = INK, lineheight = 1.05),
        panel.spacing = unit(4, "pt"), plot.title = element_text(face = "bold", size = 14, color = INK, margin = margin(b = 6)),
        plot.caption = element_text(color = INK2, size = 9.5, hjust = 0), plot.margin = margin(8, 8, 8, 8))


out <- here("figures", "checks", sprintf("segment_maps_%s_kids_adultref.png", CLIP))
ggsave(out, p, width = 16, height = 1.9 * length(segs) + 1.3, dpi = 170, bg = "white")
cat("Saved", out, "\n")
