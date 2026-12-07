## plot_ig_by_age_kids.R
## One dot per kid: age at session vs each single-feature model's (or, --parts unique, each unique part of the all-three model's)
## information gain explained (kid's mean IG / kid's mean
## ceiling, kids' own pipeline); dot area = segments. Spearman rho per panel. Data from shared_vs_adult_similarity_by_kid.py.
##
## Output: figures/information_gain/kids/ig_by_age_<set>_<variant>[_unique].png
## Usage:  Rscript scripts/analysis/information_gain/plot_ig_by_age_kids.R [--set cuts --variant knots_floor --parts unique]

suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(readr)
  library(ggplot2)
  library(here)
})

a <- commandArgs(trailingOnly = TRUE)
SET <- if ("--set" %in% a) a[match("--set", a) + 1] else "cuts"
VARIANT <- if ("--variant" %in% a) a[match("--variant", a) + 1] else "knots_floor"
UNIQUE <- "--parts" %in% a && a[match("--parts", a) + 1] == "unique"
COLORS <- c(salience = "#1e4c7c", motion = "#357a76", semantics = "#f09937")  # slide colors
COLORS <- if (UNIQUE) c(shared = "#8a8984", COLORS) else c(COLORS, `all three` = "#52514e")
INK <- "#0b0b0b"; INK2 <- "#52514e"

d <- read_csv(here("data", "results", "information_gain", "kids", sprintf("shared_vs_adult_similarity_by_kid_%s_%s.csv", SET, VARIANT)),
              show_col_types = FALSE) |>
  filter(!is.na(age_years)) |>
  transmute(participant, age_years, n_segments_ig,
            salience = if (UNIQUE) unique_saliency / ig_ceiling else ig_S / ig_ceiling,
            motion = if (UNIQUE) unique_motion / ig_ceiling else ig_M / ig_ceiling,
            semantics = if (UNIQUE) unique_meaning / ig_ceiling else ig_X / ig_ceiling,
            shared = shared / ig_ceiling, `all three` = ig_SMX / ig_ceiling) |>
  pivot_longer(all_of(names(COLORS)), names_to = "model", values_to = "prop") |>
  mutate(model = factor(model, names(COLORS)), prop = 100 * prop)
st <- d |> group_by(model) |>
  summarise(rho = cor(age_years, prop, method = "spearman"),
            p = suppressWarnings(cor.test(age_years, prop, method = "spearman", exact = FALSE)$p.value), .groups = "drop") |>
  mutate(label = sprintf("rho = %.2f, p = %.2f", rho, p))

p <- ggplot(d, aes(age_years, prop)) +
  geom_smooth(aes(color = model), method = "lm", formula = y ~ x, se = FALSE, linewidth = 0.6, linetype = "dashed") +
  geom_point(aes(fill = model, size = n_segments_ig), shape = 21, color = "white", stroke = 0.3, alpha = 0.9) +
  geom_text(data = st, aes(x = -Inf, y = Inf, label = label), hjust = -0.08, vjust = 1.5, size = 3.8, color = INK) +
  geom_hline(yintercept = 0, color = INK2, linewidth = 0.3) +
  facet_wrap(~model, nrow = 1, labeller = as_labeller(function(x) if (UNIQUE) ifelse(x == "shared", x, paste("unique", x)) else x)) +
  scale_fill_manual(values = COLORS, guide = "none") + scale_color_manual(values = COLORS, guide = "none") +
  scale_size_area(max_size = 4, name = "segments", guide = guide_legend(override.aes = list(fill = "#8a8984"))) +
  scale_y_continuous(labels = function(x) paste0(x, "%")) +
  labs(x = "age at session (years)", y = "information gain explained (% of the kid's ceiling)",
       caption = sprintf(paste0("Dot = one kid (n = %d). %s / kid's mean ceiling.\nKids' own pipeline ",
                                "(kid floor, kid curves, ceiling = other kids); %s segments. Kids saw different clip sets, so part of the spread\n",
                                "is which clips they saw. Dashed = least-squares line, for reference."), n_distinct(d$participant),
         if (UNIQUE) "y = shared or unique part of the all-three model (partition of the kid's mean IGs, as partition.py)" else "y = kid's mean IG for each model", SET)) +
  theme_classic(base_size = 13) +
  theme(axis.text = element_text(color = INK2), axis.title = element_text(color = INK2), legend.position = "top",
        legend.justification = "left", strip.background = element_blank(), strip.text = element_text(size = 13, face = "bold"),
        plot.caption = element_text(color = INK2, size = 9.5, hjust = 0))
out <- here("figures", "information_gain", "kids", sprintf("ig_by_age_%s_%s%s.png", SET, VARIANT, if (UNIQUE) "_unique" else ""))
dir.create(dirname(out), recursive = TRUE, showWarnings = FALSE)
ggsave(out, p, width = 15, height = 5, dpi = 200, bg = "white")
cat("Saved", out, "\n")
