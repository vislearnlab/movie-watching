## plot_group_block_calibration.R
## Calibration accuracy (deg, analyzed eyes, the group's best N targets as in I2MC) of every participant in a group, one
## panel per block, with the 2 deg inclusion line. Bars above YMAX are cut off and labeled with their value; blocks with
## no validation data are marked; a white number = fewer targets recorded than the group's N.
##
## Input:  data/results/qc/<PID>_block_qc.csv (participant_block_qc.py)
## Output: figures/QC/<group>_block_calibration.png
## Usage:  Rscript scripts/preprocessing/qc/plot_group_block_calibration.R [kids]

suppressPackageStartupMessages({
  library(dplyr)
  library(readr)
  library(ggplot2)
  library(here)
})

GROUP <- if (length(commandArgs(trailingOnly = TRUE))) commandArgs(trailingOnly = TRUE)[1] else "kids"
N_TARGETS <- c(adults = 5, kids = 4, infants = 3)[[GROUP]]  # CALIBRATION_TARGETS in i2mc_fixations.py
OUT <- here("figures", "QC", sprintf("%s_block_calibration.png", GROUP))
YMAX <- 6
INK <- "#0b0b0b"; INK2 <- "#52514e"
source(here("scripts", "analysis", "block_colors.R"))  # BLOCK_COLORS

files <- list.files(here("data", "results", "qc"), "_block_qc\\.csv$", full.names = TRUE)
d <- bind_rows(lapply(files, read_csv, show_col_types = FALSE, col_types = cols(pid = "c"))) |>
  filter(group == GROUP) |>
  mutate(num = as.integer(sub("\\D+", "", pid)), status = ifelse(is.na(deg_analyzed), "no data", ifelse(included, "kept", "excluded")),
         y = pmin(deg_analyzed, YMAX), block_id = factor(block_id, names(BLOCK_COLORS)))
d$pid <- factor(d$pid, unique(d$pid[order(d$num)]))
n <- d |> group_by(block_id) |> summarise(lab = sprintf("%s: %d of %d kept", block_id[1], sum(included), n()))

p <- ggplot(d, aes(pid, y)) +
  geom_col(aes(fill = block_id, alpha = status), width = 0.75) +
  geom_text(data = filter(d, n_points > 0, n_points < N_TARGETS), aes(y = y, label = n_points), vjust = 1.4, size = 2.6, color = "white", fontface = "bold") +
  geom_hline(yintercept = 2, linetype = "dashed", color = INK, linewidth = 0.4) +
  geom_text(data = filter(d, deg_analyzed > YMAX), aes(label = sprintf("%.0f", deg_analyzed)), vjust = -0.3, size = 2.8, color = INK) +
  geom_text(data = filter(d, status == "no data"), aes(y = 0, label = "no data"), angle = 90, hjust = -0.1, size = 2.6, color = INK2) +
  facet_wrap(~block_id, ncol = 2, labeller = as_labeller(setNames(n$lab, n$block_id))) +
  scale_fill_manual(values = BLOCK_COLORS, guide = "none") +
  scale_alpha_manual(values = c(kept = 1, excluded = 0.3, `no data` = 0), name = NULL, breaks = c("kept", "excluded"),
                     labels = c(kept = "kept (<= 2 deg)", excluded = "excluded (> 2 deg)")) +
  scale_y_continuous(limits = c(0, YMAX + 0.6), breaks = 0:YMAX, expand = c(0, 0)) +
  labs(title = sprintf("Calibration accuracy by block (%s): %s", GROUP, if (N_TARGETS == 5) "all 5 targets" else sprintf("best %d of 5 targets", N_TARGETS)),
       x = NULL, y = "validation error (deg, analyzed eyes)",
       caption = paste0(sprintf("Dashed line: 2 deg inclusion threshold. Bars above %d deg are cut off; number above = actual error.", YMAX),
                        sprintf("\nWhite number in a bar = only that many targets were recorded (fewer than %d), so all were averaged.", N_TARGETS))) +
  theme_classic(base_size = 12) +
  theme(axis.text.x = element_text(angle = 90, vjust = 0.5, hjust = 1, size = 9, color = INK), axis.text.y = element_text(color = INK2),
        axis.title = element_text(color = INK2), strip.background = element_blank(), strip.text = element_text(size = 12, face = "bold"),
        plot.title = element_text(size = 14, face = "bold"), legend.position = "top", legend.justification = "left",
        plot.caption = element_text(color = INK2, hjust = 0)) +
  guides(alpha = guide_legend(override.aes = list(fill = INK2, alpha = c(1, 0.3))))
ggsave(OUT, p, width = 12, height = 8, dpi = 200, bg = "white")
cat("Saved", OUT, "\n")
