# Archived: meaning–saliency correlation and gaze feature rank

Archived 2026-12-04. Both import `load_features.point_smoothing_matrix`, removed when IG features became tile-center
values of smooth maps (2026-12-03), so they no longer run. Nothing else in the pipeline uses them.

- `calc_meaning_saliency_correlation.py` + `plot_meaning_saliency_correlation.R` — per-frame/segment spatial r between the meaning and saliency maps
- `calc_gaze_feature_rank.py` + `plot_gaze_feature_rank.R` — where group gaze sits in semantics/salience rank per segment

Their outputs in `data/results/feature_correlation/` (`meaning_saliency_by_frame*`, `meaning_saliency_by_segment*`,
`gaze_feature_rank_*`) predate the 2026-12-03 feature maps and the 2026-12-04 participant rule. Kept for the record; not maintained.
