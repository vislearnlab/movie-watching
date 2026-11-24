"""
Per-frame spatial correlation between the meaning and saliency maps (Pearson r across the 120 tiles), at every
DeepMeaning frame (6 fps), paired with the nearest saliency frame. Both maps are smoothed and sampled exactly as in
information_gain/load_features.py; meaning = mean of corpus min-max fine and coarse scales.
Baseline (r_shuffled): mean r with saliency maps from N_SHUFFLE random frames of the same clip at least MIN_LAG_S
away (keeps the clip's content and layout, removes temporal alignment).
excluded = black/fade frames: 99th-percentile luminance < MIN_P99_LUM (0-255); downstream plots drop them.

Segment means (excluded frames dropped) per segment set: cuts -> meaning_saliency_by_segment.csv,
slow_chopped -> meaning_saliency_by_segment_slow_chopped.csv.

Output: data/results/feature_correlation/meaning_saliency_by_{frame,segment,segment_slow_chopped}.csv
Usage: python scripts/analysis/calc_meaning_saliency_correlation.py [--tile_dir DIR]
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "information_gain"))
import config as C  # noqa: E402
import load_features as LF  # noqa: E402
from segments import segment_table  # noqa: E402

N_SHUFFLE = 20
MIN_LAG_S = 2.0
MIN_P99_LUM = 40


def row_corr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)
    return (a * b).sum(1) / np.sqrt((a ** 2).sum(1) * (b ** 2).sum(1))


def p99_luminance(clip: str, times: np.ndarray) -> np.ndarray:
    cap = cv2.VideoCapture(str(C.PROJECT_ROOT / "stimuli" / "main_blocks" / f"{clip}.mp4"))
    idx = np.round(times * cap.get(cv2.CAP_PROP_FPS)).astype(int)
    want, lum, i = set(idx), {}, 0
    while (ok := cap.read())[0]:
        if i in want:
            lum[i] = np.percentile(cv2.cvtColor(ok[1], cv2.COLOR_BGR2GRAY), 99)
        i += 1
    return np.array([lum[k] for k in idx])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tile_dir", type=Path, default=C.FEATURE_TILE_DIR)
    ap.add_argument("--results_dir", type=Path, default=C.PROJECT_ROOT / "data" / "results" / "feature_correlation")
    args = ap.parse_args()
    C.FEATURE_TILE_DIR = args.tile_dir

    meaning = LF.meaning_frames({c: LF.load_meaning_raw(c) for c in C.CLIPS})
    w_fine = LF.point_smoothing_matrix(LF.TILE_XY, C.SIGMA_FEATURE_FINE)
    per_clip = []
    for clip in C.CLIPS:
        t, fine, coarse, c_xy = meaning[clip]
        sal_t, sal = LF.frame_feature(clip, "saliency")
        nearest = np.abs(sal_t[None, :] - t[:, None]).argmin(1)
        assert np.abs(sal_t[nearest] - t).max() < 0.05
        w_coarse = LF.point_smoothing_matrix(c_xy, C.SIGMA_FEATURE_COARSE)
        per_clip.append(dict(clip=clip, t=t, sal=sal[nearest] @ w_fine.T,
                             fine=fine @ w_fine.T, coarse=coarse @ w_coarse.T))
    # Corpus min-max per meaning scale (over all frames and tiles) before averaging, as in load_features.
    lims = {k: (min(p[k].min() for p in per_clip), max(p[k].max() for p in per_clip)) for k in ("fine", "coarse")}
    unit = lambda x, k: (x - lims[k][0]) / (lims[k][1] - lims[k][0])
    rng = np.random.default_rng(C.RNG_SEED)
    rows = []
    for p in per_clip:
        mean_map = (unit(p["fine"], "fine") + unit(p["coarse"], "coarse")) / 2
        t = p["t"]
        lum = p99_luminance(p["clip"], t)
        # Shuffle partners: same clip, >= MIN_LAG_S away, not black/fade.
        draws = np.stack([rng.choice(np.flatnonzero((np.abs(t - ti) >= MIN_LAG_S) & (lum >= MIN_P99_LUM)), N_SHUFFLE)
                          for ti in t])
        r_shuf = row_corr(np.repeat(mean_map, N_SHUFFLE, 0), p["sal"][draws.ravel()]).reshape(-1, N_SHUFFLE)
        rows.append(pd.DataFrame(dict(video=p["clip"], block=C.BLOCKS[p["clip"]], frame_time_s=p["t"],
                                      r=row_corr(mean_map, p["sal"]), r_shuffled=np.nanmean(r_shuf, 1),
                                      lum_p99=lum, excluded=lum < MIN_P99_LUM)))
    df = pd.concat(rows, ignore_index=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    out = args.results_dir / "meaning_saliency_by_frame.csv"
    df.to_csv(out, index=False)
    kept = df[~df.excluded & df.r.notna()]
    for segment_set in C.SEGMENT_SETS:
        seg_rows = []
        for seg in segment_table(segment_set).itertuples():
            f = kept[(kept.video == seg.video) & (kept.frame_time_s >= seg.seg_start_s) & (kept.frame_time_s < seg.seg_end_s)]
            seg_rows.append(dict(video=seg.video, block=seg.block, seg_idx=seg.seg_idx, seg_start_s=seg.seg_start_s,
                                 seg_dur_s=seg.seg_dur_s, n_frames=len(f), r=f.r.mean(), r_shuffled=f.r_shuffled.mean()))
        suffix = "" if segment_set == "cuts" else f"_{segment_set}"
        pd.DataFrame(seg_rows).to_csv(args.results_dir / f"meaning_saliency_by_segment{suffix}.csv", index=False)
    print(f"excluded {df.excluded.sum()} black/fade frames; {sum(r['n_frames'] == 0 for r in seg_rows)} segments with no frames")
    print(df[~df.excluded].groupby("block")[["r", "r_shuffled"]].mean().round(3), f"\n-> {out}")


if __name__ == "__main__":
    main()
