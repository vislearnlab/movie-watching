"""
For each below-baseline segment (see montage_meaning_saliency_below_baseline.py), one row: the frame whose r is closest
to the segment mean, then its meaning, saliency and motion maps as smoothed fields (same pipeline as load_features.py),
each min-max scaled within the frame (Pearson r only sees the pattern).

Output: figures/feature-correlation/segments_below_baseline_maps.png
Usage:  python scripts/analysis/montage_meaning_saliency_below_baseline_maps.py [--results_dir DIR] [--tile_dir DIR]
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from montage_feature_maps_example import DENSE_XY, GX, H, W, frame_at, smoothing
from montage_meaning_saliency_negative import OUT_DIR, PROJECT_ROOT

sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "analysis" / "information_gain"))
import config as C  # noqa: E402
import load_features as LF  # noqa: E402


def unit(x: np.ndarray) -> np.ndarray:
    return (x - x.min()) / (x.max() - x.min())


def nearest(frames: tuple, t: float) -> np.ndarray:
    return frames[1][np.abs(frames[0] - t).argmin()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", type=Path, default=PROJECT_ROOT / "data" / "results" / "feature_correlation")
    ap.add_argument("--tile_dir", type=Path, default=C.FEATURE_TILE_DIR)
    args = ap.parse_args()
    C.FEATURE_TILE_DIR = args.tile_dir

    seg = pd.read_csv(args.results_dir / "meaning_saliency_by_segment.csv")
    frames = pd.read_csv(args.results_dir / "meaning_saliency_by_frame.csv").query("~excluded").dropna(subset=["r"])
    seg["clip_base"] = seg.groupby("video").apply(
        lambda g: pd.Series(np.average(g.r_shuffled, weights=g.n_frames), index=g.index), include_groups=False
    ).droplevel(0)
    below = seg[seg.r < seg.clip_base].sort_values("r").reset_index(drop=True)
    w_fine = smoothing(DENSE_XY, LF.TILE_XY, C.SIGMA_FEATURE_FINE)

    cols = ["Frame", "Meaning", "Saliency", "Motion"]
    fig, axes = plt.subplots(len(below), 4, figsize=(4 * 3.4, len(below) * 2.1), squeeze=False)
    for row, s in zip(axes, below.itertuples()):
        f = frames[(frames.video == s.video) & (frames.frame_time_s >= s.seg_start_s)
                   & (frames.frame_time_s < s.seg_start_s + s.seg_dur_s)]
        fr = f.iloc[(f.r - s.r).abs().argmin()]
        t = fr.frame_time_s
        times, fine, coarse, c_xy = LF.meaning_frames({s.video: LF.load_meaning_raw(s.video)})[s.video]
        i = np.abs(times - t).argmin()
        maps = {"Meaning": (unit(w_fine @ fine[i]) + unit(smoothing(DENSE_XY, c_xy, C.SIGMA_FEATURE_COARSE) @ coarse[i])) / 2,
                "Saliency": w_fine @ nearest(LF.frame_feature(s.video, "saliency"), t),
                "Motion": w_fine @ nearest(LF.frame_feature(s.video, "motion"), t)}
        img = frame_at(s.video, t)
        row[0].imshow(img)
        for ax, name in zip(row[1:], cols[1:]):
            ax.imshow(img)
            ax.imshow(unit(maps[name]).reshape(GX.shape), cmap="inferno", vmin=0, vmax=1, alpha=0.85,
                      extent=(0, W, H, 0), interpolation="bilinear")
        for ax in row:
            ax.set_xticks([]); ax.set_yticks([])
        row[0].set_ylabel(f"{s.video} seg {s.seg_idx}\n{t:.2f} s, r = {fr.r:.2f}\n(seg mean {s.r:.2f})", fontsize=9)
    for ax, name in zip(axes[0], cols):
        ax.set_title(name, fontsize=12, fontweight="bold")
    fig.tight_layout()
    out = OUT_DIR / "segments_below_baseline_maps.png"
    fig.savefig(out, dpi=150, facecolor="white")
    print("Saved", out)


if __name__ == "__main__":
    main()
