"""
Montage of the cut segments whose mean meaning-saliency r is below their clip's shuffled baseline (frame-weighted mean
r_shuffled): one row per segment, frames evenly spaced through it (black/fade frames excluded).

Output: figures/feature-correlation/segments_below_baseline.png
Usage:  python scripts/analysis/montage_meaning_saliency_below_baseline.py [--results_dir DIR] [--n_frames 5]
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from montage_meaning_saliency_negative import OUT_DIR, PROJECT_ROOT, grab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", type=Path, default=PROJECT_ROOT / "data" / "results" / "feature_correlation")
    ap.add_argument("--n_frames", type=int, default=5)
    args = ap.parse_args()

    seg = pd.read_csv(args.results_dir / "meaning_saliency_by_segment.csv")
    frames = pd.read_csv(args.results_dir / "meaning_saliency_by_frame.csv").query("~excluded").dropna(subset=["r"])
    seg["clip_base"] = seg.groupby("video").apply(
        lambda g: pd.Series(np.average(g.r_shuffled, weights=g.n_frames), index=g.index), include_groups=False
    ).droplevel(0)
    below = seg[seg.r < seg.clip_base].sort_values("r").reset_index(drop=True)

    fig, axes = plt.subplots(len(below), args.n_frames, figsize=(args.n_frames * 3.2, len(below) * 2.15), squeeze=False)
    for row, s in zip(axes, below.itertuples()):
        f = frames[(frames.video == s.video) & (frames.frame_time_s >= s.seg_start_s)
                   & (frames.frame_time_s < s.seg_start_s + s.seg_dur_s)]
        pick = f.iloc[np.unique(np.linspace(0, len(f) - 1, args.n_frames).round().astype(int))]
        for ax in row:
            ax.axis("off")
        for ax, fr in zip(row, pick.itertuples()):
            ax.imshow(grab(fr.video, fr.frame_time_s))
            ax.set_title(f"{fr.frame_time_s:.2f} s  r = {fr.r:.2f}", fontsize=8)
        row[0].text(-0.06, 0.5, f"{s.video} seg {s.seg_idx}\n{s.seg_dur_s:.1f} s\nmean r = {s.r:.2f}\nbaseline = {s.clip_base:.2f}",
                    transform=row[0].transAxes, ha="right", va="center", fontsize=9)
    fig.tight_layout()
    out = OUT_DIR / "segments_below_baseline.png"
    fig.savefig(out, dpi=150)
    print(below[["video", "seg_idx", "seg_start_s", "seg_dur_s", "r", "clip_base"]].round(3).to_string(), f"\n-> {out}")


if __name__ == "__main__":
    main()
