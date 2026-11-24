"""
Presentation example: one segment's frame and its meaning, motion and saliency maps. Left column = the smoothed map
as a continuous field (same pipeline as load_features.py: segment-mean patch values at patch centers, Gaussian
normalized-weighted average, corpus min-max scaling) evaluated at every pixel; right column = the same map sampled at
the 120 tiles, as the IG models see it (dot overlay, inferno, dark = 0). Color scale per row: 0 to the segment's max.

Output: figures/presentations/feature_maps/<clip>_seg<idx>.png
Usage:  python scripts/analysis/montage_feature_maps_example.py [--clip sesameus_1 --seg 15]
"""

import argparse
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "analysis" / "information_gain"))
import config as C  # noqa: E402
from load_features import (TILE_XY, frame_feature, load_meaning_raw, meaning_frames, segment_mean)  # noqa: E402
from segments import segment_table  # noqa: E402

OUT_DIR = PROJECT_ROOT / "figures" / "presentations" / "feature_maps"
W, H = 1920, 1080
GRID = 8  # dense field every 8 display px
GX, GY = np.meshgrid(np.arange(GRID / 2, W, GRID), np.arange(GRID / 2, H, GRID))
DENSE_XY = np.c_[GX.ravel(), GY.ravel()]


def smoothing(targets: np.ndarray, points: np.ndarray, sigma: float) -> np.ndarray:
    """Same normalized Gaussian weighting as load_features.point_smoothing_matrix, for any target points."""
    w = np.exp(-((targets[:, None] - points[None]) ** 2).sum(-1) / (2 * sigma ** 2))
    return w / w.sum(1, keepdims=True)


def frame_at(clip: str, t: float) -> np.ndarray:
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", str(PROJECT_ROOT / "stimuli" / "main_blocks" / f"{clip}.mp4"),
           "-frames:v", "1", "-vf", f"scale={W}:{H}", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
    return np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, np.uint8).reshape(H, W, 3)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clip", default="sesameus_1")
    p.add_argument("--seg", type=int, default=15)
    a = p.parse_args()
    seg = segment_table("cuts").query("video == @a.clip and seg_idx == @a.seg").iloc[0]
    s, e = seg.seg_start_s, seg.seg_end_s
    feats = pd.read_csv(C.CACHE_DIR / "features_cuts.csv")
    tiles = feats.query("video == @a.clip and seg_idx == @a.seg").sort_values("tile")

    # Dense fields, scaled with the same corpus min-max as the model inputs.
    mm = lambda x, col: (x - feats[col].min()) / (feats[col].max() - feats[col].min())  # noqa: E731
    times, fine, coarse, c_xy = meaning_frames({a.clip: load_meaning_raw(a.clip)})[a.clip]
    avg = (mm(feats.meaning_fine, "meaning_fine") + mm(feats.meaning_coarse, "meaning_coarse")) / 2

    def field(xy: np.ndarray) -> dict:
        w = smoothing(xy, TILE_XY, C.SIGMA_FEATURE_FINE)
        m = (mm(w @ segment_mean((times, fine), s, e), "meaning_fine")
             + mm(smoothing(xy, c_xy, C.SIGMA_FEATURE_COARSE) @ segment_mean((times, coarse), s, e), "meaning_coarse")) / 2
        return {"meaning": (m - avg.min()) / (avg.max() - avg.min()),
                "motion": mm(w @ segment_mean(frame_feature(a.clip, "motion"), s, e, needs_prev=True), "motion_raw"),
                "saliency": mm(w @ segment_mean(frame_feature(a.clip, "saliency"), s, e), "saliency_raw")}

    dense = field(DENSE_XY)
    for f, v in field(TILE_XY).items():  # the dense field equals the model's values at the tile centers
        assert np.allclose(v, tiles[f].to_numpy(), atol=1e-6), f
    img = frame_at(a.clip, (s + e) / 2)

    fig = plt.figure(figsize=(11.2, 13.2))
    gs = fig.add_gridspec(4, 2, height_ratios=[1, 1, 1, 1], hspace=0.12, wspace=0.04)
    ax = fig.add_subplot(gs[0, :])
    ax.imshow(img); ax.axis("off")
    ax.set_title(f"{a.clip}, segment {a.seg} ({s:.1f}-{e:.1f} s), middle frame", fontsize=16)
    for r, f in enumerate(["meaning", "motion", "saliency"], start=1):
        vmax = max(dense[f].max(), tiles[f].max())
        ax = fig.add_subplot(gs[r, 0])
        ax.imshow(img)
        ax.imshow(dense[f].reshape(GX.shape), cmap="inferno", vmin=0, vmax=vmax, alpha=0.92,
                  extent=(0, W, H, 0), interpolation="bilinear")
        ax.set_ylabel(f.capitalize(), fontsize=20, fontweight="bold", labelpad=10)
        ax.set_xticks([]); ax.set_yticks([])
        if r == 1:
            ax.set_title("Smoothed map", fontsize=17)
        ax = fig.add_subplot(gs[r, 1])
        ax.imshow(img)
        ax.scatter(TILE_XY[:, 0], TILE_XY[:, 1], c=tiles[f], cmap="inferno", vmin=0, vmax=vmax, s=150, alpha=0.65,
                   edgecolor="white", linewidth=0.5)  # same overlay as the meaning/face montages
        ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
        if r == 1:
            ax.set_title("Sampled at 120 tiles (model input)", fontsize=17)
        print(f"{f}: tile max {tiles[f].max():.3f}, dense max {dense[f].max():.3f}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{a.clip}_seg{a.seg}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    print("Saved", out)


if __name__ == "__main__":
    main()
