"""
Montage of the video frames with the most negative meaning-saliency correlation (frames only, no maps; black/fade
frames excluded).

Output: figures/feature-correlation/most_negative_frames.png
Usage:  python scripts/analysis/montage_meaning_saliency_negative.py [--csv PATH] [--n 30]
"""

import argparse
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
STIM_DIR = PROJECT_ROOT / "stimuli" / "main_blocks"
OUT_DIR = PROJECT_ROOT / "figures" / "feature-correlation"
W, H = 480, 270


def grab(clip: str, t: float) -> np.ndarray:
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", str(STIM_DIR / f"{clip}.mp4"), "-frames:v", "1",
           "-vf", f"scale={W}:{H}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    return np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, np.uint8).reshape(H, W, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path,
                    default=PROJECT_ROOT / "data" / "results" / "feature_correlation" / "meaning_saliency_by_frame.csv")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--cols", type=int, default=5)
    args = ap.parse_args()

    worst = pd.read_csv(args.csv).query("~excluded").dropna(subset=["r"]).nsmallest(args.n, "r").reset_index(drop=True)
    rows = int(np.ceil(len(worst) / args.cols))
    fig, axes = plt.subplots(rows, args.cols, figsize=(args.cols * 3.2, rows * 2.05))
    for ax in axes.flat:
        ax.axis("off")
    for ax, f in zip(axes.flat, worst.itertuples()):
        ax.imshow(grab(f.video, f.frame_time_s))
        ax.set_title(f"{f.video}  {f.frame_time_s:.2f} s  r = {f.r:.2f}", fontsize=8)
    fig.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "most_negative_frames.png"
    fig.savefig(out, dpi=150)
    print(worst[["video", "frame_time_s", "r"]].to_string(), f"\n-> {out}")


if __name__ == "__main__":
    main()
