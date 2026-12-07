"""
Tile maps for chosen segments: each raw feature map (salience, motion, semantics as fed to the models), kids' mean
gaze (the kids with IG scores) and adults' mean gaze, with the segment's mid frame. For eyeballing what unique semantics picks up.

Output: data/results/information_gain/kids/segment_maps_<clip>_kids_adultref.csv (video, seg_idx, tile, x, y, map, value)
        figures/checks/frames/<clip>_seg<idx>.png
Usage:  IG_GROUP=adults python scripts/analysis/information_gain/pixar_unique_semantics_maps.py [--clip pixar_birds --segs 24 21 25 40 41]
"""

import argparse
import subprocess

import numpy as np
import pandas as pd

import config as C
from common import TILE_COLS
from load_features import TILE_XY
from segments import segment_table


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clip", default="pixar_birds")
    p.add_argument("--segs", type=int, nargs="+", default=[24, 21, 25, 40, 41])
    a = p.parse_args()
    assert C.GROUP == "adults", "run with IG_GROUP=adults (reads the adult cache's kids_adultref files)"
    scores = pd.read_parquet(C.CACHE_DIR / "scores_cuts_kids_adultref.parquet").query("video == @a.clip").dropna(subset=["ig_ceiling"])
    feats = pd.read_csv(C.CACHE_DIR / "features_cuts.csv").query("video == @a.clip").sort_values("tile")
    kids = pd.read_parquet(C.CACHE_DIR / "kids" / "gaze_cuts.parquet").merge(scores[["video", "seg_idx", "participant"]])
    adults = pd.read_parquet(C.CACHE_DIR / "gaze_cuts.parquet").query("video == @a.clip and n_fix >= @C.MIN_FIXATIONS")
    segs = segment_table("cuts").query("video == @a.clip").set_index("seg_idx")
    frame_dir = C.PROJECT_ROOT / "figures" / "checks" / "frames"
    frame_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for s in a.segs:
        maps = {f: feats[feats.seg_idx == s][f].to_numpy(float) for f in ["saliency", "motion", "meaning"]}
        maps["kids"] = kids[kids.seg_idx == s][TILE_COLS].to_numpy(float).mean(0)
        maps["adults"] = adults[adults.seg_idx == s][TILE_COLS].to_numpy(float).mean(0)
        for m, v in maps.items():
            rows.append(pd.DataFrame(dict(video=a.clip, seg_idx=s, tile=np.arange(len(v)), x=TILE_XY[:, 0], y=TILE_XY[:, 1], map=m, value=v)))
        mid = (segs.loc[s, "seg_start_s"] + segs.loc[s, "seg_end_s"]) / 2
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{mid:.3f}", "-i", str(C.PROJECT_ROOT / "stimuli" / "main_blocks" / f"{a.clip}.mp4"),
                        "-frames:v", "1", "-vf", "scale=1920:1080", str(frame_dir / f"{a.clip}_seg{s}.png")], check=True)
    out = C.RESULTS_DIR / "kids" / f"segment_maps_{a.clip}_kids_adultref.csv"
    pd.concat(rows).to_csv(out, index=False)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
