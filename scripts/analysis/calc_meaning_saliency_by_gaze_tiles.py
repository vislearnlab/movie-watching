"""
Per segment: semantics-salience correlation within the tiles the adult group looked at most vs least.
Group map = mean of participants' heat maps (each normalized to sum to 1; cells with < MIN_FIXATIONS dropped).
Top / bottom = the TOP_FRAC of the 120 tiles with the highest / lowest group density.
Features = segment-mean maps from information_gain/load_features.py; semantics = mean of corpus min-max fine and coarse.
Also writes each feature's mean and SD within each tile set (SD: range restriction check).

Output: data/results/feature_correlation/meaning_saliency_by_gaze_tiles_<segment_set>.csv
Usage:  python scripts/analysis/calc_meaning_saliency_by_gaze_tiles.py [--segment_set slow_chopped] [--heatmap_code CODE]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "analysis"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "analysis" / "information_gain"))
from calc_gaze_convergence import MIN_FIXATIONS, TILE_COLS, load_heatmaps  # noqa: E402
from staging import stage  # noqa: E402
import load_features as LF  # noqa: E402

TOP_FRAC = 0.25


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segment_set", default="slow_chopped", choices=["cuts", "slow_chopped"])
    ap.add_argument("--heatmap_code", default="35dfef47")
    ap.add_argument("--results_dir", type=Path, default=PROJECT_ROOT / "data" / "results" / "feature_correlation")
    args = ap.parse_args()

    feats = LF.build(args.segment_set)
    unit = lambda x: (x - x.min()) / (x.max() - x.min())
    feats["semantics"] = (unit(feats.meaning_fine) + unit(feats.meaning_coarse)) / 2
    feats = feats.sort_values(["video", "seg_idx", "tile"])

    hm = load_heatmaps(stage("heatmaps", "adults", args.heatmap_code), args.heatmap_code)
    hm = hm[(hm.segment_set == args.segment_set) & (hm.n_fix >= MIN_FIXATIONS)]
    k = int(round(TOP_FRAC * len(TILE_COLS)))
    rows = []
    for (clip, seg), g in hm.groupby(["video", "seg_idx"]):
        f = feats[(feats.video == clip) & (feats.seg_idx == seg)]
        sem, sal = f.semantics.to_numpy(), f.saliency_raw.to_numpy()
        if len(f) != len(TILE_COLS) or np.isnan(sem).any() or np.isnan(sal).any():
            continue
        v = g[TILE_COLS].to_numpy()
        density = (v / v.sum(1, keepdims=True)).mean(0)
        order = np.argsort(density)
        sets = dict(all=np.arange(len(density)), top=order[-k:], bottom=order[:k])
        row = dict(video=clip, seg_idx=seg, seg_dur_s=g.seg_end_s.iloc[0] - g.seg_start_s.iloc[0], n_pid=len(g))
        for name, idx in sets.items():
            row[f"r_{name}"] = np.corrcoef(sem[idx], sal[idx])[0, 1]
            row[f"sd_sem_{name}"], row[f"sd_sal_{name}"] = sem[idx].std(), sal[idx].std()
            row[f"mean_sem_{name}"], row[f"mean_sal_{name}"] = sem[idx].mean(), sal[idx].mean()
        rows.append(row)
    df = pd.DataFrame(rows)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    out = args.results_dir / f"meaning_saliency_by_gaze_tiles_{args.segment_set}.csv"
    df.to_csv(out, index=False)
    print(f"{len(df)} segments, top/bottom {k} tiles; mean r all {df.r_all.mean():.3f}, top {df.r_top.mean():.3f}, "
          f"bottom {df.r_bottom.mean():.3f} -> {out}")


if __name__ == "__main__":
    main()
