"""
Per segment: where a group's gaze (default adults) sits in semantics and salience rank.
Each frame's tiles are ranked on each feature (0 = lowest, 1 = highest of 120), ranks averaged over the segment's
frames (black/fade frames dropped), then weighted by the group heat map (participants' maps normalized to sum to 1,
cells with < MIN_FIXATIONS dropped, then averaged): sem_rank, sal_rank.
sem_sal_r_looked: correlation of the semantics and salience ranks across tiles, weighted by the same group density.

Output: data/results/feature_correlation/gaze_feature_rank_<segment_set>[_<group>].csv (no suffix for adults)
Usage:  python scripts/analysis/calc_gaze_feature_rank.py [--group adults|kids] [--segment_set slow_chopped] [--heatmap_code CODE]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "analysis"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "analysis" / "information_gain"))
from calc_gaze_convergence import MIN_FIXATIONS, TILE_COLS, load_heatmaps  # noqa: E402
from calc_meaning_saliency_correlation import frame_maps  # noqa: E402
from segments import segment_table  # noqa: E402
from staging import HEATMAP_CODES, stage  # noqa: E402


def unit_rank(x: np.ndarray) -> np.ndarray:
    return (rankdata(x, axis=1) - 1) / (x.shape[1] - 1)


def weighted_corr(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    w = w / w.sum()
    dx, dy = x - w @ x, y - w @ y
    return (w @ (dx * dy)) / np.sqrt((w @ dx ** 2) * (w @ dy ** 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segment_set", default="slow_chopped", choices=["cuts", "slow_chopped"])
    ap.add_argument("--group", default="adults")
    ap.add_argument("--heatmap_code", default=None, help="default: the group's code in staging.HEATMAP_CODES")
    ap.add_argument("--results_dir", type=Path, default=PROJECT_ROOT / "data" / "results" / "feature_correlation")
    args = ap.parse_args()
    args.heatmap_code = args.heatmap_code or HEATMAP_CODES[args.group]

    excl = pd.read_csv(args.results_dir / "meaning_saliency_by_frame.csv", usecols=["video", "frame_time_s", "excluded"])
    ranks = {}
    for p in frame_maps():
        keep = ~excl[excl.video == p["clip"]].excluded.to_numpy()
        assert len(keep) == len(p["t"])
        ranks[p["clip"]] = (p["t"][keep], unit_rank(p["meaning"][keep]), unit_rank(p["sal"][keep]))

    hm = load_heatmaps(stage("heatmaps", args.group, args.heatmap_code), args.heatmap_code)
    hm = hm[(hm.segment_set == args.segment_set) & (hm.n_fix >= MIN_FIXATIONS)]
    density = {k: (v := g[TILE_COLS].to_numpy()) / v.sum(1, keepdims=True) for k, g in hm.groupby(["video", "seg_idx"])}
    rows = []
    for seg in segment_table(args.segment_set).itertuples():
        t, sem, sal = ranks[seg.video]
        sel = (t >= seg.seg_start_s) & (t < seg.seg_end_s)
        d = density.get((seg.video, seg.seg_idx))
        if d is None or not sel.any():
            continue
        w = d.mean(0)
        rows.append(dict(video=seg.video, block=seg.block, seg_idx=seg.seg_idx, seg_dur_s=seg.seg_dur_s,
                         n_frames=int(sel.sum()), n_pid=len(d),
                         sem_rank=w @ sem[sel].mean(0), sal_rank=w @ sal[sel].mean(0),
                         sem_sal_r_looked=weighted_corr(sem[sel].mean(0), sal[sel].mean(0), w)))
    df = pd.DataFrame(rows)
    out = args.results_dir / f"gaze_feature_rank_{args.segment_set}{'' if args.group == 'adults' else '_' + args.group}.csv"
    df.to_csv(out, index=False)
    print(f"{len(df)} segments; mean sem_rank {df.sem_rank.mean():.3f}, sal_rank {df.sal_rank.mean():.3f} -> {out}")
    print(df.groupby("block")[["sem_rank", "sal_rank"]].mean().round(3))


if __name__ == "__main__":
    main()
