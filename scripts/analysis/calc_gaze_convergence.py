"""
Gaze convergence per segment and participant, from the per-participant heat maps (build_heatmaps.py; local copy),
each normalized to sum to 1; Pearson r across the 120 tiles.
- mean_pair_r (A, pairwise): mean r between this participant's map and each other participant's map.
- loo_r (B, leave-one-out): r between this participant's map and the mean map of everyone else.
Only exclusion: participant x segment cells with < MIN_FIXATIONS fixations.

Output: data/results/gaze_convergence/convergence_by_participant_segment[_<segment_set>].csv (no suffix for cuts)
Usage:  python scripts/analysis/calc_gaze_convergence.py [--segment_set cuts|slow_chopped] [--heatmap_dir DIR]
            [--heatmap_code CODE] [--results_dir DIR]
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MIN_FIXATIONS = 3
TILE_COLS = [f"tile_{i:03d}" for i in range(120)]


def load_heatmaps(heatmap_dir: Path, code: str) -> pd.DataFrame:
    dfs = []
    for p in sorted(heatmap_dir.glob(f"*_{code}.csv")):
        pid, video = p.stem.split("_", 1)[0], p.stem.split("_", 1)[1].rsplit("_", 1)[0]
        dfs.append(pd.read_csv(p).assign(participant=pid, video=video))
    assert dfs, f"no heat maps in {heatmap_dir} for code {code}"
    return pd.concat(dfs, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heatmap_dir", type=Path, default=PROJECT_ROOT / "data" / "local_cache" / "heatmaps" / "adults")
    ap.add_argument("--segment_set", default="cuts", choices=["cuts", "slow_chopped"])
    ap.add_argument("--heatmap_code", default="35dfef47")
    ap.add_argument("--results_dir", type=Path, default=PROJECT_ROOT / "data" / "results" / "gaze_convergence")
    args = ap.parse_args()

    hm = load_heatmaps(args.heatmap_dir, args.heatmap_code)
    hm = hm[(hm.segment_set == args.segment_set) & (hm.n_fix >= MIN_FIXATIONS)]
    rows = []
    for (clip, seg), g in hm.groupby(["video", "seg_idx"]):
        if len(g) < 2:
            continue
        v = g[TILE_COLS].to_numpy()
        v = v / v.sum(1, keepdims=True)
        r = np.corrcoef(v)
        np.fill_diagonal(r, np.nan)
        others = (v.sum(0) - v) / (len(v) - 1)
        rows.append(pd.DataFrame(dict(video=clip, seg_idx=seg, participant=g.participant.to_numpy(),
                                      n_fix=g.n_fix.to_numpy(), mean_pair_r=np.nanmean(r, 1),
                                      loo_r=[np.corrcoef(a, b)[0, 1] for a, b in zip(v, others)],
                                      n_partners=len(g) - 1)))
    df = pd.concat(rows, ignore_index=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.segment_set == "cuts" else f"_{args.segment_set}"
    out = args.results_dir / f"convergence_by_participant_segment{suffix}.csv"
    df.to_csv(out, index=False)
    print(f"heat map code {args.heatmap_code}, {args.segment_set}: {df.participant.nunique()} participants, "
          f"{df.groupby(['video', 'seg_idx']).ngroups} segments, mean pairwise r {df.mean_pair_r.mean():.3f}, "
          f"mean leave-one-out r {df.loo_r.mean():.3f} -> {out}")


if __name__ == "__main__":
    main()
