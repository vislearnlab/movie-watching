"""
Gaze convergence per segment and participant, from the per-participant heat maps (build_heatmaps.py; local copy),
each normalized to sum to 1; Pearson r across the 120 tiles.
- mean_pair_r (A, pairwise): mean r between this participant's map and each other participant's map.
- loo_r (B, leave-one-out): r between this participant's map and the mean map of everyone else.
Exclusions: participants with heat maps for < 2 movies (gaze_tiles.eligible_pids; calibration is screened upstream by
I2MC); participant x segment cells with < MIN_FIXATIONS fixations.

Output: data/results/gaze_convergence/convergence_by_participant_segment[_<segment_set>][_<group>].csv (no suffix for
        cuts or adults);
        one row per participant x segment, with the segment's start and duration (s)
Usage:  python scripts/analysis/calc_gaze_convergence.py [--group adults|kids] [--segment_set cuts|slow_chopped] [--heatmap_dir DIR]
            [--heatmap_code CODE] [--results_dir DIR]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "analysis"))
from gaze_tiles import eligible_pids  # noqa: E402
from staging import HEATMAP_CODES, stage  # noqa: E402

MIN_FIXATIONS = 3
TILE_COLS = [f"tile_{i:03d}" for i in range(120)]


def load_heatmaps(heatmap_dir: Path, code: str) -> pd.DataFrame:
    dfs = []
    for p in sorted(heatmap_dir.glob(f"*_{code}.csv")):
        pid, video = p.stem.split("_", 1)[0], p.stem.split("_", 1)[1].rsplit("_", 1)[0]
        dfs.append(pd.read_csv(p).assign(participant=pid, video=video))
    assert dfs, f"no heat maps in {heatmap_dir} for code {code}"
    hm = pd.concat(dfs, ignore_index=True)
    keep = hm.participant.isin(eligible_pids(heatmap_dir, code))
    print(f"kept {hm.participant[keep].nunique()} of {hm.participant.nunique()} participants (>= 2 movies)")
    return hm[keep]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heatmap_dir", type=Path, default=None, help="default: staged copy of the server heat maps")
    ap.add_argument("--group", default="adults")
    ap.add_argument("--segment_set", default="cuts", choices=["cuts", "slow_chopped"])
    ap.add_argument("--heatmap_code", default=None, help="default: the group's code in staging.HEATMAP_CODES")
    ap.add_argument("--results_dir", type=Path, default=PROJECT_ROOT / "data" / "results" / "gaze_convergence")
    args = ap.parse_args()
    args.heatmap_code = args.heatmap_code or HEATMAP_CODES[args.group]

    hm = load_heatmaps(args.heatmap_dir or stage("heatmaps", args.group, args.heatmap_code), args.heatmap_code)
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
        rows.append(pd.DataFrame(dict(video=clip, seg_idx=seg, seg_start_s=g.seg_start_s.iloc[0],
                                      seg_dur_s=g.seg_end_s.iloc[0] - g.seg_start_s.iloc[0],
                                      participant=g.participant.to_numpy(),
                                      n_fix=g.n_fix.to_numpy(), mean_pair_r=np.nanmean(r, 1),
                                      loo_r=[np.corrcoef(a, b)[0, 1] for a, b in zip(v, others)],
                                      n_partners=len(g) - 1)))
    df = pd.concat(rows, ignore_index=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    suffix = ("" if args.segment_set == "cuts" else f"_{args.segment_set}") + ("" if args.group == "adults" else f"_{args.group}")
    out = args.results_dir / f"convergence_by_participant_segment{suffix}.csv"
    df.to_csv(out, index=False)
    print(f"{args.group}, heat map code {args.heatmap_code}, {args.segment_set}: {df.participant.nunique()} participants, "
          f"{df.groupby(['video', 'seg_idx']).ngroups} segments, mean pairwise r {df.mean_pair_r.mean():.3f}, "
          f"mean leave-one-out r {df.loo_r.mean():.3f} -> {out}")


if __name__ == "__main__":
    main()
