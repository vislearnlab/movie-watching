"""
Kid-to-adult gaze similarity per segment and kid, from the per-participant heat maps (build_heatmaps.py; staged copies),
each normalized to sum to 1: adult_r = Pearson r across the 120 tiles between the kid's map and the adult group's mean map.
Exclusions (kids and adults): participants with < 2 movies (in load_heatmaps); participant x segment cells with
< MIN_FIXATIONS fixations.

Output: data/results/gaze_convergence/kid_adult_similarity_by_participant_segment[_<segment_set>].csv (no suffix for cuts)
Usage:  python scripts/analysis/calc_kid_adult_similarity.py [--segment_set cuts|slow_chopped]
            [--results_dir DIR]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "analysis"))
from calc_gaze_convergence import MIN_FIXATIONS, TILE_COLS, load_heatmaps  # noqa: E402
from staging import HEATMAP_CODES, stage  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segment_set", default="slow_chopped", choices=["cuts", "slow_chopped"])
    ap.add_argument("--results_dir", type=Path, default=PROJECT_ROOT / "data" / "results" / "gaze_convergence")
    args = ap.parse_args()

    hm = {g: load_heatmaps(stage("heatmaps", g, HEATMAP_CODES[g]), HEATMAP_CODES[g]) for g in ("kids", "adults")}
    hm = {g: d[(d.segment_set == args.segment_set) & (d.n_fix >= MIN_FIXATIONS)] for g, d in hm.items()}
    adult_groups = dict(list(hm["adults"].groupby(["video", "seg_idx"])))
    rows = []
    for (clip, seg), k in hm["kids"].groupby(["video", "seg_idx"]):
        a = adult_groups.get((clip, seg))
        if a is None:
            continue
        kv = k[TILE_COLS].to_numpy()
        kv = kv / kv.sum(1, keepdims=True)
        av = a[TILE_COLS].to_numpy()
        adult_mean = (av / av.sum(1, keepdims=True)).mean(0)
        rows.append(pd.DataFrame(dict(video=clip, seg_idx=seg, seg_start_s=k.seg_start_s.iloc[0],
                                      seg_dur_s=k.seg_end_s.iloc[0] - k.seg_start_s.iloc[0],
                                      participant=k.participant.to_numpy(), n_fix=k.n_fix.to_numpy(),
                                      adult_r=[np.corrcoef(v, adult_mean)[0, 1] for v in kv], n_adults=len(a))))
    df = pd.concat(rows, ignore_index=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.segment_set == "cuts" else f"_{args.segment_set}"
    out = args.results_dir / f"kid_adult_similarity_by_participant_segment{suffix}.csv"
    df.to_csv(out, index=False)
    print(f"heat map codes {HEATMAP_CODES}, {args.segment_set}: {df.participant.nunique()} kids, "
          f"{df.groupby(['video', 'seg_idx']).ngroups} segments, mean kid-adult r {df.adult_r.mean():.3f}, "
          f"adults per segment median {int(df.n_adults.median())} -> {out}")


if __name__ == "__main__":
    main()
