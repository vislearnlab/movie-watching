"""
Gaze similarity per participant x segment, from the per-participant heat maps (staged copies), each normalized to sum
to 1: Pearson r across the 120 tiles between the participant's map and a reference map. Kids: the mean map of all
adults; adults: the mean map of the other adults (leave-one-out). Same as calc_kid_adult_similarity.py (adult_r) and
calc_gaze_convergence.py (loo_r). Participants with >= 2 movies; cells with >= MIN_FIXATIONS fixations, both for the
participant's own value and for the adults in the reference.
--cumulative uses heatmaps_cumulative (one map per segment x span [seg_start, seg_start + t]), reference built per t.

Output: data/preprocessed/vss2026/gaze_similarity_bysegment[_cumulative].csv
        (group, participant, video, segment_set, seg_idx, seg_start_s, seg_end_s[, t_s], n_fix, look_ms, similarity, n_reference)
Usage:  python scripts/preprocessing/vss2026/build_gaze_similarity.py [--cumulative]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "analysis"))
from calc_gaze_convergence import MIN_FIXATIONS, TILE_COLS, load_heatmaps  # noqa: E402
from staging import HEATMAP_CODES, HEATMAP_CUMULATIVE_CODES, stage  # noqa: E402


def corr_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)
    return (a * b).sum(1) / np.sqrt((a ** 2).sum(1) * (b ** 2).sum(1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cumulative", action="store_true")
    args = ap.parse_args()
    step, codes = ("heatmaps_cumulative", HEATMAP_CUMULATIVE_CODES) if args.cumulative else ("heatmaps", HEATMAP_CODES)
    keys = ["video", "segment_set", "seg_idx"] + (["t_s"] if args.cumulative else [])
    hm = {g: load_heatmaps(stage(step, g, codes[g]), codes[g]) for g in ("adults", "kids")}
    hm = {g: d[d.n_fix >= MIN_FIXATIONS] for g, d in hm.items()}
    kids = dict(list(hm["kids"].groupby(keys)))
    rows = []
    for key, a in hm["adults"].groupby(keys):
        if len(a) < 2:
            continue
        av = a[TILE_COLS].to_numpy()
        av = av / av.sum(1, keepdims=True)
        others = (av.sum(0) - av) / (len(av) - 1)
        rows.append(a.drop(columns=TILE_COLS).assign(group="adults", similarity=corr_rows(av, others), n_reference=len(av) - 1))
        k = kids.get(key)
        if k is not None:
            kv = k[TILE_COLS].to_numpy()
            kv = kv / kv.sum(1, keepdims=True)
            rows.append(k.drop(columns=TILE_COLS).assign(group="kids", similarity=corr_rows(kv, np.broadcast_to(av.mean(0), kv.shape)),
                                                         n_reference=len(av)))
    cols = ["group", "participant", "video", "segment_set", "seg_idx", "seg_start_s", "seg_end_s"] + \
           (["t_s"] if args.cumulative else []) + ["n_fix", "look_ms", "similarity", "n_reference"]
    df = pd.concat(rows, ignore_index=True)[cols].sort_values(["group", "participant", "video", "segment_set", "seg_idx"] + keys[3:])
    out = PROJECT_ROOT / "data" / "preprocessed" / "vss2026" / f"gaze_similarity_bysegment{'_cumulative' if args.cumulative else ''}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(df.groupby(["group", "segment_set"]).agg(participants=("participant", "nunique"), rows=("similarity", "size"),
                                                  mean_similarity=("similarity", "mean")).round(3).to_string(), f"\n-> {out}")


if __name__ == "__main__":
    main()
