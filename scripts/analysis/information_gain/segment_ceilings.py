"""
Per segment: the ceiling (mean over kids), kids scored against the adult map (kids_adult_reference.py: ceiling = adult mean
gaze), with the number of kids (in the segment and in total), whether salience, motion and semantics IG (segment means) are all
negative, and the all-three model and its shared part (bits and % of the segment's ceiling).

Output: data/results/information_gain/kids/ceiling_by_segment_<set>_kids_adultref.csv
Usage:  IG_GROUP=adults python scripts/analysis/information_gain/segment_ceilings.py [--set cuts]
"""

import argparse

import pandas as pd

import config as C
from partition import models_of, partition


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--set", default="cuts", choices=C.SEGMENT_SETS)
    a = p.parse_args()
    assert C.GROUP == "adults", "run with IG_GROUP=adults (reads the adult cache's kids_adultref scores)"
    models = models_of(C.ALL)
    cols = [f"ig_{m}" for m in models]
    s = pd.read_parquet(C.CACHE_DIR / f"scores_{a.set}_kids_adultref.parquet").dropna(subset=["ig_ceiling"] + cols)
    seg = s.groupby(["video", "seg_idx"]).agg(ig_ceiling=("ig_ceiling", "mean"), n_kids=("participant", "nunique"),
                                              **{c: (c, "mean") for c in cols}).reset_index()
    seg["shared_bits"] = [partition({m: r[f"ig_{m}"] for m in models})["shared"] for _, r in seg.iterrows()]
    seg["all_prop"] = seg[f"ig_{C.ALL}"] / seg.ig_ceiling
    seg["shared_prop"] = seg.shared_bits / seg.ig_ceiling
    seg["all3_negative"] = (seg[["ig_S", "ig_M", "ig_X"]] < 0).all(axis=1)
    seg.insert(2, "block", seg.video.map(C.BLOCKS))
    seg["n_kids_total"] = s.participant.nunique()
    path = C.RESULTS_DIR / "kids" / f"ceiling_by_segment_{a.set}_kids_adultref.csv"
    seg.to_csv(path, index=False)
    print(seg.ig_ceiling.describe().round(3).to_string(), f"\nnegative: {(seg.ig_ceiling < 0).sum()}; all3_negative: {seg.all3_negative.sum()}\n-> {path}")


if __name__ == "__main__":
    main()
