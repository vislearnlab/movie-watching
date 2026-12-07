"""
Per kid and block: mean kid-to-adult similarity (adult_r, calc_kid_adult_similarity.py) over the kid's segments with IG scores
in the kids-against-adult-map pipeline, without the all-three-negative segments (as the slide waterfall).

Output: data/results/information_gain/kids/adult_similarity_by_kid_block_<set>_kids_adultref.csv (participant, block, adult_r, n_segments)
Usage:  IG_GROUP=adults python scripts/analysis/information_gain/adult_similarity_by_block.py [--set cuts]
"""

import argparse

import pandas as pd

import config as C


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--set", default="cuts", choices=C.SEGMENT_SETS)
    a = p.parse_args()
    assert C.GROUP == "adults", "run with IG_GROUP=adults (reads the adult cache's kids_adultref scores)"
    seg = pd.read_csv(C.RESULTS_DIR / "kids" / f"ceiling_by_segment_{a.set}_kids_adultref.csv")
    keep = seg.loc[~seg.all3_negative, ["video", "seg_idx", "block"]]
    kids = pd.read_parquet(C.CACHE_DIR / f"scores_{a.set}_kids_adultref.parquet").dropna(subset=["ig_ceiling"])[["video", "seg_idx", "participant"]]
    suffix = "" if a.set == "cuts" else f"_{a.set}"
    sim = pd.read_csv(C.PROJECT_ROOT / "data" / "results" / "gaze_convergence" / f"kid_adult_similarity_by_participant_segment{suffix}.csv")
    sim = sim.merge(kids, on=["video", "seg_idx", "participant"]).merge(keep, on=["video", "seg_idx"])
    out = sim.groupby(["participant", "block"]).adult_r.agg(adult_r="mean", n_segments="count").reset_index()
    path = C.RESULTS_DIR / "kids" / f"adult_similarity_by_kid_block_{a.set}_kids_adultref.csv"
    out.to_csv(path, index=False)
    print(out.groupby("block").agg(kids=("participant", "nunique"), mean=("adult_r", "mean"), sd=("adult_r", "std")).round(3).to_string(), f"\n-> {path}")


if __name__ == "__main__":
    main()
