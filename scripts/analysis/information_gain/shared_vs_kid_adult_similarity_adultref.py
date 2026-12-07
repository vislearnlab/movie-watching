"""
Per segment, kids scored against the adult map: shared part of the all-three model and the unique salience and semantics
parts (bits and % of the segment's adult-map ceiling; segment_ceilings.py) vs kid-to-adult similarity (adult_r, mean +/- SE over the segment's kids with IG scores;
calc_kid_adult_similarity.py). Spearman rho without the all-three-negative segments; 95% CI over clips (all) or segments
(per block).

Output: data/results/information_gain/kids/shared_vs_kid_adult_similarity_segments_<set>_kids_adultref.csv
        data/results/information_gain/kids/shared_vs_kid_adult_similarity_stats_<set>_kids_adultref.csv (measure, block, n_segments, rho, lo, hi)
Usage:  IG_GROUP=adults python scripts/analysis/information_gain/shared_vs_kid_adult_similarity_adultref.py [--set cuts]
"""

import argparse

import numpy as np
import pandas as pd

import config as C
from segments import segment_table
from shared_vs_convergence import spearman


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--set", default="cuts", choices=C.SEGMENT_SETS)
    p.add_argument("--n", type=int, default=2000)
    a = p.parse_args()
    assert C.GROUP == "adults", "run with IG_GROUP=adults (reads the adult cache's kids_adultref scores)"

    seg = pd.read_csv(C.RESULTS_DIR / "kids" / f"ceiling_by_segment_{a.set}_kids_adultref.csv")
    kids = pd.read_parquet(C.CACHE_DIR / f"scores_{a.set}_kids_adultref.parquet").dropna(subset=["ig_ceiling"])[["video", "seg_idx", "participant"]].drop_duplicates()
    suffix = "" if a.set == "cuts" else f"_{a.set}"
    sim = pd.read_csv(C.PROJECT_ROOT / "data" / "results" / "gaze_convergence" / f"kid_adult_similarity_by_participant_segment{suffix}.csv")
    sim = sim.merge(kids, on=["video", "seg_idx", "participant"])  # same kids as the IG
    sim = sim.groupby(["video", "seg_idx"]).adult_r.agg(adult_r="mean", adult_r_se="sem", n_kids_r="count").reset_index()
    df = seg.merge(sim, on=["video", "seg_idx"]).merge(segment_table(a.set)[["video", "seg_idx", "seg_dur_s"]], on=["video", "seg_idx"])
    df["unique_saliency"] = df.ig_SMX - df.ig_MX  # all three minus the model without the feature
    df["unique_meaning"] = df.ig_SMX - df.ig_SM
    for c in ["unique_saliency", "unique_meaning"]:
        df[f"{c}_prop"] = df[c] / df.ig_ceiling
    df.to_csv(C.RESULTS_DIR / "kids" / f"shared_vs_kid_adult_similarity_segments_{a.set}_kids_adultref.csv", index=False)
    print(f"{len(df)} of {len(seg)} segments with adult_r; {df.all3_negative.sum()} all-three-negative")

    v = df[~df.all3_negative]
    rng = np.random.default_rng(0)
    clips = v.video.unique()
    by_clip = {c: d for c, d in v.groupby("video")}
    stats = []
    for x in ["shared_bits", "shared_prop", "unique_saliency", "unique_saliency_prop", "unique_meaning", "unique_meaning_prop"]:
        for block, d in [("all", v)] + list(v.groupby("block")):
            draws = []
            for _ in range(a.n):
                b = pd.concat([by_clip[c] for c in rng.choice(clips, len(clips))]) if block == "all" else d.iloc[rng.integers(0, len(d), len(d))]
                draws.append(spearman(b[x], b.adult_r))
            stats.append(dict(measure=x, block=block, n_segments=len(d), rho=spearman(d[x], d.adult_r),
                              lo=np.quantile(draws, 0.025), hi=np.quantile(draws, 0.975), ci_unit="clip" if block == "all" else "segment"))
    stats = pd.DataFrame(stats)
    stats.to_csv(C.RESULTS_DIR / "kids" / f"shared_vs_kid_adult_similarity_stats_{a.set}_kids_adultref.csv", index=False)
    print(stats.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
