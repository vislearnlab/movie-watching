"""
Kids' shared (% of the kid ceiling) vs kid-to-adult similarity (adult_r), per segment, with segments whose kid ceiling is <= 0
dropped, in two versions: all remaining segments, and without segments where salience, motion and semantics IG are all
negative. Spearman rho, 95% CI over clips (all) or segments (per block), as shared_vs_convergence.py.
Reads IG_GROUP=kids shared_vs_convergence.py --conv adults output.

Output: data/results/information_gain/kids/shared_vs_kid_adult_similarity_segments_<set>_<variant>.csv (segments, with all3_negative flag)
        data/results/information_gain/kids/shared_vs_kid_adult_similarity_stats_<set>_<variant>.csv (version, block, n_segments, rho, lo, hi)
Usage:  IG_GROUP=kids python scripts/analysis/information_gain/shared_vs_kid_adult_similarity_robust.py [--set slow_chopped --variant knots_floor]
"""

import argparse

import numpy as np
import pandas as pd

import config as C
from shared_vs_convergence import spearman

X, Y = "shared_prop", "adult_r"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--set", default="slow_chopped")
    p.add_argument("--variant", default="knots_floor")
    p.add_argument("--n", type=int, default=2000)
    a = p.parse_args()
    assert C.GROUP == "kids"

    df = pd.read_csv(C.RESULTS_DIR / f"shared_vs_convergence_to_adults_{a.set}_{a.variant}.csv")
    n0 = len(df)
    df = df[df.ig_ceiling > 0].copy()  # % of a non-positive ceiling has no meaning
    df["all3_negative"] = (df[["ig_S", "ig_M", "ig_X"]] < 0).all(axis=1)
    df.to_csv(C.RESULTS_DIR / f"shared_vs_kid_adult_similarity_segments_{a.set}_{a.variant}.csv", index=False)
    print(f"{n0 - len(df)} segments with ceiling <= 0 dropped; {df.all3_negative.sum()} of {len(df)} all-three-negative")

    rng = np.random.default_rng(0)
    stats = []
    for version, v in [("all", df), ("excl_all3_negative", df[~df.all3_negative])]:
        clips = v.video.unique()
        by_clip = {c: d for c, d in v.groupby("video")}
        for block, d in [("all", v)] + list(v.groupby("block")):
            draws = []
            for _ in range(a.n):
                b = pd.concat([by_clip[c] for c in rng.choice(clips, len(clips))]) if block == "all" else d.iloc[rng.integers(0, len(d), len(d))]
                draws.append(spearman(b[X], b[Y]))
            stats.append(dict(version=version, block=block, n_segments=len(d), rho=spearman(d[X], d[Y]),
                              lo=np.quantile(draws, 0.025), hi=np.quantile(draws, 0.975), ci_unit="clip" if block == "all" else "segment"))
    stats = pd.DataFrame(stats)
    stats.to_csv(C.RESULTS_DIR / f"shared_vs_kid_adult_similarity_stats_{a.set}_{a.variant}.csv", index=False)
    print(stats.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
