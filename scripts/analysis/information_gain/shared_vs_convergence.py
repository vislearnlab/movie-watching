"""
Per segment: the shared part of the all-three model (IG the features explain jointly; partition.py) vs gaze convergence
(calc_gaze_convergence.py: mean_pair_r, or loo_r, averaged over the segment's participants, its own exclusions).
IG_GROUP=kids uses the kids' own IG; --conv adults then pairs it with each kid's similarity to the adult group map
(calc_kid_adult_similarity.py: adult_r) instead of kid-to-kid convergence.
Shared is given in bits, as a proportion of the segment's ceiling, and as a fraction of the all-three model's IG
(segments where all three > MIN_ALL_BITS). For comparison: each model and each unique part (proportion of ceiling), and
the ceiling. Spearman rho across segments, 95% CI from a bootstrap over clips (segments within a clip share content);
within each block, over segments (too few clips per block; Pixar has one).

Output: data/results/information_gain[/<group>]/shared_vs_convergence[_to_adults]_<set>_<variant>.csv (one row per segment)
        data/results/information_gain[/<group>]/shared_vs_convergence[_to_adults]_stats_<set>_<variant>.csv
Usage:  [IG_GROUP=kids] python scripts/analysis/information_gain/shared_vs_convergence.py [--set slow_chopped --variant knots_floor
            --conv self|adults]
"""

import argparse

import numpy as np
import pandas as pd

import config as C
from partition import models_of, partition

CONV_DIR = C.PROJECT_ROOT / "data" / "results" / "gaze_convergence"
MIN_ALL_BITS = 0.05  # shared / all-three only where the all-three model explains something
MEASURES = ["saliency_prop", "motion_prop", "meaning_prop", "all_prop", "shared_prop", "unique_saliency_prop",
            "unique_motion_prop", "unique_meaning_prop", "shared_frac_of_all", "shared_bits", "unique_saliency", "unique_motion",
            "unique_meaning", "ig_ceiling"]  # unique_* without _prop = bits


def spearman(x, y) -> float:
    return pd.Series(x).rank().corr(pd.Series(y).rank())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--set", default="slow_chopped")
    p.add_argument("--variant", default="knots_floor")
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--conv", default="self", choices=["self", "adults"], help="adults: kids only, similarity to the adult group")
    a = p.parse_args()
    assert a.conv == "self" or C.GROUP == "kids"

    models = models_of(C.ALL)
    cols = [f"ig_{m}" for m in models] + ["ig_ceiling"]
    sc = pd.read_parquet(C.CACHE_DIR / f"scores_{a.set}_{a.variant}.parquet").dropna(subset=cols)
    seg = sc.groupby(["video", "seg_idx"])[cols].mean()  # one cell per participant, so participants weigh equally
    parts = pd.DataFrame([partition({m: r[f"ig_{m}"] for m in models}) for _, r in seg.iterrows()], index=seg.index)
    seg = seg.join(parts[["shared", "unique_saliency", "unique_motion", "unique_meaning"]])
    seg = seg.rename(columns={"shared": "shared_bits"}).assign(shared_prop=lambda d: d.shared_bits / d.ig_ceiling,
                                                              n_ig=sc.groupby(["video", "seg_idx"]).size())

    suffix = "" if a.set == "cuts" else f"_{a.set}"
    if a.conv == "self":
        conv = pd.read_csv(CONV_DIR / f"convergence_by_participant_segment{suffix}{'' if C.GROUP == 'adults' else '_' + C.GROUP}.csv")
        conv_cols = ["mean_pair_r", "loo_r"]
    else:
        conv = pd.read_csv(CONV_DIR / f"kid_adult_similarity_by_participant_segment{suffix}.csv")
        conv_cols = ["adult_r"]
    cg = conv.groupby(["video", "seg_idx"]).agg(**{c: (c, "mean") for c in conv_cols}, **{f"{c}_se": (c, "sem") for c in conv_cols},
                                                n_conv=("participant", "size"),
                                                seg_dur_s=("seg_dur_s", "first"))
    df = seg.join(cg, how="inner").reset_index()
    df["block"] = df.video.map(C.BLOCKS)
    df["all_prop"] = df[f"ig_{C.ALL}"] / df.ig_ceiling
    df["shared_frac_of_all"] = (df.shared_bits / df[f"ig_{C.ALL}"]).where(df[f"ig_{C.ALL}"] > MIN_ALL_BITS)
    for f in ["saliency", "motion", "meaning"]:
        df[f"{f}_prop"] = df[f"ig_{C.ABBR[f]}"] / df.ig_ceiling
        df[f"unique_{f}_prop"] = df[f"unique_{f}"] / df.ig_ceiling
    tag = "shared_vs_convergence" + ("" if a.conv == "self" else "_to_adults")
    df.to_csv(C.RESULTS_DIR / f"{tag}_{a.set}_{a.variant}.csv", index=False)

    rng = np.random.default_rng(0)
    clips = df.video.unique()
    by_clip = {c: d for c, d in df.groupby("video")}
    stats = []
    for conv_col in conv_cols:
        for y in MEASURES:
            for block, d in [("all", df)] + list(df.groupby("block")):
                d = d.dropna(subset=[y])
                rho = spearman(d[conv_col], d[y])
                row = dict(convergence=conv_col, measure=y, block=block, n_segments=len(d), rho=rho)
                draws = []
                for _ in range(a.n):
                    if block == "all":
                        b = pd.concat([by_clip[c] for c in rng.choice(clips, len(clips))]).dropna(subset=[y])
                    else:
                        b = d.iloc[rng.integers(0, len(d), len(d))]
                    draws.append(spearman(b[conv_col], b[y]))
                row |= dict(lo=np.quantile(draws, 0.025), hi=np.quantile(draws, 0.975),
                            ci_unit="clip" if block == "all" else "segment")
                stats.append(row)
    stats = pd.DataFrame(stats)
    stats.to_csv(C.RESULTS_DIR / f"{tag}_stats_{a.set}_{a.variant}.csv", index=False)
    print(f"{len(df)} segments ({a.set}, {a.variant})")
    print(stats.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
