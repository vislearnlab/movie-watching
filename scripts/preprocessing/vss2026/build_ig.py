"""
Information gain per participant x segment x model, in bits, long format. Adults: adults' own pipeline (adult floor,
adult ceiling; knots_floor). Kids: kids scored against the adult map (kid floor, adult curves refit on the kid floor,
adult ceiling; kids_adult_reference.py). Models: semantics, salience, motion, and the partition of the all-three model
(shared, unique semantics/salience/motion; partition.py). ig_ceiling on every row, so IG explained at any level =
mean ig_bits / mean ig_ceiling over the same rows. Drops each group's all-three-negative segments (segment-mean
salience, motion and semantics IG all < 0), per segment set.
Reads the IG pipeline's score caches (data/local_cache/information_gain/scores_<set>_{knots_floor,kids_adultref}.parquet).

Output: data/preprocessed/vss2026/ig_bysegment.csv (group, participant, video, segment_set, seg_idx, model, ig_bits, ig_ceiling)
Usage:  python scripts/preprocessing/vss2026/build_ig.py
"""

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CACHE = PROJECT_ROOT / "data" / "local_cache" / "information_gain"
SOURCES = {"adults": "knots_floor", "kids": "kids_adultref"}
COLS = ["ig_S", "ig_M", "ig_X", "ig_SM", "ig_SX", "ig_MX", "ig_SMX", "ig_ceiling"]
MODELS = ["semantics", "salience", "motion", "shared", "unique semantics", "unique salience", "unique motion"]


def main():
    out = []
    for group, variant in SOURCES.items():
        for segment_set in ("cuts", "slow_chopped"):
            d = pd.read_parquet(CACHE / f"scores_{segment_set}_{variant}.parquet").dropna(subset=COLS)
            neg = d.groupby(["video", "seg_idx"])[["ig_S", "ig_M", "ig_X"]].mean().lt(0).all(axis=1)
            d = d.set_index(["video", "seg_idx"]).drop(neg.index[neg]).reset_index()
            print(f"{group} {segment_set}: dropped {neg.sum()} of {len(neg)} all-three-negative segments")
            d["semantics"], d["salience"], d["motion"] = d.ig_X, d.ig_S, d.ig_M
            d["unique semantics"], d["unique salience"], d["unique motion"] = d.ig_SMX - d.ig_SM, d.ig_SMX - d.ig_MX, d.ig_SMX - d.ig_SX
            d["shared"] = d.ig_SMX - d[["unique semantics", "unique salience", "unique motion"]].sum(axis=1)
            out.append(d.melt(id_vars=["participant", "video", "seg_idx", "ig_ceiling"], value_vars=MODELS,
                              var_name="model", value_name="ig_bits").assign(group=group, segment_set=segment_set))
    df = pd.concat(out, ignore_index=True)[["group", "participant", "video", "segment_set", "seg_idx", "model", "ig_bits", "ig_ceiling"]]
    df["model"] = pd.Categorical(df.model, MODELS)
    df = df.sort_values(["group", "participant", "video", "segment_set", "seg_idx", "model"])
    path = PROJECT_ROOT / "data" / "preprocessed" / "vss2026" / "ig_bysegment.csv"
    df.to_csv(path, index=False)
    print(df.groupby(["group", "segment_set"], observed=True).agg(participants=("participant", "nunique"),
          segments=("seg_idx", "size")).assign(segments=lambda x: x.segments // len(MODELS)).to_string(), f"\n-> {path}")


if __name__ == "__main__":
    main()
