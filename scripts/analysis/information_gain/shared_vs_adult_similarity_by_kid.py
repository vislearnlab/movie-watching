"""
Per kid: the shared part of the all-three model (% of the kid's ceiling, and bits: the kid's mean IG per model and
mean ceiling over their segments, then partition.py), from the kids' own IG (--ref kids) or kids scored under the adult
models with the adult-gaze ceiling (--ref adults, kids_adult_reference.py), vs kid-to-adult similarity (mean adult_r over the kid's segments,
calc_kid_adult_similarity.py), with age at session. DOB from data/local_cache/metadata/kid_dob.csv (local only); month-only
DOBs use the 15th; session date from the raw trial_order filename.

Output: data/results/information_gain/kids/shared_vs_adult_similarity_by_kid_<set>_<variant | kids_adultref>.csv
Usage:  IG_GROUP=kids python scripts/analysis/information_gain/shared_vs_adult_similarity_by_kid.py [--set slow_chopped --ref kids|adults]
"""

import argparse
import re

import pandas as pd

import config as C
from partition import models_of, partition

DOB_PATH = C.PROJECT_ROOT / "data" / "local_cache" / "metadata" / "kid_dob.csv"
RAW_DIR = C.PROJECT_ROOT / "data" / "raw" / "kids"
CONV_DIR = C.PROJECT_ROOT / "data" / "results" / "gaze_convergence"
ADULT_CACHE = C.PROJECT_ROOT / "data" / "local_cache" / "information_gain"  # kids_adult_reference.py writes here


def parse_dob(s) -> pd.Timestamp:
    if pd.isna(s):
        return pd.NaT
    parts = s.split("/")
    m, d, y = (parts[0], parts[1], parts[2]) if len(parts) == 3 else (parts[0], "15", parts[1])
    return pd.Timestamp(int(y), int(m), int(d))


def session_dates() -> dict:
    # Folder name = participant ID; date from <id>_<YYYYMMDD>_<time>_trial_order.csv (MWK013's files say MWK0013)
    out = {}
    for d in RAW_DIR.glob("MWK*"):
        f = sorted(d.glob("*_trial_order.csv"))
        if f:
            out[d.name] = pd.Timestamp(re.search(r"_(\d{8})_\d{6}_trial_order", f[-1].name).group(1))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--set", default="slow_chopped")
    p.add_argument("--variant", default="knots_floor")
    p.add_argument("--ref", default="kids", choices=["kids", "adults"])
    a = p.parse_args()
    assert C.GROUP == "kids"
    tag = a.variant if a.ref == "kids" else "kids_adultref"

    models = models_of(C.ALL)
    cols = [f"ig_{m}" for m in models] + ["ig_ceiling"]
    sc = pd.read_parquet((C.CACHE_DIR if a.ref == "kids" else ADULT_CACHE) / f"scores_{a.set}_{tag}.parquet").dropna(subset=cols)
    kid = sc.groupby("participant")[cols].mean()
    parts = pd.DataFrame([partition({m: r[f"ig_{m}"] for m in models}) for _, r in kid.iterrows()], index=kid.index)
    kid = kid.join(parts[["shared", "unique_saliency", "unique_motion", "unique_meaning"]])
    kid["shared_prop"] = kid.shared / kid.ig_ceiling
    kid["n_segments_ig"] = sc.groupby("participant").size()

    suffix = "" if a.set == "cuts" else f"_{a.set}"
    sim = pd.read_csv(CONV_DIR / f"kid_adult_similarity_by_participant_segment{suffix}.csv")
    kid = kid.join(sim.groupby("participant").agg(adult_r=("adult_r", "mean"), adult_r_se=("adult_r", "sem"),
                                                n_segments_sim=("adult_r", "size")), how="inner")

    dob = pd.read_csv(DOB_PATH, dtype=str).set_index("participant").dob.map(parse_dob)
    sess = pd.Series(session_dates())
    kid["session_date"] = sess.reindex(kid.index)
    kid["age_years"] = (kid.session_date - dob.reindex(kid.index)).dt.days / 365.25
    out = C.RESULTS_DIR / f"shared_vs_adult_similarity_by_kid_{a.set}_{tag}.csv"
    kid.reset_index().to_csv(out, index=False)
    known = kid.dropna(subset=["age_years"])
    print(kid[["age_years", "shared_prop", "adult_r", "n_segments_ig", "n_segments_sim"]].round(3).sort_values("age_years").to_string())
    print(f"\n{len(kid)} kids ({len(known)} with age); age by whole year: {known.age_years.astype(int).value_counts().sort_index().to_dict()}")
    print(f"Spearman shared_prop vs adult_r: {kid.shared_prop.rank().corr(kid.adult_r.rank()):.2f}; "
          f"shared bits vs adult_r: {kid.shared.rank().corr(kid.adult_r.rank()):.2f}; "
          f"age vs adult_r: {known.age_years.rank().corr(known.adult_r.rank()):.2f}; "
          f"age vs shared_prop: {known.age_years.rank().corr(known.shared_prop.rank()):.2f}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
