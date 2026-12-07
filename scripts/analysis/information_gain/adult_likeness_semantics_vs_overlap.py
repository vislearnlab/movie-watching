"""
What makes kids' gaze adult-like: semantics, salience, or the semantics-salience overlap? Per segment, the adults' IG (participant-
equal group average) split over salience and semantics only: unique semantics = IG(SX) - IG(S), unique salience =
IG(SX) - IG(X), overlap = IG(S) + IG(X) - IG(SX); each as a proportion of the adult ceiling. Outcome: kid-to-adult
similarity (mean adult_r over kids, calc_kid_adult_similarity.py). Standardized coefficients with clip intercepts (within-
clip effects), each part alone ("alone") and all three together ("joint"; unique salience r = -.8 with the others). 95% CI: bootstrap over
clips (all blocks) or segments (within a block; too few clips, Pixar has one).

Output: data/results/information_gain/kids/adult_likeness_semantics_vs_overlap_<set>_<variant>.csv (per segment)
        data/results/information_gain/kids/adult_likeness_semantics_vs_overlap_coefs_<set>_<variant>.csv
Usage:  python scripts/analysis/information_gain/adult_likeness_semantics_vs_overlap.py [--set slow_chopped --variant knots_floor]
"""

import argparse

import numpy as np
import pandas as pd

import config as C

CONV_DIR = C.PROJECT_ROOT / "data" / "results" / "gaze_convergence"
OUT_DIR = C.PROJECT_ROOT / "data" / "results" / "information_gain" / "kids"
PREDICTORS = ["unique_semantics", "overlap", "unique_salience"]


def zscore(x):
    return (x - x.mean()) / x.std()


def fit(d: pd.DataFrame, preds: list) -> np.ndarray:
    # Standardized within the rows used; clip dummies absorb clip means.
    X = np.column_stack([zscore(d[p]) for p in preds] + [pd.get_dummies(d.video).to_numpy(float)])
    return np.linalg.lstsq(X, zscore(d.adult_r).to_numpy(), rcond=None)[0][:len(preds)]


def coefs(d: pd.DataFrame) -> np.ndarray:
    # Alone (one fit per part), then joint
    return np.concatenate([[fit(d, [p])[0] for p in PREDICTORS], fit(d, PREDICTORS)])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--set", default="slow_chopped")
    p.add_argument("--variant", default="knots_floor")
    p.add_argument("--n", type=int, default=2000)
    a = p.parse_args()
    assert C.GROUP == "adults"

    cols = ["ig_S", "ig_X", "ig_SX", "ig_ceiling"]
    sc = pd.read_parquet(C.CACHE_DIR / f"scores_{a.set}_{a.variant}.parquet").dropna(subset=cols)
    seg = sc.groupby(["video", "seg_idx"])[cols].mean()  # one cell per participant, so participants weigh equally
    seg["unique_semantics"] = (seg.ig_SX - seg.ig_S) / seg.ig_ceiling
    seg["unique_salience"] = (seg.ig_SX - seg.ig_X) / seg.ig_ceiling
    seg["overlap"] = (seg.ig_S + seg.ig_X - seg.ig_SX) / seg.ig_ceiling
    seg["semantics_prop"] = seg.ig_X / seg.ig_ceiling

    suffix = "" if a.set == "cuts" else f"_{a.set}"
    sim = pd.read_csv(CONV_DIR / f"kid_adult_similarity_by_participant_segment{suffix}.csv")
    df = seg.join(sim.groupby(["video", "seg_idx"]).agg(adult_r=("adult_r", "mean"), n_kids=("participant", "size"),
                                                        seg_dur_s=("seg_dur_s", "first")), how="inner").reset_index()
    df["block"] = df.video.map(C.BLOCKS)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / f"adult_likeness_semantics_vs_overlap_{a.set}_{a.variant}.csv", index=False)

    rng = np.random.default_rng(0)
    rows = []
    for block, d in [("all", df)] + list(df.groupby("block")):
        est = coefs(d)
        if block == "all":
            by_clip = {c: g for c, g in d.groupby("video")}
            clips = list(by_clip)
            draws = []
            for _ in range(a.n):  # resampled clips relabeled so a clip drawn twice gets two intercepts
                b = pd.concat([by_clip[c].assign(video=f"{c}#{i}") for i, c in enumerate(rng.choice(clips, len(clips)))])
                draws.append(coefs(b))
        else:
            draws = [coefs(d.iloc[rng.integers(0, len(d), len(d))]) for _ in range(a.n)]
        draws = np.array(draws)
        for i, (kind, pred) in enumerate([(k, q) for k in ("alone", "joint") for q in PREDICTORS]):
            rows.append(dict(block=block, kind=kind, predictor=pred, beta=est[i], lo=np.quantile(draws[:, i], 0.025),
                             hi=np.quantile(draws[:, i], 0.975), n_segments=len(d), n_clips=d.video.nunique(),
                             ci_unit="clip" if block == "all" else "segment"))
    res = pd.DataFrame(rows)
    res.to_csv(OUT_DIR / f"adult_likeness_semantics_vs_overlap_coefs_{a.set}_{a.variant}.csv", index=False)
    print(f"{len(df)} segments; predictor correlations:\n{df[PREDICTORS].corr().round(2)}")
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
