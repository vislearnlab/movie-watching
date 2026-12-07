"""
IG by time since cut: each cut segment (not a clip's first, which starts at clip onset) split into full 500 ms windows
from the cut. The main cuts models (floor, fitted curves per held-out clip) are evaluated unchanged on each window's
features; the ceiling is rebuilt per window from the other viewers' gaze in it (ceiling.build, lam by inner CV). Cells:
the main analysis's trials, >= 1 fixation in the window. Per window position: group-average proportions of ceiling and
the unique/shared partition, 95% CI from a segment bootstrap (cut segments resampled within the position).

Output: data/results/information_gain/time_since_cut_cuts_<variant>.csv
        (window, t_start_s, t_end_s, quantity, estimate, lo, hi, n_segments, n_participants)
Usage:  python scripts/analysis/information_gain/time_since_cut.py [--variant knots_floor --window 0.5 --n 2000]
"""

import argparse
import sys

import numpy as np
import pandas as pd

import ceiling
import config as C
import load_features
from common import TILE_COLS, load_gaze, log_lik
from feature_models import VARIANTS, basis
from load_gaze import load_fixations
from partition import models_of, partition
from segments import segment_table

sys.path.insert(0, str(C.PROJECT_ROOT / "scripts" / "analysis"))
from gaze_tiles import build_participant_arrays, closed_form_tile_values  # noqa: E402
from tile_pooling import CENTERS  # noqa: E402

CX, CY = CENTERS["center_x"].to_numpy(), CENTERS["center_y"].to_numpy()
MIN_SEGMENTS = 20  # window positions with fewer cut segments are not reported


def window_table(win_s: float) -> pd.DataFrame:
    rows = []
    for s in segment_table("cuts").query("seg_start_s > 0").itertuples():
        for k in range(int((s.seg_end_s - s.seg_start_s) // win_s)):
            rows.append(dict(video=s.video, cut_seg=s.seg_idx, window=k,
                             seg_start_s=s.seg_start_s + k * win_s, seg_end_s=s.seg_start_s + (k + 1) * win_s))
    w = pd.DataFrame(rows)
    w["seg_idx"] = w.groupby("video").cumcount()  # window id within clip, so downstream code treats windows as segments
    return w


def window_gaze(wins: pd.DataFrame, trials: set) -> pd.DataFrame:
    rows, vecs = [], []
    for clip, wc in wins.groupby("video"):
        fix = load_fixations(clip, C.GROUP)
        fix = fix[(fix.endT - fix.startT) <= C.MAX_FIXATION_MS]
        arrays = {p: a for p, a in build_participant_arrays(fix).items() if (clip, p) in trials}
        for w in wc.itertuples():
            s_ms, e_ms = w.seg_start_s * 1000, w.seg_end_s * 1000
            for pid, (startT, endT, x, y) in sorted(arrays.items()):
                v = closed_form_tile_values(startT, endT, x, y, s_ms, e_ms, C.SIGMA_PX, CX, CY)
                if v.sum() <= 0:
                    continue
                n_fix = int(((np.minimum(endT, e_ms) - np.maximum(startT, s_ms)) > 0).sum())
                rows.append(dict(video=clip, seg_idx=w.seg_idx, participant=pid, n_fix=n_fix))
                vecs.append(v / v.sum())
    return pd.concat([pd.DataFrame(rows), pd.DataFrame(np.array(vecs), columns=TILE_COLS)], axis=1)


def window_features(wins: pd.DataFrame) -> pd.DataFrame:
    # Raw window features, scaled with the main cuts corpus min/max so the fitted curves apply unchanged.
    raw = load_features.build("cuts", wins)
    ref = pd.read_csv(C.CACHE_DIR / "features_cuts.csv")
    mm = lambda x, r: (x - r.min()) / (r.max() - r.min())
    avg_ref = (mm(ref.meaning_fine, ref.meaning_fine) + mm(ref.meaning_coarse, ref.meaning_coarse)) / 2
    avg = (mm(raw.meaning_fine, ref.meaning_fine) + mm(raw.meaning_coarse, ref.meaning_coarse)) / 2
    return raw.assign(saliency=mm(raw.saliency_raw, ref.saliency_raw), motion=mm(raw.motion_raw, ref.motion_raw),
                      meaning=mm(avg, avg_ref))


def score(gaze, feats, variant) -> pd.DataFrame:
    nonlin, beta = VARIANTS[variant]
    assert nonlin == "knots"
    floors = pd.read_parquet(C.CACHE_DIR / "floor_cuts.parquet").set_index("video")
    curves = pd.read_parquet(C.CACHE_DIR / f"curves_cuts_{variant}.parquet").set_index(["held_out", "feature"])
    knot_cols = [c for c in curves.columns if c.startswith("k")]
    ceil = ceiling.build("cuts", gaze, floors)
    gaze = gaze.merge(ceil[["video", "seg_idx", "participant"]])
    fx = {(k, f): g.sort_values("tile")[f].to_numpy() for k, g in feats.groupby(["video", "seg_idx"]) for f in C.FEATURES}
    out = []
    for (clip, seg), g in gaze.groupby(["video", "seg_idx"]):
        G = g[TILE_COLS].to_numpy()
        floor = floors.loc[clip, TILE_COLS].to_numpy(dtype=float)
        ll_floor = log_lik(G, np.broadcast_to(floor, G.shape))
        q = {}
        for f in C.FEATURES:
            x = fx[((clip, seg), f)]
            if np.isnan(x).any():
                continue
            v = curves.loc[(clip, f), knot_cols].to_numpy(dtype=float)
            p = (basis(x, len(v)) @ v) * floor ** beta
            p = np.maximum(p / p.sum(), 1e-12)
            q[C.ABBR[f]] = p / p.sum()
        row = g[["video", "seg_idx", "participant"]].copy()
        for m in models_of(C.ALL):
            if all(a in q for a in m):
                mix = np.mean([q[a] for a in m], axis=0)
                row[f"ig_{m}"] = log_lik(G, np.broadcast_to(mix, G.shape)) - ll_floor
        out.append(row)
    return ceil.merge(pd.concat(out, ignore_index=True), on=["video", "seg_idx", "participant"])


def values(rows: pd.DataFrame, cols: list, models: list) -> dict:
    g = rows.groupby("participant")[cols].mean().mean()  # within participant, then across participants
    ig = {m: g[f"ig_{m}"] for m in models}
    out = {f"prop_{m}": ig[m] / g.ig_ceiling for m in models} | {"ceiling_bits": g.ig_ceiling}
    return out | {k: v / g.ig_ceiling for k, v in partition(ig, C.ALL).items() if not k.startswith("common_")}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", default="knots_floor")
    p.add_argument("--window", type=float, default=0.5)
    p.add_argument("--n", type=int, default=2000)
    a = p.parse_args()

    main_cells = load_gaze("cuts")  # n_fix >= 3 and excluded trials already applied
    trials = set(zip(main_cells.video, main_cells.participant))
    wins = window_table(a.window)
    gaze = window_gaze(wins, trials)
    feats = window_features(wins)
    df = score(gaze, feats, a.variant).merge(wins[["video", "seg_idx", "cut_seg", "window"]])
    df["segment"] = df.video + "_" + df.cut_seg.astype(str)

    models = models_of(C.ALL)
    cols = [f"ig_{m}" for m in models] + ["ig_ceiling"]
    df = df.dropna(subset=cols)
    rng = np.random.default_rng(0)
    out = []
    for k, d in df.groupby("window"):
        groups = {s: g[["participant"] + cols] for s, g in d.groupby("segment")}
        if len(groups) < MIN_SEGMENTS:
            continue
        keys = list(groups)
        est = values(d, cols, models)
        draws = pd.DataFrame([values(pd.concat([groups[keys[i]] for i in rng.integers(0, len(keys), len(keys))]), cols, models)
                              for _ in range(a.n)])
        out.append(pd.DataFrame(dict(window=k, t_start_s=k * a.window, t_end_s=(k + 1) * a.window, quantity=list(est),
                                     estimate=list(est.values()), lo=draws.quantile(0.025).to_numpy(),
                                     hi=draws.quantile(0.975).to_numpy(), n_segments=len(keys),
                                     n_participants=d.participant.nunique())))
        print(f"window {k} ({k * a.window:.1f}-{(k + 1) * a.window:.1f} s): {len(keys)} segments, {len(d)} cells, "
              f"ceiling {est['ceiling_bits']:.3f} bits, all three {100 * est['prop_' + C.ALL]:.1f}%")
    res = pd.concat(out, ignore_index=True)
    path = C.RESULTS_DIR / f"time_since_cut_cuts_{a.variant}.csv"
    res.to_csv(path, index=False)
    print(f"-> {path}")


if __name__ == "__main__":
    main()
