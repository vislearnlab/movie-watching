"""
Kids scored against the adult gaze map, over the kids' own floor. Floor = kid floor (IG_GROUP=kids baseline.py).
Ceiling = (1 - lam_c) * mean adult gaze in the segment + lam_c * kid floor_c, lam_c chosen on kids by inner
leave-one-clip-out (as ceiling.py). Feature curves refit on adult gaze with the kid floor underneath (feature_models.run,
suffix _kidfloor). Kid cells: >= 3 fixations, no trial exclusions.
Run with IG_GROUP=adults after the adult and IG_GROUP=kids pipelines.

Output: predictions_/curves_<set>_knots_floor_kidfloor.parquet, scores_<set>_kids_adultref.parquet (cache);
        summary_, plotdata_*_<set>_kids_adultref.csv (results)

Usage: python scripts/analysis/information_gain/kids_adult_reference.py [--segment-set cuts]
"""

import argparse

import numpy as np
import pandas as pd

import ceiling
import config as C
import feature_models
from common import TILE_COLS, clip_sums, load_gaze as load_adult_gaze, log_lik
from partition import summarize
from plot_data import export
from scoring import ABBR, MODELS

KIDS_CACHE = C.CACHE_DIR / "kids"


def main():
    assert C.GROUP == "adults", "run with IG_GROUP=adults"
    p = argparse.ArgumentParser()
    p.add_argument("--segment-set", default="cuts", choices=C.SEGMENT_SETS)
    ss = p.parse_args().segment_set

    kids = pd.read_parquet(KIDS_CACHE / f"gaze_{ss}.parquet")
    kids = kids[kids.n_fix >= C.MIN_FIXATIONS].reset_index(drop=True)
    print(f"kids: {kids.participant.nunique()} participants, {len(kids)} cells")
    floors = pd.read_parquet(KIDS_CACHE / f"floor_{ss}.parquet").set_index("video")
    sums, counts = clip_sums(kids)

    feature_models.run(ss, "knots_floor", np.random.default_rng(C.RNG_SEED), suffix="_kidfloor",
                       floor_gaze=kids, floors=floors)
    preds = pd.read_parquet(C.CACHE_DIR / f"predictions_{ss}_knots_floor_kidfloor.parquet")
    q = {(r.video, r.seg_idx, ABBR[r.feature], r.shuffled): np.array([getattr(r, t) for t in TILE_COLS])
         for r in preds.itertuples()}

    adults = load_adult_gaze(ss).merge(pd.read_parquet(C.CACHE_DIR / f"ceiling_{ss}.parquet")[["video", "seg_idx", "participant"]])
    adult_mean = {k: g[TILE_COLS].to_numpy().mean(0) for k, g in adults.groupby(["video", "seg_idx"])}
    blocks = []
    for (clip, seg), g in kids.groupby(["video", "seg_idx"]):
        if (clip, seg) in adult_mean:
            G = g[TILE_COLS].to_numpy()
            blocks.append(dict(video=clip, seg_idx=seg, rows=g.drop(columns=TILE_COLS), G=G,
                               others=np.broadcast_to(adult_mean[(clip, seg)], G.shape)))

    out = []
    for clip in C.CLIPS:
        lam = ceiling.choose_lam(blocks, sums, counts, clip, floors.loc[clip, "eps"])
        floor = floors.loc[clip, TILE_COLS].to_numpy(dtype=float)
        print(f"  {clip:15s} lam={lam:.3f}")
        for b in (b for b in blocks if b["video"] == clip):
            G, seg = b["G"], b["seg_idx"]
            ll_floor = log_lik(G, np.broadcast_to(floor, G.shape))
            row = b["rows"][["video", "seg_idx", "participant", "n_fix", "look_ms"]].assign(
                lam=lam, ig_ceiling=log_lik(G, (1 - lam) * b["others"] + lam * floor) - ll_floor)
            for name, parts in MODELS.items():
                if all((clip, seg, m, False) in q for m in parts):
                    mix = np.mean([q[(clip, seg, m, False)] for m in parts], axis=0)
                    row[f"ig_{name}"] = log_lik(G, np.broadcast_to(mix, G.shape)) - ll_floor
            for m in C.ALL:
                if (clip, seg, m, True) in q:
                    row[f"ig_{m}_shuffled"] = log_lik(G, np.broadcast_to(q[(clip, seg, m, True)], G.shape)) - ll_floor
            out.append(row)
    df = pd.concat(out, ignore_index=True)

    df.to_parquet(C.CACHE_DIR / f"scores_{ss}_kids_adultref.parquet", index=False)
    for suffix, (feats, clips) in C.SUBSETS.items():
        s = pd.Series(summarize(df, feats, clips))
        s.to_frame("value").to_csv(C.RESULTS_DIR / f"summary_{ss}_kids_adultref{suffix}.csv")
        print(s.round(4).to_string())
        export(df, ss, C.RESULTS_DIR, f"{ss}_kids_adultref{suffix}", feats=feats, clips=clips)  # plot_information_gain.R --group kids-adultref


if __name__ == "__main__":
    main()
