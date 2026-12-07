"""
Per clip: % of segments whose single-feature IG (segment mean over kids) is negative, kids scored against the adult map
(kids_adult_reference.py: kid floor, adult curves refit on the kid floor).

Output: data/results/information_gain/kids/negative_ig_by_clip_<set>_kids_adultref.csv (video, block, feature, n_segments, n_negative, pct_negative)
        data/results/information_gain/kids/negative_ig_all3_by_clip_<set>_kids_adultref.csv (segments negative on all three features)
Usage:  python scripts/analysis/information_gain/negative_ig_by_clip.py [--set slow_chopped]
"""

import argparse

import pandas as pd

import config as C

FEATURES = {"ig_S": "salience", "ig_M": "motion", "ig_X": "semantics"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--set", default="slow_chopped", choices=C.SEGMENT_SETS)
    a = p.parse_args()
    assert C.GROUP == "adults", "run with IG_GROUP=adults (reads the adult cache's kids_adultref scores)"
    s = pd.read_parquet(C.CACHE_DIR / f"scores_{a.set}_kids_adultref.parquet")
    seg = s.groupby(["video", "seg_idx"])[list(FEATURES)].mean().reset_index()
    long = seg.melt(["video", "seg_idx"], list(FEATURES), "feature", "ig").assign(feature=lambda d: d.feature.map(FEATURES))
    out = long.groupby(["video", "feature"]).agg(n_segments=("ig", "size"), n_negative=("ig", lambda x: int((x < 0).sum()))).reset_index()
    out["pct_negative"] = 100 * out.n_negative / out.n_segments
    out.insert(1, "block", out.video.map(C.BLOCKS))
    path = C.RESULTS_DIR / "kids" / f"negative_ig_by_clip_{a.set}_kids_adultref.csv"
    out.to_csv(path, index=False)
    print(out.pivot(index="video", columns="feature", values="pct_negative").round(0).to_string(), f"\n-> {path}")
    all3 = (seg[list(FEATURES)] < 0).all(axis=1).groupby(seg.video).agg(n_segments="size", n_negative="sum").reset_index()
    all3["pct_negative"] = 100 * all3.n_negative / all3.n_segments
    all3.insert(1, "block", all3.video.map(C.BLOCKS))
    path = C.RESULTS_DIR / "kids" / f"negative_ig_all3_by_clip_{a.set}_kids_adultref.csv"
    all3.to_csv(path, index=False)
    print(all3.to_string(index=False), f"\n-> {path}")


if __name__ == "__main__":
    main()
