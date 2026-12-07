"""
Per participant x segment gaze vectors over the 120 tiles, normalized to sum to 1, from the shared per-participant heat
maps (data/preprocessed/heatmaps, build_heatmaps.py) of participants with >= 2 movies. Cached as
gaze_<segment_set>.parquet: group, segment_set, video, seg_idx, participant, n_fix, look_ms, tile_000..tile_119.

Usage: python scripts/analysis/information_gain/load_gaze.py
"""

import sys

import numpy as np
import pandas as pd

import config as C
from segments import segment_table

sys.path.insert(0, str(C.PROJECT_ROOT / "scripts" / "analysis"))
sys.path.insert(0, str(C.PROJECT_ROOT / "scripts" / "preprocessing" / "stimulus_prep"))
from staging import FIXATION_CODES, HEATMAP_CODES, stage  # noqa: E402
from gaze_tiles import eligible_pids, load_video_fixations  # noqa: E402

TILE_COLS = [f"tile_{i:03d}" for i in range(120)]


def load_fixations(clip: str, group: str) -> pd.DataFrame:
    code = FIXATION_CODES[group]
    fixation_dir = stage("fixations", group, code)
    if group == "adults":
        return load_video_fixations(fixation_dir, clip, code)
    fix = pd.concat([pd.read_csv(p) for p in sorted(fixation_dir.glob(f"*_{clip}_{code}.csv"))], ignore_index=True)
    return fix[fix.pid.isin(eligible_pids(fixation_dir, code))]


def build(segment_set: str, group: str = C.GROUP) -> pd.DataFrame:
    hm_code = HEATMAP_CODES[group]
    hm_dir = stage("heatmaps", group, hm_code)
    pids = eligible_pids(hm_dir, hm_code)  # one heat map per fixation file, so same participant rule
    dfs = []
    for path in sorted(hm_dir.glob(f"*_{hm_code}.csv")):
        pid, video = path.stem.split("_", 1)[0], path.stem.split("_", 1)[1].rsplit("_", 1)[0]
        if pid in pids and video in C.CLIPS:
            dfs.append(pd.read_csv(path).query("segment_set == @segment_set").assign(participant=pid, video=video))
    df = pd.concat(dfs, ignore_index=True)
    segs = segment_table(segment_set)
    assert set(zip(df.video, df.seg_idx)) <= set(zip(segs.video, segs.seg_idx))
    total = df[TILE_COLS].sum(axis=1)
    df = df[total > 0].reset_index(drop=True)
    vecs = df[TILE_COLS].to_numpy() / total[total > 0].to_numpy()[:, None]
    meta = df[["video", "seg_idx", "participant", "n_fix", "look_ms"]].assign(group=group, segment_set=segment_set)
    meta = meta[["group", "segment_set", "video", "seg_idx", "participant", "n_fix", "look_ms"]]
    return pd.concat([meta, pd.DataFrame(vecs, columns=TILE_COLS)], axis=1).sort_values(
        ["video", "seg_idx", "participant"], ignore_index=True)


def main():
    C.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for segment_set in C.SEGMENT_SETS:
        df = build(segment_set)
        out = C.CACHE_DIR / f"gaze_{segment_set}.parquet"
        df.to_parquet(out, index=False)
        keep = df.n_fix >= C.MIN_FIXATIONS
        n_cells = df.groupby(["video", "seg_idx"]).ngroups
        print(f"\n{segment_set}: {len(df)} participant x segment cells with gaze, {n_cells} segments -> {out}")
        print(f"  excluded (< {C.MIN_FIXATIONS} fixations): {(~keep).sum()} ({(~keep).mean():.1%})")
        print(f"  look_ms per cell: median {df.look_ms.median():.0f}, IQR {df.look_ms.quantile(.25):.0f}-{df.look_ms.quantile(.75):.0f}")
        print(f"  fixations per cell: median {df.n_fix.median():.0f}")
        assert np.allclose(df[TILE_COLS].sum(axis=1), 1)


if __name__ == "__main__":
    main()
