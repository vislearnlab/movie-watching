"""
Cumulative per-participant fixation heat maps: like build_heatmaps.py, but each segment gets one row per cumulative span
[seg_start, seg_start + t], for t = STEP_S, 2 * STEP_S, ... and the segment's full length (the last row of each segment
equals that segment's row in heatmaps/). Same density, grid, segments and fixation filter as build_heatmaps.py.
No exclusions -- analyses apply their own.

Outputs
-------
  {output_dir}/{group}/{pid}_{video}_{code}.csv — columns segment_set, seg_idx, seg_start_s, seg_end_s, t_s (span length
      from the segment start), n_fix, look_ms, tile_000..tile_119. `code` hashes the build_heatmaps.py parameters plus
      step_s, so new parameters write new files instead of overwriting.
  {log_dir}/{group}_heatmap_cumulative_log.csv — one row per run: code, parameters, pids processed.

Usage
-----
    python scripts/preprocessing/heatmaps/build_heatmaps_cumulative.py --groups adults,kids
"""

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from build_heatmaps import (CUTS_PATH, CX, CY, DURATIONS, FIXATION_CODES, PROJECT_ROOT, TILE_COLS, build_participant_arrays,
                            closed_form_tile_values, compute_code, param_set, segment_table, stage)


def cumulative_rows(fix: pd.DataFrame, segs: pd.DataFrame, sigma_px: float, step_s: float) -> pd.DataFrame:
    startT, endT, x, y = build_participant_arrays(fix)[fix.pid.iloc[0]]
    out = []
    for seg in segs.itertuples():
        dur = seg.seg_end_s - seg.seg_start_s
        s_ms = seg.seg_start_s * 1000
        for t in np.append(np.arange(step_s, dur - 1e-9, step_s), dur):
            e_ms = (seg.seg_start_s + t) * 1000
            overlap = np.minimum(endT, e_ms) - np.maximum(startT, s_ms)
            v = closed_form_tile_values(startT, endT, x, y, s_ms, e_ms, sigma_px, CX, CY)
            out.append(dict(segment_set=seg.segment_set, seg_idx=seg.seg_idx, seg_start_s=seg.seg_start_s,
                            seg_end_s=seg.seg_end_s, t_s=round(t, 6), n_fix=int((overlap > 0).sum()),
                            look_ms=float(overlap.clip(min=0).sum()), **dict(zip(TILE_COLS, v))))
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--output_dir", type=Path, default=PROJECT_ROOT / "data" / "preprocessed" / "heatmaps_cumulative")
    ap.add_argument("--log_dir", type=Path, default=PROJECT_ROOT / "data" / "preprocessed" / "log-files")
    ap.add_argument("--groups", default="adults")
    ap.add_argument("--sigma_px", type=float, default=46.0)
    ap.add_argument("--max_fixation_ms", type=float, default=2000.0, help="drop longer fixations before mapping")
    ap.add_argument("--step_s", type=float, default=0.5)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    segs = segment_table(pd.read_csv(CUTS_PATH))
    for group in (g.strip() for g in args.groups.split(",")):
        fixation_code = FIXATION_CODES[group]
        params = dict(param_set(fixation_code, args.sigma_px, args.max_fixation_ms), step_s=args.step_s)
        code = compute_code(params)
        print(f"[{group}] fixation code {fixation_code} -> cumulative heat map code {code}")
        out_dir = args.output_dir / group
        out_dir.mkdir(parents=True, exist_ok=True)
        done = []
        for path in sorted(stage("fixations", group, fixation_code).glob(f"*_{fixation_code}.csv")):
            pid, video = path.stem.split("_", 1)[0], path.stem.split("_", 1)[1].rsplit("_", 1)[0]
            out = out_dir / f"{pid}_{video}_{code}.csv"
            if (out.exists() and not args.overwrite) or video not in DURATIONS:
                continue
            fix = pd.read_csv(path)
            fix = fix[(fix.endT - fix.startT) <= args.max_fixation_ms]
            if fix.empty:
                continue
            cumulative_rows(fix, segs[segs.video == video], args.sigma_px, args.step_s).to_csv(out, index=False)
            done.append(pid)
        print(f"  [{group}] wrote {len(done)} files for {len(set(done))} participants")
        if done:
            args.log_dir.mkdir(parents=True, exist_ok=True)
            log = args.log_dir / f"{group}_heatmap_cumulative_log.csv"
            row = pd.DataFrame([dict(timestamp=datetime.now().isoformat(timespec="seconds"), code=code, **params,
                                     n_files=len(done), pids="; ".join(sorted(set(done))))])
            row.to_csv(log, mode="a", header=not log.exists(), index=False)


if __name__ == "__main__":
    main()
