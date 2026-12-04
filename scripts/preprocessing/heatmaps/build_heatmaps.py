"""
Per-participant fixation heat maps on the shared 120-tile grid, one file per participant x video, mirroring the I2MC
fixation layout. Each row is one segment: duration-weighted Gaussian fixation density (closed form, gaze_tiles.py) at
the 120 tile centers, unnormalized, plus n_fix and look_ms. No exclusions -- analyses apply their own.

Segments: cut-to-cut ("cuts"), and the same with slow clips split into N_SUB_SLOW equal parts ("slow_chopped").

Outputs
-------
  {output_dir}/{group}/{pid}_{video}_{code}.csv — columns segment_set, seg_idx, seg_start_s, seg_end_s, n_fix,
      look_ms, tile_000..tile_119. `code` hashes every parameter that changes the maps (including the fixation code and
      the cuts file's contents), so new parameters write new files instead of overwriting.
  {log_dir}/{group}_heatmap_log.csv — one row per run: code, parameters, pids processed.

Usage
-----
    python scripts/preprocessing/heatmaps/build_heatmaps.py
"""

import argparse
import hashlib
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "analysis"))
from staging import FIXATION_CODES, stage  # noqa: E402
from gaze_tiles import build_participant_arrays, closed_form_tile_values  # noqa: E402
from tile_pooling import CENTERS, N_COLS, PATCH_PX  # noqa: E402

CUTS_PATH = PROJECT_ROOT / "annotations" / "scene-cuts" / "all_clips_cuts_frame_corrected.csv"
DURATIONS = {  # ffprobe, same as information_gain/config.py
    "frank_complex": 60.32, "frank_objects": 60.12, "frank_play": 60.92, "pixar_birds": 150.15,
    "sesameindia_1": 60.00, "sesameindia_2": 60.84, "sesameus_1": 60.5605, "sesameus_2": 60.827433,
    "slow_animals": 60.727333, "slow_hands": 60.72, "slow_inanimate": 60.727333, "slow_people": 60.7607,
}
SLOW_CLIPS = {"slow_animals", "slow_hands", "slow_inanimate", "slow_people"}
N_SUB_SLOW = 5
SEGMENT_SETS = ("cuts", "slow_chopped")
TILE_COLS = [f"tile_{i:03d}" for i in range(len(CENTERS))]
CX, CY = CENTERS["center_x"].to_numpy(), CENTERS["center_y"].to_numpy()


def segment_table(cuts: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for segment_set in SEGMENT_SETS:
        for clip, dur in DURATIONS.items():
            bounds = [0.0] + sorted(cuts.loc[cuts.video_name == clip, "cut_time_s"]) + [dur]
            n_sub = N_SUB_SLOW if (segment_set == "slow_chopped" and clip in SLOW_CLIPS) else 1
            seg_idx = 0
            for s0, s1 in zip(bounds[:-1], bounds[1:]):
                if s1 - s0 <= 0:
                    continue
                step = (s1 - s0) / n_sub
                for k in range(n_sub):
                    rows.append(dict(video=clip, segment_set=segment_set, seg_idx=seg_idx,
                                     seg_start_s=s0 + k * step, seg_end_s=s0 + (k + 1) * step))
                    seg_idx += 1
    return pd.DataFrame(rows)


def param_set(fixation_code: str, sigma_px: float, max_fixation_ms: float) -> dict:
    return dict(fixation_code=fixation_code, sigma_px=sigma_px, max_fixation_ms=max_fixation_ms,
                patch_px=PATCH_PX, n_cols=N_COLS, n_tiles=len(CENTERS), n_sub_slow=N_SUB_SLOW,
                segment_sets="+".join(SEGMENT_SETS),
                cuts_sha=hashlib.sha256(CUTS_PATH.read_bytes()).hexdigest()[:8])


def compute_code(params: dict) -> str:
    return hashlib.sha256(",".join(f"{k}={params[k]}" for k in sorted(params)).encode()).hexdigest()[:8]


def heatmap_rows(fix: pd.DataFrame, segs: pd.DataFrame, sigma_px: float) -> pd.DataFrame:
    startT, endT, x, y = build_participant_arrays(fix)[fix.pid.iloc[0]]
    out = []
    for seg in segs.itertuples():
        s_ms, e_ms = seg.seg_start_s * 1000, seg.seg_end_s * 1000
        overlap = np.minimum(endT, e_ms) - np.maximum(startT, s_ms)
        v = closed_form_tile_values(startT, endT, x, y, s_ms, e_ms, sigma_px, CX, CY)
        out.append(dict(segment_set=seg.segment_set, seg_idx=seg.seg_idx, seg_start_s=seg.seg_start_s,
                        seg_end_s=seg.seg_end_s, n_fix=int((overlap > 0).sum()),
                        look_ms=float(overlap.clip(min=0).sum()), **dict(zip(TILE_COLS, v))))
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--fixation_dir", type=Path, default=None, help="default: staged copy of the server fixation files")
    ap.add_argument("--output_dir", type=Path, default=PROJECT_ROOT / "data" / "preprocessed" / "heatmaps")
    ap.add_argument("--log_dir", type=Path, default=PROJECT_ROOT / "data" / "preprocessed" / "log-files")
    ap.add_argument("--fixation_code", default=None, help="default: the group's code in staging.FIXATION_CODES")
    ap.add_argument("--groups", default="adults")
    ap.add_argument("--sigma_px", type=float, default=46.0)
    ap.add_argument("--max_fixation_ms", type=float, default=2000.0, help="drop longer fixations before mapping")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    segs = segment_table(pd.read_csv(CUTS_PATH))
    for group in (g.strip() for g in args.groups.split(",")):
        fixation_code = args.fixation_code or FIXATION_CODES[group]
        params = param_set(fixation_code, args.sigma_px, args.max_fixation_ms)
        code = compute_code(params)
        print(f"[{group}] fixation code {fixation_code} -> heat map code {code}")
        out_dir = args.output_dir / group
        out_dir.mkdir(parents=True, exist_ok=True)
        done = []
        fix_dir = args.fixation_dir / group if args.fixation_dir else stage("fixations", group, fixation_code)
        for path in sorted(fix_dir.glob(f"*_{fixation_code}.csv")):
            pid, video = path.stem.split("_", 1)[0], path.stem.split("_", 1)[1].rsplit("_", 1)[0]
            out = out_dir / f"{pid}_{video}_{code}.csv"
            if (out.exists() and not args.overwrite) or video not in DURATIONS:
                continue
            fix = pd.read_csv(path)
            fix = fix[(fix.endT - fix.startT) <= args.max_fixation_ms]
            if fix.empty:
                continue
            heatmap_rows(fix, segs[segs.video == video], args.sigma_px).to_csv(out, index=False)
            done.append(pid)
        print(f"  [{group}] wrote {len(done)} files for {len(set(done))} participants")
        if done:
            args.log_dir.mkdir(parents=True, exist_ok=True)
            log = args.log_dir / f"{group}_heatmap_log.csv"
            row = pd.DataFrame([dict(timestamp=datetime.now().isoformat(timespec="seconds"), code=code, **params,
                                     n_files=len(done), pids="; ".join(sorted(set(done))))])
            row.to_csv(log, mode="a", header=not log.exists(), index=False)


if __name__ == "__main__":
    main()
