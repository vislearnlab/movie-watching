"""
Copies preprocessed files (fixations, heat maps) from the server into a temp folder under data/local_cache/tmp/,
which is deleted when the run exits -- analyses read only these copies, never the server mount or a persistent cache.
"""

import atexit
import shutil
import tempfile
from functools import cache
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FIXATION_CODES = {"adults": "f329476c", "kids": "adaaf833", "infants": "3c91b8ca"}  # i2mc_fixations.py, per group (METHODS 2026-12-04)
HEATMAP_CODES = {"adults": "35dfef47", "kids": "77cfeb90"}  # build_heatmaps.py on FIXATION_CODES
HEATMAP_CUMULATIVE_CODES = {"adults": "6e81f5a2", "kids": "7effd365"}  # build_heatmaps_cumulative.py, step 0.5 s
PREPROCESSED_DIR = PROJECT_ROOT / "data" / "preprocessed"
TMP_ROOT = PROJECT_ROOT / "data" / "local_cache" / "tmp"


@cache
def stage(step: str, group: str, code: str) -> Path:
    """Local copy of data/preprocessed/<step>/<group>/*_<code>.csv; one copy per run, removed at exit."""
    files = sorted((PREPROCESSED_DIR / step / group).glob(f"*_{code}.csv"))
    assert files, f"no {step} files in {PREPROCESSED_DIR / step / group} for code {code}"
    TMP_ROOT.mkdir(parents=True, exist_ok=True)
    dst = Path(tempfile.mkdtemp(prefix=f"{step}_{group}_{code}_", dir=TMP_ROOT))
    atexit.register(shutil.rmtree, dst, ignore_errors=True)
    for f in files:
        shutil.copyfile(f, dst / f.name)  # copy2 fails on SMB file flags
    print(f"Staged {len(files)} {step} files ({group}, {code}) in {dst}")
    return dst
