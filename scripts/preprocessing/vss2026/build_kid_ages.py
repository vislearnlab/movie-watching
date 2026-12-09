"""
Kid age at session in months, for every kid in data/raw/kids. DOB from data/local_cache/metadata/kid_dob.csv (local only;
month-only DOBs use the 15th, flagged); session date from the raw trial_order filename (as shared_vs_adult_similarity_by_kid.py).
analyzed = in the analyses (>= 2 movies with heat maps). No DOBs or dates are written.

Output: data/preprocessed/vss2026/kid_ages.csv (participant, age_months, dob_month_only, analyzed)
Usage:  python scripts/preprocessing/vss2026/build_kid_ages.py
"""

import re
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "analysis"))
from gaze_tiles import eligible_pids  # noqa: E402
from staging import HEATMAP_CODES, stage  # noqa: E402

DOB_PATH = PROJECT_ROOT / "data" / "local_cache" / "metadata" / "kid_dob.csv"
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "kids"
DAYS_PER_MONTH = 365.25 / 12


def main():
    rows = []
    dobs = pd.read_csv(DOB_PATH, dtype=str).set_index("participant").dob
    analyzed = eligible_pids(stage("heatmaps", "kids", HEATMAP_CODES["kids"]), HEATMAP_CODES["kids"])
    for d in sorted(RAW_DIR.glob("MWK*")):
        f = sorted(d.glob("*_trial_order.csv"))[-1]  # MWK013's files say MWK0013
        session = pd.Timestamp(re.search(r"_(\d{8})_\d{6}_trial_order", f.name).group(1))
        parts = dobs[d.name].split("/")
        m, day, y = (parts[0], parts[1], parts[2]) if len(parts) == 3 else (parts[0], "15", parts[1])
        rows.append(dict(participant=d.name, age_months=round((session - pd.Timestamp(int(y), int(m), int(day))).days / DAYS_PER_MONTH, 2),
                         dob_month_only=len(parts) == 2, analyzed=d.name in analyzed))
    df = pd.DataFrame(rows)
    out = PROJECT_ROOT / "data" / "preprocessed" / "vss2026" / "kid_ages.csv"
    df.to_csv(out, index=False)
    print(df.to_string(index=False), f"\n-> {out}")


if __name__ == "__main__":
    main()
