"""
Build the behavioral CSVs (rawBehAll.csv, NoNanBehAll.csv) from the task logs with
utils.data_utils.build_behavior_dataframe().

Reads the task logs under PROJECT_DATA_DIR and randomGroupLabel.csv in
PROJECT_BEH_ALL_DATA_DIR (shared input, read only), and writes to --out-dir
(default SCRATCH_BEH_ALL_DATA_DIR, i.e. SCRATCH_RAW_BEH_ALL_FILE and
SCRATCH_NoNAN_BEH_ALL_FILE). It refuses to write into the shared input folder.

Prints, per participant, the sessions and runs found and the largest number of
trials in a block (at most 42); a participant with one session, or a block with
more trials, points to a session label problem like that of sub-088.

Run from anywhere:
    .venv/bin/python behavior/build_beh_csv.py
    .venv/bin/python behavior/build_beh_csv.py --out-dir /some/other/folder
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")  # utils imports matplotlib; no display needed
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, behavior/ is one level down

import pandas as pd

from utils.config import PROJECT_BEH_ALL_DATA_DIR, PROJECT_DATA_DIR, SCRATCH_BEH_ALL_DATA_DIR
from utils.data_utils import build_behavior_dataframe

TRIALS_PER_BLOCK = 42


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", default=SCRATCH_BEH_ALL_DATA_DIR,
                        help=f"Output folder (default: {SCRATCH_BEH_ALL_DATA_DIR})")
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    if out_dir == Path(PROJECT_BEH_ALL_DATA_DIR).resolve():
        sys.exit(f"Refusing to write into the shared input folder {PROJECT_BEH_ALL_DATA_DIR}; choose another --out-dir")
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_file, nonan_file = out_dir / "rawBehAll.csv", out_dir / "NoNanBehAll.csv"

    print(f"pandas {pd.__version__}")
    print(f"Task logs:  {PROJECT_DATA_DIR}")
    print(f"Writing:    {raw_file}\n            {nonan_file}")
    build_behavior_dataframe(raw_outfile=str(raw_file), cleaned_outfile=str(nonan_file))

    beh = pd.read_csv(nonan_file)
    per_block = beh.groupby(["sub_ID", "session", "run", "block"]).size()
    summary = pd.DataFrame({
        "sessions": beh.groupby("sub_ID")["session"].agg(lambda s: ",".join(map(str, sorted(s.unique())))),
        "runs": beh.groupby("sub_ID").apply(lambda g: g[["session", "run"]].drop_duplicates().shape[0],
                                            include_groups=False),
        "max_trials_per_block": per_block.groupby("sub_ID").max(),
    })
    print(f"\n{len(beh)} trials of {beh['sub_ID'].nunique()} participants in {nonan_file.name}:")
    print(summary.to_string())
    too_many = summary[summary["max_trials_per_block"] > TRIALS_PER_BLOCK]
    if not too_many.empty:
        print(f"\nWARNING: more than {TRIALS_PER_BLOCK} trials in a block (sessions merged?): "
              f"{', '.join(too_many.index)}")


if __name__ == "__main__":
    main()
