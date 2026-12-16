"""依次运行六个独立实验。额外的单日 CSV 用于实验 06。"""
import argparse
import subprocess
import sys
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("csv")
parser.add_argument("other_days", nargs="*")
parser.add_argument("--gap-us", type=float, default=100)
parser.add_argument("--out", default="results")
args = parser.parse_args()

gap = ["--gap-us", str(args.gap_us)]
experiments = [
    ("01_arrivals.py", []),
    ("02_gaps.py", gap),
    ("03_rank_scatter.py", []),
    ("04_pair_heatmap.py", ["--session", "full"]),
    ("04_pair_heatmap.py", ["--session", "continuous"]),
    ("05_continuous.py", gap),
    ("06_cross_day.py", args.other_days + gap),
]
for script, options in experiments:
    print(f"\n{script} {' '.join(options)}", flush=True)
    path = Path(__file__).with_name(script)
    subprocess.run([sys.executable, path, args.csv, *options, "--out", args.out], check=True)
