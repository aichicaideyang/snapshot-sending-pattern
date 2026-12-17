"""Plot cumulative arrivals for four continuous-trading rounds."""
import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("csv", type=Path, help="Raw CSV for one trading day")
parser.add_argument(
    "--times",
    nargs=4,
    metavar=("T1", "T2", "T3", "T4"),
    help="Four continuous-trading round times to plot",
)
parser.add_argument(
    "--session",
    choices=["continuous", "am", "pm", "all"],
    default="continuous",
    help="Time window used to select rounds (default: continuous)",
)
parser.add_argument(
    "--top-gaps",
    type=int,
    default=8,
    help="Number of largest gaps to mark in each subplot (default: 8)",
)
parser.add_argument("--out", type=Path, default=Path("results"))
args = parser.parse_args()

out = args.out / args.csv.stem / "08_continuous_group_scan"
out.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(
    args.csv,
    usecols=["clock", "time", "stock_id"],
    dtype={"clock": "int64", "time": str, "stock_id": str},
).drop_duplicates(["time", "stock_id"])

if args.session == "continuous":
    in_session = (
        ((df.time >= "09:30:00.000") & (df.time < "11:30:00.000"))
        | ((df.time >= "13:00:00.000") & (df.time < "14:57:00.000"))
    )
elif args.session == "am":
    in_session = (df.time >= "09:30:00.000") & (df.time < "11:30:00.000")
elif args.session == "pm":
    in_session = (df.time >= "13:00:00.000") & (df.time < "14:57:00.000")
else:
    in_session = pd.Series(True, index=df.index)

data = df.loc[in_session]
sizes = data.groupby("time", sort=False).size()

if args.times:
    selected_times = list(args.times)
elif len(sizes):
    selected_times = sorted(sizes.nlargest(4).index)
else:
    raise SystemExit("No rounds found in the selected session.")

rounds = {}
summary_rows = []
gap_rows = []
for time in selected_times:
    g = data.loc[data.time == time].copy()
    g["rank"] = np.arange(1, len(g) + 1)
    g["elapsed_us"] = g.clock - g.clock.iloc[0]
    g["gap_us"] = g.clock.diff()
    rounds[time] = g
    summary_rows.append({
        "time": time,
        "stocks": len(g),
        "duration_us": int(g["elapsed_us"].iloc[-1]),
        "median_gap_us": g["gap_us"].iloc[1:].median(),
        "max_gap_us": g["gap_us"].iloc[1:].max(),
    })
    gap_rows.append(
        g.nlargest(args.top_gaps, "gap_us")
        .assign(time=time)[["time", "rank", "stock_id", "gap_us"]]
    )

summary = pd.DataFrame(summary_rows)
gap_summary = pd.concat(gap_rows, ignore_index=True).sort_values(["time", "rank"])
summary.to_csv(out / "round_summary.csv", index=False)
gap_summary.to_csv(out / "round_gaps.csv", index=False)

fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharey=True, layout="constrained")
for ax, time in zip(axes.flat, selected_times):
    g = rounds[time]
    ax.step(g["elapsed_us"], g["rank"], where="post", color="#126b84", linewidth=1.2)
    for _, row in g.nlargest(args.top_gaps, "gap_us").iterrows():
        ax.axvline(row["elapsed_us"], color="#c45a3c", alpha=0.28, linewidth=0.8)
    ax.set_title(f"{time} | {len(g):,} stocks")
    ax.set_xlabel("Time from first arrival (µs)")
    ax.grid(alpha=0.2)

for ax in axes[:, 0]:
    ax.set_ylabel("Cumulative stocks")
for ax in axes.flat[len(selected_times):]:
    ax.set_visible(False)

fig.savefig(out / "multi_round_arrivals.png", dpi=180)
print(summary.to_string(index=False))
print(f"Saved to {out}")
