"""Plot cumulative arrivals for up to four snapshot rounds."""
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
    help="Four round times to plot. With phases, list them in trading phase order.",
)
parser.add_argument(
    "--session",
    choices=["continuous", "am", "pm", "all", "phases"],
    default="continuous",
    help="Use phases for one round per trading phase (default: continuous)",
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
if args.session == "phases":
    out /= "phases"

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

if args.session == "phases":
    phases = [
        ("Opening auction", "09:15:00.000", "09:25:00.000", "both"),
        ("Morning continuous", "09:30:00.000", "11:30:00.000", "left"),
        ("Afternoon continuous", "13:00:00.000", "14:57:00.000", "left"),
        ("Closing auction", "14:57:00.000", "15:00:00.000", "both"),
    ]
    sizes = sizes.sort_index()
    round_times = sizes.index.to_series()
    panels = []
    for i, (phase, start, end, inclusive) in enumerate(phases):
        phase_sizes = sizes[round_times.between(start, end, inclusive=inclusive)]
        if args.times:
            time = args.times[i]
            if time not in phase_sizes.index:
                if i == 0 and time in sizes.index and time < "09:30:00.000":
                    phase = "Pre-open snapshot"
                else:
                    parser.error(f"No {phase.lower()} round at {time}. Check the CSV time labels.")
        elif phase_sizes.empty:
            parser.error(f"No rounds for {phase.lower()} in the CSV ({start} to {end}).")
        else:
            time = phase_sizes.idxmax()
        panels.append((time, phase))
elif args.times:
    panels = [(time, None) for time in args.times]
elif len(sizes):
    panels = [(time, None) for time in sorted(sizes.nlargest(4).index)]
else:
    raise SystemExit("No rounds found in the selected session.")

rounds = {}
summary_rows = []
gap_rows = []
for time, phase in panels:
    g = data.loc[data.time == time].copy()
    if g.empty:
        parser.error(f"No round at {time} in the selected session.")
    g["rank"] = np.arange(1, len(g) + 1)
    g["elapsed_us"] = g.clock - g.clock.iloc[0]
    g["gap_us"] = g.clock.diff()
    rounds[time] = g
    phase_column = {"phase": phase} if phase else {}
    summary_rows.append({
        **phase_column,
        "time": time,
        "stocks": len(g),
        "duration_us": int(g["elapsed_us"].iloc[-1]),
        "median_gap_us": g["gap_us"].iloc[1:].median(),
        "max_gap_us": g["gap_us"].iloc[1:].max(),
    })
    gap_rows.append(
        g.nlargest(args.top_gaps, "gap_us")
        .assign(**phase_column)[[*phase_column, "time", "rank", "stock_id", "gap_us"]]
    )

summary = pd.DataFrame(summary_rows)
gap_summary = pd.concat(gap_rows, ignore_index=True).sort_values(["time", "rank"])
out.mkdir(parents=True, exist_ok=True)
summary.to_csv(out / "round_summary.csv", index=False)
gap_summary.to_csv(out / "round_gaps.csv", index=False)

compare_phases = args.session == "phases"
plot_modes = [("multi_round_arrivals.png", compare_phases)]
if compare_phases:
    plot_modes.append(("multi_round_arrivals_zoomed.png", False))

unit = "ms" if compare_phases else "µs"
microseconds_per_unit = 1000 if compare_phases else 1
for filename, share_x in plot_modes:
    fig, axes = plt.subplots(
        2, 2, figsize=(14, 8), sharex=share_x, sharey=True, layout="constrained"
    )
    for ax, (time, phase) in zip(axes.flat, panels):
        g = rounds[time]
        elapsed = g["elapsed_us"] / microseconds_per_unit
        ax.step(elapsed, g["rank"], where="post", color="#126b84", linewidth=1.2)
        for gap_end_us in g.nlargest(args.top_gaps, "gap_us")["elapsed_us"]:
            ax.axvline(gap_end_us / microseconds_per_unit, color="#c45a3c", alpha=0.28, linewidth=0.8)
        detail = f"{time} | {len(g):,} stocks"
        ax.set_title(f"{phase}\n{detail}" if phase else detail)
        ax.set_xlabel(f"Time from first arrival ({unit})")
        ax.grid(alpha=0.2)

    if compare_phases:
        for ax in axes.flat:
            ax.set_xlim(left=0)
            ax.ticklabel_format(axis="x", style="plain", useOffset=False)
            ax.tick_params(axis="x", labelbottom=True)
    for ax in axes[:, 0]:
        ax.set_ylabel("Cumulative stocks")
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)

    fig.savefig(out / filename, dpi=180)
    plt.close(fig)
print(summary.to_string(index=False))
print(f"Saved to {out}")
