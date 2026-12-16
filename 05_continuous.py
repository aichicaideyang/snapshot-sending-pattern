"""Test reference groups for changes in order, interleaving and arrival gaps during continuous trading."""
import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("csv", type=Path, help="Raw CSV for one trading day")
parser.add_argument("--time", help="Round time, e.g. 09:30:00.000 (default: first round with most stocks)")
parser.add_argument("--gap-us", type=float, default=100, help="Gap threshold in microseconds (default: 100)")
parser.add_argument("--cuts", type=int, nargs="+", help="Split after these arrival ranks, e.g. 680 1360")
parser.add_argument("--out", type=Path, default=Path("results"))
args = parser.parse_args()
out = args.out / args.csv.stem / "05_continuous"
out.mkdir(parents=True, exist_ok=True)

# Rows are sorted by clock. Keep the first arrival per stock in each round.
df = pd.read_csv(
    args.csv, usecols=["clock", "time", "stock_id"],
    dtype={"clock": "int64", "time": str, "stock_id": str},
).drop_duplicates(["time", "stock_id"])

sizes = df.groupby("time", sort=False).size()
time = args.time or sizes.idxmax()
g = df.loc[df.time == time].copy().reset_index(drop=True)

# Assign groups by stock_id using one-based arrival ranks for manual cuts.
ref = pd.Index(g.stock_id)
cuts = np.unique(args.cuts) if args.cuts else np.flatnonzero(np.diff(g.clock) > args.gap_us) + 1
group = 1 + np.searchsorted(cuts, np.arange(len(ref)), side="right")
k = int(group[-1])
pd.DataFrame({"stock_id": ref, "rank": np.arange(1, len(ref) + 1), "group": group}).to_csv(
    out / "groups.csv", index=False
)

am = (df.time >= "09:30:00.000") & (df.time < "11:30:00.000")
pm = (df.time >= "13:00:00.000") & (df.time < "14:57:00.000")
# Exclude the reference round from validation, even during continuous trading.
data = df[(am | pm) & df.time.ne(time)]
if data.empty:
    raise SystemExit("No continuous trading rounds remain after excluding the reference round.")
if not data.stock_id.isin(ref).all():
    raise SystemExit("Use --time to select a round covering all stocks seen in continuous trading.")

rows = []
within, between = [], []
tested = np.zeros(k + 1, dtype=int)
inverted = np.zeros_like(tested)
split = np.zeros_like(tested)
for label, current in data.groupby("time", sort=False):
    rank = ref.get_indexer(current.stock_id)
    ids = group[rank]
    change = ids[1:] != ids[:-1]
    blocks = ids[np.r_[True, change]]
    counts = np.bincount(ids, minlength=k + 1)
    repeated = np.bincount(blocks, minlength=k + 1) > 1

    # A stable sort preserves arrival order within each group even when groups interleave.
    order = np.argsort(ids, kind="stable")
    grouped_ids = ids[order]
    same = grouped_ids[1:] == grouped_ids[:-1]
    descents = same & (np.diff(rank[order]) < 0)
    bad = np.unique(grouped_ids[1:][descents])
    tested += counts >= 2
    inverted[bad] += 1
    split += repeated

    gap = np.diff(current.clock.to_numpy())
    within.append(gap[~change])
    between.append(gap[change])
    rows.append({
        "time": label, "session": "am" if label < "12:00" else "pm",
        "stocks": len(ids), "present_groups": np.count_nonzero(counts),
        "tested_groups": (counts >= 2).sum(), "inverted_groups": len(bad),
        "split_groups": repeated.sum(), "descents": descents.sum(),
        "block_order": " ".join(map(str, blocks)),
    })

report = pd.DataFrame(rows)
report.to_csv(out / "rounds.csv", index=False)
pd.DataFrame({"group": np.arange(1, k + 1), "tested_rounds": tested[1:],
              "inverted_rounds": inverted[1:], "split_rounds": split[1:]}).to_csv(
    out / "group_stats.csv", index=False
)
print(f"Reference {time}: {k} candidate groups")
for session, part in report.groupby("session"):
    eligible = part[part.tested_groups > 0]
    multi = eligible[eligible.present_groups > 1]
    print(session, "inverted rounds", (eligible.inverted_groups > 0).sum(), "/", len(eligible),
          "interleaved rounds", (multi.split_groups > 0).sum(), "/", len(multi))

fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
gap_stats = []
for kind, samples in [("within", within), ("between", between)]:
    values = np.concatenate(samples)
    if len(values):
        median, p95 = np.percentile(values, [50, 95])
        gap_stats.append((kind, len(values), median, p95))
        us, freq = np.unique(values, return_counts=True)
        ax.step(np.r_[us[0], us], np.r_[0, freq.cumsum() / len(values)], where="post", label=kind)
stats = pd.DataFrame(gap_stats, columns=["kind", "count", "median_us", "p95_us"])
stats.to_csv(out / "gap_stats.csv", index=False)
print(stats.to_string(index=False))
ax.set(xscale="log", xlabel="Gap between consecutive arrivals (µs)", ylabel="Cumulative fraction",
       title=f"Continuous session   |   {k} candidate groups")
if ax.lines:
    ax.legend()
fig.savefig(out / "gap_cdf.png", dpi=180)
print(out)
