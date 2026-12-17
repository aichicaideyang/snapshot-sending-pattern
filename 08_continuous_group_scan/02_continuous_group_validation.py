"""Count and validate candidate groups independently in continuous-trading rounds."""
import argparse
from math import comb
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def continuous_mask(time):
    return (
        (time >= "09:30:00.000") & (time < "11:30:00.000")
    ) | (
        (time >= "13:00:00.000") & (time < "14:57:00.000")
    )


def prepare_round(frame):
    result = frame.copy()
    result["rank"] = np.arange(1, len(result) + 1)
    result["gap_us"] = result.clock.diff()
    return result


def make_groups(frame, threshold_us):
    result = frame.copy()
    result["group"] = (
        result["gap_us"].gt(threshold_us).fillna(False).cumsum().astype(int) + 1
    )
    return result


def pair_count(sizes):
    return int(sum(comb(int(size), 2) for size in sizes))


def compare_membership(reference, current):
    ref = reference[["stock_id", "group", "rank"]].rename(
        columns={"group": "reference_group", "rank": "reference_rank"}
    )
    cur = current[["stock_id", "group", "rank"]].rename(
        columns={"group": "current_group", "rank": "current_rank"}
    )
    common = ref.merge(cur, on="stock_id", how="inner")
    n = len(common)
    total_pairs = comb(n, 2)
    result = {
        "common_stocks": n,
        "current_groups": current["group"].nunique(),
        "membership_jaccard": np.nan,
        "membership_agreement": np.nan,
        "tested_groups": 0,
        "order_ok_groups": 0,
        "order_ok_fraction": np.nan,
        "split_reference_groups": np.nan,
        "mixed_current_groups": np.nan,
    }
    if n < 2:
        return result

    overlap = pd.crosstab(
        common["reference_group"], common["current_group"]
    ).to_numpy()
    reference_same = pair_count(common.groupby("reference_group").size())
    current_same = pair_count(common.groupby("current_group").size())
    intersection = pair_count(overlap.ravel())
    union = reference_same + current_same - intersection
    both_different = total_pairs - reference_same - current_same + intersection

    result["membership_jaccard"] = intersection / union if union else 1.0
    result["membership_agreement"] = (
        (intersection + both_different) / total_pairs
    )
    result["split_reference_groups"] = int(
        (common.groupby("reference_group")["current_group"].nunique() > 1).sum()
    )
    result["mixed_current_groups"] = int(
        (common.groupby("current_group")["reference_group"].nunique() > 1).sum()
    )

    for _, group in common.groupby("reference_group", sort=False):
        if len(group) >= 2:
            result["tested_groups"] += 1
            order = group.sort_values("reference_rank")["current_rank"].to_numpy()
            if np.count_nonzero(np.diff(order) < 0) == 0:
                result["order_ok_groups"] += 1

    if result["tested_groups"]:
        result["order_ok_fraction"] = (
            result["order_ok_groups"] / result["tested_groups"]
        )
    return result


def choose_reference_time(rounds, threshold_us, requested_time):
    if requested_time:
        return requested_time
    group_counts = {
        time: make_groups(frame, threshold_us)["group"].nunique()
        for time, frame in rounds.items()
    }
    return max(
        group_counts,
        key=lambda time: (group_counts[time], len(rounds[time])),
    )


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("csv", type=Path, help="Raw CSV for one trading day")
parser.add_argument(
    "--reference-time",
    help="Continuous-trading round used as the reference",
)
parser.add_argument(
    "--thresholds",
    type=float,
    nargs="+",
    default=[25, 50, 100, 200, 500, 1000],
    help="Gap thresholds to scan in microseconds",
)
parser.add_argument(
    "--gap-us",
    type=float,
    default=100,
    help="Threshold used for the detailed output (default: 100)",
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

data = df.loc[continuous_mask(df.time)]
sizes = data.groupby("time", sort=False).size()
if sizes.empty:
    raise SystemExit("No continuous-trading rounds found.")

rounds = {time: prepare_round(g) for time, g in data.groupby("time", sort=False)}

all_gaps = pd.concat(
    [frame["gap_us"].iloc[1:] for frame in rounds.values()],
    ignore_index=True,
)
positive_gaps = all_gaps[all_gaps > 0]
fig_gap, ax_gap = plt.subplots(figsize=(9, 4), layout="constrained")
bins = np.logspace(
    np.log10(positive_gaps.min()), np.log10(positive_gaps.max()), 60
)
ax_gap.hist(positive_gaps, bins=bins, color="#126b84", alpha=0.85)
ax_gap.set_xscale("log")
ax_gap.set_xlabel("Adjacent gap (µs)")
ax_gap.set_ylabel("Count")
ax_gap.set_title("Continuous-trading adjacent-gap distribution")
ax_gap.grid(alpha=0.2)
fig_gap.savefig(out / "continuous_gap_distribution.png", dpi=180)

count_rows = []
validation_rows = []
for threshold_us in sorted(set(args.thresholds)):
    reference_time = choose_reference_time(
        rounds, threshold_us, args.reference_time
    )
    reference_frame = rounds[reference_time]
    reference = make_groups(reference_frame, threshold_us)
    for time, frame in rounds.items():
        current = make_groups(frame, threshold_us)
        metrics = compare_membership(reference, current)
        count_rows.append({
            "threshold_us": threshold_us,
            "time": time,
            "stocks": len(current),
            "group_count": current["group"].nunique(),
        })
        validation_rows.append({
            "threshold_us": threshold_us,
            "time": time,
            "is_reference": time == reference_time,
            "reference_time": reference_time,
            "reference_groups": reference["group"].nunique(),
            **metrics,
        })

round_group_counts = pd.DataFrame(count_rows)
validation = pd.DataFrame(validation_rows)
group_summary = (
    round_group_counts.groupby("threshold_us")
    .agg(
        rounds=("time", "nunique"),
        median_groups=("group_count", "median"),
        min_groups=("group_count", "min"),
        max_groups=("group_count", "max"),
    )
    .reset_index()
)
score_summary = (
    validation.loc[~validation["is_reference"]]
    .groupby("threshold_us")
    .agg(
        validation_rounds=("time", "nunique"),
        reference_groups=("reference_groups", "first"),
        mean_membership_jaccard=("membership_jaccard", "mean"),
        mean_order_ok_fraction=("order_ok_fraction", "mean"),
    )
    .reset_index()
)
summary = group_summary.merge(score_summary, on="threshold_us", how="left")

selected_reference_time = choose_reference_time(
    rounds, args.gap_us, args.reference_time
)
selected_reference = make_groups(
    rounds[selected_reference_time], args.gap_us
)
selected_rows = []
within_gaps = []
between_gaps = []
for time, frame in rounds.items():
    current = make_groups(frame, args.gap_us)
    gaps = current["gap_us"].iloc[1:].to_numpy()
    group_change = current["group"].iloc[1:].to_numpy() != current["group"].iloc[:-1].to_numpy()
    within_gaps.append(gaps[~group_change])
    between_gaps.append(gaps[group_change])
    selected_rows.append({
        "time": time,
        "stocks": len(current),
        "group_count": current["group"].nunique(),
        "median_gap_us": current["gap_us"].iloc[1:].median(),
        "max_gap_us": current["gap_us"].iloc[1:].max(),
    })

selected_counts = pd.DataFrame(selected_rows)
group_sizes = selected_reference.groupby("group", sort=False).size().rename("stock_count")

fig_summary, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
axes[0].plot(summary.threshold_us, summary.median_groups, "o-", label="Median groups")
axes[0].fill_between(summary.threshold_us, summary.min_groups, summary.max_groups, alpha=0.15)
axes[0].set_xscale("log")
axes[0].set_xlabel("Threshold (µs)")
axes[0].set_ylabel("Group count")
axes[0].set_title("Continuous group-count sensitivity")
axes[0].grid(alpha=0.2)
axes[1].plot(summary.threshold_us, summary.mean_membership_jaccard, "o-", label="Membership Jaccard")
axes[1].plot(summary.threshold_us, summary.mean_order_ok_fraction, "o-", label="Internal order fraction")
axes[1].set_xscale("log")
axes[1].set_ylim(0, 1.05)
axes[1].set_xlabel("Threshold (µs)")
axes[1].set_ylabel("Score")
axes[1].set_title("Cross-round validation")
axes[1].legend()
axes[1].grid(alpha=0.2)
fig_summary.savefig(out / "threshold_summary.png", dpi=180)

fig_counts, ax_counts = plt.subplots(figsize=(12, 4), layout="constrained")
selected_counts.plot(x="time", y="group_count", marker="o", ax=ax_counts, legend=False)
ax_counts.set_xlabel("Continuous-trading round")
ax_counts.set_ylabel("Candidate groups")
ax_counts.set_title(f"Candidate group count at {args.gap_us:g} µs")
ax_counts.tick_params(axis="x", rotation=70)
ax_counts.grid(alpha=0.2)
fig_counts.savefig(out / "round_group_counts.png", dpi=180)

stats_rows = []
for kind, values in [("within", within_gaps), ("between", between_gaps)]:
    samples = np.concatenate(values)
    stats_rows.append({
        "kind": kind,
        "count": len(samples),
        "median_us": np.median(samples),
        "p95_us": np.percentile(samples, 95),
    })
gap_stats = pd.DataFrame(stats_rows)

gap_summary = all_gaps.describe(percentiles=[0.5, 0.9, 0.95, 0.99, 0.999])

round_group_counts.to_csv(out / "round_group_counts.csv", index=False)
validation.to_csv(out / "round_validation.csv", index=False)
summary.to_csv(out / "threshold_summary.csv", index=False)
selected_counts.to_csv(out / "selected_threshold_rounds.csv", index=False)
selected_reference.to_csv(out / "reference_groups.csv", index=False)
group_sizes.to_csv(out / "reference_group_sizes.csv")
gap_stats.to_csv(out / "within_between_gap_stats.csv", index=False)
gap_summary.to_frame("gap_us").to_csv(out / "gap_summary.csv")

print(f"Continuous rounds: {len(rounds)}")
print(f"Reference round at selected threshold: {selected_reference_time}")
print("Group count by round at selected threshold:")
print(selected_counts.to_string(index=False))
print("Threshold summary:")
print(summary.to_string(index=False))
print("Within/between gap summary:")
print(gap_stats.to_string(index=False))
print(f"Saved to {out}")
