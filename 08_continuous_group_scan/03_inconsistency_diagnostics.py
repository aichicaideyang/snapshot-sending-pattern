"""Locate group splits, merges, order changes, and inconsistent stocks."""
import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")


def continuous_mask(time):
    return (
        ((time >= "09:30:00.000") & (time < "11:30:00.000"))
        | ((time >= "13:00:00.000") & (time < "14:57:00.000"))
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
parser.add_argument("--gap-us", type=float, default=100)
parser.add_argument("--reference-time")
parser.add_argument("--inspect-time")
parser.add_argument("--top", type=int, default=30)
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
rounds = {time: prepare_round(g) for time, g in data.groupby("time", sort=False)}
if not rounds:
    raise SystemExit("No continuous-trading rounds found.")

reference_time = choose_reference_time(rounds, args.gap_us, args.reference_time)
reference = make_groups(rounds[reference_time], args.gap_us)
reference["reference_within_rank"] = reference.groupby("group", sort=False).cumcount()

round_rows = []
group_rows = []
overlap_rows = []
stock_rows = []

for time, frame in rounds.items():
    current = make_groups(frame, args.gap_us)
    common = reference[
        ["stock_id", "group", "rank", "reference_within_rank"]
    ].rename(
        columns={
            "group": "reference_group",
            "rank": "reference_rank",
        }
    ).merge(
        current[["stock_id", "group", "rank"]].rename(
            columns={"group": "current_group", "rank": "current_rank"}
        ),
        on="stock_id",
        how="inner",
    )

    if common.empty:
        continue

    ref_counts = common.groupby("reference_group").size()
    current_counts = common.groupby("current_group").size()
    overlap = pd.crosstab(common.reference_group, common.current_group)
    overlap_rows.extend(
        overlap.rename_axis("reference_group")
        .reset_index()
        .melt(
            id_vars="reference_group",
            var_name="current_group",
            value_name="overlap_stocks",
        )
        .assign(time=time)
        .to_dict("records")
    )

    current_group_purity = (
        common.groupby(["current_group", "reference_group"])
        .size()
        .rename("same_reference_stocks")
        .reset_index()
    )
    current_group_purity["current_group_size"] = current_group_purity.current_group.map(current_counts)
    current_group_purity["purity"] = (
        current_group_purity.same_reference_stocks
        / current_group_purity.current_group_size
    )
    common = common.merge(
        current_group_purity[
            ["current_group", "reference_group", "purity"]
        ],
        on=["current_group", "reference_group"],
        how="left",
    )
    common["reference_group_size"] = common.reference_group.map(ref_counts)
    common["reference_group_coverage"] = (
        common.groupby(["reference_group", "current_group"])
        .stock_id.transform("size")
        / common.reference_group_size
    )

    ref_group_rows = []
    for group_id, group in common.groupby("reference_group", sort=False):
        current_groups = group.current_group.unique()
        order = group.sort_values("reference_within_rank").current_rank.to_numpy()
        descents = int(np.count_nonzero(np.diff(order) < 0))
        best_group = group.current_group.value_counts().idxmax()
        best_overlap = int((group.current_group == best_group).sum())
        ref_group_rows.append({
            "time": time,
            "reference_group": group_id,
            "reference_stocks_present": len(group),
            "current_groups": len(current_groups),
            "best_current_group": best_group,
            "best_overlap": best_overlap,
            "retention": best_overlap / len(group),
            "split": len(current_groups) > 1,
            "order_descents": descents,
        })
    group_rows.extend(ref_group_rows)

    group_info = pd.DataFrame(ref_group_rows)
    common["split_reference_group"] = common.reference_group.map(
        group_info.set_index("reference_group").split
    )
    common_group_counts = common.groupby("current_group").reference_group.nunique()
    common["mixed_current_group"] = common.current_group.map(common_group_counts) > 1
    common["order_violation"] = common.reference_group.map(
        group_info.set_index("reference_group").order_descents
    ) > 0
    common["inconsistent"] = (
        common.split_reference_group
        | common.mixed_current_group
        | common.order_violation
    )
    stock_rows.extend(
        common.assign(time=time)[
            [
                "time",
                "stock_id",
                "reference_group",
                "current_group",
                "purity",
                "reference_group_coverage",
                "split_reference_group",
                "mixed_current_group",
                "order_violation",
                "inconsistent",
            ]
        ].to_dict("records")
    )

    round_rows.append({
        "time": time,
        "stocks": len(frame),
        "common_stocks": len(common),
        "current_groups": current.group.nunique(),
        "split_reference_groups": int(group_info.split.sum()),
        "mixed_current_groups": int(common_group_counts.gt(1).sum()),
        "order_violation_groups": int(group_info.order_descents.gt(0).sum()),
        "inconsistent_stocks": int(common.inconsistent.sum()),
    })

round_report = pd.DataFrame(round_rows)
group_report = pd.DataFrame(group_rows)
overlap_report = pd.DataFrame(overlap_rows)
stock_rounds = pd.DataFrame(stock_rows)

stock_report = (
    stock_rounds.groupby(["stock_id", "reference_group"], as_index=False)
    .agg(
        rounds_seen=("time", "nunique"),
        inconsistent_rounds=("inconsistent", "sum"),
        split_rounds=("split_reference_group", "sum"),
        mixed_rounds=("mixed_current_group", "sum"),
        order_violation_rounds=("order_violation", "sum"),
        mean_current_group_purity=("purity", "mean"),
        min_current_group_purity=("purity", "min"),
        mean_reference_group_coverage=("reference_group_coverage", "mean"),
    )
    .sort_values(
        ["inconsistent_rounds", "mean_current_group_purity"],
        ascending=[False, True],
    )
)

group_report.to_csv(out / "group_diagnostics.csv", index=False)
round_report.to_csv(out / "round_inconsistency_summary.csv", index=False)
overlap_report.to_csv(out / "round_group_overlap.csv", index=False)
stock_rounds.to_csv(out / "stock_round_diagnostics.csv", index=False)
stock_report.to_csv(out / "stock_inconsistency_summary.csv", index=False)
reference.to_csv(out / "diagnostic_reference_groups.csv", index=False)

print(f"Reference round: {reference_time}")
print(f"Reference groups: {reference.group.nunique()}")
print("Round-level inconsistency summary:")
print(round_report.to_string(index=False))
print("Most inconsistent groups:")
print(
    group_report.sort_values(
        ["split", "retention", "order_descents"],
        ascending=[False, True, False],
    ).head(args.top).to_string(index=False)
)
print("Most inconsistent stocks:")
print(stock_report.head(args.top).to_string(index=False))

if args.inspect_time:
    print(f"Group diagnostics for {args.inspect_time}:")
    print(
        group_report.loc[group_report.time == args.inspect_time]
        .sort_values(["split", "retention", "order_descents"], ascending=[False, True, False])
        .to_string(index=False)
    )

print(f"Saved to {out}")
