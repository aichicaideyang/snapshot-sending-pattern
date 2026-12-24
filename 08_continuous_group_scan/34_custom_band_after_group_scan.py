"""Build after-only groups with user-defined stock-ID bands kept separate."""

import argparse
import importlib
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _stock1_follower_common import read_data


CORE = importlib.import_module("30_pairwise_after_group_scan")


def band_name(stock_id, breaks):
    stock_id = int(stock_id)
    if stock_id < breaks[0]:
        return f"below_{breaks[0]}"
    for low, high in zip(breaks[:-1], breaks[1:]):
        if low <= stock_id < high:
            return f"{low}_{high - 1}"
    return f"{breaks[-1]}_plus"


def band_ranges(breaks):
    rows = [{"band": f"below_{breaks[0]}", "lower_inclusive": None, "upper_exclusive": breaks[0]}]
    rows.extend(
        {
            "band": f"{low}_{high - 1}",
            "lower_inclusive": low,
            "upper_exclusive": high,
        }
        for low, high in zip(breaks[:-1], breaks[1:])
    )
    rows.append(
        {"band": f"{breaks[-1]}_plus", "lower_inclusive": breaks[-1], "upper_exclusive": None}
    )
    return pd.DataFrame(rows)


def force_band_separation(stable_masks, codes, breaks):
    bands = [band_name(code, breaks) for code in codes]
    for left in range(len(codes)):
        for right in range(left + 1, len(codes)):
            if bands[left] == bands[right]:
                continue
            stable_masks[left] &= ~(1 << right)
            stable_masks[right] &= ~(1 << left)
    return stable_masks


def group_reports(groups, codes, breaks):
    summary_rows = []
    member_rows = []
    for group_id, members in enumerate(groups, start=1):
        stocks = sorted(int(codes[index]) for index in members)
        bands = sorted({band_name(stock, breaks) for stock in stocks})
        summary_rows.append(
            {
                "direction": "ascending_stock_id" if members[0] < members[-1] else "descending_stock_id",
                "group_id": group_id,
                "head_stock_id": int(codes[members[0]]),
                "group_size": len(stocks),
                "band": bands[0] if len(bands) == 1 else "mixed",
            }
        )
        for rank, stock in enumerate(stocks, start=1):
            member_rows.append(
                {
                    "group_id": group_id,
                    "head_stock_id": int(codes[members[0]]),
                    "member_rank": rank,
                    "stock_id": stock,
                    "band": band_name(stock, breaks),
                }
            )
    return pd.DataFrame(summary_rows), pd.DataFrame(member_rows)


def group_reports_with_direction(groups, codes, direction, breaks):
    summary_rows = []
    member_rows = []
    for group_id, members in enumerate(groups, start=1):
        stocks = sorted(int(codes[index]) for index in members)
        bands = sorted({band_name(stock, breaks) for stock in stocks})
        summary_rows.append(
            {
                "direction": direction,
                "group_id": group_id,
                "head_stock_id": int(codes[members[0]]),
                "group_size": len(stocks),
                "band": bands[0] if len(bands) == 1 else "mixed",
            }
        )
        for rank, stock in enumerate(stocks, start=1):
            member_rows.append(
                {
                    "direction": direction,
                    "group_id": group_id,
                    "head_stock_id": int(codes[members[0]]),
                    "member_rank": rank,
                    "stock_id": stock,
                    "band": band_name(stock, breaks),
                }
            )
    return pd.DataFrame(summary_rows), pd.DataFrame(member_rows)


def validate_groups(groups, codes, direction, pair_report, breaks):
    pair_lookup = {
        (int(row.stock_a), int(row.stock_b)): row
        for row in pair_report.itertuples(index=False)
    }
    rows = []
    for group_id, members in enumerate(groups, start=1):
        stocks = sorted(int(codes[index]) for index in members)
        missing_pairs = 0
        order_violations = 0
        cross_band_pairs = 0
        for stock_a, stock_b in combinations(stocks, 2):
            row = pair_lookup.get((stock_a, stock_b))
            if row is None:
                missing_pairs += 1
                continue
            order_violations += int(row.has_order_violation)
            cross_band_pairs += int(band_name(stock_a, breaks) != band_name(stock_b, breaks))
        pair_count = len(stocks) * (len(stocks) - 1) // 2
        rows.append(
            {
                "direction": direction,
                "group_id": group_id,
                "group_size": len(stocks),
                "pair_count": pair_count,
                "missing_pairs": missing_pairs,
                "order_violations": order_violations,
                "cross_band_pairs": cross_band_pairs,
                "all_pairs_satisfy": bool(
                    missing_pairs == 0 and order_violations == 0 and cross_band_pairs == 0
                ),
            }
        )
    return pd.DataFrame(rows)


def validate_assignment(groups, codes, direction, validation):
    assigned = [index for group in groups for index in group]
    counts = pd.Series(assigned).value_counts() if assigned else pd.Series(dtype=int)
    duplicate_count = int((counts > 1).sum())
    assigned_set = set(assigned)
    missing_count = len(set(range(len(codes))) - assigned_set)
    return {
        "direction": direction,
        "stock_count": len(codes),
        "assigned_stock_count": len(assigned_set),
        "missing_stock_count": missing_count,
        "duplicate_assignment_count": duplicate_count,
        "group_count": len(groups),
        "invalid_group_count": int((~validation["all_pairs_satisfy"]).sum()),
        "all_stocks_partitioned": bool(
            len(assigned) == len(codes) and missing_count == 0 and duplicate_count == 0
        ),
        "all_groups_valid": bool(validation["all_pairs_satisfy"].all()),
    }


def plot_band_counts(counts, out):
    plot = counts.sort_values("band_order")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].bar(plot["band"], plot["stock_count"], color="#4c78a8")
    axes[0].set_title("Observed stocks by custom band")
    axes[0].set_xlabel("stock-ID band")
    axes[0].set_ylabel("unique stock count")
    axes[0].tick_params(axis="x", rotation=30)
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(plot["band"], plot["record_count"], color="#54a24b")
    axes[1].set_title("Records by custom band")
    axes[1].set_xlabel("stock-ID band")
    axes[1].set_ylabel("record count")
    axes[1].tick_params(axis="x", rotation=30)
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "custom_band_stock_counts.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=Path("../data/1.csv"))
    parser.add_argument("--session", choices=("continuous", "am", "pm"), default="continuous")
    parser.add_argument(
        "--band-breaks",
        nargs="+",
        type=int,
        default=[2000, 3000, 300000],
        help="Increasing upper boundaries. Default creates <2000, 2000-2999, 3000-299999, 300000+",
    )
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    if sorted(set(args.band_breaks)) != args.band_breaks or len(args.band_breaks) == 0:
        parser.error("--band-breaks must be strictly increasing")

    try:
        data = read_data(args.csv, args.session)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

    codes = np.sort(data["stock_id"].unique()).astype(np.int64)
    joint_masks, violation_masks, stable_masks, _ = CORE.build_pairwise_after_graph(
        data, codes
    )
    stable_masks = force_band_separation(stable_masks, codes, args.band_breaks)
    stable_edge_count = sum(bin(mask).count("1") for mask in stable_masks) // 2
    ascending = CORE.greedy_groups(stable_masks, reverse=False)
    descending = CORE.greedy_groups(stable_masks, reverse=True)
    ascending_summary, ascending_members = group_reports_with_direction(
        ascending, codes, "ascending_stock_id", args.band_breaks
    )
    descending_summary, descending_members = group_reports_with_direction(
        descending, codes, "descending_stock_id", args.band_breaks
    )
    group_summary = pd.concat([ascending_summary, descending_summary], ignore_index=True)
    group_members = pd.concat([ascending_members, descending_members], ignore_index=True)

    raw_pair_report = CORE.pair_rows(
        codes, joint_masks, violation_masks, group4_min=300000, separate_300=False
    )
    if raw_pair_report.empty:
        pair_report = pd.DataFrame(
            columns=[
                "stock_a", "stock_b", "joint_observed", "has_order_violation",
                "stable_after_pair", "same_custom_band", "eligible_for_same_group",
            ]
        )
    else:
        pair_report = raw_pair_report.copy()
        pair_report["same_custom_band"] = pair_report.apply(
            lambda row: band_name(row.stock_a, args.band_breaks)
            == band_name(row.stock_b, args.band_breaks),
            axis=1,
        )
        pair_report["eligible_for_same_group"] = (
            pair_report["stable_after_pair"] & pair_report["same_custom_band"]
        )

    ascending_validation = validate_groups(
        ascending, codes, "ascending_stock_id", pair_report, args.band_breaks
    )
    descending_validation = validate_groups(
        descending, codes, "descending_stock_id", pair_report, args.band_breaks
    )
    validation = pd.concat([ascending_validation, descending_validation], ignore_index=True)
    assignment = pd.DataFrame(
        [
            validate_assignment(ascending, codes, "ascending_stock_id", ascending_validation),
            validate_assignment(descending, codes, "descending_stock_id", descending_validation),
        ]
    )

    range_report = band_ranges(args.band_breaks)
    counts = []
    for order, row in range_report.iterrows():
        band = row["band"]
        subset = data.loc[data["stock_id"].map(lambda stock: band_name(stock, args.band_breaks) == band)]
        counts.append(
            {
                **row.to_dict(),
                "band_order": order,
                "stock_count": int(subset["stock_id"].nunique()),
                "record_count": int(len(subset)),
                "snapshot_count": int(subset["time"].nunique()),
            }
        )
    band_counts = pd.DataFrame(counts)
    group_band_counts = (
        group_members.groupby(["direction", "band"], as_index=False)
        .agg(stock_count=("stock_id", "nunique"), group_count=("group_id", "nunique"))
    )

    out = args.out / args.csv.stem / "34_custom_band_after_group_scan" / args.session
    out.mkdir(parents=True, exist_ok=True)
    band_counts.to_csv(out / "custom_band_stock_counts.csv", index=False)
    group_band_counts.to_csv(out / "custom_band_group_counts.csv", index=False)
    group_summary.to_csv(out / "greedy_group_summary.csv", index=False)
    group_members.to_csv(out / "greedy_group_members.csv", index=False)
    pair_report.to_csv(out / "pairwise_after_summary.csv", index=False)
    validation.to_csv(out / "group_validation.csv", index=False)
    assignment.to_csv(out / "assignment_validation.csv", index=False)
    pd.DataFrame(
        [
            {
                "session": args.session,
                "band_breaks": ",".join(map(str, args.band_breaks)),
                "stock_count": len(codes),
                "stable_edge_count": stable_edge_count,
                "ascending_group_count": len(ascending),
                "descending_group_count": len(descending),
                "ascending_all_groups_valid": bool(assignment.iloc[0]["all_groups_valid"]),
                "descending_all_groups_valid": bool(assignment.iloc[1]["all_groups_valid"]),
            }
        ]
    ).to_csv(out / "run_summary.csv", index=False)
    plot_band_counts(band_counts, out)

    print(f"Stocks scanned: {len(codes):,}")
    print("Stocks by band:")
    for row in band_counts.itertuples(index=False):
        print(f"  {row.band}: {row.stock_count:,}")
    print(f"Ascending groups: {len(ascending):,} | valid={assignment.iloc[0]['all_groups_valid']}")
    print(f"Descending groups: {len(descending):,} | valid={assignment.iloc[1]['all_groups_valid']}")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
