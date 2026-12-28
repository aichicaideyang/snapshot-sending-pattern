"""Validate SZE2 bucket widths after resetting ranks within the 300000 split.

Raw numeric buckets can cross the Shenzhen 300000 code boundary.  This script
therefore treats stock IDs below 300000 and stock IDs at or above 300000 as
separate boards.  Within each board, the observed stock IDs are sorted once
and assigned consecutive ``local_rank`` values.  Candidate buckets such as
700 and 1000 are computed from that local rank while every report keeps the
original stock ID.

The first pass collects the stock universe for the selected session.  The
second pass reuses the streaming native-time iterator from script 54 and
validates each board independently, so the script does not keep the full CSV
in memory.
"""

import argparse
import csv
import importlib
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


CLOCK = importlib.import_module("54_sze2_clock_gap_offsets")
VALIDATE = importlib.import_module("59_sze_bucket_size_validation")

BOARD_NAMES = ("non300", "300")


def board_for_stock(stock_id):
    return "300" if int(stock_id) >= 300_000 else "non300"


def add_csv_rows(path, fieldnames, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def collect_stock_universe(path, session, chunk_size):
    stock_ids_by_board = {board: set() for board in BOARD_NAMES}
    snapshot_count = 0
    for _, frame in CLOCK.iter_round_frames(path, session, chunk_size):
        snapshot_count += 1
        for stock_id in frame["stock_id"].to_numpy(dtype=np.int64):
            stock_ids_by_board[board_for_stock(stock_id)].add(int(stock_id))
    if snapshot_count == 0:
        raise ValueError(f"No rows found for session {session}")
    return stock_ids_by_board, snapshot_count


def build_local_ranks(stock_ids_by_board, bucket_sizes):
    stock_to_local_rank = {}
    mapping_rows = []
    for board in BOARD_NAMES:
        for local_rank, stock_id in enumerate(sorted(stock_ids_by_board[board])):
            stock_to_local_rank[stock_id] = local_rank
            row = {
                "board": board,
                "stock_id": stock_id,
                "local_rank": local_rank,
            }
            for bucket_size in bucket_sizes:
                row[f"local_bucket_{bucket_size}"] = (
                    local_rank // bucket_size
                ) * bucket_size
            mapping_rows.append(row)
    return stock_to_local_rank, mapping_rows


def add_board(rows, board):
    return [{"board": board, **row} for row in rows]


def plot_board_comparison(summary_rows, out, clock_units_per_second):
    summary = pd.DataFrame(summary_rows)
    if summary.empty:
        return
    summary = summary.sort_values(["board", "bucket_size"])
    labels = [
        f"{row.board}\n{int(row.bucket_size)}"
        for row in summary.itertuples()
    ]
    x = np.arange(len(summary))
    figure, axes = plt.subplots(2, 1, figsize=(13, 8), constrained_layout=True)
    axes[0].bar(
        x - 0.15,
        summary["full_block_order_rate"],
        width=0.3,
        label="full block order rate",
        color="#4472C4",
    )
    axes[0].bar(
        x + 0.15,
        summary["bucket_time_single_run_rate"],
        width=0.3,
        label="bucket single-run rate",
        color="#70AD47",
    )
    axes[0].set_ylim(0, 1.05)
    axes[0].set(
        title="Contiguity after board-local reindexing",
        ylabel="rate",
        xticks=x,
        xticklabels=labels,
    )
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.25)

    boundary_seconds = (
        summary["boundary_gap_median_clock_units"] / clock_units_per_second
    )
    interior_seconds = (
        summary["interior_gap_median_clock_units"] / clock_units_per_second
    )
    axes[1].bar(
        x - 0.15,
        boundary_seconds,
        width=0.3,
        label="boundary median gap",
        color="#E15759",
    )
    axes[1].bar(
        x + 0.15,
        interior_seconds,
        width=0.3,
        label="interior median gap",
        color="#F28E2B",
    )
    axes[1].set(
        title="Clock gaps at local bucket boundaries and inside buckets",
        ylabel="seconds",
        xticks=x,
        xticklabels=labels,
    )
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.25)
    figure.savefig(out / "board_local_bucket_comparison.png", dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=Path("../data/2.csv"))
    parser.add_argument(
        "--bucket-sizes",
        type=int,
        nargs="+",
        default=[700, 1000],
        help="Candidate local-rank bucket widths, default 700 1000",
    )
    parser.add_argument(
        "--session", choices=("continuous", "am", "pm", "all"), default="continuous"
    )
    parser.add_argument("--clock-units-per-second", type=float, default=1_000_000)
    parser.add_argument("--chunk-size", type=int, default=250_000)
    parser.add_argument(
        "--out", type=Path, default=Path("results_sze_board_local_bucket_validation")
    )
    args = parser.parse_args()
    if any(size <= 0 for size in args.bucket_sizes):
        parser.error("bucket sizes must be positive")
    if args.chunk_size <= 0:
        parser.error("chunk-size must be positive")
    if args.clock_units_per_second <= 0:
        parser.error("clock-units-per-second must be positive")
    args.bucket_sizes = list(dict.fromkeys(args.bucket_sizes))
    args.out.mkdir(parents=True, exist_ok=True)

    stock_ids_by_board, first_pass_snapshot_count = collect_stock_universe(
        args.csv, args.session, args.chunk_size
    )
    stock_to_local_rank, mapping_rows = build_local_ranks(
        stock_ids_by_board, args.bucket_sizes
    )
    add_csv_rows(
        args.out / "board_local_bucket_mapping.csv",
        list(mapping_rows[0]) if mapping_rows else ["board", "stock_id", "local_rank"],
        mapping_rows,
    )

    time_rows_by_key = defaultdict(list)
    bucket_rows_by_key = defaultdict(list)
    boundary_rows_by_key = defaultdict(list)
    boundary_samples = defaultdict(list)
    interior_samples = defaultdict(list)
    boundary_seen = Counter()
    interior_seen = Counter()
    boundary_rng = {}
    interior_rng = {}
    snapshot_count = 0

    for event_time_ns, frame in CLOCK.iter_round_frames(
        args.csv, args.session, args.chunk_size
    ):
        snapshot_count += 1
        native_time = CLOCK.CLOCK.format_time_ns(event_time_ns)
        stocks = frame["stock_id"].to_numpy(dtype=np.int64)
        for board in BOARD_NAMES:
            if board == "300":
                mask = stocks >= 300_000
            else:
                mask = stocks < 300_000
            board_frame = frame.loc[mask].copy()
            if board_frame.empty:
                continue
            ranks = board_frame["stock_id"].map(stock_to_local_rank)
            if ranks.isna().any():
                raise ValueError("A stock in the second pass is missing from the local-rank map")
            ranks = ranks.to_numpy(dtype=np.int64)
            for bucket_size in args.bucket_sizes:
                key = (board, bucket_size)
                boundary_rng.setdefault(
                    key, np.random.default_rng(10_000 + bucket_size)
                )
                interior_rng.setdefault(
                    key, np.random.default_rng(20_000 + bucket_size)
                )
                bucket_values = (ranks // bucket_size) * bucket_size
                (
                    time_row,
                    bucket_rows,
                    boundary_rows,
                    boundary_gaps,
                    interior_gaps,
                ) = VALIDATE.analyze_frame(
                    board_frame,
                    bucket_size,
                    0,
                    native_time,
                    event_time_ns,
                    args.clock_units_per_second,
                    bucket_values=bucket_values,
                )
                time_rows_by_key[key].append({"board": board, **time_row})
                bucket_rows_by_key[key].extend(add_board(bucket_rows, board))
                boundary_rows_by_key[key].extend(add_board(boundary_rows, board))
                boundary_seen[key] = VALIDATE.reservoir_extend(
                    boundary_samples[key],
                    boundary_seen[key],
                    boundary_gaps,
                    100_000,
                    boundary_rng[key],
                )
                interior_seen[key] = VALIDATE.reservoir_extend(
                    interior_samples[key],
                    interior_seen[key],
                    interior_gaps,
                    100_000,
                    interior_rng[key],
                )

    if snapshot_count == 0:
        raise ValueError(f"No rows found for session {args.session}")
    if snapshot_count != first_pass_snapshot_count:
        raise RuntimeError("The two streaming passes saw different snapshot counts")

    summaries = []
    sequence_rows = []
    for board in BOARD_NAMES:
        for bucket_size in args.bucket_sizes:
            key = (board, bucket_size)
            summary, sequences = VALIDATE.summarize_candidate(
                bucket_size,
                time_rows_by_key[key],
                bucket_rows_by_key[key],
                boundary_rows_by_key[key],
                boundary_samples[key],
                interior_samples[key],
                boundary_seen[key],
                interior_seen[key],
            )
            summary = {"board": board, **summary}
            summary["boundary_gap_median_seconds"] = (
                summary["boundary_gap_median_clock_units"]
                / args.clock_units_per_second
            )
            summary["boundary_gap_p90_seconds"] = (
                summary["boundary_gap_p90_clock_units"]
                / args.clock_units_per_second
            )
            summary["interior_gap_median_seconds"] = (
                summary["interior_gap_median_clock_units"]
                / args.clock_units_per_second
            )
            summary["interior_gap_p90_seconds"] = (
                summary["interior_gap_p90_clock_units"]
                / args.clock_units_per_second
            )
            summaries.append(summary)
            sequence_rows.extend(add_board(sequences, board))

    comparison = pd.DataFrame(summaries).sort_values(["board", "bucket_size"])
    comparison.to_csv(args.out / "board_bucket_size_comparison.csv", index=False)
    pd.concat(
        [pd.DataFrame(rows) for rows in time_rows_by_key.values() if rows],
        ignore_index=True,
    ).to_csv(args.out / "board_bucket_time_summary.csv", index=False)
    pd.concat(
        [pd.DataFrame(rows) for rows in bucket_rows_by_key.values() if rows],
        ignore_index=True,
    ).to_csv(args.out / "board_bucket_membership_summary.csv", index=False)
    pd.concat(
        [pd.DataFrame(rows) for rows in boundary_rows_by_key.values() if rows],
        ignore_index=True,
    ).to_csv(args.out / "board_bucket_boundary_events.csv", index=False)
    pd.DataFrame(sequence_rows).to_csv(
        args.out / "board_bucket_sequence_summary.csv", index=False
    )
    pd.DataFrame(
        [
            {
                "input": str(args.csv),
                "session": args.session,
                "bucket_sizes": ",".join(map(str, args.bucket_sizes)),
                "board_rule": "stock_id < 300000 => non300; stock_id >= 300000 => 300",
                "first_pass_snapshot_count": first_pass_snapshot_count,
                "second_pass_snapshot_count": snapshot_count,
                "non300_stock_count": len(stock_ids_by_board["non300"]),
                "300_stock_count": len(stock_ids_by_board["300"]),
                "clock_units_per_second": args.clock_units_per_second,
            }
        ]
    ).to_csv(args.out / "run_summary.csv", index=False)
    plot_board_comparison(
        comparison.to_dict("records"), args.out, args.clock_units_per_second
    )

    print("Observed stock counts by board:")
    for board in BOARD_NAMES:
        stock_count = len(stock_ids_by_board[board])
        print(f"  {board}: {stock_count:,} stocks")
    print(comparison.to_string(index=False))
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
