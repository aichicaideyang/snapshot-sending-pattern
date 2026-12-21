"""Build ascending stock-code groups in one auction round and replay them during continuous trading."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


MODES = ("id_and_board", "board_stream")


def read_rounds(path):
    data = pd.read_csv(
        path, usecols=["clock", "time", "stock_id"],
        dtype={"clock": "int64", "time": "category", "stock_id": "category"},
    )
    raw = data["stock_id"].cat
    if data["stock_id"].isna().any() or not raw.categories.str.fullmatch(r"[0-9]{1,6}").all():
        raise ValueError("stock_id must contain one to six decimal digits")
    if data["time"].isna().any():
        raise ValueError("Every row must have a snapshot time")

    # Numeric order and a common identity for spellings such as 2462 and 002462.
    codes, index = np.unique(raw.categories.astype(int), return_inverse=True)
    data = data.assign(stock=index[raw.codes.to_numpy()]).drop(columns="stock_id")
    if not data["clock"].is_monotonic_increasing:
        data = data.sort_values("clock", kind="stable")
    data = data.drop_duplicates(["time", "stock"])
    rounds = {
        time: frame["stock"].to_numpy()
        for time, frame in data.groupby("time", observed=True, sort=False)
    }
    return rounds, np.char.zfill(codes.astype(str), 6)


def phase(time):
    if "09:30:00.000" <= time < "11:30:00.000":
        return "am"
    if "13:00:00.000" <= time < "14:57:00.000":
        return "pm"
    if "09:15:00.000" <= time <= "09:25:00.000":
        return "opening_auction"
    if "14:57:00.000" <= time <= "15:00:00.000":
        return "closing_auction"
    if time < "09:30:00.000":
        return "pre_open"
    return "outside_continuous"


def choose_reference(rounds, phases, requested):
    if requested is not None:
        if requested not in rounds or phases[requested] in ("am", "pm"):
            raise ValueError("--auction-time must match a snapshot outside continuous trading")
        return requested

    candidates = [
        time for time in rounds if phases[time] in ("opening_auction", "closing_auction", "pre_open")
    ]
    if not candidates:
        raise ValueError("No auction or pre-open snapshot found. Specify one with --auction-time.")
    return min(candidates, key=lambda time: (-len(rounds[time]), phases[time] == "pre_open", time))


def label_runs(stocks, separate, mode):
    board = separate[stocks]
    if mode == "id_and_board":
        starts = (stocks[1:] < stocks[:-1]) | (board[1:] != board[:-1])
        return 1 + np.r_[0, np.cumsum(starts)]

    labels = np.empty(len(stocks), dtype=np.intp)
    offset = 0
    for mask in (~board, board):
        stream = stocks[mask]
        if len(stream):
            sequence = offset + 1 + np.r_[0, np.cumsum(stream[1:] < stream[:-1])]
            labels[mask] = sequence
            offset = sequence[-1]
    return labels


def pair_count(sizes):
    return int((sizes * (sizes - 1) // 2).sum())


def score_round(stocks, observed, labels):
    reference = labels[stocks]
    covered = reference > 0
    reference = reference[covered]
    observed_sizes = np.bincount(observed)
    reference_sizes = np.bincount(reference)
    _, intersections = np.unique(
        reference * len(observed_sizes) + observed[covered], return_counts=True,
    )
    mutual = pair_count(intersections)
    all_observed_pairs = pair_count(observed_sizes)
    observed_pairs = pair_count(np.bincount(observed[covered]))
    reference_pairs = pair_count(reference_sizes)
    union = observed_pairs + reference_pairs - mutual

    order = np.argsort(reference, kind="stable")
    ranked_groups, ranked_stocks = reference[order], stocks[covered][order]
    descents = (ranked_groups[1:] == ranked_groups[:-1]) & (ranked_stocks[1:] < ranked_stocks[:-1])
    reversed_groups = len(np.unique(ranked_groups[1:][descents]))
    tested_groups = int((reference_sizes >= 2).sum())
    return {
        "stocks": len(stocks),
        "matched_stocks": int(covered.sum()),
        "observed_runs": len(observed_sizes) - 1,
        "stock_coverage": covered.mean(),
        "observed_pair_coverage": observed_pairs / all_observed_pairs if all_observed_pairs else np.nan,
        "pair_recall": mutual / reference_pairs if reference_pairs else np.nan,
        "pair_precision": mutual / observed_pairs if observed_pairs else np.nan,
        "membership_jaccard": mutual / union if union else np.nan,
        "order_ok_fraction": 1 - reversed_groups / tested_groups if tested_groups else np.nan,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Raw CSV with clock, time, and stock_id for one trading day")
    parser.add_argument("--auction-time", help="Use this exact non-continuous time, e.g. 09:03:39.000")
    parser.add_argument("--session", choices=["continuous", "am", "pm"], default="continuous")
    parser.add_argument("--separate-prefixes", nargs="+", default=["300"],
                        help="Six-digit stock code prefixes to group separately (default: 300)")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    if any(len(prefix) != 3 or not prefix.isascii() or not prefix.isdecimal()
           for prefix in args.separate_prefixes):
        parser.error("Each prefix must be three decimal digits")

    try:
        rounds, codes = read_rounds(args.csv)
        phases = {time: phase(time) for time in rounds}
        reference_time = choose_reference(rounds, phases, args.auction_time)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    sessions = ("am", "pm") if args.session == "continuous" else (args.session,)
    validation = sorted(time for time in rounds if phases[time] in sessions)
    if not validation:
        parser.error("No snapshots in the selected continuous session")

    ref_stocks = rounds[reference_time]
    test_pool = np.zeros(len(codes), dtype=bool)
    for time in validation:
        test_pool[rounds[time]] = True
    covered_stocks = int(test_pool[ref_stocks].sum())
    validation_stocks = int(test_pool.sum())
    ref_count = len(ref_stocks)
    full_reference = ref_count == len(codes)
    print(
        f"Reference {reference_time} ({phases[reference_time]}) | "
        f"day stocks: {ref_count:,}/{len(codes):,} | full: {full_reference} | "
        f"validation stocks covered: {covered_stocks:,}/{validation_stocks:,}"
    )

    separate = np.isin([code[:3] for code in codes], args.separate_prefixes)
    reference_rows, validations, summaries = [], [], []
    for mode in MODES:
        labels = np.zeros(len(codes), dtype=np.intp)
        labels[ref_stocks] = label_runs(ref_stocks, separate, mode)
        sizes = np.bincount(labels[ref_stocks])
        reference_rows.append(pd.DataFrame({
            "mode": mode, "reference_time": reference_time,
            "arrival_rank": np.arange(1, ref_count + 1), "stock_id": codes[ref_stocks],
            "separate_prefix": separate[ref_stocks], "group_id": labels[ref_stocks],
            "group_size": sizes[labels[ref_stocks]],
        }))
        replay = pd.DataFrame([
            {"mode": mode, "time": time, "phase": phases[time],
             **score_round(rounds[time], label_runs(rounds[time], separate, mode), labels)}
            for time in validation
        ])
        validations.append(replay)
        summaries.append({
            "mode": mode, "reference_time": reference_time, "reference_full": full_reference,
            "reference_phase": phases[reference_time], "reference_stocks": ref_count, "day_stocks": len(codes),
            "validation_stocks_covered": covered_stocks, "validation_stocks": validation_stocks,
            "reference_groups": len(sizes) - 1,
            "non_singleton_groups": int((sizes > 1).sum()),
            "largest_group": int(sizes.max()),
            "rounds": len(replay), "median_observed_runs": replay["observed_runs"].median(),
            "mean_stock_coverage": replay["stock_coverage"].mean(),
            "mean_observed_pair_coverage": replay["observed_pair_coverage"].mean(),
            "mean_pair_recall": replay["pair_recall"].mean(),
            "mean_pair_precision": replay["pair_precision"].mean(),
            "mean_membership_jaccard": replay["membership_jaccard"].mean(),
            "mean_order_ok_fraction": replay["order_ok_fraction"].mean(),
        })

    out = args.out / args.csv.stem / "13_auction_stock_id_groups" / reference_time.replace(":", "") / args.session
    out.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(summaries)
    summary.to_csv(out / "summary.csv", index=False)
    pd.concat(reference_rows, ignore_index=True).to_csv(out / "reference_groups.csv", index=False)
    pd.concat(validations, ignore_index=True).to_csv(out / "round_validation.csv", index=False)
    print(summary[[
        "mode", "reference_groups", "non_singleton_groups", "largest_group",
        "median_observed_runs", "mean_stock_coverage",
        "mean_pair_recall", "mean_membership_jaccard", "mean_order_ok_fraction",
    ]].to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
