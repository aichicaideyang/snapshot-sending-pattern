"""Test ascending stock-code runs with and without cuts at board changes."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage


def read_rounds(path, session):
    data = pd.read_csv(
        path, usecols=["time", "stock_id", "clock"],
        dtype={"time": "category", "stock_id": "category", "clock": "int64"},
    )
    times = data["time"].cat.categories
    am = (times >= "09:30:00.000") & (times < "11:30:00.000")
    pm = (times >= "13:00:00.000") & (times < "14:57:00.000")
    keep = times[{"continuous": am | pm, "am": am, "pm": pm}[session]]
    data = data.loc[data["time"].isin(keep)]
    raw = data["stock_id"].cat.remove_unused_categories()
    if raw.isna().any() or not raw.cat.categories.str.fullmatch(r"[0-9]{1,6}").all():
        raise ValueError("stock_id must contain one to six decimal digits")

    # Unify spellings such as 2462 and 002462 before dropping duplicates.
    numeric = raw.cat.categories.astype(int)
    codes = np.unique(numeric)
    positions = np.searchsorted(codes, numeric)[raw.cat.codes.to_numpy()]
    data = data.assign(stock=positions).drop(columns="stock_id")
    if not data["clock"].is_monotonic_increasing:
        data = data.sort_values("clock", kind="stable")
    data = data.drop_duplicates(["time", "stock"])
    rounds = [
        (time, frame["stock"].to_numpy(), frame["clock"].to_numpy())
        for time, frame in data.groupby("time", observed=True, sort=False)
    ]
    rounds.sort(key=lambda entry: entry[0])
    return rounds, np.char.zfill(codes.astype(str), 6)


def cut_rounds(rounds, chinext):
    id_only, id_and_board, diagnostics = [], [], []
    for time, stocks, clocks in rounds:
        id_down = stocks[1:] < stocks[:-1]
        board = chinext[stocks]
        board_change = board[1:] != board[:-1]
        id_only.append(np.flatnonzero(id_down) + 1)
        id_and_board.append(np.flatnonzero(id_down | board_change) + 1)
        diagnostics.append({
            "time": time, "stocks": len(stocks),
            "chinext_stocks": int(board.sum()),
            "both_boards": bool(board.any() and not board.all()),
            "board_switches": int(board_change.sum()),
            "switches_inside_id_runs": int((board_change & ~id_down).sum()),
            "id_descents": int(id_down.sum()),
            "tied_clock_descents": int((id_down & (clocks[1:] == clocks[:-1])).sum()),
        })
    return {"id_only": id_only, "id_and_board": id_and_board}, diagnostics


def count_same_segment(rounds, cuts, stock_count):
    # Stocks are ascending inside each segment. Tally repeated segments once.
    batches = Counter(
        group.tobytes()
        for (_, stocks, _), boundaries in zip(rounds, cuts)
        for group in np.split(stocks, boundaries)
        if len(group) > 1
    )
    counts = np.zeros((stock_count, stock_count), dtype=np.int32)
    dtype = rounds[0][1].dtype
    for group, count in batches.items():
        stocks = np.frombuffer(group, dtype=dtype)
        counts[np.ix_(stocks, stocks)] += count
    return counts


def build_groups(same, common, left, right, min_common, min_same_rate):
    rate = same[left, right] / np.maximum(common, 1)
    supported = (common >= min_common) & (rate >= min_same_rate)
    size = len(same)
    if not supported.any():
        return np.zeros(size, dtype=np.intp)

    # Every within-group pair must meet the training rule at the selected cut.
    distances = np.where(supported, 1 - rate, 2.0)
    tree = linkage(distances, method="complete")
    labels = fcluster(tree, 1 - min_same_rate, criterion="distance")
    labels[np.bincount(labels)[labels] == 1] = 0
    return labels


def pair_count(sizes):
    return int((sizes * (sizes - 1) // 2).sum())


def holdout_scores(stocks, cuts, labels):
    segment_sizes = np.diff(np.r_[0, cuts, len(stocks)])
    segment = np.repeat(np.arange(len(segment_sizes)), segment_sizes)
    group = labels[stocks]
    covered = group > 0
    group, segment = group[covered], segment[covered]
    _, overlaps = np.unique(group * len(segment_sizes) + segment, return_counts=True)
    shared_pairs = pair_count(overlaps)
    model_pairs = pair_count(np.bincount(group))
    covered_pairs = pair_count(np.bincount(segment))
    observed_pairs = pair_count(segment_sizes)
    union = model_pairs + covered_pairs - shared_pairs
    return {
        "segments": len(segment_sizes),
        "largest_segment": int(segment_sizes.max()),
        "stock_coverage": covered.mean(),
        "observed_pair_coverage": covered_pairs / observed_pairs if observed_pairs else np.nan,
        "model_pair_retention": shared_pairs / model_pairs if model_pairs else np.nan,
        "membership_jaccard": shared_pairs / union if union else np.nan,
    }


def describe_segments(mode, sample, cuts, codes, chinext):
    time, stocks, _ = sample
    edges = np.r_[0, cuts, len(stocks)]
    rows = []
    for start, stop in zip(edges, edges[1:]):
        members = stocks[start:stop]
        rows.append({
            "mode": mode, "time": time, "first_rank": start + 1, "last_rank": stop,
            "stocks": stop - start, "first_stock_id": codes[members[0]],
            "last_stock_id": codes[members[-1]], "chinext_stocks": int(chinext[members].sum()),
            "starts_after_id_descent": bool(start and stocks[start] < stocks[start - 1]),
            "starts_after_board_change": bool(start and chinext[stocks[start]] != chinext[stocks[start - 1]]),
        })
    return rows


def load_board_groups(path, codes):
    groups = pd.read_csv(
        path, usecols=["mode", "stock_id", "board", "group_id"],
        dtype={"stock_id": str, "group_id": "Int64"},
    )
    groups = groups.loc[groups["mode"].eq("id_and_board")].set_index("stock_id")
    if not groups.index.is_unique or set(groups.index) != set(codes):
        raise ValueError("Use the stock_groups.csv from the id_and_board run on the same data and session")
    groups = groups.reindex(codes)
    if not groups["board"].isin(["chinext", "other"]).all():
        raise ValueError("Board labels must be chinext or other")
    assigned = groups.groupby("group_id")["board"]
    if (assigned.size() < 2).any() or (assigned.nunique() > 1).any():
        raise ValueError("Every assigned group must have two or more stocks from one board")
    labels, group_ids = pd.factorize(groups["group_id"], sort=True)
    return labels + 1, group_ids, groups["board"].eq("chinext").to_numpy()


def measure_group_boundaries(rounds, labels, chinext, group_ids):
    group_sizes = np.bincount(labels, minlength=len(group_ids) + 1)
    tested = np.zeros_like(group_sizes)
    contiguous = np.zeros_like(group_sizes)
    same_segment = np.zeros_like(group_sizes)
    visible_total = np.zeros_like(group_sizes)
    records = []

    for _, stocks, clocks in rounds:
        group = labels[stocks]
        visible = np.bincount(group, minlength=len(group_sizes))
        eligible = visible >= 2
        tested += eligible
        visible_total += np.where(eligible, visible, 0)

        edges = np.r_[0, np.flatnonzero(group[1:] != group[:-1]) + 1, len(stocks)]
        start, stop = edges[:-1], edges[1:]
        run_group = group[start]
        run_counts = np.bincount(run_group, minlength=len(group_sizes))
        contiguous += eligible & (run_counts == 1)

        board = chinext[stocks]
        breaks = (stocks[1:] < stocks[:-1]) | (board[1:] != board[:-1])
        segment = np.r_[0, np.cumsum(breaks)]
        first = np.full_like(group_sizes, len(stocks))
        last = np.full_like(group_sizes, -1)
        np.minimum.at(first, run_group, segment[start])
        np.maximum.at(last, run_group, segment[stop - 1])
        same_segment += eligible & (first == last)

        whole_group = (run_group > 0) & eligible[run_group] & (run_counts[run_group] == 1)
        adjacent = whole_group[:-1] & whole_group[1:] & (board[start[:-1]] == board[start[1:]])
        gaps = np.diff(clocks)
        for left in np.flatnonzero(adjacent):
            right = left + 1
            boundary = stop[left]
            within = np.r_[gaps[start[left]:boundary - 1], gaps[start[right]:stop[right] - 1]]
            rank = (95 * len(within) + 99) // 100 - 1
            within_p95 = np.partition(within, rank)[rank]
            gap = gaps[boundary - 1]
            first_group, second_group = run_group[left], run_group[right]
            a, b = sorted((first_group, second_group))
            records.append((
                group_ids[a - 1], group_ids[b - 1],
                "a_before_b" if first_group == a else "b_before_a",
                not breaks[boundary - 1], gap, within_p95, gap > within_p95,
            ))

    denominator = np.where(tested[1:] > 0, tested[1:], np.nan)
    group_report = pd.DataFrame({
        "group_id": group_ids, "group_size": group_sizes[1:], "tested_rounds": tested[1:],
        "mean_visible_members": visible_total[1:] / denominator,
        "contiguous_rate": contiguous[1:] / denominator,
        "single_segment_rate": same_segment[1:] / denominator,
    }).sort_values("group_size", ascending=False, kind="stable")
    observations = pd.DataFrame.from_records(records, columns=[
        "group_a", "group_b", "direction", "same_segment", "boundary_gap_us",
        "within_p95_us", "gap_above_within_p95",
    ])
    pairs = observations.groupby(["group_a", "group_b", "direction"]).agg(
        adjacent_rounds=("same_segment", "size"),
        same_segment_rate=("same_segment", "mean"),
        median_boundary_gap_us=("boundary_gap_us", "median"),
        median_within_p95_us=("within_p95_us", "median"),
        gap_above_within_p95_rate=("gap_above_within_p95", "mean"),
    ).reset_index()
    return group_report, pairs, observations


def report_boundaries(out, holdout, labels, chinext, group_ids):
    groups, pairs, observations = measure_group_boundaries(holdout, labels, chinext, group_ids)
    out.mkdir(parents=True, exist_ok=True)
    groups.to_csv(out / "group_contiguity.csv", index=False)
    pairs.to_csv(out / "boundary_pairs.csv", index=False)
    tested_directions = pairs.loc[pairs["adjacent_rounds"].ge(20)].groupby(["group_a", "group_b"]).size()
    joined = observations.loc[observations["same_segment"].astype(bool)]
    print(f"Fixed groups: {len(groups):,} | holdout rounds: {len(holdout):,}")
    if not groups.empty:
        largest = groups.iloc[0]
        print(
            f"Largest group ({int(largest['group_size'])} stocks, "
            f"{int(largest['tested_rounds'])} tested rounds) | "
            f"contiguous: {largest['contiguous_rate']:.3f} | "
            f"single segment: {largest['single_segment_rate']:.3f}"
        )
    adjacent_pairs = len(pairs[["group_a", "group_b"]].drop_duplicates())
    print(
        f"Adjacent same-board pairs: {adjacent_pairs:,} | "
        f"both orders (at least 20 adjacent rounds each): {tested_directions.eq(2).sum():,}"
    )
    print(
        f"Joined boundaries: {len(joined):,} | "
        f"gap above within-group P95: {joined['gap_above_within_p95'].mean():.3f}"
    )
    print(f"Saved to {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Raw CSV for one trading day")
    parser.add_argument("--session", choices=["continuous", "am", "pm"], default="continuous")
    parser.add_argument("--chinext-prefixes", nargs="+", default=["300", "301"])
    parser.add_argument("--min-common", type=int, default=100,
                        help="Minimum jointly observed training rounds per pair")
    parser.add_argument("--min-same-rate", type=float, default=0.90,
                        help="Minimum fraction of joint training rounds in the same segment")
    parser.add_argument("--inspect-time", help="Snapshot to detail, e.g. 09:36:03.000")
    parser.add_argument("--boundary-groups", type=Path,
                        help="Replay id_and_board groups from this stock_groups.csv without rebuilding them")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.min_common < 1 or not 0 < args.min_same_rate <= 1:
        parser.error("Minimum common rounds must be positive and same-segment rate must be in (0, 1]")
    if any(not (len(prefix) == 3 and prefix.isascii() and prefix.isdecimal())
           for prefix in args.chinext_prefixes):
        parser.error("Each board prefix must be three decimal digits")

    try:
        rounds, codes = read_rounds(args.csv, args.session)
    except ValueError as error:
        parser.error(str(error))
    midpoint = len(rounds) // 2
    if not midpoint:
        parser.error("At least two snapshots are needed in the selected session")
    build, holdout = rounds[:midpoint], rounds[midpoint:]
    out = args.out / args.csv.stem / "12_stock_id_runs" / args.session
    if args.boundary_groups:
        try:
            labels, group_ids, chinext = load_board_groups(args.boundary_groups, codes)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        report_boundaries(out / "boundaries", holdout, labels, chinext, group_ids)
        return

    if args.inspect_time:
        index_by_time = {time: index for index, (time, _, _) in enumerate(rounds)}
        if args.inspect_time not in index_by_time:
            parser.error("--inspect-time must be present in the selected session")
        example = index_by_time[args.inspect_time]
    else:
        example = midpoint + max(range(len(holdout)), key=lambda index: len(holdout[index][1]))

    chinext = np.isin([stock[:3] for stock in codes], args.chinext_prefixes)
    mode_cuts, diagnostic_rows = cut_rounds(rounds, chinext)
    board_report = pd.DataFrame(diagnostic_rows)
    board_report["split"] = np.where(np.arange(len(rounds)) < midpoint, "build", "holdout")
    mixed_rounds = board_report.loc[board_report["split"].eq("holdout") & board_report["both_boards"]]
    contiguous = mixed_rounds["board_switches"].eq(1).mean()
    print(f"Stocks: {len(codes):,} | training rounds: {len(build):,} | holdout rounds: {len(holdout):,}")
    print(f"Holdout rounds with both boards: {len(mixed_rounds):,} | one board switch: {contiguous:.3f}",
          flush=True)

    present = np.zeros((len(build), len(codes)), dtype=np.float32)
    for row, (_, stocks, _) in enumerate(build):
        present[row, stocks] = 1
    left, right = np.triu_indices(len(codes), k=1)
    common = (present.T @ present)[left, right]
    del present
    summaries, assignments, validation, segments = [], [], [], []
    for mode, cuts in mode_cuts.items():
        same = count_same_segment(build, cuts[:midpoint], len(codes))
        labels = build_groups(same, common, left, right, args.min_common, args.min_same_rate)
        del same
        sizes = np.bincount(labels)
        sizes[0] = 0
        report = pd.DataFrame([
            {"mode": mode, "time": time, **holdout_scores(stocks, boundaries, labels)}
            for (time, stocks, _), boundaries in zip(holdout, cuts[midpoint:])
        ])
        validation.append(report)
        summaries.append({
            "mode": mode, "median_segments": report["segments"].median(),
            "median_largest_segment": report["largest_segment"].median(),
            "learned_groups": int(np.count_nonzero(sizes)),
            "largest_group": int(sizes.max(initial=0)),
            "mean_stock_coverage": report["stock_coverage"].mean(),
            "mean_observed_pair_coverage": report["observed_pair_coverage"].mean(),
            "scored_rounds": report["membership_jaccard"].count(),
            "mean_model_pair_retention": report["model_pair_retention"].mean(),
            "mean_membership_jaccard": report["membership_jaccard"].mean(),
        })
        assignments.append(pd.DataFrame({
            "mode": mode, "stock_id": codes, "board": np.where(chinext, "chinext", "other"),
            "group_id": pd.Series(labels, dtype="Int64").where(labels > 0),
            "group_size": sizes[labels],
        }))
        segments.extend(describe_segments(mode, rounds[example], cuts[example], codes, chinext))

    out.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(summaries)
    summary.to_csv(out / "summary.csv", index=False)
    board_report.to_csv(out / "board_switches.csv", index=False)
    pd.concat(assignments, ignore_index=True).to_csv(out / "stock_groups.csv", index=False)
    pd.concat(validation, ignore_index=True).to_csv(out / "round_validation.csv", index=False)
    pd.DataFrame(segments).to_csv(out / "segments.csv", index=False)
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
