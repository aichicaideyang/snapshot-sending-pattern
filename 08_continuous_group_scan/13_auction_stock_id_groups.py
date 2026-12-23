"""Build ascending stock-code groups in one auction round and replay them at other snapshots."""
import argparse
import csv
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd


MODES = ("id_and_board", "board_stream")
PHASES = ("pre_open", "opening_auction", "am", "pm", "closing_auction", "outside_continuous")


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


def choose_continuous_reference(rounds, phases, requested, sessions):
    """Choose the most complete continuous-trading snapshot as the stock-id reference."""
    allowed = set(sessions)
    if requested is not None:
        if requested not in rounds or phases[requested] not in allowed:
            raise ValueError("--continuous-reference-time must match an AM or PM snapshot in the selected session")
        return requested

    candidates = [time for time in rounds if phases[time] in allowed]
    if not candidates:
        raise ValueError("No continuous-trading snapshot found in the selected session")
    return min(candidates, key=lambda time: (-len(rounds[time]), time))


def continuous_reference_scores(rounds, candidate_times, separate, codes, validation_times=None):
    """Score each continuous snapshot as a fixed stock-id grouping reference."""
    if validation_times is None:
        validation_times = candidate_times
    rows = []
    for candidate_time in candidate_times:
        ref_stocks = rounds[candidate_time]
        labels = np.zeros(len(codes), dtype=np.intp)
        labels[ref_stocks] = label_runs(ref_stocks, separate, "board_stream")
        replay = pd.DataFrame([
            score_round(
                rounds[time], label_runs(rounds[time], separate, "board_stream"), labels,
            )
            for time in validation_times if time != candidate_time
        ])
        summary = summarize_replay(replay, len(ref_stocks))
        sizes = np.bincount(labels[ref_stocks])
        rows.append({
            "reference_time": candidate_time,
            "reference_stocks": len(ref_stocks),
            "reference_groups": len(sizes) - 1,
            "non_singleton_groups": int((sizes > 1).sum()),
            "mean_stock_coverage": summary["mean_stock_coverage"],
            "mean_pair_recall": summary["mean_pair_recall"],
            "mean_pair_precision": summary["mean_pair_precision"],
            "mean_membership_jaccard": summary["mean_membership_jaccard"],
            "mean_order_ok_fraction": summary["mean_order_ok_fraction"],
            "exact_match_rate": summary["exact_match_rate"],
        })
    return pd.DataFrame.from_records(rows)


def select_continuous_reference(rounds, candidate_times, separate, codes):
    scores = continuous_reference_scores(rounds, candidate_times, separate, codes)
    ranked = scores.assign(
        _jaccard=scores["mean_membership_jaccard"].fillna(-1),
        _recall=scores["mean_pair_recall"].fillna(-1),
    ).sort_values(
        ["_recall", "_jaccard", "reference_stocks", "reference_groups", "reference_time"],
        ascending=[False, False, False, False, True],
    )
    return ranked.iloc[0]["reference_time"], scores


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
        "exact_match": mutual == union if union else None,
        "order_ok_fraction": 1 - reversed_groups / tested_groups if tested_groups else np.nan,
        "split_pairs": reference_pairs - mutual,
        "mixed_pairs": observed_pairs - mutual,
    }


def summarize_replay(replay, ref_count):
    scored = int(replay["membership_jaccard"].count())
    exact = replay["exact_match"].eq(True)
    all_reference_present = replay["matched_stocks"].eq(ref_count)
    exact_matches = int(exact.sum())
    return {
        "rounds": len(replay), "scored_rounds": scored,
        "exact_match_rounds": exact_matches,
        "exact_match_rate": exact_matches / scored if scored else np.nan,
        "full_reference_rounds": int(all_reference_present.sum()),
        "exact_match_full_reference_rounds": int((exact & all_reference_present).sum()),
        "median_observed_runs": replay["observed_runs"].median(),
        "mean_stock_coverage": replay["stock_coverage"].mean(),
        "mean_reference_coverage": replay["matched_stocks"].mean() / ref_count,
        "mean_observed_pair_coverage": replay["observed_pair_coverage"].mean(),
        "mean_pair_recall": replay["pair_recall"].mean(),
        "mean_pair_precision": replay["pair_precision"].mean(),
        "mean_membership_jaccard": replay["membership_jaccard"].mean(),
        "mean_order_ok_fraction": replay["order_ok_fraction"].mean(),
        "split_pairs": int(replay["split_pairs"].sum()),
        "mixed_pairs": int(replay["mixed_pairs"].sum()),
    }


def cross_group_candidates(reference, destination, outside_largest):
    return outside_largest & (destination > 0) & (destination != reference)


def write_diagnostics(out, rounds, validation, labels, separate, codes, mode):
    """Trace smaller reference fragments that land in a different group's majority."""
    out.mkdir(parents=True, exist_ok=True)
    rounds_seen = np.zeros(len(codes), dtype=np.int64)
    outside_largest_rounds = np.zeros_like(rounds_seen)
    candidate_rounds = np.zeros_like(rounds_seen)
    solo_rounds = np.zeros_like(rounds_seen)
    ref_group_sizes = np.bincount(labels)
    tested_group_rounds = np.zeros_like(ref_group_sizes, dtype=np.int64)
    split_group_rounds = np.zeros_like(tested_group_rounds)
    split_pairs_by_group = np.zeros_like(tested_group_rounds)

    with (out / "stock_change_events.csv").open("w", newline="") as stream:
        events = csv.writer(stream)
        events.writerow([
            "time", "stock_id", "reference_group", "observed_run", "destination_reference_group",
            "same_reference_in_run", "reference_stocks_present", "largest_reference_fragment",
            "destination_group_stocks", "run_stocks_with_reference",
        ])
        for time in validation:
            stocks = rounds[time]
            observed = label_runs(stocks, separate, mode)
            known = labels[stocks] > 0
            stocks, observed = stocks[known], observed[known]
            if not len(stocks):
                continue

            reference = labels[stocks]
            ref_present = np.bincount(reference, minlength=len(ref_group_sizes))
            run_sizes = np.bincount(observed)
            width = len(run_sizes)
            cells, cell_index, sizes = np.unique(
                reference * width + observed, return_inverse=True, return_counts=True,
            )
            cell_ref, cell_run = np.divmod(cells, width)
            largest = np.zeros_like(ref_present)
            np.maximum.at(largest, cell_ref, sizes)
            tested_group_rounds += ref_present >= 2
            split_group_rounds += (ref_present >= 2) & (largest < ref_present)
            split_pairs_by_group += ref_present * (ref_present - 1) // 2
            np.subtract.at(split_pairs_by_group, cell_ref, sizes * (sizes - 1) // 2)

            majority = np.zeros_like(run_sizes)
            majority_sizes = np.zeros_like(run_sizes)
            strict = 2 * sizes > run_sizes[cell_run]
            majority[cell_run[strict]] = cell_ref[strict]
            majority_sizes[cell_run[strict]] = sizes[strict]

            peers_here = sizes[cell_index]
            outside_largest = peers_here < largest[reference]
            destination = majority[observed]
            candidates = cross_group_candidates(reference, destination, outside_largest)
            rounds_seen[stocks] += 1
            outside_largest_rounds[stocks[outside_largest]] += 1
            candidate_rounds[stocks[candidates]] += 1
            solo_rounds[stocks[candidates & (peers_here == 1)]] += 1
            for index in np.flatnonzero(candidates):
                ref_group, run = reference[index], observed[index]
                events.writerow([
                    time, codes[stocks[index]], ref_group, run, destination[index],
                    peers_here[index], ref_present[ref_group], largest[ref_group],
                    majority_sizes[run], run_sizes[run],
                ])

    assigned = labels > 0
    denominator = np.where(rounds_seen > 0, rounds_seen, np.nan)
    stock_report = pd.DataFrame({
        "stock_id": codes[assigned],
        "reference_group": labels[assigned],
        "rounds_seen": rounds_seen[assigned],
        "outside_largest_fragment_rounds": outside_largest_rounds[assigned],
        "cross_group_candidate_rounds": candidate_rounds[assigned],
        "cross_group_candidate_rate": (candidate_rounds / denominator)[assigned],
        "solo_candidate_rounds": solo_rounds[assigned],
    }).sort_values(
        ["cross_group_candidate_rounds", "outside_largest_fragment_rounds", "stock_id"],
        ascending=[False, False, True],
    )
    stock_report.to_csv(out / "stock_diagnostics.csv", index=False)
    pd.DataFrame({
        "reference_group": np.arange(1, len(ref_group_sizes)), "reference_size": ref_group_sizes[1:],
        "tested_rounds": tested_group_rounds[1:], "split_rounds": split_group_rounds[1:],
        "split_pairs": split_pairs_by_group[1:],
    }).sort_values("split_pairs", ascending=False).to_csv(out / "reference_group_diagnostics.csv", index=False)
    return int((candidate_rounds > 0).sum()), int(candidate_rounds.sum())


def trace_stock_rounds(rounds, validation, reference_time, separate, codes, target, out):
    """Replay one stock with the same board_stream cuts as the default diagnostics."""
    ref_stocks = rounds[reference_time]
    labels = np.zeros(len(codes), dtype=np.intp)
    labels[ref_stocks] = label_runs(ref_stocks, separate, "board_stream")
    reference_group = labels[target]
    original = ref_stocks[labels[ref_stocks] == reference_group]
    reference_head = original[0] if len(original) else None
    reference_head_code = codes[reference_head] if reference_head is not None else None

    rows = []
    for time in sorted([reference_time, *validation]):
        stocks = rounds[time]
        positions = np.flatnonzero(stocks == target)
        row = {
            "time": time, "is_reference": time == reference_time, "stock_id": codes[target],
            "reference_group": reference_group or None, "reference_head": reference_head_code,
            "present": bool(len(positions)),
        }
        rows.append(row)
        if not len(positions):
            continue

        position = positions[0]
        observed = label_runs(stocks, separate, "board_stream")
        run = observed[position]
        members = stocks[observed == run]
        head = members[0]
        before, after = stocks[:position], stocks[position + 1:]
        stream_before = before[separate[before] == separate[target]]
        stream_after = after[separate[after] == separate[target]]

        counts = np.bincount(labels[members], minlength=2)
        counts[0] = 0  # Unknown reference labels do not vote.
        majority = int(counts.argmax())
        if 2 * counts[majority] <= counts.sum():
            majority = 0

        peers_here, largest, candidate = None, None, None
        if reference_group:
            peers_here = int(counts[reference_group])
            largest = int(np.bincount(observed[labels[stocks] == reference_group]).max())
            candidate = bool(cross_group_candidates(reference_group, majority, peers_here < largest))

        row.update({
            "arrival_rank": position + 1, "observed_run": run, "observed_head": codes[head],
            "observed_run_size": len(members), "head_reference_group": labels[head] or None,
            "reference_head_present": bool((stocks == reference_head).any()) if reference_group else None,
            "same_head_as_reference": bool(head == reference_head) if reference_group else None,
            "prev_stock": codes[before[-1]] if len(before) else None,
            "next_stock": codes[after[0]] if len(after) else None,
            "prev_in_stream": codes[stream_before[-1]] if len(stream_before) else None,
            "next_in_stream": codes[stream_after[0]] if len(stream_after) else None,
            "majority_reference_group": majority or None, "same_reference_in_run": peers_here,
            "largest_reference_fragment": largest, "cross_group_candidate": candidate,
        })

    report = pd.DataFrame.from_records(rows, columns=[
        "time", "is_reference", "stock_id", "present", "reference_group", "reference_head",
        "arrival_rank", "observed_run", "observed_head", "observed_run_size",
        "head_reference_group", "reference_head_present", "same_head_as_reference",
        "prev_stock", "next_stock", "prev_in_stream", "next_in_stream", "majority_reference_group",
        "same_reference_in_run", "largest_reference_fragment", "cross_group_candidate",
    ])
    for column in (
        "reference_group", "arrival_rank", "observed_run", "observed_run_size", "head_reference_group",
        "majority_reference_group", "same_reference_in_run", "largest_reference_fragment",
    ):
        report[column] = report[column].astype("Int64")
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"stock_trace_{codes[target]}.csv"
    report.to_csv(path, index=False)
    print(
        f"Stock {codes[target]} | reference group: {reference_group or 'unassigned'} | "
        f"reference head: {reference_head_code or 'unassigned'}"
    )
    print(report[[
        "time", "present", "observed_run", "observed_head", "head_reference_group",
        "prev_in_stream", "next_in_stream",
        "majority_reference_group", "cross_group_candidate",
    ]].to_string(index=False))
    print(f"Saved to {path}")


def report_group_hops(rounds, validation, ref_stocks, separate, codes, out, include_reference=False):
    """Count group combinations using each observed run head's fixed reference label."""
    labels = np.zeros(len(codes), dtype=np.intp)
    labels[ref_stocks] = label_runs(ref_stocks, separate, "board_stream")
    visits = np.zeros((len(codes), labels.max() + 1), dtype=np.int32)
    last_group = np.zeros(len(codes), dtype=np.intp)
    stock_switches = np.zeros(len(codes), dtype=np.int32)
    directional_switches = Counter()
    switching_stocks = defaultdict(set)
    round_rows = []
    if include_reference:
        visits[ref_stocks, labels[ref_stocks]] += 1
        last_group[ref_stocks] = labels[ref_stocks]

    for time in validation:
        stocks = rounds[time]
        observed = label_runs(stocks, separate, "board_stream")
        runs, first = np.unique(observed, return_index=True)
        run_groups = np.zeros(len(runs) + 1, dtype=np.intp)
        run_groups[runs] = labels[stocks[first]]
        current = run_groups[observed]
        mapped_runs = int(np.count_nonzero(run_groups[1:]))
        mapped = current > 0
        round_rows.append((
            time, len(stocks), len(runs), mapped_runs,
            int(mapped.sum()), int((~mapped).sum()),
            int(np.unique(current[mapped]).size) if mapped.any() else 0,
        ))
        visits[stocks, current] += 1

        stocks, current = stocks[mapped], current[mapped]
        previous = last_group[stocks]
        switched = (previous > 0) & (previous != current)
        stock_switches[stocks[switched]] += 1
        for stock, before, after in zip(stocks[switched], previous[switched], current[switched]):
            directional_switches[before, after] += 1
            switching_stocks[min(before, after), max(before, after)].add(stock)
        last_group[stocks] = current

    matched_rounds = visits[:, 1:].sum(axis=1)
    seen_members = np.bincount(labels[visits.sum(axis=1) > 0], minlength=visits.shape[1])
    stocks_by_pair = defaultdict(list)
    combined = Counter()
    stock_rows = []
    for stock in np.flatnonzero(np.count_nonzero(visits[:, 1:], axis=1) >= 2):
        groups = tuple(np.flatnonzero(visits[stock, 1:]) + 1)
        combined[groups] += 1
        for pair in combinations(groups, 2):
            stocks_by_pair[pair].append(stock)
        stock_rows.append((
            codes[stock], labels[stock] or None, "+".join(map(str, groups)),
            ",".join(f"{group}:{visits[stock, group]}" for group in groups),
            matched_rounds[stock], visits[stock, 0], stock_switches[stock],
        ))

    pair_rows = []
    for (a, b), stocks in stocks_by_pair.items():
        from_a = int(np.count_nonzero(labels[stocks] == a))
        from_b = int(np.count_nonzero(labels[stocks] == b))
        pair_rows.append((
            a, b, len(stocks), from_a, seen_members[a], from_b, seen_members[b],
            len(switching_stocks[a, b]), directional_switches[a, b], directional_switches[b, a],
        ))
    pairs = pd.DataFrame.from_records(pair_rows, columns=[
        "group_a", "group_b", "stocks_seen_in_both",
        "stocks_from_group_a", "group_a_observed_members", "stocks_from_group_b", "group_b_observed_members",
        "direct_switch_stocks", "a_to_b_switches", "b_to_a_switches",
    ]).sort_values(
        ["stocks_seen_in_both", "direct_switch_stocks", "group_a", "group_b"],
        ascending=[False, False, True, True],
    )
    stocks = pd.DataFrame.from_records(stock_rows, columns=[
        "stock_id", "reference_group", "groups_visited", "rounds_by_group",
        "mapped_rounds", "unmapped_rounds", "switches",
    ]).sort_values(["switches", "stock_id"], ascending=[False, True])
    stocks["reference_group"] = stocks["reference_group"].astype("Int64")
    exact_combinations = pd.DataFrame.from_records(
        [("+".join(map(str, groups)), count) for groups, count in sorted(combined.items())],
        columns=["groups_visited", "stock_count"],
    ).sort_values("stock_count", ascending=False, kind="stable")
    ref_observed = label_runs(ref_stocks, separate, "board_stream")
    ref_groups, ref_first = np.unique(ref_observed, return_index=True)
    ref_sizes = np.bincount(ref_observed)
    reference_summary = pd.DataFrame.from_records(
        [
            (group, codes[ref_stocks[first]], int(ref_sizes[group]), bool(separate[ref_stocks[first]]))
            for group, first in zip(ref_groups, ref_first)
        ],
        columns=["reference_group", "reference_head", "group_size", "separate_prefix"],
    )
    round_summary = pd.DataFrame.from_records(
        round_rows,
        columns=[
            "time", "stocks", "observed_runs", "mapped_runs", "mapped_stocks",
            "unmapped_stocks", "mapped_reference_groups",
        ],
    )

    out.mkdir(parents=True, exist_ok=True)
    reference_summary.to_csv(out / "reference_group_summary.csv", index=False)
    round_summary.to_csv(out / "continuous_round_summary.csv", index=False)
    pairs.to_csv(out / "group_pair_hops.csv", index=False)
    stocks.to_csv(out / "stock_hop_groups.csv", index=False)
    exact_combinations.to_csv(out / "group_hop_combinations.csv", index=False)
    print(
        f"Reference groups: {len(ref_groups):,} | "
        f"Stocks visiting multiple reference groups: {len(stocks):,} | "
        f"group pairs: {len(pairs):,} | mapped observations: {matched_rounds.sum():,}/{visits.sum():,}"
    )
    if not pairs.empty:
        print(pairs.head(20).to_string(index=False))
    print(f"Saved to {out}")


def report_continuous_consensus(
    rounds, candidate_times, reference_time, separate, codes, out, score_all_references=True,
):
    """Keep stock labels fixed and report runs that mix multiple reference groups."""
    ref_stocks = rounds[reference_time]
    labels = np.zeros(len(codes), dtype=np.intp)
    labels[ref_stocks] = label_runs(ref_stocks, separate, "board_stream")
    validation = [time for time in candidate_times if time != reference_time]

    reference_observed = label_runs(ref_stocks, separate, "board_stream")
    reference_groups, first = np.unique(reference_observed, return_index=True)
    reference_sizes = np.bincount(reference_observed)
    reference_summary = pd.DataFrame.from_records(
        [
            (
                group, codes[ref_stocks[position]], int(reference_sizes[group]),
                bool(separate[ref_stocks[position]]),
            )
            for group, position in zip(reference_groups, first)
        ],
        columns=["reference_group", "reference_head", "group_size", "separate_prefix"],
    )

    mixed_events = []
    mixed_rounds_by_stock = defaultdict(set)
    mixed_runs_by_stock = Counter()
    mixed_groups_by_stock = defaultdict(set)
    pair_rounds = defaultdict(set)
    pair_runs = Counter()
    pair_stocks = defaultdict(set)
    joint_rounds = defaultdict(set)
    same_run_rounds = defaultdict(set)
    block_adjacent_rounds = defaultdict(set)
    interleaved_rounds = defaultdict(set)
    round_rows = []

    for time in validation:
        stocks = rounds[time]
        observed = label_runs(stocks, separate, "board_stream")
        run_ids = np.unique(observed)
        pure_runs = mixed_runs = unknown_runs = 0
        mixed_stocks = set()
        known_stocks = int(np.count_nonzero(labels[stocks]))
        present_groups = tuple(sorted(set(labels[stocks]) - {0}))
        for pair in combinations(present_groups, 2):
            joint_rounds[pair].add(time)

        for run in run_ids:
            members = stocks[observed == run]
            member_labels = labels[members]
            known = member_labels > 0
            groups = tuple(np.unique(member_labels[known]))
            if not groups:
                unknown_runs += 1
                continue
            if len(groups) == 1:
                pure_runs += 1
                continue

            mixed_runs += 1
            known_members = members[known]
            full_sequence = []
            for label in member_labels:
                label = int(label)
                if not full_sequence or full_sequence[-1] != label:
                    full_sequence.append(label)
            group_sequence = tuple(label for label in full_sequence if label)
            unknown_break = 0 in full_sequence
            mixed_stocks.update(known_members)
            unknown_count = int((~known).sum())
            mixed_events.append((
                time, int(run), codes[members[0]], len(members), "+".join(map(str, groups)),
                len(groups), len(known_members), unknown_count,
                ",".join(codes[known_members]), ">".join(map(str, group_sequence)),
                any(group_sequence.count(group) > 1 for group in groups), unknown_break,
            ))
            for stock in known_members:
                mixed_rounds_by_stock[stock].add(time)
                mixed_runs_by_stock[stock] += 1
                mixed_groups_by_stock[stock].update(groups)
            for pair in combinations(groups, 2):
                pair_rounds[pair].add(time)
                pair_runs[pair] += 1
                # A third group in the run contributes to its own pairs only.
                a, b = pair
                pair_stocks[pair].update(members[(member_labels == a) | (member_labels == b)])
                same_run_rounds[pair].add(time)
                if any({left, right} == {a, b} for left, right in zip(full_sequence, full_sequence[1:])):
                    block_adjacent_rounds[pair].add(time)
                if group_sequence.count(a) > 1 or group_sequence.count(b) > 1:
                    interleaved_rounds[pair].add(time)

        round_rows.append((
            time, len(stocks), len(run_ids), pure_runs, mixed_runs, unknown_runs,
            known_stocks, len(mixed_stocks),
        ))

    mixed_stock_rows = []
    for stock in sorted(mixed_rounds_by_stock):
        groups = tuple(sorted(mixed_groups_by_stock[stock]))
        own_group = int(labels[stock])
        others = tuple(group for group in groups if group != own_group)
        mixed_stock_rows.append((
            codes[stock], own_group, "+".join(map(str, groups)), "+".join(map(str, others)),
            len(mixed_rounds_by_stock[stock]), mixed_runs_by_stock[stock],
        ))

    pair_rows = []
    for (group_a, group_b), stocks in pair_stocks.items():
        pair_rows.append((
            group_a, group_b, len(pair_rounds[(group_a, group_b)]),
            pair_runs[(group_a, group_b)], len(stocks),
            int(np.count_nonzero(labels[list(stocks)] == group_a)),
            int(np.count_nonzero(labels[list(stocks)] == group_b)),
            int(reference_sizes[group_a]), int(reference_sizes[group_b]),
        ))

    score_times = candidate_times if score_all_references else [reference_time]
    candidate_scores = continuous_reference_scores(
        rounds, score_times, separate, codes, validation_times=candidate_times,
    )
    candidate_scores["selected"] = candidate_scores["reference_time"].eq(reference_time)
    round_summary = pd.DataFrame.from_records(
        round_rows,
        columns=[
            "time", "stocks", "observed_runs", "pure_runs", "mixed_runs", "unknown_runs",
            "known_stocks", "mixed_stocks",
        ],
    )
    events = pd.DataFrame.from_records(mixed_events, columns=[
        "time", "observed_run", "run_head", "run_size", "reference_groups_in_run",
        "reference_group_count", "known_stocks", "unknown_stocks", "known_stock_ids",
        "group_sequence", "interleaved", "unknown_break",
    ])
    mixed_stocks = pd.DataFrame.from_records(mixed_stock_rows, columns=[
        "stock_id", "reference_group", "mixed_groups", "other_groups", "mixed_rounds", "mixed_runs",
    ])
    pairs = pd.DataFrame.from_records(pair_rows, columns=[
        "group_a", "group_b", "mixed_rounds", "mixed_runs", "mixed_stock_count",
        "stocks_from_group_a", "stocks_from_group_b", "group_a_reference_size", "group_b_reference_size",
    ]).sort_values(
        ["mixed_stock_count", "mixed_rounds", "group_a", "group_b"],
        ascending=[False, False, True, True],
    )
    overlap_rows = []
    for pair in sorted(joint_rounds):
        group_a, group_b = pair
        joint = len(joint_rounds[pair])
        same = len(same_run_rounds[pair])
        separated = joint - same
        overlap_rows.append((
            group_a, group_b, int(reference_sizes[group_a]), int(reference_sizes[group_b]),
            joint, same, separated, same / joint, separated / joint,
            len(block_adjacent_rounds[pair]), len(interleaved_rounds[pair]),
            len(interleaved_rounds[pair]) / same if same else np.nan,
            len(pair_stocks[pair]),
        ))
    overlap = pd.DataFrame.from_records(overlap_rows, columns=[
        "group_a", "group_b", "group_a_reference_size", "group_b_reference_size",
        "joint_rounds", "same_run_rounds", "separated_rounds", "same_run_rate",
        "separated_rate", "block_adjacent_rounds", "interleaved_rounds",
        "interleaved_rate_given_same_run", "mixed_run_stock_count",
    ]).sort_values(
        ["same_run_rate", "joint_rounds", "interleaved_rate_given_same_run", "group_a", "group_b"],
        ascending=[False, False, True, True, True],
    )

    out.mkdir(parents=True, exist_ok=True)
    candidate_scores.to_csv(out / "reference_candidate_scores.csv", index=False)
    reference_summary.to_csv(out / "reference_group_summary.csv", index=False)
    round_summary.to_csv(out / "continuous_round_summary.csv", index=False)
    events.to_csv(out / "mixed_run_events.csv", index=False)
    mixed_stocks.to_csv(out / "mixed_run_stocks.csv", index=False)
    pairs.to_csv(out / "mixed_group_pairs.csv", index=False)
    overlap.to_csv(out / "group_overlap_pairs.csv", index=False)
    print(
        f"Reference groups: {len(reference_groups):,} | "
        f"mixed runs: {len(events):,} | "
        f"stocks in mixed runs: {len(mixed_stocks):,} | mixed group pairs: {len(pairs):,}"
    )
    if not pairs.empty:
        print(pairs.head(20).to_string(index=False))
    if not overlap.empty:
        print("Group overlap pairs:")
        print(overlap.head(20).to_string(index=False))
    print(f"Saved to {out}")


def report_continuous_heads(rounds, times, separate, codes, out):
    """Report every continuous-trading run head and each stock's replacements."""
    head_counts = np.zeros(len(codes), dtype=np.int64)
    present_counts = np.zeros(len(codes), dtype=np.int64)
    non_head_counts = np.zeros(len(codes), dtype=np.int64)
    replacement_counts = defaultdict(Counter)
    run_rows = []
    event_rows = []

    for time in times:
        stocks = rounds[time]
        observed = label_runs(stocks, separate, "board_stream")
        run_ids, first = np.unique(observed, return_index=True)
        heads = np.zeros(observed.max() + 1, dtype=np.intp)
        heads[run_ids] = stocks[first]
        observed_heads = heads[observed]
        run_sizes = np.bincount(observed)

        for run, position in zip(run_ids, first):
            run_positions = np.flatnonzero(observed == run)
            size = len(run_positions)
            head = stocks[position]
            run_rows.append((
                time, int(run), codes[head], size, int(run_positions[0] + 1),
                int(run_positions[-1] + 1), "300" if separate[head] else "other",
            ))
            head_counts[head] += 1

        present_counts[stocks] += 1
        is_head = stocks == observed_heads
        non_head_stocks = stocks[~is_head]
        non_head_heads = observed_heads[~is_head]
        non_head_positions = np.flatnonzero(~is_head)
        non_head_counts[non_head_stocks] += 1
        for stock, head, position in zip(non_head_stocks, non_head_heads, non_head_positions):
            replacement_counts[stock][head] += 1
            run = observed[position]
            event_rows.append((
                time, codes[stock], int(position + 1), int(run), codes[head], int(run_sizes[run]),
                "300" if separate[head] else "other",
            ))

    head_rows = [
        (codes[stock], int(head_counts[stock]))
        for stock in np.flatnonzero(head_counts)
    ]
    head_frequency = pd.DataFrame.from_records(
        head_rows, columns=["head_stock_id", "head_count"],
    ).sort_values(["head_count", "head_stock_id"], ascending=[False, True], kind="stable")

    summary_rows = []
    for stock in np.flatnonzero(present_counts):
        replacements = replacement_counts[stock]
        summary_rows.append((
            codes[stock], int(present_counts[stock]), int(head_counts[stock]),
            int(non_head_counts[stock]),
            ";".join(f"{codes[head]}:{count}" for head, count in replacements.most_common()),
        ))
    stock_summary = pd.DataFrame.from_records(summary_rows, columns=[
        "stock_id", "present_rounds", "as_head_count", "as_non_head_count", "replacement_heads",
    ]).sort_values(["as_head_count", "stock_id"], ascending=[False, True], kind="stable")

    runs = pd.DataFrame.from_records(run_rows, columns=[
        "time", "observed_run", "head_stock_id", "run_size", "start_rank", "end_rank", "stream",
    ])
    events = pd.DataFrame.from_records(event_rows, columns=[
        "time", "stock_id", "arrival_rank", "observed_run", "observed_head", "run_size", "stream",
    ])
    round_summary = runs.groupby("time", sort=False).agg(
        observed_runs=("observed_run", "size"),
        ordinary_runs=("stream", lambda values: int((values == "other").sum())),
        separate_prefix_runs=("stream", lambda values: int((values == "300").sum())),
    ).reset_index()

    out.mkdir(parents=True, exist_ok=True)
    round_summary.to_csv(out / "continuous_round_head_counts.csv", index=False)
    runs.to_csv(out / "continuous_run_heads.csv", index=False)
    head_frequency.to_csv(out / "head_frequency.csv", index=False)
    stock_summary.to_csv(out / "stock_head_summary.csv", index=False)
    events.to_csv(out / "stock_non_head_events.csv", index=False)
    print(
        f"Continuous snapshots: {len(times):,} | "
        f"total runs: {len(runs):,} | distinct head IDs: {len(head_frequency):,} | "
        f"non-head events: {len(events):,}"
    )
    print(f"Saved to {out}")


def report_continuous_max_runs(rounds, times, separate, codes, out):
    """Find every continuous-trading snapshot with the maximum run count."""
    round_rows = []
    run_rows = []
    for time in times:
        stocks = rounds[time]
        observed = label_runs(stocks, separate, "board_stream")
        run_ids, first = np.unique(observed, return_index=True)
        stream = np.where(separate[stocks[first]], "300", "other")
        sizes = np.bincount(observed)[run_ids]
        for run, position, size, current_stream in zip(run_ids, first, sizes, stream):
            positions = np.flatnonzero(observed == run)
            run_rows.append((
                time, int(run), codes[stocks[position]], int(size),
                int(positions[0] + 1), int(positions[-1] + 1), current_stream,
            ))
        round_rows.append((
            time, len(run_ids), int(np.count_nonzero(stream == "other")),
            int(np.count_nonzero(stream == "300")),
        ))

    rounds_report = pd.DataFrame.from_records(round_rows, columns=[
        "time", "observed_runs", "ordinary_runs", "separate_prefix_runs",
    ])
    max_runs = int(rounds_report["observed_runs"].max())
    max_times = rounds_report.loc[rounds_report["observed_runs"] == max_runs].copy()
    runs_report = pd.DataFrame.from_records(run_rows, columns=[
        "time", "observed_run", "head_stock_id", "run_size", "start_rank", "end_rank", "stream",
    ])
    max_heads = runs_report[runs_report["time"].isin(max_times["time"])]

    out.mkdir(parents=True, exist_ok=True)
    rounds_report.to_csv(out / "continuous_round_run_counts.csv", index=False)
    max_times.to_csv(out / "maximum_run_times.csv", index=False)
    max_heads.to_csv(out / "maximum_run_heads.csv", index=False)
    print(
        f"Continuous snapshots: {len(times):,} | maximum runs: {max_runs:,} | "
        f"times at maximum: {len(max_times):,}"
    )
    print(max_times.to_string(index=False))
    print(f"Saved to {out}")


def report_continuous_run_sizes(rounds, times, separate, codes, out):
    """Report the stock count of every continuous-trading increasing run."""
    run_rows = []
    for time in times:
        stocks = rounds[time]
        observed = label_runs(stocks, separate, "board_stream")
        run_ids, first = np.unique(observed, return_index=True)
        sizes = np.bincount(observed)[run_ids]
        for run, position, size in zip(run_ids, first, sizes):
            positions = np.flatnonzero(observed == run)
            head = stocks[position]
            run_rows.append((
                time, int(run), codes[head], int(size),
                int(positions[0] + 1), int(positions[-1] + 1),
                "300" if separate[head] else "other",
            ))

    runs = pd.DataFrame.from_records(run_rows, columns=[
        "time", "observed_run", "head_stock_id", "stock_count",
        "start_rank", "end_rank", "stream",
    ])
    distribution = runs.groupby("stock_count", as_index=False).agg(
        segment_count=("stock_count", "size"),
        ordinary_segment_count=("stream", lambda values: int((values == "other").sum())),
        separate_prefix_segment_count=("stream", lambda values: int((values == "300").sum())),
    ).sort_values("stock_count")
    distribution["segment_fraction"] = distribution["segment_count"] / len(runs)

    out.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out / "continuous_run_sizes.csv", index=False)
    distribution.to_csv(out / "run_size_distribution.csv", index=False)
    print(
        f"Continuous snapshots: {len(times):,} | total runs: {len(runs):,} | "
        f"minimum stocks per run: {int(runs['stock_count'].min()):,} | "
        f"maximum stocks per run: {int(runs['stock_count'].max()):,}"
    )
    print(distribution.to_string(index=False))
    print(f"Saved to {out}")


def merge_reference_heads(rounds, validation, ref_stocks, separate, codes, out):
    """Join reference groups when their fixed first stocks share an increasing run."""
    ref_labels = label_runs(ref_stocks, separate, "board_stream")
    groups, first = np.unique(ref_labels, return_index=True)
    heads = ref_stocks[first]
    head_group = np.zeros(len(codes), dtype=np.intp)
    head_group[heads] = groups
    components = np.arange(len(groups) + 1, dtype=np.intp)
    head_runs = np.zeros((len(validation), len(components)), dtype=np.int32)
    events = []

    for row, time in enumerate(validation):
        stocks = rounds[time]
        observed = label_runs(stocks, separate, "board_stream")
        present_heads = head_group[stocks]
        positions = np.flatnonzero(present_heads)
        head_runs[row, present_heads[positions]] = observed[positions]

        # Neighbors in each run suffice to join every head in that run.
        positions = positions[np.argsort(observed[positions], kind="stable")]
        same_run = observed[positions[:-1]] == observed[positions[1:]]
        for left, right in zip(positions[:-1][same_run], positions[1:][same_run]):
            a, b = present_heads[left], present_heads[right]
            first_component, second_component = sorted((components[a], components[b]))
            if first_component == second_component:
                continue
            components[components == second_component] = first_component
            events.append((time, a, b, left + 1, right + 1, observed[left]))

    _, merged = np.unique(components[groups], return_inverse=True)
    mapping = np.r_[0, merged + 1]
    stock_groups = mapping[ref_labels]
    group_sizes = np.bincount(stock_groups)
    reference_sizes = np.bincount(ref_labels)
    head_report = pd.DataFrame({
        "reference_group": groups, "head_stock_id": codes[heads], "head_reference_rank": first + 1,
        "reference_group_size": reference_sizes[groups], "separate_prefix": separate[heads],
        "head_rounds_seen": np.count_nonzero(head_runs[:, groups], axis=0),
        "merged_group": mapping[groups], "merged_group_size": group_sizes[mapping[groups]],
    })

    event_rows = []
    for time, a, b, rank_a, rank_b, run in events:
        present = (head_runs[:, a] > 0) & (head_runs[:, b] > 0)
        together = present & (head_runs[:, a] == head_runs[:, b])
        event_rows.append((
            time, a, b, codes[heads[a - 1]], codes[heads[b - 1]], rank_a, rank_b, run,
            int(present.sum()), int(together.sum()),
        ))
    out.mkdir(parents=True, exist_ok=True)
    head_report.to_csv(out / "head_groups.csv", index=False)
    pd.DataFrame.from_records(event_rows, columns=[
        "merge_time", "reference_group_a", "reference_group_b", "head_a", "head_b",
        "arrival_rank_a", "arrival_rank_b", "observed_run", "joint_rounds", "same_run_rounds",
    ]).to_csv(out / "head_merge_events.csv", index=False)
    pd.DataFrame({
        "stock_id": codes[ref_stocks], "reference_group": ref_labels, "merged_group": stock_groups,
    }).to_csv(out / "merged_stock_groups.csv", index=False)

    other = head_report.loc[~head_report["separate_prefix"], "merged_group"]
    selected = head_report.loc[head_report["separate_prefix"], "merged_group"]
    print(f"Head groups: {len(groups):,} -> {len(group_sizes) - 1:,} | largest: {group_sizes.max():,} stocks")
    print(
        f"Other codes: {len(other):,} -> {other.nunique():,} | "
        f"Separate prefixes: {len(selected):,} -> {selected.nunique():,} | rounds: {len(validation):,}"
    )
    print(f"Saved to {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Raw CSV with clock, time, and stock_id for one trading day")
    parser.add_argument("--auction-time", help="Use this exact non-continuous time, e.g. 09:03:39.000")
    parser.add_argument("--continuous-reference-time",
                        help="Use this exact AM or PM snapshot as the stock-id reference for --continuous-hops")
    parser.add_argument("--session", choices=("continuous", *PHASES, "all"), default="continuous",
                        help="Replay one phase, both continuous phases, or all snapshots except the reference")
    parser.add_argument("--separate-prefixes", nargs="+",
                        help="Six-digit stock code prefixes to group separately (default: 300)")
    parser.add_argument("--no-separate-prefixes", action="store_true",
                        help="Keep all stock IDs in one increasing sequence")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--diagnose", nargs="?", choices=MODES, const="board_stream",
                         help="Write stock and reference-group diagnostics (default mode: board_stream)")
    actions.add_argument("--merge-heads", action="store_true",
                         help="Merge reference groups when their first stocks share any run in the selected scope")
    actions.add_argument("--trace-stock", metavar="STOCK_ID",
                         help="Print one stock's run and queue head at the reference and each selected snapshot")
    actions.add_argument("--group-hops", action="store_true",
                         help="Count visits and switches between observed run heads' reference groups")
    actions.add_argument("--continuous-hops", action="store_true",
                         help="Use only AM/PM snapshots, build stock-id groups from the most complete one, and count hops")
    actions.add_argument("--continuous-heads", action="store_true",
                         help="List every continuous-trading run head and each stock's non-head replacements")
    actions.add_argument("--continuous-max-runs", action="store_true",
                         help="Find continuous-trading snapshots with the maximum number of increasing runs")
    actions.add_argument("--continuous-run-sizes", action="store_true",
                         help="Report the stock count of every continuous-trading increasing run")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.no_separate_prefixes and args.separate_prefixes is not None:
        parser.error("--no-separate-prefixes cannot be combined with --separate-prefixes")
    if args.no_separate_prefixes:
        args.separate_prefixes = []
    elif args.separate_prefixes is None:
        args.separate_prefixes = ["300"]
    if any(len(prefix) != 3 or not prefix.isascii() or not prefix.isdecimal()
           for prefix in args.separate_prefixes):
        parser.error("Each prefix must be three decimal digits")

    try:
        rounds, codes = read_rounds(args.csv)
        phases = {time: phase(time) for time in rounds}
        separate = np.isin([code[:3] for code in codes], args.separate_prefixes)
        if args.continuous_heads or args.continuous_max_runs or args.continuous_run_sizes:
            if args.auction_time or args.continuous_reference_time:
                raise ValueError("--continuous-heads, --continuous-max-runs, and --continuous-run-sizes cannot use an auction or reference time")
            if args.session not in ("continuous", "am", "pm"):
                raise ValueError("--continuous-heads, --continuous-max-runs, and --continuous-run-sizes only support --session continuous, am, or pm")
            continuous_sessions = ("am", "pm") if args.session == "continuous" else (args.session,)
            continuous_times = sorted(
                time for time in rounds if phases[time] in continuous_sessions
            )
            if not continuous_times:
                raise ValueError("No continuous-trading snapshot found in the selected session")
        elif args.continuous_hops:
            if args.auction_time:
                raise ValueError("--auction-time cannot be combined with --continuous-hops")
            if args.session not in ("continuous", "am", "pm"):
                raise ValueError("--continuous-hops only supports --session continuous, am, or pm")
            continuous_sessions = ("am", "pm") if args.session == "continuous" else (args.session,)
            continuous_times = sorted(
                time for time in rounds if phases[time] in continuous_sessions
            )
            if args.continuous_reference_time:
                reference_time = choose_continuous_reference(
                    rounds, phases, args.continuous_reference_time, continuous_sessions,
                )
            else:
                reference_time, _ = select_continuous_reference(
                    rounds, continuous_times, separate, codes,
                )
        else:
            if args.continuous_reference_time:
                raise ValueError("--continuous-reference-time requires --continuous-hops")
            reference_time = choose_reference(rounds, phases, args.auction_time)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if args.continuous_heads:
        out = args.out / args.csv.stem / "13_continuous_stock_id_heads" / args.session
        report_continuous_heads(rounds, continuous_times, separate, codes, out)
        return
    if args.continuous_max_runs:
        out = args.out / args.csv.stem / "13_continuous_stock_id_heads" / args.session / "maximum_runs"
        report_continuous_max_runs(rounds, continuous_times, separate, codes, out)
        return
    if args.continuous_run_sizes:
        out = args.out / args.csv.stem / "13_continuous_stock_id_heads" / args.session / "run_sizes"
        report_continuous_run_sizes(rounds, continuous_times, separate, codes, out)
        return
    if args.continuous_hops:
        validation = sorted(
            time for time in rounds
            if time != reference_time and phases[time] in continuous_sessions
        )
    else:
        sessions = ("am", "pm") if args.session == "continuous" else (args.session,)
        validation = sorted(
            time for time in rounds
            if time != reference_time and (args.session == "all" or phases[time] in sessions)
        )
    if not validation and args.trace_stock is None:
        parser.error("No snapshots outside the reference in the selected scope")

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

    analysis_name = "13_continuous_stock_id_groups" if args.continuous_hops else "13_auction_stock_id_groups"
    out = args.out / args.csv.stem / analysis_name / reference_time.replace(":", "") / args.session
    if args.trace_stock is not None:
        stock = args.trace_stock
        if not (1 <= len(stock) <= 6 and stock.isascii() and stock.isdecimal()):
            parser.error("--trace-stock must contain one to six decimal digits")
        match = np.flatnonzero(codes == stock.zfill(6))
        if not len(match):
            parser.error(f"Stock {stock.zfill(6)} does not appear in the CSV")
        trace_stock_rounds(rounds, validation, reference_time, separate, codes, match[0], out)
        return
    if args.merge_heads:
        merge_reference_heads(rounds, validation, ref_stocks, separate, codes, out / "head_merges")
        return
    if args.group_hops:
        report_group_hops(rounds, validation, ref_stocks, separate, codes, out / "group_hops")
        return
    if args.continuous_hops:
        report_continuous_consensus(
            rounds, continuous_times, reference_time, separate, codes,
            out / "continuous_consensus",
            score_all_references=args.continuous_reference_time is None,
        )
        return

    reference_rows, validations, summaries = [], [], []
    diagnostics = None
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
            **summarize_replay(replay, ref_count),
        })
        if mode == args.diagnose:
            diagnostic_out = out / "diagnostics" / mode
            diagnostics = write_diagnostics(diagnostic_out, rounds, validation, labels, separate, codes, mode)

    out.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(summaries)
    summary.to_csv(out / "summary.csv", index=False)
    pd.concat(reference_rows, ignore_index=True).to_csv(out / "reference_groups.csv", index=False)
    round_report = pd.concat(validations, ignore_index=True)
    round_report.to_csv(out / "round_validation.csv", index=False)
    phase_report = pd.DataFrame([
        {"mode": mode, "phase": current_phase, **summarize_replay(replay, ref_count)}
        for (mode, current_phase), replay in round_report.groupby(["mode", "phase"], sort=False)
    ])
    phase_report.to_csv(out / "phase_summary.csv", index=False)
    print(summary[[
        "mode", "reference_groups", "non_singleton_groups", "largest_group",
        "median_observed_runs", "mean_stock_coverage",
        "mean_pair_recall", "mean_membership_jaccard", "mean_order_ok_fraction",
    ]].to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    if args.session == "all":
        print(phase_report[[
            "mode", "phase", "mean_reference_coverage", "mean_pair_recall",
            "mean_pair_precision", "mean_membership_jaccard", "exact_match_rounds", "scored_rounds",
        ]].to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    if diagnostics is not None:
        split, mixed = summary.loc[summary["mode"].eq(args.diagnose), ["split_pairs", "mixed_pairs"]].iloc[0]
        print(f"{args.diagnose} | Split pairs: {split:,} | Mixed pairs: {mixed:,}")
        stocks, events = diagnostics
        print(f"Cross-group candidate stocks: {stocks:,} | events: {events:,}")
        print(f"Diagnostics saved to {diagnostic_out}")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
