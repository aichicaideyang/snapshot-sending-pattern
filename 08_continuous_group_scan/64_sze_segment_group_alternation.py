"""Replay final_groups.csv on continuous-trading ascending runs from script 62."""

import argparse
import csv
import importlib
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd


SOURCE = importlib.import_module("62_continuous_run_counts")
RUNS = (
    SOURCE
    if hasattr(SOURCE, "prepare_runs")
    else importlib.import_module("63_continuous_run_lengths")
)
UNKNOWN = -1
MIXED = -2


def ratio(a, b):
    return a / b if b else np.nan


def load_groups(path):
    if path.is_dir():
        path = path / "final_groups.csv"
    members = pd.read_csv(
        path, usecols=["stock_id", "group_id"], dtype={"stock_id": "int64", "group_id": "int64"}
    )
    if members.empty or members.isna().any().any():
        raise ValueError(f"Empty or incomplete group file: {path}")
    members = members.drop_duplicates()
    if members.stock_id.duplicated().any():
        raise ValueError("A stock belongs to multiple groups")
    # Dense codes only index arrays. Reports use the supplied group IDs.
    codes, names = pd.factorize(members.group_id, sort=True)
    return pd.Index(members.stock_id), codes, [str(g) for g in names]


def edges_from_changes(changes):
    return np.r_[0, np.flatnonzero(changes) + 1, len(changes) + 1]


def blocks(labels, names):
    edges = edges_from_changes(labels[1:] != labels[:-1])
    ids = labels[edges[:-1]]
    sizes = np.diff(edges)
    description = "+".join(f"{names[g] if g >= 0 else '?'}x{n}" for g, n in zip(ids, sizes))
    return ids, sizes, description


def cycle_status(ids):
    """A repeated permutation of the observed groups, allowing a partial last lap."""
    if any(g < 0 for g in ids):
        return "unresolved"
    k = len(set(ids))
    if k < 2 or len(ids) < 2 * k:
        return "too_short"
    if len(set(ids[:k])) != k or any(g != ids[i % k] for i, g in enumerate(ids)):
        return "irregular"
    return "alternating_pair" if k == 2 else "cycle"


def describe_segments(writer, time, stocks, clocks, labels, edges, names, patterns):
    # Keep one classification per ID run for the statistics. Display every
    # group in arrival order, including switches inside a mixed run.
    ids, sequence = [], []
    for number, (a, b) in enumerate(zip(edges[:-1], edges[1:]), 1):
        group = labels[a:b]
        if np.all(group == group[0]):
            g = group[0]
            text = names[g] if g >= 0 else "?"
            sequence.append(text)
            parts = f"{text}x{b-a}"
        else:
            g = UNKNOWN if np.any(group == UNKNOWN) else MIXED
            block_ids, _, parts = blocks(group, names)
            sequence.extend(names[label] if label >= 0 else "?" for label in block_ids)
        ids.append(g)
        status = "pure" if g >= 0 else "mixed" if g == MIXED else "unmapped"
        if b - a == 12:
            patterns[status, parts] += 1
        writer.writerow(
            (
                time,
                number,
                b - a,
                status,
                names[g] if g >= 0 else "",
                parts,
                stocks[a],
                stocks[b - 1],
                a + 1,
                b,
                clocks[a],
                clocks[b - 1],
                int(clocks[a]) - int(clocks[a - 1]) if a else "",
            )
        )
    return np.array(ids), ">".join(sequence)


def sequence_stats(ids, tied, transitions):
    # Keep unresolved segments in place. Removing them would invent adjacencies.
    adjacent = (ids[:-1] >= 0) & (ids[1:] >= 0)
    test = adjacent & ~tied
    changed = test & (ids[:-1] != ids[1:])
    triples = changed[:-1] & test[1:]
    returns = triples & (ids[:-2] == ids[2:])
    transitions.update(zip(ids[:-1][test].tolist(), ids[1:][test].tolist()))
    return {
        "tested_pairs": int(test.sum()),
        "switches": int(changed.sum()),
        "tied_boundaries": int(tied.sum()),
        "tested_triples": int(triples.sum()),
        "aba": int(returns.sum()),
        "aba_rate": ratio(returns.sum(), triples.sum()),
        "cycle": cycle_status(ids) if not tied.any() else "unresolved",
    }


def stage_cycles(labels, clocks, edges, ids, board, session, transitions):
    """Inspect both sides of the first 300xxx arrival without inventing a run cut."""
    result = {
        f"{stage}_{kind}_{field}": None
        for stage in ("before_300", "from_300")
        for kind in ("segment", "block")
        for field in ("cycle", "aba_rate", "tested_triples")
    }
    if not board["first_300_rank"] or board["non300_tied"]:
        return result
    pivot = board["first_300_rank"] - 1
    for stage, start, stop in (("before_300", 0, pivot), ("from_300", pivot, len(labels))):
        if start == stop:
            continue
        # Only complete ID runs. A run straddling the pivot is in neither sample.
        left, right = edges.searchsorted(start), edges.searchsorted(stop, side="right") - 1
        changes = np.flatnonzero(labels[start + 1 : stop] != labels[start : stop - 1]) + start + 1
        for kind, sequence, cuts in (
            ("segment", ids[left:right], edges[left + 1 : right]),
            ("block", labels[np.r_[start, changes]], changes),
        ):
            key = f"{stage}_{kind}"
            stats = sequence_stats(
                sequence, clocks[cuts - 1] == clocks[cuts], transitions[key, session]
            )
            for field in ("cycle", "aba_rate", "tested_triples"):
                result[f"{key}_{field}"] = stats[field]
    return result


def board_stats(stocks, clocks):
    board = (stocks >= 300000) & (stocks < 301000)
    n = int((~board).sum())
    row = {
        "non300_count": n,
        "first_300_rank": None,
        "non300_before": None,
        "non300_tied": None,
        "non300_after": None,
        "non300_before_share": None,
    }
    if board.any():
        first = int(board.argmax())
        others = clocks[~board]
        before = int((others < clocks[first]).sum())
        tied = int((others == clocks[first]).sum())
        row.update(
            first_300_rank=first + 1,
            non300_before=before,
            non300_tied=tied,
            non300_after=n - before - tied,
            non300_before_share=ratio(before, n),
        )
    return row


class MembershipReplay:
    """Learn exact length-12 runs in the morning. Check joint appearances in the afternoon."""

    def __init__(self, support):
        self.support = support
        self.training = Counter()
        self.candidates = None

    def freeze(self):
        candidates = [(k, n) for k, n in self.training.items() if n >= self.support]
        self.training.clear()
        self.candidates = np.frombuffer(b"".join(k for k, _ in candidates), dtype=np.int64).reshape(
            -1, 12
        )
        self.am = [n for _, n in candidates]
        self.joint = np.zeros(len(candidates), dtype=np.int64)
        self.together = np.zeros_like(self.joint)
        self.clear = np.zeros_like(self.joint)
        self.exact = np.zeros_like(self.joint)

    def observe(self, session, stocks, clocks, edges):
        if session == "am":
            starts = edges[:-1][np.diff(edges) == 12]
            self.training.update(stocks[a : a + 12].tobytes() for a in starts)
            return
        if self.candidates is None:
            self.freeze()
        if not len(self.candidates):
            return
        order = np.argsort(stocks)
        pos = order[np.searchsorted(stocks[order], self.candidates).clip(max=len(order) - 1)]
        present = (stocks[pos] == self.candidates).all(axis=1)
        self.joint += present
        lo, hi = pos.min(axis=1), pos.max(axis=1)
        contiguous = present & (hi - lo == 11)
        self.together += contiguous
        # Even reordering clock ties cannot insert another stock into these blocks.
        distinct = clocks[1:] != clocks[:-1]
        self.clear += contiguous & np.r_[True, distinct][lo] & np.r_[distinct, True][hi]
        is_start = np.zeros(len(stocks), dtype=bool)
        is_start[edges[:-1][np.diff(edges) == 12]] = True
        self.exact += contiguous & is_start[lo] & (np.diff(pos, axis=1) == 1).all(axis=1)

    def save(self, out):
        if self.candidates is None:
            self.freeze()
        with (out / "members_12.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "stocks",
                    "am_exact",
                    "pm_joint",
                    "pm_together",
                    "pm_clear_together",
                    "pm_exact",
                    "pm_together_rate",
                    "pm_exact_rate",
                ]
            )
            for i in np.argsort(-np.asarray(self.am)):
                w.writerow(
                    [
                        "|".join(map(str, self.candidates[i])),
                        self.am[i],
                        self.joint[i],
                        self.together[i],
                        self.clear[i],
                        self.exact[i],
                        ratio(self.together[i], self.joint[i]),
                        ratio(self.exact[i], self.joint[i]),
                    ]
                )
        print(
            f"Length 12: {len(self.am)} sets seen >= {self.support} times in AM. "
            f"PM contiguous / jointly present = {self.together.sum()}/{self.joint.sum()}"
        )


def record_phase(totals, gaps, descents, labels):
    """Edge j follows the j-th arrival in a time. Column 12 denotes j mod 12 = 0."""
    if not len(gaps):
        return
    known = (labels[:-1] >= 0) & (labels[1:] >= 0)
    periods = np.arange(len(gaps)) % 12
    median, p90 = np.quantile(gaps, [0.50, 0.90])
    metrics = (
        np.ones(len(gaps)),
        descents,
        gaps > 0,
        (gaps >= p90) & (gaps > median),
        known,
        known & (labels[:-1] != labels[1:]),
    )
    for row, flags in zip(totals, metrics):
        row += np.bincount(periods, weights=flags, minlength=12)


def phase_table(phases):
    rows = []
    for period, totals in phases.items():
        for position, (n, down, new_clock, large, known, switch) in enumerate(totals.T, 1):
            rows.append(
                dict(
                    session=period,
                    after_position=position,
                    observations=int(n),
                    descent_rate=ratio(down, n),
                    clock_change_rate=ratio(new_clock, n),
                    large_gap_rate=ratio(large, n),
                    known_pairs=int(known),
                    group_change_rate=ratio(switch, known),
                )
            )
    return pd.DataFrame(rows)


def transition_table(transitions, names):
    rows = []
    for (kind, session), counts in transitions.items():
        denominators = Counter()
        for (a, b), n in counts.items():
            denominators[a] += n
        for (a, b), n in sorted(counts.items()):
            rows.append(
                (kind, session, names[a], names[b], n, denominators[a], n / denominators[a])
            )
    return pd.DataFrame(
        rows,
        columns=[
            "kind",
            "session",
            "from_group",
            "to_group",
            "count",
            "from_count",
            "next_probability",
        ],
    )


def summarize(frame, period):
    result = dict(
        session=period,
        times=len(frame),
        stocks=frame.stock_count.sum(),
        unmapped=frame.unmapped.sum(),
        segments=frame.segment_count.sum(),
        pure=frame.pure.sum(),
        mixed=frame.mixed.sum(),
        unknown_segments=frame.unknown_segments.sum(),
        pure_rate=frame.pure.sum() / frame.segment_count.sum(),
        length12=frame.length12.sum(),
        length12_pure=frame.length12_pure.sum(),
        both_boards=frame.non300_before_share.notna().sum(),
        median_first_300_rank=frame.first_300_rank.dropna().median(),
        median_non300_before_share=frame.non300_before_share.dropna().median(),
        median_non300_after=frame.non300_after.dropna().median(),
    )
    for prefix in ("", "block_"):
        for metric in ("tested_pairs", "switches", "tied_boundaries", "tested_triples", "aba"):
            result[prefix + metric] = frame[prefix + metric].sum()
        result[prefix + "aba_rate"] = ratio(
            result[prefix + "aba"], result[prefix + "tested_triples"]
        )
        for status in ("alternating_pair", "cycle", "irregular", "too_short", "unresolved"):
            result[prefix + status + "_times"] = frame[prefix + "cycle"].eq(status).sum()
    result["switch_rate"] = ratio(result["switches"], result["tested_pairs"])
    return result


def analyze(path, groups, out, chunk_size, split300, support):
    stock_index, group_codes, names = groups
    out.mkdir(parents=True, exist_ok=True)
    by_time, examples = [], {}
    patterns, missing, lengths = Counter(), Counter(), Counter()
    transitions = defaultdict(Counter)
    phases = {s: np.zeros((6, 12)) for s in ("am", "pm")}
    replay = MembershipReplay(support)
    with (
        (out / "segments.csv").open("w", newline="", encoding="utf-8") as f,
        (out / "by_time.csv").open("w", newline="", encoding="utf-8") as time_file,
    ):
        writer = csv.writer(f)
        writer.writerow(
            [
                "time",
                "segment_id",
                "segment_length",
                "status",
                "group_id",
                "group_blocks",
                "first_stock_id",
                "last_stock_id",
                "start_rank",
                "end_rank",
                "first_clock",
                "last_clock",
                "gap_before_clock",
            ]
        )
        for ns, pairs in SOURCE.iter_snapshots(path, chunk_size):
            time = RUNS.format_time(ns)
            session = "am" if SOURCE.TIME.keep_session(ns, "am") else "pm"
            clocks, stocks, descent, split = RUNS.prepare_runs(pairs)
            loc = stock_index.get_indexer(stocks)
            labels = np.where(loc >= 0, group_codes[loc], UNKNOWN)
            missing.update(stocks[loc < 0].tolist())
            gaps = np.diff(clocks)
            edges = edges_from_changes(split if split300 else descent)
            ids, description = describe_segments(
                writer, time, stocks, clocks, labels, edges, names, patterns
            )
            marks = edges[1:-1] - 1
            stats = sequence_stats(ids, gaps[marks] == 0, transitions["segment", session])
            # Across all records, including switches hidden inside ascending runs.
            block_ids, sizes, path_text = blocks(labels, names)
            switches = labels[1:] != labels[:-1]
            raw_stats = sequence_stats(
                block_ids, gaps[switches] == 0, transitions["block", session]
            )
            for label, size in zip(block_ids, sizes):
                if label >= 0:
                    lengths[names[label], int(size)] += 1
            target = np.diff(edges) == 12
            board = board_stats(stocks, clocks)
            row = dict(
                time=time,
                session=session,
                segment_sequence=description,
                group_blocks=path_text,
                stock_count=len(stocks),
                unmapped=int((loc < 0).sum()),
                segment_count=len(ids),
                pure=int((ids >= 0).sum()),
                pure_rate=float((ids >= 0).mean()),
                mixed=int((ids == MIXED).sum()),
                unknown_segments=int((ids == UNKNOWN).sum()),
                length12=int(target.sum()),
                length12_pure=int((target & (ids >= 0)).sum()),
                **stats,
                **board,
            )
            row.update({"block_" + k: v for k, v in raw_stats.items()})
            row.update(stage_cycles(labels, clocks, edges, ids, board, session, transitions))
            if not by_time:
                time_writer = csv.DictWriter(time_file, fieldnames=list(row))
                time_writer.writeheader()
            time_writer.writerow(row)
            # Keep only the short fields needed for the day and session totals.
            del row["segment_sequence"], row["group_blocks"]
            by_time.append(row)
            replay.observe(session, stocks, clocks, edges)
            record_phase(phases[session], gaps, descent, labels)
            slot = (session, (ns - SOURCE.TIME.SESSION_WINDOWS_NS[session][0]) // (1200 * 10**9))
            if slot not in examples:
                examples[slot] = (time, labels.copy(), edges.copy())
    if not by_time:
        raise ValueError(f"No continuous-trading records in {path}")
    times = pd.DataFrame(by_time)
    summaries = [summarize(times, "all")]
    summaries.extend(summarize(t, s) for s, t in times.groupby("session"))
    summary = pd.DataFrame(summaries)
    summary.to_csv(out / "summary.csv", index=False)
    transition_table(transitions, names).to_csv(out / "transitions.csv", index=False)
    phase = phase_table(phases)
    phase.to_csv(out / "rank_mod12.csv", index=False)
    for filename, counter, columns in (
        ("length12_patterns", patterns, ["status", "group_blocks", "count"]),
        ("block_lengths", lengths, ["group_id", "block_length", "count"]),
    ):
        pd.DataFrame([(*key, n) for key, n in counter.most_common()], columns=columns).to_csv(
            out / f"{filename}.csv", index=False
        )
    pd.DataFrame(missing.most_common(), columns=["stock_id", "times"]).to_csv(
        out / "unmapped.csv", index=False
    )
    print(
        summary[
            [
                "session",
                "times",
                "pure_rate",
                "tested_triples",
                "aba_rate",
                "block_aba_rate",
                "length12",
                "length12_pure",
                "median_first_300_rank",
                "median_non300_before_share",
                "unmapped",
            ]
        ].to_string(index=False)
    )
    if missing:
        print(f"Warning: {len(missing)} unmapped stocks. See unmapped.csv.")
    replay.save(out)
    plot_examples(list(examples.values()), names, out)
    plot_profile(phase, transitions, names, out)
    print(f"Saved to {out}")


def plot_examples(selected, names, out):
    width = max(len(labels) for _, labels, _ in selected)
    grid = np.full((len(selected), width), np.nan)
    for i, (_, labels, _) in enumerate(selected):
        grid[i, : len(labels)] = labels + 1
    colors = ["#999999"] + [plt.get_cmap("tab20")(i % 20) for i in range(len(names))]
    zoom = width > 144
    fig, axes = plt.subplots(
        2 if zoom else 1, 1, figsize=(14, 7 if zoom else 4), constrained_layout=True, squeeze=False
    )
    axes = axes[:, 0]
    for ax, limit, title in zip(
        axes, (width, min(width, 144)), ("Full arrival stream", "First arrivals")
    ):
        ax.imshow(
            grid[:, :limit],
            aspect="auto",
            interpolation="nearest",
            cmap=ListedColormap(colors),
            vmin=-0.5,
            vmax=len(colors) - 0.5,
            extent=(0.5, limit + 0.5, len(selected) - 0.5, -0.5),
        )
        for i, (_, _, edges) in enumerate(selected):
            cuts = edges[1:-1]
            ax.vlines(cuts[cuts < limit] + 0.5, i - 0.48, i + 0.48, color="black", linewidth=0.65)
        ax.set_yticks(range(len(selected)), [t for t, _, _ in selected])
        ax.set_title(title + "   /   black lines mark increasing-run boundaries", loc="left")
        ax.set_xlabel("Arrival rank")
    axes[0].legend(
        handles=[Patch(color=c, label=name) for c, name in zip(colors, ["Unmapped"] + names)],
        ncol=min(8, len(colors)),
        loc="lower right",
        bbox_to_anchor=(1, 1),
        fontsize=8,
    )
    fig.savefig(out / "alternation.png", dpi=160)
    plt.close(fig)


def plot_profile(phase, transitions, names, out):
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    for ax, session in zip(axes[0], ("am", "pm")):
        part = phase[phase.session == session]
        for metric, label, offset, marker in (
            ("descent_rate", "ID descent", -0.08, "o"),
            ("group_change_rate", "Group change", 0, "s"),
            ("large_gap_rate", "Large clock gap", 0.08, "^"),
        ):
            ax.plot(part.after_position + offset, part[metric], marker=marker, label=label, ms=4)
        ax.set(
            title=f"{session.upper()}   /   boundary frequency",
            xlabel="After rank within each 12 arrivals",
            xticks=range(1, 13),
            ylim=(-0.02, 1.03),
        )
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(fontsize=8)
        if not part.observations.sum():
            ax.text(0.5, 0.5, "No adjacent arrivals", ha="center", transform=ax.transAxes)
    for ax, kind in zip(axes[1], ("segment", "block")):
        counts = transitions[kind, "am"] + transitions[kind, "pm"]
        matrix = np.zeros((len(names), len(names)))
        for (i, j), n in counts.items():
            matrix[i, j] = n
        denom = matrix.sum(axis=1, keepdims=True)
        rates = np.divide(matrix, denom, out=np.full_like(matrix, np.nan), where=denom > 0)
        ax.imshow(rates, vmin=0, vmax=1, cmap="Blues", aspect="auto")
        if not denom.sum():
            ax.text(0.5, 0.5, "No eligible transitions", ha="center", transform=ax.transAxes)
        ax.set(
            title="Next group   /   "
            + ("adjacent pure runs" if kind == "segment" else "group blocks"),
            xlabel="To",
            ylabel="From",
            xticks=range(len(names)),
            yticks=range(len(names)),
            xticklabels=names,
            yticklabels=names,
        )
        if len(names) <= 10:
            for (i, j), value in np.ndenumerate(rates):
                if np.isfinite(value):
                    ax.text(
                        j,
                        i,
                        f"{value:.1%}",
                        ha="center",
                        va="center",
                        color="white" if value > 0.55 else "black",
                    )
    fig.savefig(out / "boundary_profile.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=Path("../data/2.csv"))
    parser.add_argument(
        "--groups", type=Path, required=True, help="final_groups.csv with group_id,stock_id"
    )
    parser.add_argument("--split-300", action="store_true")
    parser.add_argument("--chunk-size", type=int, default=100_000)
    parser.add_argument(
        "--min-am", type=int, default=20, help="Minimum AM repeats for a length-12 stock set"
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if min(args.chunk_size, args.min_am) < 1:
        parser.error("--chunk-size and --min-am must be positive")
    mode = "split300" if args.split_300 else "id_only"
    out = args.out or Path("results/64_sze_segment_group_alternation") / args.csv.stem / mode
    try:
        analyze(
            args.csv, load_groups(args.groups), out, args.chunk_size, args.split_300, args.min_am
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
