"""Plot pairwise and feature patterns behind mixed increasing stock-code runs."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


OPTIONAL_COLUMNS = ("cum_volume", "cum_amount", "last_price")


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


def selected_phase(time, session):
    current = phase(time)
    if session == "continuous":
        return current in {"am", "pm"}
    if session == "all":
        return True
    return current == session


def read_rounds(path, session):
    header = pd.read_csv(path, nrows=0)
    required = {"clock", "time", "stock_id"}
    missing = required - set(header.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
    optional = [column for column in OPTIONAL_COLUMNS if column in header.columns]
    columns = ["clock", "time", "stock_id", *optional]
    data = pd.read_csv(path, usecols=columns, dtype={"time": "string", "stock_id": "string"})
    data["clock"] = pd.to_numeric(data["clock"], errors="raise").astype("int64")
    data["stock_numeric"] = pd.to_numeric(data["stock_id"], errors="coerce")
    if data["stock_numeric"].isna().any():
        raise ValueError("stock_id must contain decimal stock codes")
    data["stock_numeric"] = data["stock_numeric"].astype("int64")
    data = data.loc[data["time"].map(lambda value: selected_phase(value, session))].copy()
    if data.empty:
        raise ValueError(f"No snapshots found for session {session}")
    if not data["clock"].is_monotonic_increasing:
        data = data.sort_values("clock", kind="stable")
    data = data.drop_duplicates(["time", "stock_numeric"], keep="first")

    numeric_codes = np.sort(data["stock_numeric"].unique())
    code_to_index = {int(code): index for index, code in enumerate(numeric_codes)}
    data["stock"] = data["stock_numeric"].map(code_to_index).astype("int64")
    codes = np.char.zfill(numeric_codes.astype(str), 6)

    rounds = []
    for time, frame in data.groupby("time", sort=False, observed=True):
        rounds.append({
            "time": str(time),
            "stocks": frame["stock"].to_numpy(dtype=np.int64),
            "clocks": frame["clock"].to_numpy(dtype=np.int64),
            "features": {
                column: pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
                for column in optional
            },
        })
    rounds.sort(key=lambda row: row["time"])
    return rounds, codes, optional


def label_runs(stocks, separate):
    board = separate[stocks]
    starts = (stocks[1:] < stocks[:-1]) | (board[1:] != board[:-1])
    labels = 1 + np.r_[0, np.cumsum(starts)]
    streams = np.where(separate[stocks], "separate", "other")
    return labels, streams


def percentile_rank(values):
    result = np.full(len(values), np.nan, dtype=float)
    valid = np.flatnonzero(np.isfinite(values))
    if not len(valid):
        return result
    order = valid[np.argsort(values[valid], kind="stable")]
    result[order] = (np.arange(len(order), dtype=float) + 0.5) / len(order)
    return result


def relative_difference(left, right):
    scale = (abs(left) + abs(right)) / 2.0
    return abs(left - right) / scale if np.isfinite(scale) and scale > 0 else np.nan


def stock_text(codes, stock):
    return str(codes[stock])


def analyze_rounds(rounds, codes, target, separate, heatmap_count):
    target_a, target_b = target
    frequency = Counter()
    for row in rounds:
        frequency.update(row["stocks"].tolist())

    selected = {stock for stock, _ in frequency.most_common(heatmap_count)}
    selected.update(target)
    selected = sorted(selected, key=lambda stock: (-frequency[stock], stock))
    selected_set = set(selected)

    pair_joint = Counter()
    pair_same = Counter()
    run_rows = []
    event_rows = []

    for round_index, row in enumerate(rounds):
        stocks = row["stocks"]
        labels, streams = label_runs(stocks, separate)
        run_ids, first = np.unique(labels, return_index=True)
        run_sizes = np.bincount(labels)
        for run, position in zip(run_ids, first):
            positions = np.flatnonzero(labels == run)
            run_rows.append({
                "round_index": round_index,
                "time": row["time"],
                "observed_run": int(run),
                "head_stock_id": stock_text(codes, stocks[position]),
                "tail_stock_id": stock_text(codes, stocks[positions[-1]]),
                "stock_count": int(run_sizes[run]),
                "start_rank": int(positions[0] + 1),
                "end_rank": int(positions[-1] + 1),
                "stream": str(streams[position]),
            })

        selected_here = [stock for stock in stocks if stock in selected_set]
        for pair in combinations(selected_here, 2):
            pair_joint[tuple(pair)] += 1
        for run in run_ids:
            members = stocks[labels == run]
            members = [stock for stock in members if stock in selected_set]
            for pair in combinations(members, 2):
                pair_same[tuple(pair)] += 1

        positions_a = np.flatnonzero(stocks == target_a)
        positions_b = np.flatnonzero(stocks == target_b)
        present_a = bool(len(positions_a))
        present_b = bool(len(positions_b))
        position_a = int(positions_a[0]) if present_a else None
        position_b = int(positions_b[0]) if present_b else None
        same = bool(present_a and present_b and labels[position_a] == labels[position_b])
        row_out = {
            "round_index": round_index,
            "time": row["time"],
            "phase": phase(row["time"]),
            "present_a": present_a,
            "present_b": present_b,
            "both_present": present_a and present_b,
            "same_segment": same if present_a and present_b else np.nan,
            "position_a": position_a + 1 if present_a else np.nan,
            "position_b": position_b + 1 if present_b else np.nan,
            "observed_run_a": int(labels[position_a]) if present_a else np.nan,
            "observed_run_b": int(labels[position_b]) if present_b else np.nan,
            "clock_a": int(row["clocks"][position_a]) if present_a else np.nan,
            "clock_b": int(row["clocks"][position_b]) if present_b else np.nan,
            "rank_gap": abs(position_a - position_b) if present_a and present_b else np.nan,
            "clock_gap": abs(int(row["clocks"][position_a]) - int(row["clocks"][position_b]))
            if present_a and present_b else np.nan,
            "order": (
                "a_before_b" if position_a < position_b else "b_before_a"
            ) if present_a and present_b else "",
        }
        if same:
            members = stocks[labels == labels[position_a]]
            row_out.update({
                "segment_head": stock_text(codes, members[0]),
                "segment_tail": stock_text(codes, members[-1]),
                "segment_stock_count": len(members),
                "between_stock_count": abs(position_a - position_b) - 1,
                "segment_members": ",".join(codes[members]),
            })
        else:
            row_out.update({
                "segment_head": "",
                "segment_tail": "",
                "segment_stock_count": np.nan,
                "between_stock_count": np.nan,
                "segment_members": "",
            })

        for column in row["features"]:
            values = row["features"][column]
            ranks = percentile_rank(values)
            value_a = values[position_a] if present_a else np.nan
            value_b = values[position_b] if present_b else np.nan
            rank_a = ranks[position_a] if present_a else np.nan
            rank_b = ranks[position_b] if present_b else np.nan
            row_out.update({
                f"{column}_a": value_a,
                f"{column}_b": value_b,
                f"{column}_abs_diff": abs(value_a - value_b)
                if np.isfinite(value_a) and np.isfinite(value_b) else np.nan,
                f"{column}_relative_diff": relative_difference(value_a, value_b),
                f"{column}_rank_gap": abs(rank_a - rank_b)
                if np.isfinite(rank_a) and np.isfinite(rank_b) else np.nan,
            })
        event_rows.append(row_out)

    events = pd.DataFrame(event_rows)
    run_report = pd.DataFrame(run_rows)
    pair_rows = []
    for pair, joint in pair_joint.items():
        if joint == 0:
            continue
        same = pair_same[pair]
        pair_rows.append({
            "stock_a": stock_text(codes, pair[0]),
            "stock_b": stock_text(codes, pair[1]),
            "joint_rounds": joint,
            "same_segment_rounds": same,
            "separate_segment_rounds": joint - same,
            "same_segment_rate": same / joint,
            "appearance_rate": joint / len(rounds),
            "frequency_a": frequency[pair[0]],
            "frequency_b": frequency[pair[1]],
        })
    pair_report = pd.DataFrame(pair_rows).sort_values(
        ["same_segment_rate", "joint_rounds", "stock_a", "stock_b"],
        ascending=[False, False, True, True],
    )
    return events, run_report, pair_report, selected, frequency


def feature_summary(events, optional):
    rows = []
    eligible = events["both_present"]
    for column in optional:
        for metric in ("rank_gap", "relative_diff", "abs_diff"):
            name = f"{column}_{metric}"
            for category, mask in (
                ("same_segment", eligible & events["same_segment"].eq(True)),
                ("separate_segment", eligible & events["same_segment"].eq(False)),
            ):
                values = events.loc[mask, name].dropna()
                rows.append({
                    "feature": column,
                    "metric": metric,
                    "relationship": category,
                    "count": len(values),
                    "median": values.median() if len(values) else np.nan,
                    "mean": values.mean() if len(values) else np.nan,
                    "p90": values.quantile(0.9) if len(values) else np.nan,
                })
    return pd.DataFrame(rows)


def time_bins(events):
    eligible = events[events["both_present"]].copy()
    if eligible.empty:
        return pd.DataFrame(columns=["time_bin", "joint_rounds", "same_segment_rounds", "same_segment_rate"])
    eligible["time_bin"] = eligible["time"].str.slice(0, 5)
    report = eligible.groupby("time_bin", sort=True).agg(
        joint_rounds=("both_present", "size"),
        same_segment_rounds=("same_segment", "sum"),
    ).reset_index()
    report["same_segment_rate"] = report["same_segment_rounds"] / report["joint_rounds"]
    return report


def save_pair_summary(events, optional, out):
    eligible = events[events["both_present"]]
    same = eligible[eligible["same_segment"].eq(True)]
    separate = eligible[eligible["same_segment"].eq(False)]
    rows = [
        ("total_rounds", len(events)),
        ("both_present_rounds", len(eligible)),
        ("same_segment_rounds", len(same)),
        ("separate_segment_rounds", len(separate)),
        ("same_segment_rate", len(same) / len(eligible) if len(eligible) else np.nan),
        ("a_only_rounds", int((events["present_a"] & ~events["present_b"]).sum())),
        ("b_only_rounds", int((events["present_b"] & ~events["present_a"]).sum())),
        ("both_missing_rounds", int((~events["present_a"] & ~events["present_b"]).sum())),
        ("a_before_b_same_segment", int((same["order"] == "a_before_b").sum())),
        ("b_before_a_same_segment", int((same["order"] == "b_before_a").sum())),
    ]
    for column in optional:
        for metric in ("rank_gap", "relative_diff", "abs_diff"):
            name = f"{column}_{metric}"
            rows.extend([
                (f"same_median_{name}", same[name].median()),
                (f"separate_median_{name}", separate[name].median()),
            ])
    pd.DataFrame(rows, columns=["metric", "value"]).to_csv(out / "target_pair_summary.csv", index=False)


def plot_pair_timeline(events, optional, pair_text, out):
    x = events["round_index"].to_numpy()
    fig, axes = plt.subplots(2 if optional else 1, 1, figsize=(16, 7 if optional else 4), sharex=True)
    axes = np.atleast_1d(axes)
    present = events["both_present"].to_numpy()
    same = events["same_segment"].eq(True).to_numpy()
    axes[0].scatter(x[present], same[present].astype(int), s=7, alpha=0.6)
    if present.any():
        rolling = pd.Series(same[present].astype(float)).rolling(100, min_periods=20).mean()
        axes[0].plot(x[present], rolling, color="tab:red", linewidth=1.5, label="100-round rolling rate")
    axes[0].set_ylim(-0.1, 1.1)
    axes[0].set_yticks([0, 1], ["separate", "same segment"])
    axes[0].set_title(f"{pair_text} segment relationship by snapshot")
    axes[0].legend(loc="upper right")
    if optional:
        for column in optional:
            axes[1].plot(x, events[f"{column}_rank_gap"], linewidth=0.8, label=f"{column} rank gap")
        axes[1].set_ylabel("cross-sectional rank gap")
        axes[1].legend(loc="upper right")
    axes[-1].set_xlabel("snapshot index")
    fig.tight_layout()
    fig.savefig(out / "target_pair_timeline.png", dpi=160)
    plt.close(fig)


def plot_pair_positions(events, pair_text, out):
    eligible = events[events["both_present"]]
    fig, ax = plt.subplots(figsize=(7, 6))
    for same, color, label in ((True, "tab:blue", "same segment"), (False, "tab:orange", "separate segments")):
        sample = eligible[eligible["same_segment"].eq(same)]
        ax.scatter(sample["position_a"], sample["position_b"], s=12, alpha=0.55, color=color, label=label)
    ax.set_xlabel(f"{pair_text.split('/')[0]} arrival rank")
    ax.set_ylabel(f"{pair_text.split('/')[1]} arrival rank")
    ax.set_title("Arrival ranks of the target pair")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "target_pair_rank_scatter.png", dpi=160)
    plt.close(fig)


def plot_feature_boxplots(events, optional, out):
    if not optional:
        return
    fig, axes = plt.subplots(1, len(optional), figsize=(5 * len(optional), 4), squeeze=False)
    for axis, column in zip(axes[0], optional):
        values = []
        labels = []
        for metric in ("rank_gap", "relative_diff"):
            same = events.loc[events["same_segment"].eq(True), f"{column}_{metric}"].dropna()
            separate = events.loc[events["same_segment"].eq(False), f"{column}_{metric}"].dropna()
            if len(same) and len(separate):
                values.extend([same, separate])
                labels.extend([f"same\n{metric}", f"separate\n{metric}"])
        if values:
            axis.boxplot(values, labels=labels, showfliers=False)
        axis.set_title(column)
        axis.tick_params(axis="x", labelrotation=20)
    fig.suptitle("Feature differences for same-segment and separate observations")
    fig.tight_layout()
    fig.savefig(out / "target_pair_feature_boxplots.png", dpi=160)
    plt.close(fig)


def plot_time_bins(report, out):
    if report.empty:
        return
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(report["time_bin"], report["same_segment_rate"], marker="o", linewidth=1)
    ax.set_ylim(0, 1)
    ax.set_ylabel("same-segment rate")
    ax.set_xlabel("snapshot time, one-minute bins")
    ax.set_title("Target-pair same-segment rate over the trading day")
    ax.tick_params(axis="x", labelrotation=60)
    fig.tight_layout()
    fig.savefig(out / "target_pair_time_bins.png", dpi=160)
    plt.close(fig)


def plot_heatmap(pair_report, selected, codes, out):
    size = len(selected)
    matrix = np.full((size, size), np.nan)
    index = {stock: position for position, stock in enumerate(selected)}
    for row in pair_report.itertuples(index=False):
        a = index.get(int(np.flatnonzero(codes == row.stock_a)[0]))
        b = index.get(int(np.flatnonzero(codes == row.stock_b)[0]))
        if a is None or b is None:
            continue
        matrix[a, b] = matrix[b, a] = row.same_segment_rate
    np.fill_diagonal(matrix, 1.0)
    fig, ax = plt.subplots(figsize=(10, 9))
    image = ax.imshow(matrix, vmin=0, vmax=1, cmap="viridis", interpolation="nearest")
    labels = [str(codes[stock])[-4:] for stock in selected]
    ax.set_xticks(range(size), labels, rotation=90, fontsize=6)
    ax.set_yticks(range(size), labels, fontsize=6)
    ax.set_title("Same-increasing-segment rate for frequently observed stocks")
    fig.colorbar(image, ax=ax, label="rate")
    fig.tight_layout()
    fig.savefig(out / "same_segment_rate_heatmap.png", dpi=180)
    plt.close(fig)


def plot_segment_sizes(run_report, out):
    fig, ax = plt.subplots(figsize=(8, 4))
    for stream, group in run_report.groupby("stream"):
        ax.hist(group["stock_count"], bins=30, alpha=0.55, label=stream)
    ax.set_xlabel("stocks in increasing segment")
    ax.set_ylabel("segment count")
    ax.set_title("Distribution of increasing-segment sizes")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "segment_size_distribution.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="One-day CSV containing clock, time, and stock_id")
    parser.add_argument("--stocks", nargs=2, default=["1", "2"], metavar=("STOCK_A", "STOCK_B"))
    parser.add_argument("--session", choices=("continuous", "am", "pm", "all"), default="continuous")
    parser.add_argument("--separate-prefixes", nargs="+", default=["300"], help="Prefixes split into their own stream")
    parser.add_argument("--no-separate-prefixes", action="store_true", help="Keep all stock IDs in one stream")
    parser.add_argument("--heatmap-stocks", type=int, default=40, help="Most frequent stocks used for the pair heatmap")
    parser.add_argument("--min-joint-rounds", type=int, default=20, help="Minimum joint rounds for pair_report.csv")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    if len(args.stocks) != 2 or any(not stock.isdecimal() for stock in args.stocks):
        parser.error("--stocks requires two decimal stock IDs")
    if any(len(prefix) != 3 or not prefix.isdecimal() for prefix in args.separate_prefixes):
        parser.error("Each separate prefix must contain three decimal digits")
    if args.no_separate_prefixes:
        args.separate_prefixes = []
    try:
        rounds, codes, optional = read_rounds(args.csv, args.session)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    target_values = [int(stock) for stock in args.stocks]
    target = []
    for value in target_values:
        match = np.flatnonzero(codes == str(value).zfill(6))
        if not len(match):
            parser.error(f"Stock {value:06d} does not appear in the selected session")
        target.append(int(match[0]))
    target = tuple(target)
    separate = np.isin([code[:3] for code in codes], args.separate_prefixes)

    events, run_report, pair_report, selected, frequency = analyze_rounds(
        rounds, codes, target, separate, args.heatmap_stocks,
    )
    if not pair_report.empty:
        pair_report = pair_report[pair_report["joint_rounds"] >= args.min_joint_rounds]
    pair_text = f"{codes[target[0]]}/{codes[target[1]]}"
    out = args.out / args.csv.stem / "14_pattern_diagnostics" / args.session
    out.mkdir(parents=True, exist_ok=True)
    events.to_csv(out / "target_pair_events.csv", index=False)
    run_report.to_csv(out / "segment_summary.csv", index=False)
    pair_report.to_csv(out / "pair_same_segment_rates.csv", index=False)
    bins = time_bins(events)
    bins.to_csv(out / "target_pair_time_bins.csv", index=False)
    feature_summary(events, optional).to_csv(out / "target_pair_feature_summary.csv", index=False)
    save_pair_summary(events, optional, out)
    plot_pair_timeline(events, optional, pair_text, out)
    plot_pair_positions(events, pair_text, out)
    plot_feature_boxplots(events, optional, out)
    plot_time_bins(bins, out)
    plot_heatmap(pair_report, selected, codes, out)
    plot_segment_sizes(run_report, out)

    eligible = events[events["both_present"]]
    same_count = int(eligible["same_segment"].sum())
    print(f"Session: {args.session} | snapshots: {len(rounds):,} | stocks: {len(codes):,}")
    print(
        f"Target pair {pair_text} | both present: {len(eligible):,} | "
        f"same segment: {same_count:,} | rate: {same_count / len(eligible):.4f}"
        if len(eligible) else f"Target pair {pair_text} did not appear together"
    )
    if optional:
        print(f"Feature columns used: {', '.join(optional)}")
    else:
        print("Feature columns used: none of cum_volume, cum_amount, last_price were found")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
