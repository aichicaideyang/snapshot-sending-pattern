"""Find stock pairs that repeatedly arrive close in time during continuous trading."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def nearby_counts(clock, window_us):
    """Count later arrivals within the time window from each arrival."""
    return np.searchsorted(clock, clock + window_us, side="right") - np.arange(len(clock)) - 1


def discover_pairs(rounds, stock_count, args):
    close = np.zeros((stock_count, stock_count), dtype=np.int32)
    present = np.zeros((len(rounds), stock_count), dtype=np.float32)
    for i, (ids, clock) in enumerate(rounds):
        present[i, ids] = 1
        nearby = nearby_counts(clock, args.window_us)
        for lag in range(1, int(nearby.max()) + 1):
            within_window = nearby[:-lag] >= lag
            first = ids[:-lag][within_window]
            second = ids[lag:][within_window]
            close[np.minimum(first, second), np.maximum(first, second)] += 1

    common = present.T @ present
    left, right = np.nonzero(
        (common >= args.min_common)
        & (close >= args.min_train_rate * common)
        & (close > 0)
    )
    counts = common[left, right].astype(np.int32)
    rates = close[left, right] / counts
    return pd.DataFrame({
        "left": left, "right": right,
        "train_common": counts, "train_close_rate": rates,
    }).sort_values(["train_close_rate", "train_common", "left", "right"],
                   ascending=[False, False, True, True])


def validate_pairs(rounds, left, right, stock_count, window_us):
    common = np.zeros(len(left), dtype=np.int32)
    close = np.zeros_like(common)
    expected = np.zeros(len(left))
    positions = np.empty(stock_count, dtype=int)

    for ids, clock in rounds:
        positions.fill(-1)
        positions[ids] = np.arange(len(ids))
        a, b = positions[left], positions[right]
        seen = (a >= 0) & (b >= 0)
        a, b = a[seen], b[seen]
        common[seen] += 1
        close[seen] += np.abs(clock[a] - clock[b]) <= window_us

        # For rank distance d, count all pairs in this round d positions apart
        # that fit in the same time window. Use their fraction as the baseline.
        nearby = nearby_counts(clock, window_us)
        windows = np.bincount(nearby, minlength=len(ids))[::-1].cumsum()[::-1]
        lag = np.abs(a - b)
        expected[seen] += windows[lag] / (len(ids) - lag)

    observed_rounds = np.where(common > 0, common, np.nan)
    return pd.DataFrame({
        "test_common": common,
        "test_close_rounds": close,
        "test_close_rate": close / observed_rounds,
        "test_rank_baseline": expected / observed_rounds,
    })


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("csv", type=Path, help="Raw CSV for one trading day, sorted by clock")
parser.add_argument("--session", choices=["continuous", "am", "pm"], default="continuous")
parser.add_argument("--window-us", type=int, default=100, help="Maximum pair separation in microseconds")
parser.add_argument("--min-common", type=int, default=30, help="Minimum joint observations per half")
parser.add_argument("--min-train-rate", type=float, default=0.5, help="Minimum discovery close rate")
parser.add_argument("--max-pairs", type=int, default=5000, help="Maximum discovery pairs to validate")
parser.add_argument("--out", type=Path, default=Path("results"))
args = parser.parse_args()
if min(args.window_us, args.min_common, args.max_pairs) < 1 or not 0 < args.min_train_rate <= 1:
    parser.error("Window, minimum observations and maximum pairs must be positive; train rate must be in (0, 1]")

df = pd.read_csv(
    args.csv, usecols=["clock", "time", "stock_id"],
    dtype={"clock": "int64", "time": str, "stock_id": str},
).drop_duplicates(["time", "stock_id"])
am = df["time"].ge("09:30:00.000") & df["time"].lt("11:30:00.000")
pm = df["time"].ge("13:00:00.000") & df["time"].lt("14:57:00.000")
data = df.loc[{"continuous": am | pm, "am": am, "pm": pm}[args.session]]
stocks = pd.Index(data["stock_id"].unique())
rounds = [
    (stocks.get_indexer(frame["stock_id"]), frame["clock"].to_numpy())
    for _, frame in data.groupby("time", sort=True)
]
midpoint = len(rounds) // 2
if not midpoint:
    parser.error("At least two rounds are needed to split discovery and validation")
train, test = rounds[:midpoint], rounds[midpoint:]

candidates = discover_pairs(train, len(stocks), args)
selected = candidates.head(args.max_pairs).reset_index(drop=True)
left, right = selected["left"].to_numpy(), selected["right"].to_numpy()
scores = validate_pairs(test, left, right, len(stocks), args.window_us)
report = pd.DataFrame({
    "stock_a": stocks.take(left),
    "stock_b": stocks.take(right),
    "train_common": selected["train_common"],
    "train_close_rate": selected["train_close_rate"],
}).join(scores)
report["test_excess"] = report["test_close_rate"] - report["test_rank_baseline"]
report["enough_test_rounds"] = report["test_common"] >= args.min_common
scored = report.loc[report["enough_test_rounds"]]
summary = pd.Series({
    "window_us": args.window_us,
    "min_common": args.min_common,
    "min_train_rate": args.min_train_rate,
    "train_rounds": len(train),
    "test_rounds": len(test),
    "discovered_pairs": len(candidates),
    "selected_pairs": len(report),
    "pairs_with_enough_test_rounds": len(scored),
    "stocks_in_scored_pairs": pd.concat([scored["stock_a"], scored["stock_b"]]).nunique(),
    "median_test_close_rate": scored["test_close_rate"].median(),
    "median_test_rank_baseline": scored["test_rank_baseline"].median(),
    "median_test_excess": scored["test_excess"].median(),
    "p90_test_excess": scored["test_excess"].quantile(0.90),
}, name="value")

out = args.out / args.csv.stem / "05_pair_proximity_validation" / args.session / f"{args.window_us}us"
out.mkdir(parents=True, exist_ok=True)
report.to_csv(out / "pair_validation.csv", index=False)
summary.to_csv(out / "summary.csv", index_label="metric")
print(summary.to_string(float_format=lambda value: f"{value:.4g}"))
print(f"Saved to {out}")
