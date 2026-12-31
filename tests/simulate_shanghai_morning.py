"""Optional morning simulation with independent random walks and known event types."""

import argparse
import csv
import gzip
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd


SCRIPTS = Path(__file__).resolve().parents[1] / "08_continuous_group_scan"
sys.path.insert(0, str(SCRIPTS))
try:
    morning = importlib.import_module("93_shanghai_morning_refresh")
finally:
    sys.path.pop(0)

PROBABILITIES = (1.0, 0.9, 0.5, 0.15, 0.0)


def generate(seed):
    """Both clocks walk from the previous actual tick. Regular ticks can go unreported."""
    rng = np.random.default_rng(seed)
    for stock in range(150):
        p = PROBABILITIES[stock % len(PROBABILITIES)]
        t = morning.OPEN + int(rng.integers(0, 3000)) * morning.MS
        while t < morning.CLOSE:
            if rng.random() < p:
                yield stock, morning.stamp(t), "regular"
            t += morning.STEP + int(rng.choice([-10, 0, 10])) * morning.MS
        t = morning.OPEN + int(rng.integers(0, 30000)) * morning.MS
        while t < morning.CLOSE:
            yield stock, morning.stamp(t), "full"
            delta = rng.choice([-30, -10, 0, 10, 30, 50]) if rng.random() > .03 else rng.integers(-2000, 2001)
            t += morning.PERIOD + int(delta) * morning.MS


def check(path, out):
    source = pd.read_csv(path)
    source = source[(source.time >= "09:30") & (source.time < "11:30")]
    rows = pd.read_csv(out / "labels.csv.gz").sort_values("csv_record")
    assert np.array_equal(rows.csv_record.to_numpy(), source.index.to_numpy() + 2)
    for key in ["stock_id", "time"]:
        assert np.array_equal(rows[key].to_numpy(), source[key].to_numpy())
    truth = source[source.truth == "full"].groupby("stock_id").time.agg(set)
    events = pd.read_csv(out / "full_times.csv")
    proposed = events.groupby("stock_id").time.agg(set)
    clear = events[events.status == "clear"].groupby("stock_id").time.agg(set)
    summary = pd.read_csv(out / "by_stock.csv").set_index("stock_id")
    details = []
    for stock, expected in truth.items():
        found, certain = proposed.get(stock, set()), clear.get(stock, set())
        solved = summary.loc[stock, "solved"]
        details.append(dict(stock=stock, probability=PROBABILITIES[stock % len(PROBABILITIES)],
                            solved=solved, exact=int(found == expected), solved_wrong=solved * (found != expected),
                            expected=len(expected), correct=len(found & expected), extra=len(found - expected),
                            missing=len(expected - found), clear_correct=len(certain & expected),
                            clear_wrong=len(certain - expected)))
    df = pd.DataFrame(details).set_index("stock")
    df.to_csv(out / "validation.csv")
    lines = ["以下仅为已知标签的模拟核对，不能推算真实行情的准确率。"]
    for p, g in df.groupby("probability", sort=False):
        lines.append(f"常规发送概率 {p:.0%}，判清 {g.solved.sum()}/{len(g)} 股，"
                     f"其中时刻集合有误 {g.solved_wrong.sum()} 股。")
    lines.append(f"判清 {df.solved.sum()}/{len(df)} 股，其中时刻集合有误 {df.solved_wrong.sum()} 股。")
    lines.append(f"所有股票共 {df.expected.sum()} 个真实全量时刻。初选命中 {df.correct.sum()}，"
                 f"多选 {df.extra.sum()}，漏选 {df.missing.sum()}。"
                 f"标为 clear 的时刻中正确 {df.clear_correct.sum()}，错误 {df.clear_wrong.sum()}。")
    report = "\n".join(lines) + "\n"
    (out / "validation.txt").write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=93)
    args = parser.parse_args()
    root = Path("results/93_shanghai_morning_refresh/simulation") / str(args.seed)
    root.mkdir(parents=True, exist_ok=True)
    path = root / "simulated.csv.gz"
    with gzip.open(path, "wt", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["stock_id", "time", "truth"])
        writer.writerows(generate(args.seed))
    check(path, morning.run(path, root / "am"))
