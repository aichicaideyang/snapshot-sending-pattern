"""Reproduce the script 94 audit on the same simulated feed as script 93."""

import argparse
import csv
import gzip
import importlib
import sys
from pathlib import Path

import pandas as pd

from simulate_shanghai_morning import SCRIPTS, generate

sys.path.insert(0, str(SCRIPTS))
try:
    pairs = importlib.import_module("94_shanghai_pair_walk")
finally:
    sys.path.pop(0)


def simulate(seed):
    root = Path("results/94_shanghai_pair_walk/simulation") / str(seed)
    root.mkdir(parents=True, exist_ok=True)
    path = root / "simulated.csv.gz"
    with gzip.open(path, "wt", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["stock_id", "time", "truth"])
        writer.writerows(generate(seed))

    pairs.run(path, root)
    original = pd.read_csv(path)
    labels = pd.read_csv(root / "labels.csv.gz").sort_values("csv_record")
    assert (labels.csv_record.to_numpy() == original.index.to_numpy() + 2).all()
    for column in ("stock_id", "time"):
        assert (labels[column].to_numpy() == original[column].to_numpy()).all()

    truth = original[original.truth == "full"].groupby("stock_id").time.agg(set)
    selected = pd.read_csv(root / "full_times.csv")
    assert set(labels[labels.proposal == "full"].csv_record) == set(selected.csv_record)
    found = selected.groupby("stock_id").time.agg(set)
    plain = selected[selected.caution.isna()].groupby("stock_id").time.agg(set)
    stocks = pd.read_csv(root / "by_stock.csv").set_index("stock_id")
    stocks["expected"] = truth.map(len)
    stocks["extra"] = [len(found.get(s, set()) - truth[s]) for s in stocks.index]
    stocks["missing"] = [len(truth[s] - found.get(s, set())) for s in stocks.index]
    stocks["unflagged_extra"] = [len(plain.get(s, set()) - truth[s]) for s in stocks.index]
    stocks["exact"] = (stocks.extra + stocks.missing == 0).astype(int)
    stocks.to_csv(root / "validation.csv")
    started = stocks[stocks.seed_record.notna()]
    complete = stocks[stocks.walk_complete == 1]
    clear = stocks[stocks.without_warnings == 1]
    report = (
        f"仅核对模拟数据，随机种子 {seed}。以下按每股全量时刻集合比较。\n"
        f"找到起点 {len(started)}/{len(stocks)} 股，双向推完 {len(complete)} 股，"
        f"其中整股全量时刻完全正确 {complete.exact.sum()} 股。\n"
        f"推完且无提醒 {len(clear)} 股，其中整股全量时刻完全正确 {clear.exact.sum()} 股。\n"
        f"有起点的股票共有 {started.expected.sum()} 个全量时刻，选出 {started.full_times.sum()} 个，"
        f"多选 {started.extra.sum()} 个，漏选 {started.missing.sum()} 个，"
        f"多选且未触发提醒 {started.unflagged_extra.sum()} 个。\n"
    )
    (root / "validation.txt").write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2093)
    simulate(parser.parse_args().seed)
