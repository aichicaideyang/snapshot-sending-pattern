"""按股票对统计共同出现次数、相对顺序和相邻到达概率。"""
import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("csv", type=Path, help="单日原始 CSV")
parser.add_argument("--session", choices=["full", "am", "pm", "continuous", "all"], default="full")
parser.add_argument("--min-common", type=int, default=2, help="热力图最少共同出现轮数")
parser.add_argument("--out", type=Path, default=Path("results"))
args = parser.parse_args()
out = args.out / args.csv.stem / "04_pair_heatmap" / args.session
out.mkdir(parents=True, exist_ok=True)

# 文件已按 clock 升序，同一轮同一只股票取首条。
df = pd.read_csv(
    args.csv, usecols=["clock", "time", "stock_id"],
    dtype={"clock": "int64", "time": str, "stock_id": str},
).drop_duplicates(["time", "stock_id"])

# 同一天不同交易阶段共用一套坐标。首个全量轮决定显示顺序。
sizes = df.groupby("time", sort=False).size()
ref = sizes.idxmax()
stocks = pd.Index(df.loc[df.time == ref, "stock_id"])
stocks = stocks.union(pd.Index(df.stock_id.unique()), sort=False)
n = len(stocks)
am = (df.time >= "09:30:00.000") & (df.time < "11:30:00.000")
pm = (df.time >= "13:00:00.000") & (df.time < "14:57:00.000")
full = sizes.index[sizes == n]
if args.session == "full":
    df = df[df.time.isin(full)]
elif args.session != "all":
    df = df[{"am": am, "pm": pm, "continuous": am | pm}[args.session]]
if df.empty:
    raise SystemExit("所选阶段无可用轮次。可用 --session continuous 或 --session all。")

# 缺席的排名为 NaN，两方向比较都为 False。每轮只保留一张临时比较矩阵。
before = np.zeros((n, n), dtype=np.uint32)
adjacent = np.zeros_like(before)
gap_sum = np.zeros((n, n), dtype=np.int64)
pos = np.empty(n, dtype=np.float32)
rounds = df.groupby("time", sort=False)
for _, g in rounds:
    ids = stocks.get_indexer(g.stock_id)
    pos.fill(np.nan)
    pos[ids] = np.arange(len(ids))
    before += pos[:, None] < pos[None, :]
    adjacent[ids[:-1], ids[1:]] += 1
    gap_sum[ids[:-1], ids[1:]] += np.diff(g.clock.to_numpy())

common = before + before.T
neighbors = adjacent + adjacent.T


def ratio(num, den):
    result = np.full(den.shape, np.nan, dtype=np.float32)
    return np.divide(num, den, out=result, where=den > 0)


prob = ratio(before, common)
stability = np.abs(2 * prob - 1)
adj_prob = ratio(neighbors, common)
mean_gap = ratio(gap_sum + gap_sum.T, neighbors)
np.savez_compressed(out / "pairs.npz", stock_id=stocks.to_numpy(dtype=str), common=common,
                    p_before=prob, stability=stability, p_adjacent=adj_prob, adjacent_gap_us=mean_gap)
pd.DataFrame({
    "rank": np.arange(1, n), "stock_a": stocks[:-1], "stock_b": stocks[1:],
    "common": common.diagonal(1), "p_before": prob.diagonal(1),
    "stability": stability.diagonal(1), "p_adjacent": adj_prob.diagonal(1),
    "adjacent_gap_us": mean_gap.diagonal(1),
}).to_csv(out / "reference_neighbors.csv", index=False)

for name, matrix, palette in [("stability", stability, "Blues"), ("p_before", prob, "RdBu_r")]:
    fig, ax = plt.subplots(figsize=(9, 8), layout="constrained")
    cmap = plt.get_cmap(palette).with_extremes(bad="#bdbdbd")
    data = np.ma.masked_where(common < args.min_common, matrix)
    image = ax.imshow(data, cmap=cmap, vmin=0, vmax=1, interpolation="nearest",
                      extent=(0.5, n + 0.5, n + 0.5, 0.5))
    ax.set(title=f"{args.session}   |   {len(rounds)} rounds   |   min. common = {args.min_common}",
           xlabel=f"Stock B index (reference {ref})", ylabel="Stock A index")
    label = "Order stability" if name == "stability" else "P(A before B | both observed)"
    fig.colorbar(image, ax=ax, label=label, shrink=0.8)
    fig.savefig(out / f"{name}.png", dpi=300)
    plt.close(fig)
print(f"{n} stocks, {len(rounds)} rounds, reference {ref}  ->  {out}")
