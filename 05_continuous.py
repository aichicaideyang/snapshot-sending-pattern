"""固定参考轮的候选分组，用连续竞价的部分推送检验组内顺序、交错与间隔。"""
import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("csv", type=Path, help="单日原始 CSV")
parser.add_argument("--time", help="指定轮次，如 09:30:00.000，默认取最早的最大覆盖轮")
parser.add_argument("--gap-us", type=float, default=100, help="试探性分界阈值，默认 100 微秒")
parser.add_argument("--cuts", type=int, nargs="+", help="手工指定在哪些到达名次之后分组，如 680 1360")
parser.add_argument("--out", type=Path, default=Path("results"))
args = parser.parse_args()
out = args.out / args.csv.stem / "05_continuous"
out.mkdir(parents=True, exist_ok=True)

# 文件已按 clock 升序，同一轮同一只股票取首条。
df = pd.read_csv(
    args.csv, usecols=["clock", "time", "stock_id"],
    dtype={"clock": "int64", "time": str, "stock_id": str},
).drop_duplicates(["time", "stock_id"])

sizes = df.groupby("time", sort=False).size()
time = args.time or sizes.idxmax()
g = df.loc[df.time == time].copy().reset_index(drop=True)

# 组号固定跟随 stock_id。手工切点按 1 起始的名次指定。
ref = pd.Index(g.stock_id)
cuts = np.unique(args.cuts) if args.cuts else np.flatnonzero(np.diff(g.clock) > args.gap_us) + 1
group = 1 + np.searchsorted(cuts, np.arange(len(ref)), side="right")
k = int(group[-1])
pd.DataFrame({"stock_id": ref, "rank": np.arange(1, len(ref) + 1), "group": group}).to_csv(
    out / "groups.csv", index=False
)

am = (df.time >= "09:30:00.000") & (df.time < "11:30:00.000")
pm = (df.time >= "13:00:00.000") & (df.time < "14:57:00.000")
# 参考轮即使在连续竞价时段也要留出。
data = df[(am | pm) & df.time.ne(time)]
if data.empty:
    raise SystemExit("除参考轮外没有连续竞价数据。")
if not data.stock_id.isin(ref).all():
    raise SystemExit("参考轮未覆盖连续竞价的所有股票，请用 --time 指定全量轮。")

rows = []
within, between = [], []
tested = np.zeros(k + 1, dtype=int)
inverted = np.zeros_like(tested)
split = np.zeros_like(tested)
for label, current in data.groupby("time", sort=False):
    rank = ref.get_indexer(current.stock_id)
    ids = group[rank]
    change = ids[1:] != ids[:-1]
    blocks = ids[np.r_[True, change]]
    counts = np.bincount(ids, minlength=k + 1)
    repeated = np.bincount(blocks, minlength=k + 1) > 1

    # 按组稳定排序，保留每组原有到达顺序，连被别组打断的部分也一起检验。
    order = np.argsort(ids, kind="stable")
    grouped_ids = ids[order]
    same = grouped_ids[1:] == grouped_ids[:-1]
    descents = same & (np.diff(rank[order]) < 0)
    bad = np.unique(grouped_ids[1:][descents])
    tested += counts >= 2
    inverted[bad] += 1
    split += repeated

    gap = np.diff(current.clock.to_numpy())
    within.append(gap[~change])
    between.append(gap[change])
    rows.append({
        "time": label, "session": "am" if label < "12:00" else "pm",
        "stocks": len(ids), "present_groups": np.count_nonzero(counts),
        "tested_groups": (counts >= 2).sum(), "inverted_groups": len(bad),
        "split_groups": repeated.sum(), "descents": descents.sum(),
        "block_order": " ".join(map(str, blocks)),
    })

report = pd.DataFrame(rows)
report.to_csv(out / "rounds.csv", index=False)
pd.DataFrame({"group": np.arange(1, k + 1), "tested_rounds": tested[1:],
              "inverted_rounds": inverted[1:], "split_rounds": split[1:]}).to_csv(
    out / "group_stats.csv", index=False
)
print(f"Reference {time}: {k} candidate groups")
for session, part in report.groupby("session"):
    eligible = part[part.tested_groups > 0]
    multi = eligible[eligible.present_groups > 1]
    print(session, "inverted rounds", (eligible.inverted_groups > 0).sum(), "/", len(eligible),
          "interleaved rounds", (multi.split_groups > 0).sum(), "/", len(multi))

fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
gap_stats = []
for kind, samples in [("within", within), ("between", between)]:
    values = np.concatenate(samples)
    if len(values):
        median, p95 = np.percentile(values, [50, 95])
        gap_stats.append((kind, len(values), median, p95))
        us, freq = np.unique(values, return_counts=True)
        ax.step(np.r_[us[0], us], np.r_[0, freq.cumsum() / len(values)], where="post", label=kind)
stats = pd.DataFrame(gap_stats, columns=["kind", "count", "median_us", "p95_us"])
stats.to_csv(out / "gap_stats.csv", index=False)
print(stats.to_string(index=False))
ax.set(xscale="log", xlabel="Gap between consecutive arrivals (µs)", ylabel="Cumulative fraction",
       title=f"Continuous session   |   {k} candidate groups")
if ax.lines:
    ax.legend()
fig.savefig(out / "gap_cdf.png", dpi=180)
print(out)
