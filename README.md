# Snapshot 到达顺序与分组实验

以原始单日 CSV 为输入。六个编号脚本可单独复制和运行，也可以一次运行全部实验。图表直接保存为 PNG，支持无桌面的服务器。

**[中文读图指南 · 六组带标注的示例图](docs/reading-the-plots.md)**　对照累计曲线、相邻间隔、排名散点和两张热力图，检验候选组的边界与成员。

## Notebook workflow

The six .ipynb files mirror the numbered scripts. Run cells in order and inspect variables such as df, g, rounds, rank_pairs, pair_stats, report, and trace between steps. Set csv_path to the raw daily CSV in the first code cell.

~~~bash
jupyter lab
~~~

| Notebook | Main variables to inspect |
|---|---|
| 01_arrivals.ipynb | rounds, full_times, g, pauses |
| 02_gaps.ipynb | g, boundaries, counts, window |
| 03_rank_scatter.ipynb | full, first, second, rank_pairs, report |
| 04_pair_heatmap.ipynb | common, prob, stability, pair_stats, pair_rounds |
| 05_continuous.ipynb | groups, report, group_stats, trace, stats |
| 06_cross_day.ipynb | selected_rounds, batches, members, report, overlap |

The optional export cell at the end of each notebook writes the same CSV, NPZ, and PNG outputs as the corresponding script after setting save_results = True.

## Experiment 08 · Continuous-trading group scan

The scripts in [`08_continuous_group_scan`](08_continuous_group_scan/README.md) restrict group detection and validation to continuous-trading rounds.

## Experiment 07 · Multi-round staircase and group validation

The two notebooks in [`07_multi_round_groups`](07_multi_round_groups/README.md) compare four cumulative-arrival curves and scan gap thresholds to validate candidate groups across rounds.

## 快速运行

建议使用 Python 3.9 或更新版本。在仓库目录执行以下命令，把 `day.csv` 换成原始文件路径。

```bash
python3 -m pip install -r requirements.txt
python3 run_all.py day.csv
```

结果在 `results/day/`，其中 `day` 来自文件名。用 `--out trial2` 可把下一次试验写到另一个目录。同一目录下的同名结果会被覆盖。
一键入口依次执行六个脚本，实验 04 分别计算全量轮和连续竞价的热力图。额外传入的文件仅用于实验 06。

```bash
python3 run_all.py day1.csv day2.csv day3.csv --gap-us 50 --out trial2
```

### 输入约定

| 字段 | 示例 | 用途 |
|---|---|---|
| `clock` | `1548984612000001` | 16 位整数微秒时间戳，用于轮内先后和时间差 |
| `time` | `09:30:00.000` | 直接按完整字符串识别轮次 |
| `stock_id` | `1` | 按原始编号读取，文件里的 `1`、`2`、`10` 对应字符串 `"1"`、`"2"`、`"10"` |

输入按 `clock` 升序，其他列会跳过。同一轮同一股票取首条。全天出现过的股票构成当天股票池，覆盖全部股票的轮次称为全量轮。上午连续竞价取 [09:30, 11:30)，下午取 [13:00, 14:57)。所有脚本都以文件中记录的到达时点为准。

## 第一次看哪些结果

1. 看 `01_arrivals/rounds.csv` 的 `is_full` 找全量轮。再看 `arrivals.png` 是否出现水平平台。
2. 看 `02_gaps/gaps.png` 的尖峰及间隔分布。对照 `batch_counts.csv` 中多个阈值下的批次数。**100 µs 是初始试探值**。每个严格大于阈值的间隔使当轮候选批次数加一。阈值稍变就大幅改变批次数时，分界证据较弱。
3. 看 `03_rank_scatter/rank_scatter.png`。整批移动可能表现为多条平行斜线，局部换序更容易在对角线附近散开。
4. 对照 `04_pair_heatmap/full/stability.png` 和 `04_pair_heatmap/continuous/stability.png` 的深色方块。用实验 05 检验这些候选组是否被打断、组内是否逆序，再用实验 06 检验跨轮和跨日的成员稳定性。

时间空档也可能来自传输或接收处理。批次数、股票成员和相对顺序需要分别检验。若所有组始终按同样的顺序出现，单靠顺序稳定性无法区分它们。

## 单独运行

```bash
python3 01_arrivals.py day.csv
python3 02_gaps.py day.csv --gap-us 100
python3 03_rank_scatter.py day.csv
python3 04_pair_heatmap.py day.csv --session full
python3 04_pair_heatmap.py day.csv --session continuous --min-common 20
python3 05_continuous.py day.csv --gap-us 100
python3 06_cross_day.py day1.csv day2.csv --gap-us 100
```

### 01 和 02 · 单轮时间结构

默认选最早的全量轮，缺少全量轮时选覆盖最多的第一轮。用 `--time 09:30:00.000` 查看指定轮次。实验 01 的 `arrivals.csv` 保留原始时间戳、到达名次和相对首条的微秒数。实验 02 的 `gaps.csv` 给出前一只股票、间隔和批次号。首条的间隔留空。全天的 `batch_counts.csv` 每轮独立计算。

### 03 · 两轮实际顺序

默认比较前两个全量轮，全量轮不足时选覆盖最多的两轮。也可用 `--times 09:30:00.000 09:30:03.000`。只对两轮共有股票分别重新排名，明细在 `rank_pairs.csv`。图标题统计交换先后的股票对数。
有全量轮时 `full_order.csv` 还会列出各全量轮相对首个全量轮的位置变化数、相邻排名下降次数和递增段数。`runs = descents + 1` 只表示相对于参考顺序的单调递增段数量，不能直接当作 group count。

此前对真实数据把 `runs` 概括为大多只有 1–3 段是不正确的。当前已观察到的范围是 288–894，这表示当前轮次相对于参考轮存在大量局部下降或重排。应继续结合两两先后概率、相邻到达间隔和跨轮成员稳定性判断候选组，不能仅由 `runs` 推断组数。

### 04 · 两两先后与相邻概率

`--session` 可选 `full`、`am`、`pm`、`continuous` 或 `all`。同一天共用最早最大覆盖轮的坐标，缺席股票排在末尾。计算时逐轮累计，仅以两只股票同时出现的轮次作分母。灰色表示样本少于 `--min-common`（默认 2）或自身比较。

- `p_before.png` 的行 A、列 B 表示 A 先于 B 的概率 p。
- `stability.png` 的值为 `abs(2*p - 1)`。越深表示先后越稳定。
- `reference_neighbors.csv` 给出参考排序中相邻股票的共同出现次数、先后概率、顺序稳定性、实际相邻概率和相邻时的平均微秒间隔。
- `pairs.npz` 保存完整矩阵。可用以下方式查任意股票对，热力图上的编号从 1 开始。

```python
import numpy as np

m = np.load("results/day/04_pair_heatmap/continuous/pairs.npz")
index = {stock: i for i, stock in enumerate(m["stock_id"])}
i, j = index["1"], index["2"]  # Replace these with the two stock IDs to compare.
for key in ["common", "p_before", "stability", "p_adjacent", "adjacent_gap_us"]:
    print(key, m[key][i, j])
```

### 05 · 连续竞价验证

默认在第一轮全量快照上按间隔分组。也可指定全量轮 `--time`，或用 `--cuts 680 1360` 在参考排名第 680、1360 名之后切分。手工切点优先。参考轮从验证数据中剔除。

- `groups.csv` 列出每只股票的参考排名和固定候选组号。
- `rounds.csv` 的 `block_order` 记录到达过程中每次切换到的组。例如 `2 1 2` 表示组 2 被组 1 打断。每轮只有出现至少两只股票的组参与组内顺序检验。
- `group_stats.csv` 给出各组可检验、发生组内逆序、被打断的轮数。控制台按上午和下午分别报告，交错检验还要求当轮至少出现两组。
- `gap_stats.csv` 和 `gap_cdf.png` 比较所有连续竞价轮内，实际相邻两条记录同组或跨组的时间间隔。

### 06 · 跨轮与跨日验证

仅给一天时比较日内全量轮。每增加一个文件，都会用该日各全量轮与首日第一轮全量快照比较。没有全量轮的日期使用最大覆盖轮，结果注明覆盖率。按天提供不同文件名便于分辨。

每轮独立按间隔切分。`members.csv` 记录成员和当轮批次号。`comparisons.csv` 按共同股票比较，`jaccard` 为两轮同批股票对集合的交集大小除以并集大小。成员完全一致时为 1，整批换序不影响这个值。两轮均无同批股票对时留空。结合批次数一起看，分成单一大组也能得到 1。
