# Experiment 08 · Continuous-trading group scan

这个实验只使用连续竞价时段的数据，避免用集合竞价的少量分组作为连续竞价的参考。

## Scripts

### `01_multi_round_arrivals.py`

默认从连续竞价中选择股票数量最多的四轮，画成一个 2×2 图。也可以手动指定四个 `time`。

```bash
python3 08_continuous_group_scan/01_multi_round_arrivals.py day.csv
python3 08_continuous_group_scan/01_multi_round_arrivals.py day.csv \
  --times 09:30:03.000 09:30:33.000 09:31:03.000 09:31:33.000
```

输出 `multi_round_arrivals.png`、`round_summary.csv` 和 `round_gaps.csv`。

### `02_continuous_group_validation.py`

脚本先统计连续竞价期间每一轮的候选组数，再用相邻 `clock` 间隔建立分组，并和参考轮比较。

```bash
python3 08_continuous_group_scan/02_continuous_group_validation.py day.csv
python3 08_continuous_group_scan/02_continuous_group_validation.py day.csv \
  --gap-us 100 --thresholds 25 50 100 200 500 1000
```

参考轮默认选择当前 threshold 下候选组数最多的连续竞价轮次。候选组数相同的时候选择股票数量更多的轮次。可以用 `--reference-time` 固定参考轮。每个阈值下，严格大于阈值的相邻间隔开始一个新组。

## 结果怎么看

- `round_group_counts.csv` 给出每个连续竞价轮在每个阈值下的候选组数。
- `threshold_summary.csv` 汇总组数范围、成员 `membership_jaccard` 和组内 `order_ok_fraction`。
- `round_validation.csv` 检查每一轮和参考轮的成员关系。
- `within_between_gap_stats.csv` 比较组内相邻间隔与组间分界间隔。
- `threshold_summary.png` 看阈值变化时组数和验证指标是否稳定。
- `round_group_counts.png` 看连续竞价期间组数如何随轮次变化。
- `reference_groups.csv` 和 `reference_group_sizes.csv` 给出选定阈值下参考轮的候选成员。

集合竞价中出现的少量分组不用于确定连续竞价的组数。连续竞价的目标是找出在多个连续竞价轮次中重复出现的候选结构，所以需要同时看组数、成员重合度和组内顺序。单轮组数较多本身不代表结果错误，关键是这些组是否在阈值范围和不同轮次下保持稳定。

默认阈值和阈值列表只是实验起点。优先寻找组数相对稳定、成员重合度较高、组内顺序一致的阈值区间。

汇总指标排除了参考轮和自身的比较。`reference_groups` 是该 threshold 对应参考轮的组数，`min_groups` 和 `max_groups` 是所有连续竞价轮中组数的最小值和最大值。每个 threshold 的参考轮会记录在 `round_validation.csv` 的 `reference_time` 列。

### `03_inconsistency_diagnostics.py`

这个脚本定位具体的不一致来源。

```bash
python3 08_continuous_group_scan/03_inconsistency_diagnostics.py day.csv \
  --gap-us 100 --top 30
```

输出包括：

- `group_diagnostics.csv` 记录每个参考组在当前轮分到了几个组、最大一块的保留比例，以及组内顺序下降次数。
- `stock_inconsistency_summary.csv` 按股票汇总其所在组出现拆分、混合或组内顺序下降的轮数。该表包含参考轮自身。
- `stock_round_diagnostics.csv` 给出每只股票在每一轮的具体状态。
- `round_group_overlap.csv` 给出参考组和当前组之间的交叉成员数量。
- `round_inconsistency_summary.csv` 汇总每轮的不一致组数和股票数。

`reference_group_coverage` 和 `purity` 的分子都是参考组与当前组的交叉成员数。前者除以参考组中两轮均出现的股票数，后者除以当前组中两轮均出现的股票数。每只股票继承所在组的拆分、混合与顺序标记。

`mean membership agreement` 适合观察整体 pairwise agreement，具体定位时应优先使用 Jaccard、组交叉表和这个诊断脚本。因为不同组股票对通常占多数，整体 agreement 可能很高，无法告诉你哪些组发生了拆分或合并。
