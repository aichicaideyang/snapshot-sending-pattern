# Experiment 07 · Staircase and candidate group validation

这个文件夹对应当前实验的两个问题。

## 01 · 多轮阶梯图

`01_multi_round_arrivals.ipynb` 默认选择前四个全量轮，并在一个 2×2 图中画出累计到达曲线。

- 水平平台表示一段时间没有新股票到达。
- 平台之后的快速上升表示下一批股票集中到达。
- 红色竖线标出每轮最大的几个相邻 `clock` 间隔。
- `gap_summary` 给出每个候选分界点的排名、股票和微秒间隔。

如果四轮都在相近的累计排名位置出现平台，说明这种分段发送模式具有重复性。

## 02 · 间隔分布与跨轮验证

`02_gap_group_validation.ipynb` 把阶梯转成可计算的规则。

1. 计算每轮相邻股票之间的 `gap_us`。
2. 选择一个阈值，规定 `gap_us > threshold_us` 的位置开始新组。
3. 扫描多个阈值，观察组数是否出现稳定区间。
4. 用参考轮的分组与其他轮比较成员关系和组内顺序。

`membership_jaccard` 比较两轮中属于同一组的股票对。`order_ok_fraction` 检查参考组内部顺序在其他轮中是否仍然递增。组数、成员相似度和组内顺序需要一起看。

如果阈值变化很小的一段范围内，组数稳定，`membership_jaccard` 较高，且 `order_ok_fraction` 也较高，才适合把这些分界解释为候选固定组。单独一次阶梯图只能说明该轮存在明显的分段到达。

## 使用

在两个 Notebook 的第一段代码里设置 `csv_path`。原始文件需要包含 `clock`、`time` 和 `stock_id` 三列。`clock` 用于轮内排序和微秒间隔，`time` 用于识别 snapshot。

运行第二个 Notebook 时，优先调整 `thresholds_us`，然后根据 `summary` 选择需要重点检查的 `selected_threshold_us`。默认阈值只是试验参数。
