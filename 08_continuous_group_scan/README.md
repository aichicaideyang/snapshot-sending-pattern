# Experiment 08 · Continuous-trading group scan

实验 01 到 03 分析连续竞价的到达形状和单轮分组。实验 04 检验集合竞价分组能否迁移到连续竞价。实验 05 和 06 分别验证股票对的到达接近程度和长间隔两侧的股票是否跨轮复现。实验 07 用多轮共同出现的股票建立分组，再把固定分组回放到每一轮。实验 08 用并查集扫描哪些 gap 阈值能让所有轮次的分组相容。

## Scripts

### `15_continuous_leading_stock_delay.py`

只按 `stock_id` 的严格递增关系切连续竞价的段，不区分 `300` 和普通股票。每一段从上一条股票代码下降处开始，输出段首股票及其相对于本快照第一条到达记录的 `clock` 延迟。

```bash
python3 08_continuous_group_scan/15_continuous_leading_stock_delay.py day.csv \
  --session continuous
```

如只看一个快照，可以加上 `--time 09:30:03.000`。结果在 `15_continuous_leading_stock_delay/` 下，主要文件有：

- `segment_leading_stock_delay.csv`，每个递增段一行。`leading_stock` 是段首，`elapsed_from_round_first_us` 是段首距离该时刻第一条记录的 `clock` 差，`stock_count` 是段内股票数，`gap_from_previous_record_us` 是本段与上一段之间的实际到达间隔。
- `round_segment_summary.csv`，每个快照的段数、股票数和段大小汇总。
- `leading_stock_frequency.csv`，每个股票作为段首出现的次数及其延迟分布。

这个脚本有意不使用 `cum_volume`、`cum_amount` 或 `last_price`，也不把 `300` 单独切流。它用于先观察发送顺序本身的递增段结构。

### `16_continuous_leading_stock_delay_split300.py`

这个版本在 `stock_id` 下降之外，增加 `300` 前缀和普通股票之间的边界。因此 `2821 -> 300613` 会切成两段，即使数值仍然递增。

```bash
python3 08_continuous_group_scan/16_continuous_leading_stock_delay_split300.py day.csv \
  --session continuous
```

输出中的 `stream` 为 `ordinary` 或 `300`。结果保存在 `16_continuous_leading_stock_delay_split300/` 下。

### `17_stock_id_bucket_arrival_profile.py`

按数值区间统计股票数量和到达时间。默认区间为 `[0,1000)`、`[1000,2000)`，也就是 `0-1000` 和 `1000-2000`。每只股票在每个快照内的到达时间定义为：

```text
elapsed_us = stock_clock - snapshot_first_clock
```

运行：

```bash
python3 08_continuous_group_scan/17_stock_id_bucket_arrival_profile.py day.csv \
  --session continuous --bin-width 1000
```

主要输出：

- `stock_id_bucket_profile.csv`，每个股票区间的股票数量、观测次数、平均到达时间、中位数和 P90。
- `stock_id_bucket_by_round.csv`，每个快照、每个区间的统计。
- `stock_id_bucket_arrival_profile.png`，上图是区间股票数，下图是平均到达时间，阴影范围为中位数到 P90。

### `18_three_group_phase_validation.py`

验证三组发送假设。给定阈值 `T` 后：

```text
group 1: stock_id < T
group 2: T <= stock_id <= 300000
group 3: stock_id > 300000
```

默认同时检验 `T=1000` 和 `T=2000`。核心条件是 `group 2` 在 `group 1` 结束前已经开始，且 `group 3` 在 `group 1` 结束后才开始。脚本也检查原始标签是否整体按 `1 -> 2 -> 3` 递增。

```bash
python3 08_continuous_group_scan/18_three_group_phase_validation.py day.csv \
  --session continuous --thresholds 1000 2000
```

主要输出：

- `threshold_summary.csv`，两个阈值的核心比例。
- `round_validation.csv`，每个快照的三组开始、结束时间和标签序列。
- `two_phase_violations.csv`，三组齐全但不满足两阶段条件的快照。
- `group_transition_counts.csv`，例如 `1>2`、`2>3`、`2>1` 等转移次数。
- `three_group_phase_validation.png`，阈值比较和三组平均开始时间图。

### `19_inspect_three_group_crossings.py`

查看 `group1` 还没有结束、`group3` 已经开始的具体快照。脚本默认按阈值 1000 检查，并按 `group3` 开始时间减去 `group1` 结束时间的大小排序，优先输出交叉最明显的案例。

```bash
python3 08_continuous_group_scan/19_inspect_three_group_crossings.py day.csv \
  --session continuous --threshold 1000 --top 30 --context 10
```

主要输出：

- `crossing_case_summary.csv`，每个案例的两组边界、负间隔、组1在组3开始后还剩多少只股票，以及交叉点附近的股票序列。
- `crossing_case_details.csv`，前 `--top` 个案例的逐股票明细。`is_group1_after_first_group3` 为 `True` 的行就是组1晚于组3到达的股票。

### `20_four_group_phase_validation.py`

把 `1000-2000` 单独作为组2，并检验组1是否在组3开始前已经结束：

```text
group 1: stock_id < 1000
group 2: 1000 <= stock_id < 2000
group 3: 2000 <= stock_id < 300000
group 4: stock_id >= 300000
```

运行：

```bash
python3 08_continuous_group_scan/20_four_group_phase_validation.py day.csv \
  --session continuous
```

脚本同时保留完整四组序列，并生成去掉组2后的序列。若要判断组4是否在组1结束前出现，查看 `summary.csv` 中的 `group4_started_before_group1_finished_rate`，具体快照在 `group1_group4_violations.csv` 中。该文件包含 `snapshot_index`、`snapshot_number` 和 `time`，其中前者从 0 开始，后者从 1 开始。组1和组3的对应异常仍在 `group1_group3_violations.csv` 中。

### `21_group2_group4_order_validation.py`

单独统计组2，即 `1000-2000`，和组4，即 `300000` 以上的相对顺序。组1和组3会从序列中剔除，然后统计 `2>4`、`4>2`、`2>4>2` 等模式。

```bash
python3 08_continuous_group_scan/21_group2_group4_order_validation.py day.csv \
  --session continuous
```

重点看 `summary.csv` 的 `group2_all_before_group4_rate`。具体违反案例在 `group2_before_group4_violations.csv`，所有顺序模式在 `sequence_counts.csv`。

### `22_partial_snapshot_coverage_diagnostics.py`

检查组4早于组1结束的异常是否集中在半覆盖快照中。脚本按每个快照的股票数量、整体覆盖率和四组覆盖率统计，并按股票数量区间比较异常率。

```bash
python3 08_continuous_group_scan/22_partial_snapshot_coverage_diagnostics.py day.csv \
  --session continuous --expected-stock-count 2000 --bin-width 100
```

主要输出：

- `coverage_summary.csv`，文件中股票全集、覆盖分母和异常快照总数。
- `round_coverage.csv`，每个快照的股票数、覆盖率、四组股票数和组4先于组1结束的标记。
- `coverage_bin_summary.csv`，按快照股票数量区间汇总异常率。
- `violation_coverage_cases.csv`，所有异常快照及其覆盖情况。
- `partial_snapshot_coverage_diagnostics.png`，股票数量时间序列和异常率图。

### `23_four_group_send_time_summary.py`

统计四组在每个快照中的首条和末条到达时间，再跨快照汇总最小开始、平均开始和最晚结束时间。所有时间都相对于该快照第一条股票的 `clock`。

```bash
python3 08_continuous_group_scan/23_four_group_send_time_summary.py day.csv \
  --session continuous
```

输出：

- `group_send_time_by_round.csv`，每个快照每组的开始、结束时间和排名。
- `group_send_time_summary.csv`，每组的 `min_start_elapsed_us`、`mean_start_elapsed_us` 和 `max_end_elapsed_us`。
- `four_group_send_time_summary.png`，时间和组内股票数图。

### `24_group_profile_send_time_summary.py`

按指定边界同时生成四组和三组结果。默认边界为：

```text
四组：1-999，1000-2000，2001-2999，300000以上
三组：1-2000，2001-2999，300000以上
```

运行：

```bash
python3 08_continuous_group_scan/24_group_profile_send_time_summary.py day.csv \
  --session continuous --group4-min 300000
```

如果你确认最后一组是 `30000` 以上，可以改成 `--group4-min 30000`。脚本会检查所有出现过的股票是否都被分组，结果在 `coverage_summary.csv`。四组和三组的开始、结束时间分别在 `four_groups/` 和 `three_groups/` 下。

### `25_group4_start_threshold_diagnostics.py`

分析 `stock_id >= 300000` 的组4是否在固定时间阈值之后才开始出现。脚本记录每个快照中组4第一只股票的 `stock_id`、到达排名、相对首条股票的时间和组4结束时间，并画出组1到组4的开始时间对比。

```bash
python3 08_continuous_group_scan/25_group4_start_threshold_diagnostics.py day.csv \
  --session continuous --group4-min 300000 --threshold-step-us 100
```

主要输出：

- `group4_start_by_round.csv`，每个快照的四组首条到达时间。
- `group4_start_summary.csv`，组4最早、平均、中位数、P90和最晚开始时间。
- `group4_threshold_scan.csv`，候选时间阈值下组4提前出现的比例。
- `group4_start_threshold_diagnostics.png`，首条到达时间散点图、组4开始时间分布和阈值扫描图。

### `26_pairwise_group_clique_scan.py`

按股票对统计共同出现次数、同递增段次数和分裂次数，再按股票代码从小到大贪心生成互相两两稳定的组。默认扫描文件中发现的全部股票和全部快照。股票对只要共同出现过一次，就会参与严格判断，任何一次分裂都会使该股票对失去稳定资格。

```bash
python3 08_continuous_group_scan/26_pairwise_group_clique_scan.py \
  --session continuous \
  --min-round-coverage 0 \
  --min-joint 1 \
  --max-split 0 \
  --min-same-rate 1.0
```

主要输出：

- `pair_matrices.npz`，包含 `joint_count`、`same_count`、`split_count`、`same_rate` 和 `stable_edge`。
- `greedy_group_members.csv`，从小到大和从大到小两种遍历方向的分组成员。
- `stock_universe.csv`，脚本实际扫描到的全部股票及其出现次数和出现时间范围。
- `greedy_group_summary.csv`，每组大小、组内最低同段率和最大分裂次数。
- `top_pair_conflicts.csv`，共同出现过但发生分裂的股票对。
- `top_transitivity_violations.csv`，存在共同稳定邻居但自身不稳定的股票对。
- `pairwise_group_clique_scan.png`，组大小分布和低股票代码区域的同段率热图。

如果需要单独做高覆盖率稳健性对比，再提高 `--min-round-coverage`。默认值 `0` 会保留所有快照。如果不想在普通股票和 `300000` 以上股票切换处断段，加上 `--no-split-300`。

### `27_group_merge_analysis.py`

检查脚本 26 得到的组内保证和组间合并可能性。默认读取 `26_pairwise_group_clique_scan` 的输出，CSV 默认路径为 `../data/1.csv`。

```bash
python3 08_continuous_group_scan/27_group_merge_analysis.py \
  --session continuous
```

组间状态有三类：

- `mergeable_strict`，所有跨组股票对都共同出现过，且从未分裂，可以严格合并。
- `possible_missing_overlap`，已观察到的跨组股票对都没有分裂，但仍有股票对从未共同出现，属于待验证合并。
- `cannot_merge`，至少有一对跨组股票发生过分裂。

主要输出：

- `group_internal_validation.csv`，每组内部共同出现不足的股票对和分裂股票对。
- `group_pair_mergeability.csv`，每个组对的合并状态。
- `strict_merge_components.csv`，严格可合并的组连通分量。
- `group_mergeability.png`，大组之间的跨组同段率热图。

### `28_stock1_same_segment_followers.py`

只检查第一种定义。对每只股票，只在它和 `stock_id=1` 同时出现的时刻判断，要求两者属于同一个严格递增段。候选股票不出现的时刻不计入分母，候选股票只要有一次同现分段，就不再属于“始终同段”集合。这个脚本不会额外要求候选股票在 1 后面。

```bash
python3 08_continuous_group_scan/28_stock1_same_segment_followers.py \
  --session continuous
```

### `29_stock1_after_followers.py`

只检查第二种定义。对每只股票，只在它和 `stock_id=1` 同时出现的时刻判断，要求候选股票的到达位置严格晚于股票 1。两者可以处在不同递增段，候选股票不出现的时刻不计入分母。

```bash
python3 08_continuous_group_scan/29_stock1_after_followers.py \
  --session continuous
```

两份脚本都会扫描文件中实际出现的全部 `stock_id`，不会假定股票总数是 2000，也不会用覆盖率过滤时刻。两份脚本都会读取脚本26的 `greedy_group_members.csv`，找到股票1所在组后，按各自的单一性质检查组内所有股票对。

每个脚本的输出目录分别是 `results/文件名/28_stock1_same_segment_followers/时段/` 和 `results/文件名/29_stock1_after_followers/时段/`。主要文件如下：

- `stock1_same_segment_summary.csv` 或 `stock1_after_summary.csv`，全部候选股票的共同出现次数、满足次数、违反次数、满足率和首次违反时刻。
- `stock1_same_segment_followers.csv` 或 `stock1_after_followers.csv`，严格满足该脚本单一性质的股票。
- `stock1_same_segment_violation_events.csv` 或 `stock1_after_violation_events.csv`，每次违反的具体时刻、到达位置和递增段编号。
- `target_group_pair_summary.csv`，股票1所在组内每一对股票按当前脚本定义的统计。
- `target_group_pair_violations.csv` 和 `target_group_pair_violation_events.csv`，组内不满足当前定义的股票对及具体时刻。
- `stock1_follower_analysis.png`，所有候选股票的满足率和满足/违反数量图。

默认仍把 `stock_id >= 300000` 的切换视为新递增段。若希望只按 `stock_id` 回落切段，加 `--no-split-300`。默认 CSV 路径是 `../data/1.csv`。

如果希望股票1所在的组本身也按“只看先后顺序”重新生成，使用脚本30，而不是继续读取脚本26按同段关系生成的组：

```bash
python3 08_continuous_group_scan/30_pairwise_after_group_scan.py \
  --session continuous

python3 08_continuous_group_scan/29_stock1_after_followers.py \
  --session continuous \
  --pair-results results/1/30_pairwise_after_group_scan/continuous
```

### `30_pairwise_after_group_scan.py`

脚本30对文件中出现的全部股票建组。它把 `a < b` 的股票对定义为稳定，当且仅当两者至少共同出现过一次，并且所有共同出现的时刻里 `b` 都晚于 `a`。它不使用递增段，也不要求组内股票必须连续发送。默认强制把 `stock_id < 300000` 和 `stock_id >= 300000` 分开，组内不会出现跨 300/非300 的股票。若要允许混合，加 `--no-separate-300`。

`stock1_anchor_after_followers.csv` 是相对于股票1的后继集合。这个集合可能很大，例如 1022 只，但它只保证每只股票相对于 1 的关系，不能保证这些股票彼此之间的关系。`greedy_group_members.csv` 才是按组内所有两两股票都满足 after-only 关系生成的分组，因此通常会小于锚点后继集合。

脚本还会输出 `group_validation.csv` 和 `assignment_validation.csv`。前者逐组检查所有组内股票对，`all_pairs_satisfy=True` 要求没有缺失共同观察、先后顺序违反或跨 300/非300股票对。后者检查每个方向是否把全部扫描到的股票恰好分配一次。终端中的 `all stocks partitioned=True` 和 `all groups valid=True` 是全量分组通过的标志。

### `31_after_group_order_analysis.py`

用于进一步观察组内相对顺序和组间交叉。先运行脚本30，再运行：

```bash
python3 08_continuous_group_scan/31_after_group_order_analysis.py \
  --session continuous
```

脚本逐时刻把每个组中实际出现的股票抽出来，和按 `stock_id` 排序的序列比较。`group_round_order_summary_*.csv` 给出每个组的测试轮数、顺序正确轮数、顺序违反轮数和正确率。`group_order_violation_rounds_*.csv` 保存具体违反时刻和实际/期望序列。

默认同时分析升序遍历和降序遍历的两套分组。只分析其中一套时使用 `--group-direction ascending_stock_id` 或 `--group-direction descending_stock_id`。

到达时间分析保存在 `group_arrival_by_round_*.csv`、`group_arrival_summary_*.csv`、`group_member_arrivals_*.csv` 和 `group_start_order_summary_*.csv`。其中 `first_offset_from_round_start`、`last_offset_from_round_start` 和 `group_span_clock` 描述组内到达时间，`normalized_round_arrival` 把每轮首条记录映射到 0、末条记录映射到 1，便于跨轮比较。`group_start_order_summary_*.csv` 检查不同组的组首先后顺序是否稳定。

到达时间图包括 `group_arrival_timing_*.png` 和 `group_arrival_timeline_*.png`。前者显示组首偏移、组跨度、组内成员平均归一化到达位置和组首顺序矩阵，后者显示各组组首与组尾在不同快照中的归一化到达时间。

### `32_compare_after_group_partitions.py`

用于比较脚本30从小到大和从大到小贪心得到的两套分组。组数相同不能说明分组成员相同，因此这个脚本比较组成员集合和股票对是否共组。

```bash
python3 08_continuous_group_scan/32_compare_after_group_partitions.py \
  --session continuous
```

`comparison_summary.csv` 中，`exact_partition_equal=True` 表示两套分组完全相同，`adjusted_rand_index` 衡量股票到组标签的整体一致性，`pairwise_partition_agreement` 衡量任意股票对在两套结果中是否同时共组或同时分组。`ascending_descending_group_matching.csv` 是按最大 Jaccard 的一对一组匹配，`ascending_descending_pairwise_disagreements.csv` 列出具体产生不同判断的股票对。

脚本会画 `ascending_descending_group_overlap.png` 和 `ascending_descending_group_matching.png`。前者看组成员交集和 Jaccard 热图，后者看匹配组大小和成员重合度。

### `33_diagnose_partition_order_dependence.py`

当升序和降序分组不同的时候，用脚本33分别检查全部股票、非300股票和300股票。它会统计每个板块的分组一致率、ARI、具体产生分歧的股票对，以及稳定关系图中的非传递三元组。非传递三元组表示 A-B、B-C 都稳定，但 A-C 不稳定，这类结构会导致贪心遍历方向影响最终分组。

```bash
python3 08_continuous_group_scan/33_diagnose_partition_order_dependence.py \
  --session continuous
```

主要输出是 `board_partition_summary.csv`、`board_transitivity_summary.csv`、`board_pairwise_disagreements.csv` 和各板块的 `ambiguous_stocks_*.csv`。图 `partition_order_dependence_by_board.png` 用来对比主板与300板块的分组一致率和非传递结构数量。

### `34_custom_band_after_group_scan.py`

这个脚本单独测试自定义股票代码区间，不改变脚本30的默认结果。默认强制隔离以下四段：`stock_id < 2000`、`2000–2999`、`3000–299999` 和 `300000` 以上，并统计每段实际出现的股票数量。

```bash
python3 08_continuous_group_scan/34_custom_band_after_group_scan.py \
  path/to/day.csv \
  --session continuous \
  --out results_custom_bands
```

如果还希望把 `0–999` 和 `1000–1999` 分开，可以使用：

```bash
python3 08_continuous_group_scan/34_custom_band_after_group_scan.py \
  path/to/day.csv \
  --band-breaks 1000 2000 3000 300000 \
  --out results_custom_bands
```

主要输出是 `custom_band_stock_counts.csv`、`custom_band_group_counts.csv`、`group_validation.csv` 和 `assignment_validation.csv`。图 `custom_band_stock_counts.png` 展示每个代码区间的股票数量和原始记录数量。这个版本使用独立输出目录，不会覆盖脚本30的结果。

### `35_custom_band_full_analysis.py`

如果希望一次完成自定义分段、建组、组内顺序检查、到达时间绘图、升降序分组比较和板块顺序依赖诊断，可以直接运行脚本35：

```bash
python3 08_continuous_group_scan/35_custom_band_full_analysis.py \
  path/to/day.csv \
  --session continuous
```

默认分段是 `<2000`、`2000–2999`、`3000–299999` 和 `300000+`。所有输出默认放在独立的 `results_custom_band_full/` 目录中。也可以通过 `--out` 指定其他输出根目录，通过 `--band-breaks` 修改分段边界。完整流程还会生成升降序交集得到的顺序共识分组。`pipeline_manifest.csv` 记录每一步的输出位置。

### `36_order_consensus_group_partition.py`

当升序和降序贪心结果不一致时，脚本36取两套分组的交集，形成一个保守的顺序共识分组。股票只有在两套结果中都和同一批成员保持同组关系时，才进入对应的共识组。像股票690这样在两种遍历中进入不同组的股票，会被写入 `ambiguous_stock_assignments.csv`，不会被强行指定到某一套结果中的组。

```bash
python3 08_continuous_group_scan/36_order_consensus_group_partition.py \
  path/to/day.csv \
  --session continuous \
  --group-results results_custom_band_full/文件名/34_custom_band_after_group_scan/continuous
```

主要输出是 `consensus_group_summary.csv`、`consensus_group_members.csv`、`ambiguous_stock_assignments.csv` 和 `consensus_group_validation.csv`。共识分组是一个稳定的保守结果，可能比任意一套贪心分组包含更多小组或单例，需要结合歧义股票数量判断主板结构是否存在真正的边界不确定性。

### `37_support_weighted_after_group_scan.py`

这个脚本测试按共同出现支持度选择组的贪心方法。候选股票只考虑满足全部组内相对顺序约束的组，再用它和组内所有成员的共同出现次数之和、平均值或最小值选择目标组。默认使用共同出现次数之和：

```bash
python3 08_continuous_group_scan/37_support_weighted_after_group_scan.py \
  path/to/day.csv \
  --session continuous \
  --score sum
```

`candidate_group_support_scores.csv` 保存每个候选股票对每个合法候选组的支持度和最终选择。`--score mean` 或 `--score min` 可以测试其他选择标准。输出目录是独立的 `results_support_weighted/`，可以将其中的 `greedy_group_members.csv` 传给脚本31和脚本32继续验证。

### `38_validate_reference_groups_on_new_day.py`

用于把 `1.csv` 中得到的分组固定下来，再检查这些组在 `2.csv` 中是否仍保持相对顺序。默认只检查 `stock_id <= 999`：

```bash
python3 08_continuous_group_scan/38_validate_reference_groups_on_new_day.py \
  ../data/1.csv ../data/2.csv \
  --session continuous
```

它会区分当前交易日缺失的股票、当前从未共同出现的股票对和实际发生 order violation 的股票对。`reference_group_validation.csv` 是逐组汇总，`reference_pair_validation.csv` 是逐股票对结果，`reference_order_violation_events.csv` 保存具体时刻。`validated_observed_pairs_without_violation=True` 表示所有当前有共同观察的组内股票对都保持了顺序。若希望把未共同出现也视为未完成验证，则查看 `validated_without_violation=True`。

组间部分统计两个组是否整块相邻、顺序是否在不同轮之间切换，以及是否出现 A-B-A 这样的交叉。`group_pair_order_summary_*.csv` 中，`stable_block_order=True` 表示在所有共同出现的轮次里两个组保持同一个整块先后关系。脚本会生成 `group_order_analysis_ascending_stock_id.png` 和 `group_order_analysis_descending_stock_id.png`，其中包括组大小、组内正确率、组间顺序偏好矩阵和组间混合率矩阵。

### `39_snapshot_sending_logic_analysis.py`

重新分析 `2.csv` 的 snapshot 发送逻辑。默认读取 `../data/2.csv`，保留连续竞价中的全部 snapshot，不做股票数量或覆盖率过滤。

```bash
python3 08_continuous_group_scan/39_snapshot_sending_logic_analysis.py
```

也可以显式指定文件、时间窗口和输出目录。

```bash
python3 08_continuous_group_scan/39_snapshot_sending_logic_analysis.py \
  ../data/2.csv --session continuous --window-seconds 3 \
  --out results_snapshot_logic
```

脚本按块读取 CSV，不会把所有到达记录同时复制成多个内存表。输入文件应按 `clock` 或 snapshot 时间递增排列，这也符合仓库中的输入约定。内存较小时可以进一步减小读取块大小。

```bash
python3 08_continuous_group_scan/39_snapshot_sending_logic_analysis.py \
  ../data/2.csv --chunksize 50000
```

脚本把相同 `time` 的记录视为同一个 snapshot，并在 snapshot 内按 `clock` 排序。发送节奏的 `inter_snapshot_gap_seconds` 使用相邻 snapshot 首条记录的 `clock` 差值，再按 `--clock-units-per-second` 转成秒，默认按照微秒处理。`inter_snapshot_time_gap_seconds` 则保留 `time` 标签之间的差值，便于对照。每轮还会记录股票数、轮内首末 `clock`、每只股票在轮内的到达偏移和归一化位置。

连续竞价模式同时包含上午和下午时，上午收盘到下午 `13:00` 的午休间隔会标记为跨时段间隔，不纳入 `run_summary.csv` 中默认的平均发送间隔。这个间隔仍会保留在逐 snapshot 结果里，例如约 `5403` 秒的值可以对应午休后的第一轮。

脚本还把当前 snapshot 与当前时刻之前 `window_seconds` 秒内的 snapshot 做集合比较。这里的 `new_vs_previous_window` 表示股票在当前窗口内是否出现过，适合检查发送集合是否在约三秒后重复覆盖。它只反映可观察到的 snapshot 内容，不能单独证明交易所内部的真实更新发生时间。

如果 CSV 含有 `cum_volume`、`cum_amount` 或 `last_price`，脚本会逐只股票比较相邻两次出现时的这些字段，记录可观察的状态变化。没有这些字段时，节奏、股票数、到达时间和集合覆盖分析仍会正常运行。

主要输出位于 `results_snapshot_logic/2/39_snapshot_sending_logic_analysis/continuous/`。

- `snapshot_summary.csv` 记录每个 snapshot 的时间、股票数、轮内持续时间和与上一轮的间隔。
- `snapshot_arrival_events.csv` 记录每条股票到达记录的排名、`clock` 偏移和归一化到达位置。
- `snapshot_three_second_window_summary.csv` 比较当前股票集合和此前三秒窗口内的股票并集。
- `stock_appearance_gap_events.csv` 记录每只股票相邻两次出现之间的时间间隔。
- `state_change_events.csv` 记录可观察字段是否发生变化及具体变化字段。
- `run_summary.csv` 汇总 snapshot 数量、股票池数量、发送间隔分位数和窗口重合率。
- `snapshot_cadence_and_size.png` 展示发送节奏和每轮股票数。
- `arrival_time_distributions.png` 展示轮内到达偏移、归一化到达位置和轮内持续时间分布。
- `rolling_three_second_update_analysis.png` 展示当前 snapshot 与此前三秒窗口的重合情况，以及可用时的状态变化率。

如果从 tmux 中以 `tmux new-window 'python3 ...'` 这种形式启动，命令执行完毕或异常退出后窗口会自动关闭。需要保留窗口时，先进入 tmux 窗口再运行命令，或在命令末尾加 `; echo exit=$?; read`。若看到 `Killed`，通常是系统内存不足，优先降低 `--chunksize`。

### `40_split_board_merge_analysis.py`

用于检验把非 300 股票和 300 股票分开建组后，两个板块的组能否重新合并。默认读取 `../data/1.csv`，组内使用脚本30相同的两两相对到达顺序约束。脚本不会把跨板块股票直接放进同一组，而是先分别建组，再检查非 300 组和 300 组之间的所有股票对。

```bash
python3 08_continuous_group_scan/40_split_board_merge_analysis.py \
  ../data/1.csv --session continuous
```

跨板块组对有三种状态。`mergeable_strict` 表示所有跨组股票对都共同出现过且没有顺序违反。`possible_missing_overlap` 表示已有共同观察的股票对都没有违反，但仍有股票对从未共同出现。`cannot_merge` 表示至少一对跨组股票发生过顺序违反。

脚本还会在组之间寻找一一匹配。如果非 300 和 300 两侧组数相同，`cross_board_matching_summary.csv` 中的 `perfect_strict_matching=True` 表示可以严格配成同样数量的合并组。`perfect_matching_but_missing_cross_pairs` 表示可以匹配，但仍有跨组股票对缺少共同观察。没有完美匹配时，说明当前板块内分组不能直接一一合并，具体冲突在 `cross_board_group_mergeability.csv` 中。

主要输出包括 `board_group_summary.csv`、`board_internal_validation.csv`、`cross_board_group_mergeability.csv`、`cross_board_matching_summary.csv`、`cross_board_matching.csv` 和 `merged_group_members.csv`。图 `cross_board_mergeability_ascending_stock_id.png` 与 `cross_board_mergeability_descending_stock_id.png` 分别展示两种遍历方向下的跨板块合并状态。这个脚本使用独立的 `results_split_board_merge/` 输出目录，不会覆盖脚本30的结果。

### `41_validate_merged_groups.py`

对脚本40生成的候选合并组做逐 snapshot 回放验证。它会在每个 `time` 中取出当前出现的组内股票，按 `stock_id` 递增顺序作为期望顺序，并检查实际 `clock` 到达顺序。只有至少两只组内股票出现的 snapshot 才参与顺序检验。

```bash
python3 08_continuous_group_scan/41_validate_merged_groups.py \
  ../data/1.csv --session continuous
```

`merged_group_validation.csv` 中的 `all_tested_times_ordered=True` 表示该合并组在所有可检验的 snapshot 中都保持递增顺序。`fully_validated_without_missing_members=True` 还要求每个 snapshot 都出现该组全部成员。具体违反时刻在 `merged_group_order_violation_events.csv`。

最终分组只保留两列 `group_id,stock_id`，位于 `final_groups.csv`。升序和降序结果分别位于 `final_groups_ascending_stock_id.csv` 和 `final_groups_descending_stock_id.csv`。默认的 `final_groups.csv` 采用升序结果，也可以用 `--final-direction descending_stock_id` 切换。只有通过所有可检验 snapshot 顺序检查的组才会写入这些最终文件。

### `42_split_board_group_pipeline.py`

后续数据集建议使用这个一键入口。它先执行脚本40，在非 300 和 300 板块内分别建组并做跨板块匹配，再执行脚本41回放所有 snapshot，最后输出干净的 `final_groups.csv`。

```bash
python3 08_continuous_group_scan/42_split_board_group_pipeline.py \
  path/to/day.csv --session continuous
```

后续分析应以 `final_groups.csv` 为分组结果。脚本30的全市场贪心结果保留为诊断用途，不再作为默认最终分组。

如果预先有明确的组数假设，例如四组，并且普通分组结果出现少量残余组，可以加上 `--repair-to-group-count 4`。脚本会选出最大的四个核心组，把残余股票逐只尝试吸收到核心组中，只有全时刻顺序验证通过才会写入修复后的 `final_groups.csv`。没有严格兼容组的残余股票会保留为 unresolved，不会被强行塞入某组。

```bash
python3 08_continuous_group_scan/42_split_board_group_pipeline.py \
  path/to/day.csv --session continuous --repair-to-group-count 4
```

修复诊断位于 `43_repair_to_fixed_group_count/`。`leftover_candidate_scores.csv` 记录每只残余股票对四个核心组的兼容性，`leftover_assignments.csv` 记录最终选择，`run_summary.csv` 中的 `final_groups_written=True` 才表示四组结果通过全时刻验证。

### `44_seeded_constraint_grouping.py`

如果四个组头已经由业务或粗排结果确定，可以直接用组头做约束传播。默认组头是 `1,2,3,7`。脚本每轮优先处理与其他组冲突最多、可行组最少的股票。某只股票只有一个无冲突组时就被强制放入该组。多个组都兼容时按共同观察支持度择优，并在 `assignment_trace.csv` 中标记为歧义选择。与所有组都冲突或没有任何共同观察证据的股票会保留在 `unresolved_stocks.csv`。

```bash
python3 08_continuous_group_scan/44_seeded_constraint_grouping.py \
  path/to/day.csv --heads 1 2 3 7 --session continuous
```

只有所有股票都已分配且所有可检验 snapshot 都保持组内递增顺序时，才会生成 `final_groups.csv`。如果某些股票存在多个兼容组，说明相对顺序约束本身无法唯一确定它们的归属，脚本会保留这部分歧义信息，不应把这种择优结果理解为唯一证明。

### `45_validate_final_groups_on_new_day.py`

用 `1.csv` 生成的最终分组检查 `2.csv` 是否仍然成立。默认会优先寻找脚本44生成的 `final_groups.csv`，也支持通过 `--groups` 显式指定分组文件。

```bash
python3 08_continuous_group_scan/45_validate_final_groups_on_new_day.py \
  ../data/1.csv ../data/2.csv --session continuous
```

主要结果在 `results_cross_day_final_groups/1/validate_on_2/continuous/`。`reference_group_validation.csv` 检查每组在所有 snapshot 的顺序，`reference_pair_validation.csv` 检查当前日共同观察到的股票对，`reference_group_order_violation_events.csv` 保存具体违反时刻。`fully_validated_on_current_day=True` 要求组内成员存在、股票对共同出现且顺序全部通过。

### `01_multi_round_arrivals.py`

默认从连续竞价中选择股票数量最多的四轮，画成一个 2×2 图。也可以手动指定四个 `time`。

```bash
python3 08_continuous_group_scan/01_multi_round_arrivals.py day.csv
python3 08_continuous_group_scan/01_multi_round_arrivals.py day.csv \
  --times 09:30:03.000 09:30:33.000 09:31:03.000 09:31:33.000
```

各模式都会输出统一横轴图 `multi_round_arrivals.png`、局部放大图 `multi_round_arrivals_zoomed.png`、`round_summary.csv` 和 `round_gaps.csv`。

用 `--session phases` 在同一张图上看开盘集合竞价、上午连续竞价、下午连续竞价和收盘集合竞价，每段各一轮。

```bash
python3 08_continuous_group_scan/01_multi_round_arrivals.py day.csv --session phases
```

默认时段为 09:15–09:25、09:30–11:30、13:00–14:57 和 14:57–15:00。连续竞价时段含起点，集合竞价时段含两个端点。各时段选股票最多的一轮，数量相同取最早一轮。也可用 `--times` 按上述顺序指定四个实际 `time` 值。第一项可手动指定 09:30 前的其他快照，例如 `09:03:39.000`，图上会标为 `Pre-open snapshot`。

四阶段模式的图和 CSV 保存在 `results/文件名/08_continuous_group_scan/phases/`，其他模式保存在上一级目录。两张图都以本轮第一只股票为时间零点，横轴用毫秒直接标出刻度，纵轴为累计股票数。

- `multi_round_arrivals.png` 的标题为 `Shared time axis`，统一四个子图的横轴范围和刻度，用来比较到达时长。
- `multi_round_arrivals_zoomed.png` 按各轮到达时长缩放横轴，用来观察各轮的阶梯细节。水平段表示等待下一只股票的时间，橙线标在最长的若干相邻 gap 结束处。

`round_summary.csv` 中的 `duration_us` 是一轮首末两条记录的时间差，`round_gaps.csv` 中的 `gap_us` 是相邻到达的时间差。CSV 中的时间差都以微秒计。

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

### `04_auction_group_validation.py`

用指定的盘前或盘后轮次建立股票分组，再到连续竞价轮次验证。把 `--auction-time` 换成 CSV 中的实际 `time` 值。两个 gap 阈值都以微秒为单位。

```bash
python3 08_continuous_group_scan/04_auction_group_validation.py day.csv \
  --auction-time 09:03:39.000 --auction-gap-us 100 --continuous-gap-us 1000
```

集合竞价参考轮用 `--auction-gap-us` 切出 K 组。连续竞价对照默认选股票覆盖最多的一轮，在该轮最大的 K−1 个相邻 gap 处切开。可用 `--continuous-reference-time` 改选对照轮。其余连续竞价轮各自用 `--continuous-gap-us` 切分，两种参考都用这些轮次验证。

先看 `summary.csv`。其中 `auction` 使用集合竞价参考轮能覆盖的全部股票。`auction_matched` 和 `continuous_matched` 在相同轮次、相同股票上分别评估两个参考。两个参考原始组数相同，部分股票缺席时，实际参与检验的组数见 `median_reference_groups_present`。

- `mean_pair_recall` 看参考轮的同组股票对在验证轮中保留了多少。它偏低、`mean_pair_precision` 偏高时，常见情况是参考大组在连续竞价被切成了几个小组。Precision 的分母是验证轮的同组股票对，用来观察这些小组有多少跨越了参考边界。
- `round_validation.csv` 中的 `interleaved_reference_groups` 统计在已知成员的到达序列中被别组插入的参考组数。低 recall、较少交错、组内顺序稳定，可以一起作为检查粗组内部是否有小批次的依据。
- `within_gap_p95_us` 和 `between_gap_p05_us` 按固定参考标签计算，只统计原始轮里真正相邻且都有标签的两条记录。两个分位数各自的样本量在对应的 `*_gap_count` 列。

`reference_groups.csv` 保留两个参考轮的股票分组。默认输出到 `results/文件名/04_auction_group_validation/盘前或盘后时刻/`。同一个时刻下试不同阈值时，可以用 `--out` 分开保存。

### `05_pair_proximity_validation.py`

用连续竞价前半段的轮次找经常在指定微秒窗口内到达的股票对，再用后半段验证。两只股票同时出现才计入分母。默认要求前半段至少共同出现 30 轮，其中至少一半落在窗口内，最多验证前 5,000 对。可用 `--session am` 或 `--session pm` 在单个时段内按轮次数量对半切分。

```bash
python3 08_continuous_group_scan/05_pair_proximity_validation.py day.csv \
  --window-us 100 --min-common 30
```

先在 `summary.csv` 看验证股票对数、覆盖股票数、`median_test_excess` 和 `p90_test_excess`。逐对结果在 `pair_validation.csv`。

- `test_close_rate` 是该股票对在验证轮共同出现时，`clock` 差落在窗口内的比例。
- `test_rank_baseline` 用同一轮、相隔同样到达名次的所有股票对计算比例，再跨轮平均。两只股票若相隔 3 个名次，就用当轮所有同样相隔 3 个名次的股票对做基线。
- `test_excess` 是实际比例减去基线。样本充足且差值在另一天也能复现的股票对，可以进一步检查其成员关系。读单对结果时先确认 `enough_test_rounds`。

试跑窗口可用 50、100、200 µs，单位是两只股票的到达时间差。输出路径按时段和窗口区分。比较窗口后，用另一天的连续竞价复核观察结果。

### `06_boundary_validation.py`

检验连续竞价的阶梯之间，是否反复出现由相同股票隔开的长停顿。输入为按 `clock` 排序的单日 CSV。同一 `time` 内同一只股票取最早一条。

```bash
python3 08_continuous_group_scan/06_boundary_validation.py day.csv --gap-us 1000
```

脚本按 `time` 把所选时段的轮次平分。前半段默认分成三部分，每部分选股票数最多的一轮作为参考。每个参考轮按相邻 `clock` 差切出批次，从最长的合格间隔中最多保留五处，并记录分界两侧各最多八只最近的股票。后半段逐轮找这些股票。两侧股票仍能分开，且两侧最近的股票之间至少有一个超过阈值的原始相邻 gap，就计作复现。两侧整批换位也可以复现。

- `--gap-us` 是长间隔的阈值，单位为微秒，使用严格大于。`1000` 是试跑值。
- `--top-gaps` 限制每个参考轮最多检验几个分界，默认 `5`。
- `--anchor-stocks` 是每侧最多记录几只股票，默认 `8`。`--min-side` 是参考轮和验证轮每侧至少需要的股票数，默认 `2`。
- `--session am` 或 `--session pm` 在单个连续竞价时段内做前后半段验证。`--reference-times` 可指定前半段内的一个或多个实际 `time` 值。

默认输出到 `results/文件名/06_boundary_validation/continuous/1000us/`。

- `boundary_validation.csv` 每行一个候选分界。`eligible_rounds` 是两侧股票数量都达标的验证轮数。`recurrence_rate` 是这些轮次中复现的比例，两侧交错的轮次计为失败。`excess_when_separated` 只在两侧可以分开的轮次计算，用实际长 gap 命中率减去基线。基线取当轮所有相同名次跨度窗口中含长 gap 的比例，再跨轮平均。跨度越大，窗口越容易覆盖长 gap。
- `boundary_rounds.csv` 每行记录一个分界在一轮中的状态。有足量股票时，可区分复现、两侧交错、可分开但中间没有长 gap。`reverse` 表示两侧相对参考轮是否换位。`stock_before_gap` 和 `stock_after_gap` 给出搜索区间内最大相邻 gap 两侧的实际股票。
- `round_summary.csv` 记录每个验证轮的股票数和批次数。批次数等于一加上该轮超过所选阈值的相邻 gap 数。

先看 `eligible_rounds`，再结合 `recurrence_rate` 和 `excess_when_separated` 判断候选分界。若多处分界有足够轮次、复现率高且超过基线，可以在另一天用同一批分界股票做独立复核。若每轮可切出多个批次，但多数分界很少复现，应先报告批次的数量和间隔特征，把固定股票成员保留为待验证假设。

### `07_dynamic_group_validation.py`

```bash
python3 08_continuous_group_scan/07_dynamic_group_validation.py day.csv \
  --gap-us 25 --min-common 30 --min-same-rate 0.90
```

输入为按 `clock` 升序的单日 CSV。脚本先在每轮相邻 `clock` 的差值严格大于 `--gap-us` 微秒处切出到达批次。建组时使用所选时段的前半段，对每一对股票累计共同出现的轮数和同批出现的轮数。同批率的分母是两只股票都出现的轮数。

脚本从同批率最高的股票对开始合并。合并后的组内任意一对都要在至少 `--min-common` 个建组轮共同出现，并且同批率达到 `--min-same-rate`。例如 A、B 经常同批，B、C 也经常同批，三只一起成组还需要 A、C 达到同样的条件。组至少有两只股票，缺少足够成组证据的股票会保留空白 `group_id`。默认参数是试跑值。

固定这份股票分组后回放所选时段的全部轮次。前半段结果标为 `build`，后半段标为 `holdout`。每轮用当轮出现且已有分组的股票比较成员关系，整组交换到达先后时成员指标仍可为满分。用 `--session am` 或 `--session pm` 可以在上午或下午各自建组和验证。

- `summary.csv` 先看 `holdout` 行的 `learned_groups`、`mean_stock_coverage`、`mean_observed_pair_coverage` 和 `mean_membership_jaccard`。覆盖率分别表示当轮股票中已分组的比例，以及实际同批股票对中两只都已分组的比例。平均值按轮计算。
- `round_validation.csv` 给出每轮的覆盖率、分组拆分和批次混合。 `model_pair_retention` 是模型同组股票对里在该轮仍同批的比例。`observed_pair_explained` 是两只股票都已分组的实际同批对中，被模型分到同一组的比例。`membership_jaccard` 用匹配对数除以两边同批股票对的并集。`exact_match` 表示两边的同批对完全一致。并集为空时，这两列留空。查看满分时同时看当轮覆盖率。
- `stock_groups.csv` 列出全时段见过的股票、学得的组号和两个半段的出现轮数。
- `group_validation.csv` 记录后半段各组有至少两只成员出现的轮数，以及当轮出现的成员全部落在同一批的比例。可结合逐轮表的 `mixed_observed_batches` 判断是否还有别的组混进来。

结果保存在 `results/文件名/07_dynamic_group_validation/时段/阈值与建组参数/`。

### `08_union_find_threshold_scan.py`

```bash
python3 08_continuous_group_scan/08_union_find_threshold_scan.py day.csv
python3 08_continuous_group_scan/08_union_find_threshold_scan.py day.csv \
  --thresholds 1000 500 200 100 50 25 10 5 2 1 0
```

对每个阈值，脚本清空并查集并从所选时段的第一轮开始。每轮在相邻 `clock` 差严格大于阈值的位置切批。当前轮同批的股票必须属于同一组，分批的股票必须属于不同组。每只股票只在实际出现时提供这两类证据。遇到第一处矛盾，脚本打印时刻和相关股票 ID，继续下一个阈值。默认从 1000 µs 扫到 0 µs，可用 `--thresholds` 自定。用 `--session am` 或 `--session pm` 可以在上午或下午单独扫描。

按整数微秒时间戳计算，阈值为 1 µs 时，恰好相隔 1 µs 的两只股票仍在同一批。只要轮内 `clock` 唯一，阈值为 0 µs 时应全是单股组且无矛盾。`uncut_adjacent_gaps` 统计全时段小于等于阈值的相邻 gap 数，即使并查集遇到冲突提前停止也会统计全时段。

- `threshold_summary.csv` 记录每个阈值通过的轮数。全程无矛盾时，`non_singleton_groups` 和 `largest_group_size` 有助于识别全切成单股或全并成一组的情况。`rounds_rechecking_pairs` 是同时出现至少一对已同组股票的通过轮数，同一对在不同轮复核时每轮各计一次股票对观测，累计在 `rechecked_pair_observations`。
- `first_conflicts.csv` 每个失败阈值记录一处冲突。`split_existing_group` 表示已同组的两只股票当轮落入不同批次，首次连通时刻会打印在终端，并写入 `first_connected_time`。`merge_conflicts_with_prior_split` 表示当轮同批会触发合并，但合并涉及之前见过的分批关系。`prior_separation_time` 和 `prior_stock_a/b` 给出造成矛盾的历史轮次和两只历史股票。
- `stock_groups.csv` 列出通过的阈值对应的并查集分组，股票通过直接或传递的同批记录连在一起。

`consistent` 表示给定阈值下存在一种固定分组，与当天所选轮次的所有同批和分批记录相容。组数和复核轮数说明通过结果实际覆盖了多少跨轮证据。输入仍为按 `clock` 排序的单日 CSV，输出在 `results/文件名/08_union_find_threshold_scan/时段/`。

追踪某对股票第一次在并查集中连到一起的轮次时，用同一个阈值和时段运行以下命令。`--trace-times` 可选，用来在终端直接比较指定轮次。

```bash
python3 08_continuous_group_scan/08_union_find_threshold_scan.py day.csv \
  --thresholds 100000 --trace-stocks 1 9 \
  --trace-times 09:30:03.000 09:36:03.000
```

终端显示首次通过已接受合并连在一起的轮次、原始数据中首次同批的轮次，以及原扫描的第一处冲突。输出在所选时段目录下的 `trace/100000us/1_and_9/`。

- `pair_rounds.csv` 列出两只股票共同出现的全部轮次。 `clock_diff_us` 是头尾时间差，`max_adjacent_gap_us` 是头尾之间最大的相邻 gap。原始数据中两只股票在同一批的条件是每一步相邻 gap 都小于等于阈值。 `scan_accepted` 表示该轮已被并查集接受。
- `merge_path.csv` 从第一只股票到第二只股票列出连接证据。每个 `link` 对应一次已接受的同批合并。每个 `step` 是该轮内一对实际相邻的股票及其 gap。不同 `link` 可以来自不同轮次，首次连接时刻是路径上最晚的一次合并。
### `09_update_pattern_group_scan.py`

这个实验不使用 `exchange`、原始价格、原始盘口价格或 `clock` 建组。它用 `time` 对齐 snapshot，比较每只股票在相邻 snapshot 之间是否发生字段更新。更新信号可以选择成交字段、盘口价格、盘口数量、全部盘口字段或全部字段。

```bash
python3 08_continuous_group_scan/09_update_pattern_group_scan.py day.csv --signal all --cluster-mode dense --thresholds 0.2 0.3 0.4 0.5 0.6 0.7 0.8 --min-common 30 --min-active-union 5 --min-neighbor-rate 0.8
```

脚本把股票作为节点。两只股票在前半段 snapshot 中同时出现至少 `--min-common` 次，且更新事件 Jaccard 不低于阈值，就连一条边。默认的 `dense` 模式要求每个候选组中的每只股票至少和组内 `--min-neighbor-rate` 比例的其他股票有有效边，避免通过 A-B、B-C 这样的链式关系把股票全部合并。`components` 模式保留旧的连通分量方法，用于对照。后半段完全不参与建组，只用于验证这些关系是否稳定。

可以分别测试不同更新信号。

```bash
python3 08_continuous_group_scan/09_update_pattern_group_scan.py day.csv --signal trade --cluster-mode dense
python3 08_continuous_group_scan/09_update_pattern_group_scan.py day.csv --signal book_price --cluster-mode dense
python3 08_continuous_group_scan/09_update_pattern_group_scan.py day.csv --signal book_quantity --cluster-mode dense
```

- `threshold_summary.csv` 汇总各 Jaccard 阈值下的组数和后半段指标。`graph_components` 是候选边图的原始连通分量数，`all_components` 是实际输出组件或 dense 组数。优先看 `mean_within_test_jaccard`、`mean_between_test_jaccard` 和 `test_within_between_margin`，同时看 `assigned_stocks` 和 `largest_group_size`。
- `stock_groups.csv` 给出每个阈值下的股票组号。组号只在同一个阈值内有意义。
- `pair_scores.csv` 保存前半段分数最高的股票对。它包含前后半段的共同 snapshot 数、更新模式 Jaccard 和前半段是否被放进同一组。数量由 `--report-pairs` 控制。
- `round_activity.csv` 给出每个 snapshot 出现的股票数、发生更新的股票数和平均更新字段数。
- `stock_summary.csv` 给出每只股票前后半段的出现和更新次数。
- `activity_matrices.npz` 保存 presence、update 和 changed-field-count 矩阵，方便进一步调试。
- `threshold_summary.png` 看阈值变化时的组数，以及后半段组内和组间更新模式的分离程度。

这里的 Jaccard 是更新事件的 Jaccard。它回答的是两只股票是否在相同 snapshot 中一起发生变化，不代表它们的价差或盘口状态相似。 `clock` 可以在候选组确定后作为诊断变量继续分析。

结果保存在 `results/文件名/09_update_pattern_group_scan/时段/信号/建组模式/`。

### `10_stock_profile_analysis.py`

用原始单日 CSV 检查编号区间、成交额和更新频率。加 `--groups` 后，同时评估实验 09 的候选组。把示例中的 `all/dense` 换成实际跑过的信号和模式。

```bash
python3 08_continuous_group_scan/10_stock_profile_analysis.py day.csv \
  --groups results/day/09_update_pattern_group_scan/continuous/all/dense/stock_groups.csv
```

股票编号默认在 10000、20000、30000 处分区，可用 `--id-cuts` 调整。日内观测成交额和成交量取同一股票最后一条与第一条累计值之差。只有一条记录时留空，首末观测时刻也会写出。成交额按股票做四分位分桶，`--turnover-quantiles` 可调整。并列金额不会为了填满分位桶而拆开。

- `stock_profile.csv` 每行一只股票，包含编号区间、成交额分位、成交量、观测覆盖和更新率。成交更新看 `cum_volume`、`cum_amount`、`last_price`，盘口更新看五档买卖价格和数量。各更新率的分母是有所选时段前序记录、可以比较的 snapshot 数。单独跑画像时使用连续竞价，指定分组时沿用实验 09 的时段。
- `id_bucket_summary.csv` 和 `turnover_bucket_summary.csv` 汇总各桶的股票数、成交规模和更新率。指定分组时还会汇总桶内合格股票对的后半段更新 Jaccard。成交额桶使用全天观测值，适合描述当天的数据。
- `group_composition.csv` 显示候选组在各编号和成交额桶的构成。`expected_stocks_if_random` 是保持组大小并在该阈值已分入非单股组的股票中随机分配时的期望数量。`enrichment` 大于 1 表示这个桶在组内占比高于在已分组股票池的占比。
- `matched_group_validation.csv` 使用实验 09 的后半段矩阵，比较全部达到 `--min-common` 和 `--min-active-union` 的股票对。分组对照按股票对两端的「编号区间 × 前半段成交额分位」匹配。同一类组合里，用不同组股票对（包括单股组）作对照，再按匹配到的同组股票对数加权。先看 `matched_within_coverage` 和 `matched_within_pairs`，再看 `matched_margin`。没有对照的股票对会降低匹配覆盖率。若组内优势在匹配后仍存在，说明在这两类特征相近的股票对中，候选组仍有额外的更新相似度。

指定分组时，保留同一实验 09 目录下的 `stock_summary.csv`、`round_activity.csv` 和 `activity_matrices.npz`。结果默认保存在 `results/文件名/10_stock_profile_analysis/`，标准的实验 09 输入会把时段、信号和建组模式附在路径下。省略 `--groups` 可单独生成股票画像和分桶统计。

### `11_arrival_gap_groups.py`

这个脚本把“同组股票在共同出现的轮次中，绝对到达时间差长期较小”转换成可验证的候选分组。只使用连续竞价，按轮次数一分为二。前半段用于找候选股票对和建组，后半段只用于验证，因此输出可以区分建组样本内的拟合和跨时段的复现。

```bash
python3 08_continuous_group_scan/11_arrival_gap_groups.py day.csv \
  --windows-us 25 50 100 --min-common 100 --lag-at-us 50
```

`--windows-us` 是共同出现时两只股票绝对 `clock` 差的训练 P95 上限，单位是微秒。这里的 P95 使用最近秩定义，样本数为 `n` 时取排序后的第 `ceil(0.95n)` 个值。`--min-common` 要求一对股票在建组半段至少共同出现这么多轮。默认建组阈值是 25、50、100 µs。脚本先在最大阈值上筛选候选对，再用 complete linkage 建组，因而一个输出组内每一对股票都满足当前阈值，避免只凭 A–B、B–C 的链式关系把 A、B、C 合成一组。

结果保存在 `results/文件名/11_arrival_gap_groups/时段/`。

- `threshold_summary.csv` 给出每个阈值的非单股组数、被分配股票数、建组股票对数和最大组大小。`tested_pairs` 是后半段共同出现轮数达到 `--min-common` 的组内股票对数，`test_p95_pass_fraction` 是这些股票对在后半段仍满足阈值的比例，`groups_all_pairs_pass` 是组内所有已测试股票对都通过的组数。
- `stock_groups.csv` 给出每个阈值下的股票和组号。组号只在同一个阈值内有意义。
- `pair_validation.csv` 给出训练 P95、后半段 P50/P95、后半段通过率和 `test_excess`。`test_excess` 是实际落在阈值内的比例减去同一轮、同一到达名次跨度股票对的比例。它用于排除“任何相近名次的股票都容易接近”的解释。
- `group_validation.csv` 按组汇总后半段的测试对数、通过对数、最差 P95 和中位 `test_excess`。组要同时有足够测试对，并且组内股票对整体通过，才适合继续作为候选组。
- `group_lags_*us.csv` 只在指定 `--lag-at-us` 时生成。它固定每个组的一个训练期锚点，检查不同组之间的有符号到达延迟是否在后半段重复。`test_repeats_lag` 为真是额外的时序证据，不能单独用来合并两个组。

四个指标的解读顺序是 `tested_pairs`、`test_p95_pass_fraction`、`median_test_excess` 和 `groups_all_pairs_pass`。只有一两个非单股组或测试对数量很少时，较高的通过率不足以支持稳定分组。训练和后半段按轮次切开，仍应在另一天重复运行。

### `12_stock_id_runs.py`

在每个连续竞价快照中按 `clock` 排出到达顺序，再按股票代码的数值切递增段。相同 `clock` 保留 CSV 行顺序。同一轮同一股票只保留最早的记录。代码统一补齐六位，例如 `2462` 写为 `002462`。默认把 `300` 和 `301` 开头的股票标为创业板，其余记为 `other`。用 `--chinext-prefixes 300` 可以单独检验 `300` 前缀。

```bash
python3 08_continuous_group_scan/12_stock_id_runs.py day.csv
python3 08_continuous_group_scan/12_stock_id_runs.py day.csv \
  --inspect-time 09:36:03.000 --min-common 100 --min-same-rate 0.90
```

- `id_only` 在后一个股票代码小于前一个的位置切段。
- `id_and_board` 也在创业板与其他股票相邻切换的位置切段。两个方案都保留原到达顺序，`clock` 用于排序。

在前半段，统计每对股票共同出现的轮数，以及其中同段的比例。默认要求至少 100 轮、同段率至少 90%。用 complete linkage 形成候选组，每组的所有股票对都要满足这两个条件。后半段固定成员，比较当轮观察到的同段股票对与模型同组股票对。

- 终端的 `one board switch` 是后半段两类股票都出现的轮次中，两类各自连续且全轮只切换一次的比例。`board_switches.csv` 也记录了 `switches_inside_id_runs`，它统计股票代码仍在递增时出现的板块切换。可以用 `tied_clock_descents` 检查有多少代码回落发生在并列到达时间戳处。
- `summary.csv` 对比两个方案。先看 `median_segments` 和 `median_largest_segment` 判断递增段大致有多长，再结合 `mean_stock_coverage`、`mean_observed_pair_coverage` 与 `mean_membership_jaccard` 看固定组的整体验证。Jaccard 只比较验证轮中已分组且实际出现的股票，覆盖率说明这个集合有多大。
- `mean_model_pair_retention` 是后半段逐轮计算的已出现同组股票对仍然同段的比例，再跨轮平均。若保留率高而 Jaccard 低，观测段往往包含多个候选组。两个批次顺次到达时，前批末尾的股票代码低于后批开头，并且切分规则允许跨过该处，便会观察到一条更长的递增段。
- `segments.csv` 给出后半段股票最多的一轮的段边界、起止到达名次和股票代码。可用 `--inspect-time` 换成指定快照。
- `stock_groups.csv` 和 `round_validation.csv` 分别列出固定候选组成员和逐轮留出结果。

用 `--session am` 或 `--session pm` 可以在单个时段内分别建组和验证。结果保存在 `results/文件名/12_stock_id_runs/时段/`。同一个时段重复试参数时，可用 `--out` 保存到另一个目录。

#### 回放固定组的边界

```bash
python3 08_continuous_group_scan/12_stock_id_runs.py day.csv \
  --boundary-groups results/day/12_stock_id_runs/continuous/stock_groups.csv
```

输入同一天、同一时段的原始数据与实验 12 的分组表。保留表中的 `id_and_board` 成员和板块标签，只回放同一批后半段轮次。结果保存在该时段结果目录的 `boundaries/`。

- `group_contiguity.csv` 对每组统计至少两只成员出现的轮数和平均出现成员数。`contiguous_rate` 要求所有当轮出现成员在原始到达队列中连成一块，包括未分组股票在内的任何外部股票插入都算失败。`single_segment_rate` 只要求当轮出现成员位于同一个代码与板块规则切出的段，允许有外部股票插入。
- `boundary_pairs.csv` 按组对和到达方向统计。要求两组属于同一板块，每组当轮至少出现两只成员且各自连续，并在原始队列中直接相邻。对照两个方向的 `adjacent_rounds` 与 `same_segment_rate`，可以找出换序后才出现的代码分界。终端 `Both orders` 汇总两个方向各至少有 20 个相邻轮次的组对数量。
- `gap_above_within_p95_rate` 判断实际跨组时间差是否严格大于同一轮两侧组内相邻时间差合在一起后的最近秩 P95。终端的对应比例只统计两组被代码切段归到同一观测段的分界观测。这个时间差对照可以进一步核查代码顺接处是否也有时间空档。

### `13_auction_stock_id_groups.py`

用集合竞价或盘前一轮作为固定参考，再到连续竞价检验。脚本可单独运行，只需要同一天含 `clock`、`time`、`stock_id` 的原始 CSV，以及 NumPy 和 pandas。

```bash
python3 08_continuous_group_scan/13_auction_stock_id_groups.py day.csv
python3 08_continuous_group_scan/13_auction_stock_id_groups.py day.csv --auction-time 09:03:39.000
```

默认在开盘集合竞价（09:15–09:25）、收盘集合竞价（14:57–15:00）和其他 09:30 前的快照中选股票数最多的一轮。股票数并列时优先选集合竞价，再选出现最早的一轮。终端的 `full` 表示参考轮覆盖了文件中全天出现过的全部股票。`--auction-time` 可以直接指定 CSV 里的盘外快照。

两个方案都按 `clock` 排序，保留第一条到达记录，按数值从小到大识别股票代码的递增段。代码默认分成 `300` 和其他两类。用 `--separate-prefixes 300 301` 可以把 `301` 也并进 `300` 一类。

- `id_and_board` 在原始到达序列中遇到代码回落或类别切换就切组。
- `board_stream` 先按类别取出两条子序列，各自保留原始到达顺序，再在代码回落处切组。

连续竞价的每一轮用相同规则切段，在参考轮与当轮都出现的股票上比较。先看参考覆盖与 `reference_groups`，再看 `mean_pair_recall` 和 `mean_membership_jaccard`。前者衡量参考同组对在连续竞价中同段的比例。若保留率高而 Jaccard 低，可以从 `mean_pair_precision` 检查一个连续竞价观测段是否常覆盖多个参考组。`mean_order_ok_fraction` 看参考组中当轮出现至少两只的组，有多少组在该轮仍按代码递增。

`reference_groups.csv` 保存两套参考组，`round_validation.csv` 保存逐轮结果，`summary.csv` 汇总验证。输出路径为 `results/文件名/13_auction_stock_id_groups/参考时刻/时段/`。用 `--session am` 或 `--session pm` 可单独验证上午或下午。

#### 用同一参照评估全天各阶段

```bash
python3 08_continuous_group_scan/13_auction_stock_id_groups.py day.csv \
  --auction-time 09:03:39.000 --session all
```

用指定轮固定成员，在原始文件中逐轮评估其他快照。参考轮本身排除在验证之外。终端和 `phase_summary.csv` 分阶段给出盘前、开盘集合竞价、上午和下午连续竞价、收盘集合竞价，以及文件中出现的其他非连续时段。

- 每轮按相同规则切观测段，在该轮与参考轮共同出现的股票上比较同组对。Recall 的分母是参考同组对，precision 的分母是观测同段对，Jaccard 的分母是两者的并集。
- `exact_match_rounds` 要求该轮共同股票上没有拆分对和混合对。至少有一个参考同组对或观测同段对的轮次计入 `scored_rounds`。没有这类股票对时，逐轮的 Jaccard 和 `exact_match` 留空。
- `mean_reference_coverage` 衡量每轮出现的参考组成员占全体参考股票的比例。若要看所有参考股票都出现时是否吻合，比较 `exact_match_full_reference_rounds` 和 `full_reference_rounds`。

#### 定位拆分和疑似跨组的股票

```bash
python3 08_continuous_group_scan/13_auction_stock_id_groups.py day.csv --diagnose
```

保留上次的参考时刻、股票前缀和验证时段。默认诊断 `board_stream`，可用 `--diagnose id_and_board` 检查另一种切法。

```bash
python3 08_continuous_group_scan/13_auction_stock_id_groups.py day.csv \
  --auction-time 09:03:39.000 --session pre_open --diagnose
```

这条命令只统计全天汇总中的 `pre_open` 阶段，并排除参照轮。其他阶段也可用 `phase_summary.csv` 里实际出现的阶段名称直接筛选。以下诊断表保存在所选时段目录下。

- `split_pairs` 统计参考同组、验证分段的股票对，`mixed_pairs` 统计参考不同组、验证同段的股票对。两者都只比较两边实际出现的股票，同一对股票在不同轮分别计数。若拆分数明显更大，参考组相对于连续竞价的观测段偏粗。若混入数更大，参考切得偏细的证据更多。
- `diagnostics/board_stream/stock_diagnostics.csv` 按疑似跨组轮数排序。候选股票必须落在比本参考组最大碎片更小的碎片中，同时，所在观测段内有参考标签的股票超过半数来自同一个其他参考组。相同大小的最大碎片允许并列。表中的 `solo_candidate_rounds` 统计该股票是段内唯一同参考组成员的轮数。
- `stock_change_events.csv` 记录候选事件的时间、参考组、当轮段号和占多数的参考组。`same_reference_in_run` 可用来判断股票是单独出现，还是和原组的其他成员一起进入该段。
- `reference_group_diagnostics.csv` 按损失的同组对排序，给出每个参考组的可检验轮数和拆分轮数。覆盖范围包括仅被分拆、片段中没有其他参考组占多数的情况。

#### 逐轮查看一只股票的队头

```bash
python3 08_continuous_group_scan/13_auction_stock_id_groups.py day.csv \
  --auction-time 09:03:39.000 --session pre_open --trace-stock 2939
```

输入 `2939` 或 `002939` 都可以。终端会打印参照轮和所选时段的每一轮，未出现时显示 `present=False`。追踪使用与默认诊断相同的 `board_stream` 切法。

- `reference_group` 与 `reference_head` 是固定参照的组号和队头。`observed_run` 是该轮的段号，跨轮比较队头看 `observed_head` 的股票代码，比较队头对应的固定参考组看 `head_reference_group`。完整的 `stock_trace_002939.csv` 还记录段大小、参照队头是否到场，以及原始队列和同板块序列中分别有哪些前后邻居。
- `majority_reference_group` 是当轮该段里占严格多数的参考组。`cross_group_candidate` 沿用疑似跨组的原判据，结合 `same_reference_in_run`、`largest_reference_fragment` 和 `same_head_as_reference` 可判断多数归属与队头是否给出相同线索。

#### 统计股票跨过哪些参考组

```bash
python3 08_continuous_group_scan/13_auction_stock_id_groups.py day.csv \
  --auction-time 09:03:39.000 --session pre_open --group-hops
```

每轮按 `board_stream` 切段，再用当轮每段队头在固定参照里的组号给该段标记。队头在参照轮缺席时，该段的成员记入未映射轮数。只统计所选验证轮。跟踪的是固定参考组号，观测段号只用于定位某一轮。

- `group_hops/group_pair_hops.csv` 每行一个无序组对。`stocks_seen_in_both` 是在两个组里都出现过的不同股票数，同一只来回多次仍只算一只。`stocks_from_group_a` 和 `stocks_from_group_b` 分别给出两边有多少原成员曾出现于这两个组，可与各组在选定时段出现过的原成员数对照。
- `direct_switch_stocks` 数相邻两次可映射的观测中直接在该组对之间换过的股票。两列方向次数累计每次这样的变化，缺席轮和未映射轮不提供组号。
- `stock_hop_groups.csv` 列出每只跨过两个以上组的股票及其在各组的轮数。`group_hop_combinations.csv` 按完整组集合计数。例如一只股票去过 3、4、5 组，会在组对表计入 3↔4、3↔5、4↔5，在完整组合表只计入 `3+4+5`。

#### 只用连续竞价的 stock_id 建组

如果暂时不使用集合竞价参照，可以只在上午和下午连续竞价快照中建立参照组并统计横跳：

```bash
python3 08_continuous_group_scan/13_auction_stock_id_groups.py day.csv \
  --session continuous --continuous-hops
```

默认会把每个连续竞价时刻依次作为候选参照，用其他连续竞价时刻的同组对稳定性评分，优先选择平均 pair recall 更高的参照轮，再用 membership Jaccard 和组数辅助排序。这样某一轮把多个组拼成一个大组时，不会因为 precision 较高而被优先选中。也可以指定参照时刻：

```bash
python3 08_continuous_group_scan/13_auction_stock_id_groups.py day.csv \
  --session continuous --continuous-hops \
  --continuous-reference-time 09:30:00.000
```

指定参照时刻时只评估这一轮与其他连续竞价时刻的稳定性，适合快照数量较多的文件。省略该参数会评估所有候选参照之间的稳定性，耗时会随时刻数增加得更快。

仍然按 `stock_id` 的递增段建组，默认把 `300` 前缀和其他股票分成两条序列。参照轮给每只股票固定的初始组。其他轮次不会用段头给整段贴标签，而是逐只读取股票的参照组。如果一条递增段里出现多个参照组，就记录为混合段。这样 `[1,124,125]` 会被识别为多个组被拼在一起，`125` 仍保留在自己的参照组，不会因为 `2` 缺失而被误归组。

输出目录为 `results/文件名/13_continuous_stock_id_groups/参照时刻/continuous/continuous_consensus/`：

- `reference_candidate_scores.csv` 比较每个连续竞价时刻作为参照的稳定性，记录组数、pair recall、pair precision 和 membership Jaccard。
- `reference_group_summary.csv` 给出连续竞价参照组数、每组队头和组大小。
- `continuous_round_summary.csv` 给出每轮实际递增段数、能映射到参照组的段数和股票数。
- `mixed_run_events.csv` 列出包含多个参照组的递增段，包含该段的股票和参照组集合。
- `mixed_run_stocks.csv` 列出参与混合段的股票以及混合段涉及的组。它表示混合段参与者，不直接等同于股票真实换组。
- `mixed_group_pairs.csv` 统计哪些固定组经常在同一条递增段中出现，可用来判断组边界是否可能被缺失更新合并。
- `group_overlap_pairs.csv` 用来判断两个参考组是否真的应该合并。`joint_rounds` 是两组成员在同一轮都出现的轮数，`same_run_rounds` 是它们在同一条递增段中的轮数，`separated_rounds` 是同轮出现但落在不同递增段的轮数。`same_run_rate` 高而 `separated_rate` 低，说明两组边界经常消失。`interleaved_rounds` 统计同一递增段中出现 A-B-A 或 B-A-B 的轮数，数值高时更像组内穿插或缺失更新造成的混合，不能仅凭同段就直接合并。`block_adjacent_rounds` 统计两组在同一段中以连续块相接的轮数。
- `mixed_run_events.csv` 还会给出每条混合段的 `group_sequence`。例如 `3>4>3` 是交错，`3>4` 是两个参考组相接。这样可以把整组相接和个股在组间跳动区分开。

#### 统计连续竞价每个递增段的段首

如果先只想观察发送序列本身，可以使用：

```bash
python3 08_continuous_group_scan/13_auction_stock_id_groups.py day.csv \
  --session continuous --continuous-heads
```

这个模式不选择参照轮。它逐个连续竞价时刻按 `stock_id` 递增段扫描，并将 `300` 前缀单独作为一条序列。

输出目录为 `results/文件名/13_continuous_stock_id_heads/continuous/`：

- `continuous_round_head_counts.csv` 给出每个时刻的递增段总数、普通股票段数和 `300` 段数。
- `continuous_run_heads.csv` 每行一个递增段，给出时刻、段号、段首 ID、段大小和首尾到达位置。
- `head_frequency.csv` 统计每个 ID 作为段首出现的次数。
- `stock_non_head_events.csv` 记录股票出现但不是段首时的时刻、所在段的段首 ID 和段大小。
- `stock_head_summary.csv` 汇总每个股票出现次数、作为段首次数、作为非段首次数，以及替代段首的 ID 及次数。

如果只关心递增段数量最多的时刻，可以使用：

```bash
python3 08_continuous_group_scan/13_auction_stock_id_groups.py day.csv \
  --session continuous --continuous-max-runs
```

输出目录为 `results/文件名/13_continuous_stock_id_heads/continuous/maximum_runs/`：

- `continuous_round_run_counts.csv` 记录所有连续竞价时刻的总段数、普通股票段数和 `300` 段数。
- `maximum_run_times.csv` 列出达到最大段数的全部时刻。
- `maximum_run_heads.csv` 列出这些最大时刻中每个递增段的段首 ID、段大小和序列类型。

如果要统计所有递增段各自包含多少只股票，可以使用：

```bash
python3 08_continuous_group_scan/13_auction_stock_id_groups.py day.csv \
  --session continuous --continuous-run-sizes
```

输出目录为 `results/文件名/13_continuous_stock_id_heads/continuous/run_sizes/`：

- `continuous_run_sizes.csv` 逐段记录时刻、段首 ID、股票数量、到达位置和序列类型。
- `run_size_distribution.csv` 统计每种股票数量对应的段数，并分别给出普通股票段和 `300` 段的数量。

需要把 `300` 和其他股票放在同一条序列时，加上：

```bash
python3 08_continuous_group_scan/13_auction_stock_id_groups.py day.csv \
  --session continuous --continuous-run-sizes --no-separate-prefixes
```

此时只在股票代码发生回落时切段，`300` 前缀不会触发额外的序列切分。这个开关也适用于其他连续竞价分析模式。

#### 用每组第一只股票合并参考组

```bash
python3 08_continuous_group_scan/13_auction_stock_id_groups.py day.csv --merge-heads
```

沿用上次的参考时刻和股票前缀。以 `board_stream` 在集合竞价切出的组为起点，固定每组第一只到达的股票。连续竞价的每一轮先按板块拆成两条到达序列，再在代码回落处切段。两个组首股票只要有一轮出现在同一个递增段，就把它们的原组连起来。若 A 组与 B 组、B 组与 C 组分别在不同轮相连，三组也会归入同一个合并组。缺席的组首在当轮不提供合并证据。

终端显示合并前后的组数和最大组合规模，报告保存在 `head_merges/`。其中 `head_groups.csv` 给出每个原组的组首股票、在参考轮从 1 开始的到达名次、验证轮出场次数及合并后组号。`head_merge_events.csv` 记录实际触发合并的轮次和股票对，以及在所选时段共同出现、同段的轮数。`merged_stock_groups.csv` 给出每只参考股票合并前后的组号。

### `14_pattern_diagnostics.py`

这个脚本直接从连续竞价的原始发送序列寻找模式，适合检查某一对股票的混合时刻，也会使用文件中存在的 `cum_volume`、`cum_amount` 和 `last_price`。

```bash
python3 08_continuous_group_scan/14_pattern_diagnostics.py day.csv \
  --stocks 1 2 --session continuous --heatmap-stocks 60
```

默认把 `300` 开头的股票单独作为一条序列。需要把所有股票放在同一条序列时使用 `--no-separate-prefixes`。也可以传入多个需要单独处理的前缀，例如 `--separate-prefixes 300 301`。

结果保存在 `results/文件名/14_pattern_diagnostics/continuous/`。

- `target_pair_summary.csv` 直接给出目标股票对的共同出现次数、同段次数和同段比例。
- `target_pair_events.csv` 逐时刻记录两只股票是否出现、到达排名、`clock` 差值、是否同段以及同段内的完整股票序列。
- `pair_same_segment_rates.csv` 给出高频股票之间的共同出现次数和同段比例。
- `target_pair_time_bins.csv` 按一分钟统计目标股票对的同段比例。
- `target_pair_feature_summary.csv` 比较同段和分段时 `cum_volume`、`cum_amount`、`last_price` 的差异。`rank_gap` 是当轮横截面百分位排名差，适合跨股票比较。
- `same_segment_rate_heatmap.png` 用热力图显示高频股票之间的同段比例。
- `target_pair_timeline.png`、`target_pair_rank_scatter.png`、`target_pair_time_bins.png` 和 `target_pair_feature_boxplots.png` 用于定位局部时段、到达排名关系和特征差异。

先在 `target_pair_summary.csv` 中核对 1 和 2 的共同出现次数是否为 4732，以及同段次数是否为 54。再筛选 `target_pair_events.csv` 中 `both_present=True` 的行。`same_segment=True` 的行是两只股票被同一个递增段覆盖的时刻，`segment_members` 可以直接看到混合段的成员。若同段事件集中在少数分钟，优先检查 `target_pair_time_bins.csv` 和对应时间的原始序列。若 `target_pair_feature_summary.csv` 中同段和分段的 `rank_gap` 差异明显，说明成交量、成交额或价格状态可能与混合有关。热力图中成片的高值区域支持稳定的递增段结构，零散高值更接近偶发拼接。
- `target_pair_timeline.png`、`target_pair_rank_scatter.png`、`target_pair_time_bins.png` 和 `target_pair_feature_boxplots.png` 用于定位局部时段、到达排名关系和特征差异。

### `46_shanghai_market_structure_analysis.py`

用于分析上海市场数据的股票代码分布和推送时机。这个脚本不假设固定 3 秒刷新，并且把 `time` 与 `clock` 分开处理。`time` 用作行情事件时间，`clock` 用作文件中观察到的到达顺序和到达间隔。

```bash
python3 08_continuous_group_scan/46_shanghai_market_structure_analysis.py \
  shanghai_20190201.csv --session all --clock-units-per-second 1000000
```

脚本允许 `HH:MM:SS.fff` 和 `HH.MM.SS.fff` 两种时间写法。主要输出在 `results_shanghai_market_structure/文件名/46_shanghai_market_structure/时段/`：

- `run_summary.csv` 汇总股票数量、时间值数量、每个时间值的记录数量、事件时间间隔和 `clock` 间隔。
- `exact_time_group_summary.csv` 检查一个精确 `time` 值对应多少条记录，并统计该时间值内按 `clock` 到达的股票序列是否递增。
- `stock_id_distribution.csv` 按首位、前两位、前三位和每 1000 个代码统计股票分布。
- `stock_occurrence_summary.csv` 统计每只股票的出现次数和出现时间范围。
- `clock_gap_threshold_scan.csv` 用多个候选间隔阈值扫描可能的到达批次边界。
- `shanghai_structure_overview.png` 和 `event_time_vs_arrival_rank.png` 提供代码分布、时间值批量大小、事件时间间隔和到达秩的图形检查。

如果 `median_records_per_exact_time` 接近 1，说明 `time` 很可能是逐股票事件时间，不能直接把每个 `time` 当成一个 snapshot。如果一个 `time` 值通常对应很多股票，再结合 `clock_span` 和 `time_gap_seconds` 判断是否存在推送批次。`clock` 的单位需要根据原始文件确认，默认按微秒处理。

### `47_shanghai_3s_bucket_conversion.py`

把上海事件级数据按 3 秒时间桶转换成旧数据使用的 snapshot 形式。默认输入路径是 `./.data/3.csv`，默认只处理连续竞价时段。

```bash
python3 08_continuous_group_scan/47_shanghai_3s_bucket_conversion.py \
  ./.data/3.csv \
  --session continuous \
  --out results_shanghai_3s_bucket
```

时间桶采用向下取整。`09.30.08.050` 和 `09.30.08.150` 会进入 `09:30:06.000`，`09.30.09.xxx` 会进入 `09:30:09.000`。同一个 3 秒桶内同一股票重复出现时，默认保留最早的 `clock` 到达记录。需要保留桶内最后一次记录时使用 `--deduplicate last`。

主要输出位于 `results_shanghai_3s_bucket/3/47_shanghai_3s_bucket_conversion/continuous/`：

- `converted_3s.csv` 是可直接交给现有分组脚本的转换文件。原始列都会保留，只替换 `time` 为 3 秒桶标签。
- `bucket_summary.csv` 比较每个桶合并前后的记录数、股票数、原始事件时间跨度和去重数量。
- `bucket_order_summary.csv` 检查转换后每个桶的股票代码到达顺序。
- `run_summary.csv` 汇总合并规模和股票覆盖情况。
- `shanghai_3s_bucket_diagnostics.png` 展示每个桶的股票数、去重数量、事件时间跨度和代码顺序回落次数。

转换后可以先运行连续递增段扫描：

```bash
python3 08_continuous_group_scan/13_auction_stock_id_groups.py \
  results_shanghai_3s_bucket/3/47_shanghai_3s_bucket_conversion/continuous/converted_3s.csv \
  --session continuous --continuous-heads --no-separate-prefixes
```

如果已经确定了四个组头，再把同一个 `converted_3s.csv` 交给约束传播分组：

```bash
python3 08_continuous_group_scan/44_seeded_constraint_grouping.py \
  results_shanghai_3s_bucket/3/47_shanghai_3s_bucket_conversion/continuous/converted_3s.csv \
  --session continuous --heads HEAD1 HEAD2 HEAD3 HEAD4 \
  --out results_shanghai_3s_grouping
```

### `48_shanghai_grouping_pipeline.py`

一键执行上海市场的 3 秒转换、正序和逆序贪心分组、组头导出，以及按两套贪心组头进行约束传播分组。默认原始数据路径是 `../data/3.csv`。脚本会先调用脚本47的转换逻辑，再对转换后的数据建组，因此不会直接把毫秒级事件记录当成独立 snapshot。

```bash
python3 08_continuous_group_scan/48_shanghai_grouping_pipeline.py \
  ../data/3.csv \
  --session continuous \
  --out results_shanghai_grouping
```

主要输出位于 `results_shanghai_grouping/3/48_shanghai_grouping_pipeline/continuous/`：

- `conversion/converted_3s.csv` 是实际用于分组的 3 秒数据。
- `greedy_group_summary.csv` 和 `greedy_group_members.csv` 给出正序、逆序贪心分组。
- `greedy_group_heads.csv` 给出两种方向得到的候选组头。
- `seeded_ascending_stock_id/` 和 `seeded_descending_stock_id/` 分别保存固定对应组头后的约束传播结果。
- 每个 seeded 目录中的 `run_summary.csv` 会报告未分配股票数、组内顺序检查结果，以及是否写出 `final_groups.csv`。

默认不把“没有观测到冲突”当成可以任意放入某组的证据。若需要测试这一放宽条件，可以加 `--assign-no-overlap`，但应单独比较它和默认严格结果。

### `49_shanghai_time_clock_group_diagnostics.py`

当 3 秒归一化产生大量小组时，用这个脚本回到原始上海数据，分别检查原生 `time` 和 `clock` 到达间隔。默认输入路径是 `../data/3.csv`。

```bash
python3 08_continuous_group_scan/49_shanghai_time_clock_group_diagnostics.py \
  ../data/3.csv \
  --session continuous \
  --clock-units-per-second 1000000 \
  --out results_shanghai_time_clock_groups
```

脚本不会修改原始数据，也不会直接输出最终股票分组。它先输出 `native_time_group_summary.csv`，检查每个原生 `time` 值包含多少只股票，再扫描多个 `clock` gap 阈值。默认阈值为 `0.00001、0.00005、0.0001、0.0005、0.001、0.005、0.01、0.05、0.1、0.5、1` 秒。

主要输出位于 `results_shanghai_time_clock_groups/3/49_shanghai_time_clock_group_diagnostics/continuous/`：

- `run_summary.csv` 汇总原生 `time` 组大小和 `clock` gap 分布。
- `native_time_group_summary.csv` 逐个原生 `time` 统计记录数、股票数、组内 `clock` 范围和代码回落次数。
- `native_time_group_assignments.csv` 保存每条记录所属的原生 `time` 组及组内到达名次。
- `clock_gap_threshold_scan.csv` 比较每个 gap 阈值切出的段数、段大小、原生 `time` 数量和跨时间混合程度。
- `clock_segment_summary_<阈值>.csv` 和 `clock_segment_assignments_<阈值>.csv` 保存默认几个阈值的详细切段结果。
- `arrival_clock_gap_events.csv` 保存逐行到达 gap，便于重新选择阈值。
- `shanghai_time_clock_group_diagnostics.png` 绘制 gap 分布、原生 `time` 组大小和阈值扫描曲线。

这里的 `clock` gap 切段是到达记录流的诊断分组。先根据 `clock_gap_threshold_scan.csv` 找到段数和段大小稳定的阈值，再决定是否把这些段进一步抽象成股票组，避免把一个任意阈值直接当成最终分组答案。

### `50_reference_group_clock_analysis.py`

用 1.csv 已验证的固定分组作为标签，检查 2.csv 中这些组的 `clock` 到达模式。脚本不会在 2.csv 上重新贪心建组，适合判断四组是否仍然保持组内有序但在发送时发生交错。

```bash
python3 08_continuous_group_scan/50_reference_group_clock_analysis.py \
  ../data/1.csv ../data/2.csv \
  --groups path/to/1.csv/final_groups.csv \
  --session continuous \
  --clock-units-per-second 1000000 \
  --out results_reference_group_clock
```

省略 `--groups` 时，脚本会在常见的 `results_seeded_constraint_grouping`、`results_cross_day_final_groups`、`results_split_board_merge` 和 `results` 目录下自动寻找 1.csv 的 `final_groups*.csv` 或 `greedy_group_members.csv`。

主要输出位于 `results_reference_group_clock/1/clock_on_2/continuous/`：

- `reference_group_clock_summary.csv` 汇总每个固定组的首达、末达、组内持续时间、连续性和组内顺序。
- `reference_group_clock_by_round.csv` 逐原生 `time` 记录四组的到达信息、组首顺序和完整组标签序列。
- `reference_group_arrival_summary.csv` 保存每轮每组的首末 `clock` 和相对本轮首条记录的偏移。
- `reference_group_adjacent_clock_gaps.csv` 区分同组相邻记录和跨组相邻记录的 gap。
- `cross_group_clock_gap_summary.csv` 汇总每种组间转移的 gap 分布。
- `group_sequence_frequency.csv` 统计最常见的组间交错序列。
- `reference_group_clock_analysis.png` 绘制组首偏移、组持续时间、同组与跨组 gap，以及常见序列。

重点看 `internal_order_ok_rate` 和 `contiguous_rate`。前者高而后者低，表示四组内部仍有序，但发送时已经互相交错，不能把四组当成四段连续的发送流。

### `51_sze2_current_clock_pattern.py`

只分析 2.csv 自己的原生 `time`、`clock` 和当前分组结果，不读取 1.csv。默认输入路径是 `../data/2.csv`。

```bash
python3 08_continuous_group_scan/51_sze2_current_clock_pattern.py \
  ../data/2.csv \
  --session continuous \
  --clock-units-per-second 1000000 \
  --out results_sze2_clock_pattern
```

脚本会先做原生 `time` 分组和 `clock` gap 扫描。如果能在标准结果目录找到 2.csv 的 `greedy_group_members.csv`，还会进一步分析当前这些组的组内顺序、组首和组尾到达时间、组间交错比例。也可以显式指定当前分组结果目录：

```bash
python3 08_continuous_group_scan/51_sze2_current_clock_pattern.py \
  ../data/2.csv \
  --group-results results/2/30_pairwise_after_group_scan/continuous \
  --group-direction both
```

主要输出位于 `results_sze2_clock_pattern/2/51_sze2_current_clock_pattern/continuous/`：

- `native_time_group_summary.csv` 和 `native_time_group_assignments.csv` 检查原生 `time` 是否天然形成批次。
- `clock_gap_threshold_scan.csv` 比较不同 `clock` gap 阈值产生的段数、段大小和跨 `time` 混合程度。
- `current_group_overall_summary.csv` 汇总 2.csv 当前 greedy 分组的组内有序率和组间混合情况。
- `current_groups_<direction>/` 保存当前分组的逐轮到达时间、组间转移和成员到达画像。
- `shanghai_time_clock_group_diagnostics.png` 是原生时间与 gap 的图。当前组的详细图位于对应的 `current_groups_<direction>/` 目录。

这里的关键判断是，当前组的 `group_round_order_ok_rate` 高但 `between_group_pairs_with_mixing` 也高，说明组内顺序仍有信息，组之间却不是连续块。此时应继续研究 `clock` 的发送批次，而不是把 greedy 的组数直接当成市场真实组数。

### `52_shanghai_clock_batch_experiment.py`

直接对上海原始数据按 `clock` gap 切到达批次，并把批次转换成可重复验证的股票组。默认输入是 `../data/3.csv`，阈值单位是微秒。

```bash
python3 08_continuous_group_scan/52_shanghai_clock_batch_experiment.py \
  ../data/3.csv \
  --session continuous \
  --clock-units-per-second 1000000 \
  --out results_shanghai_clock_batches
```

默认会扫描 `1000、500、200、100、50、25、10、5、2、1、0` 微秒，并为 `500、200、100、50、25、10` 微秒生成批次时间线图。脚本同时保留两种结果：

- `clock_batch_summary.csv` 和 `clock_batch_memberships.csv` 是每个原生 `time` 内按 gap 切出的原始到达批次。
- `clock_union_find_stock_groups.csv` 是跨多个原生 `time` 重复出现同批证据后，由并查集形成的固定股票组。只有扫描过程没有冲突的阈值才会写出组成员。

主要图形包括：

- `clock_gap_distribution.png`，gap 的对数直方图和经验 CDF，并标出测试阈值。
- `clock_threshold_scan.png`，阈值与批次数、批次大小、最大批次和每个原生 `time` 的批次数关系。
- `clock_batches_<threshold>us.png`，指定阈值下的批次时间线和批次大小分布。

先看图中是否存在稳定的 gap 台阶，再看 `clock_union_find_threshold_summary.csv`。如果某个阈值同时产生较少的稳定批次、较大的非单例股票组，并且没有过早冲突，才值得继续把它作为分组候选。

### `53_test_current_group_merges.py`

检查 2.csv 当前四组结果中的组间是否还能合并。它只读取 2.csv 和 2.csv 的四组文件，不使用 1.csv。

```bash
python3 08_continuous_group_scan/53_test_current_group_merges.py \
  ../data/2.csv \
  --groups results/2/30_pairwise_after_group_scan/continuous \
  --direction ascending_stock_id \
  --session continuous \
  --out results_current_group_merges
```

对每一对组，脚本会把两组成员合并后放回每个原生 `time` 的到达序列，检查是否仍按 `stock_id` 递增。它同时统计两组是连续块还是互相交错。

主要输出位于 `results_current_group_merges/2/53_test_current_group_merges/continuous/`：

- `group_merge_pair_summary.csv` 逐组对给出合并后的顺序正确率、违反次数、交错比例和共同观察覆盖率。
- `group_merge_components.csv` 给出顺序兼容组组成的候选合并组件。
- `group_merge_events.csv` 保存具体的顺序违反或组间交错时刻。
- `group_merge_pair_heatmaps.png` 直接展示组对之间的可合并程度和交错程度。

默认要求一对组至少在一个原生 `time` 中共同出现。使用 `--allow-unobserved-components` 才会把完全没有共同观察的组对也放进候选组件。

判断一对组时优先看 `group_merge_pair_summary.csv` 的 `merge_decision`：

- `merge_supported_full_cross_pair_coverage` 表示合并后顺序没有冲突，而且所有跨组股票对都至少共同出现过一次。
- `merge_supported_partial_cross_pair_coverage` 表示已观察到的部分没有冲突，但仍有跨组股票对没有共同观察，结论需要保留。
- `cannot_merge_order_conflict` 表示至少一个共同出现的 snapshot 中，合并序列出现了股票 ID 逆序。
- `no_joint_evidence` 表示两个组没有共同出现，不能据此证明可以合并。

`stable_block_order=True` 是更强的条件，表示两组每轮都作为两个连续块出现。`merge_decision` 允许合并但 `stable_block_order=False` 时，说明合并后的整体顺序仍成立，但两个原组在到达流中会交错。

### `54_sze2_clock_gap_offsets.py`

直接分析 2.csv 每个原生 `time` 内的 `clock` 到达偏移，并按多个 gap 阈值切批次和做固定股票组扫描。

```bash
python3 08_continuous_group_scan/54_sze2_clock_gap_offsets.py \
  ../data/2.csv \
  --session continuous \
  --clock-units-per-second 1000000 \
  --print-offsets \
  --max-print-times 20 \
  --out results_sze2_clock_gap_offsets
```

其中 `time_stock_clock_offsets.csv` 逐条记录每只股票距离该 `time` 第一条到达记录的 `clock_offset_us`。终端打印格式是 `stock_id:offset_us`。完整 gap 和批次结果同时保存，主要图形在 `sze2_clock_gap_offsets.png`。

脚本现在按 CSV 分块读取，默认 `--chunk-size 250000`，不会把所有原始行和所有阈值的批次成员同时放入内存。批次汇总会直接追加写入 CSV，绘图统计只保留每个阈值最多 20,000 个批次的固定大小采样。如果机器内存较小，可以进一步减小：

```bash
python3 08_continuous_group_scan/54_sze2_clock_gap_offsets.py \
  ../data/2.csv --chunk-size 50000
```

批次成员明细默认只写前四个阈值对应的文件 `clock_gap_batch_memberships_<threshold>us.csv`。所有阈值的批次数和大小仍在 `clock_gap_batch_summary.csv` 中，固定股票组结果在 `clock_gap_union_find_stock_groups.csv` 中。

### `55_shanghai_within_group_order.py`

检查沪市两个固定组内，同一对股票是否有时 A 先到、有时 B 先到。脚本按原始 `time` 划分 3 秒窗口，在每个窗口内比较整数 `clock`。先后与代码大小无关。用单个交易日的原始文件，保留毫秒部分。

```bash
python3 08_continuous_group_scan/55_shanghai_within_group_order.py ../data/3.csv
```

分组可用 `--groups` 指定两列 `group_id,stock_id`。默认先找输入目录下的 `20190201/上海A股_连续竞价分组.csv`。缺少文件时，统计每只股票的整秒时间落在窗口起点后 1 秒或 2 秒的次数，取多数，09:30:03 计入第一组。只有股票和组号与 2019-02-01 的 655、791 只参考成员完全一致才使用推断结果。校验值来自按股票代码排序的 `stock_id,group_id` 文本，每行以 LF 结尾，无表头。

仅检查 [09:30, 11:30) 和 [13:00, 14:57)。某只股票在某窗口出现多次时，剔除该股票在该窗口的记录。两只股票都出现且时间不相等才能判断先后。缺席、并列和文件行号都不会产生顺序证据。

结果保存在 `results/shanghai_within_group_order/`。

- `clock_summary.csv` 中的 `tested_pairs` 统计至少两次能判断先后的股票对，`reversed_pairs` 统计两种方向都出现过的股票对。前者为零时显示 `insufficient_data`，无法判断稳定性。
- `clock_examples.csv` 为每组最多列出 5 对有换序的股票，给出两个方向各自的次数、一个窗口和对应的两只股票的原始值。

加 `--field time` 可单独检查行情时间，输出以 `time_` 开头，示例值为当日零点起的纳秒数。公开整秒行情的组内时间全部并列。即便 `clock` 有换序，能直接确认的也只是接收端看到的顺序变化。

### `56_shanghai_second_phase_groups.py`

检查 `3.csv` 是否存在按三秒周期内的秒位固定分组。默认以 `09:30:00` 为周期起点，把 `09:30:00.xxx`、`09:30:01.xxx`、`09:30:02.xxx` 分别放入 phase 0、1、2，后续周期按同样的秒位循环。毫秒部分保留在原始时间统计中，但不影响秒位归属。

```bash
python3 08_continuous_group_scan/56_shanghai_second_phase_groups.py \
  ../data/3.csv \
  --session continuous \
  --out results_shanghai_second_phase
```

脚本按块读取 CSV，并用临时 SQLite 表去重 `(cycle_id, phase, stock_id)`，因此不会保存所有原始行或所有股票对。默认只分析连续竞价。需要检查整天时加 `--session all`。

主要输出如下。

- `second_phase_summary.csv` 汇总每个秒位的记录数、股票数和周期数。
- `second_phase_cycle_summary.csv` 汇总每个三秒周期中各秒位的股票数，可直接看某个周期是否同时出现 0、1、2 三个秒位。
- `stock_second_phase_profile.csv` 统计每只股票在各秒位出现的记录数、周期数、主秒位、主秒位纯度和跨秒位冲突周期数。
- `second_phase_groups.csv` 保存有唯一主秒位的股票，只有 `group_id,stock_id` 两列，其中 `group_id = phase + 1`。
- `second_phase_groups_strict.csv` 只保存全天只出现在一个秒位的股票。
- `second_phase_conflicts.csv` 保存同一股票在同一个三秒周期内出现在多个秒位的情况。
- `second_phase_cycle_plot.png` 和 `second_phase_purity.png` 用于快速观察三个秒位的覆盖和股票归属纯度。

如果三组是稳定的，`stock_second_phase_profile.csv` 中应主要是 `fixed_phase`，三个 phase 的股票集合在不同周期中应保持稳定。`ambiguous_tie` 和 `second_phase_conflicts.csv` 是需要单独检查的异常情况。

### 57_shanghai_millisecond_slot_groups.py

检查每秒的三位毫秒值是否定义了稳定的股票组。例如 .720 和 .920 会被视为两个不同的毫秒槽位。脚本仍以三秒为周期统计，同一只股票在不同周期中的毫秒槽位是否保持不变。

~~~bash
python3 08_continuous_group_scan/57_shanghai_millisecond_slot_groups.py \
  ../data/3.csv \
  --session continuous \
  --out results_shanghai_millisecond_slots
~~~

默认使用 1 毫秒精度。需要把相邻毫秒合并时，可以使用 --millisecond-bucket-ms 10，参数值必须整除 1000。

主要输出如下。

- millisecond_slot_summary.csv 统计每个毫秒槽位的记录数、股票数和周期数。
- millisecond_cycle_summary.csv 统计每个三秒周期中各毫秒槽位的股票数。
- stock_millisecond_profile.csv 统计每只股票的主毫秒位、毫秒位纯度、出现过的毫秒位和切换周期数。
- millisecond_groups.csv 保存有唯一主毫秒位的股票。
- millisecond_groups_strict.csv 只保存全天只出现在一个毫秒位的股票。
- millisecond_conflicts.csv 保存同一股票在同一个三秒周期中出现在多个毫秒位的情况。
- millisecond_slot_coverage.png 展示毫秒槽位覆盖和股票毫秒位纯度。

fixed_millisecond 表示股票只观察到一个毫秒槽位。unique_dominant_millisecond 表示有一个出现次数最多的槽位，但股票也在其他槽位出现。判断毫秒分组是否成立时，应优先看 millisecond_purity 和 cross_slot_cycle_count。

### 58_shanghai_stock_prefix_arrival.py

按股票代码前缀检查到达时间规律。默认取前三位，因此会把 601xxx、602xxx、603xxx 分开。脚本同时统计原生 time 的三秒周期、秒位和毫秒位。存在 clock 列时，还会比较每个三秒周期和每个完全相同的原生 time 中，不同前缀的第一条到达记录顺序。

~~~bash
python3 08_continuous_group_scan/58_shanghai_stock_prefix_arrival.py   ../data/3.csv   --session continuous   --clock-units-per-second 1000000   --out results_shanghai_stock_prefix_arrival
~~~

主要输出如下。

- prefix_summary.csv 汇总每个前缀的股票数、记录数、周期数、毫秒位和三秒周期秒位分布。
- prefix_cycle_summary.csv 给出每个三秒周期中每个前缀的记录数、股票数、第一条和最后一条 clock，以及相对该周期第一条记录的偏移。
- prefix_time_slot_summary.csv 按前缀、秒位和毫秒位汇总原生 time。
- prefix_cycle_order_summary.csv 比较前缀对在三秒周期中的先后顺序。reversal_count 为 1 表示两个方向都出现过。
- prefix_native_time_order_summary.csv 比较完全相同的原生 time 中前缀的先后顺序。
- prefix_cycle_order_events.csv 和 prefix_native_time_order_events.csv 保存具体的顺序观测。
- stock_prefix_arrival_patterns.png 展示前缀和秒位、毫秒位的分布。

没有 clock 列时，脚本仍会输出 time 分布，顺序比较会跳过。默认使用连续竞价、三秒周期和 09:30:00 周期起点。

### 59_sze_bucket_size_validation.py

验证 SZE2 中股票编号 bucket 的宽度。默认同时比较 700 和 1000。每个原生 time 内按 clock 排序，检查每个数字区间是否只出现一个连续块，并比较候选边界上的 clock gap 与 bucket 内部 gap。

~~~bash
python3 08_continuous_group_scan/59_sze_bucket_size_validation.py   ../data/2.csv   --bucket-sizes 700 1000   --session continuous   --clock-units-per-second 1000000   --out results_sze_bucket_size_validation
~~~

bucket 采用左闭右开区间。默认 origin 为 0，因此宽度 700 对应 0-699、700-1399、1400-2099。需要改变起点时可以使用 --bucket-origin。

主要输出如下。

- bucket_size_comparison.csv 汇总每种宽度的连续块比例、交错比例和边界 gap。
- bucket_time_summary.csv 给出每个 time 的 bucket 序列，例如 0>700>1400。
- bucket_membership_summary.csv 统计每个 time 内每个 bucket 的记录数、首尾 rank 和连续段数量。
- bucket_boundary_events.csv 保存每个候选边界两侧的股票、clock 和 gap。
- bucket_sequence_summary.csv 统计最常见的 bucket 序列。
- sze_bucket_size_comparison.png 对比不同宽度的连续性和边界 gap。

重点看 full_block_order_rate、bucket_time_single_run_rate 和 boundary_to_interior_median_ratio。正确的 bucket 宽度通常会有较高的连续块比例，且边界 gap 明显大于 bucket 内部 gap。

### `60_sze_board_local_bucket_validation.py`

脚本 59 的原始编号 bucket 会跨过 `300000`。例如从 0 开始、宽度为 700 时，`[299600, 300300)` 同时包含两个编号区间。脚本 60 先把 `stock_id < 300000` 和 `stock_id >= 300000` 分开，再在每个板块内部按实际出现的股票代码排序并重新编号为 `local_rank = 0, 1, 2, ...`。只有 bucket 计算使用这个局部编号，报告中的 `stock_id` 始终是原始代码。

```bash
python3 08_continuous_group_scan/60_sze_board_local_bucket_validation.py \
  ../data/2.csv \
  --bucket-sizes 700 1000 \
  --session continuous \
  --clock-units-per-second 1000000 \
  --out results_sze_board_local_bucket_validation
```

重点看 `board_bucket_size_comparison.csv`。每个板块分别有 700 和 1000 的结果，不能把两个板块的局部 bucket 编号直接拼在一起。`board_local_bucket_mapping.csv` 用于把 `local_rank` 和 bucket 反查回原始 `stock_id`。如果 300 板观察到的股票数少于 700，重新编号后它自然只有一个 700 bucket，这个结果应保留，不需要人为补出第二个 bucket。

### `61_sze_300_order_validation.py`

验证 `2.csv` 每个原生 `time` 是否都满足全部非 300 记录先到，随后才有 300xxx 记录。这里直接按原始代码划分，`300000–300999` 属于 300xxx，`301000` 等其他代码归入非 300。无需重新编号或指定 bucket 大小。

```bash
python3 08_continuous_group_scan/61_sze_300_order_validation.py ../data/2.csv
```

默认检查单日文件的所有时刻，包括集合竞价。加 `--session continuous` 可单独检查连续竞价。脚本分块读取三列，保留同一股票在同一时刻的每条更新，允许同一时刻分散在不同块中。`clock` 默认单位为微秒，可通过 `--clock-units-per-second` 设置换算比例。

在每个双方都有记录的时刻计算 `gap_clock = min(clock_300) - max(clock_non300)`。按整数原值判断先后，`gap_us` 只用于展示。

- 正数表示严格分开，且非 300 先到。负数就是反例，已有 300xxx 到达时仍有非 300 记录未到。
- 零表示边界并列，无法靠 `clock` 确认先后。只出现一方的时刻单独计数。

默认输出在 `results/2/61_sze_300_order_validation/all/`，加 `--out` 可指定其他目录。

- 先看终端和 `summary.csv`。只有所有时刻都能比较并且间隔全为正才标记 `PASS`。任一负值就标记 `FAIL`。没有负值但有并列或单边时刻时为 `INCONCLUSIVE`，全程没有共同出现则为 `NO_COMPARABLE_TIMES`。
- `time_summary.csv` 给出每个时刻双方的记录数、首尾股票和原始 `clock`。`boundary_gap.png` 中红点为反例，橙点为并列，单边时刻留空。
- `violations.csv` 按间隔从小到大排列。对照 `first_300_stock_id` 和 `last_non300_stock_id` 即可复核。`interleaved` 表示两个方向的严格先后都出现过，`reversed` 表示整组 300xxx 先到，`reverse_tie` 表示反向的交界处并列，但已有 300xxx 严格早于部分非 300 记录。

该检查只能验证接收端记录的到达顺序。即使每天都观测到相同顺序，单靠 `clock` 也无法确认交易所内部的发送机制。

### `62_continuous_run_counts.py`

分别统计 `01.csv`、`02.csv` 连续竞价期间每个原生 `time` 的股票代码递增段数。在仓库根目录运行，省略两个路径时使用下方默认值。

```bash
python3 08_continuous_group_scan/62_continuous_run_counts.py ../data/01.csv ../data/02.csv
```

只取 [09:30, 11:30) 和 [13:00, 14:57)。每个时刻按整数 `clock` 升序排列，并列时保留 CSV 行序，同一股票只取最早一条。按数值比较原始 `stock_id`，每次回落开始新段。例如 `1, 5, 3, 6, 300002` 的主统计是 2 段。按脚本 16 的口径在 `300xxx` 与其他代码之间切换时也开新段，则为 3 段。

默认输出到 `results/62_continuous_run_counts/`，可用 `--out` 改目录。

- `01_by_time.csv` 和 `02_by_time.csv` 每个时刻各一行。`segment_count` 是脚本 15 的主统计，`segment_count_split300` 是脚本 16 的对照值。另附去重后股票数、去掉的重复行数、相同 `clock` 内发生的代码回落次数。
- `comparison_by_time.csv` 按两份文件的时刻并集对齐主统计，`delta_02_minus_01` 等于 02 段数减去 01 段数。只有一份文件出现的时刻，另一份的段数和差值留空。
- `segment_counts.png` 上下两图依次展示 01、02 的主统计，共用时间轴。

脚本逐份处理，默认每块读取 100,000 行，可通过 `--chunk-size` 调整。为合并跨块和乱序的记录，临时文件按每条连续竞价记录 16 字节保存 `clock` 和 `stock_id`，每份输入处理完成后自动释放。

### `63_continuous_run_lengths.py`

统计连续竞价每个原生 `time` 下每个递增段的股票只数，包含长度为 1 的段。脚本直接读取两份原始 CSV，与脚本 62 共用时段过滤、按 `clock` 排序、去重和切段逻辑。无需先运行 62。

```bash
python3 08_continuous_group_scan/63_continuous_run_lengths.py ../data/01.csv ../data/02.csv
```

可省略上面的默认路径。结果保存到 `results/63_continuous_run_lengths/`，支持 `--out` 和 `--chunk-size`。

- 先看 `01_by_time.csv` 和 `02_by_time.csv`。每行对应一个时刻，`segment_lengths` 按到达顺序列出各段长度，`segment_lengths_split300` 额外在 300xxx 与其他股票之间切换时断段。例如上一节的 `1, 5, 3, 6, 300002` 分别得到 `2|3` 和 `2|2|1`。两列各自求和都等于 `stock_count`。
- `01_segments.csv` 和 `02_segments.csv` 每段一行。`segment_id` 在每个时刻从 1 开始，`segment_length` 是该段包含的股票数。还可查看首尾股票代码、到达排名和原始 `clock`。排名从 1 开始，包含首尾。带 `_segments_split300.csv` 后缀的两份明细对应额外切分的口径。
- `length_distribution.csv` 分文件、分口径给出各长度的段数和占比。`at_least_fraction` 表示长度至少达到该值的段占全部段的比例。分母为该文件该口径下所有连续竞价时刻的总段数。`length_distribution.png` 的上图只按代码回落切段，下图额外在 300xxx 边界切段。

### `64_sze_segment_group_alternation.py`

把已有的 `final_groups.csv` 放回每个连续竞价时刻的到达序列，检查每个递增段属于哪些组、这些组如何交替。原始 CSV 提供 `time,clock,stock_id`，分组文件提供整数列 `group_id,stock_id`。两份数据分别运行，各用自己对应的分组文件。下方以脚本 44 的默认输出路径为例。

```bash
python3 08_continuous_group_scan/64_sze_segment_group_alternation.py ../data/1.csv \
  --groups results_seeded_constraint_grouping/1/44_seeded_constraint_grouping/continuous/final_groups.csv
python3 08_continuous_group_scan/64_sze_segment_group_alternation.py ../data/2.csv \
  --groups results_seeded_constraint_grouping/2/44_seeded_constraint_grouping/continuous/final_groups.csv
```

默认沿用脚本 62 的时段、首条去重和按代码回落切段的规则。加 `--split-300` 可在 300xxx 与其他代码切换时也切段。输出在 `results/64_sze_segment_group_alternation/<输入文件名去掉扩展名>/id_only/` 或 `split300/` 下。可指定 `--out` 和 `--chunk-size`。同一股票被分到多个组会报错，未分组的股票保留在原位置并列入 `unmapped.csv`。

#### 看递增段对应哪个组

- `alternation.png` 每 20 分钟窗口取第一个时刻，颜色表示组别，黑线表示递增段边界。两条黑线之间有多种颜色就表示一个段跨了多组。
- `segments.csv` 每段一行。只有所有股票都映射到同一组才标 `pure` 并填写 `group_id`。跨组标 `mixed`，缺标签标 `unmapped`。`group_blocks` 中 `1x6+2x6` 表示先有组 1 的 6 只，随后是组 2 的 6 只。
- `by_time.csv` 的 `segment_sequence` 按到达顺序直接列出组号，问号表示缺失。比如三个递增段依次为组 1、组 2 接组 3、组 1，就显示 `1>2>3>1`。同一段内连续同组只写一次，跨段重复的组号照写。混合段展开后，显示的组号数可能多于 `segment_count`。具体段界及长度可查 `segments.csv`。另一列 `group_blocks` 直接把相邻同组股票压成连续块，不受递增段边界限制。

#### 看交替有多稳定

- `summary.csv` 按全天、上午、下午汇总。`pure_rate` 为纯段占全部段的比例。`aba_rate` 在相邻三个纯段中，前两组不同且两次交界的 clock 都严格增加时，统计第三组回到第一组的比例。分母是 `tested_triples`，为 0 时不能判断。`block_aba_rate` 在连续同组块上做同样检查。每个时刻单独计算，混合或未映射的段不能被跳过来连接两侧。
- `by_time.csv` 的 `cycle` 和 `block_cycle` 要求本轮出现的各组按相同排列重复至少两圈，允许末尾不满一圈。两组交替标 `alternating_pair`，三组以上标 `cycle`。样本不够标 `too_short`，满足长度却不循环标 `irregular`，含不确定标签或交界处并列标 `unresolved`。例如四组顺次轮转时 ABA 比例可以为零。
- `transitions.csv` 按上午、下午给出每组之后出现各组的次数和条件比例。`segment` 统计相邻纯段，`block` 统计连续同组块。并列交界不提供转移证据。`before_300_` 和 `from_300_` 分开检查首次出现 300xxx 之前和从该处起的两段序列。跨越分界的递增段不计入分阶段的纯段检验。若非 300 与第一条 300xxx 并列或没有 300xxx，分阶段结果留空。`non300_before_share` 是首条 300xxx 严格之前已到达的非 300 股票占该时刻全部非 300 股票的比例。

#### 检查长度 12 的来源

- `length12_patterns.csv` 统计长度恰为 12 的段有哪些组别组合。`block_lengths.csv` 汇总每组连续出现多少只。对照两者可区分单组 12 只与两组各 6 只等情况。
- `rank_mod12.csv` 和 `boundary_profile.png` 每个时刻从第 1 条重新编号，对照第 1 至 12 个位置之后的代码回落、组别切换和较大间隔发生率。较大间隔取该时刻内至少达到第 90 百分位且超过中位数的相邻 clock 差。这里按实际文件顺序保留并列，图下方的转移矩阵排除并列交界。
- `members_12.csv` 取上午原样出现至少 20 次的长度 12 递增段（`--min-am` 可改）。下午只在这 12 只都出现时计入 `pm_joint`。`pm_together` 要求它们占据连续位置，`pm_clear_together` 还要求两侧与外部股票没有 clock 并列，`pm_exact` 要求原样构成一个完整递增段。

若组内一直按代码递增，两个相邻纯递增段在代码回落处自然会换组。仅凭换组率高无法确认分组正确。没有固定交替也只能否定该轮转假设，仍需结合成分复现和 clock 验证。

### `65_sze_segment_cycle_check.py`

逐行检查脚本 64 的 `by_time.csv` 中的 `segment_sequence`。每个 `time` 独立判断，起点可以不同。只需要已有的结果文件，无需重跑 64。

```bash
python3 08_continuous_group_scan/65_sze_segment_cycle_check.py \
  results/64_sze_segment_group_alternation/2/id_only/by_time.csv
```

上面是默认输入。检查 `1.csv` 时把路径里的 `/2/` 换成 `/1/`。也可以传入包含 `by_time.csv` 的目录。

默认检验 `1 → 4 → 3 → 2 → 1`，假设每圈都能看到 1 和 2，允许 4、3 各自缺席。因此两个相邻的 1 之间只能是 `2`、`4 2`、`3 2` 或 `4 3 2`。脚本逐对检查相邻组，首尾可以只看到半圈，不推断首项之前或末项之后的缺失。

- `1 4 3 2 1 4 3 2` 和 `4 3 2 1 4 3 2 1` 都是 `exact`，只改变了起点。
- `1 2 1 2 1 2 1 4 3 2 1 3` 是 `with_missing`。前三次 `1 → 2` 各跳过 4、3，最后一次 `1 → 3` 跳过 4。合计跳过 7 个组位，分别为 `4x4|3x3`。这里统计的是组出现的次数，无法从组号推断缺了多少只股票。
- `1 4 3 2 1 3 4 2` 是 `conflict`。首次冲突出现在第 7 个组号，`3 → 4` 需要跳过必须出现的 2 和 1。

用 `--cycle 1 4 3 2` 指定参考顺序，`--allow-missing 4 3` 指定允许缺席的组。在输入路径后面只加 `--allow-missing`，不跟组号，就要求严格轮转。至少保留一个必到组，否则任意序列都能通过跳过组位来解释。

#### 如何判断同一顺序能否解释全天

默认输出到输入文件旁的 `cycle_check/`，可用 `--out` 改目录。四组共有六种不同的循环顺序，改变起点算同一种。

- 先看 `cycle_summary.csv`。每种顺序一行，`is_reference=True` 是指定的参考顺序。`tested > 0` 且 `conflict=0` 表示这个顺序能解释所有可检验时刻。核对 `tested` 和 `total_times` 以确认覆盖范围。终端也会列出所有满足条件的顺序。
- 再看 `cycle_by_time.csv`。每个时刻的 `status` 对应参考顺序。`compatible_count` 表示能解释这一行的顺序数，0 表示六种都冲突，1 表示只剩一种，多于 1 表示无法唯一判断。例如只有 `1 2 1 2` 时六种都能解释。`compatible_cycles` 列出具体顺序。若 `repeat_observed=False`，还没看到任何组再次出现。
- `violations.csv` 列出参考顺序的每一处冲突。`to_position` 从 1 起算，指向展开后的目标组号，`required_but_missing` 列出被跳过的必到组。可用 `cycle_by_time.csv` 的 `first_conflict_at` 快速定位第一处。

含 `?` 或未指定组号的时刻标为 `unresolved`，少于两个有效组号的短序列标为 `too_short`，两者都不计入 `tested`。脚本按显示顺序检查，兼容旧版混合段写法 `[1x6+2x6]`。若 `tied_boundaries` 或 `block_tied_boundaries` 非零，需核对并列的 `clock`。通过检查只说明观测序列与该假设相容，不能单凭它确认真实发送机制。

### `66_sze_block_schedule.py`

用脚本 64 的现有结果核对旧标签，不推断真实组数。若要直接从原始股票序列找规律，可以跳到脚本 67。

```bash
python3 08_continuous_group_scan/66_sze_block_schedule.py \
  results/64_sze_segment_group_alternation/2/id_only/by_time.csv
```

可以省略默认路径。脚本逐行读 `group_blocks`。一个块是同一标签连续到达的全部股票，块长和按代码回落切出的递增段长度可能不同。输出在输入文件旁的 `block_schedule/`，含简报 `diagnosis.txt`、汇总 `summary.csv` 和逐时刻的 `checks_by_time.csv`。

- 每个 `time` 内分别确定每个组的最后一块。`nonfinal_share_of_13` 是长度 13 的块中，同组稍后再次出现的比例。去掉各组最后一块后，`multiple12_rate` 统计长度为 12 的整数倍的比例，`size12_or_13_rate` 统计恰为 12 或 13 的比例。
- 用不同的字母表示不同标签。`aba_rate` 是 A→B 后回到 A 的比例。`abc_to_d` 是连续三个不同标签后出现第四个不同标签的比例。`abcd_to_a` 是连续四个不同标签后回到第一个的比例。只在同一时刻还有下一块时计入分母。若有四个标签且每一步在其余三个标签中独立等概率选择，三项基准均为 1/3。
- `file_order` 按显示顺序统计，`no_ties` 只取整行没有并列块边界的时刻。含未映射股票的整行跳过。脚本 64 逐个排除含并列交界或未知标签的窗口，因此分母可能不同。
- 若同目录有 `members_12.csv`，简报还会统计下午共同出现至少 20 次的候选集合（可调 `--min-joint`）。`exact<50%` 和 `exact>=90%` 按集合计数，`pooled` 是汇总所有入选集合的次数后再除以共同出现总次数。候选集合沿用脚本 64 早盘筛选条件。

### `67_sze_run_neighbors.py`

只读单日原始 `time,clock,stock_id`，无需任何旧组号。按脚本 62 的连续竞价时段、首条去重和排序规则处理，递增段只在股票代码回落处切开。

```bash
python3 08_continuous_group_scan/67_sze_run_neighbors.py ../data/2.csv
```

默认每块读 50,000 行，可调 `--chunk-size`。沿用 62 的临时文件合并跨块的同一时刻记录。输出到 `results/67_sze_run_neighbors/2/`，可用 `--out` 改目录。先看不含股票代码的 `diagnosis.txt` 和 `clock_positions.png`。

#### 组数下限需要什么假设

如果每组内部必须按股票代码递增到达，任意一串时钟严格递增而代码严格递减的股票都必须分属不同组。序列允许中间夹着别的股票。每个时刻求最长这样的序列，长度记为 `min_increasing_chains`，全天最大值给出固定分组需要的组数下限。`order_bound_by_time.csv` 保存时刻、股票代码和对应的原始时钟，时钟相同的两条记录不会同时作为证据。

若只要求组内相对顺序恒定而允许任意代码顺序，或到达顺序不能代表组内发送顺序，这个下限不适用。单个时刻的下限也无法确定全天的唯一分组。

#### 12 和 13 的边界在哪里

`clock_positions.png` 按递增段起点对齐，分别展示上午和下午长度 12、13、24、25、26 的段。位置 0 是段前间隔，位置 i 是第 i 只股票后的间隔。每个时刻独立定义大间隔，要求不低于该时刻全部相邻间隔的第 90 百分位且严格高于中位数。图中数字是大间隔出现的百分比。首尾缺少邻居时留空，不跨时刻计算。`clock_positions.csv` 另存各位置样本数和时钟变化比例。

重点比较长度 13 的第 1、12、13 位和中间各位，再看长度 24 至 26 的第 12、13 位是否复现峰值。稳定的段内峰值能提示段内还有边界。单凭代码回落或大间隔无法确定网络包边界。

#### 用上午的相邻关系预测下午

1. 只在上午长度 12、13 的递增段内部统计相邻的 A→B。默认至少出现 20 次，且 A 的段内后继中 B 占至少 80%，B 的段内前驱中 A 也占至少 80%。`--min-am` 和 `--min-share` 可改，后者需大于 0.5 且不超过 1。这些是候选筛选参数。通过的关系可拼成不分叉的递增链，未连接的股票保留为未分配。
2. 冻结上午的链。下午只要 A、B 共同出现就统计，涵盖所有段长。`neighbor_pairs.csv` 的 `pm_next_rate` 为 B 紧接 A 的次数除以 `pm_joint`。并列按原文件顺序计入相邻次数，另列 `pm_tied`。只有 B 的时钟严格早于 A 才计入 `pm_reverse`。
3. `candidate_chains.csv` 每条候选链一行，下午至少有两个成员出现就检查所有在场成员是否有严格时钟逆序，即使中间成员缺席也检查。`pm_tested_times=0` 表示没有下午证据。链长超过 13 表示不同段中的相邻关系能接起来，仍需结合下午的相邻率和逆序次数判断稳定性。链条数量不能直接当成真实组数。

### `68_sze_neighbor_interruptions.py`

对脚本 67 上午选出的候选相邻股票 A、B，检查下午两只股票中间插入了多少只股票，以及插入区间两侧和内部是否有明显的时钟间隔。无需旧分组标签。

```bash
python3 08_continuous_group_scan/68_sze_neighbor_interruptions.py ../data/2.csv
```

默认读取 `results/67_sze_run_neighbors/2/neighbor_pairs.csv`。若脚本 67 用了自定义目录，使用 `--pairs 路径/neighbor_pairs.csv`。脚本沿用 67 的时段、去重和排序口径，按股票对核对 `pm_joint`、`pm_next`、`pm_tied`、`pm_reverse`，若与原文件不符会报错。支持 `--chunk-size` 和 `--out`。

在同一时刻 A 严格早于 B 时，计算 `k = rank(B) - rank(A) - 1`。k 为 0 表示直接相邻，正数表示有插入。每个股票对在每个时刻最多贡献一次，多个股票对可能对应同一批到达记录。并列和逆序另外统计。默认输出到 `results/68_sze_neighbor_interruptions/2/`。

- `diagnosis.txt` 和 `inserted_counts.png` 按有插入的观测数计算 k 的分布。若插入了 1 到 3 个完整的 12 或 13 只股票的批次，k 应分别落在 12–13、24–26、36–39。图显示 1–60，分母保留所有正数。简报另列 A、B 两个时钟在该时刻各自唯一时的分布，便于排查并列影响。
- `Large gap` 对比直接相邻时的间隔与分开时紧接 A、紧邻 B 之前的间隔。大间隔沿用脚本 67 的时刻内阈值。k 等于 24、25、26 时另看插入区间内第 12、13 只之后的间隔。这次从 A 的下一只股票开始数，无需中间的股票代码递增。
- `by_inserted_count.csv` 中 `share` 是该 k 占全部插入观测的比例，后续各列为次数，除以同行 `n` 得到条件比例。`both_id_cuts` 表示 A 在递增段末尾且 B 在递增段开头，`both_12_or_13` 进一步要求 A、B 所在两段长度都为 12 或 13。若某位置超出插入区间内部，对应的间隔统计留空。
- `by_pair.csv` 给出每对股票的直接相邻、出现插入以及命中上述三个范围的次数。先检查现象能否跨股票对复现，再结合时钟间隔判断分批假设。这些统计无法单独确定发送队列数量或每条记录的网络包归属。

#### 统计插入 4 到 6 批的候选区间

从仓库根目录运行下面一行，读取脚本 68 已生成的 `by_inserted_count.csv`。也可以把自定义 CSV 路径作为第一个参数。

```bash
sh 08_continuous_group_scan/68_sze_insertion_ranges.sh
```

也可直接复制完整命令。

```bash
awk -F, 'NR>1 {
    n+=$3
    for(i=1;i<=6;i++)
        if($1>=12*i && $1<=13*i){
            a[i]+=$3
            hit+=$3
        }
    if($1>78) tailn+=$3
}
END {
    if(n){
        for(i=4;i<=6;i++)
            printf "%d-%d %.2f%%\n",12*i,13*i,100*a[i]/n
        printf "off-band <=78 %.2f%%, >78 %.2f%%\n",100*(n-hit-tailn)/n,100*tailn/n
    }
}' results/68_sze_neighbor_interruptions/2/by_inserted_count.csv
```

三行分别给出 48–52、60–65、72–78 的占比。最后一行的 `off-band <=78` 指 k 不超过 78 且不在上述 1 到 6 批的任一区间内，`>78` 单列。分母是所有插入次数。

### `69_sze_same_run_groups.py`

检验“只要曾经在同一个递增段里出现过，就属于同一固定组”。直接读单日原始 CSV 的 `time,clock,stock_id`，无需旧标签或预设组数。请同步更新脚本 62，脚本 69 使用其中新增的 `snapshot_reader` 回放全日数据。

```bash
python3 08_continuous_group_scan/69_sze_same_run_groups.py ../data/2.csv
```

默认输出在 `results/69_sze_same_run_groups/2/all_lengths/`。先看终端或 `diagnosis.txt`。默认分别建两套独立的分组，`all` 包括文件内全部时刻，`continuous` 只取 [09:30, 11:30) 和 [13:00, 14:57)。两套都用各自的全部时刻建组。加 `--session all` 或 `--session continuous` 可只跑一套。

#### 建组规则

每个原生时刻按 `clock` 排序，并列时保留文件顺序，同一股票只留最早记录。遇到股票代码回落就开新段。所有长度的段都参与，同段一次就合并，保留传递性。例如第一次观察到 A、B 同段，后来 B、C 同段，最终 A、B、C 都在同组。没有同段证据的股票单独成组。即使发现冲突，也保留所有按规则必须发生的合并，避免结果依赖处理顺序。

分块读一次原始文件，临时文件按每条入选记录 16 字节保存 `clock` 和 `stock_id`。先建组，再从同一临时文件回放各时刻，能发现晚些时候的合并与早先的记录冲突。支持 `--chunk-size 50000` 和 `--out 目录`。

#### 如何看冲突

- `groups` 含单股组，`singletons` 是单股组数，`largest` 是最大组股票数。`bridges` 记录两边在此前时刻都已经有成员的合并次数。一次桥接可以把两个大组合在一起，本身还不足以证明顺序冲突。
- `order_conflict_times` 统计同组内有较大代码严格早于较小代码的时刻数。若假设组内始终按代码递增，出现一次就是反例。并列时钟内部由文件顺序产生的代码回落另计入 `tied_drop_times`。
- `multi_run_times` 统计同一组在一个时刻出现在多个段里的时刻数。若一组可以分批到达，跨段可以合法。若要求同一组在每个时刻只能出现于一个段，跨段就是反例。
- `tested_times` 是至少有一组出现两只以上股票的时刻数。`never_joint/pairs` 是从未共同出现的组内股票对数和所有组内股票对数。没有逆序只能说明所观察到的顺序与候选分组相容，不能证明它唯一或等同于实际发送分组。

`summary.csv` 对比两个时段口径。每个口径的子目录中，`candidate_groups.csv` 按 `final_groups.csv` 的两列格式保存全部候选分组，`group_summary.csv` 给出各组的检查结果。可将候选文件的完整路径传给脚本 64 的 `--groups`。

`by_time.csv` 的 `groups_so_far` 是截至该时刻已出现股票的组数，最后几列按最终分组回放。`merges.csv` 记录实际发生合并的相邻股票、两边原大小和段长。`first_examples.csv` 给出每类问题在最终分组中最早出现的记录，`connected_at` 是这两只股票首次被连起来的时刻。`evidence_path.csv` 列出把它们连起来的每一步同段证据。

若想检验长段是否把不同批次连在了一起，可单独运行以下对照。只用长度 12、13 的段建立连接，回放仍检查全部段，默认另存到 `lengths_12_13/`。

```bash
python3 08_continuous_group_scan/69_sze_same_run_groups.py ../data/2.csv --lengths 12 13
```

### `70_sze_clock_gap_distribution.py`

从原始 `2.csv` 统计相邻股票的到达间隔。只读 `time,clock,stock_id`，无需分组文件，也不按递增段切分。请同步更新脚本 62。

```bash
python3 08_continuous_group_scan/70_sze_clock_gap_distribution.py ../data/2.csv
```

默认取连续竞价 [09:30, 11:30) 和 [13:00, 14:57)。每个原生 `time` 内按 `clock` 升序排列，并列时保留文件顺序。同一股票只取首次到达。对相邻两只股票的整数 `clock` 做差后再转成微秒。不同股票的时钟相同就计作零间隔。每个时刻有 n 只股票就贡献 n−1 个间隔，首只股票没有前驱，不跨时刻相减。全部间隔等权，分位数取最近秩。

先看 `results/70_sze_clock_gap_distribution/2/continuous/gap_distribution.png`。

- 上图展示短间隔，零间隔单列为橙色。默认画到正间隔 P99。若至少 90% 的正间隔落在前 55 个时钟刻度内，上限最多取 55 个刻度，以保留每个刻度的峰。最多显示 55 根正间隔柱，合并时横轴标区间上限。图上注明所覆盖的全部间隔比例。
- 左下图按每个实际出现的正间隔画一个点，包含长尾。上图和左下图的分母都含零间隔。
- 右下图按时段画出间隔大于等于横轴值的比例，分母为该时段的全部间隔。若两处峰之间有低谷，可看上午和下午的曲线是否都在附近变平，再考虑用该范围试切批次。到达间隔本身不能确定发送分组。

同目录的 `diagnosis.txt` 含零间隔占比、分位数和最常见的十种间隔。`gap_counts.csv` 逐个列出原始差值、微秒数、次数、占比、累计比例 `cdf`（≤）、`at_least_share`（≥）和分时段计数。`by_time.csv` 给出各时刻的统计。加 `--write-pairs` 可另存每对股票及两个原始时钟到 `adjacent_gaps.csv`，该文件可能很大。

默认按每秒 1,000,000 个时钟刻度换算。若原始 `clock` 单位为纳秒，加 `--clock-units-per-second 1000000000`。默认每块读取 50,000 行，使用脚本 62 的临时文件合并跨块记录。可通过 `--chunk-size` 调整读取量。

用 `--zoom-us 20` 单独放大上图的 0 到 20 微秒区间，统计和下方两图仍保留全部间隔。用 `--session all` 包含集合竞价等其余时刻，也可选 `am` 或 `pm`。

```bash
python3 08_continuous_group_scan/70_sze_clock_gap_distribution.py ../data/2.csv --zoom-us 20 --out results/70_zoom20
python3 08_continuous_group_scan/70_sze_clock_gap_distribution.py ../data/2.csv --session all
```

### `71_sze_global_conflict_graph.py`

当一组股票在每个时刻都必须按股票编号递增到达时，同一组内的两只股票不应出现严格逆序。脚本把全时段观测到的每个逆序对记录为“不能同组”的边，再对这张冲突图做 DSATUR 贪心染色。它不读取旧的 `final_groups.csv`，因此可以检验旧的四组标签错了，还是固定四组这个假设本身不够。

```bash
python3 08_continuous_group_scan/71_sze_global_conflict_graph.py ../data/2.csv
```

`diagnosis.txt` 中的 `Minimum increasing lanes` 是每个时刻按股票编号递增拆分所需的最少链数。若某个时刻大于 4，固定四组在这个递增假设下已经被严格否定。`DSATUR greedy colors` 是冲突图找到的一组可行染色所用颜色数。它不超过 4 时，观测到的逆序约束仍允许四组。它大于 4 时说明四组受到明显压力，但贪心染色本身不能给出不可四染色的严格证明。

这里把相同 `clock` 的记录视为并列，不用文件行顺序制造逆序约束。`by_time.csv` 保存每个时刻的最少递增链数和逆序对数量。`stock_conflict_graph.csv` 保存每只股票的冲突度和候选颜色，`candidate_groups.csv` 是可以继续交给脚本 64 回放的候选组。加 `--write-edges` 才会导出完整的 `conflict_edges.csv`，因为它可能很大。

如果输出的贪心颜色数不超过 4，下一步应使用 `candidate_groups.csv` 回跑脚本 64，并检查 `order_conflict`、`multi_run` 和四组块序列。如果仍然有大量冲突，问题在于股票编号递增并不是固定组内规则，或者组成员会变化。如果贪心颜色数明显大于 4，则应停止继续微调四组的标签，转去分析 12/13 长度的发送块和块之间的调度关系。

### `72_sze_id_boundary.py`

默认检查 `both_700_701`。在 `2.csv` 每个原生 `time` 内，**等 700 和 701 都出现后，才检查是否还有代码小于 700 的记录**。两只股票谁先到都可以。触发时钟取两只股票各自首次到达时钟的较大值，后续重复出现 700 或 701 不会重置触发点。触发后小号股票的重复更新也算违规。

```bash
python3 08_continuous_group_scan/72_sze_id_boundary.py ../data/2.csv
```

先看终端的 `all both_700_701` 和 `continuous both_700_701`。前者覆盖单日文件全部时刻，后者只覆盖 [09:30, 11:30) 和 [13:00, 14:57)。两个口径都在同一个 `time` 内按整数 `clock` 判断先后。

- `701 → 699 → 700` 和 `700 → 699 → 701` 都通过。
- `701 → 699 → 700 → 698 → 701 → 697` 违规，晚到列表为 `698|697`。
- 缺少 700 或 701 就记入 `no_trigger`。两只都有但没有小于 700 的股票时记入 `no_low`。

`strict_pass` 的分母是触发记录和代码小于 700 的记录都存在的时刻数。`violations` 是触发后仍收到小号记录的时刻数，有一次就能否定对应的严格顺序。`first_only_violations` 只统计小号股票首次到达也晚于触发的时刻，便于识别重复更新的影响。`no_trigger`、`no_low` 不计入分母。边界并列记为 `ties`，不算严格通过。`PASS_ON_TESTED` 只说明所有可比较时刻都通过，不能用来推断其他边界或固定组数。

默认结果在 `results/72_sze_id_boundary/2/700/`。

- `diagnosis.txt` 和 `summary.csv` 给出结论和计数。若有反例，简报还列出各项检查的首个反例。
- `by_time.csv` 每个时刻每项检查一行。`first_cutoff_clock` 和 `first_next_clock` 分别为 700 和 701 的首次到达时钟，缺席则留空。`both_700_701` 的 `trigger_clock` 为两者中较晚的值。`gap_clock` 等于触发时钟减去最后一条小号记录的时钟，负值为反例。名次从 1 开始，包含重复记录。
- `violations.csv` 只保留反例，并按到达顺序附上 `late_stock_ids`。

脚本沿用 62 的分块读取，可调 `--chunk-size` 和 `--out`。加 `--cutoff 1400` 可检查 1400 和 1401 都到达后是否还有代码小于 1400 的记录，默认写到 `results/72_sze_id_boundary/2/1400/`。加 `--include-range` 可额外从首条代码 ≥ 701 的记录开始检查（`ge_701`），该对照项无需两只股票都出现，结果按 `check` 分开列出。

### `73_shanghai_snapshot_trigger.py`

用原始单日 `3.csv` 检查沪市快照的 3 秒发送节奏，比较 30 秒和 60 秒兜底假设。直接在仓库根目录运行，保留原始时间精度。不要先用脚本 47 转换，转换会舍去桶内时间和重复记录。

```bash
python3 08_continuous_group_scan/73_shanghai_snapshot_trigger.py ../data/3.csv
```

只需 `stock_id,time`。接受 `09:30:08.050` 和 `09.30.08.050`。逐股按行情 `time` 排序，分别检查 [09:30, 11:30) 和 [13:00, 14:57)，午休不计入间隔。`clock` 表示到达时间，不参与触发判定。默认比较已有的 `cum_volume,cum_amount,last_price` 和买卖五档价格及数量（`bid1p,bid1q,…,ask5q`）。可用 `--state-cols cum_volume last_price bid1q ask1q` 指定数值列。脚本按块读取，临时磁盘开销约为每行 8 ×（状态列数 + 1）字节，程序结束后释放。

默认输出在 `results/73_shanghai_snapshot_trigger/3/continuous/`。先看终端或 `diagnosis.txt`，再看 `timing.png`。

- **3 秒节奏**。看相邻不同时间的间隔中，3 秒正整数倍的占比，以及同一股票在同一个 3 秒窗口发多条的窗口数。后者用原始条数，包含同一时刻的重复行。间隔为 6 秒或 9 秒仍可能符合按更新触发。无逐笔数据时，字段相同只能说明两端观测值相同，看不到中间变化后又恢复的情况。
- **每只股票从上次发送重新计时**。对 30 秒和 60 秒分别看 `near / (near + over)`。默认容差 200 毫秒，30 秒的分母是间隔至少 29.8 秒的样本，分子是其中不超过 30.2 秒的样本。`over_30s` 是超过 30.2 秒的次数。可加 `--tolerance-ms 0` 做严格检查。若到达门槛的样本很少，不能据此确认兜底。大量超时与严格上限矛盾，需排查停牌和数据缺失。
- **固定时刻统一刷新**。看 `phase_60s.csv` 每分钟各 3 秒窗口的股票覆盖率及单条且字段不变的次数。如果相隔 30 秒的两个位置都反复接近全覆盖，支持固定 30 秒刷新。只统计每股每半日首末出现窗口之间的完整窗口。图上方只展示前 66 秒，完整精度和长尾见 `gap_distribution.csv`。
- `summary.csv` 汇总全天连续竞价、上午、下午，`by_stock.csv` 按股票和半日拆开。`exceptions.csv` 列出所有超过 30 秒加容差的间隔及重复时间。重复时间涉及的相邻比较记为 `unknown`。缺少状态列、或有缺值且无可确认变化时也记为 `unknown`。

若有同一天、同股票池、时钟一致且完整的独立更新流水，每条更新一行，至少有 `stock_id,time`，可直接核对更新窗口。仅有成交的流水只能验证成交事件。

```bash
python3 08_continuous_group_scan/73_shanghai_snapshot_trigger.py ../data/3.csv \
  --updates ../data/updates.csv --out results/73_with_updates
```

固定窗口从每半日开盘起按左闭右开划分，可用 `--offset-ms` 调整起点，只统计完整窗口。`update_missing/update_one/update_multi` 对应有更新的窗口里收到 0、1、多条快照，`one_before_last_update` 标出单条快照早于最后更新的情况。另按每条更新检查其后 3 秒内是否有快照，含两端且要求整个观察期在同一交易时段。两项结果不一致时优先检查窗口对齐。`idle_pairs` 统计（上次快照，本次快照] 内没有逐笔更新的间隔，比较其中的 `idle_near_30s`、`idle_near_60s` 和超时数。

### `74_shanghai_multi_windows.py`

定位脚本 73 中同一股票在同一 3 秒窗口出现至少两条记录的情况。读取**原始** `3.csv`，保留每个命中窗口的首条和后续全部记录。请将脚本 73 和 74 放在同一目录。脚本 47 转换后可能已经丢掉了这些行。

```bash
python3 08_continuous_group_scan/74_shanghai_multi_windows.py ../data/3.csv
```

默认结果在 `results/74_shanghai_multi_windows/3/continuous/`。先看终端的前 5 个例子，再按 `source_line` 回查原文件。表头算第 1 行，空行也计入行号，含换行符的记录标出起始行。

| 文件 | 作用 |
|---|---|
| `multi_windows.csv` | 每个命中的股票和窗口一行。`source_lines`、`times`、`clocks` 用 `\|` 分隔，位置一一对应。`span_ms` 是窗口内首末行情时间之差。`prev_*`、`next_*` 给出同一股票紧邻这个窗口前后的原文件行号、时间和间隔，不跨午休。 |
| `multi_rows.csv` | 每条命中记录一行，保留原始全部字段。`row_in_window` 从 1 开始，`time_gap_ms` 是距窗内上一条的行情时间差，`clock_gap` 是按此顺序计算的原始时钟差，可能为负。 |
| `diagnosis.txt` | 给出多条记录的股票窗口数与非空股票窗口数之比，以及恰好两条、至少三条的窗口数和导出行数。相同输入、时段与偏移下，比例应与脚本 73 一致。 |

结果按股票代码、窗口起点和原生 `time` 排序，相同时间保留原文件顺序。`clock` 可选。默认窗口从每半日开盘起左闭右开，例如 `09:30:03.000` 进入下一窗。可沿用脚本 73 的 `--session` 和 `--offset-ms`。指定股票或窗口时，结果自动写入单独子目录，避免覆盖全日结果。

```bash
python3 08_continuous_group_scan/74_shanghai_multi_windows.py ../data/3.csv --window 09:30:00.000
python3 08_continuous_group_scan/74_shanghai_multi_windows.py ../data/3.csv --stock-id 600000
```

### `75_shanghai_30s_refresh.py`

验证上海行情是否每 30 秒对所有股票额外推送一次，并在同一个 3 秒窗口里对发生变化的股票推送两条。与脚本 73 放在同一目录，读取原始单日快照，保留所有重复记录。

```bash
python3 08_continuous_group_scan/75_shanghai_30s_refresh.py ../data/3.csv
```

先看 `results/75_shanghai_30s_refresh/3/continuous/diagnosis.txt` 和 `cycles.png`。横轴每列代表一个 30 秒周期，纵轴每行代表其中一个 3 秒窗口，白线分隔午休。三张图分别统计收到快照、恰好收到两条快照、恰好有一条字段未变快照的股票占比。若全市场在固定时点同步刷新，第一张图应有接近 100% 的水平亮带，第二张图的双发也应集中在相同位置。

**先检查双发内容和周期。** `C` 代表相对同股上一条可观察到变化，`U` 代表所选字段均未变，包括窗内第一条与窗前最后一条的比较。沿用 73 的成交和五档盘口字段，可用 `--state-cols` 指定其他数值列。每半日首条、时间并列等无法比较的情况单列。只凭快照无法观察两次推送之间变动后又恢复的行情，U 也可能由其他机制产生。

- `Two rows` 中 `changed+same` 是可比较的双发窗口中恰好一条 C 和一条 U 的比例。两种先后顺序分别计数。
- `exactly 1 U` 逐股逐 30 秒周期检查是否恰好出现一条 U。若跨整 30 秒边界会影响计数，再看 `Consecutive U gaps` 中同一股票相邻两条 U 的原生时间差。`given intervening C` 只看中间出现过 C 的情况，有助于区分固定刷新与从上次推送重新计时的超时补发。

**再看全市场能否同时覆盖。** 时段和行情 `time` 解析与 73 一致。每半日以该时段出现过的全部股票为分母，空窗也计入覆盖率。每半日按时间等分，前半段用原始记录数最多的时点预测刷新窗口，后半段独立检验。每轮选一个窗口，与另外九个对照。

| 模型 | 预测方式 |
|---|---|
| `fixed` | 统一在每 30 秒的 0、3、…、27 秒中选一个 3 秒窗口。 |
| `shifted` | 每 100 毫秒尝试一个统一起点，允许横跨原来的 3 秒边界。末尾不足一个完整周期时舍弃。 |
| `per_stock` | 每股在原始十个窗口中分别选择。并列时回退到全市场统一时点。 |

`coverage` 和 `two\|active` 的前后两个比例分别对应预测窗口和其余窗口。`full` 是验证期覆盖全部股票的周期数，`>=99%` 单独统计接近全量的周期。`share of twos` 是全部双发中落在预测窗口的比例。若统一窗口覆盖率接近 100%，有变化时恰好双发的比例也显著高于对照，支持同步刷新叠加按变化推送。若只有 `per_stock` 表现突出，更符合错峰刷新。缺失记录、停牌和不完整交易日可能降低覆盖率。

默认 `active` 表示窗内至少有一条 C，`idle` 表示有记录且均为 U，空窗的活跃性未知。如有同日同股票池、时间同步的完整逐笔更新流水，可加 `--updates ../data/updates.csv`，此时直接按窗内有无更新判断，漏发窗口也纳入检验。流水需有 `stock_id,time`。仍以快照比较计算 C 和 U。

`held_out.csv` 保存验证结果和分母，`by_window.csv`、`phase_30s.csv`、`by_30s.csv` 依次保存原始 3 秒窗口、各秒位汇总和各周期的明细，`by_stock.csv` 给出逐股预测时点和验证覆盖率。可用 `--session am`、`--session pm` 或 `--out` 分开输出。

### `76_shanghai_u_phase.py`

逐只股票检查 U 快照在 30 秒周期中出现的位置、移动和先后顺序。U 表示与同股上一条快照相比，选取的成交和盘口字段都可比较且均未变化。它可以帮助寻找定时刷新规律，不能单凭 U 判定真实发送原因或固定组数。

请保留同目录下的脚本 73 和 75。直接使用原始单日 CSV，沿用脚本 75 的字段和半日分界。若之前指定过 `--state-cols`，这里也用相同字段。

```bash
python3 08_continuous_group_scan/76_shanghai_u_phase.py ../data/3.csv
```

默认结果在 `results/76_shanghai_u_phase/3/continuous/`。先核对 `diagnosis.txt` 里的 U 总数和恰好一条 U 的股票周期数是否与脚本 75 一致。上午和下午分别在 `am/`、`pm/` 下。对每条 U 使用原生 `time` 对 30 秒取余，例如 09:30:42.350 对应 12.350 秒。按周期最短距离比较时，29.9 秒和 0.1 秒仅相差 0.2 秒。

#### 三张图

| 文件 | 怎么看 |
|---|---|
| `phase_hist.png` | 上图对比前后半段所有 U 的出现位置，下图每只股票只用前半段的平均位置投一票。默认每格 100 毫秒，可加 `--bin-ms 50` 检查峰的位置是否稳定。峰数不能直接当组数。 |
| `stock_tracks.png` | 每行一只股票，左图是原始位置，右图放大相对前半段中心的偏移。默认按前半段波动大小选取低、中、高三个例子。空心点表示同一股票在该周期有多条 U。 |
| `phase_heatmap.png` | 每列 30 秒，每行一只股票。按前半段最早一次可用的位置排序。左图看原始位置，右图看相对各自中心的偏移，颜色在 ±1.5 秒处饱和。灰色代表缺失或无法计算，黑色代表多条 U。先看虚线右侧，若相邻多行在相同周期一起变红或变蓝，就值得检查它们是否共同移动。 |

只要画指定股票的轨迹，可以加 `--stock-id`，最多 6 只。其余统计仍覆盖全部股票。

```bash
python3 08_continuous_group_scan/76_shanghai_u_phase.py ../data/3.csv \
  --session am --stock-id 600000 600001 --out results/76_example
```

#### 如何读简报

上午和下午分别用前半段估计时点、后半段验证。计算每股中心、偏移和股票对时，只用该股在当轮恰好出现一次 U 的周期。中心按圆周平均，整圈相互抵消时不估计。没有记录的周期不补值。

1. **双发命中率**沿用脚本 75 的十个 3 秒窗口，对比前半段按全部记录数和仅按 U 数选出的窗口，分别能命中后半段多少次恰好两条的双发。并列时用对应的全市场最常见窗口。两种方法的分母相同，这项统计保留所有原始记录。
2. **固定时点误差**给出后半段 U 落在前半段中心 ±0.2 秒、±1.5 秒内的比例。
3. **沿用上一轮**用紧邻前一周期的实际 U 位置预测本轮，与固定时点在同一批样本上比较。若沿用上一轮更准，说明位置在短期内比较稳定，仍需看轨迹区分缓慢漂移和突然跳变。
4. **相邻和打乱**按前半段中心在圆周上相邻的股票配对，并用同一批股票打乱顺序后配对作对照。默认至少有 20 个可用训练周期，可用 `--min-common` 调整。后半段两股都有观测才比较。若相邻两轮中至少一股移动了 0.2 秒，就检查两股是否都移动了至少 0.2 秒、方向一致且移动量相差不超过 0.2 秒。看两组的同向移动比例和分母。若两组都高，可能是全市场共同变化。
5. **先后命中**用前半段两股多数轮次的顺序预测后半段，`time` 和 `clock` 分开比较。训练期严格先后不足 20 次或票数相等时跳过，验证期并列也跳过。相距很远的股票本来就容易预测先后，不能仅凭命中率高判作同组。

`u_events.csv` 保留每条 U 的时间、周期、同股 U 数、轮内行情时间排名及可选的原始 `clock` 和到达排名。排名只针对当轮的 U，时间相同则并列。`by_stock.csv` 按图中行序列出各股的中心、偏移及双发命中数。`by_cycle.csv` 汇总每轮缺失、单条、多条及偏移中位数。`phase_hist.csv` 保存分布，`pairs.csv` 保存每对股票的共同样本数、同向移动及先后命中次数。

### `77_shanghai_30s_coverage.py`

逐只股票检查每 30 秒是否**至少出现一条快照**。只读取原始单日 `3.csv` 的 `stock_id,time`。保留所有行，包括每半日首条和重复时间，不合并 3 秒窗口，不区分 U 和 C。

```bash
python3 08_continuous_group_scan/77_shanghai_30s_coverage.py ../data/3.csv
```

上午 [09:30, 11:30) 和下午 [13:00, 14:57) 分开检查。默认用两个时段出现过的股票并集，某股缺一整个半日也会计入。全天都未出现的股票无法从文件中识别。也可以用 `--session am` 或 `--session pm` 单独检查一个半日内出现过的股票。

- **Fixed** 从每半日开盘切左闭右开的 30 秒窗口，上午 240 个，下午 234 个。`fully covered stocks` 是每个窗口都有记录的股票数，`full blocks` 是所有股票都出现的窗口数，`missing stock-blocks` 是缺失的股票和窗口组合数。判断全覆盖直接看缺失数是否为 0。若已有脚本 75 的 `by_30s.csv`，且两半日股票池相同，也可以逐行比较 `observed` 和 `stocks`。每行相差的数量就是该窗口缺失的股票数。
- **Rolling** 检查任意完整的连续 30 秒区间 `[t, t+30s)`。相邻快照间隔严格大于 30 秒才算超时，不加容差。另查每半日开头和结尾 30 秒，以及整个半日都无记录的情况。例子中若两条相邻快照在 09:30:01 和 09:30:32.710，前两个固定窗口都有记录，但 [09:30:02, 09:30:32) 是空的。

默认输出在 `results/77_shanghai_30s_coverage/3/continuous/`。先看 `diagnosis.txt`，再看逐股的 `by_stock.csv` 和逐窗口的 `by_30s.csv`。`missing_windows.csv` 列出全部固定空窗及其前后快照时间。`rolling_failures.csv` 为每个超时间隔、首尾缺口或缺失半日各给出一个空窗例子。两者都不跨午休。即使所有窗口都覆盖，也无法仅凭覆盖率确认交易所额外推送了定时快照。

### `78_shanghai_refresh_groups.py`

用沪市原始单日快照找每只股票的候选全量刷新时点，并检查同时刷新的股票是否固定。与脚本 73、75 放在一起，直接在仓库根目录执行。

```bash
git pull --ff-only
python3 08_continuous_group_scan/78_shanghai_refresh_groups.py ../data/3.csv
```

结果在 `results/78_shanghai_refresh_groups/3/continuous/`。先看 `diagnosis.txt` 的「每轮不同候选time」「严格序列」「重复同刻」「多股组验证」。再打开 `by_stock.csv` 查股票代码。所有同刻判断都按原始行情 `time` 的纳秒值进行，不使用 `clock`、整秒取整或时间合并。09:30:31.720 和 09:30:31.920 始终是两个时点。

**如何找刷新时点**

默认上午 [09:30, 11:30) 建组，下午 [13:00, 14:57) 验证。仅有一个半日或指定 `--session am`、`--session pm` 时，该半日前半段建组，后半段验证。股票按训练期快照数从多到少处理。方法、参考股和组员只用训练段确定。空轮计入分母，间隔不跨午休。

对每只股票，按脚本 73 的规则标注 C、U 和未知。另用训练期 C 的时间对 3 秒取余，不足 20 条时改用全部快照。取最密集的 400 毫秒区间的中位时点，至少 60% 的样本落在其前后 200 毫秒才采用。候选方法如下。

| `method` | 取哪些时点 |
|---|---|
| `unchanged_or_duplicate` | 可见字段未变的 U，或同股同一原始时间至少出现两条。 |
| `timing_extra` | 同时刻重复或偏离常规 3 秒节奏超过 200 毫秒。如常规为第 1、4、7 秒，第 8 秒为候选。两条都在同一常规时点附近时，取偏离更远的一条，距离相同不猜。 |
| `combined` | 前两种候选的并集。 |
| `sparse` | 训练期每 30 秒平均不超过 1.2 个不同时点时，尝试使用所有时点。 |

选择训练期内恰好有一个候选的 30 秒窗口最多的方法。并列时优先多候选窗口较少的方法，再按表格顺序选择。每个股票时点只投一票，原始行全部保留。候选是推断，停牌、字段不足或持续无变化都可能造成误判。

**如何看周期和组数**

- `by_stock.csv` 中 `grid_3s_s` 是常规 3 秒内的秒位。`phase_s` 是最接近训练期圆周均值的实际 30 秒内秒位，`mode_s` 是出现最多的精确秒位，并列留空。例如 7.720 对应每分钟第 7.720 和 37.720 秒。两者仅用于描述时点。
- `gap_*` 统计验证期相邻候选的间隔与 30 秒相差多少，分母为 `test_gaps`。跳过一轮产生的 60 秒间隔算未命中。`fixed_*` 从训练期 `phase_s` 每 30 秒预测一次，统计有候选命中的轮数。每个候选只对齐最近的一轮，每轮至多命中一次。两项分别检查精确、±1、±1.5、±2 秒。容差只用于周期检验。
- **先看 `strict_id`**。训练期至少有 20 个候选时点才编号。整段候选时间序列逐个完全相等才同组，少一次也会拆开。`strict_groups.csv` 中 `test_same_members=1` 表示在验证期独立按同一规则重新划分，仍有一组成员完全相同。组号只在各自表内有意义。
- **再看 `group_id`**。为检查缺记录的影响，另按重复同刻次数估计成员。默认要求训练期至少 90% 的 30 秒窗口恰有一个候选，候选总数介于 20 和窗口数除以 0.9 之间。每对组员都要至少 20 次同刻，同刻次数须达到双方各自候选次数的 90%。可用 `--min-common` 和 `--support` 改变门槛。没有传递合并。
- `groups.csv` 给出参考股和成员。任一成员出现候选就检查一次名单，`test_same/test_times` 包含参考股缺失的情况。`test_perfect_cycles/test_cycles` 要求每轮只有一个候选时点且名单完全相同。另看参考股刷新时，原始快照是否包括所有组员（`test_all_in_raw`），有无其他股票同时出现（`test_raw_equal`）。简报仅汇总多股组，避免单股自比抬高比例。
- 对未入组股票，拿全部原始快照和各组参考股的候选时点精确比较。覆盖参考股至少 90% 的时点，或自身至少 90% 的候选与参考股候选相同，均需至少 20 次命中。唯一可能的组记在 `suggestion`，多个可能或存在组内冲突标为 `ambiguous`。待核股票不加入正式名单。用 `test_any/test_ref` 与同一参考时点前后 3 秒的 `control_hits/control_3s` 对照，二者都高时普通推送也可能解释同刻现象。

`by_cycle.csv` 逐 30 秒统计候选时点数。`by_time.csv` 列出每个原始候选时间的候选股、同刻所有股票及 `set_id`，可用 `exact_sets.csv` 查每份名单在两段各出现多少次。不同名单的总数可能被零星缺失放大。`top_snapshots.csv` 按原始行列出训练期快照最多的 10 只股票的时间、状态、偏离和候选标记，可用 `--top` 调整。

**有更新是否就推送**

仅有快照时，检查验证期相邻 C 的时间差是否接近 3 秒或其正整数倍，并对照扣除候选后剩余快照的节奏。每个候选时点最多扣一条。要核对更新是否有响应，另提供同日、同步、覆盖相同股票池的独立逐笔流水，至少有 `stock_id,time`。

```bash
python3 08_continuous_group_scan/78_shanghai_refresh_groups.py ../data/3.csv \
  --updates ../data/updates.csv --out results/78_with_updates
```

有逐笔时先统计含更新的 3 秒固定窗口中无快照、单条、最后一条快照早于最后更新的次数。再检查每个更新时刻 u 后的 [u, u+3s] 是否有快照，排除无法观察完整 3 秒的尾部。比较全部快照与扣除候选后的结果。仅有成交流水时，只能检验成交事件的时间覆盖。

### `79_shanghai_refresh_check.py`

检查两个独立问题。上午估计的刷新时点到下午偏了多少？上午同组的股票到了下午是否仍然同时出现？只读取脚本 78 的全天 `by_stock.csv` 和 `by_time.csv`。不重读原始快照、不重新分组、不合并相近时刻。

```bash
git pull --ff-only
python3 08_continuous_group_scan/79_shanghai_refresh_check.py
```

默认从 `results/78_shanghai_refresh_groups/3/continuous/` 读取，写到 `results/79_shanghai_refresh_check/3/`。若之前用了自定义输出路径，将脚本 78 的全天结果目录作为位置参数传入。

1. **预测复核**。逐股查找原始候选时间是否落在上午预测时点的容差范围内，给出 0、1、1.5、2 秒的实际命中次数。先看「与78不符股票」，若非零，先检查两张输入表是否来自同一次运行。另取每半日最初和最后各 10 轮，对比上午首尾、午间前后、下午首尾的秒位。每段要求至少 5 轮恰有一个候选，按 30 秒圆周计算偏移，正数代表推迟。群体中心附近的股票占比低时，不能只凭中心判断市场统一换了时点。
2. **午后校准**。仅用 13:00 至 13:05 前的 10 轮估计偏移，每只有足够观测的股票投一票。在 13:05 至 14:57 前的 224 轮，对同一批股票比较沿用上午时点、统一平移、逐股校准的命中率。若统一平移与逐股校准效果接近且均明显改善，支持共同偏移。若两者都差，再检查半日内漂移。`by_stock.csv` 给出逐股偏移秒数和校准后 ±2 秒命中次数。
3. **组内同刻**。沿用脚本 78 的上午 `group_id`，只比较多股组。验证期两只股票同轮各有一个候选才可比。按股票对和轮次计数，分别统计同组、跨组的时间完全相同率。组内可比覆盖率的分母包含缺失和多候选轮。大组贡献的股票对更多。
4. **成员到齐**。与脚本 78 的「候选名单完全相同」使用相同分母。每个组只要有一名成员在某时刻被标为候选，就计一次。按互斥的五种情况拆解到 `by_group.csv`。原名单完全一样、原成员全部到齐且多出其他组股票、原成员全部到齐且只多出未分组股票、原始快照齐但部分成员未标为候选、原始快照也不齐。若整组缺席，该时刻不会进入这个分母，需结合上面的可比覆盖率和 78 的空轮数解读。

### `80_shanghai_group_stability.py`

检验不同组是否反复同刻、未分股票在组间有分歧时跟随谁，以及刷新时点在半日内是否持续移动。保留所有原组号，不合并组，也不合并相近时间。脚本 73、79、80 放在同一目录。只读取脚本 78 的全天 `by_stock.csv` 和 `by_time.csv`，使用其中的候选快照。

```bash
git pull --ff-only
python3 08_continuous_group_scan/80_shanghai_group_stability.py
```

默认输入为 `results/78_shanghai_refresh_groups/3/continuous/`，可在命令末尾指定其他全天输入目录。默认输出在 `results/80_shanghai_group_stability/3/`。先看 `diagnosis.txt`。

- **组对**。沿用 78 的 `group_id`。每个 30 秒窗口内，一只股票恰有一个候选才投票。全组过半数成员在原始 `time` 上精确一致时才确定该组时点，空轮和多候选均不投票。单股组直接取唯一候选。`group_pairs.csv` 每对组一行，`am_common` 和 `pm_common` 为双方均有时点的轮数，`*_same` 为同时刻轮数。两半日各至少 20 轮可比且各自同刻率至少 90% 的组对标为 `both_high`，排在表前。共同发送可以有多种原因，仅凭重合无法判定它们是否属于同一队列。
- **未分股票**。按同一标准在上午筛选可能组。若有其他可能组，或有经常与目标组同刻的组，则对每个竞争组单独检查双方时点不同、且该股有唯一候选的轮次。每对至少 20 个这样的轮次且股票至少 90% 跟随目标组才通过。上午只有唯一通过的组才作为建议，下午用相同目标组和竞争组重新检验。`by_stock.csv` 的 `original_id` 保留原组号，`proposal` 为上午建议，`checked_id` 包含原分组和下午也支持的建议。未通过、无法区分或样本不足均留空。原组股票没有重新分配。
- **共同偏移**。按每股候选时间相对 78 上午代表秒位的偏移，在 30 秒圆周上逐轮计算中位数。每股最多投一票。图 `drift.png` 和表 `by_cycle.csv` 给出共同偏移及股票间第 10 至 90 百分位。上午、下午分别展开，斜率以每轮毫秒数表示，只描述走势。
- **预测**。取 13:00 至 13:05 至少有 5 轮唯一候选且有上午代表秒位的股票。13:05 后比较固定平移、上轮全市场共同偏移、上轮本股时点。只看相邻两轮该股各有一个候选、且上轮可估计共同偏移的样本，按圆周误差计算 ±0.2 秒及 ±1 秒命中率。这里排除了空轮和多候选，分母与 79 中的固定时点预测不同。

### `81_shanghai_group_sensitivity.py`

检验脚本 78 是否把一个批次拆得过细。固定已有 `group_id` 的股票和原组成员，只试算原组之间能否合并。保留所有原文件，不给未分股票指定组号。脚本 73、79、81 放在同一目录。默认只读 78 的全天结果，无需原始快照。

```bash
git pull --ff-only
python3 08_continuous_group_scan/81_shanghai_group_sensitivity.py
```

默认从 `results/78_shanghai_refresh_groups/3/continuous/` 读取 `by_time.csv` 和 `by_stock.csv`，也可在命令末尾指定 78 的全天输出目录。结果写到 `results/81_shanghai_group_sensitivity/3/`。看 `diagnosis.txt` 或 `summary.csv`。

| 方案 | 上午试算条件 |
|---|---|
| `original_90`、`original_85`、`original_80` | 恢复脚本 78 的精确同刻次数，除以双方候选总数的较大值。固定原有入组资格，只改变跨组股票对所需的匹配率。 |
| `common_0ms` | 只统计两股各有唯一候选的共同轮次，忽略缺失和多候选轮。每对股票仍须至少 90% 精确同刻。 |
| `common_90pct_pairs` | 与上一行相同，改为每两个原组之间至少 90% 的股票对通过。 |
| `common_1ms` 至 `common_200ms` | 与 `common_0ms` 对照，只改变同一轮的时间差上限，仍要求每对股票都通过。 |

每对股票至少命中 20 次。共同轮次按开盘起每 30 秒切分，不跨窗口匹配。采用完全链接聚类，合并后每两个原组都须达标，避免 A 与 B、B 与 C 分别达标就把 A、B、C 全部合并。

**下午仅验证由这次合并新增的股票对**。每对股票同轮各有一个候选才可比。精确同刻及容差内命中率按可比轮次数加权。过线股票对占比按股票对等权，要求至少 20 轮可比且在相应时间差内的比例至少 90%。可比覆盖率的分母是新增股票对数乘以 234。无新增对时显示横线。

若 `common_0ms` 明显减少组数且新增对在下午仍高度精确同步，支持原方法对缺失或多候选轮惩罚过重。若只有放宽时间后才能合并，且下午容差内命中率高、精确同刻率低，仍可能是间隔稳定的相邻批次。比较多个方案后需用其他交易日复核。`trial_groups.csv` 逐原组列出每种方案的临时组号，编号仅在同列内有效。`group_pairs.csv` 保存各原组对的上午得分与下午命中次数。

### `82_shanghai_group_members.py`

把脚本 81 的试算组号对应到具体股票，列出新合并后下午未过线的股票对，再核对原来未分组的股票。读取脚本 78 的全天结果和 81 的 `trial_groups.csv`。脚本 73、79、80、82 放在同一目录。无需原始行情或 80 的结果。

```bash
git pull --ff-only
python3 08_continuous_group_scan/82_shanghai_group_members.py --match 30 3741
```

`--match` 后为 81 报告的组数和新增股票对数。只用上午的成员划分核对。多行数字相同时，只有实际成员划分也相同才视为同一结果，优先使用 `common_0ms` 的编号。若同样数字对应不同划分，按原表行名指定 `--trial`。不指定参数时采用 `common_0ms`。

```bash
python3 08_continuous_group_scan/82_shanghai_group_members.py --trial common_0ms
```

默认输出在 `results/82_shanghai_group_members/3/方案名/`。用第一个位置参数指定 78 的其他结果目录，用 `--mapping` 指定 81 的试算映射文件。各文件只写入本次输出目录。

- `by_stock.csv` 的 `old_id` 是 78 原组号，`core_id` 是 81 方案映射后的组号，`am_id` 还包含上午提出的唯一归属，`checked_id` 保留核心成员和下午支持的建议。其余留空。沿用脚本 80 的规则，只让核心成员决定组时点，遇到竞争组还要检查两组分开发送的轮次。
- `groups.csv` 列出每组的来源、股票数、成员、下午过半数能确定时点的轮数和合并后未过线的新增股票对数。
- `pm_pairs.csv` 在两股同轮各有一个候选时比较精确时间。`original` 为原本同组，`merge` 为合并才同组，`extension` 为涉及上午补入建议的所有股票对，含下午未通过的建议。所有方案都按精确同刻检验，过线要求至少 20 轮可比且其中至少 90% 精确同刻。`weak_merge_pairs.csv` 只列未过线的 `merge` 股票对，供核查，未自动删除成员。
- `diagnosis.txt` 同时统计下午各组都有过半成员同刻的轮数，以及这些轮次里各组时点互不相同的次数。多个组同时出现仍可能属于不同发送队列。下午数据已用于方案比较，跨日稳定性需要另一天独立核对。

### `83_shanghai_head_scan.py`

从上海单日原始快照找队头、逐轮核对名单，检查普通 3 秒推送能否解释成员变化。直接读取 `3.csv`，只需同目录的脚本 73，无需运行 78 至 82。组数和每组股数都由数据决定。

```bash
git pull --ff-only
python3 08_continuous_group_scan/83_shanghai_head_scan.py ../data/3.csv
```

先看 `results/83_shanghai_head_scan/3/continuous/diagnosis.txt`。默认在 `0ms/` 和 `20ms/` 分别独立建组、验证。前者使用原始 `time` 精确到纳秒，后者取参考股时刻前后 20 毫秒以内的全部记录，按同一参考点取一次，邻居不会扩大范围。两个目录的组号不能直接对应。要加其他对照可用 `--window-ms 0 10 20 50`。

**如何跟队列**

1. 输入须有整数 `stock_id` 和行情 `time`。用整数 `clock` 排到达顺序，同值按文件顺序，无此列或指定 `--order file` 时按文件顺序。上午 [09:30, 11:30) 建组，下午 [13:00, 14:57) 验证。只选一个半日（`--session am` 或 `pm`）或只有半天数据时，用该交易时段的前半段建组、后半段验证。两个时段各自推断刷新点，午休前后不连成一对。
2. 对每只股票的每条快照，检查同股前后 3、6、9、12 秒附近各有没有记录。相差 200 毫秒以内算一次命中，最多八次。比较相距不超过 1.5 秒的两条记录时，先看命中次数，再看毫秒偏差。命中数相同且平均偏差只差 20 毫秒以内就保留两种可能。例如 01.320、04.310、07.330 后额外出现 07.800，后者较像全量候选。毫秒尾数没有固定含义。
3. 同股同刻多条、局部 3 秒拟合较弱的相邻记录、没有命中的偏离或稀疏记录，提供较强线索。对候选加分的证据包括该股前后约 30 秒再次出现线索，以及其他股票在完全同刻也有较强线索。同股同刻只投一票。普通 3 秒记录需要同时有约 30 秒的支持和至少两只其他股票的线索才参与竞争。相距不足 15 秒的候选取局部最高分，最高分相同则留待判断。对已连续复现的刷新点，间隔不足 28 秒且自身没有约 30 秒复现的孤立弱记录会被降为待判。所有判别都在查看组名单之前完成。
4. 从最早时刻第一只股票（`seed`）开始，看它第一次候选时刻的完整有序名单，再对照下一次候选。每次都用相邻真实时刻之差判定是否约 30 秒，默认允许 ±2 秒（`--tol-ms 2000`）。缺一轮形成的 60 秒间隔单列为异常。对齐两只股票的候选时刻时，双方互为最近且相差不超过 15 秒才可比。在建组段至少同刻 20 次，且占可比次数的至少 90% 才纳入（`--min-common`、`--support`）。参考股需至少有一次约 30 秒复现。要求至少两只股票，和已建组冲突时留待核查。从第一份名单的最后一名已确认组员之后继续找下一只未处理股票，必要时从头查找。
5. 在每份原始名单中，若某条快照符合该股普通 3 秒节奏（至少两次局部命中），同时该股在前后 15 秒内另有已按约 30 秒复现的全量候选，才标记为疑似混入。已选为全量候选的记录保留，证据不足也保留。不会因为股票不在预期名单里就删除。原始名单与排查后名单并行比较。
6. 按建组段成员齐全时最常见的组内顺序确定参考名单，生成参考顺序时只取每只组员的第一次出现。若从未齐全，按首次见到的顺序列出，`template_hits=0`，不计为整段首尾或顺序通过。验证段固定参考股及成员。扫描起点可能在队伍中间，另将各股和参考名单第一只股票比较。

**结果怎么看**

- `相邻首尾/成员/顺序` 的共同分母是验证段的 `可比相邻`。分别要求首尾两只都相同、去重后成员集合相同、含重复记录在内整条序列相同。首尾相同仍可能中间换股。看 `成员由异变同/由同变异` 判断排查后有多少对恢复一致、多少对反而出现差异。若后者多，先核查误删。
- `成员重复至少一次/覆盖九成/整段` 按组计。九成以期望相邻对数为分母，完整下午为 233 对。整段要求轮数完整（下午 234 轮）、首尾覆盖时段两端、所有相邻间隔合格且成员始终相同。`整段符合建组首尾/成员/顺序` 还要求每轮与建组参考名单对应指标一致。`全员候选始终同步` 另查每名组员自己推断的候选是否与参考股逐次同步且没有额外候选。
- `walk.csv` 给出首次候选、下一次候选、两份原始与排查后名单、队尾、下一只起点和失败原因。`by_stock.csv` 给出归属与同刻次数，`same/comparable` 对照扫描起点，`first_same/first_comparable` 对照参考名单队头。未分股票保留为空。
- `groups.csv` 每组一行，筛选 `test_clean_perfect_members=1` 找排查后验证段每轮成员都与建组一致的组。再看 `test_clean_perfect_order`、`test_full_sync` 及 `test_first_issue`。`rounds.csv` 逐次保存完整序列、首尾、缺股、多股、待判股、`missing_full`（未独立识别出同刻全量候选的组员）和比较结果。相邻不可比时留空，带 `ref` 的列与建组名单比较。
- `removed.csv` 每条疑似混入记录给出原文件记录号（表头算 1）、3 秒命中数及本股另一个全量候选时间。`seed_trace.csv` 保留参考股全部原始快照、前后间隔、判断线索、分数和入选标记。分数只用于比较相邻候选。放宽时间范围后，邻近批次可能同时落入两份名单，混入条数按各组各轮的观察次数计。

这些是快照时间上的证据。仅靠此文件无法确认交易所的触发原因，或区分每一次同时出现的普通推送和全量推送。

### `84_shanghai_queue_audit.py`

检查相邻两份名单有差异时，上午识别出的原组是否仍然完整、连续地出现。只读 83 的 `groups.csv` 和 `rounds.csv`，无需重跑 83 或读取原始行情。

```bash
git pull --ff-only
python3 08_continuous_group_scan/84_shanghai_queue_audit.py
```

默认读取 `results/83_shanghai_head_scan/3/continuous/` 下的 `0ms/` 和 `20ms/`，分别使用各自的建组名单。只分析验证段，沿用 83 的 `near_30s` 判定，不把间隔异常或中午休市两侧的时点配成一对。脚本逐组复核验证时点数、相邻对数、原始与排查后的相同对数、由异变同和由同变异次数。输入不一致会报错。主结果在 `results/84_shanghai_queue_audit/3/continuous/diagnosis.txt`。

**先读 0ms 的三行**

1. 在原始成员集合不同的相邻对中，看两次名单的差异股票是否只在组外、只在组内，或两者都有。另看两轮原组成员均到齐、均同序、均连续各有多少对。两轮都缺同一只组员时，变化仍可能只在组外，所以要单独看是否到齐。
2. 对所有可比相邻对，分别累加组内和组外变化的股票数，一只股票在一对中最多计一次。看排查前后减少多少，即使没恢复到完全相同，也能衡量变化。排查新增缺股按验证时点计，统计原始名单出现、排查后完全消失的原组股票。
3. 对每个已观察到的验证时点，按原始名单和排查后名单分别计算。假设上午顺序为 `A B C`，`A C B` 算到齐，`A X B C` 还算同序，`X A B C Y` 还算连续，只有 `A B C` 才算原样整列。各项逐层包含，不相加。匹配直接在原序列中进行，保留重复记录。建组段从未齐全的组（`template_hits=0`）只判断到齐情况，不验证顺序。组外股票可能来自普通刷新、其他组同刻发送或组员识别偏差，仅凭这些指标无法确定来源。

每个方案的 `by_group.csv` 汇总各组及合计。`events.csv` 逐时点列出缺股、多股、重复行数、排查后消失的股票及顺序判断。`pairs.csv` 给出两轮时间、组内外变化的股票和两轮是否均到齐、同序、连续。可用组号和时间回到 83 的 `rounds.csv` 查看完整序列。

**不同分组方案的交叉核对**

`windows.csv` 按成员重合核对 0ms 与 20ms。默认路径下若 82 只有一份 `*/by_stock.csv`，另用其上午的 `am_id` 生成各方案的 `vs82.csv`，不借用下午确认结果。组号仅在本方案内有效。两个组共有的股票同时超过各自组员的一半才配对，其余保留未配对。可指定 83 的父目录或单个方案目录，用 `--mapping` 选择 82 的某次试算结果，用 `--out` 指定独立输出目录。

```bash
python3 08_continuous_group_scan/84_shanghai_queue_audit.py \
  --mapping results/82_shanghai_group_members/3/common_0ms/by_stock.csv
```

### `85_shanghai_group_sync.py`

固定脚本 83 的分组，直接比较每个组员的全量候选时间序列。组外多出普通快照不会改变同刻判断。全量候选沿用 83 的时间推断，原始文件没有交易所提供的全量标记。

```bash
git pull --ff-only
python3 08_continuous_group_scan/85_shanghai_group_sync.py ../data/3.csv
```

需要同一天的原始快照和 83 已有的 `groups.csv`。83 的 `rounds.csv` 只记录参考股出现候选的时点，可能漏掉参考股缺席的整轮。85 直接从原文件恢复每只股票的候选，核对参考股次数，若有 `by_stock.csv` 还会核对全部股票的归属和候选次数。脚本 73、83、85 放在同一目录，无需脚本 84。

默认在 `results/83_shanghai_head_scan/3/continuous/` 查找 `20ms/` 和 `0ms/` 两份名单，各自固定成员，分别检查全组时间极差 0 和 20 毫秒。先看 `results/85_shanghai_group_sync/3/continuous/diagnosis.txt` 中的 20ms 名单。原名单名表示建组方式。检验时 0 毫秒要求原始 `time` 完全相同，20 毫秒要求全组最早到最晚最多差 20 毫秒。例如 .310、.320、.330 符合 20 毫秒限制，.300、.320、.340 的极差是 40 毫秒。可以通过 `--span-ms 0 10 20 40` 调整。

**对比全员到齐和组内顺序**

固定 83 的 20ms 名单，检查每轮原始快照的最早、最晚行情时间相差不超过 200 毫秒时的两种结果。

```bash
git pull --ff-only
python3 08_continuous_group_scan/85_shanghai_group_sync.py ../data/3.csv \
  --source results/83_shanghai_head_scan/3/continuous/20ms --span-ms 200
```

看 `diagnosis.txt` 对应跨度的最后两行。第一行按验证段的已定位轮次比较，第二行统计有多少组轮次完整且每轮都通过。默认下午每组应有 234 轮，缺轮不会算作整段通过。两个判断使用同一个原始快照窗口。先按组员覆盖数量选窗，并列取较早时间，然后再检查顺序。不同跨度会分别定位轮次，需要同时看各自的分母。

- **到齐**要求每名组员至少出现一次，允许组外股票插入。**到齐且同序**还要求按实际到达顺序能依次找到 83 建组段的参考名单，允许跳过其他记录。若参考为 `A B C`，`A X B C` 两项都通过，`A C B` 仅通过到齐，`A C` 算缺员。按 `clock` 确定先后，同值沿用文件顺序，未提供 `clock` 时直接用文件顺序。
- `B A B C` 能跳过首条 B 匹配，记为 `later_match`，单独列出。只取每股第一次出现的同序轮数等于 `raw_ordered - later_match`。只看首次出现且每轮都同序的组见 `complete_first_ordered`。当 83 的 `template_hits=0` 时，该组缺少完整参考顺序，只检查到齐，不判为乱序。
- 在 `20ms/span_200ms/` 下，`rounds.csv` 的 `raw_arrival_order` 保存同窗组员的原始到达序列，含重复记录。`order_status` 分为缺员、无参考、首次出现同序、跳过早到记录才同序和乱序。`order_issues.csv` 只列 `later_match` 和 `mismatch`，含参考顺序、实际顺序、原文件记录号和行情时间，筛 `part=test` 看验证段。`by_group.csv` 的 `complete_all_raw` 与 `complete_raw_ordered` 分别表示轮次完整且每轮到齐、每轮到齐且同序。

这两项使用全部原始快照，常规刷新可能恰好补齐缺员。它们与下面的全量候选同步、无插入连续到达分别统计。

**其他三项检查**

1. **是否始终一起推送**。把每只组员在一个时段的全部候选按时间排列。各股次数相同且非零，第 1 次到最后一次逐次对齐，每次极差都合格才算 `observed_sync=1`。任一股票多一次、少一次或超出允许时间差都不通过。直接比较整条序列，无需队头或多数投票。默认上午建组、下午验证，两段各自比较，`both_observed_sync=1` 要求两段都通过。
2. **是否同时满足 30 秒周期**。整组一起漏一轮仍可能始终同步。`paced_sync=1` 进一步要求时段轮数完整（上午 240、下午 234）、首尾覆盖时段两端且各相邻间隔在 30±2 秒内，午休单独断开。
3. **是否连续到达**。在全量候选到齐的时点，按整段原始到达顺序检查首末组员中间有无其他记录。分别统计只保留全市场全量候选时连续、保留所有快照时也连续的轮数。其他行情时间的插入记录同样计入。按整数 `clock` 排序，同值或无列时按文件顺序。实际到达次序与行情时间是两个观察角度。

**如何定位未通过的情况**

用全组超过半数成员在同一时间范围内出现候选来定位一轮。窗口重叠时优先成员较多、极差较小、时间较早的窗口，每条候选最多用一次。不需要参考股在场。每轮以较早的中位时刻计算相邻间隔。不足半组或恰好一半时不单独认定一轮，落在所有多数窗口外的候选全部列出。脚本还会核对这些窗口能否复现整条序列的严格结论。

- `by_group.csv` 分组、分时段统计。`test` 是验证段。`complete_all_full` 和 `complete_all_raw` 只检查多数轮次完整时，每轮是否都有全部成员的全量候选或原始快照。这两列允许存在轮外候选，可用来判断严格失败是否由额外候选导致。
- `rounds.csv` 保存每轮时刻、极差、参考股缺席、未到齐名单及真实到达顺序。`intervening_rows` 是首末候选之间插入的其他记录数，`intervening_full` 只数其中的全量候选。
- 同股重复出现的轮次还保存 `raw_exchange_times`、`raw_csv_records` 和 `candidate_positions`。前两项按原始到达顺序列出该轮所有组员记录的行情时间和原文件记录号，最后一项给出每条 85 单股候选在该轮组员记录中的位置，从 1 开始。这些明细供 87 核查，不参与 85 的判定。
- `exceptions.csv` 逐条列出股票、最近候选和最近原始快照的时间、差值、原文件记录号（表头计 1）。`outside` 是未落入任何多数时点的候选。`raw_only` 表示该轮缺候选但有原始快照，可能是普通刷新或漏识别。`absent` 表示同一窗口内原始快照也未找到。原始补查限定在能覆盖该轮已有候选的单一时间范围，选覆盖股票最多的范围，同数取较早的范围。不会把原始快照补成全量候选。同一错位可能同时造成一条轮外候选和一次轮内缺席，两个数不能直接相加。
- `by_stock.csv` 列出每只股票的候选总数、跟随多数次数、轮外次数和缺席原因。各表位于对应的名单与极差子目录，例如 `20ms/span_0ms/`。

可用 `--source` 指定 83 的结果目录或单个名单目录，用 `--out` 另设输出目录。若 83 调整过时段、排序方式或周期容差，使用相同的 `--session`、`--order`、`--tol-ms`。

### `86_shanghai_refresh_evidence.py`

固定 83 的上午分组，在下午判断每只股票是随组全量推送、常规推送还是暂时分不清。与 85 的主要区别在于先用其他组员确定本轮时间，再查目标股票的全部原始快照。某条记录即使在 83 没被选中，这里仍能参与判断。

```bash
git pull --ff-only
python3 08_continuous_group_scan/86_shanghai_refresh_evidence.py ../data/3.csv
```

脚本 73、83、86 放在同一目录，默认读取 `results/83_shanghai_head_scan/3/continuous/20ms/groups.csv`，只用原分组和参考顺序。建议使用同一天的全天行情与上午分出的名单。无需 84、85 的输出。结果在 `results/86_shanghai_refresh_evidence/3/20ms/`。先看 `diagnosis.txt`。

**如何分开检验这三个问题**

1. **本股这条记录像哪种推送？** 每组按上午参考顺序的奇偶位置分成 A、B 两半。A 定位时间检验 B，B 再定位时间检验 A。每只股票只用自己的前后 3、6、9、12 秒节奏，沿用 83 的 `local_signal`。同刻重复、近邻两条中较偏离 3 秒节奏的一条、局部没有命中的偏离或稀疏记录可以投票。单独看稀疏记录容易误判，因此还需要其他股票和约 30 秒复现支持。未调用 83 的全市场同刻投票或已选候选。
2. **组员的时间可以差多少？** 默认允许每半组在一个最长 300 毫秒的区间内投票。同一股票只投一次，至少两只且达到该半组三分之一才有资格。相隔不足 15 秒时优先保留参与股票多、跨度小、起点早的区间。用首末时刻的中点检查相邻轮，至少有一个相邻间隔在 30±2 秒才采用。目标股记录与定位区间合在一起的总跨度也须在 300 毫秒内。例如只看到 .310 时，.510 可参与判断。这里的 300 毫秒是搜索上限，并非测得的发送耗时。
3. **是否混入普通刷新？** 两半中心相距不超过 300 毫秒时配为一轮。统计两半投票时间的最早到最晚之间出现的组外记录，再独立统计按 `clock` 排序、首末可定位投票记录之间实际插入的组外记录。无 `clock` 时按文件顺序。组外记录按它自己所属组的判断归类。符合 3 秒节奏且另有本股全量时间证据才计疑似常规，其他组有唯一全量时间证据的记录单列，余下归入待判。未能唯一选出记录的投票股不参与确定到达边界。两种统计可能重复，按组、轮和记录计数。

**如何理解判断结果**

- 只在下午 [13:00, 14:57) 检验。30 组的期望轮数为 7020，1451 股的期望股次为 339534。先看定位覆盖，未定位的轮次也会减少覆盖率。只有一半定位成功时仍检验另一半，不纳入全组跨度比较。将相同检验区间前移和后移 3 秒作对照，目标和对照仅比较两侧都能观察的样本。3 秒和 30 秒有整倍数关系，若原始命中率很接近，单凭时刻出现过不能区分刷新类型。局部证据命中也要比较两者，差异是判断线索，不能当成分类准确率。
- 同一批配对轮次固定后，再按 0、20、50、100、150、200、300 毫秒检查全组最晚和最早的差值。三行到齐次数依次表示 **任意原始快照** 能覆盖全组的最短区间、**每股均有局部时间证据**、**允许顺序补充证据**。第一行偏宽松，可能包含常规刷新。后两行有股缺席或待判都不算到齐。第三行只在没有局部证据且目标恰有一条记录落在前后投票组员之间时补入，上午从未观察到完整参考顺序则禁用。用过顺序的结果不能再独立证明顺序固定。
- `labels.csv.gz` 按到达顺序列出下午每条原始记录。原文件记录号 `csv_record` 计入表头。时间 `time_ns`、`peer_ns` 为自午夜起纳秒数，后者为另一半最近的定位中心，0 表示没有可用定位。缺少本股另一次有证据的全量推送，或最近的组时刻超过 15 秒，即使节奏像 3 秒也可能保留为待判。
- `full` 表示有唯一时间、含本股局部证据的全量候选，`regular` 表示疑似常规。`double_time` 表示同一时刻有多条，只在时点级算一次候选，无法指出哪一条是全量。`order_only` 只有顺序支持。`uncertain` 保留所有未决记录。标签是从快照推断的证据强度，不能证明交易所的触发原因。
- `review.csv` 给出多条、缺失、待判及仅顺序支持的具体记录。`anchors.csv` 给出两半定位结果，`rounds.csv` 给出配对轮次的最短原始跨度和判断后跨度，`mixed.csv` 给出混入记录号，`groups.csv` 按组汇总。可用 `--source` 指定其他 83 单个名单目录，用 `--no-labels` 省略逐行文件，用 `--width-ms`、`--span-ms` 分别改变搜索上限和报告的阈值。若要比较同一批轮次，保持搜索上限不变。

### `87_shanghai_group_order.py`

抽一组，把脚本 85 定位到的每轮快照按实际到达顺序横向展开。只读取已有的 83 和 85 结果，无需原始行情，也不重新分组。脚本和同目录的 `87_shanghai_group_order.html` 一起使用。

```bash
git pull --ff-only
python3 08_continuous_group_scan/87_shanghai_group_order.py
```

默认读取 `results/83_shanghai_head_scan/3/continuous/20ms/groups.csv` 和 `results/85_shanghai_group_sync/3/continuous/20ms/span_700ms/rounds.csv`。优先取验证段既有同序又有乱序的最小组号，便于对照。若没有这样的组，取有记录的最小组号。可指定组号，例如只看第 5 组。

```bash
python3 08_continuous_group_scan/87_shanghai_group_order.py --group 5
```

终端预览验证段首个乱序时刻附近的三轮。结果在 `results/87_shanghai_group_order/20ms/span_700ms/group_XX/`。其他方案可用 `--source` 指定 85 的跨度目录，`--roster` 指定对应的 83 名单目录。其他交易日用 `--out` 指定单独的输出根目录，避免覆盖同名结果。

- **先打开 `orders.html`**。表头按 83 建组段参考顺序编号，每行左侧为 85 的轮次代表时间，向右读是实际到达顺序。可切换股票代码、跟踪单只股票、筛选时段和原始判定。加粗底色标出比前一条编号小的位置，下划线标出同股再次出现。颜色不代表该股一定延迟。页面可离线使用。
- **对照三条序列**。默认显示“全量刷新阶段（按组推断）”。“组员全部记录”保留 85 窗口内所有组员的原始记录（`raw_arrival_order`），划线表示在阶段推断中跳过的记录。“85 单股候选（对照）”显示原有 `arrival_order`。虚框表示该轮 85 单股候选里没有这只股票。均沿用 85 的到达顺序，默认按 `clock`，同值或无 `clock` 时按文件顺序。原始判定及其筛选条件始终按原始记录计算，阶段顺序和候选顺序分别根据当前显示的序列判断。
- **看顺序差在哪里**。参考为 `01 02 03` 时，`02 01 02 03` 跳过首条后仍同序，`01 03 02` 到齐但乱序，`01 03` 缺员。若 83 没观察过完整顺序，编号仅供查找股票。即使到齐，窗口里也可能含常规推送。
- **在终端或表格里查看**。`orders.txt` 列出所有轮次和编号对应的股票。`reference.csv` 为编号表。`orders.csv` 的 `arrival_1` 起逐列给出实际到达的编号，`raw_stock_ids` 给出股票代码，`candidate_ranks` 给出候选编号。`min_omit_present` 是已出现股票数减去编号序列的最长严格递增子序列长度，表示最少略去多少只已出现的股票，余下股票才能按参考相对顺序各取一条。缺员另列，不计入该数。该值无法确定哪只股票导致了乱序。

**同股多次出现时保留哪条**

1. 在 85 已选的原始窗口里，找出覆盖本轮实际出现的所有组员、包含记录条数最少的连续一段。长度并列时保留所有并列区间覆盖的位置。例如 `03 01 02 03 04 05` 中，后五条已经覆盖全部组员，因此 03 留第 4 条。换成 `01 02 03 04 05 03` 则留第 3 条。这里不使用参考编号的大小关系。
2. 有逐条行情时间时，再独立找覆盖相同组员、行情时间跨度最短的区间，保留全部并列解和同刻记录。按股票取两种证据共同支持的位置。若两者冲突，保留该股所有记录。仍有多条可能时标为“重复待判”。最终按原到达顺序展示，不按编号或行情时间重排。
3. 每只出现过的股票至少保留一次，所以阶段到齐数按设计等于原始到齐数。阶段结果只用来核查重复记录和到达顺序，不能证明所有记录都是全量推送，也不会填补缺失股票或缺失轮次。85 的候选、判定和汇总不变。

`repeats.csv` 每轮每只重复股票一行。`raw_positions`、`position_85`、`kept_positions` 分别是原始位置、85 单股候选位置、阶段保留位置，均从 1 开始。`by_arrival` 和 `by_time` 列出两种证据分别支持的位置。`reason` 为 `arrival`（仅到达位置）、`arrival_and_time`（结合行情时间）、`ambiguous`（多解）或 `conflict`（冲突）。`orders.csv` 的 `phase_ranks`、`phase_status` 和 `skipped_positions` 分别记录阶段编号序列、阶段顺序和跳过的原始位置。

旧版 85 结果可直接运行 87。有 `order_issues.csv` 时会补读其中的逐条时间，旧版只为跳过早到后同序和乱序的轮次保存这些明细。其他轮次只使用到达位置。旧版候选在原始记录里有多种位置可选时，`position_85` 留空，结合 `in_85` 区分未入选与位置不确定。若要统一使用逐条时间并核对每一条候选位置，可用原来的参数重跑新版 85，例如下列命令，然后再运行 87。

```bash
python3 08_continuous_group_scan/85_shanghai_group_sync.py ../data/3.csv \
  --source results/83_shanghai_head_scan/3/continuous/20ms --span-ms 700
```

### `88_shanghai_regular_groups.py`

检查同一批全量推送中是否有多组常规刷新时刻不同的股票。用上午数据在 83 的每个原组内重新分组，固定名单后用下午数据检验。不会跨原组合并，不预设组数或组大小。需要原始快照，85 和 87 的结果里没有全日常规推送。

```bash
git pull --ff-only
python3 08_continuous_group_scan/88_shanghai_regular_groups.py ../data/3.csv
```

脚本 73、83、85、87 和 88 放在同一目录。默认读取 `results/83_shanghai_head_scan/3/continuous/20ms/`。如果默认名单不存在，在内存里按 83 默认的 20ms 方案重建。可用 `--source` 明确指定 83 的一个名单目录。沿用相同的 `--session`、`--order` 和 `--tol-ms`。只选一个交易时段时，沿用 83 的前半段建组、后半段验证。输出在 `results/88_shanghai_regular_groups/3/continuous/20ms/`，用 `--out` 可另选目录。

**先看 `diagnosis.txt`**

1. 对比重分前后的组数和已分股票数。`sensitivity.csv` 给出常规刷新容差 0、20、50、100、200 毫秒的组数、覆盖、组大小以及验证段中两项均过线的股票对数。默认输出 20 毫秒的名单，其他档位可通过 `--regular-ms 50` 等参数单独生成。不会根据下午的结果自动挑选容差。
2. 看下午同组和拆开的股票对。若两边全量时间仍接近，拆开的股票对常规同刻率更低、原组内到达逆序率更高，就支持按常规刷新细分。两项均过线按可比股票对计。同刻率按可比的推送次数计。逆序率只看 87 推断的原组阶段中，有参考、齐全且每股恰好一条的轮次。每对股票每轮比较一次。
3. 按 85 原始记录和 87 推断的全量阶段分别检查原先乱序的轮次。固定原窗口、原记录与原参考顺序，只去掉跨子组的顺序要求，统计所有子组都恢复同序的轮数。涉及待定股时另列结果，先在原组和子组中同时限定相同的已分股票，只有限定后原组仍乱序才进入比较。
4. 最后两段是对原名单和新名单分别调用 85 的结果，各自重新定位轮次。拆组后轮数和组大小会变，不宜只比较乱序总数。子组的参考顺序取自原组建组段 87 阶段里该子组齐全且每股只出现一次时最常见的顺序。未观察到完整顺序则 `template_hits=0`。

**如何判断同组**

- 用行情 `time` 比较推送时刻。沿用 83 的局部节奏判别，只取常规信号且前后 3、6、9、12 秒附近合计至少命中两次的记录。排除该股已选全量候选，以及 85 原组多数时点前后 700 毫秒的记录。同股同刻只计一次，剩余相距不超过 1.5 秒的可疑双条均不参与。可用 `--span-ms` 调整全量比较上限和排除半径。
- 两股的常规记录按互为最近且相距不超过 1.5 秒配对，全量候选按互为最近且相距不超过 15 秒配对。每条最多参与一次。未配上的更新不算错时。常规与全量各至少可比 20 次（`--min-common`），其中至少 90%（`--support`）分别相差不超过 20 毫秒和 700 毫秒才通过。
- 用完全链接聚类，每个子组中任意两只股票都要通过上述两项。A 与 B、B 与 C 通过，A 与 C 不通过时，三只不能全部同组。无符合条件的同伴或比较次数不够的股票保留在待定名单里。原组内全部股票对的情况见 `regular_20ms/pairs.csv`，其中 `kept` 为同组，`split` 为拆开，`pending` 为涉及待定股票。

**查看新名单**

`regular_20ms/groups.csv` 给出新组、原组 `parent_id`、人数和参考顺序。`by_stock.csv` 列出每只股票的原组、新组、训练和验证段推送数、未分组原因。`by_parent.csv` 逐个原组统计拆分和乱序变化。原组和子组的 85 明细分别在 `original/span_700ms/` 和 `regular_20ms/span_700ms/`。查看新分组第 1 组的逐轮顺序可以运行

```bash
roster=results/88_shanghai_regular_groups/3/continuous/20ms/regular_20ms
python3 08_continuous_group_scan/87_shanghai_group_order.py --roster "$roster" --source "$roster/span_700ms" --group 1
```

### `89_shanghai_stock_phases.py`

**只看单只股票的上午和下午刷新时刻**。在仓库根目录运行下列命令，保留同目录的 73、83、89 脚本及 `89_shanghai_stock_phases.html`。

```bash
git pull --ff-only
python3 08_continuous_group_scan/89_shanghai_stock_phases.py ../data/3.csv --times-only
```

直接打开 `results/89_shanghai_stock_phases/3/times/` 下的 `am_times.html` 和 `pm_times.html`。两份离线页面默认显示同一只股票，优先选择两段都有常规和全量候选、且出现多秒位的股票。可以输入股票编号切换，或保存当前股票的文本清单。每个页面内含该时段所有股票的时间数据。

- 左侧常规候选按 3 秒折回，右侧全量候选按 30 秒折回。全量的 08 秒和 38 秒归在同一个周期位置，也分别显示各自的次数。每项占比的分母是本股在本时段该类候选的时刻数。即使判为 `mixed` 也会列出所有秒位。
- 点击秒位可查看该秒位下的全部小数分布和每次实际行情时间。保留原始时间精度，`×2` 表示同股同刻有两条记录，统计时只计一次。未归类的时间在“待判记录”里单列。上午和下午两个文件独立保存，无需运行分组。
- 只导出一只股票时，把 `--times-only` 换成 `--stock 27`，将 27 替换为原始 `stock_id`。输出在 `results/89_shanghai_stock_phases/3/stock_27/`。程序先用完整行情识别候选，再筛选导出的股票，口径与 89 的分段检查一致。可用 `--out` 指定其他目录。

**先检查每只股票的两种刷新时间。** 只需单日 CSV 的 `stock_id` 和 `time`，脚本 73、83、89 放在同一目录。无需重跑旧脚本，也无需提供原组名单。先只做单股检查可以运行

```bash
git pull --ff-only
python3 08_continuous_group_scan/89_shanghai_stock_phases.py ../data/3.csv --audit-only
```

结果在 `results/89_shanghai_stock_phases/3/continuous/audit/`。根目录保留全天检查，`am/` 和 `pm/` 分别独立检查上午和下午。三个范围都使用相同标准，各自输出 `diagnosis.txt`、`by_stock.csv`、`review.csv` 和 `phase_counts.csv`。每只股票都在 `by_stock.csv` 里，待查股票另存为 `review.csv`。只有该范围内 `ready=1` 才能参加该范围的分组。

**全天出现很多 `mixed` 时，先看终端最后两行。** 常规和全量分别统计。全天 `by_stock.csv` 的 `regular_mixed_source` 和 `full_mixed_source` 标出每只股票属于哪种情况。

- `combined` 表示两段各自都能确定秒位，合并后才出现混合。比如上午固定在第 1 秒，下午固定在第 2 秒。也可能是两段合起来的跨秒跨度超限。可以对照 `am_regular_phase`、`pm_regular_phase` 和相应的全量字段。
- `am`、`pm`、`both` 分别表示只有上午、只有下午、两个时段内部都出现混合。即使只有一条候选偏离，超过跨秒容差也会触发。用该时段的 `_off_mode_n` 看偏离众数的次数，`_example` 看具体时间。众数并列时 `_off_mode_n` 留空。
- `insufficient` 表示没有一段单独判为混合，但至少一段没有足够证据确定秒位，不能据此认定午后换了秒位。全天没有判为混合的股票对应字段留空。

- **首次时间**。在上午和下午连续竞价时段分别识别候选，保留原始时间精度。同股同刻只计一次。按时间先后取全天第一条候选，`regular_first` 和 `full_first` 显示到秒。去掉小数后，常规按 3 秒取余，`regular_time` 落在 09:30:00、01、02。全量按 60 秒取余，`full_time` 落在 09:30 这一分钟内。比如 09:34:07.920 对应常规 09:30:01，09:34:38.720 对应首次全量 09:30:38。
- **全天检查**。`regular_0_n`、`regular_1_n`、`regular_2_n` 及对应的 `_share` 给出常规候选落在三个秒位的次数和占比。`regular_one_slot=1` 表示原始常规候选全部落在同一秒位。全量按 30 秒取余，08 和 38 属于同一周期位置。`phase_counts.csv` 给出各秒位次数、占比及第一条原始时间。`am_`、`pm_` 字段可对照上午和下午，全天合在一起检查，不会用多数时段覆盖少数时段。
- **跨秒检查**。全部落在同一整数秒记作 `one_slot`。若分布在两个相邻秒位，只有所有候选折回周期后的最晚和最早之差不超过 `--boundary-ms`（默认 200 毫秒），才归到两秒的分界点，记作 `boundary`。例如 01.970 和 02.010 归到 02，跨度 40 毫秒。02.990 和下一周期的 00.010 归到 00。设为 0 可关闭跨秒合并。`regular_phase`、`full_phase` 为检查通过的秒位，`full_phase_plus_30` 给出同一分钟的另一个全量时刻。
- **待查原因**。`mixed` 表示存在无法按上述规则合并的秒位，即使 99% 集中在一个秒位也暂缓分组。`_mode_share` 是原始众数占比，`_example` 给出一个不同秒位的实际时间。`missing` 没有候选，`single` 仅一条，`one_cycle` 没跨周期，`no_30s_return` 没有相邻全量轮次支持，`only_30s` 表示稀疏的常规候选本身也只出现在一个全量周期位置。`unexplained` 表示两种时间都通过后，仍有未选中的记录无法用任一时间解释，见 `unexplained_n` 和 `unexplained_example`。

候选沿用 83 的时间判别。先看本股前后 3、6、9、12 秒附近的记录，结合本股约 30 秒后的重复和同刻其他股票的异常节奏识别全量。89 默认用 `--tol-ms 1000` 搜索相邻的 30 秒回归，避免在样本首尾把相隔约 28.5 秒的常规更新当成全量。保留所有入选的全量候选。常规优先取未入选全量、同刻只有一条、局部常规节奏至少命中两次的记录。某时段没有这种常规记录但有全量时，会检查剩余单条记录并排除疑似漏判的全量回归，`regular_sparse_n` 给出这些稀疏候选的数量。只出现全量记录时，无法仅凭 30 是 3 的倍数推断常规时间。

**再从活跃股票开始分组。** 去掉 `--audit-only` 会先做完全相同的单股检查，再给通过的股票分组。

```bash
python3 08_continuous_group_scan/89_shanghai_stock_phases.py ../data/3.csv
```

结果在 `results/89_shanghai_stock_phases/3/continuous/`，可用 `--out` 指定其他目录。根目录为全天分组，`am/`、`pm/` 下分别用上午、下午记录独立选队头和逐轮核对。全天待查的股票仍可在通过检查的时段参加分组。组号各自编号，跨时段比较要对照成员名单。

按有局部节奏证据的常规记录数从多到少选队头，再按常规总数、相邻全量候选数和股票编号打破并列。依次尝试已有组，两个周期与队头的秒位分别相同，或跨秒时周期内的中心距离不超过 `--boundary-ms`，才核对实际全量推送。不要求股票之间有最少共同常规更新次数。

- 每只股票的全量候选必须等长，按实际时间排序逐轮一一对应。每轮全组最晚和最早之差都不能超过 `--span-ms`（默认 700 毫秒）。多一轮、少一轮或某轮跨度超限都不能加入。没有合适组就新建一组。`groups.csv` 按加入顺序列出股票，`observed_rounds` 是观测到的轮数，`max_span_ms` 是最宽的一轮。汇总将单股单列。
- `sync_review.csv` 列出时间相容、但因逐轮检查失败而另开组的股票及最接近的已有队头。`seed_only` 是仅队头有全量候选的轮数，其中原始行情也找不到该股的轮数为 `stock_absent`。反方向看 `stock_only` 和 `seed_absent`。`group_span` 表示与队头能对上，但加入后全组跨度超限。`first_problem` 给出第一处问题的时间。窗口里的常规更新不能补成全量。

这些判断只检验当日可见快照。全组共同漏掉的轮次不会出现在逐轮比较里。即使两个时间都明确，也无法单凭时间证明交易所的触发原因或组内到达顺序。

### `90_shanghai_row_audit.py`

逐条检查每只股票的原始快照能否区分为常规或全量。上午、下午独立判别，保留相同股票相同时间下的每一条记录。脚本 73、83、89、90 放在同一目录，只需要单日 CSV 中的 `stock_id`、`time`，不需要旧名单或先运行分组。

```bash
git pull --ff-only
python3 08_continuous_group_scan/90_shanghai_row_audit.py ../data/3.csv
```

结果在 `results/90_shanghai_row_audit/3/continuous/`。只看一只股票可加 `--stock 27`，把 27 换成实际编号，结果在同级的 `stock_27/`。筛选发生在市场同时刻的证据计算之后。可用 `--out` 指定输出目录。

**先看未判清的股票和记录**

- `diagnosis.txt` 给出全部记录均能归类的股票数、其中两种更新都观察到的股票数、待判记录数和各原因的条数。常规、全量、待判三者之和等于连续竞价原始记录数。按记录计数，同股同刻两条计两条。
- `uncertain_stocks.csv` 仅列有待判记录的股票，按待判条数降序排列。先选一个编号，再去 `am_uncertain.csv` 或 `pm_uncertain.csv` 按 `stock_id` 查看上午或下午的每条待判记录。
- `csv_record` 是原 CSV 记录号，表头算第 1 条。`reason_cn` 给出待判原因，`same_time_rows` 是同股同刻原始条数。`prev_time`、`next_time` 为本股本时段前后最近的不同时间，间隔以毫秒计。`minus_30s_anchor`、`plus_30s_anchor` 为本股约 30 秒前后的全量参考时刻，缺少时留空。
- `by_stock.csv` 包含所有股票及分时段计数。`all_labeled=1` 表示有连续竞价记录且没有待判，`both_seen=1` 表示常规、全量都至少判出一条。只出现过一种类型时也可能没有待判。仅在连续竞价外出现的股票不计入通过率。
- `labels.csv.gz` 每条输入一行，保留原始记录号，按时段、股票、行情时间输出。看 `label` 的 `regular`、`full`、`uncertain`。连续竞价外标记为 `outside`，不参与三类统计。`candidate_89` 记录 89 对该时刻的初判，稀疏推断另标 `sparse_regular`。可直接用 pandas 的 `read_csv` 读取压缩文件。

**如何判断**

1. 沿用 83 的局部节奏和全量候选。对本股前后 3、6、9、12 秒的八个位置，`hits_3s` 记录相差不超过 200 毫秒的命中次数。两条相距不超过 1.5 秒的记录会比较命中次数及时间误差。局部判断难分高下时保留待判。
2. 只将已选全量候选中偏离常规节奏、相邻两条中常规节奏较弱或同刻多条的时间作为全量参考。非重复的参考时刻还需前后至少一侧有另一处约 30 秒的参考，才判全量。`support_30s` 为有支持的方向数，默认误差上限为 1000 毫秒，可用 `--tol-ms` 设置。同股同刻多条可以支持相邻轮的时间判断，其自身每条均保留为待判。
3. 局部为常规且至少命中两次，才考虑判为常规。如果同时入选全量候选，或者符合预期全量时刻但前后 1.5 秒内没有另一条明确的全量记录，标记为冲突。89 的稀疏推测、只有其他股票支持的孤立候选也留待核查。

90 不要求某只股票整个时段只有一个秒位。89 标记为 `mixed` 的股票仍会逐条检查。仅凭时间只能判断证据是否足够，覆盖率无法证明分类准确率，也无法检出源文件里根本没有的更新。

### `91_shanghai_full_groups.py`

**只按全量刷新时刻分组**。同一组内，90 判为 `full` 的全部行情时间排序后必须逐个完全相等，保留纳秒精度。轮数相同但少的轮次不同也会分开。分组不要求常规更新时刻相同，不筛选 89 的 `ready` 或 `mixed`，不使用旧组号、股票顺序或指定组大小。常规节奏仍用于 90 识别单条全量记录。

脚本 73、83、89、90 和 91 放在同一目录。可直接用原始单日 CSV，程序在内存中执行 90 的默认判别，无需先生成 90 的文件。

```bash
git pull --ff-only
python3 08_continuous_group_scan/91_shanghai_full_groups.py ../data/3.csv
```

若已有 90 的全市场逐条结果，可改用下面的命令，直接复用当时的标签。不要传只含单只股票的导出文件。

```bash
python3 08_continuous_group_scan/91_shanghai_full_groups.py results/90_shanghai_row_audit/3/continuous/labels.csv.gz
```

两种输入分别写到 `results/91_shanghai_full_groups/3/` 和 `results/91_shanghai_full_groups/from_90/`，可用 `--out` 指定目录。看 `diagnosis.txt` 中上午、下午和全天各有多少多股组、覆盖多少股票、组大小以及多少组轮次完整。每个范围独立编号，明细分别在 `am/`、`pm/` 和 `day/`。

- `groups.csv` 只列至少两只股票的组。`stock_ids` 按股票编号排列。`rounds.csv` 列出各组共享的每个全量刷新时刻。全天组要求上午和下午分别都有全量证据，两段序列都要相等。
- `complete=1` 另要求上午 240 轮、下午 234 轮、全天 474 轮，检查各时段首尾覆盖及相邻间隔 30±1 秒，午休不算间隔。两个成员同时漏掉一轮时，已识别的序列可能完全相等，因此需单独看完整性。
- `by_stock.csv` 列出每只股票的组号和全量次数。`singleton` 表示有证据但没有与其序列完全相同的同伴。`no_full` 表示没有识别出全量，`missing_session` 表示全天检查缺一个时段的证据。空序列不会拼成一组。
- `candidate_groups.csv` 改用 89 的全量候选时刻作对照，仍然要求完全相等。同股同刻多条只计一个候选时刻。对照分组不会补入主结果。
- `differences.csv` 为有可比对象的单股找一只对照股，按 700 毫秒内配对的轮数占两股轮次并集的比例排序，并列时优先完全同刻轮数多的股票，再按编号选取。`same_time` 为完全相同的轮数，`shift_within_700ms` 为有时间偏移的轮数。`stock_only` 和 `peer_only` 是 700 毫秒内只有一边判出全量的轮数。对应的 `_candidate` 列表示另一边在该精确时刻仍有 89 全量候选。`first_difference` 和后面的时间列给出第一处差异。单边记录可能来自漏判，不能据此断言行情缺失。

正式名单只使用 0 毫秒。终端另列 20、200、700 毫秒下每轮都能一一配对的股票对数，便于检查时间抖动的影响。全量同刻是本次实验提出的必要条件，仅凭它无法证明实际发送队列相同。

### `92_shanghai_regular_first.py`

先按每只股票的 3 秒节奏找常规更新，再检查留下的全量候选。只做逐条判别，不修改 90、91 的结果或股票分组。将脚本 73、83、89、92 放在同一目录。在仓库根目录运行

```bash
python3 08_continuous_group_scan/92_shanghai_regular_first.py ../data/3.csv
```

输入为单日原始 `stock_id,time`。也可将路径换成 `results/90_shanghai_row_audit/3/continuous/labels.csv.gz`，只取股票、时间和原始记录号，忽略旧标签。两种输入分别写入 `results/92_shanghai_regular_first/3/continuous/` 和 `results/92_shanghai_regular_first/from_90/continuous/`。可加 `--stock 27` 单看一只股票，或用 `--out` 另选目录。

**先看三份结果**

- `diagnosis.txt` 分开列出正推选中的常规、剩余全量候选和无起点条数。核查后，常规、全量、待查之和等于连续竞价原始条数。各项待查原因可能重叠。未发现冲突的比例不能当成准确率。
- `examples.txt` 以文字展示正反推都选作常规、但另有解释或存在冲突的实际例子。每半日每类最多一例。按原始记录号可在 `am_review.csv`、`pm_review.csv` 查看全部待查行及中文说明。
- `by_stock.csv` 对每只在连续竞价有记录的股票按半日汇总。`review_stocks.csv` 只列有待查的半日，按待查条数从多到少排列。`full_complete=1` 要求正推剩余的全量候选达到上午 240 轮或下午 234 轮，覆盖时段首尾，且相邻间隔符合假设。`passed=1` 还要求每条都没有待查标记。截取的行情通常达不到整段轮数。

**正推怎样选记录**

1. 上午 [09:30, 11:30) 和下午 [13:00, 14:57) 分别按本股行情 `time` 排序。时间相同按原文件顺序，保留每一条和纳秒精度。每条都试做起点，优先选能直接接上最多次 3 秒的路径，再比较选中总数、累计绝对误差，仍并列取本方向最先遇到的起点。没有一次直接匹配就保留待查，仅一次匹配时也标记证据弱。
2. 从上一条实际选中的时间加 3 秒，在前后 800 毫秒内选距离最小的记录，包含两个边界。空窗按原起点继续加 3 秒，即尝试 6、9、12 秒等。再次命中就用该条的实际时间预测下一条。`--tol-ms` 可调整窗口。等距时暂取本方向先遇到的记录，并标记并列。只要找到起点，没被选中的记录全部作为全量候选。
3. `labels.csv.gz` 每条输入一行。`csv_record` 为原文件记录号，表头算第 1 条。`proposal` 是原始正推结论，`reverse` 用相同规则倒推。`prev_regular_time`、`target`、`error_ms` 是上一次命中、预测时刻、实际减预测的毫秒差。`skipped_slots` 为两次命中之间的空窗数，`choices` 为本窗候选数，`chosen_record` 指向胜出的那条。起点及窗口外的记录没有预测明细。连续竞价外保留为 `outside`。

**时刻能否唯一解释**

独立核查不改写 `proposal`。允许相邻常规更新相差 3 秒的正整数倍，误差仍为 800 毫秒。假设全量每 30 秒一次，若每次可相对计划提前或推迟 3 秒，相邻两次的间隔可能是 24 至 36 秒。`--full-tol-ms 6000` 控制相邻间隔的允许误差，仅用于核查。如果 3 秒指相邻间隔的误差，可以改用 `--full-tol-ms 3000`。

沿时间逐条尝试常规或全量两种归属，保留能满足间隔的所有可能。最近一次常规和全量相同的分法可以共用后续计算，最后反向排除无法走到段尾的分法。这里允许常规缺发，不要求最近者胜出。首尾从第一条、最后一条实际观测算起，全量空档最长为 36 秒，核查分法时不强制 240 或 234 轮。全部分法都走不通时，在当前记录重新开始核查，标记断点两侧为 `break`。此时只能解释各小段，无法确认整个半日一致。

- `timing_fit` 为 `regular`、`full` 或 `either`。例如预测 07.320 秒，候选有 07.300 和 07.330，正推选 07.330。如果两者互换仍满足前后间隔，时间证据就无法唯一确定。`swap_records` 给出保持其他选择不变时可局部互换的原始记录号。`conflict` 表示可行分法都与正推相反。
- `label` 保留没有待查标记的推断，其余为 `uncertain`。`review` 包括起点证据不足、同股同刻、最近距离并列、正反不一致、全量候选不足或间隔异常、两种身份均可行、节奏冲突及局部可互换等原因。即使正反一致、全量轮数齐全，也可能存在多种分法。只凭时间无法验证交易所的真实触发原因。

### `93_shanghai_morning_refresh.py`

只研究沪市上午 [09:30, 11:30) 的全量刷新时刻。每只股票单独判断，按行情 `time` 排序，同刻按原文件记录号排序。相邻两次推送分别比较，允许长时间累积漂移。上午不强制 240 轮，也不从第一条时间推算固定时刻表。沿用 73、83、89、92 的读入工具，不使用旧标签和分组。

在仓库根目录运行

```bash
python3 08_continuous_group_scan/93_shanghai_morning_refresh.py ../data/3.csv
```

也可以把输入换成 90 或 92 的完整 `labels.csv.gz`，沿用原始记录号。原始 CSV 只需要整数 `stock_id` 和行情 `time`。结果在 `results/93_shanghai_morning_refresh/3/am/`，从旧文件读取时在 `from_labels/am/`。加 `--stock 27` 单看某只股票，或用 `--out` 指定独立目录。

**先看判清股数和未解决名单**

- `diagnosis.txt` 给出上午有记录、全量时刻整段判清、具体原始行也判清的股票数，以及只剩一两轮候选待查的股数。分母为上午有记录的股票。上午没记录的股票在未解决名单单列。原因可以重叠。
- `unresolved.txt` 为每只未解决的股票写出原因和一处实际时间、原始行号。`unresolved_stocks.csv` 是相同名单的汇总，全部股票见 `by_stock.csv`。`review.csv` 列出有歧义的时刻、断点、同刻重复及首尾覆盖问题。表头算原文件第 1 条。
- `full_times.csv` 是逐股的全量时刻初选。只使用整段判清的股票时筛 `stock_solved=1`。只检查部分可辨的时刻时筛 `status=clear`。同股同刻一行，`csv_records` 保留全部原始行号。`prev_gap_s` 给出与上一条初选全量的实际秒差。
- `pairs.csv.gz` 保留原始相邻间隔严格小于 3 秒的每一对，包括重叠的近邻对和同刻记录。`left_3s_strength` 和 `right_3s_strength` 比较两条记录各自前后常规节奏的支持程度。`left_full`、`right_full` 分别表示左条或右条是全量。`both_regular` 表示两条都可以是常规，例如相隔 2.99 秒。`same_time` 和 `uncertain` 保留行身份的歧义。
- `labels.csv.gz` 保留每条上午记录。`proposal` 是初选身份，`full_time=1` 表示该时刻入选全量，`label` 在具体原始行分不清时为 `uncertain`。对同股同刻两条，假设同一类不会同刻重复，按常规和全量各一次计算。此时全量时间可判清，但两条记录各自身份未知，`solved=1` 仍可对应 `record_solved=0`。三条及以上整股待查。

**先比较常规节奏，再沿相邻全量时间核查**

1. 默认前后各看 4 步（`--neighbors`）。每一步从实际命中的记录出发，寻找间隔 3 秒、误差不超过 800 毫秒（`--regular-ms`）的近邻。单步得分为 1 减去绝对误差占容差的比例。把连续 1 到 4 步的得分连乘后累加，取最佳路径，再除以 4。前后两个方向的平均值作为该条的常规支持度。不会按 3 秒取余或固定分桶。
2. 按时间逐条尝试常规、全量两种归属，保留各自最后一次实际命中的时刻。间隔小于 2.2 秒的两条无法同时作为常规。常规间隔超过 3.8 秒可以是股票不活跃，保留该分法，跨空档不给常规连续得分。相邻全量间隔按 30 秒前后 3 秒检查（`--full-ms 3000`），不要求股票先有连续的常规记录。
3. 比较整段分法。每对相邻全量按单步得分计入，实际保留下来的相邻常规按单步得分的一半计入。将一条记录单独判为全量时减去其常规支持度。常规证据很少的股票主要由连续的约 30 秒间隔决定，其余记录初选为常规。整段没有可行分法时保留断点两边的局部初选，整股待查。
4. `margin` 为保持与改变该时刻全量身份的两种最佳分法的得分差，允许其他时刻一起改变。没有可行的相反分法时留空。差值不超过 0.05（`--margin`）标为 `alternative`。开盘、午休前一个全量间隔上限范围内只有单侧证据时风险更高，首尾各 33 秒内采用更保守的 0.5 分（`--edge-margin`，设为 0 可关闭额外检查）。两项均为经验分值。若放回常规能恢复两个 3 秒间隔，且所得分数与保留两侧全量间隔相当或更高，标为 `regular_fit` 排查缺轮。
5. 首尾都有覆盖，至少能接上三次全量，整段没有断点、同刻超过两条、纯常规解释或待查时刻时，才计入判清股数。整段无法接通时 `status=provisional`。初选之外仍可能有额外的全量时刻，见 `other_possible_full`。判清表示在当前打分规则下有明确选择，真实推送原因仍需独立证据。

**模拟复核**

```bash
python3 tests/simulate_shanghai_morning.py --seed 2093
```

每档 30 只股票，常规发送概率分别为 100%、90%、50%、15%、0%。两种更新都从上一次时刻累加随机间隔，全量通常偏移几十毫秒，少数偏移可达 2 秒。模拟真值只在核对时使用。对应目录 `results/93_shanghai_morning_refresh/simulation/2093/am/` 的 `validation.txt` 给出初选多选、漏选和整股错判，`validation.csv` 可逐股核查。模拟不能替代对目标文件的验证。

### `94_shanghai_pair_walk.py`

只看沪市上午 [09:30, 11:30)。逐股检查相邻间隔小于 3 秒的两条更新，用外侧前一条和后一条判断谁是常规、谁是全量，确定起点。随后从已选中的实际全量时刻向两边逐轮推算，**每轮只按候选到预测时刻的绝对时间差选择**。94 独立于 93 的整段评分，沿用 73、83、89、92 的时间读入工具。

在仓库根目录运行

```bash
python3 08_continuous_group_scan/94_shanghai_pair_walk.py ../data/3.csv
```

单日文件只需整数 `stock_id` 和行情 `time`。同股按时间排序，同刻按原始记录号排序，表头算第 1 条。可以改用 90、92 或 93 的 `labels.csv.gz`，仅复用原始记录号、股票和时间。用 `--stock 27` 单看一只，或用 `--out` 选择目录。

**先看哪些记录需要人工核验**

默认结果在 `results/94_shanghai_pair_walk/3/am/`。单股结果在 `3/stock_27/`，输入为 `labels.csv.gz` 时用 `from_labels/` 替代 `3/`。

- `diagnosis.txt` 报告找到起点、推完、推完且无提醒的股数，以及多候选窗口、选中唯一最近记录和等距待查的次数。`by_stock.csv` 按股列出多候选窗口数 `multi_windows` 和等距次数 `distance_ties`，起点不计入预测窗口。`unresolved_stocks.csv` 列出未推完的股票，包括没有合适起点的股票。
- **`review.txt`** 按股票列出分不出的具体记录，包括上一次选中的全量、预测时刻、候选、前后参考、原始行号和毫秒差。窗口为空时列出两侧最近记录。没有 3 秒内近邻时举出最短间隔。仅有接近 3 秒的记录对时列举一对，其余见 `pairs.csv.gz`。
- **`caution.txt`** 列出已选中但需留意的记录。例如最近的记录也符合常规节奏，或按前后毫秒差比较打平。每处列出首先触发的提醒，仍用选中的记录继续推算。`review.csv` 用 `status=review` 和 `status=caution` 区分未决和提醒。`chosen_record` 为实际选择，`regular_record` 和 `full_record` 仅表示前后节奏的局部判断。
- `full_times.csv` 是实际选中的全量时刻，含未推完股票的局部结果。`walk_complete=1` 表示双向推算直至预测时间超出上午，沿途都能做出选择。`by_stock.csv` 中 `without_warnings=1` 还要求没有提醒。即使推完也可能选错，尤其要复核靠近开盘和午休的记录。
- `labels.csv.gz` 每条上午记录一行。`proposal` 保存规则的选择，触发提醒的相关记录在 `label` 标为 `uncertain`。推完后剩余记录按常规处理。未推完时，只保留实际选中的全量和与之比较后选出的常规，未走到的行保持 `uncertain`。
- `pairs.csv.gz` 保留所有小于 3 秒的相邻对以及各自独立的局部判断，包含重叠的记录对。`seed_eligible=1` 表示该对可以作为起点。`walk.csv.gz` 按绝对时间差从小到大列出每轮的 `candidate_records`、`candidate_times` 和 `candidate_abs_ms`，各项一一对应。`error_ms` 是实际选中时间减预测时间，保留正负号。最终全量名单以 `full_times.csv` 为准。

**怎样确定起点并逐轮选择**

1. 对时间顺序 `P A B N`，分别比较 `P → A → N` 和 `P → B → N`。两边的整数秒差都应为 3 的正整数倍。比如 04.310、07.318、08.310、10.310 中，07.318 与前后分别差 3 个整数秒，因此将其判为常规，08.310 判为全量。遇到小数跨秒，实际间隔与 3 秒正整数倍相差不超过 20 毫秒也算符合，`carry` 记为 1。
2. 两条的秒位都符合时，比较与前后参考的毫秒差绝对值之和。合计更小的是常规。两者打平、秒位都不符合、同刻重复或缺少外侧参考时，这一对无法单独确定起点。
3. `--near-ms 20` 是常规抖动的参考值。间隔在 [2980, 3000) 毫秒的两条也可能都是常规，保存在明细中，不单凭它们确定起点。其余可分的记录对优先选常规与两侧各差不超过 20 毫秒且另一条不满足的，再优先选靠近上午中点的。没有合适起点的股票留待人工核查。
4. 每次从上一条实际选中的全量加或减 30 秒，默认在预测点前后 3000 毫秒内查找，包含边界，可用 `--full-ms` 调整。在窗口内按纳秒比较 `abs(候选时间 - 预测时间)`，取唯一最小者。例如预测 10:46:15.918 时，15.811 和 15.819 分别相差 107 和 99 毫秒，选 15.819。即使两者与常规参考的毫秒差之和打平，也不改变这个选择。只有最近距离并列（含同刻重复）或窗口为空时，这轮才会待查。
5. 未决时停止这一段，不拿未决记录继续推算。若窗口以外还有能独立确定且常规毫秒差小的近邻对，就从那里重新开始，原来的未决处仍保留。这样允许误差逐轮累积，上午不要求 240 轮。预测时间一旦越过上午边界即停止。

30 秒等于 10 个常规周期。如果某轮常规更新离预测点更近，选中它后再加减 30 秒，可能连续选到常规更新。可在 `caution.txt` 中查找“距离最近的记录也符合常规节奏”，核查最早出现分歧的那一轮。

如需核对模拟真值，运行 `python3 tests/simulate_shanghai_pair_walk.py --seed 2093`。沿用 93 的模拟生成器，94 只读股票和时间。运行结束再按股票比较全部全量时刻集合，核对原始记录号，在 `results/94_shanghai_pair_walk/simulation/2093/` 写入 `validation.txt` 和 `validation.csv`。模拟中的整股命中率不能推算真实行情的准确率。
