"""Find morning full-refresh times from nearby pairs and rolling 3s / 30s evidence."""

import argparse
import csv
import gzip
import importlib
from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np


# Reuse timestamp parsing and original record IDs only. No earlier labels or groups.
A = importlib.import_module("92_shanghai_regular_first")
STEP, PERIOD, MS, SECOND = A.STEP, A.PERIOD, A.MS, A.SECOND
OPEN, CLOSE = A.SESSIONS["am"]
stamp = A.stamp
REASON = {
    "no_am": "上午连续竞价没有记录",
    "left": "开盘到首个全量候选之间的空档过长",
    "right": "末个全量候选到午休之间的空档过长",
    "break": "相邻记录无法继续接成两种序列",
    "many": "同股同刻超过两条",
    "short": "没有至少三次相连的全量候选",
    "regular_only": "整段已可由连续的3秒更新解释，缺少独立全量证据",
    "alternative": "另有得分接近的全量时刻分法",
    "edge": "开盘或午休前的全量选择缺少双侧支持",
    "regular_fit": "该条可补回连续的3秒更新，需排查全量缺轮",
}
LOCAL = {"alternative", "edge", "regular_fit"}


@dataclass(frozen=True)
class Settings:
    regular_ms: int = 800
    full_ms: int = 3000
    neighbors: int = 4
    margin: float = 0.05
    edge_margin: float = 0.5

    def __post_init__(self):
        if not (0 < self.regular_ms < 1500 and 0 < self.full_ms < 15000):
            raise ValueError("Use regular-ms 1..1499 and full-ms 1..14999")
        if self.neighbors < 1 or not all(0 <= x < float("inf") for x in (self.margin, self.edge_margin)):
            raise ValueError("Use positive neighbors and non-negative finite margins")


def directional(t, band, depth):
    """Best local run ending at each distinct time. Restart the clock at EACH link."""
    links = []
    for i, now in enumerate(t):
        target = now - STEP
        left = bisect_left(t, target - band, 0, i)
        right = bisect_right(t, target + band, left, i)
        links.append([(j, 1 - abs(t[j] - target) / band) for j in range(left, right)])
    values = [0.] * len(t)
    for _ in range(depth):
        values = [max((quality * (1 + values[j]) for j, quality in options), default=0.)
                  for options in links]
    return [v / depth for v in values]


def context(t, settings):
    band = settings.regular_ms * MS
    left = directional(t, band, settings.neighbors)
    right = directional([-x for x in reversed(t)], band, settings.neighbors)[::-1]
    return left, right


@dataclass
class Inference:
    full: list
    margins: list
    breaks: list
    left: list
    right: list
    ambiguity: list


def finish(layers, ends, full, margins):
    """Recover one best consistent path and the cost of changing each timestamp's role.

    A layer maps (last regular, last full) to incoming (score through this
    transition, parent) pairs. Suffix losses propagate backwards. Comparing
    the two best constrained scores includes alternatives that change many
    assignments, not just swapping a single pair.
    """
    if not layers:
        return
    scores = {state: max(edge[0] for edge in layers[-1][state]) for state in ends}
    best = max(scores, key=scores.get)
    loss = {s: scores[best] - score for s, score in scores.items()}
    for layer in reversed(layers):
        i = max(best)
        full[i] = best[1] == i
        alternative = float("inf")
        previous = {}
        for state, penalty in loss.items():
            if (state[1] == i) != full[i]:
                alternative = min(alternative, penalty)
            edges = layer[state]
            peak = max(edge[0] for edge in edges)
            for score, parent in edges:
                gap = penalty + (peak - score)
                if parent not in previous or gap < previous[parent]:
                    previous[parent] = gap
        margins[i] = alternative
        best = max(layer[best], key=lambda edge: edge[0])[1]
        loss = previous


def infer(t, copies, settings=Settings()):
    """Jointly score full chains and their complements, never folding time to the first print."""
    n = len(t)
    left, right = context(t, settings)
    full, margins, breaks = [False] * n, [float("inf")] * n, []
    minimum = STEP - settings.regular_ms * MS
    band = settings.full_ms * MS
    high = PERIOD + band
    start = t[0] if n and t[0] - OPEN > high else OPEN
    states, layers = {(-1, -1): 0.}, []
    for i, now in enumerate(t):
        # A double timestamp must supply one of each. Its regular evidence is
        # retained, and its two source records remain individually ambiguous.
        double = copies[i] > 1
        cost = 0. if double else (left[i] + right[i]) / 2
        layer = {}
        for state, score in states.items():
            r, f = state
            age = now - (t[f] if f >= 0 else start)
            if age > high:
                continue
            can_regular = r < 0 or now - t[r] >= minimum
            # Reward an actual retained regular link as well as its wider
            # neighborhood. Longer pauses may simply be inactivity.
            regular_score = score
            if can_regular and r >= 0:
                deviation = abs(now - t[r] - STEP)
                regular_score += 0.5 * max(0., 1 - deviation / (STEP - minimum))
            if can_regular and not double:
                layer.setdefault((i, f), []).append((regular_score, state))
            if (f < 0 or age >= PERIOD - band) and (can_regular or not double):
                quality = 0. if f < 0 else 1 - abs(age - PERIOD) / band
                next_state = (i if double else r, i)
                base = regular_score if double else score
                layer.setdefault(next_state, []).append((base + quality - cost, state))
        if not layer:
            # Retain usable local blocks on both sides. A break always makes
            # the stock unresolved, even when all local winners are clear.
            finish(layers, states, full, margins)
            breaks.append(i)
            start, layers = now, []
            layer = {(i, i): [(0., (-1, -1))]} if double else {
                (i, -1): [(0., (-1, -1))], (-1, i): [(-cost, (-1, -1))]}
        states = {s: max(edge[0] for edge in edges) for s, edges in layer.items()}
        layers.append(layer)
    ends = [s for s in states if s[1] >= 0 and CLOSE - t[s[1]] <= high]
    finish(layers, ends or states, full, margins)
    # Within one full interval of a session edge we may have only one
    # full neighbor. Require more than half a link's score by default.
    ambiguity = []
    for now, gap in zip(t, margins):
        if gap <= settings.margin + 1e-10:
            ambiguity.append("alternative")
        elif min(now - OPEN, CLOSE - now) <= high and gap <= settings.edge_margin + 1e-10:
            ambiguity.append("edge")
        else:
            ambiguity.append("")
    # A required 30s chain could otherwise borrow an ordinary print on a
    # missing full round. Compare both full links with the two direct 3s
    # links recovered by leaving this round unfilled. Do not insert a tick.
    events = [i for i, chosen in enumerate(full) if chosen]
    for a, i, b in zip(events, events[1:], events[2:]):
        if copies[i] > 1 or ambiguity[i]:
            continue
        errors = (abs(t[i] - t[i-1] - STEP), abs(t[i+1] - t[i] - STEP))
        if max(errors) > STEP - minimum:
            continue
        regular_gain = (left[i] + right[i] + 2 - sum(errors) / (STEP - minimum)) / 2
        full_gain = 2 - (abs(t[i] - t[a] - PERIOD) + abs(t[b] - t[i] - PERIOD)) / band
        if regular_gain + settings.margin >= full_gain - 1e-10:
            ambiguity[i] = "regular_fit"
    return Inference(full, margins, breaks, left, right, ambiguity)


def assess(t, copies, fit, settings):
    """Only require local cadence and coverage. A drifting morning need not have 240 events."""
    issues = {}
    if not t:
        return {"no_am": None}
    high = PERIOD + settings.full_ms * MS
    selected = [i for i, chosen in enumerate(fit.full) if chosen]
    if not selected or t[selected[0]] - OPEN > high:
        issues["left"] = 0
    if fit.breaks:
        issues["break"] = fit.breaks[0]
    if not selected or CLOSE - t[selected[-1]] > high:
        issues["right"] = len(t) - 1
    if len(selected) < 3:
        issues["short"] = 0
    if max(copies) > 2:
        issues["many"] = next(i for i, n in enumerate(copies) if n > 2)
    if len(t) >= 3 and max(copies) == 1 and all(
            abs(b - a - STEP) <= settings.regular_ms * MS for a, b in zip(t, t[1:])):
        issues["regular_only"] = 0
    for i, why in enumerate(fit.ambiguity):
        if why:
            issues.setdefault(why, i)
    return issues


def printable(x):
    return "" if x == float("inf") else round(x, 9)


SUMMARY = [
    "stock_id", "solved", "record_solved", "rows", "distinct_times", "close_pairs",
    "under_min_pairs", "context_pairs", "proposed_full", "clear_full", "uncertain_full",
    "other_possible_full", "alternative_times", "edge_times", "regular_fit_times", "duplicate_times",
    "breaks", "min_margin",
    "first_full", "last_full",
    "reason", "reason_cn", "example_time", "example_record",
]


def analyze_stock(stock, ns, records, settings, labels, pairs, events, review):
    distinct, first, counts = np.unique(ns, return_index=True, return_counts=True)
    t, first, copies = distinct.tolist(), first.tolist(), counts.tolist()
    fit = infer(t, copies, settings)
    issues = assess(t, copies, fit, settings)
    structural = bool(issues.keys() - LOCAL)
    selected = [i for i, flag in enumerate(fit.full) if flag]
    weak = fit.ambiguity
    times = [stamp(x) for x in t]
    strengths = [(a + b) / 2 for a, b in zip(fit.left, fit.right)]
    breaks = set(fit.breaks)
    close = tight = context_pairs = 0
    last = None
    for i, now in enumerate(t):
        kind = "full" if fit.full[i] else "regular"
        status = "provisional" if structural else (weak[i] or "clear")
        same = records[first[i]:first[i] + copies[i]]
        margin = printable(fit.margins[i])
        if fit.full[i]:
            events.writerow([stock, times[i], status, int(not issues), "|".join(map(str, same)),
                             (now - last) / SECOND if last is not None else "", margin])
            last = now
        if weak[i] or i in issues.values() or copies[i] > 1 or i in breaks:
            reasons = [REASON[k] for k, index in issues.items()
                       if index == i and k not in LOCAL and k not in ("break", "many")]
            if i in breaks:
                reasons.append(REASON["break"])
            if copies[i] > 2:
                reasons.append(REASON["many"])
            elif copies[i] == 2:
                reasons.append("同刻两条，具体原始行无法区分")
            if weak[i]:
                reasons.append(REASON[weak[i]])
            review.writerow([stock, times[i], "|".join(map(str, same)), kind, margin,
                             times[i - 1] if i else "", times[i + 1] if i + 1 < len(t) else "",
                             "、".join(reasons)])
        proposal = "same_time" if copies[i] > 1 else kind
        label = proposal if copies[i] == 1 and status == "clear" else "uncertain"
        for j, rec in enumerate(same):
            labels.writerow([stock, "am", rec, times[i], proposal, label, int(fit.full[i]), status,
                             round(fit.left[i], 6), round(fit.right[i], 6), margin])
            if not i and not j:
                continue
            p = i if j else i - 1
            gap = now - t[p]
            if gap >= STEP:
                continue
            close += 1
            tight += int(gap < STEP - settings.regular_ms * MS)
            has_context = strengths[p] > 0 or strengths[i] > 0
            context_pairs += int(has_context)
            if p == i:
                decision = "same_time"
            elif structural or weak[i] or weak[p] or copies[p] > 1 or copies[i] > 1:
                decision = "uncertain"
            elif not fit.full[p] and not fit.full[i]:
                decision = "both_regular"
            else:
                decision = "left_full" if fit.full[p] else "right_full"
            pairs.writerow([stock, records[first[i] + j - 1], rec, times[p], times[i], gap / MS,
                            round(strengths[p], 6), round(strengths[i], 6), decision])

    example = next(iter(issues.values()), None)
    duplicates = sum(n > 1 for n in copies)
    clear = 0 if structural else sum(not weak[i] for i in selected)
    return dict(stock_id=stock, solved=int(not issues), record_solved=int(not issues and not duplicates),
                rows=len(ns), distinct_times=len(t), close_pairs=close, under_min_pairs=tight,
                context_pairs=context_pairs, proposed_full=len(selected), clear_full=clear,
                uncertain_full=len(selected) - clear,
                other_possible_full=sum(bool(reason) and not fit.full[i] for i, reason in enumerate(weak)),
                alternative_times=weak.count("alternative"),
                edge_times=weak.count("edge"), regular_fit_times=weak.count("regular_fit"), duplicate_times=duplicates,
                breaks=len(fit.breaks), min_margin=printable(min(fit.margins, default=float("inf"))),
                first_full=times[selected[0]] if selected else "", last_full=times[selected[-1]] if selected else "",
                reason="|".join(issues), reason_cn="、".join(REASON[k] for k in issues),
                example_time=times[example] if example is not None else "",
                example_record=records[first[example]] if example is not None else "")


def summarize(rows, settings, out):
    active = [r for r in rows if r["rows"]]
    solved = [r for r in active if r["solved"]]
    pending = [r for r in rows if not r["solved"]]
    pending.sort(key=lambda r: (not r["rows"], r["uncertain_full"], r["stock_id"]))
    for name, subset in (("by_stock", rows), ("unresolved_stocks", pending)):
        A.V.write_csv(out / f"{name}.csv", SUMMARY, ([r[k] for k in SUMMARY] for r in subset))
    reasons = Counter(k for r in pending for k in r["reason"].split("|"))
    partial = [r for r in pending if set(r["reason"].split("|")) <= LOCAL]
    lines = [
        f"上午 09:30 至 11:30  相邻常规 3秒±{settings.regular_ms}ms  相邻全量 30秒±{settings.full_ms}ms",
        f"前后各看 {settings.neighbors} 步，得分差不超过 {settings.margin:g} 就待查，"
        f"首尾一轮范围内按 {max(settings.margin, settings.edge_margin):g} 核查。",
        f"上午有记录 {len(active)}/{len(rows)} 股，上午无记录 {reasons['no_am']} 股。",
        f"全量时刻整段判清 {len(solved)}/{len(active)} 股，未判清 {len(active)-len(solved)} 股。"
        if active else "上午无记录。",
        f"其中具体原始记录也能区分 {sum(r['record_solved'] for r in solved)} 股。",
        f"全量序列可接通但局部待查 {len(partial)} 股，其中只有一至两轮候选待查 "
        f"{sum(1 <= r['uncertain_full'] <= 2 for r in partial)} 股。",
        f"全量候选 {sum(r['proposed_full'] for r in active)} 个，其中判清 "
        f"{sum(r['clear_full'] for r in active)} 个。仅因边界加严待查 {sum(r['reason']=='edge' for r in partial)} 股。",
    ]
    for name, group in (
        ("有3秒内近邻且有常规节奏证据", [r for r in active if r["context_pairs"]]),
        ("其余股票", [r for r in active if not r["context_pairs"]]),
    ):
        if group:
            lines.append(f"{name}，全量时刻判清 {sum(r['solved'] for r in group)}/{len(group)} 股。")
    hist = Counter(r["proposed_full"] for r in solved)
    if hist:
        lines.append("判清股票的实际候选轮数  " + "，".join(f"{n}轮 {k}股" for n, k in sorted(hist.items())))
    lines.extend(f"{REASON[k]}  {n}股" for k, n in reasons.most_common())
    lines.append("同股可有多个原因。判清仅表示本规则下整段有明确选择，无法据此估计真实准确率。")
    report = "\n".join(lines) + "\n"
    (out / "diagnosis.txt").write_text(report, encoding="utf-8")
    with (out / "unresolved.txt").open("w", encoding="utf-8") as stream:
        for r in pending:
            stream.write(f"股票 {r['stock_id']}  {r['reason_cn']}。\n")
            if r["rows"]:
                stream.write(f"  可先看 {r['example_time']}，原文件第 {r['example_record']} 条。"
                             f"初选全量 {r['proposed_full']} 个，其中判清 {r['clear_full']} 个。")
                if r["other_possible_full"]:
                    stream.write(f"初选以外另有 {r['other_possible_full']} 个时刻也可能是全量。")
                stream.write("\n")
        if not pending:
            stream.write("所有股票都已在当前规则下判清。\n")
    print(report, end="")


def writer(stream, header):
    w = csv.writer(stream)
    w.writerow(header.split())
    return w


def run(path, out=None, stock=None, regular_ms=800, full_ms=3000, neighbors=4, margin=0.05,
        edge_margin=0.5, chunk_size=200000):
    settings = Settings(regular_ms, full_ms, neighbors, margin, edge_margin)
    if chunk_size < 1:
        raise ValueError("chunk-size must be positive")
    names, frame = A.read_source(path, chunk_size)
    if stock is not None:
        if stock not in names:
            raise ValueError(f"Unknown stock_id {stock}")
        names = [stock]
        frame = frame[frame.stock_id == stock]
    folder = "am" if stock is None else f"stock_{stock}"
    source = "from_labels" if path.name == "labels.csv.gz" else path.stem
    out = out or Path("results/93_shanghai_morning_refresh") / source / folder
    if path.resolve() in {(out / f).resolve() for f in
                          ("labels.csv.gz", "pairs.csv.gz", "full_times.csv", "review.csv",
                           "by_stock.csv", "unresolved_stocks.csv")}:
        raise ValueError("Choose an output directory that does not overwrite the input")
    out.mkdir(parents=True, exist_ok=True)
    ns = frame.ns.to_numpy()
    ids = frame.stock_id.to_numpy()
    records = frame.index.to_numpy() + 2
    keep = np.flatnonzero((ns >= OPEN) & (ns < CLOSE))
    order = keep[np.lexsort((records[keep], ns[keep], ids[keep]))]
    stocks, first = np.unique(ids[order], return_index=True)
    positions = dict(zip(stocks, np.split(order, first[1:])))
    rows = []
    with gzip.open(out / "labels.csv.gz", "wt", encoding="utf-8", newline="", compresslevel=1) as f, \
            gzip.open(out / "pairs.csv.gz", "wt", encoding="utf-8", newline="", compresslevel=1) as p, \
            (out / "full_times.csv").open("w", encoding="utf-8-sig", newline="") as g, \
            (out / "review.csv").open("w", encoding="utf-8-sig", newline="") as h:
        labels = writer(f, "stock_id session csv_record time proposal label full_time status "
                           "prev_3s_strength next_3s_strength margin")
        pairs = writer(p, "stock_id left_record right_record left_time right_time gap_ms "
                          "left_3s_strength right_3s_strength decision")
        events = writer(g, "stock_id time status stock_solved csv_records prev_gap_s margin")
        review = writer(h, "stock_id time csv_records proposal margin prev_time next_time reason_cn")
        for s in names:
            ix = positions.get(s, order[:0])
            rows.append(analyze_stock(s, ns[ix], records[ix].tolist(), settings, labels, pairs, events, review))
    if sum(row["rows"] for row in rows) != len(keep):
        raise AssertionError("Morning input and output counts differ")
    summarize(rows, settings, out)
    print(f"Saved to {out}")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, default=Path("../data/3.csv"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--stock", type=int)
    parser.add_argument("--regular-ms", type=int, default=800, help="Tolerance for one 3s step")
    parser.add_argument("--full-ms", type=int, default=3000, help="Tolerance for one 30s gap")
    parser.add_argument("--neighbors", type=int, default=4, help="Direct 3s links per direction")
    parser.add_argument("--margin", type=float, default=0.05, help="Flag alternatives within this score")
    parser.add_argument("--edge-margin", type=float, default=0.5, help="Margin at session boundaries")
    parser.add_argument("--chunk-size", type=int, default=200000)
    try:
        run(**vars(parser.parse_args()))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
