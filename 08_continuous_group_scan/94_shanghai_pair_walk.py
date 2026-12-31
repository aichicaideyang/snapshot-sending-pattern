"""Inspect morning doublets first, then walk 30 seconds at a time from an observed full print."""

import argparse
import csv
import gzip
import importlib
from bisect import bisect_left, bisect_right
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np


A = importlib.import_module("92_shanghai_regular_first")
OPEN, CLOSE = A.SESSIONS["am"]
STEP, PERIOD, MS, SECOND = A.STEP, A.PERIOD, A.MS, A.SECOND
stamp = A.stamp


@dataclass(frozen=True)
class Evidence:
    before: int
    after: int
    aligned: bool
    carry: bool

    @property
    def error(self):
        return abs(self.before) + abs(self.after)

    def fits(self, near):
        return self.aligned and max(abs(self.before), abs(self.after)) <= near


@dataclass(frozen=True)
class Pair:
    index: int
    left: Optional[Evidence]
    right: Optional[Evidence]
    regular: Optional[int]
    full: Optional[int]
    reason: str
    tight: bool = False


def offset(a, b, near):
    """Test whole seconds first. Allow a small fractional carry across a second boundary."""
    seconds = b // SECOND - a // SECOND
    millis = b % SECOND - a % SECOND
    if seconds > 0 and seconds % 3 == 0:
        return millis, True, False
    nearest = (b - a + STEP // 2) // STEP
    error = b - a - nearest * STEP
    if nearest > 0 and abs(error) <= near:
        return error, True, True
    return millis, False, False


def measure(prev, x, following, near):
    a, ok1, carry1 = offset(prev, x, near)
    b, ok2, carry2 = offset(x, following, near)
    return Evidence(a, b, ok1 and ok2, carry1 or carry2)


def compare(t, i, near):
    """For P,A,B,N, compare both A and B to the same P and N, never to each other."""
    if t[i] == t[i + 1]:
        return Pair(i, None, None, None, None, "duplicate")
    if not i or i + 2 == len(t):
        return Pair(i, None, None, None, None, "edge")
    if t[i-1] == t[i] or t[i+1] == t[i+2]:
        return Pair(i, None, None, None, None, "duplicate")

    left = measure(t[i-1], t[i], t[i+2], near)
    right = measure(t[i-1], t[i+1], t[i+2], near)
    if left.aligned != right.aligned:
        regular, why = (i if left.aligned else i + 1), "seconds"
    elif not left.aligned:
        return Pair(i, left, right, None, None, "no_phase")
    elif left.error == right.error:
        return Pair(i, left, right, None, None, "tie")
    else:
        regular, why = (i if left.error < right.error else i + 1), "millis"
    e = left if regular == i else right
    return Pair(i, left, right, regular, i + 1 if regular == i else i, why, e.fits(near))


@dataclass
class Step:
    direction: int
    source: Optional[int]
    target: int
    candidates: tuple
    checked: tuple
    chosen: Optional[int]
    reason: str


def advance(t, source, direction, band, near, pairs):
    """Choose solely by absolute time error from the previous full print +/- 30s."""
    target = t[source] + direction * PERIOD
    if not OPEN <= target < CLOSE:
        return None
    lo, hi = bisect_left(t, target - band), bisect_right(t, target + band)
    candidates = tuple(sorted(range(lo, hi), key=lambda i: (abs(t[i] - target), i)))
    if not candidates:
        return Step(direction, source, target, (), (), None, "empty")
    winner = candidates[0]
    checked = ()
    if len(candidates) > 1:
        second = candidates[1]
        if abs(t[winner] - target) == abs(t[second] - target):
            return Step(direction, source, target, candidates, (), None, "distance_tie")
        # The pair comparison is evidence for caution.txt only. It cannot
        # overrule the winner or change the source of the following step.
        i, j = sorted((winner, second))
        if j == i + 1 and t[j] - t[i] < STEP - near:
            checked = (pairs.get(i) or compare(t, i, near),)
    return Step(direction, source, target, candidates, checked, winner, "nearest")


@dataclass
class Walk:
    pairs: dict
    seed: Optional[Pair]
    steps: list
    issues: list


def anchor(pair, t):
    return Step(0, None, t[pair.full], (pair.index, pair.index + 1), (pair,), pair.full, pair.reason)


def walk(t, near=20 * MS, band=3000 * MS):
    """Use an interior seed. Never use an unresolved record for the next forecast."""
    if not (0 <= near < STEP // 2 and 0 <= band < PERIOD // 2):
        raise ValueError("Use near-ms 0..1499 and full-ms 0..14999")
    pairs = {i: compare(t, i, near) for i in range(len(t) - 1) if t[i + 1] - t[i] < STEP}
    seeds = [p for i, p in pairs.items() if p.full is not None and t[i + 1] - t[i] < STEP - near]
    if not seeds:
        why = "no_seed" if pairs else "no_pair" if t else "no_am"
        return Walk(pairs, None, [], [why])
    middle = (OPEN + CLOSE) // 2
    # Avoid starting with two equally plausible regular prints if a clearer pair exists.
    seed = min(seeds, key=lambda p: (not p.tight, p.left.fits(near) and p.right.fits(near),
                                     abs(t[p.full] - middle), p.index))
    steps = [anchor(seed, t)]
    issues = []
    for direction in (-1, 1):
        source = seed.full
        remaining = iter(seeds if direction > 0 else reversed(seeds))
        while True:
            step = advance(t, source, direction, band, near, pairs)
            if step is None:
                break
            steps.append(step)
            if step.chosen is not None:
                source = step.chosen
                continue
            issues.append(step.reason)
            # Leave the failed window open for inspection and start afresh
            # only if an independently resolved pair is beyond that window.
            restart = next((p for p in remaining if p.tight and
                            direction * (t[p.index if direction > 0 else p.index+1] - step.target) > band),
                           None)
            if restart is None:
                break
            steps.append(anchor(restart, t))
            source = restart.full
    return Walk(pairs, seed, steps, issues)


REASONS = {
    "no_am": "没有上午记录",
    "no_pair": "没有相邻间隔小于3秒的记录",
    "no_seed": "近邻中没有能确定全量起点的记录对",
    "near_step": "两条本身约隔3秒，可能均为常规，未用作起点",
    "duplicate": "同一行情时刻有两条记录，原始行无法区分",
    "edge": "候选之外缺少前一条或后一条",
    "no_phase": "两条的秒位都无法同时对上前后参考",
    "tie": "两条均符合秒位，毫秒差也打平",
    "distance_tie": "多条记录到预测时刻的绝对时间差并列最小",
    "nearest_regular": "距离最近的记录也符合常规节奏，仍按距离选为全量",
    "empty": "预测窗口没有记录，列出窗口前后最近的原始行",
    "both_near": "两条都很接近常规节奏",
    "far": "选中的常规与至少一边的毫秒差超过参考范围",
    "reference": "参考行也被选为全量",
    "single_regular": "窗口内只有一条，但它也符合前后常规节奏",
}
DIRECTION = {-1: "倒推", 0: "起点", 1: "正推"}


def caution(step, t, full, near):
    """Flag competing evidence without changing the selected record."""
    i = step.chosen
    if (not step.checked and 0 < i < len(t)-1 and i-1 not in full and i+1 not in full
            and measure(t[i-1], t[i], t[i+1], near).fits(near)):
        return "single_regular" if len(step.candidates) == 1 else "nearest_regular"
    for pair in step.checked:
        if pair.full is None:
            return pair.reason
        if pair.regular == step.chosen:
            return "nearest_regular"
        i = pair.index
        if i - 1 in full or i + 2 in full:
            return "reference"
        if not pair.tight:
            return "far"
        if pair.left.fits(near) and pair.right.fits(near):
            return "both_near"
    return ""


def pair_values(pair, times, records):
    def identity(i):
        return [records[i], times[i]] if 0 <= i < len(times) else ["", ""]

    def details(e):
        return ([int(e.aligned), e.before / MS, e.after / MS, int(e.carry)]
                if e else [""] * 4)

    i = pair.index
    return (identity(i-1) + identity(i) + details(pair.left) + identity(i+1) + details(pair.right)
            + identity(i+2) + [pair.reason, records[pair.regular] if pair.regular is not None else "",
                               records[pair.full] if pair.full is not None else ""])


def example(stock, step, why, status, t, times, records, streams):
    """Keep the exact comparison evidence next to every undecided or fragile choice."""
    def show(i):
        if i is None or not 0 <= i < len(t):
            return "无"
        return f"第{records[i]}条 {times[i]}"

    def describe(i, e):
        if not e:
            return show(i)
        phase = "符合" if e.aligned else "不符合"
        carry = "，跨秒" if e.carry else ""
        return (f"{show(i)}，秒位{phase}{carry}，与前后毫秒差 "
                f"{abs(e.before)/MS:g} / {abs(e.after)/MS:g} ms，合计 {e.error/MS:g} ms")

    file = streams[status]
    title = DIRECTION[step.direction]
    target = stamp(step.target) if step.source is not None else ""
    file.write(f"股票 {stock} · {title} · {REASONS[why]}\n")
    if step.source is not None:
        file.write(f"  上一全量 {show(step.source)}，预测 {target}\n")
    if why == "no_pair" and len(step.candidates) == 2:
        a, b = step.candidates
        file.write(f"  最短间隔 {(t[b]-t[a])/MS:g} ms，{show(a)}，{show(b)}\n")
    elif step.source is not None and step.candidates:
        for i in step.candidates:
            delta = f"{abs(t[i]-step.target)/MS:.6f}".rstrip("0").rstrip(".")
            file.write(f"  候选 {show(i)}，距预测 {delta} ms\n")
    elif step.candidates:
        file.write("  候选 " + "，".join(show(i) for i in step.candidates) + "\n")
    if step.chosen is not None:
        file.write(f"  规则选出的全量为 {show(step.chosen)}\n")
    if why in ("single_regular", "nearest_regular") and not step.checked:
        i = step.chosen
        file.write(f"  前  {show(i-1)}\n  后  {show(i+1)}\n")
    closest = "|".join(str(records[i]) for i in step.candidates)
    if why == "empty":
        j = bisect_left(t, step.target)
        file.write(f"  附近 {show(j-1)}，{show(j)}\n")
        closest = "|".join(str(records[i]) for i in (j-1, j) if 0 <= i < len(t))
    for pair in step.checked:
        i = pair.index
        file.write(f"  前  {show(i-1)}\n  A   {describe(i, pair.left)}\n"
                   f"  B   {describe(i+1, pair.right)}\n  后  {show(i+2)}\n")
        if pair.regular is not None and why != "near_step":
            file.write(f"  仅按前后节奏推断，常规为 {show(pair.regular)}，全量为 {show(pair.full)}\n")
    file.write("\n")
    for pair in step.checked or (None,):
        streams["review_csv"].writerow([
            stock, status, title, why, REASONS[why],
            records[step.source] if step.source is not None else "", target, closest,
            records[step.chosen] if step.chosen is not None else "",
            *(pair_values(pair, times, records) if pair else [""] * len(PAIR_FIELDS))])


def unseeded(stock, t, times, records, walk, near, streams):
    """For stocks outside the doublet case, show a concrete example without assigning a label."""
    if not walk.pairs:
        closest = min(range(len(t)-1), key=lambda j: t[j+1]-t[j], default=None)
        rows = tuple(range(len(t))) if closest is None else (closest, closest+1)
        problem = Step(0, None, 0, rows, (), None, walk.issues[0])
        example(stock, problem, problem.reason, "review", t, times, records, streams)
        return 1
    short = [p for i, p in walk.pairs.items() if t[i+1]-t[i] < STEP-near]
    cases = short or [next(iter(walk.pairs.values()))]
    for pair in cases:
        i = pair.index
        problem = Step(0, None, 0, (i, i+1), (pair,), None, pair.reason if short else "near_step")
        example(stock, problem, problem.reason, "review", t, times, records, streams)
    return len(cases)


def analyze(stock, t, records, near, band, streams):
    trace = walk(t, near, band)
    times = [stamp(x) for x in t]
    for i, pair in trace.pairs.items():
        gap = t[i+1] - t[i]
        eligible = pair.full is not None and gap < STEP - near
        streams["pairs"].writerow([stock, gap / MS, int(eligible), *pair_values(pair, times, records)])
    full = {x.chosen for x in trace.steps if x.chosen is not None}
    notes, blocked = {}, 0
    roles = {}
    if not trace.seed:
        blocked = unseeded(stock, t, times, records, trace, near, streams)
    for step in trace.steps:
        i = step.chosen
        if i is None:
            example(stock, step, step.reason, "review", t, times, records, streams)
            for j in step.candidates:
                roles[j] = ("uncertain", step.reason, "review")
            blocked += 1
        else:
            why = caution(step, t, full, near)
            roles[i] = ("full", step.reason, why)
            for pair in step.checked:
                # Do not let a conflicting local vote overwrite the nearest full.
                other = pair.index + 1 if i == pair.index else pair.index
                if other not in full:
                    roles[other] = ("regular", step.reason, why)
            if why:
                notes[i] = why
                example(stock, step, why, "caution", t, times, records, streams)
        s = step.source
        streams["walk"].writerow([
            stock, DIRECTION[step.direction], records[s] if s is not None else "",
            times[s] if s is not None else "", stamp(step.target) if s is not None else "",
            "|".join(str(records[j]) for j in step.candidates),
            "|".join(times[j] for j in step.candidates),
            "|".join(str(abs(t[j]-step.target)/MS) for j in step.candidates) if s is not None else "",
            records[i] if i is not None else "", times[i] if i is not None else "",
            (t[i] - step.target) / MS if i is not None and s is not None else "",
            step.reason, notes.get(i, "")])
    complete = int(not trace.issues)
    # A broken walk leaves unvisited prints unclassified.
    other = ("regular", "remainder", "") if complete else ("uncertain", "untraced", "")
    for i, record in enumerate(records):
        role, basis, flag = roles.get(i, other)
        label = "uncertain" if flag else role
        streams["labels"].writerow([stock, "am", record, times[i], role, label, basis, flag, complete])
    last = None
    for i in sorted(full):
        streams["full"].writerow([stock, records[i], times[i], complete, notes.get(i, ""),
                                  (t[i] - t[last]) / SECOND if last is not None else ""])
        last = i
    return dict(stock_id=stock, rows=len(t), close_pairs=len(trace.pairs),
                seed_record=records[trace.seed.full] if trace.seed else "",
                seed_time=times[trace.seed.full] if trace.seed else "",
                multi_windows=sum(s.source is not None and len(s.candidates) > 1 for s in trace.steps),
                distance_ties=trace.issues.count("distance_tie"),
                full_times=len(full), walk_complete=complete, without_warnings=int(complete and not notes),
                review_cases=blocked, caution_cases=len(notes),
                reasons="|".join(dict.fromkeys(trace.issues)))


PAIR_FIELDS = ("prev_record prev_time a_record a_time a_phase a_minus_prev_ms next_minus_a_ms a_carry "
               "b_record b_time b_phase b_minus_prev_ms next_minus_b_ms b_carry next_record next_time "
               "pair_decision regular_record full_record").split()


def outputs(out, stack):
    def create(name, fields=None):
        path = out / name
        if name.endswith(".gz"):
            file = gzip.open(path, "wt", encoding="utf-8", newline="", compresslevel=1)
        else:
            file = path.open("w", encoding="utf-8-sig" if fields else "utf-8", newline="")
        stack.enter_context(file)
        if not fields:
            return file
        writer = csv.writer(file)
        writer.writerow(fields)
        return writer

    return dict(
        review=create("review.txt"), caution=create("caution.txt"),
        labels=create("labels.csv.gz", "stock_id session csv_record time proposal label basis flag "
                      "walk_complete".split()),
        review_csv=create("review.csv", ["stock_id", "status", "direction", "reason", "reason_cn",
                                         "source_record", "target", "nearby_records", "chosen_record", *PAIR_FIELDS]),
        pairs=create("pairs.csv.gz", ["stock_id", "gap_ms", "seed_eligible", *PAIR_FIELDS]),
        walk=create("walk.csv.gz", "stock_id direction source_record source_time target candidate_records "
                    "candidate_times candidate_abs_ms chosen_record chosen_time error_ms decision caution".split()),
        full=create("full_times.csv", "stock_id csv_record time walk_complete caution prev_gap_s".split()))


def summarize(rows, out, near_ms, full_ms):
    active = [r for r in rows if r["rows"]]
    pending = [r for r in rows if not r["walk_complete"]]
    fields = list(rows[0])
    for name, subset in (("by_stock", rows), ("unresolved_stocks", pending)):
        A.V.write_csv(out / f"{name}.csv", fields, ([r[k] for k in fields] for r in subset))

    reasons = Counter(k for r in pending for k in r["reasons"].split("|"))
    started = sum(bool(r["seed_record"]) for r in active)
    finished = sum(r["walk_complete"] for r in active)
    clear = sum(r["without_warnings"] for r in active)
    multi = sum(r["multi_windows"] for r in active)
    ties = sum(r["distance_ties"] for r in active)
    lines = [
        f"上午 [09:30, 11:30)，常规毫秒差参考 {near_ms} ms，相邻全量 30 秒 ± {full_ms} ms。",
        "正推、倒推都取距预测时刻绝对时间差最小的记录。并列最近或窗口为空则待查。",
        f"上午有记录 {len(active)}/{len(rows)} 股，其中有 3 秒内近邻 "
        f"{sum(bool(r['close_pairs']) for r in active)} 股，找到起点 {started} 股。",
        f"多候选预测窗口 {multi} 个，选中唯一最近记录 {multi-ties} 个，并列最近 {ties} 个。",
        f"双向推完 {finished} 股，其中 {clear} 股未触发提醒，{finished-clear} 股有提醒。",
        f"上午有记录但未推完 {len(active)-finished} 股，其中没有起点 {len(active)-started} 股。",
        f"规则选出的全量共 {sum(r['full_times'] for r in active)} 条，包含未推完的部分结果。",
        f"review.txt 有 {sum(r['review_cases'] for r in rows)} 处未决，"
        f"caution.txt 有 {sum(r['caution_cases'] for r in rows)} 处已选但需留意。",
    ]
    lines.extend(f"{REASONS[reason]}  {n} 股" for reason, n in reasons.most_common())
    lines.append("同股可以有多种未决原因。推完只表示每一步都有选择，仍可能选错。表头算第 1 条。")
    report = "\n".join(lines) + "\n"
    (out / "diagnosis.txt").write_text(report, encoding="utf-8")
    print(report, end="")


def run(path, out=None, stock=None, near_ms=20, full_ms=3000, chunk_size=200000):
    if not 0 <= near_ms < 1500 or not 0 <= full_ms < 15000 or chunk_size < 1:
        raise ValueError("Use near-ms 0..1499, full-ms 0..14999 and positive chunk-size")
    folder = "am" if stock is None else f"stock_{stock}"
    source = "from_labels" if path.name == "labels.csv.gz" else path.stem
    out = out or Path("results/94_shanghai_pair_walk") / source / folder
    files = ("diagnosis.txt", "by_stock.csv", "unresolved_stocks.csv", "review.txt", "caution.txt",
             "review.csv", "pairs.csv.gz", "walk.csv.gz", "full_times.csv", "labels.csv.gz")
    if path.resolve() in {(out / f).resolve() for f in files}:
        raise ValueError("Choose an output directory that does not overwrite the input")
    names, frame = A.read_source(path, chunk_size)
    if stock is not None:
        if stock not in names:
            raise ValueError(f"Unknown stock_id {stock}")
        names = [stock]
        frame = frame[frame.stock_id == stock]

    ns = frame.ns.to_numpy()
    ids = frame.stock_id.to_numpy()
    records = frame.index.to_numpy() + 2
    keep = np.flatnonzero((ns >= OPEN) & (ns < CLOSE))
    order = keep[np.lexsort((records[keep], ns[keep], ids[keep]))]
    stocks, first = np.unique(ids[order], return_index=True)
    positions = dict(zip(stocks, np.split(order, first[1:])))
    rows = []
    out.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        streams = outputs(out, stack)
        for s in names:
            ix = positions.get(s, order[:0])
            rows.append(analyze(s, ns[ix].tolist(), records[ix].tolist(),
                                near_ms * MS, full_ms * MS, streams))
        if not any(r["review_cases"] for r in rows):
            streams["review"].write("本次没有未决记录。\n")
        if not any(r["caution_cases"] for r in rows):
            streams["caution"].write("本次没有触发提醒的选择。\n")
    if sum(r["rows"] for r in rows) != len(keep):
        raise AssertionError("Morning input and output counts differ")
    summarize(rows, out, near_ms, full_ms)
    print(f"结果目录 {out}")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, default=Path("../data/3.csv"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--stock", type=int)
    parser.add_argument("--near-ms", type=int, default=20, help="Small regular jitter in milliseconds")
    parser.add_argument("--full-ms", type=int, default=3000, help="Search radius around each +/-30s target")
    parser.add_argument("--chunk-size", type=int, default=200000)
    try:
        run(**vars(parser.parse_args()))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
