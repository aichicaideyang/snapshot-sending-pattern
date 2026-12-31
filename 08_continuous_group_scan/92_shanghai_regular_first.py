"""Follow each stock's observed 3-second updates. Audit all remaining prints as full candidates."""

import argparse
import csv
import gzip
import importlib
from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


# Only reuse the input reader and time constants. No old candidates, votes or groups.
V = importlib.import_module("89_shanghai_stock_phases")
STEP, MS, PERIOD, SECOND = V.S.STEP, V.MS, V.PERIOD, V.SECOND
SESSIONS = V.SESSIONS
# A full event can deviate by 3s in either direction, hence consecutive
# full intervals can deviate by up to 6s. This is a diagnostic assumption.
FULL_GAP_MS = 6000
REGULAR, FULL, EITHER = 1, 2, 3
FIT = {REGULAR: "regular", FULL: "full", EITHER: "either"}
FIELDS = ["stock_id", "session", "csv_record", "time", "proposal", "reverse", "timing_fit", "label", "review",
          "prev_regular_time", "target", "error_ms", "skipped_slots", "choices",
          "chosen_record", "prev_full_gap_s", "next_full_gap_s", "swap_records"]
REASONS = {
    "no_seed": "没有直接的3秒匹配",
    "weak_seed": "只有一次直接的3秒匹配",
    "same_time": "同股同刻多条",
    "tie": "窗口内最近距离并列",
    "direction": "正推和倒推不一致",
    "no_full": "未剩下全量候选，无法核对全量节奏",
    "single_full": "仅剩一条全量候选",
    "full_gap": "相邻全量候选间隔异常",
    "either": "两种身份都有符合节奏的分法",
    "conflict": "符合节奏的分法均与正推相反",
    "break": "前后无法按两种节奏连续解释，核查分段处",
    "swap": "与另一条互换后，附近可查的间隔仍符合容差",
}


@dataclass
class Audit:
    path: list
    chosen: set
    backward: set
    full: list
    flags: list
    prev_gap: dict
    next_gap: dict
    direct: int
    bad_gaps: int
    swaps: dict
    options: list
    breaks: list


def stamp(ns):
    text = V.S.stamp(ns)
    return text[:12] + text[12:].rstrip("0")


def successor(t, i, tol):
    """First occupied 3s window after t[i]. The closest print wins, including either boundary."""
    target = t[i] + STEP
    left = bisect_left(t, target - tol, i + 1)
    while left < len(t):
        if t[left] > target + tol:
            # Jump past empty windows without changing the observed clock.
            target += ((t[left] - target - tol + STEP - 1) // STEP) * STEP
            left = bisect_left(t, target - tol, left)
            continue
        right = bisect_right(t, target + tol, left)
        winner = left if right == left + 1 else min(range(left, right), key=lambda j: abs(t[j] - target))
        return winner, target, left, right
    return None


def walk(t, tol):
    """Select a start by comparing deterministic nearest-neighbor walks from every print."""
    n = len(t)
    if not n:
        return [], set(), 0
    links = [None] * n
    scores = [(0, 0, 0)] * n
    for i in range(n - 1, -1, -1):
        link = links[i] = successor(t, i, tol)
        if link is not None:
            j, target, _, _ = link
            direct, total, negative_error = scores[j]
            scores[i] = (direct + int(target == t[i] + STEP), total + 1,
                         negative_error - abs(t[j] - target))
    seed = max(range(n), key=scores.__getitem__)
    support = scores[seed][0]
    if not support:
        return [], set(), 0
    path, ties = [(seed, t[seed], seed, seed + 1)], set()
    i = seed
    while links[i] is not None:
        link = links[i]
        path.append(link)
        i, target, left, right = link
        if right - left > 1:
            tied = [p for p in range(left, right) if abs(t[p] - target) == abs(t[i] - target)]
            if len(tied) > 1:
                ties.update(tied)
    return path, ties, support


def timing_options(t, tol, gap_tol):
    """All per-row roles compatible with local cadence, without a nearest-wins assumption.

    Each state remembers only the last regular and full indices. Merge identical
    states, but retain their predecessors to discard dead ends on the way back.
    A break starts a separate diagnostic block, never a new greedy prediction.
    """
    low, high = PERIOD - gap_tol, PERIOD + gap_tol
    start, states = 0, {(-1, -1)}
    layers, breaks = [], []
    for i, now in enumerate(t):
        layer = {}
        for state in states:
            r, f = state
            age = now - t[f if f >= 0 else start]
            if age > high:
                continue
            if f < 0 or age >= low:
                layer.setdefault((r, i), []).append(state)
            delta = now - t[r] if r >= 0 else STEP
            if delta >= STEP - tol and abs((delta + STEP // 2) % STEP - STEP // 2) <= tol:
                layer.setdefault((i, f), []).append(state)
        if not layer:
            breaks.append(i)
            start = i
            layer = {(i, -1): [], (-1, i): []}
        layers.append(layer)
        states = layer

    options = [0] * len(t)
    live = set()
    for i in range(len(t) - 1, -1, -1):
        parents = set()
        # Empty at the end of the file or just before a break. All states
        # at that block's last record are valid endpoints.
        for state in live or layers[i]:
            options[i] |= REGULAR if state[0] == i else FULL
            parents.update(layers[i][state])
        live = parents
    return options, breaks


def local_swaps(t, path, residual, flags, tol, gap_tol):
    """Show concrete one-for-one alternatives, keeping other proposals fixed."""
    swaps = {}
    regular = [move[0] for move in path]
    for pos, f in enumerate(residual):
        # Can f take a nearby regular slot while its winner takes f's
        # place between the same full neighbors? Preserve the skipped slots.
        before = residual[pos-1] if pos else None
        after = residual[pos+1] if pos+1 < len(residual) else None
        p = bisect_left(regular, f)
        for k in (p-1, p):
            if not 0 <= k < len(path):
                continue
            r, target, _, _ = path[k]
            if k and abs(t[f] - target) > tol:
                continue
            if k+1 < len(path):
                next_r, next_target, _, _ = path[k+1]
                if abs(t[next_r] - (t[f] + next_target - t[r])) > tol:
                    continue
            if before is not None and abs(t[r] - t[before] - PERIOD) > gap_tol:
                continue
            if after is not None and abs(t[after] - t[r] - PERIOD) > gap_tol:
                continue
            for i, j in ((r, f), (f, r)):
                if i not in swaps:
                    flags[i].append("swap")
                    swaps[i] = []
                swaps[i].append(j)

    return swaps


def classify(t, tol, gap_tol):
    """Forward labels are frozen before checking the opposite direction and the 30s gaps."""
    n = len(t)
    path, ties, support = walk(t, tol)
    chosen = {move[0] for move in path}
    residual = [i for i in range(n) if i not in chosen] if path else []
    back, reverse_ties, reverse_support = walk([-x for x in reversed(t)], tol)
    backward = {n - 1 - move[0] for move in back}
    ties.update(n - 1 - i for i in reverse_ties)
    flags = [[] for _ in t]
    if support < 2 or reverse_support < 2:
        for f in flags:
            f.append("no_seed" if not support or not reverse_support else "weak_seed")
    for i in range(n):
        if (i and t[i-1] == t[i]) or (i+1 < n and t[i+1] == t[i]):
            flags[i].append("same_time")
        if i in ties:
            flags[i].append("tie")
        if path and back and (i in chosen) != (i in backward):
            flags[i].append("direction")
    previous, following = {}, {}
    bad_gaps = 0
    if path and not residual:
        for row in flags:
            row.append("no_full")
    elif len(residual) == 1:
        flags[residual[0]].append("single_full")
    for a, b in zip(residual, residual[1:]):
        gap = t[b] - t[a]
        previous[b] = following[a] = gap / SECOND
        if abs(gap - PERIOD) > gap_tol:
            bad_gaps += 1
            for i in (a, b):
                if "full_gap" not in flags[i]:
                    flags[i].append("full_gap")
    options, breaks = timing_options(t, tol, gap_tol)
    for i, mask in enumerate(options):
        if mask == EITHER:
            flags[i].append("either")
        elif path and (mask == REGULAR) != (i in chosen):
            flags[i].append("conflict")
    for i in breaks:
        for j in (i-1, i):
            if "break" not in flags[j]:
                flags[j].append("break")
    swaps = local_swaps(t, path, residual, flags, tol, gap_tol)
    return Audit(path, chosen, backward, residual, flags, previous, following,
                 support, bad_gaps, swaps, options, breaks)


def proposal(i, selected):
    if not selected:
        return "uncertain"
    return "regular" if i in selected else "full"


def audit_stock(stock, part, t, records, tol, gap_tol, labels, review, examples):
    result = classify(t, tol, gap_tol)
    path, chosen, full, flags = result.path, result.chosen, result.full, result.flags
    stamps = [stamp(x) for x in t]
    detail = {}
    skipped = multiple = 0
    for prior, step in zip(path, path[1:]):
        i, target, left, right = step
        last = prior[0]
        missed = (target - t[last]) // STEP - 1
        skipped += missed
        multiple += int(right-left > 1)
        prediction = stamp(target)
        for j in range(left, right):
            detail[j] = [stamps[last], prediction, (t[j]-target)/MS, missed, right-left, records[i]]
    for i, time in enumerate(stamps):
        kind = proposal(i, chosen)
        row = [stock, part, records[i], time, kind, proposal(i, result.backward), FIT[result.options[i]],
               "uncertain" if flags[i] else kind, "|".join(flags[i])]
        row.extend(detail.get(i, [""]*6))
        row.extend([result.prev_gap.get(i, ""), result.next_gap.get(i, ""),
                    "|".join(str(records[j]) for j in result.swaps.get(i, ()))])
        labels.writerow(row)
        if flags[i]:
            review.writerow(row + ["、".join(REASONS[k] for k in flags[i]),
                                   stamps[i-1] if i else "", stamps[i+1] if i+1 < len(t) else ""])
            # Show a few actual predictions without asking readers to join two CSVs.
            if i in detail and i in result.backward and kind == "regular":
                prior, target, error, _, choices, _ = detail[i]
                case = next((k for k in ("swap", "conflict", "either") if k in flags[i]), None)
                if case and (part, case) not in examples:
                    title = "上午" if part == "am" else "下午"
                    text = (f"{title} 股票 {stock}，原文件第 {records[i]} 条\n"
                            f"上一条常规候选 {prior}，预测 {target}。窗口里有 {choices} 条，"
                            f"正推和倒推都选了 {time}，偏差 {error:+g}ms。\n{REASONS[case]}。")
                    if case == "swap":
                        other = result.swaps[i][0]
                        text += f"可对照第 {records[other]} 条 {stamps[other]}。"
                    examples[part, case] = text
    counts = Counter(k for row in flags for k in row)
    start, end = SESSIONS[part]
    expected = (end - start) // PERIOD
    complete = (len(full) == expected and not result.bad_gaps
                and t[full[0]] - start < PERIOD + gap_tol and end - t[full[-1]] <= PERIOD + gap_tol)
    flagged = sum(bool(f) for f in flags)
    pending_regular = sum(bool(flags[i]) for i in chosen)
    pending_full = sum(bool(flags[i]) for i in full)
    return dict(stock_id=stock, session=part, rows=len(t), regular=len(chosen), full=len(full),
                no_seed_rows=0 if path else len(t), review_rows=flagged,
                regular_unflagged=len(chosen)-pending_regular, full_unflagged=len(full)-pending_full,
                expected_full=expected, full_minus_expected=len(full)-expected if path else "",
                seed=stamps[path[0][0]] if path else "", direct_steps=result.direct, skipped_slots=skipped,
                multi_windows=multiple, tie_rows=counts["tie"], duplicate_rows=counts["same_time"],
                direction_rows=counts["direction"], swap_rows=counts["swap"],
                either_rows=counts["either"], conflict_rows=counts["conflict"], timing_breaks=len(result.breaks),
                bad_full_gaps=result.bad_gaps, full_complete=int(complete),
                passed=int(complete and not flagged))


def report(rows, total_stocks, outside, tol_ms, full_tol_ms):
    lines = [f"常规预测  3秒±{tol_ms}ms  全量间隔核查  30秒±{full_tol_ms}ms",
             "先按正推二分，再另列待查。未发现冲突不代表已验证真实触发原因。"]
    for part, title in (("am", "上午"), ("pm", "下午")):
        half = [r for r in rows if r["session"] == part]
        def count(key):
            return sum(r[key] for r in half)
        n = len(half)
        total, pending = count("rows"), count("review_rows")
        pct = f"{pending / total:.3%}" if total else "无记录"
        lines.append(f"{title}  有记录={n}股  常规候选={count('regular')}  剩余全量候选={count('full')}  "
                     f"无3秒起点={sum(not r['seed'] for r in half)}股/{count('no_seed_rows')}条")
        lines.append(f"  核查后  常规={count('regular_unflagged')}  全量={count('full_unflagged')}  "
                     f"待查={pending}/{total}（{pct}）")
        lines.append(f"  多候选窗口={count('multi_windows')}  等距并列={count('tie_rows')}条  "
                     f"同刻重复={count('duplicate_rows')}条  正反不一致={count('direction_rows')}条")
        lines.append(f"  两种身份都可行={count('either_rows')}条  局部可互换={count('swap_rows')}条  "
                     f"节奏与正推冲突={count('conflict_rows')}条  节奏中断={count('timing_breaks')}处")
        lines.append(f"  全量轮数符合预期={sum(r['full_minus_expected']==0 for r in half)}/{n}股  "
                     f"轮数和节奏均符合={count('full_complete')}/{n}股  且逐条无待查={count('passed')}/{n}股")
    observed = Counter(r["stock_id"] for r in rows)
    pending = {r["stock_id"] for r in rows if r["review_rows"]}
    passed = Counter(r["stock_id"] for r in rows if r["passed"])
    lines.append(f"连续竞价有记录={len(observed)}/{total_stocks}股  逐条无待查={len(observed)-len(pending)}股  "
                 f"有待查记录={len(pending)}股  连续竞价外={outside}条")
    lines.append(f"两段均无待查且全量轮数、节奏均符合={sum(x == 2 for x in passed.values())}/"
                 f"{sum(x == 2 for x in observed.values())}股（分母为上午下午都有记录的股票）")
    return "\n".join(lines) + "\n"


def read_source(path, chunk_size):
    """A complete 90 export preserves raw times, including duplicates. Ignore its decisions."""
    names, frame = V.read_times(path, chunk_size, include_outside=True)
    if {"csv_record", "label", "session"}.issubset(pd.read_csv(path, nrows=0).columns):
        source = pd.read_csv(path, usecols=["csv_record"], dtype="int64").csv_record
        if (source < 2).any() or not source.is_unique:
            raise ValueError("Expected unique original csv_record numbers starting at 2 or higher")
        frame.index = source.to_numpy() - 2
    return names, frame


def run(path, out=None, stock=None, tol_ms=800, full_tol_ms=FULL_GAP_MS, chunk_size=200000):
    if not 0 <= tol_ms < 1500 or not 0 <= full_tol_ms < 30000 or chunk_size < 1:
        raise ValueError("Use tol-ms 0..1499, full-tol-ms 0..29999 and positive chunk-size")
    names, frame = read_source(path, chunk_size)
    if stock is not None:
        if stock not in names:
            raise ValueError(f"Unknown stock_id {stock}")
        frame = frame[frame.stock_id == stock]
        names = [stock]
    scope = "continuous" if stock is None else f"stock_{stock}"
    source = "from_90" if path.name == "labels.csv.gz" else path.stem
    out = out or Path("results/92_shanghai_regular_first") / source / scope
    if (out / "labels.csv.gz").resolve() == path.resolve():
        raise ValueError("Choose an output folder that does not overwrite the input labels")
    out.mkdir(parents=True, exist_ok=True)
    rows, examples = [], {}
    ns = frame.ns.to_numpy()
    ids = frame.stock_id.to_numpy()
    records = frame.index.to_numpy() + 2
    outside = np.ones(len(frame), dtype=bool)
    with gzip.open(out / "labels.csv.gz", "wt", encoding="utf-8", newline="", compresslevel=1) as f:
        labels = csv.writer(f)
        labels.writerow(FIELDS)
        for part, (start, end) in SESSIONS.items():
            ix = np.flatnonzero((ns >= start) & (ns < end))
            outside[ix] = False
            order = ix[np.lexsort((records[ix], ns[ix], ids[ix]))]
            stocks, first = np.unique(ids[order], return_index=True)
            with (out / f"{part}_review.csv").open("w", encoding="utf-8-sig", newline="") as audit:
                review = csv.writer(audit)
                review.writerow(FIELDS + ["reason_cn", "prev_time", "next_time"])
                for s, positions in zip(stocks, np.split(order, first[1:])):
                    rows.append(audit_stock(int(s), part, ns[positions].tolist(), records[positions].tolist(),
                                            tol_ms * MS, full_tol_ms * MS, labels, review, examples))
        for i in np.flatnonzero(outside):
            labels.writerow([ids[i], "outside", records[i], stamp(ns[i]), "outside", "", "", "outside"]
                            + [""]*(len(FIELDS)-8))
    if sum(r["rows"] for r in rows) + int(outside.sum()) != len(frame):
        raise AssertionError("Input and output counts differ")
    fields = list(rows[0]) if rows else ["stock_id", "session", "rows", "regular", "full"]
    rows.sort(key=lambda r: (r["stock_id"], r["session"]))
    V.write_csv(out / "by_stock.csv", fields, ([r[k] for k in fields] for r in rows))
    pending = sorted((r for r in rows if r["review_rows"]), key=lambda r: -r["review_rows"])
    V.write_csv(out / "review_stocks.csv", fields, ([r[k] for k in fields] for r in pending))
    text = report(rows, len(names), int(outside.sum()), tol_ms, full_tol_ms)
    (out / "diagnosis.txt").write_text(text, encoding="utf-8")
    preview = "\n\n".join(examples.values()) or "未找到正反均选为常规且存在节奏歧义或冲突的示例。"
    (out / "examples.txt").write_text(preview + "\n", encoding="utf-8")
    print(text, end="")
    print(f"Saved to {out}")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, default=Path("../data/3.csv"))
    parser.add_argument("--stock", type=int)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--tol-ms", type=int, default=800, help="Regular prediction tolerance (800ms)")
    parser.add_argument("--full-tol-ms", type=int, default=FULL_GAP_MS, help="Diagnostic 30s gap tolerance (6000ms)")
    parser.add_argument("--chunk-size", type=int, default=200000)
    try:
        run(**vars(parser.parse_args()))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
