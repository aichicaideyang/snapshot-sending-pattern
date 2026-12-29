"""Check repeated exact-time group overlaps, unresolved members and intraday phase drift."""

import argparse
import importlib
from pathlib import Path

import numpy as np
import pandas as pd


CHECK = importlib.import_module("79_shanghai_refresh_check")
BASE = CHECK.BASE
N, M, K = CHECK.N, CHECK.M, CHECK.K
S, P, wrap = CHECK.S, CHECK.P, CHECK.wrap
MIN_COMMON, SUPPORT = 20, .90


def representatives(groups, grid):
    """Each stock gets at most one vote. Missing and multiple votes cannot form a majority."""
    ids = np.unique(groups[groups > 0])
    times = np.full((len(ids), grid.shape[1]), -1, dtype=np.int64)
    for i, g in enumerate(ids):
        members = grid[groups == g]
        # Count each (round, native phase) separately, including two times 1 ns apart.
        row, col = np.nonzero(members >= 0)
        keys, counts = np.unique(col * P + members[row, col], return_counts=True)
        cycle, phase = np.divmod(keys[2 * counts > len(members)], P)
        times[i, cycle] = phase
    return ids, times


def scores(stock, refs):
    common = (refs >= 0) & (stock >= 0)
    n = common.sum(axis=1)
    hits = ((refs == stock) & common).sum(axis=1)
    return hits, n


def passes(hits, n):
    return (n >= MIN_COMMON) & (hits >= SUPPORT * n)


def group_pairs(ids, times):
    """Keep all group pairs, with morning and afternoon evidence in separate columns."""
    related = np.zeros((len(ids), len(ids)), dtype=bool)
    records = []
    for i, g in enumerate(ids):
        h, n = scores(times[i, :N], times[:, :N])
        v, m = scores(times[i, N:], times[:, N:])
        related[i] = passes(h, n)
        for j in range(i + 1, len(ids)):
            records.append([g, ids[j], h[j], n[j], v[j], m[j], related[i, j],
                            passes(v[j], m[j])])
    np.fill_diagonal(related, False)
    columns = ["group_a", "group_b", "am_same", "am_common", "pm_same", "pm_common",
               "am_high", "pm_high"]
    table = pd.DataFrame(records, columns=columns)
    for part in ("am", "pm"):
        common = table[part + "_common"].astype(float)
        table[part + "_rate"] = table[part + "_same"].astype(float) / common.where(common > 0)
    table["both_high"] = table.am_high & table.pm_high
    table.sort_values(["both_high", "pm_rate", "am_rate"], ascending=False, inplace=True)
    return related, table


def separates(stock, refs, best, rivals):
    """Compare every rival on the rounds where the two groups actually separate."""
    if not len(rivals):
        return True, None, None
    other = refs[rivals]
    chosen = refs[best]
    mask = (stock >= 0) & (chosen >= 0) & (other >= 0) & (other != chosen)
    counts = mask.sum(axis=1)
    hits = (mask & (stock == chosen)).sum(axis=1)
    return bool(passes(hits, counts).all()), int(counts.min()), int((counts - hits).max())


def proposals(rows, groups, grid, ids, times, related):
    """Freeze both the proposed ID and its challengers before looking at PM observations."""
    records = []
    for row, group, values in zip(rows, groups, grid):
        rec = dict(stock_id=row["stock_id"], original_id=int(group) or None,
                   checked_id=int(group) or None, status="original" if group else "insufficient")
        records.append(rec)
        if group:
            continue
        hits, common = scores(values[:N], times[:, :N])
        eligible = np.flatnonzero(passes(hits, common))
        rec["am_options"] = "|".join(map(str, ids[eligible]))
        if not len(eligible):
            continue
        # A winner must beat every plausible rival, including a group sharing the same schedule.
        decisions = []
        for best in eligible:
            mask = related[best].copy()
            mask[eligible] = True
            mask[best] = False
            rivals = np.flatnonzero(mask)
            ok, rounds, misses = separates(values[:N], times[:, :N], best, rivals)
            if ok:
                decisions.append((best, rivals, rounds, misses))
        if len(decisions) != 1:
            rec.update(status="ambiguous")
            continue
        best, rivals, rounds, misses = decisions[0]
        rec.update(proposal=ids[best], am_same=hits[best], am_common=common[best],
                   rivals="|".join(map(str, ids[rivals])), am_min_separate=rounds,
                   am_max_misses=misses)
        hit, n = scores(values[N:], times[best:best + 1, N:])
        ok, rounds, misses = separates(values[N:], times[:, N:], best, rivals)
        rec.update(pm_same=hit[0], pm_common=n[0], pm_min_separate=rounds, pm_max_misses=misses)
        if passes(hit[0], n[0]) and ok:
            rec.update(checked_id=ids[best], status="supported")
        else:
            rec.update(status="unconfirmed")
    table = pd.DataFrame(records)
    for col in ["original_id", "checked_id", "proposal", "am_same", "am_common", "pm_same",
                "pm_common", "am_min_separate", "am_max_misses", "pm_min_separate", "pm_max_misses"]:
        table[col] = pd.array(table.get(col, [None] * len(table)), dtype="Int64")
    return table


def center_or_missing(values):
    value = CHECK.center(values)
    return -1 if value is None else value


def drift(rows, grid):
    """One vote per stock with a single candidate. Morning phases remain frozen throughout."""
    ref = np.array([int(r["phase_ns"]) if r["phase_ns"] else -1 for r in rows], dtype=np.int64)
    valid = (grid >= 0) & (ref[:, None] >= 0)
    delta = wrap(grid - ref[:, None])
    shared = np.array([center_or_missing(x[select]) for x, select in zip(delta.T, valid.T)])
    stamps = np.r_[np.arange(*CHECK.AM, P), np.arange(*CHECK.PM, P)]
    trace = pd.DataFrame(dict(time=[BASE.stamp(t)[:8] for t in stamps], stocks=valid.sum(axis=0),
                              center_s=np.nan, p10_s=np.nan, p90_s=np.nan))
    lines = []
    for label, a, b in [("上午", 0, N), ("下午", N, N + M)]:
        col = np.flatnonzero(shared[a:b] >= 0) + a
        if not len(col):
            lines.append(label + "  无共同偏移估计")
            continue
        # Unwrap for display within each session. Never fit a line through the lunch break.
        y = np.r_[wrap(shared[col[0]]), wrap(np.diff(shared[col]))].cumsum() / S
        trace.loc[col, "center_s"] = y
        residuals = []
        for j, level in zip(col, y):
            offsets = wrap(delta[valid[:, j], j] - shared[j]) / S
            trace.loc[j, ["p10_s", "p90_s"]] = level + np.quantile(offsets, [.1, .9])
            residuals.append(abs(offsets))
        slope = np.polyfit(col - a, y, 1)[0] * 1000 if len(y) > 1 else np.nan
        deviations = np.concatenate(residuals)
        lines.append(f"{label}  共同偏移首尾={y[0]:+.3f}/{y[-1]:+.3f}s  "
                     f"拟合趋势={slope:+.2f}ms/轮  同轮偏离≤0.2s={(deviations <= .2).mean():.2%}  "
                     f"≤1s={(deviations <= 1).mean():.2%}")
    # Compare on the same data only. No observation from cycle t enters its prediction.
    early = [CHECK.edge(x[N:N + K]) for x in grid]
    ok = np.array([v is not None for v in early]) & (ref >= 0)
    offsets = np.array([wrap(v - ref[i]) for i, v in enumerate(early) if ok[i]], dtype=np.int64)
    constant = CHECK.center(offsets)
    first = N + K
    prev, now = delta[:, first-1:-1], delta[:, first:]
    prior_shared = shared[first-1:-1]
    mask = (ok[:, None] & valid[:, first-1:-1] & valid[:, first:] & (prior_shared >= 0))
    lines.append(f"13:05后  相邻两轮均可比={BASE.ratio(int(mask.sum()), int(ok.sum()) * (M - K))}")
    if mask.any():
        errors = [None if constant is None else abs(wrap(now - constant))[mask],
                  abs(wrap(now - prior_shared))[mask], abs(wrap(now - prev))[mask]]
        for limit in (S // 5, S):
            values = "/".join("n/a" if e is None else f"{(e <= limit).mean():.2%}" for e in errors)
            lines.append(f"±{limit / S:g}s  固定平移/上轮共同偏移/上轮本股时点={values}")
    return trace, lines


def plot(trace, target):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True, sharey=True)
    for ax, label, frame in zip(axes, ["Morning", "Afternoon"], [trace.iloc[:N], trace.iloc[N:]]):
        x = np.arange(len(frame))
        ax.fill_between(x, frame.p10_s.to_numpy(), frame.p90_s.to_numpy(),
                        color="#a6d9d3", alpha=.65, label="10th–90th percentiles")
        ax.plot(x, frame.center_s.to_numpy(), color="#0c5861", lw=1.6, label="Circular median")
        ax.axhline(0, color="#566575", lw=.7, ls="--")
        ax.set_xticks(x[::40], frame.time.str[:5].iloc[::40])
        ax.set(xlim=(0, len(frame)-1), title=label, xlabel="Cycle start (exchange time)")
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Shift from each stock's morning phase (s)")
    axes[0].legend(loc="best", frameon=False)
    fig.suptitle("Shanghai   |   Candidate refresh timing in successive 30-second cycles")
    fig.savefig(target, dpi=155)
    plt.close(fig)


def run(source, out):
    if source.resolve() == out.resolve():
        raise ValueError("Preserve the script 78 results by choosing another output directory")
    rows, groups, grid, _, _ = CHECK.read(source)
    ids, times = representatives(groups, grid)
    related, pairs = group_pairs(ids, times)
    members = proposals(rows, groups, grid, ids, times, related)
    trace, lines = drift(rows, grid)
    counts = members.status.value_counts().to_dict()
    high = pairs.both_high
    linked = set(pairs.loc[high, "group_a"]) | set(pairs.loc[high, "group_b"])
    lines.extend([
        f"组对  共={len(pairs)}  上午同刻≥90%={pairs.am_high.sum()}  下午≥90%={pairs.pm_high.sum()}  "
        f"两段均≥90%={high.sum()}  涉及组={len(linked)}/{len(ids)}",
        f"原未分股票={int((groups == 0).sum())}  上午唯一建议={members.proposal.count()}  "
        f"下午支持={counts.get('supported', 0)}  未确认={counts.get('unconfirmed', 0)}  "
        f"上午歧义={counts.get('ambiguous', 0)}  证据不足={counts.get('insufficient', 0)}",
        f"保留原分组并计入支持的建议={members.checked_id.count()}/{len(rows)}  未合并任何组。",
    ])
    out.mkdir(parents=True, exist_ok=True)
    members.to_csv(out / "by_stock.csv", index=False)
    pairs.to_csv(out / "group_pairs.csv", index=False)
    trace.to_csv(out / "by_cycle.csv", index=False)
    plot(trace, out / "drift.png")
    report = "\n".join(lines) + "\n"
    (out / "diagnosis.txt").write_text(report, encoding="utf-8")
    print(report, end="")
    print(f"Saved to {out}")
    return members, pairs, trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?", default=CHECK.DEFAULT,
                        help="Full-day continuous output directory from script 78")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or Path("results/80_shanghai_group_stability") / args.source.parent.name
    try:
        run(args.source, out)
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
