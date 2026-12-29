"""Measure when unchanged Shanghai quotes occur within each 30s cycle."""

import argparse
import importlib
from pathlib import Path

import numpy as np
import pandas as pd


REFRESH = importlib.import_module("75_shanghai_30s_refresh")
BASE = REFRESH.BASE
PERIOD = REFRESH.PERIOD
SECONDS = PERIOD // BASE.SECOND
MOVE = 0.2  # seconds, matching the 200 ms reference in script 75


def wrap(delta):
    """Shortest signed displacement, including across the 30s boundary."""
    return (delta + SECONDS / 2) % SECONDS - SECONDS / 2


def centers(phases):
    """Circular mean per row. A missing or exactly cancelling row has no direction."""
    valid = np.isfinite(phases)
    unit = np.exp(2j * np.pi * np.where(valid, phases, 0) / SECONDS)
    mean = (unit * valid).sum(axis=1) / np.maximum(1, valid.sum(axis=1))
    angle = (np.angle(mean) * SECONDS / (2 * np.pi)) % SECONDS
    angle[angle >= SECONDS] = 0
    angle[np.abs(mean) < 1e-10] = np.nan
    return angle


def attach_clocks(path, events, chunk_size):
    """Match only U rows in a narrow second pass. Never round integer clocks to float."""
    target = pd.MultiIndex.from_frame(events[["stock_id", "ns"]])
    found = np.zeros(len(events), dtype=bool)
    clocks = np.empty(len(events), dtype=np.int64)
    types = {"stock_id": "int64", "time": "string", "clock": "int64"}
    with pd.read_csv(path, usecols=list(types), dtype=types, chunksize=chunk_size) as reader:
        for chunk in reader:
            codes, labels = pd.factorize(chunk.time)
            ns = np.array([BASE.parse_ns(v) for v in labels], dtype=np.int64)[codes]
            idx = target.get_indexer(pd.MultiIndex.from_arrays([chunk.stock_id, ns]))
            keep = idx >= 0
            clocks[idx[keep]] = chunk.clock.to_numpy()[keep]
            found[idx[keep]] = True
    if not found.all():
        raise ValueError("Could not match all U events to the original clocks")
    events["clock"] = clocks


def extract(path, fields, session, chunk_size, has_clock):
    stocks = REFRESH.read_sessions(path, fields, None, chunk_size, session)
    parts = []
    for name, data in stocks.items():
        start = BASE.SESSIONS[name][0]
        for stock, (ts, labels, _) in data.items():
            u = ts[labels == 2] + start
            if len(u):
                parts.append(np.column_stack([np.full_like(u, stock), u]))
    if not parts:
        raise ValueError("No U snapshots found. Check --state-cols and use the original CSV.")
    events = pd.DataFrame(np.concatenate(parts), columns=["stock_id", "ns"])
    if has_clock:
        attach_clocks(path, events, chunk_size)
    events["cycle_start"] = events.ns // PERIOD * PERIOD
    events["phase_s"] = (events.ns % PERIOD) / BASE.SECOND
    events["u_in_cycle"] = events.groupby(["stock_id", "cycle_start"]).ns.transform("size")
    events.sort_values(["ns", "stock_id"], inplace=True, ignore_index=True)
    for field in (["ns", "clock"] if has_clock else ["ns"]):
        name = "time" if field == "ns" else field
        ranks = events.groupby("cycle_start")[field].rank(method="min")
        events[name + "_rank"] = ranks.astype("int64")
    return stocks, events


def matrices(ids, events, start, n):
    """Do not pick a winner from a stock-cycle with several U observations."""
    r = pd.Index(ids).get_indexer(events.stock_id)
    c = ((events.cycle_start.to_numpy() - start) // PERIOD).astype(int)
    count = np.zeros((len(ids), n), dtype=np.int32)
    count[r, c] = events.u_in_cycle
    single = events.u_in_cycle.to_numpy() == 1
    phase = np.full(count.shape, np.nan)
    phase[r[single], c[single]] = events.phase_s.to_numpy()[single]
    clocks = None
    if "clock" in events:
        clocks = np.zeros(count.shape, dtype=np.int64)
        clocks[r[single], c[single]] = events.clock.to_numpy()[single]
    return count, phase, clocks


def order_test(values, valid, a, b, split, min_common):
    """Predict which stock arrives first from the majority of strict training comparisons."""
    before = (values[a] < values[b]) & valid
    after = (values[a] > values[b]) & valid
    left, right = before[:, :split].sum(1), after[:, :split].sum(1)
    known = ((left + right >= min_common) & (left != right))[:, None]
    correct = np.where((left > right)[:, None], before, after) & known
    return (correct[:, split:].sum(1), ((before | after) & known)[:, split:].sum(1))


def pair_checks(ids, phase, clocks, ref, split, min_common):
    """Compare adjacent training phases with a reproducibly shuffled order."""
    train_count = np.isfinite(phase[:, :split]).sum(1)
    eligible = np.flatnonzero((train_count >= min_common) & np.isfinite(ref))
    if len(eligible) < 3:
        return pd.DataFrame(columns=["kind", "stock_a", "stock_b", "common_test"])
    order = eligible[np.argsort(ref[eligible], kind="stable")]
    shuffled = np.random.default_rng(76).permutation(order)
    steps = wrap(np.diff(phase[:, split:], axis=1))
    tables = []
    for kind, a in (("neighbor", order), ("shuffled", shuffled)):
        b = np.roll(a, -1)
        valid = np.isfinite(phase[a]) & np.isfinite(phase[b])
        da, db = steps[a], steps[b]
        moving = (np.isfinite(da) & np.isfinite(db) &
                  (np.maximum(abs(da), abs(db)) >= MOVE - 1e-9))
        together = (moving & (np.minimum(abs(da), abs(db)) >= MOVE - 1e-9) &
                    (da * db > 0) & (abs(da - db) <= MOVE + 1e-9))
        gap = abs(wrap(phase[a, split:] - phase[b, split:]))
        table = pd.DataFrame(dict(
            kind=kind, stock_a=ids[a], stock_b=ids[b],
            train_center_gap_s=abs(wrap(ref[b] - ref[a])),
            common_test=valid[:, split:].sum(1),
            within_200ms=(gap <= MOVE + 1e-9).sum(1),
            moves=moving.sum(1), together=together.sum(1),
        ))
        for name, values in [("time", phase), ("clock", clocks)]:
            if values is not None:
                correct, tested = order_test(values, valid, a, b, split, min_common)
                table[name + "_correct"] = correct
                table[name + "_tested"] = tested
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def double_capture(stocks, split):
    """Compare U-only vs script 75's all-row slot fit on exactly the same future doubles."""
    nslots = PERIOD // BASE.STEP
    all_counts = np.zeros((len(stocks), nslots), dtype=int)
    u_counts = np.zeros_like(all_counts)
    doubles = np.zeros_like(all_counts)
    for i, (ts, state, _) in enumerate(stocks.values()):
        train = ts < split * PERIOD
        slots = ts // BASE.STEP
        all_counts[i] = np.bincount(slots[train] % nslots, minlength=nslots)
        u_counts[i] = np.bincount(slots[train & (state == 2)] % nslots, minlength=nslots)
        future = np.flatnonzero(np.bincount(slots[~train]) == 2) % nslots
        doubles[i] = np.bincount(future, minlength=nslots)

    def predict(counts):
        slot = counts.argmax(axis=1)
        ties = (counts == counts.max(axis=1, keepdims=True)).sum(axis=1) != 1
        slot[ties] = counts.sum(axis=0).argmax()
        return slot, doubles[np.arange(len(stocks)), slot], ties

    return predict(all_counts), predict(u_counts), doubles.sum(axis=1)


def plot(name, events, profile, phase, count, histogram, selected, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    start = BASE.SESSIONS[name][0]
    n = phase.shape[1]
    ticks = np.arange(0, n, 30)
    labels = [BASE.stamp(start + i * PERIOD)[:5] for i in ticks]

    def time_axis(ax):
        ax.set(xticks=ticks, xticklabels=labels, xlim=(-0.5, n - 0.5))
        ax.axvline(n // 2 - 0.5, color="#141e32", ls="--", lw=1.1)

    fig, (ax, lower) = plt.subplots(2, 1, figsize=(11, 5.8), sharex=True, constrained_layout=True)
    edges = np.r_[histogram.start_s.to_numpy(), SECONDS]
    for key, label, color in [("train", "First half", "#177374"), ("test", "Second half", "#c4521e")]:
        ax.stairs(histogram[key], edges, label=label, color=color, linewidth=1.4)
    lower.bar(histogram.start_s, histogram.stock_centers, width=np.diff(edges),
              color="#355383", align="edge")
    ax.set(ylabel="U snapshots", title=f"{name.upper()}   |   Native U phases within 30 seconds")
    ax.legend(ncol=2)
    lower.set(xlabel="Seconds since the start of the cycle", ylabel="Stocks",
              title="One circular mean per stock, estimated from first-half single-U cycles")
    for panel in (ax, lower):
        panel.set(xticks=np.arange(0, 31, 1), xlim=(0, 30))
        panel.set_axisbelow(True)
        panel.grid(axis="y", alpha=.22)
    fig.savefig(out / "phase_hist.png", dpi=160)
    plt.close(fig)

    order = np.argsort(profile.initial_s.to_numpy(), kind="stable")
    delta = wrap(phase - profile.train_center_s.to_numpy()[:, None])
    fig, axes = plt.subplots(1, 2, figsize=(15, 10), sharey=True, constrained_layout=True)
    for ax, values, cmap, limit, title in [
        (axes[0], phase, "twilight", (0, 30), "U phase (s)"),
        (axes[1], delta, "RdBu_r", (-1.5, 1.5), "Offset from first-half center (s)"),
    ]:
        colors = plt.get_cmap(cmap).copy()
        colors.set_bad("#cccccc")
        im = ax.imshow(values[order], aspect="auto", interpolation="nearest", cmap=colors,
                       vmin=limit[0], vmax=limit[1])
        multi = np.ma.masked_where(count[order] <= 1, np.ones_like(count[order]))
        ax.imshow(multi, aspect="auto", interpolation="nearest", cmap="gray_r", vmin=0, vmax=1)
        time_axis(ax)
        ax.set_title(title)
        fig.colorbar(im, ax=ax, orientation="horizontal", pad=.04, aspect=45,
                     extend="both" if ax is axes[1] else "neither")
    axes[0].set_ylabel("Stock index in initial phase order")
    axes[0].set_xlabel("Cycle start   /   dashed line marks the test half")
    axes[1].legend(handles=[Patch(color="#cccccc", label="Missing / no estimate"),
                            Patch(color="black", label="Multiple U")],
                   loc="upper center", bbox_to_anchor=(.5, -.035), ncol=2, frameon=False)
    fig.suptitle(f"{name.upper()}   |   Same stock order in both panels", fontsize=15)
    fig.savefig(out / "phase_heatmap.png", dpi=185)
    plt.close(fig)

    if not selected:
        eligible = profile.loc[profile.train_n >= 2].sort_values("train_p90_s")
        if eligible.empty:
            selected = list(events.stock_id.unique()[:3])
        else:
            pos = np.unique(np.rint(np.array([.1, .5, .9]) * (len(eligible) - 1)).astype(int))
            selected = eligible.stock_id.iloc[pos].tolist()
    fig, axes = plt.subplots(len(selected), 2, figsize=(14, 2.6 * len(selected) + 1),
                             squeeze=False, constrained_layout=True)
    reference = profile.set_index("stock_id").train_center_s
    for (ax, zoom), stock in zip(axes, selected):
        e = events.loc[events.stock_id == stock]
        single = e.u_in_cycle == 1
        x = (e.cycle_start - start) // PERIOD
        center = reference.get(stock, np.nan)
        for panel, y in [(ax, e.phase_s), (zoom, wrap(e.phase_s - center))]:
            panel.scatter(x[single], y[single], s=10, color="#0c7476", label="Single U")
            panel.scatter(x[~single], y[~single], s=24, edgecolors="#c4521e",
                          facecolors="none", label="Multiple U")
            time_axis(panel)
            panel.grid(alpha=.18)
        ax.set(ylim=(-.5, 30.5), yticks=np.arange(0, 31, 5), ylabel="Phase (s)",
               title=f"{stock}   |   {len(e)} observations")
        zoom.axhline(0, lw=.7, color="#47576b")
        zoom.set_ylabel("Offset (s)")
        if np.isfinite(center):
            zoom.set_title(f"Offset from {center:.3f} s")
        else:
            zoom.set_title("No first-half center")
    axes[0, 0].legend(loc="best", ncol=2, fontsize=8)
    axes[-1, 0].set_xlabel("Cycle start   /   dashed line marks the test half")
    axes[-1, 1].set_xlabel("Cycle start   /   vertical scale varies by stock")
    fig.suptitle(f"{name.upper()}   |   Individual U snapshots", fontsize=14)
    fig.savefig(out / "stock_tracks.png", dpi=155)
    plt.close(fig)
    return selected


def analyze(name, stocks, events, out, selected, bin_ms, min_common):
    ids = np.array(list(stocks))
    start, end = BASE.SESSIONS[name]
    n = (end - start) // PERIOD
    split = n // 2
    count, phase, clocks = matrices(ids, events, start, n)
    train, test = phase[:, :split], phase[:, split:]
    ref = centers(train)
    initial = train[np.arange(len(ids)), np.isfinite(train).argmax(axis=1)]
    error = abs(wrap(test - ref[:, None]))
    train_err = abs(wrap(train - ref[:, None]))
    # Compare against the previous 30s cycle only when both predictors are available.
    last_error = abs(wrap(test - phase[:, split - 1:-1]))
    matched = np.isfinite(error) & np.isfinite(last_error)
    all_fit, u_fit, doubles = double_capture(stocks, split)
    profile = pd.DataFrame(dict(
        stock_id=ids, u_rows=count.sum(1), single_cycles=(count == 1).sum(1),
        initial_s=initial, train_center_s=ref, test_center_s=centers(test),
        train_n=np.isfinite(train).sum(1), test_n=np.isfinite(test).sum(1),
        train_p90_s=pd.DataFrame(train_err).quantile(.9, axis=1),
        test_p90_s=pd.DataFrame(error).quantile(.9, axis=1),
        all_slot_s=all_fit[0] * 3, u_slot_s=u_fit[0] * 3,
        all_tie=all_fit[2], u_tie=u_fit[2], test_doubles=doubles,
        hits_all=all_fit[1], hits_u=u_fit[1],
    ))
    profile["center_shift_s"] = wrap(profile.test_center_s - profile.train_center_s)
    pairs = pair_checks(ids, phase, clocks, ref, split, min_common)
    cycles = pd.DataFrame(dict(
        cycle_start=[BASE.stamp(start + i * PERIOD)[:8] for i in range(n)],
        u_rows=count.sum(0), missing=(count == 0).sum(0), single=(count == 1).sum(0),
        multiple=(count > 1).sum(0),
        median_shift_s=pd.DataFrame(wrap(phase - ref[:, None])).median(axis=0),
    ))
    bins = np.arange(0, SECONDS * 1000 + 1, bin_ms) / 1000
    fit = events.ns < start + split * PERIOD
    histogram = pd.DataFrame(dict(
        start_s=bins[:-1], end_s=bins[1:],
        train=np.histogram(events.phase_s[fit], bins)[0],
        test=np.histogram(events.phase_s[~fit], bins)[0],
        stock_centers=np.histogram(ref[np.isfinite(ref)], bins)[0],
    ))

    out.mkdir(parents=True, exist_ok=True)
    for key, frame in [("by_stock", profile.sort_values("initial_s")), ("by_cycle", cycles),
                       ("phase_hist", histogram), ("pairs", pairs)]:
        frame.to_csv(out / f"{key}.csv", index=False, float_format="%.9f")
    detail = events.copy()
    detail["time"] = detail.ns.map(BASE.stamp)
    detail["cycle_start"] = detail.cycle_start.map(lambda ns: BASE.stamp(ns)[:8])
    detail.to_csv(out / "u_events.csv", index=False)
    shown = plot(name, events, profile, phase, count, histogram, selected, out)

    def hit(errors, width):
        return REFRESH.percent(rate((errors <= width + 1e-9).sum(), np.isfinite(errors).sum()))

    rate = REFRESH.rate
    pct = REFRESH.percent
    log = [
        f"{name.upper()}  U={len(events)}  唯一 U={int((count == 1).sum())}/{count.size}  "
        f"轨迹图股票={','.join(map(str, shown))}",
        f"1 双发命中率  全部快照={pct(rate(all_fit[1].sum(), doubles.sum()))}  "
        f"只用U={pct(rate(u_fit[1].sum(), doubles.sum()))}  验证双发数={doubles.sum()}",
        f"2 固定时点误差  ≤0.2秒={hit(error, .2)}  ≤1.5秒={hit(error, 1.5)}  "
        f"样本={np.isfinite(error).sum()}",
        f"3 同样本误差≤0.2秒  固定时点={hit(error[matched], .2)}  "
        f"沿用上一轮={hit(last_error[matched], .2)}  样本={matched.sum()}",
    ]
    for kind, label in (("neighbor", "相邻"), ("shuffled", "打乱")):
        p = pairs.loc[pairs.kind == kind]
        if p.empty:
            log.append(f"{label}配对样本不足")
            continue
        def score(num, den):
            return pct(rate(p[num].sum(), p[den].sum()))
        line = (f"{label}  间距≤0.2秒={score('within_200ms', 'common_test')}  "
                f"同向移动={BASE.ratio(int(p.together.sum()), int(p.moves.sum()))}  "
                f"time先后命中={score('time_correct', 'time_tested')}")
        if clocks is not None:
            line += f"  clock先后命中={score('clock_correct', 'clock_tested')}"
        log.append(line)
    return log


def run(path, out, session="continuous", chunk_size=100_000, state_cols=None,
        selected=None, bin_ms=100, min_common=20):
    header = pd.read_csv(path, nrows=0).columns
    fields = state_cols if state_cols is not None else [c for c in BASE.STATE if c in header]
    if not fields or len(set(fields)) != len(fields) or set(fields) & {"stock_id", "clock", "time"}:
        raise ValueError("Specify distinct numeric state columns with --state-cols")
    stocks, events = extract(path, fields, session, chunk_size, "clock" in header)
    if selected and not set(selected).issubset(set().union(*stocks.values())):
        raise ValueError("Requested stock ID not in the session")
    single = int((events.u_in_cycle == 1).sum())
    log = [f"U 总数={len(events)}  恰好一条 U 的股票周期={single}",
           "字段 " + ", ".join(fields)]
    for name, data in stocks.items():
        start, end = BASE.SESSIONS[name]
        portion = events[(events.ns >= start) & (events.ns < end)]
        if portion.empty:
            log.append(f"{name.upper()}  U=0，跳过该时段")
            continue
        log.extend(analyze(name, data, portion, out / name, selected, bin_ms, min_common))
    text = "\n".join(log) + "\n"
    (out / "diagnosis.txt").write_text(text, encoding="utf-8")
    print(text, end="")
    print(f"Saved to {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="?", default=Path("../data/3.csv"))
    parser.add_argument("--session", choices=["continuous", "am", "pm"], default="continuous")
    parser.add_argument("--chunk-size", type=int, default=100_000)
    parser.add_argument("--state-cols", nargs="+", help="Same numeric state fields as script 75")
    parser.add_argument("--stock-id", nargs="+", type=int, help="Plot 1 to 6 specified stocks")
    parser.add_argument("--bin-ms", type=int, default=100, help="Histogram width, must divide 30000")
    parser.add_argument("--min-common", type=int, default=20, help="Minimum training cycles for pair analysis")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.bin_ms < 1 or 30000 % args.bin_ms or args.chunk_size < 1 or args.min_common < 1:
        parser.error("Require positive chunk size and min-common, and bin-ms dividing 30000")
    if args.stock_id and len(args.stock_id) > 6:
        parser.error("Choose at most 6 stocks for the trace plot")
    out = args.out or Path("results/76_shanghai_u_phase") / args.csv.stem / args.session
    try:
        run(args.csv, out, args.session, args.chunk_size, args.state_cols, args.stock_id,
            args.bin_ms, args.min_common)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
