"""Test whether a 30s market-wide refresh adds a snapshot to ordinary 3s updates."""

import argparse
import importlib
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd


BASE = importlib.import_module("73_shanghai_snapshot_trigger")
STEP = BASE.STEP
PERIOD = 10 * STEP
SCAN = BASE.SECOND // 10  # 100 ms between candidate starts


def read_sessions(path, fields, updates, chunk_size, session):
    """Preserve every snapshot. State changes include the first row vs its predecessor."""
    sessions = {name: {} for name in BASE.SESSIONS if session in ("continuous", name)}
    with tempfile.TemporaryFile() as file:
        quotes = BASE.spool(file, path, fields, chunk_size)
        events = BASE.spool(file, updates, [], chunk_size) if updates else {}
        for stock in sorted(quotes.keys() | events.keys()):
            data = BASE.load_stock(file, quotes.get(stock, []), 1 + len(fields))
            ticks = BASE.load_stock(file, events.get(stock, []), 1)[:, 0].astype(np.int64)
            for name, stocks in sessions.items():
                begin, end = BASE.SESSIONS[name]
                q = data[(data[:, 0] >= begin) & (data[:, 0] < end)]
                u = ticks[(ticks >= begin) & (ticks < end)] - begin
                if not len(q) and not len(u):
                    continue
                ts = q[:, 0].astype(np.int64) - begin
                _, first, counts = np.unique(ts, return_index=True, return_counts=True)
                labels = np.zeros(len(ts), dtype=np.int8)
                labels[first] = BASE.classify(q[first, 1:], counts)
                stocks[stock] = (ts, labels, u if updates else None)
    if not any(len(t) for stocks in sessions.values() for t, _, _ in stocks.values()):
        raise ValueError("No snapshots in selected sessions")
    return {name: stocks for name, stocks in sessions.items() if stocks}


def make_grid(stocks, start, cycles):
    """Stock x 30s cycle x 3s slot. Include missing stock-windows in all denominators."""
    shape = (len(stocks), cycles * 10)
    grid = {k: np.zeros(shape, dtype=np.int32) for k in ("rows", "changed", "same")}
    grid["first"] = np.zeros(shape, dtype=np.int8)
    if next(iter(stocks.values()))[2] is not None:
        grid["events"] = np.zeros(shape, dtype=bool)
    end = start + cycles * PERIOD
    for i, (ts, state, updates) in enumerate(stocks.values()):
        a, b = np.searchsorted(ts, [start, end])
        idx = (ts[a:b] - start) // STEP
        labels = state[a:b]
        grid["rows"][i] = np.bincount(idx, minlength=shape[1])
        for key, code in (("changed", 1), ("same", 2)):
            grid[key][i] = np.bincount(idx[labels == code], minlength=shape[1])
        if len(idx):
            first = np.r_[True, idx[1:] != idx[:-1]]
            grid["first"][i, idx[first]] = labels[first]
        if updates is not None:
            a, b = np.searchsorted(updates, [start, end])
            grid["events"][i, (updates[a:b] - start) // STEP] = True
    return {key: array.reshape(len(stocks), cycles, 10) for key, array in grid.items()}


def counts(grid, axis=None):
    n, c, u = grid["rows"], grid["changed"], grid["same"]
    if "events" in grid:
        active = grid["events"]
        idle = ~active
    else:
        # No quote is not evidence of no update. Partially observed comparisons
        # can establish a change, but cannot establish an unchanged window.
        active = c > 0
        idle = (n > 0) & (u == n)
    two = n == 2
    mixed = two & (c == 1) & (u == 1)
    return dict(
        stock_windows=np.ones_like(n, dtype=bool).sum(axis),
        rows=n.sum(axis), occupied=(n > 0).sum(axis), multiple=(n > 1).sum(axis),
        two=two.sum(axis), three_plus=(n > 2).sum(axis),
        changed_same=(mixed & (grid["first"] == 1)).sum(axis),
        same_changed=(mixed & (grid["first"] == 2)).sum(axis),
        changed_changed=(two & (c == 2)).sum(axis), same_same=(two & (u == 2)).sum(axis),
        two_unknown=(two & (c + u < 2)).sum(axis),
        changed_rows=c.sum(axis), same_rows=u.sum(axis), exactly_one_same=(u == 1).sum(axis),
        active=active.sum(axis), active_two=(active & two).sum(axis),
        idle=idle.sum(axis), idle_one=(idle & (n == 1)).sum(axis),
    )


def rate(num, den):
    return num / den if den else np.nan


def metrics(s):
    known = s["two"] - s["two_unknown"]
    return dict(
        coverage=rate(s["occupied"], s["stock_windows"]),
        multi_rate=rate(s["multiple"], s["occupied"]),
        one_change_one_same=rate(s["changed_same"] + s["same_changed"], known),
        two_if_active=rate(s["active_two"], s["active"]),
        one_if_idle=rate(s["idle_one"], s["idle"]),
    )


def best_shift(stocks, cutoff):
    """Fit a common 3s interval on the 30s circle, using training rows only."""
    bins = PERIOD // SCAN
    freq = np.zeros(bins, dtype=np.int64)
    for ts, _, _ in stocks.values():
        phases = ts[:np.searchsorted(ts, cutoff)] % PERIOD // SCAN
        freq += np.bincount(phases, minlength=bins)
    width = STEP // SCAN
    scores = np.convolve(np.r_[freq, freq[:width - 1]], np.ones(width, dtype=int), "valid")
    # Prefer an original 3s boundary when it does equally well.
    winners = np.flatnonzero(scores == scores.max())
    aligned = winners[winners % width == 0]
    return int(aligned[0] if len(aligned) else winners[0]) * SCAN


def evaluate(name, model, grid, slots, offset=0):
    """One predicted slot per stock per test cycle, contrasted with its other nine."""
    selected = {k: x[np.arange(len(x)), :, slots] for k, x in grid.items()}
    due = counts(selected)
    total = counts(grid)
    outside = {k: total[k] - due[k] for k in due}
    coverage = (selected["rows"] > 0).mean(axis=0)
    phase = (int(slots[0]) * STEP + offset) / BASE.SECOND if model != "per_stock" else None
    row = dict(
        session=name, model=model, phase_s=phase, test_cycles=len(coverage),
        min_coverage=coverage.min(), full_cycles=int((coverage == 1).sum()),
        cycles_ge99=int((coverage >= 0.99).sum()),
        share_of_twos=rate(due["two"], total["two"]),
        **due, **metrics(due),
    )
    row.update({f"other_{k}": v for k, v in {**outside, **metrics(outside)}.items()})
    return row


def analyze(name, stocks):
    start, end = BASE.SESSIONS[name]
    n = (end - start) // PERIOD
    half = n // 2
    grid = make_grid(stocks, 0, n)
    totals = counts(grid, axis=0)
    windows = pd.DataFrame({key: values.ravel() for key, values in totals.items()})
    windows.insert(0, "session", name)
    windows.insert(1, "window_start", [BASE.stamp(start + i * STEP)[:12] for i in range(n * 10)])
    windows.insert(2, "phase_s", np.tile(np.arange(10) * 3, n))
    windows["coverage"] = windows.occupied / len(stocks)
    phase = windows.groupby("phase_s")[list(totals)].sum()
    phase = phase.join(pd.DataFrame([metrics(s) for _, s in phase.iterrows()], index=phase.index))
    phase.insert(0, "session", name)

    # The totals alone could hide many missing stocks and many repeats of others.
    same = grid["same"].sum(axis=2)
    blocks = pd.DataFrame(dict(
        session=name, block_start=windows.window_start.iloc[::10].to_numpy(), stocks=len(stocks),
        observed=(grid["rows"].sum(axis=2) > 0).sum(axis=0),
        same_rows=same.sum(axis=0), zero_same=(same == 0).sum(axis=0),
        one_same=(same == 1).sum(axis=0), multiple_same=(same > 1).sum(axis=0),
    ))
    # Estimate phases from raw volume, independently of the changed/unchanged labels.
    train = grid["rows"][:, :half].sum(axis=1)
    test = {key: x[:, half:] for key, x in grid.items()}
    common = np.full(len(stocks), train.sum(axis=0).argmax())
    own = train.argmax(axis=1)
    ties = (train == train.max(axis=1, keepdims=True)).sum(axis=1) > 1
    own[ties] = common[0]
    held = [evaluate(name, "fixed", test, common), evaluate(name, "per_stock", test, own)]
    per_stock = pd.DataFrame(dict(
        session=name, stock_id=list(stocks), phase_s=own * 3, train_tie=ties,
        test_coverage=(test["rows"][np.arange(len(stocks)), :, own] > 0).mean(axis=1),
        one_same_blocks=(same == 1).sum(axis=1), blocks=n,
    ))
    shift = best_shift(stocks, half * PERIOD)
    offset = shift % STEP
    if offset:
        # Skip the final partial cycle. Never wrap events around the lunch break.
        test = make_grid(stocks, half * PERIOD + offset, n - half - 1)
    held.insert(1, evaluate(name, "shifted", test, np.full(len(stocks), shift // STEP), offset))
    return windows, phase.reset_index(), blocks, pd.DataFrame(held), per_stock


def percent(value):
    return f"{value:.2%}" if np.isfinite(value) else "n/a"


def unchanged_intervals(stocks_by_session):
    """Look for 30s repeats even when an intervening change would reset an idle timer."""
    gaps, intervening = [], []
    for stocks in stocks_by_session.values():
        for ts, state, _ in stocks.values():
            idx = np.flatnonzero(state == 2)
            gaps.append(np.diff(ts[idx]))
            intervening.append(np.diff(np.cumsum(state == 1)[idx]) > 0)
    return np.concatenate(gaps), np.concatenate(intervening)


def diagnosis(windows, blocks, held, fields, updates, stocks_by_session):
    total = windows.sum(numeric_only=True)
    pairs = int(total.two)
    mixed = int(total.changed_same + total.same_changed)
    known = pairs - int(total.two_unknown)
    stock_blocks = int(blocks.stocks.sum())
    messages = [
        f"State fields: {', '.join(fields) or 'none'}",
        "Activity: " + ("independent updates" if updates else "visible snapshot changes only"),
        f"Multi / occupied={BASE.ratio(int(total.multiple), int(total.occupied))}  "
        f"two={pairs}  3+={int(total.three_plus)}",
        f"Two rows: changed+same={BASE.ratio(mixed, known)}  "
        f"C->U={int(total.changed_same)} U->C={int(total.same_changed)} "
        f"C->C={int(total.changed_changed)} U->U={int(total.same_same)} unknown={int(total.two_unknown)}",
    ]
    if total.same_rows or total.changed_rows:
        exact = int(blocks.one_same.sum())
        covered = stock_blocks - int(blocks.zero_same.sum())
        messages.append(
            f"30s blocks: exactly 1 U={BASE.ratio(exact, stock_blocks)}  "
            f"at least 1 U={BASE.ratio(covered, stock_blocks)}  "
            f"all stocks have U={BASE.ratio(int((blocks.zero_same == 0).sum()), len(blocks))}"
        )
        gaps, intervening = unchanged_intervals(stocks_by_session)
        error = np.abs(gaps - PERIOD)
        near = error <= 2 * BASE.SECOND
        messages.append(
            f"Consecutive U gaps: 30s +/-200ms={BASE.ratio(int((error <= 200_000_000).sum()), len(gaps))}"
            f"  30s +/-2s={BASE.ratio(int(near.sum()), len(gaps))}"
            f"  +/-2s given intervening C={BASE.ratio(int(near[intervening].sum()), int(intervening.sum()))}"
        )
    else:
        messages.append("No comparable snapshot state. U-based tests unavailable.")
    messages.append("Held out: second half of each session. Rates shown as predicted slot / other slots.")
    for r in held.itertuples():
        label = r.model if r.model == "per_stock" else f"{r.model} +{r.phase_s:g}s"
        messages.append(
            f"{r.session} {label}  coverage={percent(r.coverage)}/{percent(r.other_coverage)}  "
            f"full={r.full_cycles}/{r.test_cycles}  >=99%={r.cycles_ge99}/{r.test_cycles}  "
            f"two|active={percent(r.two_if_active)}/{percent(r.other_two_if_active)}  "
            f"one|idle={percent(r.one_if_idle)}/{percent(r.other_one_if_idle)}  "
            f"share of twos={percent(r.share_of_twos)}"
        )
    if not updates:
        messages.append("U = unchanged visible fields, not proof of a refresh. Empty windows have unknown activity.")
    return "\n".join(messages) + "\n"


def plot_cycles(windows, blocks, path):
    """One column per 30s cycle. A synchronized refresh stays in the same row."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    panels = [("occupied", "Stocks with any snapshot"), ("two", "Stocks with exactly two snapshots")]
    if windows.changed_rows.sum() + windows.same_rows.sum():
        panels.append(("exactly_one_same", "Stocks with exactly one visibly unchanged snapshot"))
    fig, axes = plt.subplots(len(panels), 1, figsize=(13, len(panels) * 2.4),
                             sharex=True, constrained_layout=True)
    for ax, (key, title) in zip(axes, panels):
        data = (windows[key] / windows.stock_windows).to_numpy().reshape(-1, 10).T
        image = ax.imshow(data, origin="lower", aspect="auto", interpolation="nearest",
                          cmap="viridis", vmin=0, vmax=1)
        ax.set(yticks=np.arange(10), yticklabels=np.arange(0, 30, 3), ylabel="Offset (s)")
        ax.set_title(title, loc="left")
        for i in np.flatnonzero(blocks.session != blocks.session.shift())[1:]:
            ax.axvline(i - 0.5, color="white", lw=1.5)
    ticks = np.flatnonzero(blocks.groupby("session").cumcount().to_numpy() % 40 == 0)
    axes[-1].set(xticks=ticks, xticklabels=blocks.block_start.iloc[ticks].str[:5],
                 xlabel="30 s cycle start (exchange time)")
    fig.colorbar(image, ax=axes, format=PercentFormatter(1), label="Share of session stocks")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(path, out, session="continuous", chunk_size=100_000, state_cols=None, updates=None):
    header = pd.read_csv(path, nrows=0).columns
    fields = state_cols if state_cols is not None else [c for c in BASE.STATE if c in header]
    if set(fields) & {"time", "stock_id", "clock"} or len(set(fields)) != len(fields):
        raise ValueError("Use distinct numeric state fields, excluding stock_id, time and clock")
    stocks = read_sessions(path, fields, updates, chunk_size, session)
    results = [analyze(name, data) for name, data in stocks.items()]
    tables = [pd.concat(parts, ignore_index=True) for parts in zip(*results)]
    windows, _, blocks, held, _ = tables
    report = diagnosis(windows, blocks, held, fields, updates, stocks)
    out.mkdir(parents=True, exist_ok=True)
    names = ["by_window", "phase_30s", "by_30s", "held_out", "by_stock"]
    for name, table in zip(names, tables):
        table.to_csv(out / f"{name}.csv", index=False)
    plot_cycles(windows, blocks, out / "cycles.png")
    (out / "diagnosis.txt").write_text(report, encoding="utf-8")
    print(report, end="")
    print(f"Saved to {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="?", default=Path("../data/3.csv"))
    parser.add_argument("--session", choices=["continuous", "am", "pm"], default="continuous")
    parser.add_argument("--chunk-size", type=int, default=100_000)
    parser.add_argument("--state-cols", nargs="+", help="Numeric state columns as in script 73")
    parser.add_argument("--updates", type=Path, help="Independent same-day stock_id,time update CSV")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.chunk_size < 1:
        parser.error("--chunk-size must be positive")
    out = args.out or Path("results/75_shanghai_30s_refresh") / args.csv.stem / args.session
    try:
        run(args.csv, out, args.session, args.chunk_size, args.state_cols, args.updates)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
