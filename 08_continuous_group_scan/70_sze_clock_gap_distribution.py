"""Plot adjacent first-arrival clock gaps within native snapshots, without group labels."""

import argparse
import csv
import importlib
import math
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter, PercentFormatter
import numpy as np


SOURCE = importlib.import_module("62_continuous_run_counts")
QUANTILES = (50, 90, 95, 99, 99.9)


def ranks(n, levels):
    # Integer thousandths avoid rounding 99.9% of 1,000 up to 1,000.
    return (n * np.rint(np.asarray(levels) * 10).astype(np.int64) + 999) // 1000


def percentiles(values, counts, levels=QUANTILES):
    """Nearest ranks from integer frequencies. No expansion into individual records."""
    cumulative = np.cumsum(counts)
    return values[np.searchsorted(cumulative, ranks(cumulative[-1], levels))]


def collect(path, session, chunk_size, scale, out, write_pairs):
    hist = {s: Counter() for s in ("am", "pm", "other")}
    times = arrivals = dropped = 0
    with ExitStack() as stack:

        def writer(name):
            f = stack.enter_context((out / name).open("w", encoding="utf-8", newline=""))
            return csv.writer(f)

        snapshots = writer("by_time.csv")
        snapshots.writerow(
            ["time", "stocks", "gaps", "zero_count", "p50_us", "p90_us", "p99_us", "max_us"]
        )
        if write_pairs:
            detail = writer("adjacent_gaps.csv")
            detail.writerow(
                [
                    "time",
                    "to_rank",
                    "prev_stock",
                    "stock_id",
                    "prev_clock",
                    "clock",
                    "gap_ticks",
                    "gap_us",
                ]
            )
        read = stack.enter_context(SOURCE.snapshot_reader(path, chunk_size, session))
        for ns, raw in read():
            clocks, stocks, _, _ = SOURCE.prepare_runs(raw)
            # Subtract the original integer clocks before converting to microseconds.
            gaps = np.diff(clocks)
            if np.any(gaps < 0):
                raise ValueError("Clock difference exceeds int64 range")
            time = SOURCE.format_time(ns)
            times += 1
            arrivals += len(stocks)
            dropped += len(raw) - len(stocks)
            if not len(gaps):
                snapshots.writerow([time, len(stocks), 0, 0, "", "", "", ""])
                continue
            period = next((s for s in ("am", "pm") if SOURCE.TIME.keep_session(ns, s)), "other")
            hist[period].update(gaps.tolist())
            idx = ranks(len(gaps), (50, 90, 99)) - 1
            stats = np.partition(gaps, idx)[idx] * scale
            snapshots.writerow(
                [time, len(stocks), len(gaps), int((gaps == 0).sum()), *stats, gaps.max() * scale]
            )
            if write_pairs:
                detail.writerows(
                    zip(
                        [time] * len(gaps),
                        range(2, len(stocks) + 1),
                        stocks[:-1],
                        stocks[1:],
                        clocks[:-1],
                        clocks[1:],
                        gaps,
                        gaps * scale,
                    )
                )
    if arrivals == times:
        raise ValueError("No adjacent stocks in the selected session")
    ticks = np.array(sorted(set().union(*hist.values())), dtype=np.int64)
    counts = {s: np.array([h[k] for k in ticks], dtype=np.int64) for s, h in hist.items()}
    total = sum(counts.values())
    if total.sum() != arrivals - times:
        raise RuntimeError("Gap counts do not match the number of within-time pairs")
    return ticks, total, counts, times, dropped


def save_counts(out, ticks, scale, total, counts):
    n = total.sum()
    cumulative = total.cumsum()
    with (out / "gap_counts.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "gap_ticks",
                "gap_us",
                "count",
                "share",
                "cdf",
                "at_least_share",
                "am_count",
                "pm_count",
                "other_count",
            ]
        )
        writer.writerows(
            zip(
                ticks,
                ticks * scale,
                total,
                total / n,
                cumulative / n,
                (n - cumulative + total) / n,
                *counts.values(),
            )
        )


def set_font():
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in (
        "Noto Sans CJK SC",
        "Source Han Sans SC",
        "Microsoft YaHei",
        "PingFang SC",
        "Hiragino Sans GB",
        "WenQuanYi Zen Hei",
        "SimHei",
    ):
        if name in available:
            plt.rcParams["font.family"] = [name, "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            return True
    return False


def format_positive_axes(ax, gap_us):
    ax.set_xscale("log")
    ax.set_xlim(gap_us[0] / 1.3, gap_us[-1] * 1.3)
    span = gap_us[-1] / gap_us[0]
    if span < 3:
        ax.set_xticks([gap_us[0]] if span < 1.2 else [gap_us[0], gap_us[-1]])
    elif span < 100:
        ax.xaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    # A linear frequency axis is easier to read when all shares are of similar size.
    low, high = ax.dataLim.intervaly
    if high / low >= 10:
        ax.set_yscale("log")
        if high / low < 100:
            ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100*v:g}%"))
    else:
        ax.set_ylim(0, high * 1.06)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.tick_params(which="minor", length=0)


def plot(target, source, session, ticks, total, counts, times, scale, zoom_us):
    cn = set_font()
    unit = "微秒" if cn else "µs"
    xlabel = f"相邻到达间隔（{unit}）" if cn else f"Adjacent gap ({unit})"
    blue, orange, green, ink = "#2363a0", "#cc5e18", "#007f75", "#152b40"
    n = total.sum()
    zero = total[ticks == 0].sum()
    pos = ticks > 0
    fig = plt.figure(figsize=(13, 8), facecolor="white")
    grid = fig.add_gridspec(
        2, 2, top=0.815, bottom=0.093, left=0.082, right=0.97, hspace=0.60, wspace=0.25
    )
    head, mass, tail = (fig.add_subplot(cell) for cell in (grid[0, :], grid[1, 0], grid[1, 1]))
    title = "相邻股票的到达间隔" if cn else "Clock gaps between adjacent stocks"
    fig.text(0.055, 0.946, title, color=ink, fontsize=20, fontweight="bold")
    desc = (
        f"{times:,} 个时刻    {n:,} 对相邻股票    零间隔 {zero/n:.2%}"
        if cn
        else f"{times:,} snapshots    {n:,} pairs    {zero/n:.2%} zero gaps"
    )
    fig.text(0.055, 0.9, f"{source}   /   {session}       {desc}", color="#4d6276", fontsize=11)
    levels = (50, 90, 99)
    q = percentiles(ticks, total, levels) * scale
    stats = "      ".join(f"P{p}  {v:g} {unit}" for p, v in zip(levels, q))
    fig.text(0.97, 0.9, stats, ha="right", color=ink, fontsize=11)
    for ax in (head, mass, tail):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dbe4ea", linewidth=0.7)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(colors="#405970", length=0, pad=5)
        ax.set_xlabel(xlabel, color=ink)

    # Keep one bar per tick if that resolves at least 90% of positive gaps.
    limit = 0
    if pos.any():
        p90, p99 = percentiles(ticks[pos], total[pos], [90, 99])
        limit = int(min(55, p99) if p90 <= 55 else p99)
        if zoom_us is not None:
            limit = math.floor(math.nextafter(zoom_us / scale, math.inf))
    width = max(1, (limit + 54) // 55)
    bins = (limit + width - 1) // width
    included = ticks <= limit
    index = (ticks[included] - 1) // width + 1
    freq = np.bincount(index, weights=total[included], minlength=bins + 1) / n
    x = np.arange(bins + 1)
    head.bar(x, freq, width=0.82, color=[orange] + [blue] * bins)
    max_labels = 26 if scale == 1 and width == 1 else 12
    step = max(1, math.ceil(bins / max_labels))
    labels = x[::step]
    head.set_xticks(labels, [f"{min(int(i)*width,limit)*scale:g}" for i in labels])
    head.set_xlim(-0.7, bins + 0.7)
    if not included.any():
        head.set_ylim(0, 1)
        head.text(
            0.5,
            0.5,
            "此范围内没有间隔" if cn else "No gaps in this range",
            transform=head.transAxes,
            ha="center",
            color=ink,
        )
    head.yaxis.set_major_formatter(PercentFormatter(1))
    head.set_title("短间隔分布" if cn else "Short gaps", loc="left", color=ink, fontsize=13)
    caption = "橙色为零间隔" if cn else "Zero in orange"
    if pos.any():
        caption += (
            f"    每格最多 {width*scale:g} {unit}    0 至 {limit*scale:g} {unit} 占 {freq.sum():.2%}"
            if cn
            else f"    Bin width up to {width*scale:g} {unit}    0 to {limit*scale:g} {unit} covers {freq.sum():.2%}"
        )
    head.set_title(caption, loc="right", color="#4d6276", fontsize=10)
    if width > 1:
        head.set_xlabel("间隔区间上限（微秒）" if cn else "Gap bin upper bound (µs)")
    mass.set_title(
        "全部正间隔的频率" if cn else "All positive gaps", loc="left", color=ink, fontsize=13
    )
    tail.set_title(
        "间隔达到或超过横轴值的比例" if cn else "Share of gaps at least x",
        loc="left",
        color=ink,
        fontsize=13,
    )
    if pos.any():
        gap_us = ticks[pos] * scale
        mass.scatter(gap_us, total[pos] / n, s=18, color=blue, alpha=0.8, edgecolor="none")
        mass.set_ylabel("占全部间隔的比例" if cn else "Share of all gaps")
        names = ("上午", "下午", "其他") if cn else ("AM", "PM", "Other")
        for c, color, label, style in zip(
            counts.values(), (blue, green, orange), names, ("-", "--", ":")
        ):
            have = pos & (c > 0)
            if not have.any():
                continue
            survival = c[::-1].cumsum()[::-1] / c.sum()
            # Start at the same x for all sessions, including below a session's minimum.
            have[np.flatnonzero(pos)[0]] = True
            tail.step(
                ticks[have] * scale,
                survival[have],
                where="pre",
                label=label,
                linewidth=1.7,
                linestyle=style,
                color=color,
                marker="." if have.sum() < 20 else None,
            )
        for ax in (mass, tail):
            format_positive_axes(ax, gap_us)
        tail.legend(frameon=False, fontsize=10, loc="best")
    else:
        for ax in (mass, tail):
            ax.set_axis_off()
            ax.text(0.5, 0.5, "没有正间隔" if cn else "No positive gaps", ha="center")
    fig.savefig(target, dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="?", default=Path("../data/2.csv"))
    parser.add_argument(
        "--session", choices=("continuous", "am", "pm", "all"), default="continuous"
    )
    parser.add_argument("--clock-units-per-second", type=float, default=1_000_000)
    parser.add_argument(
        "--zoom-us", type=float, help="Upper limit of the short-gap panel in microseconds"
    )
    parser.add_argument("--chunk-size", type=int, default=50_000)
    parser.add_argument(
        "--write-pairs", action="store_true", help="Also export every pair (large CSV)"
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.chunk_size < 1 or not 0 < args.clock_units_per_second < math.inf:
        parser.error("Use a positive chunk size and a finite positive clock scale")
    scale = 1e6 / args.clock_units_per_second
    if not math.isfinite(scale):
        parser.error("Clock scale is too small")
    if args.zoom_us is not None and not scale <= args.zoom_us < math.inf:
        parser.error("--zoom-us must be finite and cover at least one clock tick")
    if args.zoom_us is not None and args.zoom_us / scale >= 2**63:
        parser.error("--zoom-us exceeds the int64 clock range")
    out = args.out or Path("results/70_sze_clock_gap_distribution") / args.csv.stem / args.session
    if not hasattr(SOURCE, "snapshot_reader"):
        parser.error("Update 62_continuous_run_counts.py for the snapshot_reader API")
    try:
        out.mkdir(parents=True, exist_ok=True)
        ticks, total, counts, times, dropped = collect(
            args.csv, args.session, args.chunk_size, scale, out, args.write_pairs
        )
        save_counts(out, ticks, scale, total, counts)
        target = out / "gap_distribution.png"
        plot(target, args.csv.name, args.session, ticks, total, counts, times, scale, args.zoom_us)
        n = total.sum()
        q = percentiles(ticks, total) * scale
        top = np.argsort(-total, kind="stable")[:10]
        lines = [
            f"Times={times} pairs={n} duplicates_removed={dropped} zero={total[ticks==0].sum()/n:.3%}",
            f"Clock units/s={args.clock_units_per_second:g}  Gaps in microseconds",
            "  ".join(f"p{p}={v:g}" for p, v in zip(QUANTILES, q)) + f"  max={ticks[-1]*scale:g}",
            "Top gaps (us, share): "
            + "  ".join(f"{ticks[i]*scale:g}({total[i]/n:.2%})" for i in top),
        ]
        text = "\n".join(lines) + "\n"
        (out / "diagnosis.txt").write_text(text, encoding="utf-8")
        print(text, end="")
        print(f"Plot: {target}")
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
