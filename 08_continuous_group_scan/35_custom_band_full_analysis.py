"""Run custom-band grouping, validation, comparison, and plotting end to end."""

import argparse
import csv
import subprocess
import sys
from datetime import datetime
from pathlib import Path


def run_step(command, title, repo_root):
    print(f"\n[{title}]")
    print(" ".join(map(str, command)))
    subprocess.run(command, cwd=repo_root, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=Path("../data/1.csv"))
    parser.add_argument("--session", choices=("continuous", "am", "pm"), default="continuous")
    parser.add_argument(
        "--band-breaks",
        nargs="+",
        type=int,
        default=[2000, 3000, 300000],
        help="Increasing upper boundaries. Default creates <2000, 2000-2999, 3000-299999, 300000+",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results_custom_band_full"),
        help="Separate output root, default results_custom_band_full",
    )
    args = parser.parse_args()
    if sorted(set(args.band_breaks)) != args.band_breaks or not args.band_breaks:
        parser.error("--band-breaks must be strictly increasing")

    repo_root = Path(__file__).resolve().parents[1]
    csv_path = args.csv.expanduser().resolve()
    out_root = args.out.expanduser().resolve()
    scripts = Path(__file__).resolve().parent
    stem = csv_path.stem
    group_results = out_root / stem / "34_custom_band_after_group_scan" / args.session
    analysis_root = out_root / stem / "35_custom_band_full_analysis" / args.session
    analysis_root.mkdir(parents=True, exist_ok=True)

    common = [str(csv_path), "--session", args.session, "--out", str(out_root)]
    run_step(
        [
            sys.executable,
            str(scripts / "34_custom_band_after_group_scan.py"),
            *common,
            "--band-breaks",
            *map(str, args.band_breaks),
        ],
        "1/4 custom-band grouping",
        repo_root,
    )
    run_step(
        [
            sys.executable,
            str(scripts / "31_after_group_order_analysis.py"),
            *common,
            "--group-results",
            str(group_results),
        ],
        "2/4 within-group order and arrival-time analysis",
        repo_root,
    )
    run_step(
        [
            sys.executable,
            str(scripts / "32_compare_after_group_partitions.py"),
            str(csv_path),
            "--session",
            args.session,
            "--group-results",
            str(group_results),
            "--out",
            str(out_root),
        ],
        "3/4 ascending-versus-descending comparison",
        repo_root,
    )
    run_step(
        [
            sys.executable,
            str(scripts / "33_diagnose_partition_order_dependence.py"),
            str(csv_path),
            "--session",
            args.session,
            "--group-results",
            str(group_results),
            "--out",
            str(out_root),
        ],
        "4/4 board-specific order-dependence diagnosis",
        repo_root,
    )
    run_step(
        [
            sys.executable,
            str(scripts / "36_order_consensus_group_partition.py"),
            str(csv_path),
            "--session",
            args.session,
            "--group-results",
            str(group_results),
            "--out",
            str(out_root),
        ],
        "5/5 order-consensus partition and ambiguous-stock report",
        repo_root,
    )

    manifest_path = analysis_root / "pipeline_manifest.csv"
    rows = [
        ["created_at", datetime.now().astimezone().isoformat()],
        ["input_csv", str(csv_path)],
        ["session", args.session],
        ["band_breaks", ",".join(map(str, args.band_breaks))],
        ["custom_band_results", str(group_results)],
        ["order_analysis_results", str(out_root / stem / "31_after_group_order_analysis" / args.session)],
        ["partition_comparison_results", str(out_root / stem / "32_compare_after_group_partitions" / args.session)],
        ["order_dependence_results", str(out_root / stem / "33_partition_order_dependence" / args.session)],
        ["consensus_results", str(out_root / stem / "36_order_consensus_group_partition" / args.session)],
    ]
    with manifest_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["item", "value"])
        writer.writerows(rows)

    print("\nPipeline completed")
    print(f"Manifest saved to {manifest_path}")
    print(f"Main grouping results are in {group_results}")


if __name__ == "__main__":
    main()
