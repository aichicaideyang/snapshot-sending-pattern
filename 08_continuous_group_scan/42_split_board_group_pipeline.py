"""Run board-split grouping, cross-board matching, and full-time validation."""

import argparse
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=Path("../data/1.csv"))
    parser.add_argument("--session", choices=("continuous", "am", "pm"), default="continuous")
    parser.add_argument("--group4-min", type=int, default=300000)
    parser.add_argument(
        "--final-direction",
        choices=("ascending_stock_id", "descending_stock_id"),
        default="ascending_stock_id",
    )
    parser.add_argument(
        "--repair-to-group-count",
        type=int,
        help="Absorb leftover stocks into this many core groups after the normal merge check.",
    )
    parser.add_argument("--out", type=Path, default=Path("results_split_board_merge"))
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    grouping_script = script_dir / "40_split_board_merge_analysis.py"
    validation_script = script_dir / "41_validate_merged_groups.py"
    repair_script = script_dir / "43_repair_to_fixed_group_count.py"
    common = [
        str(args.csv),
        "--session",
        args.session,
        "--out",
        str(args.out),
    ]
    subprocess.run(
        [
            sys.executable,
            str(grouping_script),
            *common,
            "--group4-min",
            str(args.group4_min),
        ],
        check=True,
    )
    if args.repair_to_group_count is not None:
        if args.repair_to_group_count <= 0:
            parser.error("--repair-to-group-count must be positive")
        subprocess.run(
            [
                sys.executable,
                str(repair_script),
                *common,
                "--direction",
                args.final_direction,
                "--core-group-count",
                str(args.repair_to_group_count),
                "--board-members",
                str(
                    args.out
                    / args.csv.stem
                    / "40_split_board_merge_analysis"
                    / args.session
                    / "board_group_members.csv"
                ),
            ],
            check=True,
        )
        final_path = (
            args.out
            / args.csv.stem
            / "43_repair_to_fixed_group_count"
            / args.session
            / "final_groups.csv"
        )
        print(f"Final groups: {final_path}")
        return
    subprocess.run(
        [
            sys.executable,
            str(validation_script),
            *common,
            "--final-direction",
            args.final_direction,
        ],
        check=True,
    )
    final_path = (
        args.out
        / args.csv.stem
        / "41_validate_merged_groups"
        / args.session
        / "final_groups.csv"
    )
    print(f"Final groups: {final_path}")


if __name__ == "__main__":
    main()
