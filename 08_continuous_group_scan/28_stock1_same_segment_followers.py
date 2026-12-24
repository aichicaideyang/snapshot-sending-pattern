"""Find stocks that are always in the same increasing segment as stock 1."""

import argparse

from _stock1_follower_common import add_common_arguments, run_analysis


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    args = parser.parse_args()
    args.parser = parser
    run_analysis(
        args,
        mode="same_segment",
        output_name="28_stock1_same_segment_followers",
        relation_label="same increasing segment",
    )


if __name__ == "__main__":
    main()
