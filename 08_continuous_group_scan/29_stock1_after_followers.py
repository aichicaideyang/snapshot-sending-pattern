"""Find stocks that always arrive after stock 1 when both are present."""

import argparse

from _stock1_follower_common import add_common_arguments, run_analysis


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    args = parser.parse_args()
    args.parser = parser
    run_analysis(
        args,
        mode="after",
        output_name="29_stock1_after_followers",
        relation_label="candidate arrives after stock 1",
    )


if __name__ == "__main__":
    main()
