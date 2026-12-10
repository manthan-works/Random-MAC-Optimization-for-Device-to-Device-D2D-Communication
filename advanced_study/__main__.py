"""Command-line entry point: python -m advanced_study --preset smoke."""

import argparse

from .experiment import run_experiment


def main():
    parser = argparse.ArgumentParser(description="Run the isolated advanced D2D IRSA study.")
    parser.add_argument("--preset", choices=("smoke", "standard"), default="smoke")
    parser.add_argument("--output-root", default=None,
                        help="Parent directory for a fresh output folder.")
    args = parser.parse_args()
    run_experiment(args.preset, args.output_root)


if __name__ == "__main__":
    main()
