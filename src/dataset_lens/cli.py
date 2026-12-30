from __future__ import annotations

import argparse
import sys

from dataset_lens.data import (
    format_inspection_report,
    inspect_dataframe,
    load_csv,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dataset-lens",
        description="Tabular ML experimentation, evaluation, and prediction tool.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # 1. inspect command
    inspect_parser = subparsers.add_parser(
        "inspect", help="Load and inspect a CSV dataset."
    )
    inspect_parser.add_argument(
        "--data", required=True, help="Path to the input CSV file."
    )

    # 2. train command
    train_parser = subparsers.add_parser(
        "train", help="Preprocess data, train models, and generate evaluation report."
    )
    train_parser.add_argument(
        "--data", required=True, help="Path to the training CSV file."
    )
    train_parser.add_argument(
        "--target", required=True, help="Name of the target column to predict."
    )
    train_parser.add_argument(
        "--task",
        required=True,
        choices=["classification", "regression"],
        help="ML task type.",
    )
    train_parser.add_argument(
        "--output",
        default="outputs/run",
        help="Directory to save models, metrics, and plots.",
    )

    # 3. predict command
    predict_parser = subparsers.add_parser(
        "predict", help="Run predictions on new data using a saved model pipeline."
    )
    predict_parser.add_argument(
        "--model", required=True, help="Path to saved .joblib model pipeline."
    )
    predict_parser.add_argument(
        "--data", required=True, help="Path to new CSV file for prediction."
    )
    predict_parser.add_argument(
        "--output",
        default="predictions.csv",
        help="Path to save output predictions CSV.",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "inspect":
        try:
            df = load_csv(args.data)
            summary = inspect_dataframe(df)
            print(format_inspection_report(summary, args.data))
        except (FileNotFoundError, ValueError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
    elif args.command == "train":
        print(
            f"[stub] Training ({args.task}) on {args.data}, "
            f"target={args.target}, output={args.output}"
        )
    elif args.command == "predict":
        print(
            f"[stub] Predicting with {args.model} on {args.data} -> {args.output}"
        )

    return 0