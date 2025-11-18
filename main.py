# main.py

import argparse
from train import train_model
from predict import run_inference


def main():
    parser = argparse.ArgumentParser(description="Tesla LSTM Forecasting")
    parser.add_argument(
        "--mode",
        type=str,
        default="train",
        choices=["train", "predict"],
        help="train or predict"
    )

    args = parser.parse_args()

    if args.mode == "train":
        print("🚀 Starting training...")
        train_model()

    elif args.mode == "predict":
        print("🔮 Running inference...")
        run_inference()


if __name__ == "__main__":
    main()
