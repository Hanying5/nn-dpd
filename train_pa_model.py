from __future__ import annotations

import argparse

from nn_dpd.pa import PATrainConfig, train_pa_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an RVTDNN PA behavioral model using all available states.")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--output-root", default="outputs")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--memory-depth", type=int, default=8)
    parser.add_argument("--train-ratio", type=float, default=0.75)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    default_device = "cuda" if PATrainConfig().device == "cuda" else "cpu"
    config = PATrainConfig(
        data_root=args.data_root,
        output_root=args.output_root,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        memory_depth=args.memory_depth,
        train_ratio=args.train_ratio,
        seed=args.seed,
        device=args.device or default_device,
    )
    run_dir = train_pa_model(config)
    print(f"PA training artifacts saved to: {run_dir}")


if __name__ == "__main__":
    main()
