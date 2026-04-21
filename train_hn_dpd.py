from __future__ import annotations

import argparse
from pathlib import Path

from nn_dpd.data import prepare_states
from nn_dpd.train import TrainConfig, train_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train HNR2TDNN, HG-R2TDNN, R2TDNN, or SVDEN DPD models.")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--output-root", default="outputs")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=288)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--memory-depth", type=int, default=8)
    parser.add_argument("--train-ratio", type=float, default=0.75)
    parser.add_argument("--model", default="HNR2TDNN", choices=["HNR2TDNN", "HGR2TDNN", "HG-R2TDNN", "R2TDNN", "SVDEN"])
    parser.add_argument("--single-state", action="store_true")
    parser.add_argument("--input-file", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.single_state and not args.input_file:
        raise SystemExit("--single-state requires --input-file")
    default_device = "cuda" if TrainConfig().device == "cuda" else "cpu"
    config = TrainConfig(
        data_root=args.data_root,
        output_root=args.output_root,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        memory_depth=args.memory_depth,
        train_ratio=args.train_ratio,
        model_name=args.model,
        single_state=args.single_state,
        input_file=args.input_file,
        seed=args.seed,
        device=args.device or default_device,
    )
    prepared_states, normalization = prepare_states(
        data_root=Path(args.data_root),
        memory_depth=config.memory_depth,
        train_ratio=config.train_ratio,
        input_file=Path(config.input_file) if config.single_state and config.input_file else None,
    )
    run_dir = train_model(prepared_states, normalization.tolist(), config)
    print(f"Training artifacts saved to: {run_dir}")


if __name__ == "__main__":
    main()
