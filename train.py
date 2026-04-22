from __future__ import annotations

import argparse
from pathlib import Path

from nn_dpd.data import prepare_states
from nn_dpd.paper_models import PaperTrainConfig, train_one_model
from nn_dpd.train import TrainConfig, train_model


PAPER_MODELS = {"RVTDCNN", "MODULAR1DCNN", "PHNN"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train unified DPD models including HN-R2TDNN family and paper-derived CNN/PHNN models."
    )
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--output-root", default="outputs")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=288)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--memory-depth", type=int, default=8)
    parser.add_argument("--train-ratio", type=float, default=0.75)
    parser.add_argument(
        "--model",
        default="HNR2TDNN",
        choices=[
            "HNR2TDNN",
            "HGR2TDNN",
            "HG-R2TDNN",
            "R2TDNN",
            "SVDEN",
            "RVTDCNN",
            "Modular1DCNN",
            "PHNN",
        ],
    )
    parser.add_argument("--single-state", action="store_true")
    parser.add_argument("--input-file", default=None)
    parser.add_argument("--loss", default="mse", choices=["mse", "smoothl1"])
    parser.add_argument("--grad-clip-norm", type=float, default=None)
    parser.add_argument("--feature-mode", default="iq", choices=["iq", "augmented", "polynomial"])
    parser.add_argument("--condition-mode", default="continuous", choices=["continuous", "onehot"])
    parser.add_argument("--hn-conditioning-mode", default="output", choices=["output", "full"])
    parser.add_argument("--hn-use-shortcuts", action="store_true")
    parser.add_argument("--joint-hidden-dims", type=int, nargs=3, default=(36, 18, 12))
    parser.add_argument("--hyper-hidden-dims", type=int, nargs=2, default=(36, 28))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_key = args.model.upper()

    if args.single_state and not args.input_file:
        raise SystemExit("--single-state requires --input-file")

    if model_key in PAPER_MODELS:
        default_device = "cuda" if PaperTrainConfig().device == "cuda" else "cpu"
        if model_key != "PHNN" and not args.input_file:
            raise SystemExit("RVTDCNN and Modular1DCNN require --input-file for single-state training")
        paper_config = PaperTrainConfig(
            data_root=args.data_root,
            output_root=args.output_root,
            model_name=args.model,
            memory_depth=args.memory_depth,
            batch_size=args.batch_size,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            train_ratio=args.train_ratio,
            input_file=args.input_file,
            seed=args.seed,
            device=args.device or default_device,
        )
        run_dir = train_one_model(paper_config)
        print(f"Training artifacts saved to: {run_dir}")
        return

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
        loss_name=args.loss,
        grad_clip_norm=args.grad_clip_norm,
        feature_mode=args.feature_mode,
        condition_mode=args.condition_mode,
        hn_conditioning_mode=args.hn_conditioning_mode,
        hn_use_shortcuts=args.hn_use_shortcuts,
        joint_hidden_dims=tuple(args.joint_hidden_dims),
        hyper_hidden_dims=tuple(args.hyper_hidden_dims),
        seed=args.seed,
        device=args.device or default_device,
    )
    prepared_states, normalization = prepare_states(
        data_root=Path(args.data_root),
        memory_depth=config.memory_depth,
        train_ratio=config.train_ratio,
        input_file=Path(config.input_file) if config.single_state and config.input_file else None,
        feature_mode=config.feature_mode,
        condition_mode=config.condition_mode,
    )
    run_dir = train_model(prepared_states, normalization.tolist(), config)
    print(f"Training artifacts saved to: {run_dir}")


if __name__ == "__main__":
    main()
