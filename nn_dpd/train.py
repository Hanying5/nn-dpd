from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from time import time

import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader

from .data import (
    BalancedStateBatchSampler,
    PreparedState,
    StateWindowDataset,
    collate_iq_batch,
)
from .model import create_model


@dataclass
class TrainConfig:
    data_root: str = "data"
    output_root: str = "outputs"
    memory_depth: int = 8
    batch_size: int = 288
    epochs: int = 120
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    train_ratio: float = 0.75
    model_name: str = "HNR2TDNN"
    single_state: bool = False
    input_file: str | None = None
    loss_name: str = "mse"
    grad_clip_norm: float | None = None
    feature_mode: str = "iq"
    condition_mode: str = "continuous"
    hn_conditioning_mode: str = "output"
    hn_use_shortcuts: bool = False
    joint_hidden_dims: tuple[int, int, int] = (36, 18, 12)
    hyper_hidden_dims: tuple[int, int] = (36, 28)
    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def nmse_db(prediction: torch.Tensor, target: torch.Tensor) -> float:
    numerator = torch.sum((prediction - target) ** 2).item()
    denominator = torch.sum(target ** 2).item()
    denominator = max(denominator, 1e-12)
    return 10.0 * torch.log10(torch.tensor(numerator / denominator)).item()


def make_dataloaders(
    prepared_states: list[PreparedState],
    config: TrainConfig,
) -> tuple[DataLoader, DataLoader]:
    train_dataset = StateWindowDataset(prepared_states, split="train")
    val_dataset = StateWindowDataset(prepared_states, split="val")
    if len(prepared_states) > 1:
        train_sampler = BalancedStateBatchSampler(train_dataset, batch_size=config.batch_size)
        train_loader = DataLoader(
            train_dataset,
            batch_sampler=train_sampler,
            collate_fn=collate_iq_batch,
        )
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=config.batch_size,
            shuffle=True,
            collate_fn=collate_iq_batch,
        )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=collate_iq_batch,
    )
    return train_loader, val_loader


def create_loss(loss_name: str) -> nn.Module:
    name = loss_name.lower()
    if name == "mse":
        return nn.MSELoss()
    if name == "smoothl1":
        return nn.SmoothL1Loss(beta=0.01)
    raise ValueError(f"Unsupported loss: {loss_name}")


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    grad_clip_norm: float | None = None,
) -> dict[str, float]:
    is_train = optimizer is not None
    total_loss = 0.0
    all_predictions: list[torch.Tensor] = []
    all_targets: list[torch.Tensor] = []

    model.train(is_train)
    for inputs, conditions, targets, _ in loader:
        inputs = inputs.to(device)
        conditions = conditions.to(device)
        targets = targets.to(device)

        predictions = model(inputs, conditions)
        loss = criterion(predictions, targets)

        if is_train:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if grad_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()

        total_loss += loss.item() * len(inputs)
        all_predictions.append(predictions.detach().cpu())
        all_targets.append(targets.detach().cpu())

    prediction = torch.cat(all_predictions, dim=0)
    target = torch.cat(all_targets, dim=0)
    return {
        "loss": total_loss / max(len(loader.dataset), 1),
        "nmse_db": nmse_db(prediction, target),
    }


def evaluate_per_state(
    model: nn.Module,
    prepared_states: list[PreparedState],
    config: TrainConfig,
) -> dict[str, dict[str, float]]:
    device = torch.device(config.device)
    criterion = nn.MSELoss()
    metrics: dict[str, dict[str, float]] = {}
    for state in prepared_states:
        cutoff = state.train_target_count
        end = cutoff + state.val_target_count
        inputs = torch.from_numpy(state.inputs[cutoff:end]).to(device)
        conditions = torch.from_numpy(state.conditions[cutoff:end]).to(device)
        targets = torch.from_numpy(state.targets[cutoff:end]).to(device)
        with torch.no_grad():
            predictions = model(inputs, conditions)
            loss = criterion(predictions, targets).item()
        metrics[state.metadata.name] = {
            "bandwidth_mhz": state.metadata.bandwidth_mhz,
            "power_dbm": state.metadata.power_dbm,
            "val_loss": loss,
            "val_nmse_db": nmse_db(predictions.cpu(), targets.cpu()),
        }
    return metrics


def plot_training_history(history: list[dict[str, float]], run_dir: Path) -> None:
    epochs = [item["epoch"] for item in history]
    train_loss = [item["train_loss"] for item in history]
    val_loss = [item["val_loss"] for item in history]
    train_nmse = [item["train_nmse_db"] for item in history]
    val_nmse = [item["val_nmse_db"] for item in history]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, train_loss, label="Train Loss")
    axes[0].plot(epochs, val_loss, label="Val Loss")
    axes[0].set_title("Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, train_nmse, label="Train NMSE")
    axes[1].plot(epochs, val_nmse, label="Val NMSE")
    axes[1].set_title("Training NMSE")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("NMSE (dB)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(run_dir / "training_curves.png", dpi=200)
    plt.close(fig)


def train_model(
    prepared_states: list[PreparedState],
    normalization: list[float],
    config: TrainConfig,
) -> Path:
    set_seed(config.seed)
    output_root = Path(config.output_root)
    run_dir = output_root / f"{config.model_name.lower()}_{int(time())}"
    run_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(config.device)
    model = create_model(
        config.model_name,
        memory_depth=config.memory_depth,
        joint_hidden_dims=config.joint_hidden_dims,
        hyper_hidden_dims=config.hyper_hidden_dims,
        input_dim=prepared_states[0].inputs.shape[1],
        condition_dim=prepared_states[0].conditions.shape[1],
        hn_conditioning_mode=config.hn_conditioning_mode,
        hn_use_shortcuts=config.hn_use_shortcuts,
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=10,
    )
    criterion = create_loss(config.loss_name)
    train_loader, val_loader = make_dataloaders(prepared_states, config)

    history: list[dict[str, float]] = []
    best_val_loss = float("inf")
    checkpoint_path = run_dir / "best_model.pt"

    for epoch in range(1, config.epochs + 1):
        train_metrics = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer,
            grad_clip_norm=config.grad_clip_norm,
        )
        with torch.no_grad():
            val_metrics = run_epoch(model, val_loader, criterion, device)
        scheduler.step(val_metrics["loss"])

        epoch_metrics = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_nmse_db": train_metrics["nmse_db"],
            "val_loss": val_metrics["loss"],
            "val_nmse_db": val_metrics["nmse_db"],
            "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(epoch_metrics)
        print(
            f"Epoch {epoch:03d} | "
            f"train_loss={epoch_metrics['train_loss']:.6e} | "
            f"val_loss={epoch_metrics['val_loss']:.6e} | "
            f"train_nmse={epoch_metrics['train_nmse_db']:.2f} dB | "
            f"val_nmse={epoch_metrics['val_nmse_db']:.2f} dB"
        )

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": asdict(config),
                    "normalization": normalization,
                    "model_name": config.model_name,
                },
                checkpoint_path,
            )

    model.load_state_dict(torch.load(checkpoint_path, map_location=device)["model_state_dict"])
    per_state_metrics = evaluate_per_state(model, prepared_states, config)

    (run_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (run_dir / "state_metrics.json").write_text(
        json.dumps(per_state_metrics, indent=2),
        encoding="utf-8",
    )
    (run_dir / "config.json").write_text(
        json.dumps(
            {
                **asdict(config),
                "normalization": {
                    "bandwidth_max_mhz": normalization[0],
                    "power_max_dbm": normalization[1],
                    "amplitude_scale": normalization[2],
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    plot_training_history(history, run_dir)
    return run_dir
