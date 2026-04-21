from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from time import time

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .data import SignalState, build_memory_features, discover_states, load_complex_iq


def align_pa_output(input_iq: np.ndarray, output_iq: np.ndarray) -> tuple[np.ndarray, int]:
    """Circularly align PA output to input and correct phase rotation."""
    u = input_iq[:, 0] + 1j * input_iq[:, 1]
    y = output_iq[:, 0] + 1j * output_iq[:, 1]

    correlation = np.fft.ifft(np.fft.fft(y) * np.conj(np.fft.fft(u)))
    peak_index = int(np.argmax(np.abs(correlation)))
    y_shifted = np.roll(y, -peak_index)

    gain = np.vdot(y_shifted, u) / max(np.vdot(y_shifted, y_shifted), 1e-12)
    y_aligned = y_shifted * np.exp(1j * np.angle(gain))
    aligned_iq = np.stack([y_aligned.real, y_aligned.imag], axis=1).astype(np.float32)
    return aligned_iq, peak_index


@dataclass
class PAPreparedState:
    metadata: SignalState
    inputs: np.ndarray
    targets: np.ndarray
    train_target_count: int
    val_target_count: int
    alignment_shift: int


def _nodpd_path_for_state(state: SignalState, data_root: Path) -> Path:
    power_token = str(state.power_dbm).replace(".", "")
    if state.power_dbm.is_integer():
        power_token = str(int(state.power_dbm))
    return data_root / "nodpd" / f"data_pa_ILC_{state.bandwidth_mhz:g}m_{power_token}db_test1.bin"


def prepare_pa_states(
    data_root: Path,
    memory_depth: int,
    train_ratio: float = 0.75,
) -> tuple[list[PAPreparedState], np.ndarray]:
    signal_states = discover_states(data_root)
    aligned_pairs: list[tuple[SignalState, np.ndarray, np.ndarray, int]] = []
    max_amplitude = 1e-6

    for state in signal_states:
        input_iq = load_complex_iq(state.signal_path)
        nodpd_path = _nodpd_path_for_state(state, data_root)
        output_iq = load_complex_iq(nodpd_path)
        usable = min(len(input_iq), len(output_iq), state.signal_len)
        input_iq = input_iq[:usable]
        output_iq = output_iq[:usable]
        aligned_output, shift = align_pa_output(input_iq, output_iq)
        max_amplitude = max(max_amplitude, float(np.abs(input_iq).max()), float(np.abs(aligned_output).max()))
        aligned_pairs.append((state, input_iq, aligned_output, shift))

    prepared: list[PAPreparedState] = []
    for state, input_iq, aligned_output, shift in aligned_pairs:
        input_iq = input_iq / max_amplitude
        aligned_output = aligned_output / max_amplitude

        inferred_train = int(len(input_iq) * train_ratio)
        inferred_val = len(input_iq) - inferred_train
        if inferred_train <= memory_depth or inferred_val <= 0:
            raise ValueError("Train/validation split is too small for the chosen memory depth")

        inputs = build_memory_features(input_iq, memory_depth)
        targets = aligned_output[memory_depth:]
        prepared.append(
            PAPreparedState(
                metadata=state,
                inputs=inputs.astype(np.float32),
                targets=targets.astype(np.float32),
                train_target_count=inferred_train - memory_depth,
                val_target_count=inferred_val,
                alignment_shift=shift,
            )
        )

    return prepared, np.array([max_amplitude], dtype=np.float32)


class PAWindowDataset(Dataset):
    def __init__(self, prepared_states: list[PAPreparedState], split: str) -> None:
        if split not in {"train", "val"}:
            raise ValueError("split must be 'train' or 'val'")
        self.samples: list[tuple[torch.Tensor, torch.Tensor, int]] = []
        for state_idx, state in enumerate(prepared_states):
            cutoff = state.train_target_count
            local_slice = slice(0, cutoff) if split == "train" else slice(cutoff, cutoff + state.val_target_count)
            inputs = state.inputs[local_slice]
            targets = state.targets[local_slice]
            for row in range(len(targets)):
                self.samples.append(
                    (
                        torch.from_numpy(inputs[row]),
                        torch.from_numpy(targets[row]),
                        state_idx,
                    )
                )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        return self.samples[index]


def collate_pa_batch(batch):
    inputs = torch.stack([item[0] for item in batch])
    targets = torch.stack([item[1] for item in batch])
    states = torch.tensor([item[2] for item in batch], dtype=torch.long)
    return inputs, targets, states


class RVTDNN(nn.Module):
    def __init__(self, memory_depth: int = 8, hidden_dims: tuple[int, int, int] = (64, 32, 16)):
        super().__init__()
        self.memory_depth = memory_depth
        input_dim = 2 * (memory_depth + 1)
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dims[0]),
            nn.Tanh(),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.Tanh(),
            nn.Linear(hidden_dims[1], hidden_dims[2]),
            nn.Tanh(),
            nn.Linear(hidden_dims[2], 2),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.network(inputs)


@dataclass
class PATrainConfig:
    data_root: str = "data"
    output_root: str = "outputs"
    memory_depth: int = 8
    batch_size: int = 512
    epochs: int = 120
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    train_ratio: float = 0.75
    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    hidden_dims: tuple[int, int, int] = (64, 32, 16)


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def nmse_db(prediction: torch.Tensor, target: torch.Tensor) -> float:
    numerator = torch.sum((prediction - target) ** 2).item()
    denominator = torch.sum(target ** 2).item()
    denominator = max(denominator, 1e-12)
    return 10.0 * torch.log10(torch.tensor(numerator / denominator)).item()


def run_pa_epoch(
    model: RVTDNN,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, float]:
    is_train = optimizer is not None
    total_loss = 0.0
    all_predictions: list[torch.Tensor] = []
    all_targets: list[torch.Tensor] = []

    model.train(is_train)
    for inputs, targets, _ in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)
        predictions = model(inputs)
        loss = criterion(predictions, targets)
        if is_train:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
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


def evaluate_pa_per_state(
    model: RVTDNN,
    prepared_states: list[PAPreparedState],
    config: PATrainConfig,
) -> dict[str, dict[str, float]]:
    criterion = nn.MSELoss()
    device = torch.device(config.device)
    metrics: dict[str, dict[str, float]] = {}
    for state in prepared_states:
        cutoff = state.train_target_count
        end = cutoff + state.val_target_count
        inputs = torch.from_numpy(state.inputs[cutoff:end]).to(device)
        targets = torch.from_numpy(state.targets[cutoff:end]).to(device)
        with torch.no_grad():
            predictions = model(inputs)
            loss = criterion(predictions, targets).item()
        metrics[state.metadata.name] = {
            "bandwidth_mhz": state.metadata.bandwidth_mhz,
            "power_dbm": state.metadata.power_dbm,
            "alignment_shift": state.alignment_shift,
            "val_loss": loss,
            "val_nmse_db": nmse_db(predictions.cpu(), targets.cpu()),
        }
    return metrics


def plot_pa_training_history(history: list[dict[str, float]], run_dir: Path) -> None:
    epochs = [item["epoch"] for item in history]
    train_loss = [item["train_loss"] for item in history]
    val_loss = [item["val_loss"] for item in history]
    train_nmse = [item["train_nmse_db"] for item in history]
    val_nmse = [item["val_nmse_db"] for item in history]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, train_loss, label="Train Loss")
    axes[0].plot(epochs, val_loss, label="Val Loss")
    axes[0].set_title("PA Modeling Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, train_nmse, label="Train NMSE")
    axes[1].plot(epochs, val_nmse, label="Val NMSE")
    axes[1].set_title("PA Modeling NMSE")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("NMSE (dB)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(run_dir / "training_curves.png", dpi=200)
    plt.close(fig)


def train_pa_model(config: PATrainConfig) -> Path:
    set_seed(config.seed)
    prepared_states, normalization = prepare_pa_states(
        data_root=Path(config.data_root),
        memory_depth=config.memory_depth,
        train_ratio=config.train_ratio,
    )

    train_dataset = PAWindowDataset(prepared_states, split="train")
    val_dataset = PAWindowDataset(prepared_states, split="val")
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=collate_pa_batch,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=collate_pa_batch,
    )

    device = torch.device(config.device)
    model = RVTDNN(memory_depth=config.memory_depth, hidden_dims=config.hidden_dims).to(device)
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
    criterion = nn.MSELoss()

    run_dir = Path(config.output_root) / f"pa_rvtdnn_{int(time())}"
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = run_dir / "best_model.pt"

    history: list[dict[str, float]] = []
    best_val_loss = float("inf")
    for epoch in range(1, config.epochs + 1):
        train_metrics = run_pa_epoch(model, train_loader, criterion, device, optimizer)
        with torch.no_grad():
            val_metrics = run_pa_epoch(model, val_loader, criterion, device)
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
                    "normalization": normalization.tolist(),
                },
                checkpoint_path,
            )

    model.load_state_dict(torch.load(checkpoint_path, map_location=device)["model_state_dict"])
    state_metrics = evaluate_pa_per_state(model, prepared_states, config)

    (run_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (run_dir / "state_metrics.json").write_text(json.dumps(state_metrics, indent=2), encoding="utf-8")
    (run_dir / "config.json").write_text(
        json.dumps(
            {
                **asdict(config),
                "normalization": {"amplitude_scale": float(normalization[0])},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    plot_pa_training_history(history, run_dir)
    return run_dir


def load_pa_model(checkpoint_path: Path, device: str) -> tuple[RVTDNN, dict]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config = checkpoint["config"]
    normalization = checkpoint["normalization"]
    hidden_dims = tuple(config.get("hidden_dims", (64, 32, 16)))
    model = RVTDNN(memory_depth=config["memory_depth"], hidden_dims=hidden_dims).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, {"config": config, "normalization": normalization}


def infer_pa_signal(
    model: RVTDNN,
    input_iq: np.ndarray,
    amplitude_scale: float,
    device: str,
) -> np.ndarray:
    normalized_input = input_iq / amplitude_scale
    memory_depth = model.memory_depth
    features = build_memory_features(normalized_input, memory_depth)
    with torch.no_grad():
        prediction = model(torch.from_numpy(features).to(device)).cpu().numpy()
    output = normalized_input.copy()
    output[memory_depth:] = prediction
    return output
