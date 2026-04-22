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

from .data import SignalState, discover_states, load_complex_iq, select_states


def build_iq_memory(sequence: np.ndarray, memory_depth: int, horizon: int = 1) -> np.ndarray:
    usable = len(sequence) - memory_depth - horizon + 1
    if usable <= 0:
        raise ValueError("sequence too short for memory_depth and horizon")
    features = []
    for idx in range(usable):
        end = idx + memory_depth + 1
        window = sequence[idx:end][::-1]
        features.append(window.reshape(-1))
    return np.asarray(features, dtype=np.float32)


def build_rvtdcnn_features(sequence: np.ndarray, memory_depth: int, horizon: int = 1) -> np.ndarray:
    usable = len(sequence) - memory_depth - horizon + 1
    if usable <= 0:
        raise ValueError("sequence too short for memory_depth and horizon")
    features = []
    for idx in range(usable):
        end = idx + memory_depth + 1
        window = sequence[idx:end][::-1]
        complex_window = window[:, 0] + 1j * window[:, 1]
        amp = np.abs(complex_window)
        matrix = np.stack(
            [
                window[:, 0],
                window[:, 1],
                amp,
                amp**2,
                amp**3,
            ],
            axis=0,
        )
        features.append(matrix)
    return np.asarray(features, dtype=np.float32)


def build_target_windows(sequence: np.ndarray, memory_depth: int, horizon: int) -> np.ndarray:
    usable = len(sequence) - memory_depth - horizon + 1
    if usable <= 0:
        raise ValueError("sequence too short for memory_depth and horizon")
    targets = []
    for idx in range(usable):
        start = idx + memory_depth
        target_window = sequence[start : start + horizon]
        targets.append(target_window.reshape(-1))
    return np.asarray(targets, dtype=np.float32)


def build_onehot_conditions(states: list[SignalState]) -> dict[str, np.ndarray]:
    unique_bandwidths = sorted({state.bandwidth_mhz for state in states})
    unique_powers = sorted({state.power_dbm for state in states})
    bw_index = {value: idx for idx, value in enumerate(unique_bandwidths)}
    power_index = {value: idx for idx, value in enumerate(unique_powers)}
    mapping: dict[str, np.ndarray] = {}
    for state in states:
        condition = np.zeros(len(unique_bandwidths) + len(unique_powers), dtype=np.float32)
        condition[bw_index[state.bandwidth_mhz]] = 1.0
        condition[len(unique_bandwidths) + power_index[state.power_dbm]] = 1.0
        mapping[state.name] = condition
    return mapping


@dataclass
class PaperPreparedState:
    metadata: SignalState
    inputs: np.ndarray
    targets: np.ndarray
    conditions: np.ndarray
    train_count: int
    val_count: int


@dataclass
class PaperTrainConfig:
    data_root: str = "data"
    output_root: str = "outputs"
    model_name: str = "RVTDCNN"
    memory_depth: int = 8
    batch_size: int = 256
    epochs: int = 40
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    train_ratio: float = 0.75
    input_file: str | None = None
    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def nmse_db(reference: np.ndarray, estimate: np.ndarray) -> float:
    error_power = np.sum(np.abs(reference - estimate) ** 2)
    reference_power = np.sum(np.abs(reference) ** 2)
    reference_power = max(reference_power, 1e-12)
    return float(10.0 * np.log10(error_power / reference_power))


def get_model_spec(model_name: str) -> dict:
    name = model_name.upper()
    if name == "RVTDCNN":
        return {
            "feature_builder": build_rvtdcnn_features,
            "horizon": 1,
            "single_state": True,
        }
    if name == "MODULAR1DCNN":
        return {
            "feature_builder": build_iq_memory,
            "horizon": 1,
            "single_state": True,
        }
    if name == "PHNN":
        return {
            "feature_builder": build_iq_memory,
            "horizon": 4,
            "single_state": False,
        }
    raise ValueError(f"Unsupported paper model: {model_name}")


class RVTDCNNModel(nn.Module):
    def __init__(self, memory_depth: int = 8, conv_filters: int = 3, fc_dim: int = 20):
        super().__init__()
        self.memory_depth = memory_depth
        self.output_horizon = 1
        self.conv = nn.Conv2d(1, conv_filters, kernel_size=(3, 3))
        conv_h = 5 - 3 + 1
        conv_w = (memory_depth + 1) - 3 + 1
        self.fc = nn.Sequential(
            nn.Tanh(),
            nn.Flatten(),
            nn.Linear(conv_filters * conv_h * conv_w, fc_dim),
            nn.Tanh(),
            nn.Linear(fc_dim, 2),
        )

    def forward(self, inputs: torch.Tensor, conditions: torch.Tensor | None = None) -> torch.Tensor:
        if inputs.ndim == 3:
            inputs = inputs.unsqueeze(1)
        return self.fc(self.conv(inputs))


class Modular1DCNNModel(nn.Module):
    def __init__(self, memory_depth: int = 8, channels: int = 20, kernel_size: int = 5):
        super().__init__()
        self.memory_depth = memory_depth
        self.output_horizon = 1
        padding = kernel_size // 2
        self.net = nn.Sequential(
            nn.Conv1d(2, channels, kernel_size=kernel_size, padding=padding),
            nn.ReLU(),
            nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=padding),
            nn.ReLU(),
        )
        self.output = nn.Linear(channels * (memory_depth + 1), 2)

    def forward(self, inputs: torch.Tensor, conditions: torch.Tensor | None = None) -> torch.Tensor:
        if inputs.ndim == 2:
            inputs = inputs.view(inputs.shape[0], self.memory_depth + 1, 2).transpose(1, 2)
        features = self.net(inputs).reshape(inputs.shape[0], -1)
        return self.output(features)


class PHNNModel(nn.Module):
    def __init__(self, memory_depth: int = 8, hidden_dim: int = 32, condition_dim: int = 6, horizon: int = 4):
        super().__init__()
        self.memory_depth = memory_depth
        self.output_horizon = horizon
        input_dim = 2 * (memory_depth + 1) + condition_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim, bias=False),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim, bias=False),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2 * horizon, bias=False),
        )

    def forward(self, inputs: torch.Tensor, conditions: torch.Tensor | None = None) -> torch.Tensor:
        if conditions is None:
            raise ValueError("PHNN requires one-hot state conditions")
        fused = torch.cat([inputs, conditions], dim=1)
        return self.net(fused)


def create_paper_model(model_name: str, memory_depth: int = 8) -> nn.Module:
    name = model_name.upper()
    if name == "RVTDCNN":
        return RVTDCNNModel(memory_depth=memory_depth)
    if name == "MODULAR1DCNN":
        return Modular1DCNNModel(memory_depth=memory_depth)
    if name == "PHNN":
        return PHNNModel(memory_depth=memory_depth)
    raise ValueError(f"Unsupported paper model: {model_name}")


def prepare_paper_states(config: PaperTrainConfig) -> tuple[list[PaperPreparedState], dict]:
    all_states = discover_states(Path(config.data_root))
    train_states = select_states(all_states, Path(config.input_file) if config.input_file else None)
    amplitude_scale = max(float(np.abs(load_complex_iq(state.signal_path)).max()) for state in all_states)
    amplitude_scale = max(amplitude_scale, 1e-6)
    onehot_map = build_onehot_conditions(all_states)
    spec = get_model_spec(config.model_name)

    prepared: list[PaperPreparedState] = []
    for state in train_states:
        signal = load_complex_iq(state.signal_path) / amplitude_scale
        target = load_complex_iq(state.target_path) / amplitude_scale
        usable = min(len(signal), len(target), state.signal_len)
        signal = signal[:usable]
        target = target[:usable]

        inputs = spec["feature_builder"](signal, config.memory_depth, spec["horizon"])
        targets = build_target_windows(target, config.memory_depth, spec["horizon"])
        train_cutoff_raw = int(usable * config.train_ratio)
        train_count = max(train_cutoff_raw - config.memory_depth - spec["horizon"] + 1, 1)
        val_count = max(len(targets) - train_count, 1)
        train_count = len(targets) - val_count
        conditions = np.tile(onehot_map[state.name], (len(targets), 1))
        prepared.append(
            PaperPreparedState(
                metadata=state,
                inputs=inputs.astype(np.float32),
                targets=targets.astype(np.float32),
                conditions=conditions.astype(np.float32),
                train_count=train_count,
                val_count=val_count,
            )
        )

    metadata = {
        "amplitude_scale": amplitude_scale,
        "onehot_map": {key: value.tolist() for key, value in onehot_map.items()},
        "condition_dim": len(next(iter(onehot_map.values()))),
        "all_state_names": [state.name for state in all_states],
    }
    return prepared, metadata


class PaperDataset(Dataset):
    def __init__(self, states: list[PaperPreparedState], split: str) -> None:
        if split not in {"train", "val"}:
            raise ValueError("split must be train or val")
        self.samples: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]] = []
        for state_idx, state in enumerate(states):
            cutoff = state.train_count
            sl = slice(0, cutoff) if split == "train" else slice(cutoff, cutoff + state.val_count)
            for x, c, y in zip(state.inputs[sl], state.conditions[sl], state.targets[sl], strict=False):
                self.samples.append((torch.from_numpy(x), torch.from_numpy(c), torch.from_numpy(y), state_idx))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        return self.samples[index]


def collate_paper_batch(batch):
    inputs = torch.stack([item[0] for item in batch])
    conditions = torch.stack([item[1] for item in batch])
    targets = torch.stack([item[2] for item in batch])
    states = torch.tensor([item[3] for item in batch], dtype=torch.long)
    return inputs, conditions, targets, states


def train_one_model(config: PaperTrainConfig) -> Path:
    set_seed(config.seed)
    prepared_states, meta = prepare_paper_states(config)
    model = create_paper_model(config.model_name, memory_depth=config.memory_depth).to(config.device)
    train_loader = DataLoader(
        PaperDataset(prepared_states, split="train"),
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=collate_paper_batch,
    )
    val_loader = DataLoader(
        PaperDataset(prepared_states, split="val"),
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=collate_paper_batch,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    criterion = nn.MSELoss()

    run_dir = Path(config.output_root) / f"{config.model_name.lower()}_{int(time())}"
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = run_dir / "best_model.pt"
    history: list[dict[str, float]] = []
    best_val = float("inf")

    for epoch in range(1, config.epochs + 1):
        model.train()
        train_loss = 0.0
        train_predictions: list[np.ndarray] = []
        train_targets: list[np.ndarray] = []
        for inputs, conditions, targets, _ in train_loader:
            inputs = inputs.to(config.device)
            conditions = conditions.to(config.device)
            targets = targets.to(config.device)
            predictions = model(inputs, conditions)
            loss = criterion(predictions, targets)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(inputs)
            train_predictions.append(predictions.detach().cpu().numpy())
            train_targets.append(targets.detach().cpu().numpy())

        model.eval()
        val_loss = 0.0
        val_predictions: list[np.ndarray] = []
        val_targets: list[np.ndarray] = []
        with torch.no_grad():
            for inputs, conditions, targets, _ in val_loader:
                inputs = inputs.to(config.device)
                conditions = conditions.to(config.device)
                targets = targets.to(config.device)
                predictions = model(inputs, conditions)
                val_loss += criterion(predictions, targets).item() * len(inputs)
                val_predictions.append(predictions.cpu().numpy())
                val_targets.append(targets.cpu().numpy())

        metrics = {
            "epoch": epoch,
            "train_loss": train_loss / max(len(train_loader.dataset), 1),
            "val_loss": val_loss / max(len(val_loader.dataset), 1),
            "train_nmse_db": nmse_db(np.concatenate(train_targets, axis=0), np.concatenate(train_predictions, axis=0)),
            "val_nmse_db": nmse_db(np.concatenate(val_targets, axis=0), np.concatenate(val_predictions, axis=0)),
        }
        history.append(metrics)
        print(
            f"[{config.model_name}] Epoch {epoch:03d} | "
            f"train_loss={metrics['train_loss']:.6e} | val_loss={metrics['val_loss']:.6e} | "
            f"train_nmse={metrics['train_nmse_db']:.2f} dB | val_nmse={metrics['val_nmse_db']:.2f} dB"
        )
        if metrics["val_loss"] < best_val:
            best_val = metrics["val_loss"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": asdict(config),
                    "model_name": config.model_name,
                    "meta": meta,
                },
                checkpoint_path,
            )

    plot_loss_history(history, run_dir)
    (run_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (run_dir / "config.json").write_text(json.dumps(asdict(config), indent=2), encoding="utf-8")
    return run_dir


def plot_loss_history(history: list[dict[str, float]], run_dir: Path) -> None:
    epochs = [item["epoch"] for item in history]
    train_loss = [item["train_loss"] for item in history]
    val_loss = [item["val_loss"] for item in history]
    train_nmse = [item["train_nmse_db"] for item in history]
    val_nmse = [item["val_nmse_db"] for item in history]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, train_loss, label="Train")
    axes[0].plot(epochs, val_loss, label="Val")
    axes[0].set_title("Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    axes[1].plot(epochs, train_nmse, label="Train")
    axes[1].plot(epochs, val_nmse, label="Val")
    axes[1].set_title("Training NMSE")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("NMSE (dB)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(run_dir / "training_curves.png", dpi=200)
    plt.close(fig)


def load_paper_model(checkpoint_path: Path, device: str) -> tuple[nn.Module, dict]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config = checkpoint["config"]
    model = create_paper_model(checkpoint["model_name"], memory_depth=config["memory_depth"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def infer_state_signal(model: nn.Module, checkpoint: dict, state: SignalState, data_root: Path, device: str) -> tuple[np.ndarray, float]:
    config = checkpoint["config"]
    meta = checkpoint["meta"]
    model_name = checkpoint["model_name"].upper()
    spec = get_model_spec(model_name)
    amplitude_scale = float(meta["amplitude_scale"])
    signal = load_complex_iq(state.signal_path) / amplitude_scale
    target = load_complex_iq(state.target_path) / amplitude_scale
    usable = min(len(signal), len(target), state.signal_len)
    signal = signal[:usable]
    target = target[:usable]
    inputs = spec["feature_builder"](signal, config["memory_depth"], spec["horizon"])
    cond = np.tile(np.asarray(meta["onehot_map"][state.name], dtype=np.float32), (len(inputs), 1))

    with torch.no_grad():
        predictions = model(
            torch.from_numpy(inputs).to(device),
            torch.from_numpy(cond).to(device),
        ).cpu().numpy()

    if spec["horizon"] == 1:
        output = signal.copy()
        output[config["memory_depth"] :] = predictions.reshape(-1, 2)
    else:
        horizon = spec["horizon"]
        output = np.zeros_like(signal)
        counts = np.zeros((len(signal), 1), dtype=np.float32)
        output[: config["memory_depth"]] = signal[: config["memory_depth"]]
        counts[: config["memory_depth"]] = 1.0
        for idx, pred in enumerate(predictions):
            start = idx + config["memory_depth"]
            pred_window = pred.reshape(horizon, 2)
            end = min(start + horizon, len(output))
            valid = end - start
            output[start:end] += pred_window[:valid]
            counts[start:end] += 1.0
        counts = np.maximum(counts, 1.0)
        output = output / counts

    metric = nmse_db(target[config["memory_depth"] :], output[config["memory_depth"] :])
    return output * amplitude_scale, metric
