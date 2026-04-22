from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import BatchSampler, Dataset


SIGNAL_PATTERN = re.compile(
    r"data_(?P<signal_len>\d+)_(?P<bandwidth>[\d.]+m)_(?P<power>[\d.]+db)_test1\.dat$",
    re.IGNORECASE,
)
ILC_PATTERN = re.compile(
    r"data_dpd_ILC_(?P<bandwidth>[\d.]+m)_(?P<power>[\d.]+db)_test1(?:_\d+)?\.dat$",
    re.IGNORECASE,
)


def _decode_numeric_token(token: str, suffix: str) -> float:
    token = token.lower().removesuffix(suffix)
    if "." in token:
        return float(token)
    if len(token) >= 3 and token.endswith("5"):
        return float(token) / 10.0
    return float(token)


def load_complex_iq(path: Path) -> np.ndarray:
    raw = np.fromfile(path, dtype=np.int16)
    if raw.size % 2 != 0:
        raise ValueError(f"Unexpected odd number of IQ entries in {path}")
    return raw.reshape(-1, 2).astype(np.float32) / 32768.0


def build_memory_features(sequence: np.ndarray, memory_depth: int) -> np.ndarray:
    if sequence.ndim != 2 or sequence.shape[1] != 2:
        raise ValueError("sequence must have shape [num_samples, 2]")
    if len(sequence) <= memory_depth:
        raise ValueError("sequence length must be greater than memory depth")

    end = len(sequence)
    features = [
        sequence[memory_depth - lag : end - lag]
        for lag in range(memory_depth + 1)
    ]
    return np.concatenate(features, axis=1)


def build_augmented_memory_features(sequence: np.ndarray, memory_depth: int) -> np.ndarray:
    if sequence.ndim != 2 or sequence.shape[1] != 2:
        raise ValueError("sequence must have shape [num_samples, 2]")
    complex_sequence = sequence[:, 0] + 1j * sequence[:, 1]
    amplitude = np.abs(complex_sequence).astype(np.float32)
    end = len(sequence)
    features = []
    for lag in range(memory_depth + 1):
        start = memory_depth - lag
        stop = end - lag
        window_i = sequence[start:stop, 0:1]
        window_q = sequence[start:stop, 1:2]
        window_a = amplitude[start:stop, None]
        features.extend([window_i, window_q, window_a, window_a**2, window_a**3])
    return np.concatenate(features, axis=1).astype(np.float32)


def build_polynomial_memory_features(sequence: np.ndarray, memory_depth: int) -> np.ndarray:
    if sequence.ndim != 2 or sequence.shape[1] != 2:
        raise ValueError("sequence must have shape [num_samples, 2]")
    complex_sequence = sequence[:, 0] + 1j * sequence[:, 1]
    amplitude = np.abs(complex_sequence).astype(np.float32)
    polynomial_terms = [
        complex_sequence.astype(np.complex64),
        (complex_sequence * amplitude).astype(np.complex64),
        (complex_sequence * (amplitude**2)).astype(np.complex64),
    ]
    end = len(sequence)
    features = []
    for lag in range(memory_depth + 1):
        start = memory_depth - lag
        stop = end - lag
        for term in polynomial_terms:
            window = term[start:stop]
            features.extend([window.real[:, None], window.imag[:, None]])
    return np.concatenate(features, axis=1).astype(np.float32)


@dataclass(frozen=True)
class SignalState:
    name: str
    signal_path: Path
    target_path: Path
    signal_len: int
    bandwidth_mhz: float
    power_dbm: float

    @property
    def condition(self) -> np.ndarray:
        return np.array([self.bandwidth_mhz, self.power_dbm], dtype=np.float32)


@dataclass
class PreparedState:
    metadata: SignalState
    inputs: np.ndarray
    targets: np.ndarray
    conditions: np.ndarray
    train_target_count: int
    val_target_count: int


def discover_states(data_root: Path) -> list[SignalState]:
    signal_dir = data_root / "signal"
    ilc_dir = data_root / "ILC"
    if not signal_dir.exists() or not ilc_dir.exists():
        raise FileNotFoundError("Expected data/signal and data/ILC directories")

    ilc_by_key: dict[tuple[str, str], Path] = {}
    for path in sorted(ilc_dir.glob("*.dat")):
        match = ILC_PATTERN.match(path.name)
        if not match:
            continue
        key = (match.group("bandwidth").lower(), match.group("power").lower())
        ilc_by_key[key] = path

    states: list[SignalState] = []
    for path in sorted(signal_dir.glob("*.dat")):
        match = SIGNAL_PATTERN.match(path.name)
        if not match:
            continue
        key = (match.group("bandwidth").lower(), match.group("power").lower())
        target_path = ilc_by_key.get(key)
        if target_path is None:
            raise FileNotFoundError(f"No ILC target found for {path.name}")
        bandwidth = _decode_numeric_token(match.group("bandwidth"), "m")
        power = _decode_numeric_token(match.group("power"), "db")
        states.append(
            SignalState(
                name=f"bw{bandwidth:g}_p{power:g}",
                signal_path=path,
                target_path=target_path,
                signal_len=int(match.group("signal_len")),
                bandwidth_mhz=bandwidth,
                power_dbm=power,
            )
        )

    if not states:
        raise FileNotFoundError("No valid signal/ILC pairs were discovered")
    return states


def select_states(states: list[SignalState], input_file: Path | None = None) -> list[SignalState]:
    if input_file is None:
        return states
    target_name = input_file.name
    selected = [state for state in states if state.signal_path.name == target_name]
    if not selected:
        raise FileNotFoundError(f"No discovered state matched input file: {target_name}")
    return selected


def prepare_states(
    data_root: Path,
    memory_depth: int,
    normalize_by_dataset_max: bool = True,
    train_ratio: float = 0.75,
    input_file: Path | None = None,
    feature_mode: str = "iq",
    condition_mode: str = "continuous",
) -> tuple[list[PreparedState], np.ndarray]:
    states = select_states(discover_states(data_root), input_file=input_file)
    max_bandwidth = max(state.bandwidth_mhz for state in states)
    max_power = max(state.power_dbm for state in states)
    unique_bandwidths = sorted({state.bandwidth_mhz for state in states})
    unique_powers = sorted({state.power_dbm for state in states})
    bw_index = {value: idx for idx, value in enumerate(unique_bandwidths)}
    power_index = {value: idx for idx, value in enumerate(unique_powers)}
    max_amplitude = 1.0
    if normalize_by_dataset_max:
        max_amplitude = max(
            np.abs(load_complex_iq(state.signal_path)).max() for state in states
        )
        max_amplitude = max(float(max_amplitude), 1e-6)

    prepared: list[PreparedState] = []
    for state in states:
        signal = load_complex_iq(state.signal_path) / max_amplitude
        target = load_complex_iq(state.target_path) / max_amplitude
        usable = min(len(signal), len(target), state.signal_len)
        signal = signal[:usable]
        target = target[:usable]
        inferred_train = int(usable * train_ratio)
        inferred_val = usable - inferred_train
        if inferred_train <= memory_depth or inferred_val <= 0:
            raise ValueError("Train/validation split is too small for the chosen memory depth")

        if feature_mode == "iq":
            inputs = build_memory_features(signal, memory_depth)
        elif feature_mode == "augmented":
            inputs = build_augmented_memory_features(signal, memory_depth)
        elif feature_mode == "polynomial":
            inputs = build_polynomial_memory_features(signal, memory_depth)
        else:
            raise ValueError(f"Unsupported feature_mode: {feature_mode}")
        targets = target[memory_depth:]
        train_target_count = inferred_train - memory_depth
        val_target_count = inferred_val
        if condition_mode == "continuous":
            condition_vector = np.array(
                [
                    state.bandwidth_mhz / max_bandwidth,
                    state.power_dbm / max_power,
                    (state.power_dbm / max_power) ** 2,
                ],
                dtype=np.float32,
            )
        elif condition_mode == "onehot":
            condition_vector = np.zeros(len(unique_bandwidths) + len(unique_powers), dtype=np.float32)
            condition_vector[bw_index[state.bandwidth_mhz]] = 1.0
            condition_vector[len(unique_bandwidths) + power_index[state.power_dbm]] = 1.0
        else:
            raise ValueError(f"Unsupported condition_mode: {condition_mode}")
        conditions = np.tile(condition_vector, (len(targets), 1))
        prepared.append(
            PreparedState(
                metadata=state,
                inputs=inputs.astype(np.float32),
                targets=targets.astype(np.float32),
                conditions=conditions,
                train_target_count=train_target_count,
                val_target_count=val_target_count,
            )
        )

    normalization = np.array(
        [max_bandwidth, max_power, max_amplitude],
        dtype=np.float32,
    )
    return prepared, normalization


class StateWindowDataset(Dataset):
    def __init__(
        self,
        prepared_states: list[PreparedState],
        split: str,
    ) -> None:
        if split not in {"train", "val"}:
            raise ValueError("split must be 'train' or 'val'")
        self.samples: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]] = []
        self.state_indices: dict[int, list[int]] = {}

        for state_idx, state in enumerate(prepared_states):
            cutoff = state.train_target_count
            local_slice = slice(0, cutoff) if split == "train" else slice(cutoff, cutoff + state.val_target_count)
            inputs = state.inputs[local_slice]
            targets = state.targets[local_slice]
            conditions = state.conditions[local_slice]
            self.state_indices[state_idx] = []
            for row in range(len(targets)):
                self.state_indices[state_idx].append(len(self.samples))
                self.samples.append(
                    (
                        torch.from_numpy(inputs[row]),
                        torch.from_numpy(conditions[row]),
                        torch.from_numpy(targets[row]),
                        state_idx,
                    )
                )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        return self.samples[index]


class BalancedStateBatchSampler(BatchSampler):
    def __init__(
        self,
        dataset: StateWindowDataset,
        batch_size: int,
        drop_last: bool = True,
    ) -> None:
        self.state_indices = dataset.state_indices
        self.states = sorted(self.state_indices)
        self.batch_size = batch_size
        self.drop_last = drop_last
        if batch_size % len(self.states) != 0:
            raise ValueError(
                f"batch_size={batch_size} must be divisible by number of states={len(self.states)}"
            )
        self.samples_per_state = batch_size // len(self.states)

    def __iter__(self):
        rng = np.random.default_rng()
        shuffled = {
            state: rng.permutation(indices).tolist()
            for state, indices in self.state_indices.items()
        }
        min_batches = min(
            len(indices) // self.samples_per_state for indices in shuffled.values()
        )
        for batch_id in range(min_batches):
            batch: list[int] = []
            for state in self.states:
                start = batch_id * self.samples_per_state
                end = start + self.samples_per_state
                batch.extend(shuffled[state][start:end])
            rng.shuffle(batch)
            yield batch

    def __len__(self) -> int:
        return min(
            len(indices) // self.samples_per_state for indices in self.state_indices.values()
        )


def collate_iq_batch(batch):
    inputs = torch.stack([item[0] for item in batch])
    conditions = torch.stack([item[1] for item in batch])
    targets = torch.stack([item[2] for item in batch])
    states = torch.tensor([item[3] for item in batch], dtype=torch.long)
    return inputs, conditions, targets, states
