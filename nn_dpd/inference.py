from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from .data import (
    ILC_PATTERN,
    SIGNAL_PATTERN,
    _decode_numeric_token,
    build_augmented_memory_features,
    build_memory_features,
    build_polynomial_memory_features,
    load_complex_iq,
)
from .model import create_model


def parse_signal_metadata(input_path: Path) -> dict[str, float | int]:
    match = SIGNAL_PATTERN.match(input_path.name)
    if not match:
        raise ValueError(
            "Input filename must follow data_<signal_len>_<bandwidth>_<power>_test1.dat"
        )
    return {
        "signal_len": int(match.group("signal_len")),
        "bandwidth_mhz": _decode_numeric_token(match.group("bandwidth"), "m"),
        "power_dbm": _decode_numeric_token(match.group("power"), "db"),
    }


def discover_reference_file(input_path: Path) -> Path | None:
    match = SIGNAL_PATTERN.match(input_path.name)
    if not match:
        return None
    data_root = input_path.parent.parent
    ilc_dir = data_root / "ILC"
    if not ilc_dir.exists():
        return None
    bandwidth = match.group("bandwidth").lower()
    power = match.group("power").lower()
    for candidate in sorted(ilc_dir.glob("*.dat")):
        ilc_match = ILC_PATTERN.match(candidate.name)
        if ilc_match and ilc_match.group("bandwidth").lower() == bandwidth and ilc_match.group("power").lower() == power:
            return candidate
    return None


def write_complex_iq(path: Path, iq: np.ndarray, amplitude_scale: float) -> None:
    scaled = np.clip(np.round(iq * amplitude_scale * 32768.0), -32768, 32767).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    scaled.reshape(-1).tofile(path)


def load_trained_model(checkpoint_path: Path, device: str) -> tuple[torch.nn.Module, dict]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config = checkpoint["config"]
    normalization = checkpoint["normalization"]
    model_name = checkpoint.get("model_name", config.get("model_name", "HNR2TDNN"))
    feature_mode = config.get("feature_mode", "iq")
    feature_width = {"iq": 2, "augmented": 5, "polynomial": 6}[feature_mode]
    input_dim = feature_width * (config["memory_depth"] + 1)
    condition_mode = config.get("condition_mode", "continuous")
    condition_dim = 3 if condition_mode == "continuous" else 6
    hn_conditioning_mode = config.get("hn_conditioning_mode", "output")
    hn_use_shortcuts = config.get("hn_use_shortcuts", False)
    model = create_model(
        model_name,
        memory_depth=config["memory_depth"],
        input_dim=input_dim,
        condition_dim=condition_dim,
        joint_hidden_dims=tuple(config.get("joint_hidden_dims", (36, 18, 12))),
        hyper_hidden_dims=tuple(config.get("hyper_hidden_dims", (36, 28))),
        hn_conditioning_mode=hn_conditioning_mode,
        hn_use_shortcuts=hn_use_shortcuts,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, {"config": config, "normalization": normalization, "model_name": model_name}


def infer_predistorted_signal(
    model: torch.nn.Module,
    input_iq: np.ndarray,
    bandwidth_mhz: float,
    power_dbm: float,
    normalization: list[float],
    device: str,
) -> np.ndarray:
    max_bandwidth, max_power, _ = normalization
    condition = np.array(
        [bandwidth_mhz / max_bandwidth, power_dbm / max_power, (power_dbm / max_power) ** 2],
        dtype=np.float32,
    )
    memory_depth = model.memory_depth
    if hasattr(model, "input_dim"):
        if model.input_dim == 5 * (memory_depth + 1):
            feature_mode = "augmented"
        elif model.input_dim == 6 * (memory_depth + 1):
            feature_mode = "polynomial"
        else:
            feature_mode = "iq"
    else:
        feature_mode = "iq"
    if feature_mode == "augmented":
        features = build_augmented_memory_features(input_iq, memory_depth)
    elif feature_mode == "polynomial":
        features = build_polynomial_memory_features(input_iq, memory_depth)
    else:
        features = build_memory_features(input_iq, memory_depth)
    if hasattr(model, "hypernetwork") and getattr(model.hypernetwork.net[0], "in_features", 3) == 6:
        bw_values = [10.0, 50.0, 100.0]
        power_values = [20.0, 20.5, 21.0]
        condition = np.zeros(6, dtype=np.float32)
        condition[bw_values.index(float(bandwidth_mhz))] = 1.0
        condition[3 + power_values.index(float(power_dbm))] = 1.0
    elif hasattr(model, "condition_dim") and getattr(model, "condition_dim", 3) == 6:
        bw_values = [10.0, 50.0, 100.0]
        power_values = [20.0, 20.5, 21.0]
        condition = np.zeros(6, dtype=np.float32)
        condition[bw_values.index(float(bandwidth_mhz))] = 1.0
        condition[3 + power_values.index(float(power_dbm))] = 1.0
    condition_batch = np.tile(condition, (len(features), 1))
    with torch.no_grad():
        prediction = model(
            torch.from_numpy(features).to(device),
            torch.from_numpy(condition_batch).to(device),
        ).cpu().numpy()

    output = input_iq.copy()
    output[memory_depth:] = prediction
    return output


def compute_nmse_db(reference: np.ndarray, estimate: np.ndarray) -> float:
    error_power = np.sum(np.abs(reference - estimate) ** 2)
    reference_power = np.sum(np.abs(reference) ** 2)
    reference_power = max(reference_power, 1e-12)
    return 10.0 * math.log10(float(error_power / reference_power))


def spectrum_db(signal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    complex_signal = signal[:, 0] + 1j * signal[:, 1]
    fft_data = np.fft.fftshift(np.fft.fft(complex_signal))
    magnitude = 20.0 * np.log10(np.maximum(np.abs(fft_data), 1e-12))
    freq = np.linspace(-0.5, 0.5, len(magnitude), endpoint=False)
    return freq, magnitude


def am_am_am_pm(reference: np.ndarray, estimate: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    input_complex = reference[:, 0] + 1j * reference[:, 1]
    output_complex = estimate[:, 0] + 1j * estimate[:, 1]
    input_amplitude = np.abs(input_complex)
    output_amplitude = np.abs(output_complex)
    phase_delta = np.angle(output_complex) - np.angle(input_complex)
    phase_delta = np.unwrap(phase_delta)
    return input_amplitude, output_amplitude, phase_delta


def plot_inference_figures(
    input_iq: np.ndarray,
    output_iq: np.ndarray,
    artifact_dir: Path,
) -> None:
    freq_before, mag_before = spectrum_db(input_iq)
    freq_after, mag_after = spectrum_db(output_iq)
    amp_in, amp_out, phase_delta = am_am_am_pm(input_iq, output_iq)
    zero_phase = np.zeros_like(amp_in)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(freq_before, mag_before, label="Before DPD")
    ax.plot(freq_after, mag_after, label="After DPD")
    ax.set_title("PSD")
    ax.set_xlabel("Normalized Frequency")
    ax.set_ylabel("Magnitude (dB)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(artifact_dir / "psd.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4.8))
    ax.scatter(amp_in, amp_in, s=4, alpha=0.25, label="Before DPD")
    ax.scatter(amp_in, amp_out, s=4, alpha=0.25, label="After DPD")
    ax.set_title("AM-AM")
    ax.set_xlabel("Input Amplitude")
    ax.set_ylabel("Output Amplitude")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(artifact_dir / "am_am.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4.8))
    ax.scatter(amp_in, zero_phase, s=4, alpha=0.25, label="Before DPD")
    ax.scatter(amp_in, phase_delta, s=4, alpha=0.25, label="After DPD")
    ax.set_title("AM-PM")
    ax.set_xlabel("Input Amplitude")
    ax.set_ylabel("Phase Shift (rad)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(artifact_dir / "am_pm.png", dpi=200)
    plt.close(fig)


def save_inference_report(
    artifact_dir: Path,
    input_path: Path,
    output_path: Path,
    bandwidth_mhz: float,
    power_dbm: float,
    nmse_db: float | None,
    reference_path: Path | None,
) -> None:
    report = {
        "input_file": str(input_path),
        "output_file": str(output_path),
        "bandwidth_mhz": bandwidth_mhz,
        "power_dbm": power_dbm,
        "nmse_db": nmse_db,
        "reference_file": str(reference_path) if reference_path else None,
    }
    (artifact_dir / "inference_report.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
