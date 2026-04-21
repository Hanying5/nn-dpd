from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from nn_dpd.data import load_complex_iq
from nn_dpd.inference import (
    compute_nmse_db,
    infer_predistorted_signal,
    load_trained_model,
    parse_signal_metadata,
    write_complex_iq,
)
from nn_dpd.pa import infer_pa_signal, load_pa_model


def complex_from_iq(iq: np.ndarray) -> np.ndarray:
    return iq[:, 0] + 1j * iq[:, 1]


def spectrum_db(signal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    fft_data = np.fft.fftshift(np.fft.fft(complex_from_iq(signal)))
    magnitude = 20.0 * np.log10(np.maximum(np.abs(fft_data), 1e-12))
    freq = np.linspace(-0.5, 0.5, len(magnitude), endpoint=False)
    return freq, magnitude


def am_am_am_pm(reference: np.ndarray, estimate: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ref_complex = complex_from_iq(reference)
    est_complex = complex_from_iq(estimate)
    input_amplitude = np.abs(ref_complex)
    output_amplitude = np.abs(est_complex)
    phase_delta = np.unwrap(np.angle(est_complex) - np.angle(ref_complex))
    return input_amplitude, output_amplitude, phase_delta


def compute_acpr_db(signal: np.ndarray, bandwidth_mhz: float, sample_rate_mhz: float) -> float:
    complex_signal = complex_from_iq(signal)
    spectrum = np.fft.fftshift(np.fft.fft(complex_signal))
    power = np.abs(spectrum) ** 2
    freq_mhz = np.linspace(-sample_rate_mhz / 2.0, sample_rate_mhz / 2.0, len(power), endpoint=False)

    half_bw = bandwidth_mhz / 2.0
    main_mask = np.abs(freq_mhz) <= half_bw
    upper_adj_mask = np.abs(freq_mhz - bandwidth_mhz) <= half_bw
    lower_adj_mask = np.abs(freq_mhz + bandwidth_mhz) <= half_bw
    adjacent_power = power[upper_adj_mask].sum() + power[lower_adj_mask].sum()
    main_power = max(power[main_mask].sum(), 1e-12)
    return 10.0 * np.log10(adjacent_power / main_power)


def plot_chain_figures(u: np.ndarray, y: np.ndarray, y0: np.ndarray, output_dir: Path) -> None:
    freq_u, mag_u = spectrum_db(u)
    freq_y, mag_y = spectrum_db(y)
    freq_y0, mag_y0 = spectrum_db(y0)

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.plot(freq_u, mag_u, label="Input u")
    ax.plot(freq_y, mag_y, label="PA Output with DPD y")
    ax.plot(freq_y0, mag_y0, label="PA Output without DPD y0")
    ax.set_title("PSD Comparison")
    ax.set_xlabel("Normalized Frequency")
    ax.set_ylabel("Magnitude (dB)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "psd_compare.png", dpi=200)
    plt.close(fig)

    amp_u, amp_y, _ = am_am_am_pm(u, y)
    _, amp_y0, _ = am_am_am_pm(u, y0)
    fig, ax = plt.subplots(figsize=(6, 4.8))
    ax.scatter(amp_u, amp_u, s=4, alpha=0.22, label="Input u")
    ax.scatter(amp_u, amp_y, s=4, alpha=0.22, label="With DPD y")
    ax.scatter(amp_u, amp_y0, s=4, alpha=0.22, label="Without DPD y0")
    ax.set_title("AM-AM Comparison")
    ax.set_xlabel("Input Amplitude")
    ax.set_ylabel("Output Amplitude")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "am_am_compare.png", dpi=200)
    plt.close(fig)

    amp_u, _, phase_y = am_am_am_pm(u, y)
    _, _, phase_y0 = am_am_am_pm(u, y0)
    zero_phase = np.zeros_like(amp_u)
    fig, ax = plt.subplots(figsize=(6, 4.8))
    ax.scatter(amp_u, zero_phase, s=4, alpha=0.22, label="Input u")
    ax.scatter(amp_u, phase_y, s=4, alpha=0.22, label="With DPD y")
    ax.scatter(amp_u, phase_y0, s=4, alpha=0.22, label="Without DPD y0")
    ax.set_title("AM-PM Comparison")
    ax.set_xlabel("Input Amplitude")
    ax.set_ylabel("Phase Shift (rad)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "am_pm_compare.png", dpi=200)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the complete input-DPD-PA inference chain for one input waveform.")
    parser.add_argument("--input-file", required=True)
    parser.add_argument("--dpd-checkpoint", required=True)
    parser.add_argument("--pa-checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--sample-rate-mhz", type=float, default=245.76)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input_file)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata = parse_signal_metadata(input_path)
    bandwidth_mhz = float(metadata["bandwidth_mhz"])
    power_dbm = float(metadata["power_dbm"])

    dpd_model, dpd_payload = load_trained_model(Path(args.dpd_checkpoint), device=args.device)
    pa_model, pa_payload = load_pa_model(Path(args.pa_checkpoint), device=args.device)

    dpd_scale = float(dpd_payload["normalization"][2])
    pa_scale = float(pa_payload["normalization"][0])

    input_iq_raw = load_complex_iq(input_path)
    usable = min(len(input_iq_raw), int(metadata["signal_len"]))
    input_iq_raw = input_iq_raw[:usable]
    input_iq = input_iq_raw / dpd_scale

    dpd_output_norm = infer_predistorted_signal(
        model=dpd_model,
        input_iq=input_iq,
        bandwidth_mhz=bandwidth_mhz,
        power_dbm=power_dbm,
        normalization=dpd_payload["normalization"],
        device=args.device,
    )
    dpd_output_raw = dpd_output_norm * dpd_scale

    pa_output_with_dpd_norm = infer_pa_signal(
        model=pa_model,
        input_iq=dpd_output_raw,
        amplitude_scale=pa_scale,
        device=args.device,
    )
    pa_output_without_dpd_norm = infer_pa_signal(
        model=pa_model,
        input_iq=input_iq_raw,
        amplitude_scale=pa_scale,
        device=args.device,
    )

    pa_output_with_dpd_raw = pa_output_with_dpd_norm * pa_scale
    pa_output_without_dpd_raw = pa_output_without_dpd_norm * pa_scale

    write_complex_iq(output_dir / f"{input_path.stem}_dpd.dat", dpd_output_raw, amplitude_scale=1.0)
    write_complex_iq(output_dir / f"{input_path.stem}_pa_with_dpd.dat", pa_output_with_dpd_raw, amplitude_scale=1.0)
    write_complex_iq(output_dir / f"{input_path.stem}_pa_without_dpd.dat", pa_output_without_dpd_raw, amplitude_scale=1.0)

    nmse_with_dpd = compute_nmse_db(input_iq_raw, pa_output_with_dpd_raw)
    nmse_without_dpd = compute_nmse_db(input_iq_raw, pa_output_without_dpd_raw)
    acpr_with_dpd = compute_acpr_db(pa_output_with_dpd_raw, bandwidth_mhz=bandwidth_mhz, sample_rate_mhz=args.sample_rate_mhz)
    acpr_without_dpd = compute_acpr_db(pa_output_without_dpd_raw, bandwidth_mhz=bandwidth_mhz, sample_rate_mhz=args.sample_rate_mhz)

    plot_chain_figures(input_iq_raw, pa_output_with_dpd_raw, pa_output_without_dpd_raw, output_dir)

    report = {
        "input_file": str(input_path),
        "dpd_checkpoint": str(args.dpd_checkpoint),
        "pa_checkpoint": str(args.pa_checkpoint),
        "bandwidth_mhz": bandwidth_mhz,
        "power_dbm": power_dbm,
        "sample_rate_mhz": args.sample_rate_mhz,
        "nmse_with_dpd_db": nmse_with_dpd,
        "nmse_without_dpd_db": nmse_without_dpd,
        "acpr_with_dpd_db": float(acpr_with_dpd),
        "acpr_without_dpd_db": float(acpr_without_dpd),
    }
    (output_dir / "chain_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Loaded DPD model: {dpd_payload['model_name']}")
    print("Loaded PA model: RVTDNN")
    print(f"With DPD    | NMSE = {nmse_with_dpd:.4f} dB | ACPR = {acpr_with_dpd:.4f} dB")
    print(f"Without DPD | NMSE = {nmse_without_dpd:.4f} dB | ACPR = {acpr_without_dpd:.4f} dB")
    print(f"Artifacts saved to: {output_dir}")


if __name__ == "__main__":
    main()
