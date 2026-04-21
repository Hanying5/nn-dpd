from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from nn_dpd.data import load_complex_iq
from nn_dpd.inference import compute_nmse_db, parse_signal_metadata, write_complex_iq
from nn_dpd.pa import _nodpd_path_for_state, align_pa_output, infer_pa_signal, load_pa_model
from nn_dpd.data import SignalState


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
    amplitude_in = np.abs(ref_complex)
    amplitude_out = np.abs(est_complex)
    phase_delta = np.unwrap(np.angle(est_complex) - np.angle(ref_complex))
    return amplitude_in, amplitude_out, phase_delta


def plot_pa_inference_figures(
    input_iq: np.ndarray,
    predicted_iq: np.ndarray,
    aligned_reference_iq: np.ndarray,
    output_dir: Path,
) -> None:
    freq_pred, mag_pred = spectrum_db(predicted_iq)
    freq_ref, mag_ref = spectrum_db(aligned_reference_iq)

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.plot(freq_pred, mag_pred, label="PA Model Output")
    ax.plot(freq_ref, mag_ref, label="Aligned Reference Output")
    ax.set_title("PA Output PSD")
    ax.set_xlabel("Normalized Frequency")
    ax.set_ylabel("Magnitude (dB)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "psd_compare.png", dpi=200)
    plt.close(fig)

    samples = np.arange(min(512, len(predicted_iq)))
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True)
    axes[0].plot(samples, predicted_iq[: len(samples), 0], label="Predicted I")
    axes[0].plot(samples, aligned_reference_iq[: len(samples), 0], label="Reference I", alpha=0.8)
    axes[0].set_ylabel("I")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    axes[1].plot(samples, predicted_iq[: len(samples), 1], label="Predicted Q")
    axes[1].plot(samples, aligned_reference_iq[: len(samples), 1], label="Reference Q", alpha=0.8)
    axes[1].set_xlabel("Sample Index")
    axes[1].set_ylabel("Q")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(output_dir / "iq_waveform_compare.png", dpi=200)
    plt.close(fig)

    amp_in, amp_pred, phase_pred = am_am_am_pm(input_iq, predicted_iq)
    _, amp_ref, phase_ref = am_am_am_pm(input_iq, aligned_reference_iq)

    fig, ax = plt.subplots(figsize=(6, 4.8))
    ax.scatter(amp_in, amp_pred, s=4, alpha=0.22, label="Predicted")
    ax.scatter(amp_in, amp_ref, s=4, alpha=0.22, label="Reference")
    ax.set_title("AM-AM Compare")
    ax.set_xlabel("Input Amplitude")
    ax.set_ylabel("Output Amplitude")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "am_am_compare.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4.8))
    ax.scatter(amp_in, phase_pred, s=4, alpha=0.22, label="Predicted")
    ax.scatter(amp_in, phase_ref, s=4, alpha=0.22, label="Reference")
    ax.set_title("AM-PM Compare")
    ax.set_xlabel("Input Amplitude")
    ax.set_ylabel("Phase Shift (rad)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "am_pm_compare.png", dpi=200)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run PA model inference for one input waveform and compare it with aligned nodpd data.")
    parser.add_argument("--input-file", required=True)
    parser.add_argument("--pa-checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input_file)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata = parse_signal_metadata(input_path)
    state = SignalState(
        name=f"bw{metadata['bandwidth_mhz']:g}_p{metadata['power_dbm']:g}",
        signal_path=input_path,
        target_path=Path(),
        signal_len=int(metadata["signal_len"]),
        bandwidth_mhz=float(metadata["bandwidth_mhz"]),
        power_dbm=float(metadata["power_dbm"]),
    )
    nodpd_path = _nodpd_path_for_state(state, input_path.parent.parent)

    pa_model, payload = load_pa_model(Path(args.pa_checkpoint), device=args.device)
    amplitude_scale = float(payload["normalization"][0])

    input_iq_raw = load_complex_iq(input_path)
    reference_iq_raw = load_complex_iq(nodpd_path)
    usable = min(len(input_iq_raw), len(reference_iq_raw), state.signal_len)
    input_iq_raw = input_iq_raw[:usable]
    reference_iq_raw = reference_iq_raw[:usable]
    aligned_reference_iq, shift = align_pa_output(input_iq_raw, reference_iq_raw)

    predicted_iq_norm = infer_pa_signal(
        model=pa_model,
        input_iq=input_iq_raw,
        amplitude_scale=amplitude_scale,
        device=args.device,
    )
    predicted_iq_raw = predicted_iq_norm * amplitude_scale

    write_complex_iq(output_dir / f"{input_path.stem}_pa_predicted.dat", predicted_iq_raw, amplitude_scale=1.0)
    write_complex_iq(output_dir / f"{input_path.stem}_pa_reference_aligned.dat", aligned_reference_iq, amplitude_scale=1.0)

    nmse_db = compute_nmse_db(aligned_reference_iq, predicted_iq_raw)
    plot_pa_inference_figures(input_iq_raw, predicted_iq_raw, aligned_reference_iq, output_dir)

    report = {
        "input_file": str(input_path),
        "pa_checkpoint": str(args.pa_checkpoint),
        "reference_file": str(nodpd_path),
        "alignment_shift": shift,
        "nmse_db": nmse_db,
    }
    (output_dir / "pa_inference_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("Loaded PA model: RVTDNN")
    print(f"Reference nodpd file: {nodpd_path.name}")
    print(f"Alignment shift: {shift}")
    print(f"NMSE vs aligned nodpd: {nmse_db:.4f} dB")
    print(f"Artifacts saved to: {output_dir}")


if __name__ == "__main__":
    main()
