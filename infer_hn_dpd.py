from __future__ import annotations

import argparse
from pathlib import Path

from nn_dpd.data import discover_states, load_complex_iq, select_states
from nn_dpd.inference import (
    compute_nmse_db,
    infer_predistorted_signal,
    load_trained_model,
    parse_signal_metadata,
    plot_inference_figures,
    save_inference_report,
    write_complex_iq,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference with a trained DPD model.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--single-state", action="store_true")
    parser.add_argument("--input-file", default=None)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.single_state and not args.input_file:
        raise SystemExit("--single-state requires --input-file")

    checkpoint_path = Path(args.checkpoint)
    data_root = Path(args.data_root)
    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    model, payload = load_trained_model(checkpoint_path, device=args.device)
    normalization = payload["normalization"]
    amplitude_scale = float(normalization[2])
    print(f"Loaded model type: {payload['model_name']}")

    states = select_states(
        discover_states(data_root),
        input_file=Path(args.input_file) if args.single_state and args.input_file else None,
    )

    for state in states:
        input_path = state.signal_path
        reference_path = state.target_path
        metadata = parse_signal_metadata(input_path)
        state_dir = output_root / input_path.stem
        state_dir.mkdir(parents=True, exist_ok=True)
        output_path = state_dir / f"{input_path.stem}_dpd.dat"

        input_iq = load_complex_iq(input_path) / amplitude_scale
        usable = min(len(input_iq), int(metadata["signal_len"]))
        input_iq = input_iq[:usable]
        output_iq = infer_predistorted_signal(
            model=model,
            input_iq=input_iq,
            bandwidth_mhz=float(metadata["bandwidth_mhz"]),
            power_dbm=float(metadata["power_dbm"]),
            normalization=normalization,
            device=args.device,
        )
        write_complex_iq(output_path, output_iq, amplitude_scale=amplitude_scale)

        nmse_db = None
        if reference_path.exists():
            reference_iq = load_complex_iq(reference_path) / amplitude_scale
            usable_ref = min(len(reference_iq), len(output_iq))
            nmse_db = compute_nmse_db(reference_iq[:usable_ref], output_iq[:usable_ref])
            print(f"{state.name}: NMSE = {nmse_db:.4f} dB")
        else:
            print(f"{state.name}: NMSE skipped (no reference file)")

        plot_inference_figures(input_iq, output_iq, state_dir)
        save_inference_report(
            artifact_dir=state_dir,
            input_path=input_path,
            output_path=output_path,
            bandwidth_mhz=float(metadata["bandwidth_mhz"]),
            power_dbm=float(metadata["power_dbm"]),
            nmse_db=nmse_db,
            reference_path=reference_path if reference_path.exists() else None,
        )

    print(f"All inference artifacts saved under: {output_root}")


if __name__ == "__main__":
    main()
