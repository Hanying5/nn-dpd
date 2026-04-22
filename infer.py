from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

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
from nn_dpd.paper_models import infer_state_signal, load_paper_model


PAPER_MODELS = {"RVTDCNN", "MODULAR1DCNN", "PHNN"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run unified inference for trained DPD models.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--single-state", action="store_true")
    parser.add_argument("--input-file", default=None)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def run_standard_inference(args: argparse.Namespace) -> None:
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


def run_paper_inference(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model, checkpoint = load_paper_model(Path(args.checkpoint), device=args.device)
    amplitude_scale = float(checkpoint["meta"]["amplitude_scale"])
    states = select_states(
        discover_states(Path(args.data_root)),
        input_file=Path(args.input_file) if args.single_state and args.input_file else None,
    )
    results: dict[str, float] = {}
    for state in states:
        output_iq_raw, metric = infer_state_signal(model, checkpoint, state, Path(args.data_root), args.device)
        results[state.name] = metric
        input_path = state.signal_path
        reference_path = state.target_path
        state_dir = output_dir / input_path.stem
        state_dir.mkdir(parents=True, exist_ok=True)
        output_path = state_dir / f"{input_path.stem}_dpd.dat"
        input_iq = load_complex_iq(input_path) / amplitude_scale
        reference_iq = load_complex_iq(reference_path) / amplitude_scale
        usable = min(len(input_iq), len(reference_iq), len(output_iq_raw))
        input_iq = input_iq[:usable]
        reference_iq = reference_iq[:usable]
        output_iq = output_iq_raw[:usable] / amplitude_scale
        write_complex_iq(output_path, output_iq, amplitude_scale=amplitude_scale)
        print(f"{checkpoint['model_name']} | {state.name} | NMSE = {metric:.4f} dB")
        plot_inference_figures(input_iq, output_iq, state_dir)
        save_inference_report(
            artifact_dir=state_dir,
            input_path=input_path,
            output_path=output_path,
            bandwidth_mhz=state.bandwidth_mhz,
            power_dbm=state.power_dbm,
            nmse_db=metric,
            reference_path=reference_path,
        )
    (output_dir / "nmse_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"All inference artifacts saved under: {output_dir}")


def main() -> None:
    args = parse_args()
    if args.single_state and not args.input_file:
        raise SystemExit("--single-state requires --input-file")

    checkpoint_path = Path(args.checkpoint)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model_name = str(checkpoint.get("model_name", checkpoint.get("config", {}).get("model_name", ""))).upper()

    if model_name in PAPER_MODELS:
        run_paper_inference(args)
    else:
        run_standard_inference(args)


if __name__ == "__main__":
    main()
