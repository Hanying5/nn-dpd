# DPD Model Reproduction

This project reproduces the DPD models from the paper
`NN-Based Joint Mitigation of IQ Imbalance and PA Nonlinearity With Multiple States`.

## Model structure

- Shared Joint DPD backbone: `18 -> 36 -> 18 -> 12`
- `HNR2TDNN`: hypernetwork `3 -> 36 -> 28 -> (12*2 + 2)`
- `HG-R2TDNN`: concatenate 3-D state input with waveform memory input, no hypernetwork
- `R2TDNN`: fixed output layer with identity shortcut
- `SVDEN`: fixed output layer with weighted shortcut connections
- Memory depth: `8`
- Joint DPD hidden activations: `tanh`
- Hypernetwork hidden activations: `ReLU`

The hypernetwork takes the normalized state vector
`[BW/BWmax, P/Pmax, (P/Pmax)^2]`
and generates the output-layer weights and bias of the joint DPD network.

## Data convention

- Input waveform: `data/signal/data_<signal_len>_<bandwidth>_<power>_test1.dat`
- Target waveform: `data/ILC/data_dpd_ILC_<bandwidth>_<power>_test1_*.dat`

The training code reads the binary files as interleaved `int16` IQ samples:
`I0, Q0, I1, Q1, ...`

## Environment

Create a virtual environment and install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

If the local Python installation cannot bootstrap `pip` inside the venv, use:

```powershell
python -m pip --python .\.venv\Scripts\python.exe install -r requirements.txt
```

## Training

```powershell
.\.venv\Scripts\python.exe .\train_hn_dpd.py --model HNR2TDNN --epochs 120 --batch-size 288 --train-ratio 0.75
```

Train a single-state model:

```powershell
.\.venv\Scripts\python.exe .\train_hn_dpd.py --model R2TDNN --single-state --input-file .\data\signal\data_38400_100m_20db_test1.dat --epochs 120 --batch-size 288 --train-ratio 0.75
```

Train the heterogeneous-input model:

```powershell
.\.venv\Scripts\python.exe .\train_hn_dpd.py --model HGR2TDNN --epochs 120 --batch-size 288 --train-ratio 0.75
```

Outputs are written to `outputs/<model_name>_<timestamp>/`.

The training run saves:

- `best_model.pt`
- `history.json`
- `state_metrics.json`
- `training_curves.png`
- `config.json`

## PA Modeling

The PA behavioral model uses:

- Input: `data/signal`
- Target: `data/nodpd`
- Model: RVTDNN
- Alignment: circular shift plus phase correction before normalization

Train the PA model with all available states:

```powershell
.\.venv\Scripts\python.exe .\train_pa_model.py --epochs 120 --batch-size 512 --train-ratio 0.75
```

Outputs are written to `outputs/pa_rvtdnn_<timestamp>/`.

Run PA inference for one waveform and compare the model output with aligned `data/nodpd` output:

```powershell
.\.venv\Scripts\python.exe .\infer_pa_model.py `
  --input-file .\data\signal\data_38400_100m_20db_test1.dat `
  --pa-checkpoint .\outputs\pa_rvtdnn_<timestamp>\best_model.pt `
  --output-dir .\outputs\pa_infer
```

The PA inference run saves:

- predicted PA waveform `*_pa_predicted.dat`
- aligned reference PA waveform `*_pa_reference_aligned.dat`
- `psd_compare.png`
- `iq_waveform_compare.png`
- `am_am_compare.png`
- `am_pm_compare.png`
- `pa_inference_report.json`

## DPD-PA Chain Inference

Run a single waveform through the complete `input -> DPD -> PA` chain and compare it with the `input -> PA` path:

```powershell
.\.venv\Scripts\python.exe .\infer_dpd_pa_chain.py `
  --input-file .\data\signal\data_38400_100m_20db_test1.dat `
  --dpd-checkpoint .\outputs\hnr2tdnn_<timestamp>\best_model.pt `
  --pa-checkpoint .\outputs\pa_rvtdnn_<timestamp>\best_model.pt `
  --output-dir .\outputs\chain_infer `
  --sample-rate-mhz 245.76
```

The chain inference run saves:

- DPD output waveform `*_dpd.dat`
- PA output with DPD `*_pa_with_dpd.dat`
- PA output without DPD `*_pa_without_dpd.dat`
- `psd_compare.png`
- `am_am_compare.png`
- `am_pm_compare.png`
- `chain_report.json`

## Inference

```powershell
.\.venv\Scripts\python.exe .\infer_hn_dpd.py `
  --checkpoint .\outputs\<model_name>_<timestamp>\best_model.pt `
  --output-dir .\outputs\infer_all_states
```

Single-state inference:

```powershell
.\.venv\Scripts\python.exe .\infer_hn_dpd.py `
  --checkpoint .\outputs\<model_name>_<timestamp>\best_model.pt `
  --single-state `
  --input-file .\data\signal\data_38400_100m_20db_test1.dat `
  --output-dir .\outputs\infer_single_state
```

The inference run saves:

- one subfolder per inferred input file under `--output-dir`
- each subfolder contains the predicted DPD IQ file, `psd.png`, `am_am.png`, `am_pm.png`, and `inference_report.json`

## Notes

- The available dataset contains 9 states.
- The training split uses a `3:1` ratio within each state, so it adapts automatically
  to different sampling lengths. With the default `38400` points, this becomes
  `28800/9600`.
- Each minibatch is balanced across all discovered states, so samples from every
  bandwidth/power state are loaded together during training.
- When `--single-state` is enabled, only the specified input file and its matched
  ILC target are used for training.
- In inference mode, omitting `--single-state` runs the model on every discovered
  state in `data/signal` and prints the NMSE of each state in the terminal.
- The DPD-PA chain script computes NMSE and ACPR for both the with-DPD and
  without-DPD paths. ACPR uses the bandwidth parsed from the filename together
  with `--sample-rate-mhz`, which defaults to `245.76`.
- The implemented training target follows the workspace requirement:
  `signal -> ILC`.
