# HFNet-Adriatic

## Overview

This project provides a structured training and testing pipeline for forecasting high-frequency sea-level oscillations (HFOs) at the tide-gauge station [Bakar](https://www.pmf.unizg.hr/geof/en/research/oceanography/tide-gauge_station_bakar/about) in the Adriatic Sea. HFOs are obtained by high-pass filtering (T < 1 h) the total 1-minute sea level (SL) series. The model forecasts the daily maxima of absolute HFOs from:

- ERA5 meteorological fields
- HFO input time series
- Power spectral density (PSD) input


Key files and directories:

- `train.py`: Main script for training the forecasting model and running validation during training.
- `test.py`: Script for testing a trained checkpoint on unseen test data and exporting plots and metrics.
- `config.py`: Default configuration values plus shared helper functions for output-folder naming.
- `configs/hfnet_era5.yaml`: Example experiment configuration.
- `models/hfnet.py`: Main `HFNet` model architecture.
- `models/build_model.py`: Model factory.
- `data/dataset.py`: Dataset utilities for training, validation, and testing.
- `logger.py`: Simple file-and-console logger.

After cloning the repository, adding the data, and running a first training, the local folder is expected to look like this:

```text
<repo_root>/
├── README.md
├── requirements.txt
├── .gitignore
├── config.py
├── logger.py
├── train.py
├── test.py
├── configs/
│   └── hfnet_era5.yaml
├── data/                     # Python source package (committed)
│   ├── __init__.py
│   └── dataset.py
├── models/                   # Python source package (committed)
│   ├── __init__.py
│   ├── build_model.py
│   └── hfnet.py
├── figs/
│   └── smash_logo.png
├── Data/                     # actual data files (you provide; gitignored)
│   ├── Train_dataset/
│   ├── Val_dataset/
│   ├── Test_dataset/
│   ├── Ext_dataset/
│   └── Bakar_for_model/
└── outputs/                  # created during training (gitignored)
    └── <run_folder>/
```

## Environment Setup

1. Create a Python environment (Python 3.11 is recommended).

2. Activate the environment.

3. Install the required packages:

```sh
pip install -r requirements.txt
```

## Data Preparation

This code expects already-prepared `.pt` files for training, validation, testing, and extreme-event oversampling. A set of example files (domain: Adriatic Sea, tide-gauge station: Bakar) can be downloaded from this [link](https://doi.org/10.5281/zenodo.20583597).

The default config points to the following folders:

- `DATA.TRAIN_DIR`
- `DATA.VAL_DIR`
- `DATA.TEST_DIR`
- `DATA.EXTREME_DIR`
- `DATA.MEANSTD_DIR`

Each sample `.pt` file is expected to contain the following keys:

- `msl`
- `rh`
- `Ri`
- `t`
- `u`
- `v`
- `z`
- `sshhf_input`
- `sshhf_spectrum`
- `sshhf_target_maxabs`

The mean/std file is expected at:

```text
{DATA.MEANSTD_DIR}/{DATA.STATION}_mean_std.pt
```

and should contain the key specified by:

```text
DATA.TARGET_MEANSTD_KEY
```

If your data lives elsewhere, override the paths in your YAML config (`DATA.TRAIN_DIR`, `DATA.VAL_DIR`, etc.).

## Configuration

The configuration system follows a simple pattern:

- `config.py` defines default values
- `configs/*.yaml` defines experiment-specific overrides
- command-line overrides can be passed at runtime

The output folder is built dynamically from config values using the shared helper in `config.py`.

Current naming template:

```text
{station}_{model}_ERA5_e{epochs}_b{batch_size}_lr{lr}_os{oversample_ratio}_{which_part}_v{version}
```

With the example YAML, a run folder looks like:

```text
./outputs/Bakar_HFNet_ERA5_e200_b5_lr1e-3_os0.1_my_first_run_v1
```

## Training

To train the model, run:

```sh
python train.py --config-file configs/hfnet_era5.yaml
```

To override selected settings from the terminal:

```sh
python train.py --config-file configs/hfnet_era5.yaml \
  TRAINER.EPOCHS 80 \
  TRAINER.BATCH_SIZE 30 \
  OPTIMIZER.LR 0.001 \
  OUTPUT_ROOT ./outputs
```

During training, the script:

- logs training and validation progress to `logs.txt`
- saves average train loss per epoch
- saves batch train loss per epoch
- saves average validation loss per epoch
- saves batch validation loss per epoch
- saves:
  - `model_best_avg_validation_loss.pth`
  - `model_best_max_validation_loss.pth`
  - `model_last_epoch.pth`
  - periodic checkpoints every `TRAINER.CHECKPOINT_INTERVAL_EPOCHS` epochs

## Testing

To test a trained checkpoint on unseen test data:

```sh
python test.py \
  --config-file configs/hfnet_era5.yaml \
  --model-weights ./outputs/Bakar_HFNet_ERA5_e200_b5_lr1e-3_os0.1_my_first_run_v1/models/model_best_avg_validation_loss.pth
```

The testing script:

- loads the checkpoint
- runs inference on `DATA.TEST_DIR`
- computes test loss and RMSE
- exports prediction/label tables
- optionally saves plots when `TEST.SAVE_PLOTS` is enabled

## Weights & Biases

Weights & Biases logging is optional and controlled by the `WANDB.ENABLED` flag in the YAML config; it is disabled by default.

## Output Structure

A typical run folder contains:

```text
<run_output_dir>/
├── config.yaml
├── logs.txt
├── models/
│   ├── model_best_avg_validation_loss.pth
│   ├── model_best_max_validation_loss.pth
│   ├── model_last_epoch.pth
│   ├── checkpoint_epoch_025.pth
│   └── ...
├── losses/
│   ├── train_loss.txt
│   ├── batch_train_loss.txt
│   ├── validation_loss.txt
│   └── batch_validation_loss.txt
├── best_epoch/
│   ├── best_avg_validation_loss_epoch.txt
│   └── best_max_validation_loss_epoch.txt
└── testing/
    └── <checkpoint_name>/
        ├── logs.txt
        ├── metrics.txt
        ├── plot_data/
        ├── rmse/
        └── results/
```

## Acknowledgements

The 1-minute sea-level measurements at Bakar were obtained from the [Department of Geophysics, Faculty of Science, University of Zagreb](https://www.pmf.unizg.hr/geof/en) and are publicly available in the [IOC database](https://www.ioc-sealevelmonitoring.org/station.php?code=baka). The spatial fields of the ERA5 reanalysis are publicly available in the Copernicus Climate Data Store (single levels: https://doi.org/10.24381/cds.adbb2d47; pressure levels: https://doi.org/10.24381/cds.bd0915c6).

## Funding

<img src="figs/smash_logo.png" alt="SMASH logo" width="500">

This research has been fully supported by the European Union's Horizon Europe research and innovation programme under the Marie Skłodowska-Curie Postdoctoral Fellowship Programme, SMASH co-funded under the grant agreement No. 101081355. The SMASH project is co-funded by the Republic of Slovenia and the European Union from the European Regional Development Fund.

More information is available on the project [website](https://smash.ung.si/).

## Citation

If you use the model, data, or code from this repository in your research, please cite our paper.

Paper submitted for [publication](link).
