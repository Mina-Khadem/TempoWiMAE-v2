# Datasets

The data files are not part of this repository because of their size. You can keep them anywhere on your
computer and set their folders at the top of `main_pretrain.py` and `main_downstream.py`, or pass a folder
with `--data_path`. The default folders are:

```text
datasets/
├── pretraining/{train,val}/D1.h5 ... D16.h5
├── channel_estimation/{train,val,test}/{urban_0p5ms,urban_2ms,array64_0p5ms}.npz
├── channel_prediction/{train,val,test}/{urban_0p5ms,urban_2ms,array64_0p5ms}.npz
├── beam_prediction/{train,val,test}/{30kmh_2ms,60kmh_2ms,30kmh_20ms,60kmh_20ms,60kmh_50ms}.npz
└── localization/{train,val,test}/wifo_vwl.npz
```

| Task | Samples (training / validation / test) | Source |
|---|---|---|
| [Pretraining](#pretraining) | 9,000 / 2,000 per WiFo dataset | WiFo D1–D16 |
| [Channel estimation](#channel-estimation-and-channel-prediction) | 800 / 100 / 100 | Own simulation, Sionna RT |
| [Channel prediction](#channel-estimation-and-channel-prediction) | 800 / 100 / 100 | Own simulation, Sionna RT |
| [Beam prediction](#beam-prediction) | 1,600 / 200 / 1,396 to 7,152 | Own simulation, Sionna RT |
| [Localization](#localization) | 500 / 100 / 20 (test positions not public) | SoM2025 challenge |

The simulated datasets have no public download address yet. The splits are stored in the files as they
were used in the paper; no program draws them again.

Axis order of all CSI arrays: samples, snapshots, subcarriers, antennas (complex, 32-bit real and
imaginary parts). `array_shape` is `(rows, columns)` of the planar array, whose antenna index is
`rows * column + row`.

## Pretraining

| | |
|---|---|
| Source | [WiFo](https://github.com/PKU-PCNI/WiFo) datasets D1–D16, generated with QuaDRiGa (3GPP scenarios) |
| Samples | 9,000 training and 2,000 validation samples per dataset |
| Format | `csi` `[N, 16, 32, 32]` in HDF5, resampled trilinearly from the original sizes |
| Normalization | None in addition to that of WiFo (RMS of about 1 per sample) |
| Size | about 23 GB for all sixteen datasets |

Download the pretraining files from the link on the WiFo page, so that `<folder>/D1/X_train.mat` to
`<folder>/D16/X_val.mat` exist, and run:

```bash
python prepare_datasets.py pretraining --input <folder> --output_dir datasets/pretraining
```

Original sizes (subcarriers × antennas × snapshots):

| Size | Datasets |
|---|---|
| 128 × 4 × 24 | D1, D9 |
| 128 × 8 × 24 | D2, D6, D14 |
| 64 × 8 × 16 | D3 |
| 32 × 32 × 16 | D4, D7, D12, D16 |
| 64 × 4 × 24 | D5 |
| 64 × 16 × 16 | D8, D11, D15 |
| 64 × 8 × 24 | D10 |
| 64 × 16 × 24 | D13 |

- The matched pretraining of the paper uses D4, D7, D12 and D16 (carriers of 1.5, 2.5, 4.9 and 5.9 GHz).
- In our copy, `X_val.mat` holds 2,000 samples and `X_test.mat` holds 1,000; only the first was used.
  The WiFo page describes 1,000 validation and 2,000 inference samples, so the two names may be
  exchanged in another copy.
- The validation samples are only monitored. They do not select the released checkpoints.

## Channel estimation and channel prediction

| | |
|---|---|
| Source | Own simulation with [Sionna RT](https://github.com/NVlabs/sionna), dense urban scene in Soho, London |
| Configuration | 5.9 GHz, 32 subcarriers, 4 × 8 planar base-station array, user speed 30 km/h, 0.5 ms between snapshots |
| Splits | The first 1,000 users in stored order: 800 training, 100 validation, 100 test |

| Scenario | Difference | `channel_estimation` | `channel_prediction` |
|---|---|---|---|
| `urban_0p5ms` | none | `[N, 4, 32, 32]` | `[N, 16, 32, 32]` |
| `urban_2ms` | every fourth snapshot (2 ms) | `[N, 4, 32, 32]` | `[N, 12, 32, 32]` |
| `array64_0p5ms` | 8 × 8 array | `[N, 4, 32, 64]` | `[N, 12, 32, 64]` |

- **Normalization:** unit RMS per sample, over the four snapshots for channel estimation and over
  16 snapshots for channel prediction (`urban_2ms` and `array64_0p5ms` store the first 12 of them).
  This window includes the snapshots to be predicted, as in the paper. With your own data, scale by
  the observed snapshots only; `inference.py --normalize` does this.
- **Channel-estimation input:** pilots on every fourth subcarrier, interpolated to all subcarriers.
  The target is the complete CSI.
- **Channel-prediction input / target:** the first `k` snapshots / the following `h` snapshots.

Files in the same format are created from your own CSI sequences `[N, T, S, A]` with:

```bash
python prepare_datasets.py channel --input my_csi.npy --scenario my_scenario --array_shape 4 8
python main_downstream.py --task channel_prediction --scenario my_scenario
```

## Beam prediction

| | |
|---|---|
| Source | Own simulation with Sionna RT, same scene, paired 3.5-GHz and 28-GHz channels |
| Configuration | 4 × 8 planar array, 32 subcarriers (180 kHz spacing) at 3.5 GHz, one subcarrier at 28 GHz; base station 25.8 m, user 1.5 m, distance 27–100 m |
| Trajectories | 24 snapshots each; snapshots 5–16 are observed, the label belongs to snapshot 17 |
| Splits | Disjoint trajectories; `trajectory` is the index in the generated set |

| Scenario | Speed, snapshot interval | Training | Validation | Test |
|---|---|---|---|---|
| `30kmh_2ms` | 30 km/h, 2 ms | 1,600 | 200 | 7,152 |
| `60kmh_2ms` | 60 km/h, 2 ms | 1,600 | 200 | 6,944 |
| `30kmh_20ms` | 30 km/h, 20 ms | 1,600 | 200 | 5,454 |
| `60kmh_20ms` | 60 km/h, 20 ms | 1,600 | 200 | 4,263 |
| `60kmh_50ms` | 60 km/h, 50 ms | 1,600 | 200 | 1,396 |

- **Arrays:** `csi_3p5ghz` `[N, 12, 32, 32]` (input), `channel_28ghz` `[N, 32]` (only for the label).
- **Label:** index of the DFT beam with the largest received power at 28 GHz. It is computed when the
  file is loaded, so one file serves all codebook sizes.
- **Normalization:** unit RMS per sample over the observed 3.5-GHz snapshots only.

Files from your own channel pairs (the input arrays are described by `prepare_beam` in
`prepare_datasets.py`):

```bash
python prepare_datasets.py beam --input my_pairs.npz --scenario my_scenario
python main_downstream.py --task beam_prediction --scenario my_scenario
```

## Localization

| | |
|---|---|
| Source | [SoM2025 challenge](https://huggingface.co/datasets/PPASS/som2025), task 3 (vision-aided wireless localization) |
| Content | CSI with 128 subcarriers and a 32-element linear array, and one camera image per sample |
| Splits | As released: 500 training, 100 validation, 20 test samples; the test positions are not public |

- **Arrays:** `csi` `[N, 128, 32]`, `image_features` `[N, 1000]` (output of an ImageNet ResNet-18),
  `position` `[N]` in metres (second coordinate of the released location, 60.4–112.7 m).
- **Normalization:** unit RMS per CSI sample. Features and positions are standardised with the
  statistics of the training samples of each fold.
- **Evaluation of the paper (`position_folds`):** the 600 labelled samples are divided into five folds
  by position, so that every sample is evaluated at a position that was not used for training.
- **Official split (`official`):** trains on the 500 and evaluates on the 100 samples.

```bash
pip install torchvision
python prepare_datasets.py localization --input <folder with X_train.mat, imgs_train.mat, location_train.mat, ...>
```

## Redistribution

The WiFo and SoM2025 data belong to their authors. Follow the terms stated at the sources; no terms
are stated for the SoM2025 files and for the WiFo pretraining files. A license for the simulated
channel-estimation, channel-prediction and beam-prediction data has not been selected yet.
