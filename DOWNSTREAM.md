# Downstream tasks

One program trains and evaluates all four tasks. Choose the task with `--task`:

| `--task` | Input | Output | Metric |
|---|---|---|---|
| [`channel_estimation`](#channel-estimation) | CSI on every fourth subcarrier | CSI on all subcarriers | NMSE (dB) |
| [`channel_prediction`](#channel-prediction) | `k` observed snapshots | next `h` snapshots | NMSE (dB) |
| [`beam_prediction`](#beam-prediction) | 12 snapshots at 3.5 GHz | best beam at 28 GHz, next snapshot | Top-1 accuracy |
| [`localization`](#localization) | one CSI snapshot and one image | position along the road | mean error (m) |

## Getting started

1. Prepare the data of your task, see [DATASET.md](DATASET.md).
2. Set the paths at the top of `main_downstream.py`, or pass them with `--data_path` and `--checkpoint`:

```python
DATA_PATHS = {                          # Folders with train/, val/ and test/
    "channel_estimation": "datasets/channel_estimation",
    "channel_prediction": "datasets/channel_prediction",
    "beam_prediction": "datasets/beam_prediction",
    "localization": "datasets/localization",
}
CHECKPOINT = "checkpoints/tempowimae_v2_nano.pth"       # Pretrained model
```

3. Train and test:

```bash
python main_downstream.py --task channel_estimation
```

Every run prints the validation and test results and creates `outputs/<task>/<run>/` with `config.yaml`
(settings), `results.json` (metrics and training history) and `model.pth` (encoder and trained heads). A
stored model is evaluated again with:

```bash
python main_downstream.py --eval outputs/channel_estimation/<run>/model.pth
```

## Encoder modes

All tasks support four modes:

```bash
python main_downstream.py --task channel_estimation --encoder_mode frozen       # default
python main_downstream.py --task channel_estimation --encoder_mode partial --trainable_layers blocks.5 norm
python main_downstream.py --task channel_estimation --encoder_mode full
python main_downstream.py --task channel_estimation --encoder_mode scratch
```

| Mode | Encoder | In the paper |
|---|---|---|
| `frozen` | Fixed; only the task head is trained | Main setting of all tasks |
| `partial` | Only `--trainable_layers` are updated: `patch_embed`, `blocks.0` to `blocks.5`, `norm` | No |
| `full` | All layers are updated, starting from the pretrained weights | Channel prediction (history and depth studies) |
| `scratch` | All layers are trained from random weights | No; the supervised control of the paper used the original TempoWiMAE architecture |

## Settings

The settings of all tasks are in [configs/downstream.yaml](configs/downstream.yaml), with one section per
task and all supported values. Change them in the file or on the command line. `--epochs`, `--batch_size`,
`--lr`, `--encoder_lr` and `--seeds` work for every task; `--set` changes any other option:

```bash
python main_downstream.py --task channel_prediction --epochs 50 --batch_size 32 --lr 5e-4
python main_downstream.py --task channel_prediction --set head.layers=3 training.optimizer=adamw
```

An option that does not exist for the selected task raises an error.

## Channel estimation

Recover the CSI of all 32 subcarriers from pilots on every fourth subcarrier.

- **Input / output:** interpolated pilots `[N, 2, 4, 32, A]` / full CSI of the same shape.
- **Head:** two-layer MLP per token (24,832 parameters), MSE loss.
- **Options:** `--scenario` (`urban_0p5ms`, `urban_2ms`, `array64_0p5ms`), `--num_train_samples`,
  `--set data.pilot_spacing=8`.
- **Metric:** NMSE, averaged over the samples on the linear scale and given in dB.

```bash
python main_downstream.py --task channel_estimation
python main_downstream.py --task channel_estimation --scenario array64_0p5ms
```

## Channel prediction

Predict the next `h` snapshots from `k` observed snapshots.

- **Input / output:** `[N, 2, k, 32, A]` / `[N, 2, h, 32, A]`.
- **Head:** two-layer MLP per token (24,832 parameters), NMSE loss.
- **Options:** `--observed_snapshots` (k), `--prediction_horizon` (h), `--scenario` (`urban_0p5ms` with
  `k + h` ≤ 16, `urban_2ms` and `array64_0p5ms` with `k + h` ≤ 12), `--num_train_samples`.
- **Metric:** NMSE in dB over all predicted snapshots, and per predicted snapshot.

```bash
python main_downstream.py --task channel_prediction                                                 # 3 -> 1
python main_downstream.py --task channel_prediction --observed_snapshots 11 --prediction_horizon 1
```

## Beam prediction

Predict the best 28-GHz beam at the next snapshot from 12 observed 3.5-GHz snapshots.

- **Input / output:** `[N, 2, 12, 32, 32]` / scores of the `B` beams of a DFT codebook.
- **Head:** spatial mean of the tokens in three time bins, PCA to 32 dimensions, two-layer GRU (64 units)
  and a linear layer; cross-entropy loss.
- **Options:** `--scenario` (`30kmh_2ms`, `60kmh_2ms`, `30kmh_20ms`, `60kmh_20ms`, `60kmh_50ms`),
  `--num_beams` (16, 32, 64, 128, 256), `--set head.type=pooled_mlp` for other heads.
- **Metrics:** Top-1 and Top-3 accuracy, macro F1, and the loss of beam power in dB.

```bash
python main_downstream.py --task beam_prediction
python main_downstream.py --task beam_prediction --scenario 60kmh_20ms --num_beams 64
```

## Localization

Estimate the position of the transmitter along a road from CSI and one image.

- **Input / output:** CSI `[N, 2, 1, 128, 32]` and ResNet-18 features `[N, 1000]` / position in metres.
- **Head:** PCA of the mean token to 32 dimensions, fusion with the image feature, MLP with three hidden
  layers (148,737 parameters); MSE loss, fixed number of epochs.
- **Options:** `--set data.protocol=position_folds` (paper) or `official`.
- **Metrics:** mean, median and 90th percentile of the absolute error. With `position_folds`, every labelled
  sample is evaluated by a model that was trained on other positions, and the deviation is over ten seeds.

```bash
python main_downstream.py --task localization
```

The positions of the official test split were not released, so there is no separate test evaluation.

## Inference on your own CSI

`inference.py` applies a trained model to an `.npz` file with complex CSI. Set the three paths at the top of
the file, or pass them on the command line:

```bash
python inference.py --model checkpoints/tempowimae_v2_nano.pth --input my_csi.npz --output embeddings.npz
python inference.py --model outputs/channel_prediction/<run>/model.pth --input my_csi.npz --output prediction.npz --normalize
```

| Model file | Arrays in the input file | Arrays in the output file |
|---|---|---|
| Pretrained model | `csi` `[N, T, S, A]`, for planar arrays also `array_shape` `(rows, columns)` | `embeddings` `[N, 64]` |
| Channel estimation | `pilots` `[N, 4, S/4, A]` | `csi` `[N, 4, S, A]` |
| Channel prediction | `csi` `[N, k, S, A]` | `csi` `[N, h, S, A]` |
| Beam prediction | `csi_3p5ghz` `[N, 12, S, A]` | `beam_index`, `top3_beams`, `beam_probability` |
| Localization | `csi` `[N, S, A]`, `image_features` `[N, 1000]` | `position` |

The models expect samples of unit RMS. `--normalize` scales every input sample and scales predicted CSI back;
embeddings are always computed from scaled samples. `--member` selects one of the trained models (seeds).

For channel prediction, `--normalize` scales by the observed snapshots only, whereas the prepared datasets are
scaled over a window that includes the predicted snapshots. The input scale therefore differs slightly from
training: with the default model and 3 → 1 prediction, the test NMSE is -19.8 dB instead of -21.1 dB. For use
on your own data, train the head on data that were scaled in the same way as at inference.

## Reproducing the paper

Two pretrained models are provided. The default model `tempowimae_v2_nano.pth` was pretrained for 200 epochs
on all sixteen WiFo datasets. The matched model `tempowimae_v2_nano_matched.pth` was pretrained for 25 epochs
on four of them, with the same data and epochs as the models it is compared with in the paper.

The comparison tables use the matched model. Channel estimation and prediction use one head seed (100), beam
prediction the mean over five seeds and localization over ten.

```bash
M=checkpoints/tempowimae_v2_nano_matched.pth

# Channel estimation
python main_downstream.py --task channel_estimation --checkpoint $M

# Channel prediction
for kh in "3 1" "2 2" "4 1" "8 1" "11 1"; do set -- $kh
  python main_downstream.py --task channel_prediction --checkpoint $M --observed_snapshots $1 --prediction_horizon $2
done

# Beam prediction
for scenario in 30kmh_2ms 60kmh_2ms 30kmh_20ms 60kmh_20ms 60kmh_50ms; do for beams in 32 64 256; do
  python main_downstream.py --task beam_prediction --checkpoint $M --scenario $scenario --num_beams $beams
done; done

# Localization
python main_downstream.py --task localization --checkpoint $M
```

Other studies of the paper:

```bash
M=checkpoints/tempowimae_v2_nano_matched.pth
# Transfer to 2-ms sampling and to the 8 x 8 array, mean over three seeds
python main_downstream.py --task channel_prediction --checkpoint $M --scenario urban_2ms --seeds 100 101 202
python main_downstream.py --task channel_prediction --checkpoint $M --scenario array64_0p5ms --seeds 100 101 202
# Label efficiency: 40, 80, 200 or 400 training samples
python main_downstream.py --task channel_prediction --checkpoint $M --num_train_samples 80
# Prediction depth: the last value of nmse_db_per_snapshot is reported
python main_downstream.py --task channel_prediction --checkpoint $M --encoder_mode full --observed_snapshots 5 --prediction_horizon 11
# Pooled beam heads: pooled_linear, pooled_mlp or pooled_gru
python main_downstream.py --task beam_prediction --checkpoint $M --seeds 1 2 3 --set head.type=pooled_gru training.optimizer=adamw training.selection_metric=macro_f1
```

Results depend slightly on the GPU, the CUDA version and the PyTorch version. Localization is the most
sensitive task, because its heads are trained for 12,800 epochs on 480 samples; compare its mean and deviation
over the ten seeds rather than single seeds.

## Troubleshooting

| Problem | Solution |
|---|---|
| `Data file not found` | Set the folder at the top of `main_downstream.py` or pass `--data_path`. |
| `CUDA is not available` | Use `--device cpu`, or install a PyTorch version that matches your driver. |
| CUDA out of memory | Reduce `--batch_size`. |
| `Expected a CSI tensor [B, 2, T, S, A]` | Check the axis order (subcarriers before antennas) and load the model for your input size. |
| Poor results on your own CSI | Scale every sample to unit RMS and check `array_shape` and the order of the antennas. |
