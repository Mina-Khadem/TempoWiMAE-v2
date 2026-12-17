# TempoWiMAE-v2

TempoWiMAE-v2 is a self-supervised foundation model for time-varying wireless channels. It is a masked
autoencoder for channel state information (CSI) over time, subcarriers and antennas. Its pretrained
encoder is used for channel estimation, channel prediction, beam prediction and localization.

- **Factored space-time attention.** Attention alternates between temporal and spatial-frequency blocks.
  The pattern is an attention bias and adds no parameters.
- **Geometry-aware tokens.** Each token covers 4 snapshots, 4 subcarriers and one 2 × 2 sub-array of the
  planar antenna array.
- **Channel dynamics-aware pretraining.** Masked reconstruction with six masking patterns is combined with
  multi-lag channel correlation (MLCC) and cross-temporal contrastive learning (CTCL).

This repository contains the pretrained models, the [pretraining code](PRETRAIN.md), the code of the four
[downstream tasks](DOWNSTREAM.md) and the [preparation of the datasets](DATASET.md).

## Pretrained models

| Model | Pretraining data | Epochs | Encoder parameters | File | SHA-256 |
|---|---|---|---|---|---|
| **TempoWiMAE-v2 nano** (default) | 16 WiFo datasets, 144,000 samples | 200 | 209,600 | [tempowimae_v2_nano.pth](checkpoints/tempowimae_v2_nano.pth) | `9b231d2a` |
| TempoWiMAE-v2 nano, matched | 4 WiFo datasets, 36,000 samples | 25 | 209,600 | [tempowimae_v2_nano_matched.pth](checkpoints/tempowimae_v2_nano_matched.pth) | `311d53af` |

Use the first model for your own work. The second one was pretrained with the same data and epochs as the
models it is compared with in the paper, and reproduces the paper's comparison tables. Both files contain
the weights after the last epoch, and the complete masked autoencoder (356,352 parameters).

## Installation

Python 3.10 or newer and PyTorch 2.1 or newer are required. A GPU is used when available, but is optional.

```bash
git clone https://github.com/Mina-Khadem/TempoWiMAE-v2.git
cd TempoWiMAE-v2
pip install -r requirements.txt
```

For a specific CUDA version, install PyTorch first as described on
[pytorch.org](https://pytorch.org/get-started/locally/).

## Quick start

Load the pretrained model and extract representations. No dataset is needed:

```python
import torch
from tempowimae import load_pretrained

model = load_pretrained("checkpoints/tempowimae_v2_nano.pth")

csi = torch.randn(8, 2, 16, 32, 32)             # [batch, real/imaginary, snapshots, subcarriers, antennas]
csi = csi / (2 * csi.pow(2).mean(dim=(1, 2, 3, 4), keepdim=True)).sqrt()    # unit RMS per sample

embedding = model.embed(csi)                    # [8, 64], one vector per sample
tokens = model.embed(csi, pooling="none")       # [8, 256, 64], one vector per token
encoder = model.encoder                         # torch.nn.Module for your own downstream model
```

**Input.** A real tensor `[B, 2, T, S, A]` with unit RMS per sample (mean of |h|² equal to 1). The numbers
of snapshots `T`, subcarriers `S` and antennas `A` must be multiples of 4. The model was pretrained with
16 × 32 × 32.

**Output.** One token of dimension 64 per 4 snapshots × 4 subcarriers × 4 antennas, in the order time,
subcarrier, antenna group.

**Other input sizes.** The same weights can be loaded for another size or antenna array:

```python
load_pretrained(path, num_snapshots=4)                                          # shorter sequences
load_pretrained(path, num_antennas=64, array_shape=(8, 8))                      # 8 x 8 planar array
load_pretrained(path, num_snapshots=4, num_subcarriers=128, array_shape=None)   # linear array
```

`array_shape` is `(rows, columns)` of a planar array with the antenna index `rows * column + row`.

## Usage

Every program starts with a few lines for the paths of your data and models. Edit these lines, or pass
the paths on the command line.

| Program | Purpose | Guide |
|---|---|---|
| `main_pretrain.py` | Pretrain the foundation model | [PRETRAIN.md](PRETRAIN.md) |
| `main_downstream.py` | Train and evaluate a downstream task | [DOWNSTREAM.md](DOWNSTREAM.md) |
| `inference.py` | Apply a trained model to your own CSI | [DOWNSTREAM.md](DOWNSTREAM.md#inference-on-your-own-csi) |
| `prepare_datasets.py` | Convert raw data to the required format | [DATASET.md](DATASET.md) |

```bash
# Downstream tasks with the frozen pretrained encoder
python main_downstream.py --task channel_estimation
python main_downstream.py --task channel_prediction
python main_downstream.py --task beam_prediction
python main_downstream.py --task localization

# Pretraining
python main_pretrain.py
```

## Results

Test results with a frozen encoder. The matched model reproduces the values of the paper:

| Task | Setting | Metric | Paper | Matched model | Default model |
|---|---|---|---|---|---|
| Channel estimation | 4 snapshots, every 4th subcarrier | NMSE (dB) | -15.75 | -15.75 | -15.14 |
| Channel prediction | 3 → 1 | NMSE (dB) | -20.96 | -20.96 | -21.12 |
| | 2 → 2 | NMSE (dB) | -18.27 | -18.27 | -17.76 |
| | 4 → 1 | NMSE (dB) | -15.89 | -15.89 | -19.17 |
| | 8 → 1 | NMSE (dB) | -11.49 | -11.49 | -14.49 |
| | 11 → 1 | NMSE (dB) | -20.73 | -20.73 | -21.43 |
| Beam prediction, | 32 beams | Top-1 (%) | 83.7 | 83.7 | 83.2 |
| mean of five scenarios | 64 beams | Top-1 (%) | 75.3 | 75.3 | 75.4 |
| | 256 beams | Top-1 (%) | 65.3 | 65.3 | 65.6 |
| Localization | five position folds | Mean error (m) | 2.74 ± 0.33 | 2.74 ± 0.33 | 2.87 ± 0.37 |

The channel-prediction values of the default model are also those of the scaling study in the paper. Its
other values were computed with this code and are not part of the paper. The commands are listed in
[DOWNSTREAM.md](DOWNSTREAM.md#reproducing-the-paper).

## Repository structure

```text
main_pretrain.py        Pretraining
main_downstream.py      Training and evaluation of the downstream tasks
inference.py            Embeddings and predictions for your own CSI
prepare_datasets.py     Conversion of the raw datasets
configs/
    pretrain.yaml       Model, masking, losses and optimization
    downstream.yaml     Settings of the four downstream tasks
tempowimae/
    model.py            Foundation model: tokenization, positional encoding, attention, autoencoder
    pretraining.py      Masking, losses, dataset and training loop
    downstream.py       The four downstream tasks: data, model, loss and metrics
    engine.py           Encoder modes and the training loop shared by the downstream tasks
    utils.py            Configuration, checkpoints, random seeds and metrics
checkpoints/            Pretrained models
```

## Citation

If you use this code or the pretrained models, please cite this repository:

```bibtex
@software{khadem2026tempowimaev2,
  author = {Khadem, Mina},
  title  = {{TempoWiMAE-v2}},
  year   = {2026}
}
```

The reference of the associated paper will be added here when it is available.

## Author

Mina Khadem  
Wireless and Secure Communications Research Group (WiSeCom)  
Universitat Pompeu Fabra (UPF), Barcelona  
2026

## License and acknowledgments

This repository is released under the Apache License 2.0, see [LICENSE](LICENSE), except for the parts
adapted from other projects. These keep their own licenses, listed in [NOTICE.md](NOTICE.md); the parts
from VideoMAE are mainly under CC BY-NC 4.0, which does not permit commercial use. The datasets are not
part of this repository and are not covered by its license, see [DATASET.md](DATASET.md).

Parts of the Transformer implementation are adapted from
[VideoMAE](https://github.com/MCG-NJU/VideoMAE), which builds on BEiT and timm; see [NOTICE.md](NOTICE.md).
The pretraining data belong to the [WiFo](https://github.com/PKU-PCNI/WiFo) dataset collection, and the
localization data to the SoM2025 challenge distributed with it. The other downstream data were generated
with [Sionna RT](https://github.com/NVlabs/sionna). We thank the authors for making their work available.
