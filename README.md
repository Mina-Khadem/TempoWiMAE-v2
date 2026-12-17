# TempoWiMAE-v2

Official PyTorch implementation of

> **TempoWiMAE: Self-Supervised Spatiotemporal Representation Learning for Wireless Channels**<br>
> Mina Khadem, Sina Beyraghi, Giovanni Geraci

TempoWiMAE-v2 is a self-supervised foundation model for time-varying wireless channels. It learns from
unlabeled sequences of channel state information (CSI) how a channel is structured over frequency and
antennas, and how it evolves over time. The pretrained encoder is then kept frozen and reused for channel
estimation, channel prediction, beam prediction and localization.

<p align="center">
  <img src="assets/overview.png" width="100%" alt="Overview of TempoWiMAE-v2: pretraining and downstream evaluation">
</p>

## Motivation

Most deep learning models for wireless communications are built for one task and one scenario, and have to be
trained again when either changes. Foundation models learn reusable representations from unlabeled data
instead. For wireless channels, two properties make this difficult:

- **Channels move.** Mobility, scattering and Doppler change the channel from one snapshot to the next. Many
  wireless foundation models process single snapshots and never see this evolution.
- **Antennas have a geometry.** The direction of a propagation path appears as a phase progression along both
  dimensions of a planar array. Tokens built along a flat list of antennas capture only one of them.

TempoWiMAE-v2 takes both into account at three stages: how CSI is divided into tokens, how tokens interact,
and what the model has to learn during pretraining.

## Method

The model is an asymmetric masked autoencoder. A sequence of complex CSI snapshots is divided into small
blocks of time, subcarriers and antennas, called tubelets. Most of them are hidden, the encoder processes
only the visible ones, and a light decoder reconstructs the rest. After pretraining, the decoder is
discarded.

### 1. Geometry-aware tubelet tokenization

Each token covers 4 snapshots, 4 subcarriers and 4 antennas. Instead of four consecutive antennas, which form
one column of the array, the four antennas form a 2 × 2 sub-array. Every token therefore contains phase
differences along both array dimensions. This is a fixed reordering of the antennas, so the numbers of tokens
and parameters stay the same.

<p align="center">
  <img src="assets/tokenization.png" width="90%" alt="Geometry-aware tubelet tokenization">
</p>

### 2. Factored space-time attention

Joint attention lets every token interact with every other token. TempoWiMAE-v2 separates the two kinds of
interaction across layers:

- **Temporal layers (T)** connect the same subcarrier-antenna position over time.
- **Spatial-frequency layers (S)** connect all positions within the same time step.

The separation is a fixed bias, 0 for allowed pairs and −∞ for all others, that is added to the attention
scores. It has no parameters, works with any set of visible tokens, and gives joint attention again when it
is removed. Both variants can thus be compared with identical model capacity. The positional encoding follows
the same idea and is the sum of a temporal and a spatial-frequency part.

<p align="center">
  <img src="assets/attention.png" width="60%" alt="Joint attention and factored attention">
</p>

### 3. Channel dynamics-aware pretraining

Three objectives are combined:

```math
\mathcal{L}_{\mathrm{CD}} = \mathcal{L}_{\mathrm{NMSE}} + \lambda_{\mathrm{MLCC}}\,\mathcal{L}_{\mathrm{MLCC}} + \lambda_{\mathrm{CTCL}}\,\mathcal{L}_{\mathrm{CTCL}}
```

| Objective | What the encoder has to do |
|---|---|
| **Masked reconstruction** | Recover the hidden tubelets from the visible ones |
| **Multi-lag channel correlation (MLCC)** | Predict how well the channel still matches itself 1, 2, 4 and 8 snapshots later, that is, how fast it ages |
| **Cross-temporal contrastive learning (CTCL)** | Recognize that the first and the second half of a sequence belong to the same channel, that is, find what persists over time |

For the reconstruction, one of six masking patterns is drawn for every batch and hides 60 % of the tokens.
Patterns that hide complete time steps are drawn most often, because they force the model to learn the
evolution of the channel. The heads of the two additional objectives are used only during pretraining and add
no cost afterwards.

<p align="center">
  <img src="assets/masking.png" width="70%" alt="Six masking patterns"><br>
  <sub>The six masking patterns. Blue tokens are hidden, gray tokens are visible.</sub>
</p>

## Downstream tasks

The encoder stays frozen and only a small head is trained for each task. Partial and full fine-tuning and
training from scratch are also supported.

| Task | Question |
|---|---|
| **Channel estimation** | What is the full channel, given pilots on every fourth subcarrier? |
| **Channel prediction** | What are the next snapshots, given the past ones? |
| **Beam prediction** | Which 28 GHz beam will be the best one, given past 3.5 GHz channels? |
| **Localization** | Where is the user, given one channel snapshot and a camera image? |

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
assets/                 Figures of this page
```

## Citation

If this work is useful for your research, please cite:

```bibtex
@misc{khadem2026tempowimae,
  author = {Khadem, Mina and Beyraghi, Sina and Geraci, Giovanni},
  title  = {{TempoWiMAE}: Self-Supervised Spatiotemporal Representation Learning for Wireless Channels},
  year   = {2026},
  url    = {https://github.com/Mina-Khadem/TempoWiMAE-v2}
}
```

## Contact

Mina Khadem  
Wireless and Secure Communications Research Group (WiSeCom)  
Universitat Pompeu Fabra (UPF), Barcelona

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
