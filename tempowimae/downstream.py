"""
TempoWiMAE-v2
Author: Mina Khadem
Affiliation: Universitat Pompeu Fabra (UPF), Barcelona
Year: 2026

The four downstream tasks: channel estimation, channel prediction, beam prediction and localization.
"""

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .engine import DownstreamModel, DownstreamTask, TaskData, fit, fit_heads_jointly
from .utils import (beam_power_loss_db, macro_f1, nmse, position_error, read_checkpoint, to_db, top_k_accuracy)


# =============================================================================
# Shared by the tasks: data files, token head and feature projections
# =============================================================================

# ---------------------------------------------------------------------------
# Data files
# ---------------------------------------------------------------------------


def read_archive(path, required):
    """Read an ``.npz`` file and check that the ``required`` arrays are present."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}. Set the path at the top of the program or on the "
                                "command line, see DATASET.md.")
    with np.load(path, allow_pickle=False) as archive:
        missing = [key for key in required if key not in archive.files]
        if missing:
            raise KeyError(f"{path} has no array {', '.join(missing)}; it contains {', '.join(archive.files)}.")
        return {key: archive[key] for key in archive.files}


def array_shape(archive):
    """``(rows, columns)`` of the planar array, or ``None`` for a linear array."""
    if "array_shape" not in archive:
        return None
    return tuple(int(v) for v in archive["array_shape"])


def to_channels(csi):
    """Complex ``[N, T, S, A]`` to float ``[N, 2, T, S, A]`` (real and imaginary part)."""
    return torch.from_numpy(np.stack([csi.real, csi.imag], axis=1).astype(np.float32, copy=False))


def to_complex(tensor):
    """Inverse of :func:`to_channels`."""
    array = tensor.detach().cpu().numpy()
    return array[:, 0] + 1j * array[:, 1]


def unit_rms(csi):
    """Scale every complex sample to unit RMS. Returns the scaled CSI and the RMS values."""
    axes = tuple(range(1, csi.ndim))
    rms = np.sqrt((np.abs(csi) ** 2).mean(axis=axes, keepdims=True))
    return (csi / rms).astype(np.complex64), rms


# ---------------------------------------------------------------------------
# Heads and fixed projections
# ---------------------------------------------------------------------------


def token_mlp(embed_dim, token_values, layers=2):
    """MLP applied to every token. Options for ``layers``: 1 (linear), 2 (paper), 3."""
    if layers not in (1, 2, 3):
        raise ValueError(f"head.layers must be 1, 2 or 3; got {layers}.")
    if layers == 1:
        return nn.Sequential(nn.Linear(embed_dim, token_values))
    hidden = 2 * embed_dim
    modules = [nn.Linear(embed_dim, hidden), nn.ReLU()]
    for _ in range(layers - 2):
        modules += [nn.Linear(hidden, hidden), nn.ReLU()]
    return nn.Sequential(*modules, nn.Linear(hidden, token_values))


class FeatureStandardization(nn.Module):
    """Zero mean and unit variance with the statistics of the training features."""

    def __init__(self, dim, dtype=torch.float32):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim, dtype=dtype))
        self.register_buffer("std", torch.ones(dim, dtype=dtype))

    @torch.no_grad()
    def fit(self, features):
        values = features.cpu().numpy()
        self.mean.copy_(torch.from_numpy(values.mean(0)))
        self.std.copy_(torch.from_numpy(values.std(0) + 1e-6))

    def forward(self, features):
        return (features - self.mean) / self.std


class PrincipalComponents(nn.Module):
    """Principal components of the standardised training features, scaled to unit variance.

    Features have the shape ``[N, ..., dim]``; all leading dimensions are treated as samples.
    """

    def __init__(self, dim, components):
        super().__init__()
        if not 0 < components <= dim:
            raise ValueError(f"head.components must lie between 1 and {dim}; got {components}.")
        self.components = components
        self.register_buffer("mean", torch.zeros(dim, dtype=torch.float64))
        self.register_buffer("std", torch.ones(dim, dtype=torch.float64))
        self.register_buffer("basis", torch.zeros(dim, components, dtype=torch.float64))
        self.scaling = FeatureStandardization(components)

    @torch.no_grad()
    def fit(self, features):
        x = features.reshape(-1, features.shape[-1]).double()
        if len(x) <= self.components:
            raise ValueError(f"{len(x)} training features are too few for head.components = {self.components}.")
        self.mean.copy_(x.mean(0))
        self.std.copy_(x.std(0) + 1e-6)
        self.fit_basis((x - self.mean.to(x.device)) / self.std.to(x.device))
        self.scaling.fit(self.scores(x.to(self.mean.device)))

    def fit_basis(self, z):
        _, vectors = torch.linalg.eigh(z.T @ z / len(z))
        self.basis.copy_(vectors.flip(1)[:, :self.components])

    def scores(self, features):
        return ((features.double() - self.mean) / self.std @ self.basis).float()

    def forward(self, features):
        return self.scaling(self.scores(features)).float()


class DualPrincipalComponents(PrincipalComponents):
    """Principal components computed from the inner products of the training samples.

    The result equals :class:`PrincipalComponents` up to rounding and the signs of the components.
    The localization results of the paper use this form; the 32-bit inner products in batches of
    ``BATCH`` samples reproduce their rounding.
    """

    BATCH = 40

    def __init__(self, dim, components, num_samples):
        super().__init__(dim, components)
        self.register_buffer("basis", torch.zeros(num_samples, components, dtype=torch.float64))
        self.register_buffer("samples", torch.zeros(num_samples, dim))
        self.scaling = FeatureStandardization(components, torch.float64)

    def inner_products(self, z):
        return torch.cat([batch @ self.samples.T for batch in z.float().split(self.BATCH)]).double()

    def fit_basis(self, z):
        self.samples.copy_(z)
        values, vectors = torch.linalg.eigh(self.inner_products(z.to(self.samples.device)))
        order = torch.argsort(values, descending=True)[:self.components]
        self.basis.copy_(vectors[:, order] / values[order].sqrt())

    def scores(self, features):
        return self.inner_products((features.double() - self.mean) / self.std) @ self.basis


# =============================================================================
# Task 1: Channel estimation
# Full CSI from pilots on a subset of the subcarriers.
# =============================================================================

# ---------------------------------------------------------------------------
# Pilot interpolation
# ---------------------------------------------------------------------------


def interpolate_pilots(pilots, num_subcarriers):
    """Trilinear interpolation of the pilot CSI ``[N, 2, T, S_p, A]`` to all subcarriers.

    The pilot spacing is treated as a resampling of the subcarrier axis (``align_corners=False``),
    exactly as in the reported experiments.
    """
    size = (pilots.shape[2], num_subcarriers, pilots.shape[4])
    return F.interpolate(pilots, size=size, mode="trilinear", align_corners=False)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


def load_channel_estimation(root, split, scenario, pilot_spacing):
    """Read ``<root>/<split>/<scenario>.npz``.

    The file holds ``csi`` ``[N, T, S, A]`` (complex, unit RMS per sample) and, for planar arrays,
    ``array_shape``. Pilots are the subcarriers ``0, pilot_spacing, 2 * pilot_spacing, ...``.
    Returns the data (interpolated pilots and full CSI) and the array shape.
    """
    archive = read_archive(Path(root) / split / f"{scenario}.npz", ["csi"])
    full = to_channels(archive["csi"])
    if full.shape[3] % pilot_spacing:
        raise ValueError(f"data.pilot_spacing = {pilot_spacing} does not divide {full.shape[3]} subcarriers.")
    interpolated = interpolate_pilots(full[:, :, :, ::pilot_spacing], full.shape[3])
    return TaskData(interpolated, full), array_shape(archive)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class ChannelEstimationModel(DownstreamModel):
    """Full CSI from interpolated pilots.

    Input and output: ``[B, 2, T, S, A]``. The input is scaled to unit RMS per sample.
    """

    def __init__(self, encoder, token_values, head_layers=2):
        super().__init__(encoder)
        self.head = token_mlp(encoder.embed_dim, token_values, head_layers)

    def encode(self, csi):
        rms = torch.sqrt(csi.pow(2).mean(dim=(1, 2, 3, 4), keepdim=True) + 1e-6)
        return self.encoder(csi / rms)

    def predict(self, features):
        return self.encoder.patch_embed.merge(self.head(features))


# ---------------------------------------------------------------------------
# Training and evaluation
# ---------------------------------------------------------------------------


class ChannelEstimation(DownstreamTask):
    """MSE training, model selection by validation NMSE, evaluation by test NMSE."""

    task = "channel_estimation"
    input_keys = ("pilots",)

    def load(self, split):
        data = self.config["data"]
        samples, self.array_shape = load_channel_estimation(data["root"], split, data["scenario"],
                                                            int(data["pilot_spacing"]))
        self.input_size = tuple(samples.csi.shape[2:])
        return samples

    def geometry(self):
        snapshots, subcarriers, antennas = self.input_size
        return dict(num_snapshots=snapshots, num_subcarriers=subcarriers, num_antennas=antennas,
                    array_shape=self.array_shape)

    def build_head(self, encoder):
        return ChannelEstimationModel(encoder, encoder.config.token_values, int(self.config["head"]["layers"]))

    def training_split(self, train, seed):
        """One fixed random order per seed; a label budget keeps its first samples."""
        order = np.arange(len(train))
        np.random.RandomState(seed).shuffle(order)
        return train.subset(order[:self.config["data"]["num_train_samples"]])

    def batch_order(self, seed):
        return None

    def loss(self, prediction, target):
        return F.mse_loss(prediction, target)

    def score(self, prediction, target):
        return nmse(prediction, target)

    def metrics(self, prediction, data):
        value = float(nmse(prediction, data.target))
        return {"nmse": value, "nmse_db": to_db(value)}

    def describe(self, metrics):
        return f"NMSE {metrics['nmse_db']:.2f} dB"

    # -- inference ------------------------------------------------------------

    def inference_inputs(self, arrays, encoder_config):
        pilots = to_channels(arrays["pilots"])
        return TaskData(interpolate_pilots(pilots, encoder_config["num_subcarriers"]))

    def inference_outputs(self, prediction):
        return {"csi": to_complex(prediction)}


# =============================================================================
# Task 2: Channel prediction
# Future CSI snapshots from observed ones.
# =============================================================================

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


def load_channel_prediction(root, split, scenario, observed, horizon):
    """Read ``<root>/<split>/<scenario>.npz``.

    The file holds ``csi`` ``[N, T, S, A]`` (complex, unit RMS over the stored sequence) and, for
    planar arrays, ``array_shape``. The first ``observed`` snapshots are the input and the next
    ``horizon`` snapshots are the target. Returns the data and the array shape.
    """
    archive = read_archive(Path(root) / split / f"{scenario}.npz", ["csi"])
    csi = archive["csi"]
    if observed < 1 or horizon < 1 or observed + horizon > csi.shape[1]:
        raise ValueError(f"data.observed_snapshots = {observed} and data.prediction_horizon = {horizon} do not fit "
                         f"the {csi.shape[1]} snapshots of scenario '{scenario}'.")
    sequence = to_channels(csi[:, :observed + horizon])
    return TaskData(sequence[:, :, :observed], sequence[:, :, observed:]), array_shape(archive)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class ChannelPredictionModel(DownstreamModel):
    """Future CSI from observed snapshots.

    The observed snapshots ``[B, 2, K, S, A]`` are extended with zeros up to the window length of
    the encoder. Every token is mapped to its CSI values and the ``horizon`` snapshots after the
    observation are returned, ``[B, 2, horizon, S, A]``.
    """

    def __init__(self, encoder, token_values, observed, horizon, head_layers=2):
        super().__init__(encoder)
        self.observed, self.horizon = observed, horizon
        self.window = encoder.patch_embed.input_size[0]
        if observed < 1 or horizon < 1 or observed + horizon > self.window:
            raise ValueError(f"{observed} observed and {horizon} predicted snapshots do not fit a window of "
                             f"{self.window} snapshots.")
        self.head = token_mlp(encoder.embed_dim, token_values, head_layers)

    def encode(self, csi):
        b, c, _, s, a = csi.shape
        padding = csi.new_zeros(b, c, self.window - self.observed, s, a)
        return self.encoder(torch.cat([csi, padding], dim=2))

    def predict(self, features):
        window = self.encoder.patch_embed.merge(self.head(features))
        return window[:, :, self.observed:self.observed + self.horizon]


# ---------------------------------------------------------------------------
# Training and evaluation
# ---------------------------------------------------------------------------


class ChannelPrediction(DownstreamTask):
    """NMSE training, model selection by validation NMSE, evaluation by test NMSE."""

    task = "channel_prediction"
    input_keys = ("csi",)

    def __init__(self, config, encoder_config=None):
        super().__init__(config, encoder_config)
        self.observed = int(config["data"]["observed_snapshots"])
        self.horizon = int(config["data"]["prediction_horizon"])

    def load(self, split):
        data = self.config["data"]
        samples, self.array_shape = load_channel_prediction(data["root"], split, data["scenario"], self.observed,
                                                            self.horizon)
        self.input_size = tuple(samples.csi.shape[3:])
        return samples

    def geometry(self):
        """The window is the next multiple of the tubelet size (4) after the last target."""
        subcarriers, antennas = self.input_size
        return dict(num_snapshots=-(-(self.observed + self.horizon) // 4) * 4, num_subcarriers=subcarriers,
                    num_antennas=antennas, array_shape=self.array_shape)

    def build_head(self, encoder):
        return ChannelPredictionModel(encoder, encoder.config.token_values, self.observed, self.horizon,
                                      int(self.config["head"]["layers"]))

    def training_split(self, train, seed):
        """The stored order; a label budget selects a random subset per seed."""
        budget = self.config["data"]["num_train_samples"]
        if budget is None or int(budget) >= len(train):
            return train
        return train.subset(np.sort(np.random.RandomState(seed).permutation(len(train))[:int(budget)]))

    def batch_order(self, seed):
        return None

    def loss(self, prediction, target):
        return nmse(prediction, target)

    def score(self, prediction, target):
        return nmse(prediction, target)

    def metrics(self, prediction, data):
        value = float(nmse(prediction, data.target))
        steps = [to_db(float(nmse(prediction[:, :, t], data.target[:, :, t]))) for t in range(self.horizon)]
        return {"nmse": value, "nmse_db": to_db(value), "nmse_db_per_snapshot": steps}

    def describe(self, metrics):
        text = f"NMSE {metrics['nmse_db']:.2f} dB"
        if self.horizon > 1:
            text += " (per snapshot " + ", ".join(f"{v:.2f}" for v in metrics["nmse_db_per_snapshot"]) + ")"
        return text

    # -- inference ------------------------------------------------------------

    def inference_inputs(self, arrays, encoder_config):
        csi = arrays["csi"]
        if csi.shape[1] < self.observed:
            raise ValueError(f"The model observes {self.observed} snapshots, got {csi.shape[1]}.")
        return TaskData(to_channels(csi[:, :self.observed]))

    def inference_outputs(self, prediction):
        return {"csi": to_complex(prediction)}


# =============================================================================
# Task 3: Beam prediction
# Best 28-GHz beam at the next snapshot from observed 3.5-GHz CSI.
# =============================================================================

# ---------------------------------------------------------------------------
# Beam codebook
# ---------------------------------------------------------------------------

# Codebook size: (azimuth beams, elevation beams).
CODEBOOK_GRIDS = {16: (8, 2), 32: (8, 4), 64: (16, 4), 128: (16, 8), 256: (32, 8)}


def dft_codebook(num_beams, rows=4, columns=8):
    """Two-dimensional DFT codebook of a planar array, ``[num_beams, rows * columns]``.

    Antenna ``n`` is in column ``n // rows`` and row ``n % rows``. Beam ``b`` has the azimuth
    index ``b // elevation_beams`` and the elevation index ``b % elevation_beams``.
    """
    if num_beams not in CODEBOOK_GRIDS:
        raise ValueError(f"head.num_beams must be one of {', '.join(map(str, CODEBOOK_GRIDS))}; got {num_beams}.")
    azimuth, elevation = CODEBOOK_GRIDS[num_beams]
    antenna = np.arange(rows * columns)
    psi_azimuth = (np.arange(azimuth) + 0.5 - azimuth / 2) / azimuth
    psi_elevation = (np.arange(elevation) + 0.5 - elevation / 2) / elevation
    phase = (np.repeat(psi_azimuth, elevation)[:, None] * (antenna // rows)
             + np.tile(psi_elevation, azimuth)[:, None] * (antenna % rows))
    return (np.exp(2j * np.pi * phase) / np.sqrt(rows * columns)).astype(np.complex64)


def beam_powers(channel, codebook):
    """Received power ``|h f^*|^2`` of every beam, ``[N, num_beams]``."""
    return np.abs(channel.astype(np.complex128) @ codebook.conj().T.astype(np.complex128)) ** 2


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


def load_beam_prediction(root, split, scenario, num_beams):
    """Read ``<root>/<split>/<scenario>.npz``.

    Arrays:
        csi_3p5ghz: ``[N, K, S, A]`` observed CSI with unit RMS per sample.
        channel_28ghz: ``[N, A]`` channel at the target snapshot; its best beam is the label.
        array_shape: rows and columns of the antenna array.

    Returns the data, the beam powers ``[N, num_beams]`` and the array shape.
    """
    archive = read_archive(Path(root) / split / f"{scenario}.npz", ["csi_3p5ghz", "channel_28ghz", "array_shape"])
    shape = array_shape(archive)
    power = beam_powers(archive["channel_28ghz"], dft_codebook(num_beams, *shape))
    labels = torch.from_numpy(power.argmax(axis=1))
    return TaskData(to_channels(archive["csi_3p5ghz"]), labels), power, shape


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

BEAM_HEADS = ("temporal_gru", "pooled_linear", "pooled_mlp", "pooled_gru")
POOLED_INPUT = 96   # Pooled vectors are zero-padded to this size


class TemporalGRUHead(nn.Module):
    """Two-layer GRU over the time bins; its last hidden state is mapped to the beam scores."""

    def __init__(self, input_dim, num_beams, hidden_dim=64):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers=2, batch_first=True)
        self.out = nn.Linear(hidden_dim, num_beams)

    def forward(self, x):
        states, _ = self.gru(x)
        return self.out(states[:, -1])


class BeamPredictionModel(DownstreamModel):
    """Scores of the beams at the next snapshot from observed low-band CSI.

    Input ``[B, 2, K, S, A]`` with unit RMS per sample. The window is completed with zeros, and the
    tokens of the unobserved snapshots are removed before the first encoder block.

    ``head`` options:
        temporal_gru: spatial mean of the tokens of every time step, projection to ``components``
            dimensions, two-layer GRU (paper's main head).
        pooled_linear, pooled_mlp, pooled_gru: mean of all observed tokens, followed by a linear
            layer, a two-layer MLP or a GRU with sequence length one.
    """

    def __init__(self, encoder, observed, num_beams, head="temporal_gru", components=32):
        super().__init__(encoder)
        if head not in BEAM_HEADS:
            raise ValueError(f"head.type must be one of {', '.join(BEAM_HEADS)}; got '{head}'.")
        tokenizer = encoder.patch_embed
        tubelet = tokenizer.patch_shape[0]
        self.window = tokenizer.input_size[0]
        if observed % tubelet or not 0 < observed <= self.window:
            raise ValueError(f"The number of observed snapshots ({observed}) must be a multiple of {tubelet} and at "
                             f"most {self.window}.")
        self.observed, self.time_bins = observed, observed // tubelet
        self.pooled = head != "temporal_gru"
        self.register_buffer("unobserved", encoder.grid_positions[:, 0] >= self.time_bins, persistent=False)
        self.projection = (FeatureStandardization(encoder.embed_dim) if self.pooled
                           else PrincipalComponents(encoder.embed_dim, components))
        self.head_type = head
        if head == "temporal_gru":
            self.head = TemporalGRUHead(components, num_beams)
        elif head == "pooled_gru":
            self.head = TemporalGRUHead(POOLED_INPUT, num_beams)
        elif head == "pooled_linear":
            self.head = nn.Linear(POOLED_INPUT, num_beams)
        else:
            self.head = nn.Sequential(nn.Linear(POOLED_INPUT, 2 * POOLED_INPUT), nn.ReLU(),
                                      nn.Linear(2 * POOLED_INPUT, num_beams))

    def pool(self, csi):
        """Encoder features before the projection: ``[B, time bins, D]`` or ``[B, D]``."""
        b, c, _, s, a = csi.shape
        padding = csi.new_zeros(b, c, self.window - self.observed, s, a)
        tokens = self.encoder(torch.cat([csi, padding], dim=2), self.unobserved.expand(b, -1))
        if self.pooled:
            return tokens.mean(dim=1)
        return tokens.reshape(b, self.time_bins, -1, tokens.shape[-1]).mean(dim=2)

    def encode(self, csi):
        return self.projection(self.pool(csi))

    def predict(self, features):
        if self.pooled:
            features = F.pad(features, (0, POOLED_INPUT - features.shape[-1]))
            if self.head_type == "pooled_gru":
                features = features.unsqueeze(1)
        return self.head(features)


# ---------------------------------------------------------------------------
# Training and evaluation
# ---------------------------------------------------------------------------


class BeamPrediction(DownstreamTask):
    """Cross-entropy training, selection by validation accuracy or F1, evaluation by accuracy."""

    task = "beam_prediction"
    input_keys = ("csi_3p5ghz",)
    seed_before_head = True
    evaluation_batch_size = 100

    def __init__(self, config, encoder_config=None):
        super().__init__(config, encoder_config)
        self.num_beams, self.power = int(config["head"]["num_beams"]), {}
        self.observed = int(config["data"]["observed_snapshots"])
        if self.options["selection_metric"] not in ("top1", "macro_f1"):
            raise ValueError("training.selection_metric must be top1 or macro_f1.")
        # Full 32-bit convolutions: the reported beam features were extracted without TF32.
        torch.backends.cudnn.allow_tf32 = False

    def load(self, split):
        data = self.config["data"]
        samples, self.power[split], self.array_shape = load_beam_prediction(
            data["root"], split, data["scenario"], self.num_beams)
        if samples.csi.shape[2] < self.observed:
            raise ValueError(f"data.observed_snapshots = {self.observed} exceeds the {samples.csi.shape[2]} stored "
                             "snapshots.")
        samples.csi = samples.csi[:, :, -self.observed:]
        samples.power = self.power[split]
        self.input_size = tuple(samples.csi.shape[3:])
        return samples

    def geometry(self):
        subcarriers, antennas = self.input_size
        return dict(num_snapshots=int(self.config["data"]["window_snapshots"]), num_subcarriers=subcarriers,
                    num_antennas=antennas, array_shape=self.array_shape)

    def build_head(self, encoder):
        head = self.config["head"]
        return BeamPredictionModel(encoder, self.observed, self.num_beams, head["type"], int(head["components"]))

    def prepare(self, model, train):
        model.projection.fit(self.features(model.pool, train.csi))

    def loss(self, prediction, target):
        return F.cross_entropy(prediction, target)

    def score(self, prediction, target):
        predicted = prediction.argmax(dim=1)
        if self.options["selection_metric"] == "top1":
            return -(predicted == target).double().mean()
        return -macro_f1(predicted.numpy(), target.numpy())

    def metrics(self, prediction, data):
        scores, labels = prediction.numpy(), data.target.numpy()
        return {"top1": top_k_accuracy(scores, labels, 1), "top3": top_k_accuracy(scores, labels, 3),
                "macro_f1": macro_f1(scores.argmax(axis=1), labels),
                "beam_power_loss_db": beam_power_loss_db(scores, data.power)}

    def describe(self, metrics):
        return f"Top-1 {100 * metrics['top1']:.2f} %  Top-3 {100 * metrics['top3']:.2f} %"

    # -- inference ------------------------------------------------------------

    def inference_inputs(self, arrays, encoder_config):
        csi = arrays["csi_3p5ghz"]
        if csi.shape[1] < self.observed:
            raise ValueError(f"The model observes {self.observed} snapshots, got {csi.shape[1]}.")
        return TaskData(to_channels(csi[:, -self.observed:]))

    def inference_outputs(self, prediction):
        scores = prediction.softmax(dim=1).numpy()
        return {"beam_index": scores.argmax(axis=1), "top3_beams": np.argsort(-scores, axis=1)[:, :3],
                "beam_probability": scores}


# =============================================================================
# Task 4: Localization
# Position along the road from one CSI snapshot and one image.
# =============================================================================

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


def load_localization(root, split, name="wifo_vwl"):
    """Read ``<root>/<split>/<name>.npz``.

    Arrays:
        csi: ``[N, S, A]`` complex CSI with unit RMS per sample.
        image_features: ``[N, 1000]`` ImageNet ResNet-18 outputs.
        position: ``[N]`` position along the road in metres (absent in the unlabelled test split).
    """
    archive = read_archive(Path(root) / split / f"{name}.npz", ["csi", "image_features"])
    target = torch.from_numpy(archive["position"].astype(np.float64)) if "position" in archive else None
    data = TaskData(to_channels(archive["csi"][:, None]), target, (torch.from_numpy(archive["image_features"]),))
    return data, array_shape(archive)


def concatenate(first, second):
    return TaskData(torch.cat([first.csi, second.csi]), torch.cat([first.target, second.target]),
                    tuple(torch.cat(pair) for pair in zip(first.extra, second.extra)))


# ---------------------------------------------------------------------------
# Evaluation protocols
# ---------------------------------------------------------------------------


def position_folds(position, group_size=40, num_folds=5):
    """Folds that separate training and evaluation positions.

    The samples are sorted by position and cut into contiguous groups of ``group_size``; fold
    ``f`` evaluates the groups ``f, f + num_folds, ...``. Returns ``[(train, evaluation), ...]``.
    """
    order = np.argsort(position, kind="stable")
    group = np.empty(len(position), dtype=int)
    group[order] = np.arange(len(position)) // group_size
    return [(np.flatnonzero(group % num_folds != f), np.flatnonzero(group % num_folds == f)) for f in range(num_folds)]


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class FusionHead(nn.Module):
    """Position regression from CSI and image features."""

    def __init__(self, csi_dim=32, image_dim=1000, dim=64):
        super().__init__()
        self.csi = nn.Linear(csi_dim, dim)
        self.image_align = nn.Linear(image_dim, dim)
        self.regressor = nn.Sequential(nn.Linear(2 * dim, 128), nn.ReLU(), nn.Linear(128, 256), nn.ReLU(),
                                       nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 1))

    def forward(self, csi, image):
        return self.regressor(torch.cat([self.image_align(image), self.csi(csi)], dim=-1)).squeeze(-1)


class LocalizationModel(DownstreamModel):
    """Position along the road from one CSI snapshot and one image.

    Inputs: CSI ``[B, 2, 1, S, A]`` with unit RMS, repeated over the snapshots of one tubelet, and
    ResNet-18 image features ``[B, 1000]``. Output: position ``[B]`` in metres.
    """

    def __init__(self, encoder, num_train_samples, components=32, image_dim=1000):
        super().__init__(encoder)
        self.snapshots = encoder.patch_embed.input_size[0]
        self.projection = DualPrincipalComponents(encoder.embed_dim, components, num_train_samples)
        self.image_scaling = FeatureStandardization(image_dim)
        self.register_buffer("target_mean", torch.zeros(()))
        self.register_buffer("target_std", torch.ones(()))
        self.head = FusionHead(components, image_dim)

    def pool(self, csi):
        return self.encoder(csi.repeat(1, 1, self.snapshots, 1, 1)).mean(dim=1)

    def encode(self, csi):
        return self.projection(self.pool(csi))

    def predict(self, features, image):
        return self.head(features, self.image_scaling(image)) * self.target_std + self.target_mean


# ---------------------------------------------------------------------------
# Training and evaluation
# ---------------------------------------------------------------------------


class Localization(DownstreamTask):
    """MSE training for a fixed number of epochs, evaluation by the absolute position error.

    ``position_folds`` pools the 600 labelled samples and evaluates every sample in the fold that
    excludes its position group from training. ``official`` trains on the 500 training samples and
    evaluates the 100 validation samples. The model is never selected on evaluation samples.
    """

    task = "localization"
    input_keys = ("csi", "image_features")
    seed_before_head = True
    evaluation_batch_size = 120
    evaluation_splits = ("evaluation",)

    def __init__(self, config, encoder_config=None):
        super().__init__(config, encoder_config)
        self.protocol = config["data"]["protocol"]
        if self.protocol not in ("position_folds", "official"):
            raise ValueError(f"data.protocol must be position_folds or official; got '{self.protocol}'.")

    def load(self, split):
        samples, self.array_shape = load_localization(self.config["data"]["root"], split)
        self.input_size = tuple(samples.csi.shape[3:])
        return samples

    def load_splits(self):
        """Pool the labelled samples and define the ``(train, evaluation)`` indices of every fold."""
        first, second = self.load("train"), self.load("val")
        self.samples = concatenate(first, second)
        if self.protocol == "official":
            self.folds = [(np.arange(len(first)), np.arange(len(first), len(self.samples)))]
        else:
            data = self.config["data"]
            self.folds = position_folds(self.samples.target.numpy(), int(data["group_size"]), int(data["num_folds"]))

    def evaluation_data(self, split, member):
        return self.samples.subset(self.folds[member["fold"]][1])

    def geometry(self):
        subcarriers, antennas = self.input_size
        return dict(num_snapshots=4, num_subcarriers=subcarriers, num_antennas=antennas, array_shape=self.array_shape)

    def build_head(self, encoder):
        return LocalizationModel(encoder, self.num_train_samples, int(self.config["head"]["components"]))

    def restore(self, checkpoint, member=0):
        self.num_train_samples = len(checkpoint["members"][member]["state"]["projection.samples"])
        return super().restore(checkpoint, member)

    def prepare(self, model, train):
        """Fit the projections and the target scaling on the training samples."""
        model.projection.fit(self.features(model.pool, train.csi).to(self.device))
        model.image_scaling.fit(train.extra[0])
        model.target_mean.fill_(float(np.float32(train.target.numpy().mean())))
        model.target_std.fill_(float(np.float32(train.target.numpy().std(ddof=1))))

    def loss(self, prediction, target):
        return ((prediction - target) ** 2).mean(dim=-1)

    def metrics(self, prediction, data):
        return position_error(prediction.numpy(), data.target.numpy())

    def describe(self, metrics):
        return f"mean error {metrics['mean_error_m']:.3f} m  median {metrics['median_error_m']:.3f} m"

    # -- training -------------------------------------------------------------

    def train_members(self):
        """One model per fold and seed. The heads of a frozen encoder are trained jointly."""
        members = [(fold, int(seed)) for fold in range(len(self.folds)) for seed in self.options["seeds"]]
        generators = [torch.Generator().manual_seed(1000 * seed + 7) for _, seed in members]
        epochs, models, inputs, targets = int(self.options["epochs"]), [], [], []
        for (fold, seed), generator in zip(members, generators):
            train = self.samples.subset(self.folds[fold][0])
            self.num_train_samples = len(train)
            model = self.build_model(seed).to(self.device)
            self.prepare(model, train)
            target = (train.target.float().to(self.device) - model.target_mean) / model.target_std
            if self.mode == "frozen":
                models.append(model)
                inputs.append((self.features(model.encode, train.csi),
                               self.features(model.image_scaling, train.extra[0])))
                targets.append(target)
                continue

            def forward(csi, image, model=model):
                return model.head(model.encode(csi), model.image_scaling(image))

            history, _ = fit(model, forward, train.inputs, target.cpu(), None, self.options, self.loss, None,
                             self.device, generator)
            yield {"seed": seed, "fold": fold, "best_epoch": epochs, "history": history}, model
        if self.mode == "frozen":
            history = fit_heads_jointly([model.head for model in models], [torch.stack(x) for x in zip(*inputs)],
                                        torch.stack(targets), self.options, self.loss, generators, self.device)
            for m, ((fold, seed), model) in enumerate(zip(members, models)):
                own = [{"epoch": h["epoch"], "training_loss": h["training_loss"][m]} for h in history]
                yield {"seed": seed, "fold": fold, "best_epoch": epochs, "history": own}, model

    def summarize(self, members):
        """Average over the folds for every seed, then mean and standard deviation over the seeds."""
        summary = {}
        for name in members[0]["metrics"]["evaluation"]:
            per_seed = {}
            for member in members:
                per_seed.setdefault(member["seed"], []).append(member["metrics"]["evaluation"][name])
            values = np.asarray([np.mean(v) for v in per_seed.values()])
            summary[name] = {"mean": float(values.mean()), "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0}
        return {"evaluation": summary}

    # -- inference ------------------------------------------------------------

    def inference_inputs(self, arrays, encoder_config):
        csi = to_channels(arrays["csi"][:, None])
        return TaskData(csi, extra=(torch.from_numpy(arrays["image_features"].astype(np.float32)),))

    def inference_outputs(self, prediction):
        return {"position": prediction.numpy()}


# =============================================================================
# Selection of the task, evaluation and inference
# =============================================================================

TASKS = {task.task: task for task in (ChannelEstimation, ChannelPrediction, BeamPrediction, Localization)}


def create_task(config, encoder_config=None):
    """Task object for the resolved configuration ``config``."""
    if config.get("task") not in TASKS:
        raise ValueError(f"task must be one of {', '.join(TASKS)}; got '{config.get('task')}'.")
    return TASKS[config["task"]](config, encoder_config)


def load_downstream(path, data_path=None, device=None):
    """Read a downstream checkpoint (``model.pth`` of a run). Returns ``(checkpoint, task)``."""
    checkpoint = read_checkpoint(path)
    if "members" not in checkpoint:
        raise ValueError(f"{path} is not a downstream checkpoint. Use the model.pth written by main_downstream.py.")
    config = checkpoint["config"]
    if data_path is not None:
        config["data"]["root"] = data_path
    if device is not None:
        config["device"] = device
    return checkpoint, create_task(config, checkpoint["encoder_config"])


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def evaluate(path, split="test", data_path=None, device=None, output=None):
    """Recompute the metrics of all models in a downstream checkpoint on one split.

    Localization models are always evaluated on the evaluation samples of their own fold.
    """
    checkpoint, task = load_downstream(path, data_path, device)
    if split not in task.evaluation_splits:
        split = task.evaluation_splits[-1]
    task.load_splits()
    members = []
    for index, member in enumerate(checkpoint["members"]):
        model = task.restore(checkpoint, index)
        record = {key: member[key] for key in ("seed", "fold") if key in member}
        record["metrics"] = task.evaluate_member(model, member, (split,))
        members.append(record)
    results = {"task": task.task, "checkpoint": str(path), "split": split,
               "summary": task.summarize(members)[split], "members": members}
    if output is not None:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_text(json.dumps(results, indent=2))
    return results


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------


def infer(path, input_file, output_file, member=0, normalize=False, device=None):
    """Apply one trained model to new CSI and write the predictions to an ``.npz`` file.

    Args:
        path: downstream checkpoint.
        input_file: ``.npz`` file with the arrays listed in ``input_keys`` of the task.
        member: index of the model in the checkpoint (seed, or fold and seed).
        normalize: scale every input sample to unit RMS. CSI outputs are scaled back.
    """
    checkpoint, task = load_downstream(path, device=device)
    if not 0 <= member < len(checkpoint["members"]):
        raise ValueError(f"member must lie between 0 and {len(checkpoint['members']) - 1}.")
    arrays, csi_key, scale = read_archive(input_file, task.input_keys), task.input_keys[0], None
    if normalize:
        arrays[csi_key], scale = unit_rms(arrays[csi_key])
    data = task.inference_inputs(arrays, checkpoint["encoder_config"])
    outputs = task.inference_outputs(task.predict(task.restore(checkpoint, member), data))
    if scale is not None and "csi" in outputs:
        outputs["csi"] = outputs["csi"] * scale
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_file, **outputs)
    return outputs
