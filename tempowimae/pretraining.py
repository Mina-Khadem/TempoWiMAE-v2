"""
TempoWiMAE-v2
Author: Mina Khadem
Affiliation: Universitat Pompeu Fabra (UPF), Barcelona
Year: 2026

Self-supervised pretraining of TempoWiMAE-v2: masking, losses, dataset and training loop.
"""

import contextlib
import json
import math
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .model import TempoWiMAE, TempoWiMAEConfig, count_parameters
from .utils import (create_run_directory, get_random_state, read_checkpoint, resolve_device, save_checkpoint,
                    save_config, set_random_state, set_seed, to_db)

_TINY = torch.finfo(torch.float32).tiny


# =============================================================================
# 1. Masking
# A mask is a boolean array over the flattened token grid (time, subcarrier, antenna); True marks a
# masked token. Every pattern masks a fixed number of tokens for a given ratio, so all samples of a
# batch keep the same number of visible tokens.
# =============================================================================

# ---------------------------------------------------------------------------
# Masking patterns
# ---------------------------------------------------------------------------
# The random choices use NumPy's global generator, which the trainer seeds.


def _random_flags(total, masked):
    flags = np.hstack([np.zeros(total - masked), np.ones(masked)])
    np.random.shuffle(flags)
    return flags.astype(bool)


def _masked_time_steps(num_t, ratio):
    return 0 if ratio <= 0 else min(num_t, max(1, int(ratio * num_t)))


def random_mask(grid, ratio):
    """Individual tokens, uniformly at random."""
    total = grid[0] * grid[1] * grid[2]
    return _random_flags(total, int(ratio * total)).reshape(grid)


def tube_mask(grid, ratio):
    """The same subcarrier-antenna positions at every time step."""
    positions = grid[1] * grid[2]
    return np.broadcast_to(_random_flags(positions, int(ratio * positions)).reshape(1, *grid[1:]), grid)


def frequency_tube_mask(grid, ratio):
    """Complete subcarrier groups for all antennas and time steps."""
    return np.broadcast_to(_random_flags(grid[1], int(ratio * grid[1]))[None, :, None], grid)


def antenna_tube_mask(grid, ratio):
    """Complete antenna groups for all subcarriers and time steps."""
    return np.broadcast_to(_random_flags(grid[2], int(ratio * grid[2]))[None, None, :], grid)


def temporal_frame_mask(grid, ratio):
    """A random subset of complete time steps (at least one)."""
    return np.broadcast_to(_random_flags(grid[0], _masked_time_steps(grid[0], ratio))[:, None, None], grid)


def temporal_tail_mask(grid, ratio):
    """The last time steps of the sequence (at least one)."""
    mask = np.zeros(grid, dtype=bool)
    mask[grid[0] - _masked_time_steps(grid[0], ratio):] = True
    return mask


MASKING_PATTERNS = {
    "random": random_mask,
    "tube": tube_mask,
    "temporal_frame": temporal_frame_mask,
    "temporal_tail": temporal_tail_mask,
    "antenna_tube": antenna_tube_mask,
    "frequency_tube": frequency_tube_mask,
}


def batch_mask(pattern, grid, ratio, batch_size):
    """Independent masks of one pattern and ratio, boolean ``[batch_size, N]``."""
    if pattern not in MASKING_PATTERNS:
        raise ValueError(f"Unknown masking pattern '{pattern}'. Options: {', '.join(MASKING_PATTERNS)}.")
    mask = np.stack([MASKING_PATTERNS[pattern](tuple(grid), ratio).reshape(-1) for _ in range(batch_size)])
    visible = mask.shape[1] - int(mask[0].sum())
    if visible == 0 or visible == mask.shape[1]:
        raise ValueError(f"Pattern '{pattern}' with ratio {ratio} leaves {visible} of {mask.shape[1]} tokens visible; "
                         "at least one token must be visible and one masked.")
    return mask


# ---------------------------------------------------------------------------
# Hybrid masking
# ---------------------------------------------------------------------------


class HybridMasking:
    """Draw one pattern per batch and apply it to all samples.

    Args:
        patterns: mapping from pattern name to ``{"weight": w, "ratio": r}``. The weights are
            normalised to selection probabilities. One entry gives single-pattern masking.
        grid: token grid (time, subcarrier, antenna).
    """

    def __init__(self, patterns, grid):
        unknown = set(patterns) - set(MASKING_PATTERNS)
        if unknown or not patterns:
            raise ValueError(f"Unknown or empty masking patterns {sorted(unknown)}. Options: "
                             f"{', '.join(MASKING_PATTERNS)}.")
        self.grid = tuple(grid)
        self.names = list(patterns)
        self.ratios = [float(patterns[name]["ratio"]) for name in self.names]
        weights = np.asarray([float(patterns[name]["weight"]) for name in self.names])
        if (weights < 0).any() or weights.sum() <= 0:
            raise ValueError("Masking weights must be non-negative with a positive sum.")
        if any(not 0 < ratio < 1 for ratio in self.ratios):
            raise ValueError("Masking ratios must lie between 0 and 1.")
        self.probabilities = weights / weights.sum()

    def sample(self, batch_size, generator):
        """Return ``(pattern name, mask [batch_size, N])``; ``generator`` is a ``RandomState``."""
        index = int(generator.choice(len(self.names), p=self.probabilities))
        return self.names[index], batch_mask(self.names[index], self.grid, self.ratios[index], batch_size)


# =============================================================================
# 2. Losses
# Total loss = reconstruction + weight * MLCC + weight * CTCL, with the weights of configs/pretrain.yaml.
# =============================================================================

# ---------------------------------------------------------------------------
# Masked reconstruction
# ---------------------------------------------------------------------------


def reconstruction_targets(csi, mask, tokenizer, standardize=True):
    """CSI values of the masked tokens, ``[B, N_masked, token_values]``.

    With ``standardize`` every token is normalised to zero mean and unit variance, separately
    for the real and imaginary part.
    """
    values = tokenizer.split(csi)
    if standardize:
        mean = values.mean(dim=-2, keepdim=True)
        values = (values - mean) / (values.var(dim=-2, unbiased=True, keepdim=True).sqrt() + 1e-6)
    values = values.flatten(2)
    return values[mask].reshape(len(csi), -1, values.shape[-1])


def reconstruction_loss(prediction, target):
    """Return ``(mse, nmse)`` over the masked tokens.

    The optimised term is the mean squared error. For standardised targets its value equals
    the NMSE up to a constant, because every target token then has the same energy; the NMSE
    (per-sample error energy over target energy, averaged over the batch) is logged.
    """
    squared_error = (prediction - target).pow(2)
    energy = target.pow(2).flatten(1).sum(dim=1).clamp_min(1e-8)
    return squared_error.mean(), (squared_error.flatten(1).sum(dim=1) / energy).mean()


# ---------------------------------------------------------------------------
# Multi-lag channel correlation
# ---------------------------------------------------------------------------


@torch.no_grad()
def channel_correlation_targets(csi, lags, relative_floor=1e-8):
    """Average normalised channel correlation at each lag.

    ``rho[b, k]`` is the mean over snapshots ``t`` and subcarriers ``s`` of
    ``|h(t,s)^H h(t+k,s)|^2 / (|h(t,s)|^2 |h(t+k,s)|^2)``, with ``h`` the channel vector over
    the antennas. Vectors whose power is below ``relative_floor`` times the sample mean are
    excluded.

    Returns:
        ``(rho, valid)`` of shape ``[B, len(lags)]``; ``valid`` marks lags with at least one pair.
    """
    channel = torch.complex(csi[:, 0].float(), csi[:, 1].float())
    power = (channel.real ** 2 + channel.imag ** 2).sum(-1)
    usable = power > relative_floor * power.mean(dim=(1, 2), keepdim=True) + _TINY
    channel = channel / torch.sqrt(power.clamp_min(_TINY)).unsqueeze(-1)
    num_t = channel.shape[1]
    rho, valid = [], []
    for lag in lags:
        inner = (channel[:, :num_t - lag].conj() * channel[:, lag:]).sum(-1)
        correlation = (inner.real ** 2 + inner.imag ** 2).clamp(0.0, 1.0)
        pairs = usable[:, :num_t - lag] & usable[:, lag:]
        count = pairs.sum(dim=(1, 2)).float()
        rho.append((correlation * pairs).sum(dim=(1, 2)) / count.clamp_min(1.0))
        valid.append(count > 0)
    return torch.stack(rho, dim=1), torch.stack(valid, dim=1)


class MultiLagCorrelationLoss(nn.Module):
    """Predict the channel correlation at several lags from the visible tokens of the masked pass.

    Args:
        embed_dim: encoder token dimension.
        lags: snapshot separations.
        seed: seed of the head initialisation (isolated from the global generator).
    """

    def __init__(self, embed_dim, lags=(1, 2, 4, 8), seed=0):
        super().__init__()
        self.lags = tuple(int(lag) for lag in lags)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.head = nn.Linear(embed_dim, len(self.lags))
            nn.init.normal_(self.head.weight, std=0.01)
            nn.init.zeros_(self.head.bias)

    def forward(self, visible_tokens, csi):
        """Mean squared error between predicted and measured correlations (32-bit precision)."""
        with torch.autocast(device_type=csi.device.type, enabled=False):
            rho, valid = channel_correlation_targets(csi, self.lags)
            prediction = torch.sigmoid(self.head(visible_tokens.float().mean(dim=1)))
            error = (prediction - rho) ** 2
            count = valid.float().sum()
            return (error * valid.float()).sum() / count if count > 0 else prediction.sum() * 0.0


# ---------------------------------------------------------------------------
# Cross-temporal contrastive learning
# ---------------------------------------------------------------------------


def temporal_segment(csi, start, stop):
    """Keep snapshots ``start:stop`` scaled to unit mean power; all other snapshots are zero."""
    csi = csi.detach().float()
    segment = csi[:, :, start:stop]
    rms = segment.pow(2).sum(dim=1).mean(dim=(1, 2, 3)).clamp_min(_TINY).sqrt().view(-1, 1, 1, 1, 1)
    view = torch.zeros_like(csi)
    view[:, :, start:stop] = segment / rms
    return view


def rotate_common_phase(csi, phase):
    """Multiply every complex CSI sample by ``exp(j phase)``; ``phase`` has shape ``[B]``."""
    cos, sin = torch.cos(phase).view(-1, 1, 1, 1), torch.sin(phase).view(-1, 1, 1, 1)
    real, imag = csi[:, 0], csi[:, 1]
    return torch.stack([cos * real - sin * imag, sin * real + cos * imag], dim=1)


def info_nce(first, second, temperature):
    """Symmetric InfoNCE over ``2B`` embeddings with cosine similarity.

    The positive of every anchor is the other view of the same sequence; the other ``2B - 2``
    embeddings are negatives. Returns ``(loss, top1)`` with the positive-retrieval accuracy.
    """
    b = first.shape[0]
    z = F.normalize(torch.cat([first, second]).float(), dim=1)
    logits = (z @ z.t()) / temperature
    logits = logits.masked_fill(torch.eye(2 * b, dtype=torch.bool, device=z.device), float("-inf"))
    target = torch.cat([torch.arange(b, 2 * b), torch.arange(0, b)]).to(z.device)
    return F.cross_entropy(logits, target), (logits.argmax(1) == target).float().mean()


class CrossTemporalContrastiveLoss(nn.Module):
    """Contrast two views of every CSI sequence.

    Args:
        embed_dim: encoder token dimension.
        num_snapshots, tubelet_size: sequence geometry.
        temperature: InfoNCE temperature.
        views: ``"temporal_split"``: first and second half of the sequence, each scaled to
            unit power and encoded without the tokens of the other half; ``"token_subsets"``:
            two random halves of the tokens of the complete sequence.
        random_phase: rotate every view by an independent common phase.
        hidden_dim, output_dim: projection head dimensions.
        seed: seed of the phases and token subsets; the head uses ``seed + 1``.
    """

    def __init__(self, embed_dim, num_snapshots, tubelet_size, temperature=0.2, views="temporal_split",
                 random_phase=True, hidden_dim=128, output_dim=64, seed=0):
        super().__init__()
        if views not in ("temporal_split", "token_subsets"):
            raise ValueError(f"views must be 'temporal_split' or 'token_subsets'; got '{views}'.")
        if num_snapshots % (2 * tubelet_size):
            raise ValueError("num_snapshots must be a multiple of 2 * tubelet_size for the contrastive loss.")
        self.num_snapshots = num_snapshots
        self.temperature = float(temperature)
        self.views = views
        self.random_phase = bool(random_phase)
        self.generator = torch.Generator().manual_seed(seed)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 1)
            self.head = nn.Sequential(nn.Linear(embed_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, output_dim))

    def _views(self, csi, encoder):
        """Two ``(input, removed-token mask)`` pairs."""
        b, n, device = len(csi), encoder.num_tokens, csi.device
        if self.views == "temporal_split":
            half = self.num_snapshots // 2
            second_half = encoder.grid_positions[:, 0] >= encoder.patch_embed.grid[0] // 2
            views = [(temporal_segment(csi, 0, half), second_half.expand(b, -1)),
                     (temporal_segment(csi, half, self.num_snapshots), (~second_half).expand(b, -1))]
        else:
            views = []
            for _ in range(2):
                order = torch.rand(b, n, generator=self.generator).argsort(dim=1)
                removed = torch.ones(b, n, dtype=torch.bool).scatter_(1, order[:, :n // 2], False)
                views.append((csi.detach().float(), removed.to(device)))
        if self.random_phase:
            phase = (torch.rand(b, 2, generator=self.generator) * (2.0 * math.pi)).to(device)
            views = [(rotate_common_phase(x, phase[:, i]), mask) for i, (x, mask) in enumerate(views)]
        return views

    def forward(self, encoder, csi, autocast):
        """Return ``(loss, top1)``. ``autocast`` is a factory of the mixed-precision context."""
        embeddings = []
        for view, mask in self._views(csi, encoder):
            with autocast():
                tokens = encoder(view, mask)
            embeddings.append(tokens.float().mean(dim=1))
        with torch.autocast(device_type=csi.device.type, enabled=False):
            return info_nce(self.head(embeddings[0]), self.head(embeddings[1]), self.temperature)


# =============================================================================
# 3. Dataset
# =============================================================================


class CSISequenceDataset(Dataset):
    """CSI sequences from one or more HDF5 files.

    Every file holds one complex dataset ``csi`` of shape ``[N, T, S, A]``. Samples are returned
    as float tensors ``[2, T, S, A]`` (real and imaginary part) without further normalisation.

    Args:
        paths: HDF5 files; the samples of all files are concatenated in the given order.
        max_samples_per_file: use only the first samples of every file (``None`` = all).
        preload: read the selected samples into memory once.
    """

    def __init__(self, paths, max_samples_per_file=None, preload=False):
        self.paths = [Path(path) for path in paths]
        self.index, self._arrays, shapes = [], {}, set()
        for file_id, path in enumerate(self.paths):
            if not path.exists():
                raise FileNotFoundError(f"Pretraining file not found: {path}. Set the data folder with --data_path or "
                                        "at the top of main_pretrain.py, see DATASET.md.")
            with h5py.File(path, "r") as handle:
                data = handle["csi"]
                count = len(data) if max_samples_per_file is None else min(len(data), int(max_samples_per_file))
                shapes.add(data.shape[1:])
                if preload:
                    self._arrays[file_id] = data[:count]
            self.index.extend((file_id, i) for i in range(count))
        if len(shapes) != 1:
            raise ValueError(f"All pretraining files must share one sample shape, got {sorted(shapes)}.")
        self.sample_shape = shapes.pop()
        self._handles = {}

    def __len__(self):
        return len(self.index)

    def __getitem__(self, item):
        file_id, i = self.index[item]
        if file_id in self._arrays:
            sample = self._arrays[file_id][i]
        else:
            if file_id not in self._handles:
                self._handles[file_id] = h5py.File(self.paths[file_id], "r")
            sample = self._handles[file_id]["csi"][i]
        return torch.from_numpy(np.stack([sample.real, sample.imag]).astype(np.float32, copy=False))


def pretraining_files(root, split, datasets):
    """Files ``<root>/<split>/D<i>.h5`` of the selected WiFo datasets."""
    return [Path(root) / split / f"D{int(i)}.h5" for i in datasets]


# =============================================================================
# 4. Training
# =============================================================================

# ---------------------------------------------------------------------------
# Learning-rate schedule
# ---------------------------------------------------------------------------


def learning_rate(step, steps_per_epoch, options):
    """Linear warm-up to ``learning_rate`` followed by cosine decay to ``final_learning_rate``."""
    peak, start = float(options["learning_rate"]), float(options["warmup_learning_rate"])
    final = float(options["final_learning_rate"])
    warmup_steps = int(options["warmup_epochs"]) * steps_per_epoch
    total_steps = int(options["epochs"]) * steps_per_epoch
    if step < warmup_steps:
        return start + (peak - start) * step / warmup_steps
    progress = min(1.0, max(0.0, (step - warmup_steps) / max(1, total_steps - warmup_steps)))
    return final + 0.5 * (peak - final) * (1 + math.cos(math.pi * progress))


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------


class Pretrainer:
    """Pretraining run defined by a configuration dictionary (see ``configs/pretrain.yaml``).

    Args:
        config: resolved configuration.
        resume: ``checkpoint_last.pth`` of an earlier run. The run continues in its own directory
            with the stored model, optimiser, random states and history.
    """

    def __init__(self, config, resume=None):
        self.config = config
        self.seed = int(config["seed"])
        self.device = resolve_device(config["device"])
        set_seed(self.seed)
        self.pattern_generator = np.random.RandomState(self.seed)

        model_config = TempoWiMAEConfig.from_dict(config["model"])
        self.model = TempoWiMAE(model_config).to(self.device)
        self.masking = HybridMasking(config["masking"]["patterns"], model_config.token_grid)
        self.standardize = bool(config["objectives"]["reconstruction"]["standardize_targets"])
        self._build_objectives(model_config)
        self._build_data(model_config)
        # Four mask draws precede the training, as in the runs of the released checkpoints. They keep
        # the mask sequence, so that the same configuration and hardware repeat those runs exactly.
        for i in range(4):
            k = i % len(self.masking.names)
            batch_mask(self.masking.names[k], model_config.token_grid, self.masking.ratios[k], 1)

        options = config["optimization"]
        self.parameters = list(self.model.parameters())
        groups = [{"params": list(self.model.parameters())}]
        for objective in (self.mlcc, self.ctcl):
            if objective is not None:
                groups.append({"params": list(objective.parameters())})
                self.parameters += list(objective.parameters())
        self.optimizer = torch.optim.AdamW(
            groups, lr=float(options["learning_rate"]), betas=tuple(options["betas"]), eps=1e-8,
            weight_decay=float(options["weight_decay"]))
        self.use_amp = (bool(options["mixed_precision"]) and self.device.type == "cuda"
                        and torch.cuda.is_bf16_supported())

        self.start_epoch, self.history, self.best = 0, [], float("inf")
        if resume is None:
            output = config["output"]
            self.run_dir = create_run_directory(output["directory"], config["model"]["size"])
            save_config(config, self.run_dir / "config.yaml")
        else:
            self._load_state(Path(resume))

    # -- setup ----------------------------------------------------------------

    def _build_objectives(self, model_config):
        mlcc, ctcl = self.config["objectives"]["mlcc"], self.config["objectives"]["ctcl"]
        self.mlcc_weight, self.ctcl_weight = float(mlcc["weight"]), float(ctcl["weight"])
        embed_dim = self.model.encoder.embed_dim
        self.mlcc = self.ctcl = None
        if self.mlcc_weight > 0:
            if not all(0 < int(lag) < model_config.num_snapshots for lag in mlcc["lags"]):
                raise ValueError("objectives.mlcc.lags must lie between 1 and num_snapshots - 1.")
            self.mlcc = MultiLagCorrelationLoss(embed_dim, mlcc["lags"], self.seed + 1000).to(self.device)
        if self.ctcl_weight > 0:
            self.ctcl = CrossTemporalContrastiveLoss(
                embed_dim, model_config.num_snapshots, model_config.tubelet_size, ctcl["temperature"], ctcl["views"],
                ctcl["random_phase"], ctcl["projection_hidden_dim"], ctcl["projection_dim"], self.seed + 3000,
            ).to(self.device)

    def _build_data(self, model_config):
        data, batch_size = self.config["data"], int(self.config["optimization"]["batch_size"])

        def dataset(split, limit):
            return CSISequenceDataset(pretraining_files(data["root"], split, data["datasets"]), limit,
                                      bool(data["preload_to_memory"]))

        self.train_set = dataset("train", data["max_train_samples_per_dataset"])
        self.validation_set = dataset("val", data["max_validation_samples_per_dataset"])
        if self.train_set.sample_shape != model_config.input_size:
            raise ValueError(f"The data have the shape {self.train_set.sample_shape}, but the model expects "
                             f"(T, S, A) = {model_config.input_size}.")
        if len(self.train_set) < batch_size:
            raise ValueError(f"{len(self.train_set)} training samples are fewer than one batch of {batch_size}.")
        common = dict(batch_size=batch_size, num_workers=int(data["num_workers"]),
                      pin_memory=self.device.type == "cuda")
        self.train_loader = DataLoader(self.train_set, shuffle=True, drop_last=True, **common)
        self.validation_loader = DataLoader(self.validation_set, shuffle=False, **common)

    def _autocast(self):
        if not self.use_amp:
            return contextlib.nullcontext()
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)

    # -- losses ---------------------------------------------------------------

    def _reconstruction(self, csi, generator):
        """Masked pass: ``(mse, nmse, visible tokens, pattern)``."""
        pattern, mask = self.masking.sample(len(csi), generator)
        mask = torch.from_numpy(mask).to(self.device)
        with torch.no_grad():
            target = reconstruction_targets(csi, mask, self.model.encoder.patch_embed, self.standardize)
        with self._autocast():
            prediction, features = self.model(csi, mask, return_features=True)
            mse, nmse = reconstruction_loss(prediction, target)
        return mse, nmse, features, pattern

    def training_losses(self, csi):
        """All loss terms of one batch; ``loss`` is the weighted sum that is optimised."""
        mse, nmse, features, pattern = self._reconstruction(csi, self.pattern_generator)
        losses = {"reconstruction_mse": mse, "reconstruction_nmse": nmse}
        loss = mse
        if self.mlcc is not None:
            losses["mlcc"] = self.mlcc(features, csi)
            loss = loss + self.mlcc_weight * losses["mlcc"]
        if self.ctcl is not None:
            losses["ctcl"], losses["ctcl_top1"] = self.ctcl(self.model.encoder, csi, self._autocast)
            loss = loss + self.ctcl_weight * losses["ctcl"]
        losses["loss"] = loss
        return losses, pattern

    # -- epochs ---------------------------------------------------------------

    def train_epoch(self, epoch):
        options, output = self.config["optimization"], self.config["output"]
        steps, clip = len(self.train_loader), float(options["gradient_clipping"])
        self.model.train()
        totals = {}
        for step, csi in enumerate(self.train_loader):
            rate = learning_rate(epoch * steps + step, steps, options)
            for group in self.optimizer.param_groups:
                group["lr"] = rate
            csi = csi.to(self.device, non_blocking=True)
            losses, pattern = self.training_losses(csi)
            if not torch.isfinite(losses["loss"]):
                raise FloatingPointError(f"Non-finite loss in epoch {epoch + 1}, step {step + 1}.")
            self.optimizer.zero_grad(set_to_none=True)
            losses["loss"].backward()
            if clip > 0:
                losses["gradient_norm"] = torch.nn.utils.clip_grad_norm_(self.parameters, clip)
            self.optimizer.step()
            for name, value in losses.items():
                totals[name] = totals.get(name, 0.0) + value.detach().float()
            if step % int(output["log_every_steps"]) == 0:
                terms = "  ".join(f"{name} {losses[name].item():.4f}"
                                  for name in ("loss", "reconstruction_nmse", "mlcc", "ctcl") if name in losses)
                print(f"epoch {epoch + 1}  step {step + 1}/{steps}  lr {rate:.2e}  {pattern}  {terms}", flush=True)
        return {name: float(value) / steps for name, value in totals.items()}

    @torch.no_grad()
    def validate(self):
        """Reconstruction error on the validation split with a fixed sequence of patterns."""
        self.model.eval()
        generator = np.random.RandomState(0)
        mse_sum, nmse_sum, batches = 0.0, 0.0, 0
        for csi in self.validation_loader:
            mse, nmse, _, _ = self._reconstruction(csi.to(self.device, non_blocking=True), generator)
            mse_sum, nmse_sum, batches = mse_sum + mse.item(), nmse_sum + nmse.item(), batches + 1
        return {"reconstruction_mse": mse_sum / batches, "reconstruction_nmse": nmse_sum / batches}

    def run(self):
        """Train up to the configured number of epochs and return the run directory."""
        epochs, output = int(self.config["optimization"]["epochs"]), self.config["output"]
        print(f"Run directory: {self.run_dir}\nDevice: {self.device}  mixed precision: {self.use_amp}\n"
              f"Samples: {len(self.train_set)} training, {len(self.validation_set)} validation\n"
              f"Parameters: encoder {count_parameters(self.model.encoder):,}, masked autoencoder "
              f"{count_parameters(self.model):,}, with the pretraining heads "
              f"{sum(p.numel() for p in self.parameters):,}")
        for epoch in range(self.start_epoch, epochs):
            start = time.time()
            train = self.train_epoch(epoch)
            validation = self.validate()
            self.history.append({"epoch": epoch + 1, "train": train, "validation": validation,
                                 "seconds": round(time.time() - start, 2)})
            print(f"epoch {epoch + 1}/{epochs}  loss {train['loss']:.4f}  validation NMSE "
                  f"{validation['reconstruction_nmse']:.4f} ({to_db(validation['reconstruction_nmse']):.2f} dB)  "
                  f"{self.history[-1]['seconds']:.1f} s", flush=True)
            if validation["reconstruction_nmse"] < self.best:
                self.best = validation["reconstruction_nmse"]
                self._save_model(self.run_dir / "checkpoint_best.pth", epoch + 1)
            every = int(output["save_every_epochs"])
            if epoch + 1 == epochs or (every > 0 and (epoch + 1) % every == 0):
                self._save_model(self.run_dir / f"checkpoint_epoch{epoch + 1}.pth", epoch + 1)
            self._save_state(epoch + 1)
            (self.run_dir / "history.json").write_text(json.dumps(self.history, indent=2))
        return self.run_dir

    # -- checkpoints ----------------------------------------------------------

    def _save_model(self, path, epochs):
        save_checkpoint({"model": self.model.state_dict(), "model_config": self.model.config.to_dict(),
                         "epochs": epochs, "seed": self.seed}, path)

    def _save_state(self, epochs):
        """Complete training state for resuming."""
        kind, keys, position, has_gauss, cached = self.pattern_generator.get_state()
        state = {
            "model": self.model.state_dict(), "model_config": self.model.config.to_dict(), "epochs": epochs,
            "seed": self.seed, "optimizer": self.optimizer.state_dict(),
            "mlcc": None if self.mlcc is None else self.mlcc.state_dict(),
            "ctcl": None if self.ctcl is None else self.ctcl.state_dict(),
            "ctcl_generator": None if self.ctcl is None else self.ctcl.generator.get_state(),
            "pattern_generator": [kind, torch.from_numpy(keys.astype(np.int64)), position, has_gauss, cached],
            "random_state": get_random_state(), "best": self.best, "history": self.history,
        }
        save_checkpoint(state, self.run_dir / "checkpoint_last.pth")

    def _load_state(self, path):
        state = read_checkpoint(path)
        if "optimizer" not in state:
            raise ValueError(f"{path} has no training state. Resume from checkpoint_last.pth.")
        if state["model_config"] != self.model.config.to_dict():
            raise ValueError("The architecture of the checkpoint differs from the configuration.")
        self.model.load_state_dict(state["model"])
        for objective, name in ((self.mlcc, "mlcc"), (self.ctcl, "ctcl")):
            if (objective is None) != (state[name] is None):
                raise ValueError(f"The checkpoint and the configuration disagree about objectives.{name}.")
            if objective is not None:
                objective.load_state_dict(state[name])
        if self.ctcl is not None:
            self.ctcl.generator.set_state(state["ctcl_generator"])
        self.optimizer.load_state_dict(state["optimizer"])
        kind, keys, position, has_gauss, cached = state["pattern_generator"]
        self.pattern_generator.set_state((kind, keys.numpy().astype(np.uint32), position, has_gauss, cached))
        set_random_state(state["random_state"])
        self.start_epoch, self.best, self.history = state["epochs"], state["best"], state["history"]
        self.run_dir = path.resolve().parent
