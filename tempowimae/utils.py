"""
TempoWiMAE-v2
Author: Mina Khadem
Affiliation: Universitat Pompeu Fabra (UPF), Barcelona
Year: 2026

Configuration files, checkpoints, random seeds and metrics.
"""

import datetime
import math
import os
import random
import re
from pathlib import Path

import numpy as np
import torch
import yaml


# =============================================================================
# Configuration
# =============================================================================


class _Loader(yaml.SafeLoader):
    """Safe loader that also reads numbers such as ``1e-3`` as floats."""


_Loader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(r"^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$"),
    list("-+0123456789."))


def load_config(path, overrides=()):
    """Load a YAML file and apply ``section.key=value`` overrides of existing keys."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}.")
    return apply_overrides(yaml.load(path.read_text(encoding="utf-8"), Loader=_Loader), overrides)


def apply_overrides(config, overrides):
    """Apply ``section.key=value`` strings to a configuration."""
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Overrides have the form section.key=value, got '{item}'.")
        key, value = item.split("=", 1)
        set_option(config, key, yaml.load(value, Loader=_Loader))
    return config


def set_option(config, dotted_key, value):
    """Change one existing option; a misspelled key raises an error."""
    node, keys = config, dotted_key.split(".")
    for key in keys[:-1]:
        if not isinstance(node.get(key), dict):
            raise KeyError(f"Unknown configuration section '{key}' in '{dotted_key}'.")
        node = node[key]
    if keys[-1] not in node:
        raise KeyError(f"Unknown option '{dotted_key}'. Available: {', '.join(node)}.")
    node[keys[-1]] = value


def load_task_config(path, task, overrides=()):
    """Settings of one downstream task from ``configs/downstream.yaml``.

    The section of the task is completed with the section ``common``. The ``config.yaml`` of an
    earlier run, which contains a single task, can be used as well.
    """
    config = load_config(path)
    if "task" not in config:
        if not isinstance(config.get(task), dict):
            raise ValueError(f"{path} has no section '{task}'.")
        config = {"task": task, **config["common"], **config[task]}
    elif config["task"] != task:
        raise ValueError(f"{path} belongs to the task '{config['task']}', not '{task}'.")
    return apply_overrides(config, overrides)


def save_config(config, path):
    Path(path).write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")


# =============================================================================
# Checkpoints
# =============================================================================


def save_checkpoint(payload, path):
    """Write ``payload`` to a temporary file and move it into place."""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def read_checkpoint(path):
    """Read a checkpoint on the CPU without executing code stored in the file."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}. The released models are listed in README.md.")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"{path} is not a TempoWiMAE-v2 checkpoint.")
    return checkpoint


# =============================================================================
# Seeds, devices and run folders
# =============================================================================


def set_seed(seed, deterministic=False):
    """Seed Python, NumPy and PyTorch. ``deterministic`` also fixes the cuDNN kernels."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def get_random_state():
    """Global generator states of Python, NumPy and PyTorch."""
    name, keys, position, has_gauss, cached = np.random.get_state()
    return {"python": random.getstate(),
            "numpy": [name, torch.from_numpy(keys.astype(np.int64)), position, has_gauss, cached],
            "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def set_random_state(state):
    """Restore the states returned by :func:`get_random_state`."""
    version, internal, gauss = state["python"]
    random.setstate((version, tuple(internal), gauss))
    name, keys, position, has_gauss, cached = state["numpy"]
    np.random.set_state((name, keys.numpy().astype(np.uint32), position, has_gauss, cached))
    torch.set_rng_state(state["torch"])
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def resolve_device(name="auto"):
    """``auto`` selects the first CUDA device when available, otherwise the CPU."""
    if name in (None, "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"Device '{name}' was requested, but CUDA is not available. Use --device cpu.")
    return device


def create_run_directory(root, name):
    """Create ``<root>/<name>_<date>_<time>`` (with a counter if it already exists)."""
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    for counter in range(1000):
        path = Path(root) / (f"{name}_{stamp}" + (f"_{counter}" if counter else ""))
        try:
            path.mkdir(parents=True, exist_ok=False)
            return path
        except FileExistsError:
            continue
    raise RuntimeError(f"Could not create a run directory under {root}.")


# =============================================================================
# Metrics
# =============================================================================

# ---------------------------------------------------------------------------
# CSI reconstruction
# ---------------------------------------------------------------------------


def nmse(prediction, target):
    """Per-sample error energy over target energy, averaged over the batch (linear scale)."""
    dims = tuple(range(1, target.ndim))
    error = (torch.abs(prediction - target) ** 2).sum(dims)
    return (error / (torch.abs(target) ** 2).sum(dims).clamp_min(1e-8)).mean()


def to_db(value):
    """Convert a positive linear value to decibels."""
    return 10.0 * math.log10(value) if value > 0 else float("-inf")


# ---------------------------------------------------------------------------
# Beam prediction
# ---------------------------------------------------------------------------


def top_k_accuracy(scores, labels, k=1):
    """Share of samples whose label is among the ``k`` highest scores."""
    order = np.argsort(-scores, axis=1)[:, :k]
    return float((order == labels[:, None]).any(axis=1).mean())


def macro_f1(predictions, labels):
    """F1 score averaged over the classes that occur in the labels or predictions."""
    classes = np.union1d(labels, predictions)
    size = int(classes.max()) + 1
    correct = np.bincount(labels[labels == predictions], minlength=size)[classes]
    total = (np.bincount(labels, minlength=size) + np.bincount(predictions, minlength=size))[classes]
    return float(np.mean(2.0 * correct / total))


def beam_power_loss_db(scores, beam_power):
    """Mean loss of received power (dB) of the predicted beam relative to the best beam."""
    rows = np.arange(len(scores))
    selected = beam_power[rows, scores.argmax(axis=1)]
    return float(np.mean(10 * np.log10(beam_power.max(axis=1) / np.maximum(selected, 1e-30))))


# ---------------------------------------------------------------------------
# Localization
# ---------------------------------------------------------------------------


def position_error(prediction, target):
    """Mean, median and 90th percentile of the absolute position error in metres."""
    error = np.abs(np.asarray(prediction, dtype=np.float64) - np.asarray(target, dtype=np.float64))
    return {"mean_error_m": float(error.mean()), "median_error_m": float(np.median(error)),
            "p90_error_m": float(np.percentile(error, 90))}
