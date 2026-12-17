"""
TempoWiMAE-v2
Author: Mina Khadem
Affiliation: Universitat Pompeu Fabra (UPF), Barcelona
Year: 2026

Training and evaluation loop shared by the four downstream tasks, which are defined in downstream.py.
"""

import copy
import json
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
from torch.func import functional_call, stack_module_state, vmap

from .model import TempoWiMAE, TempoWiMAEConfig, count_parameters, load_pretrained
from .utils import create_run_directory, resolve_device, save_checkpoint, save_config, set_seed


# =============================================================================
# 1. Encoder modes: frozen, partial, full, scratch
# =============================================================================

ENCODER_MODES = ("frozen", "partial", "full", "scratch")


def configure_encoder(encoder, mode, trainable_layers=()):
    """Select the encoder parameters that are updated.

    Args:
        encoder: TempoWiMAE-v2 encoder.
        mode: ``frozen`` (none), ``partial`` (only ``trainable_layers``), ``full`` (all, starting
            from the pretrained weights) or ``scratch`` (all, starting from random weights).
        trainable_layers: module names for ``partial``, for example ``["blocks.4", "blocks.5",
            "norm"]``. Available: ``patch_embed``, ``blocks.0`` ... ``blocks.5``, ``norm``.

    Returns:
        Names of the trainable encoder parameters.
    """
    if mode not in ENCODER_MODES:
        raise ValueError(f"encoder.mode must be one of {', '.join(ENCODER_MODES)}; got '{mode}'.")
    layers = [str(layer) for layer in (trainable_layers or ())]
    names = [name for name, _ in encoder.named_parameters()]

    def belongs(name, layer):
        return name == layer or name.startswith(layer + ".")

    if mode == "partial":
        unknown = [layer for layer in layers if not any(belongs(name, layer) for name in names)]
        if unknown or not layers:
            raise ValueError(f"encoder.trainable_layers must name encoder layers (patch_embed, blocks.<i>, norm); "
                             f"got {layers or 'an empty list'}.")
    trainable = []
    for name, parameter in encoder.named_parameters():
        parameter.requires_grad = (mode in ("full", "scratch")
                                   or (mode == "partial" and any(belongs(name, layer) for layer in layers)))
        if parameter.requires_grad:
            trainable.append(name)
    return trainable


class DownstreamModel(nn.Module):
    """Encoder and task head. ``forward`` equals ``predict(encode(csi), *other_inputs)``."""

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def encode(self, csi):
        raise NotImplementedError

    def predict(self, features, *other_inputs):
        raise NotImplementedError

    def forward(self, csi, *other_inputs):
        return self.predict(self.encode(csi), *other_inputs)


# =============================================================================
# 2. Training and evaluation loop
# =============================================================================

# ---------------------------------------------------------------------------
# Data and batched evaluation
# ---------------------------------------------------------------------------


@dataclass
class TaskData:
    """Samples of one split: the CSI, further model inputs and the target (``None`` if unlabelled)."""

    csi: torch.Tensor
    target: torch.Tensor = None
    extra: tuple = ()

    @property
    def inputs(self):
        return (self.csi, *self.extra)

    def __len__(self):
        return len(self.csi)

    def subset(self, index):
        index = torch.as_tensor(index, dtype=torch.long)
        return TaskData(self.csi[index], None if self.target is None else self.target[index],
                        tuple(x[index] for x in self.extra))


@torch.no_grad()
def apply_in_batches(function, inputs, batch_size, device):
    """Apply ``function`` to consecutive batches and return the result on the CPU."""
    outputs = []
    for i in range(0, len(inputs[0]), batch_size):
        outputs.append(function(*(x[i:i + batch_size].to(device) for x in inputs)).float().cpu())
    return torch.cat(outputs)


# ---------------------------------------------------------------------------
# Training loops
# ---------------------------------------------------------------------------


def fit(model, forward, train_inputs, train_target, validation, options, loss_fn, score_fn, device, generator=None):
    """Train the parameters of ``model`` that require gradients.

    Args:
        forward: callable that maps a batch of ``train_inputs`` to the prediction.
        validation: ``(inputs, target)`` or ``None``. With validation data the state with the best
            score is restored at the end; otherwise the state of the last epoch is kept.
        options: mapping with ``epochs``, ``batch_size``, ``optimizer``, ``learning_rate``,
            ``encoder_learning_rate``, ``weight_decay`` and ``early_stopping_patience``.
        score_fn: validation score, lower is better.
        generator: ``torch.Generator`` of the batch order; ``None`` keeps the stored order.

    Returns:
        ``(history, best_epoch)``; epochs are counted from 1.
    """
    rate = float(options["learning_rate"])
    encoder_rate = options.get("encoder_learning_rate")
    trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
    encoder = [p for name, p in trainable.items() if name.startswith("encoder.")]
    head = [p for name, p in trainable.items() if not name.startswith("encoder.")]
    groups = [{"params": encoder + head}]
    if encoder and encoder_rate is not None:
        groups = [{"params": encoder, "lr": float(encoder_rate)}, {"params": head}]
    optimizers = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}
    if options["optimizer"] not in optimizers:
        raise ValueError(f"training.optimizer must be adam or adamw; got '{options['optimizer']}'.")
    optimizer = optimizers[options["optimizer"]](groups, lr=rate, weight_decay=float(options["weight_decay"]))

    batch_size, patience = int(options["batch_size"]), options.get("early_stopping_patience")
    history, best_score, best_epoch, best_state = [], float("inf"), 0, None
    for epoch in range(1, int(options["epochs"]) + 1):
        model.train()
        order = torch.arange(len(train_target)) if generator is None else torch.randperm(len(train_target),
                                                                                         generator=generator)
        total = 0.0
        for i in range(0, len(order), batch_size):
            index = order[i:i + batch_size]
            loss = loss_fn(forward(*(x[index].to(device) for x in train_inputs)), train_target[index].to(device))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss in epoch {epoch}.")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(index)
        record = {"epoch": epoch, "training_loss": total / len(order)}
        if validation is not None:
            model.eval()
            inputs, target = validation
            record["validation_score"] = float(score_fn(apply_in_batches(forward, inputs, batch_size, device), target))
            if record["validation_score"] < best_score:
                best_score, best_epoch = record["validation_score"], epoch
                best_state = {name: p.detach().clone() for name, p in trainable.items()}
        history.append(record)
        if validation is not None and patience is not None and epoch - best_epoch >= int(patience):
            break
    if best_state is None:
        best_epoch = len(history)
    else:
        with torch.no_grad():
            for name, p in trainable.items():
                p.copy_(best_state[name])
    model.eval()
    return history, best_epoch


def fit_heads_jointly(heads, train_inputs, train_target, options, loss_fn, generators, device):
    """Train heads of identical architecture side by side for a fixed number of epochs.

    Every head has its own samples ``[M, N, ...]``, weights, batch order and Adam state, so the
    result corresponds to separate training runs; only the computation is vectorised.
    """
    parameters, buffers = stack_module_state(heads)
    template = copy.deepcopy(heads[0]).to("meta")
    forward = vmap(lambda p, b, inputs: functional_call(template, (p, b), inputs))
    optimizer = torch.optim.Adam(list(parameters.values()), lr=float(options["learning_rate"]),
                                 weight_decay=float(options["weight_decay"]))
    train_inputs, train_target = [x.to(device) for x in train_inputs], train_target.to(device)
    members = torch.arange(len(heads), device=device)[:, None]
    epochs, batch_size, history = int(options["epochs"]), int(options["batch_size"]), []
    for epoch in range(1, epochs + 1):
        order = torch.stack([torch.randperm(train_target.shape[1], generator=g) for g in generators]).to(device)
        total, batches = 0.0, 0
        for i in range(0, order.shape[1], batch_size):
            index = order[:, i:i + batch_size]
            prediction = forward(parameters, buffers, tuple(x[members, index] for x in train_inputs))
            loss = loss_fn(prediction, train_target[members, index])
            optimizer.zero_grad(set_to_none=True)
            loss.sum().backward()
            optimizer.step()
            total, batches = total + loss.detach(), batches + 1
        if epoch % 100 == 0 or epoch == epochs:
            if not torch.isfinite(total).all():
                raise FloatingPointError(f"Non-finite loss in epoch {epoch}.")
            history.append({"epoch": epoch, "training_loss": (total / batches).tolist()})
    for m, head in enumerate(heads):
        head.load_state_dict({name: value[m].detach() for name, value in {**parameters, **buffers}.items()})
    return history


# ---------------------------------------------------------------------------
# Base class of the tasks
# ---------------------------------------------------------------------------


class DownstreamTask:
    """Common part of the downstream tasks.

    A task defines how its data are read (:meth:`load`), its model (:meth:`build_head`), its
    loss and its metrics. This class selects the trainable parameters, trains one model per seed
    and stores the results.

    Args:
        config: resolved configuration, see :func:`load_task_config`.
        encoder_config: architecture of the encoder in a stored downstream checkpoint; ``None``
            builds the encoder from ``config["encoder"]``.
    """

    task = None
    seed_before_head = False    # True: the head initialisation does not depend on the encoder
    evaluation_batch_size = 64
    evaluation_splits = ("val", "test")
    input_keys = ()             # Arrays of an inference file

    def __init__(self, config, encoder_config=None):
        self.config, self.encoder_config = config, encoder_config
        self.device = resolve_device(config["device"])
        self.mode = config["encoder"]["mode"]
        self.options = dict(config["training"])
        if self.mode != "frozen":
            self.options.update({k: v for k, v in (config.get("fine_tuning") or {}).items()})

    # -- defined by the tasks -------------------------------------------------

    def load(self, split):
        """Samples of ``train``, ``val`` or ``test`` as :class:`TaskData`."""
        raise NotImplementedError

    def load_splits(self):
        self.splits = {split: self.load(split) for split in ("train", "val", "test")}

    def evaluation_data(self, split, member):
        """Samples of ``split`` on which a trained model is evaluated."""
        return self.splits[split]

    def geometry(self):
        """Encoder input geometry of the task (options of :class:`TempoWiMAEConfig`)."""
        raise NotImplementedError

    def build_head(self, encoder):
        """Task model around ``encoder``."""
        raise NotImplementedError

    def loss(self, prediction, target):
        raise NotImplementedError

    def score(self, prediction, target):
        """Validation score for model selection, lower is better."""
        raise NotImplementedError

    def metrics(self, prediction, data):
        """Dictionary of evaluation metrics."""
        raise NotImplementedError

    def prepare(self, model, train):
        """Fit fixed, non-trainable parts of the model on the training split."""

    def training_split(self, train, seed):
        """Training samples of one seed (order and label budget)."""
        return train

    def batch_order(self, seed):
        """Generator of the batch order, or ``None`` for the stored order."""
        return torch.Generator().manual_seed(seed)

    # -- models ---------------------------------------------------------------

    def build_model(self, seed=0):
        """Encoder and head with the trainable parameters of the configured mode."""
        options = self.config["encoder"]
        set_seed(seed, deterministic=True)
        if self.encoder_config is not None:
            encoder = TempoWiMAE(TempoWiMAEConfig.from_dict(self.encoder_config)).encoder
        elif self.mode == "scratch":
            encoder = TempoWiMAE(TempoWiMAEConfig(size=options["size"], **self.geometry())).encoder
        else:
            encoder = load_pretrained(options["checkpoint"], **self.geometry()).encoder
        configure_encoder(encoder, self.mode, options["trainable_layers"])
        if self.seed_before_head:
            set_seed(seed, deterministic=True)
        return self.build_head(encoder)

    def restore(self, checkpoint, member=0):
        """Trained model number ``member`` of a downstream checkpoint."""
        model = self.build_model()
        state = dict(checkpoint["members"][member]["state"])
        if checkpoint["encoder"] is not None:
            state.update({f"encoder.{name}": value for name, value in checkpoint["encoder"].items()})
        model.load_state_dict(state, strict=True)
        return model.to(self.device).eval()

    def predict(self, model, data):
        return apply_in_batches(model, data.inputs, self.evaluation_batch_size, self.device)

    def features(self, function, csi):
        """Encoder features of all samples, computed without gradients."""
        return apply_in_batches(function, (csi,), self.evaluation_batch_size, self.device)

    # -- training -------------------------------------------------------------

    def train_members(self):
        """Train one model per seed. Yields ``(member, model)`` with the trained model."""
        for seed in self.options["seeds"]:
            seed = int(seed)
            model = self.build_model(seed).to(self.device)
            train = self.training_split(self.splits["train"], seed)
            history, best_epoch = self.train_model(model, train, self.splits["val"], self.batch_order(seed))
            yield {"seed": seed, "best_epoch": best_epoch, "history": history}, model

    def train_model(self, model, train, validation, generator):
        """Train ``model``; the features of a frozen encoder are computed only once."""
        self.prepare(model, train)
        device, forward, train_inputs = self.device, model, train.inputs
        validation_inputs = None if validation is None else validation.inputs
        if self.mode == "frozen":
            def cached(data):
                return (self.features(model.encode, data.csi), *data.extra)

            forward, train_inputs = model.predict, cached(train)
            validation_inputs = None if validation is None else cached(validation)
            device = resolve_device(self.options["head_device"])
            model.to(device)
        threads = torch.get_num_threads()
        if device.type == "cpu" and self.mode == "frozen":
            torch.set_num_threads(1)
        result = fit(model, forward, train_inputs, train.target,
                     None if validation is None else (validation_inputs, validation.target), self.options, self.loss,
                     self.score, device, generator)
        torch.set_num_threads(threads)
        model.to(self.device)
        return result

    def run(self):
        """Train, evaluate and store all models. Returns the run directory."""
        output = self.config["output"]
        self.load_splits()
        run_dir = create_run_directory(output["directory"], self.mode)
        save_config(self.config, run_dir / "config.yaml")
        print(f"Run directory: {run_dir}\nTask: {self.task}  encoder mode: {self.mode}  device: {self.device}\n"
              "Training options: " + ", ".join(f"{k}={v}" for k, v in self.options.items()), flush=True)
        members, encoder, start = [], None, time.time()
        for member, model in self.train_members():
            if not members:
                print(f"Parameters: encoder {count_parameters(model.encoder):,}, trainable "
                      f"{count_parameters(model, trainable_only=True):,}", flush=True)
            state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            if self.mode == "frozen":
                encoder = {name[len("encoder."):]: value for name, value in state.items()
                           if name.startswith("encoder.")}
                state = {name: value for name, value in state.items() if not name.startswith("encoder.")}
            member["metrics"] = self.evaluate_member(model, member)
            member["state"] = state
            encoder_config = model.encoder.config.to_dict()
            members.append(member)
            label = "  ".join(f"{k} {member[k]}" for k in ("seed", "fold") if k in member)
            print(f"{label}  best epoch {member['best_epoch']}  " + "  ".join(
                f"{split}: {self.describe(values)}" for split, values in member["metrics"].items()), flush=True)
        save_checkpoint({"task": self.task, "config": self.config, "encoder_config": encoder_config,
                         "encoder": encoder, "members": members}, run_dir / "model.pth")
        results = {"task": self.task, "encoder_mode": self.mode, "seconds": round(time.time() - start, 1),
                   "summary": self.summarize(members),
                   "members": [{k: v for k, v in m.items() if k != "state"} for m in members]}
        (run_dir / "results.json").write_text(json.dumps(results, indent=2))
        print("Summary: " + json.dumps(results["summary"], indent=2))
        return Path(run_dir)

    # -- evaluation -----------------------------------------------------------

    def evaluate_member(self, model, member, splits=None):
        """Metrics of one trained model on ``splits`` (default: all evaluation splits)."""
        results = {}
        for split in splits or self.evaluation_splits:
            data = self.evaluation_data(split, member)
            results[split] = self.metrics(self.predict(model, data), data)
        return results

    def describe(self, metrics):
        return "  ".join(f"{name} {value:.4f}" for name, value in metrics.items() if isinstance(value, float))

    def summarize(self, members):
        """Mean and sample standard deviation over the trained models."""
        summary = {}
        for split in members[0]["metrics"]:
            summary[split] = {}
            for name, value in members[0]["metrics"][split].items():
                if isinstance(value, float):
                    values = torch.tensor([m["metrics"][split][name] for m in members], dtype=torch.float64)
                    summary[split][name] = {"mean": values.mean().item(),
                                            "std": values.std().item() if len(values) > 1 else 0.0}
        return summary
