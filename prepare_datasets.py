"""
TempoWiMAE-v2
Author: Mina Khadem
Affiliation: Universitat Pompeu Fabra (UPF), Barcelona
Year: 2026

Convert raw data to the files read by main_pretrain.py and main_downstream.py. See DATASET.md.

    python prepare_datasets.py pretraining  --input <folder with D1, D2, ...>
    python prepare_datasets.py channel      --input my_csi.npy --scenario my_scenario --array_shape 4 8
    python prepare_datasets.py beam         --input my_pairs.npz --scenario my_scenario
    python prepare_datasets.py localization --input <folder with X_train.mat, imgs_train.mat, ...>
"""

import argparse
import os
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def unit_rms(csi):
    """Scale every complex sample to unit root mean square."""
    rms = np.sqrt((np.abs(csi) ** 2).mean(axis=tuple(range(1, csi.ndim)), keepdims=True))
    return (csi / np.maximum(rms, 1e-12)).astype(np.complex64)


def save(folder, split, name, **arrays):
    path = Path(folder) / split / f"{name}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)
    print(f"{path}: {len(next(iter(arrays.values())))} samples")


# ---------------------------------------------------------------------------
# Pretraining: WiFo datasets resampled to one common size
# ---------------------------------------------------------------------------


def resample(csi, size, device):
    """Trilinear resampling of complex ``[S, A, T, N]`` to ``[N, T, S, A]`` with ``size = (T, S, A)``."""
    x = torch.from_numpy(np.stack([csi.real, csi.imag]).astype(np.float32)).to(device)
    x = x.permute(4, 0, 1, 2, 3).contiguous()
    x = F.interpolate(x, size=(size[1], size[2], size[0]), mode="trilinear", align_corners=False)
    x = x.permute(0, 1, 4, 2, 3).cpu().numpy()
    return (x[:, 0] + 1j * x[:, 1]).astype(np.complex64)


def convert(source, target, size, max_samples, device, chunk=400):
    """Convert one MATLAB file. The output appears only after it has been written completely."""
    temporary = target.with_suffix(".tmp")
    with h5py.File(source, "r") as handle, h5py.File(temporary, "w") as output:
        data = handle[next(key for key in handle if not key.startswith("#"))]
        shape = data.shape[:3]
        count = data.shape[-1] if max_samples is None else min(data.shape[-1], max_samples)
        csi = output.create_dataset("csi", shape=(count, *size), dtype=np.complex64, chunks=(1, *size))
        for start in range(0, count, chunk):
            stop = min(start + chunk, count)
            block = data[..., start:stop]
            if block.dtype.fields:
                block = block["real"].astype(np.float32) + 1j * block["imag"].astype(np.float32)
            csi[start:stop] = resample(block, size, device)
    os.replace(temporary, target)
    print(f"{target}: {count} samples, resampled from (S, A, T) = {shape}", flush=True)


def prepare_pretraining(args):
    """``D<i>/X_train.mat`` and ``X_val.mat`` (MATLAB v7.3) to ``train/D<i>.h5`` and ``val/D<i>.h5``.

    The output array ``csi`` is complex with the shape [N, 16, 32, 32] (samples, snapshots,
    subcarriers, antennas). Existing files are kept.
    """
    for split in ("train", "val"):
        folder = Path(args.output_dir) / split
        folder.mkdir(parents=True, exist_ok=True)
        for i in args.datasets:
            target = folder / f"D{i}.h5"
            if target.exists():
                print(f"{target}: exists, skipped")
                continue
            source = Path(args.input) / f"D{i}" / f"X_{split}.mat"
            convert(source, target, tuple(args.size), args.max_samples, args.device)


# ---------------------------------------------------------------------------
# Channel estimation and channel prediction: CSI sequences
# ---------------------------------------------------------------------------


def prepare_channel(args):
    """Complex CSI ``[N, T, S, A]`` to the files of both tasks.

    Consecutive samples belong to the splits in the order train, val, test. Keep the samples of
    neighbouring users in one split when they are correlated.
    """
    data = np.load(args.input, mmap_mode="r")
    data = data["csi"] if hasattr(data, "files") else data
    csi = np.asarray(data[:sum(args.splits), ::args.stride]).astype(np.complex64)
    snapshots = {"channel_estimation": args.estimation_snapshots, "channel_prediction": args.prediction_snapshots}
    if len(csi) < sum(args.splits) or csi.shape[1] < max(snapshots.values()):
        raise ValueError(f"{sum(args.splits)} samples and {max(snapshots.values())} snapshots are needed, "
                         f"got {csi.shape}.")
    geometry = {} if args.array_shape is None else {"array_shape": np.asarray(args.array_shape)}
    for task, count in snapshots.items():
        # Each task is normalised over its own snapshots.
        samples = np.split(unit_rms(csi[:, :count]), np.cumsum(args.splits)[:-1])
        for split, part in zip(("train", "val", "test"), samples):
            save(Path(args.output_dir) / task, split, args.scenario, csi=part, **geometry)


# ---------------------------------------------------------------------------
# Beam prediction: paired 3.5-GHz and 28-GHz channels
# ---------------------------------------------------------------------------


def prepare_beam(args):
    """Trajectories with ``T`` snapshots to observed 3.5-GHz CSI and the 28-GHz channel of the next snapshot.

    Arrays of the input file: ``csi_3p5ghz`` [N, T, S, A], ``channel_28ghz`` [N, T, A] and ``split``
    [N] with the values train, val and test.
    """
    raw = np.load(args.input)
    target = args.first_snapshot + args.observed_snapshots
    observed = unit_rms(raw["csi_3p5ghz"][:, args.first_snapshot:target])
    for split in ("train", "val", "test"):
        index = np.flatnonzero(raw["split"] == split)
        save(args.output_dir, split, args.scenario, csi_3p5ghz=observed[index],
             channel_28ghz=raw["channel_28ghz"][index, target], array_shape=np.asarray(args.array_shape),
             trajectory=index)


# ---------------------------------------------------------------------------
# Localization: CSI, images and positions
# ---------------------------------------------------------------------------


def read_mat(path):
    """Read the only variable of a MATLAB v7.3 file; complex values become a complex array."""
    with h5py.File(path, "r") as handle:
        data = handle[next(key for key in handle if not key.startswith("#"))][()]
    return data["real"] + 1j * data["imag"] if data.dtype.fields else data


@torch.no_grad()
def resnet18_features(images, device, batch_size=50):
    """1000-dimensional ResNet-18 outputs of uint8 images ``[N, C, H, W]``."""
    from torchvision.models import resnet18

    network = resnet18(weights="IMAGENET1K_V1").to(device).eval()
    images = torch.from_numpy(images.astype(np.float32))
    images = F.interpolate(images, size=(224, 224), mode="bilinear", align_corners=False) / 255.0
    return torch.cat([network(images[i:i + batch_size].to(device)).cpu()
                      for i in range(0, len(images), batch_size)]).numpy()


def prepare_localization(args):
    """``X_<split>.mat``, ``imgs_<split>.mat`` and ``location_<split>.mat`` to one file per split.

    The images pass through an ImageNet ResNet-18 of torchvision, which downloads the weights.
    """
    for split in ("train", "val", "test"):
        csi = np.transpose(read_mat(Path(args.input) / f"X_{split}.mat"), (2, 1, 0)).astype(np.complex64)
        images = np.transpose(read_mat(Path(args.input) / f"imgs_{split}.mat"), (3, 0, 1, 2))
        arrays = {"csi": unit_rms(csi), "image_features": resnet18_features(images, args.device)}
        location = Path(args.input) / f"location_{split}.mat"
        if location.exists():           # The positions of the test split were not released
            arrays["position"] = np.transpose(read_mat(location)).reshape(len(csi), -1)[:, 1].astype(np.float32)
        save(args.output_dir, split, "wifo_vwl", **arrays)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def parse_arguments():
    parser = argparse.ArgumentParser(description="Prepare the datasets of TempoWiMAE-v2.")
    commands = parser.add_subparsers(dest="data", required=True)

    def command(name, function, output_dir, text):
        p = commands.add_parser(name, help=text, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
        p.set_defaults(function=function)
        p.add_argument("--input", required=True, help="raw file or folder")
        p.add_argument("--output_dir", default=output_dir, help="output folder")
        return p

    array_help = "rows and columns of a planar array with antenna index rows * column + row"
    p = command("pretraining", prepare_pretraining, "datasets/pretraining", "WiFo pretraining datasets")
    p.add_argument("--datasets", type=int, nargs="+", default=list(range(1, 17)), help="WiFo datasets to convert")
    p.add_argument("--size", type=int, nargs=3, default=(16, 32, 32), metavar=("SNAPSHOTS", "SUBCARRIERS", "ANTENNAS"),
                   help="common CSI size")
    p.add_argument("--max_samples", type=int, help="first samples of every file")
    p.add_argument("--device", default=DEVICE, help="device of the resampling")

    p = command("channel", prepare_channel, "datasets", "files of channel estimation and channel prediction")
    p.add_argument("--scenario", required=True, help="name of the output files")
    p.add_argument("--array_shape", type=int, nargs=2, metavar=("ROWS", "COLUMNS"), help=array_help)
    p.add_argument("--stride", type=int, default=1, help="use every stride-th snapshot")
    p.add_argument("--estimation_snapshots", type=int, default=4, help="snapshots per channel-estimation sample")
    p.add_argument("--prediction_snapshots", type=int, default=16, help="snapshots per channel-prediction sequence")
    p.add_argument("--splits", type=int, nargs=3, default=(800, 100, 100), metavar=("TRAIN", "VAL", "TEST"),
                   help="samples per split")

    p = command("beam", prepare_beam, "datasets/beam_prediction", "files of beam prediction")
    p.add_argument("--scenario", required=True, help="name of the output files")
    p.add_argument("--array_shape", type=int, nargs=2, default=(4, 8), metavar=("ROWS", "COLUMNS"), help=array_help)
    p.add_argument("--first_snapshot", type=int, default=4, help="index of the first observed snapshot")
    p.add_argument("--observed_snapshots", type=int, default=12, help="the label belongs to the next snapshot")

    p = command("localization", prepare_localization, "datasets/localization",
                "files of localization (needs torchvision)")
    p.add_argument("--device", default=DEVICE, help="device of the image network")
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_arguments()
    arguments.function(arguments)
