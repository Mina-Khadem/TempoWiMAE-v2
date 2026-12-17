"""
TempoWiMAE-v2
Author: Mina Khadem
Affiliation: Universitat Pompeu Fabra (UPF), Barcelona
Year: 2026

Apply a trained model to your own CSI.

    python inference.py --model checkpoints/tempowimae_v2_nano.pth --input my_csi.npz              # embeddings
    python inference.py --model outputs/channel_prediction/<run>/model.pth --input my_csi.npz --normalize

The model file selects the output: a pretrained model returns embeddings, a downstream model the
prediction of its task. Arrays of the input file (N samples, K observed snapshots, S subcarriers,
A antennas; CSI is complex):

    embeddings          csi         [N, T, S, A], optional array_shape (rows, columns) of a planar array
    channel_estimation  pilots      [N, 4, S / pilot_spacing, A]
    channel_prediction  csi         [N, K, S, A]
    beam_prediction     csi_3p5ghz  [N, K, S, A]
    localization        csi         [N, S, A], image_features [N, 1000]
"""

import argparse
from pathlib import Path

import numpy as np

from tempowimae import load_pretrained
from tempowimae.downstream import array_shape, infer, read_archive, to_channels, unit_rms
from tempowimae.engine import apply_in_batches
from tempowimae.utils import read_checkpoint, resolve_device

# ---------------------------------------------------------------------------
# Paths: edit these lines, or use --model, --input and --output
# ---------------------------------------------------------------------------

MODEL_PATH = "checkpoints/tempowimae_v2_nano.pth"       # Pretrained model, or the model.pth of a downstream run
INPUT_PATH = "my_csi.npz"
OUTPUT_PATH = "outputs/inference.npz"

# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------


def extract_embeddings(model_path, input_file, output_file, pooling="mean", device=None):
    """Encoder representations of CSI sequences, scaled to unit RMS per sample."""
    arrays = read_archive(input_file, ["csi"])
    csi, _ = unit_rms(arrays["csi"])
    device = resolve_device(device)
    model = load_pretrained(model_path, num_snapshots=csi.shape[1], num_subcarriers=csi.shape[2],
                            num_antennas=csi.shape[3], array_shape=array_shape(arrays)).to(device)
    embeddings = apply_in_batches(lambda x: model.embed(x, pooling=pooling), (to_channels(csi),), 64, device).numpy()
    Path(output_file).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_file, embeddings=embeddings)
    return {"embeddings": embeddings}


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def parse_arguments():
    parser = argparse.ArgumentParser(description="Apply a trained TempoWiMAE-v2 model to your own CSI.")
    parser.add_argument("--model", default=MODEL_PATH, help="pretrained model, or model.pth of a downstream run")
    parser.add_argument("--input", default=INPUT_PATH, help="input .npz file")
    parser.add_argument("--output", default=OUTPUT_PATH, help="output .npz file")
    parser.add_argument("--normalize", action="store_true",
                        help="downstream models: scale every sample to unit RMS and scale predicted CSI back")
    parser.add_argument("--member", type=int, default=0, help="downstream models: index of the seed in the file")
    parser.add_argument("--pooling", default="mean", choices=("mean", "none"),
                        help="embeddings: one vector per sample (mean) or all tokens (none)")
    parser.add_argument("--device", help="auto, cpu, cuda or cuda:<index>")
    return parser.parse_args()


def main():
    args = parse_arguments()
    if "members" in read_checkpoint(args.model):
        outputs = infer(args.model, args.input, args.output, args.member, args.normalize, args.device)
    else:
        outputs = extract_embeddings(args.model, args.input, args.output, args.pooling, args.device)
    for name, array in outputs.items():
        print(f"{name}: shape {array.shape}, type {array.dtype}")
    print(f"Results are stored in {args.output}")


if __name__ == "__main__":
    main()
