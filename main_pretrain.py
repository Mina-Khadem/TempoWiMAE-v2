"""
TempoWiMAE-v2
Author: Mina Khadem
Affiliation: Universitat Pompeu Fabra (UPF), Barcelona
Year: 2026

Pretrain TempoWiMAE-v2. The settings are in configs/pretrain.yaml, the instructions in PRETRAIN.md.

    python main_pretrain.py
    python main_pretrain.py --datasets 4 7 12 16 --epochs 25
    python main_pretrain.py --resume outputs/pretraining/<run>/checkpoint_last.pth
"""

import argparse
from pathlib import Path

from tempowimae.pretraining import Pretrainer
from tempowimae.utils import load_config, set_option

# ---------------------------------------------------------------------------
# Paths: edit these lines, or use --data_path and --output_dir
# ---------------------------------------------------------------------------

DATA_PATH = "datasets/pretraining"      # Folder with train/D1.h5, val/D1.h5, ... (see DATASET.md)
OUTPUT_DIR = "outputs/pretraining"      # Every run creates its own sub-folder

# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

# Command-line argument: option in configs/pretrain.yaml
OPTIONS = {
    "datasets": "data.datasets",
    "epochs": "optimization.epochs",
    "batch_size": "optimization.batch_size",
    "lr": "optimization.learning_rate",
    "seed": "seed",
    "device": "device",
}


def parse_arguments():
    parser = argparse.ArgumentParser(description="Pretrain TempoWiMAE-v2.")
    parser.add_argument("--data_path", help=f"folder of the pretraining data (default: {DATA_PATH})")
    parser.add_argument("--output_dir", help=f"parent folder of the run (default: {OUTPUT_DIR})")
    parser.add_argument("--config", help="configuration file (default: configs/pretrain.yaml)")
    parser.add_argument("--resume", help="checkpoint_last.pth of the run to continue, with its stored configuration")
    parser.add_argument("--datasets", type=int, nargs="+", help="WiFo datasets used for pretraining, 1 to 16")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch_size", type=int)
    parser.add_argument("--lr", type=float, help="peak learning rate")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", help="auto, cpu, cuda or cuda:<index>")
    parser.add_argument("--set", nargs="+", action="extend", default=[], metavar="KEY=VALUE",
                        help="any other option of the configuration")
    return parser.parse_args()


def main():
    args = parse_arguments()
    default = Path(args.resume).parent / "config.yaml" if args.resume else "configs/pretrain.yaml"
    config = load_config(args.config or default, args.set)
    for argument, option in OPTIONS.items():
        if getattr(args, argument) is not None:
            set_option(config, option, getattr(args, argument))
    config["data"]["root"] = args.data_path or config["data"].get("root", DATA_PATH)
    config["output"]["directory"] = args.output_dir or config["output"].get("directory", OUTPUT_DIR)
    run_dir = Pretrainer(config, resume=args.resume).run()
    print(f"Finished. Results are stored in {run_dir}")


if __name__ == "__main__":
    main()
