"""
TempoWiMAE-v2
Author: Mina Khadem
Affiliation: Universitat Pompeu Fabra (UPF), Barcelona
Year: 2026

Train and evaluate a downstream task. The settings are in configs/downstream.yaml, the instructions in
DOWNSTREAM.md.

    python main_downstream.py --task channel_estimation
    python main_downstream.py --task channel_prediction --observed_snapshots 11 --prediction_horizon 1
    python main_downstream.py --task beam_prediction --scenario 60kmh_20ms --num_beams 64
    python main_downstream.py --task localization --encoder_mode full
    python main_downstream.py --eval outputs/channel_estimation/<run>/model.pth
"""

import argparse
import json
from pathlib import Path

from tempowimae.downstream import TASKS, create_task, evaluate
from tempowimae.engine import ENCODER_MODES
from tempowimae.utils import load_task_config, set_option

# ---------------------------------------------------------------------------
# Paths: edit these lines, or use --data_path, --checkpoint and --output_dir
# ---------------------------------------------------------------------------

DATA_PATHS = {                          # Folders with train/, val/ and test/ (see DATASET.md)
    "channel_estimation": "datasets/channel_estimation",
    "channel_prediction": "datasets/channel_prediction",
    "beam_prediction": "datasets/beam_prediction",
    "localization": "datasets/localization",
}
CHECKPOINT = "checkpoints/tempowimae_v2_nano.pth"       # Pretrained model
OUTPUT_DIR = "outputs"                  # Every run creates <OUTPUT_DIR>/<task>/<run>/

# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

# Command-line argument: option in configs/downstream.yaml
OPTIONS = {
    "encoder_mode": "encoder.mode",
    "trainable_layers": "encoder.trainable_layers",
    "scenario": "data.scenario",
    "observed_snapshots": "data.observed_snapshots",
    "prediction_horizon": "data.prediction_horizon",
    "num_train_samples": "data.num_train_samples",
    "num_beams": "head.num_beams",
    "seeds": "training.seeds",
    "epochs": "training.epochs",
    "batch_size": "training.batch_size",
    "lr": "training.learning_rate",
    "encoder_lr": "training.encoder_learning_rate",
    "device": "device",
}


def parse_arguments():
    parser = argparse.ArgumentParser(description="Train and evaluate a downstream task of TempoWiMAE-v2.")
    parser.add_argument("--task", choices=list(TASKS), help="required for training")
    parser.add_argument("--eval", metavar="MODEL", help="evaluate the model.pth of an earlier run without training")
    parser.add_argument("--split", default="test", choices=("val", "test"),
                        help="split for --eval (localization always uses its evaluation folds)")

    paths = parser.add_argument_group("paths")
    paths.add_argument("--data_path", help="data folder of the task (default: DATA_PATHS in this file)")
    paths.add_argument("--checkpoint", help=f"pretrained model (default: {CHECKPOINT})")
    paths.add_argument("--output_dir", help="parent folder of the run (default: outputs/<task>)")
    paths.add_argument("--config", default="configs/downstream.yaml")

    encoder = parser.add_argument_group("encoder")
    encoder.add_argument("--encoder_mode", choices=ENCODER_MODES,
                         help="frozen encoder (default), partial or full fine-tuning, or training from scratch")
    encoder.add_argument("--trainable_layers", nargs="+", metavar="LAYER",
                         help="layers updated in partial mode, e.g. blocks.4 blocks.5 norm")

    task = parser.add_argument_group("task")
    task.add_argument("--scenario", help="channel estimation, channel prediction, beam prediction")
    task.add_argument("--observed_snapshots", type=int, help="channel prediction, beam prediction")
    task.add_argument("--prediction_horizon", type=int, help="channel prediction")
    task.add_argument("--num_train_samples", type=int, help="channel estimation, channel prediction")
    task.add_argument("--num_beams", type=int, help="beam prediction")

    training = parser.add_argument_group("training")
    training.add_argument("--seeds", type=int, nargs="+", help="one model is trained per seed")
    training.add_argument("--epochs", type=int)
    training.add_argument("--batch_size", type=int)
    training.add_argument("--lr", type=float, help="learning rate of the head")
    training.add_argument("--encoder_lr", type=float, help="learning rate of the trainable encoder layers")
    training.add_argument("--device", help="auto, cpu, cuda or cuda:<index>")
    training.add_argument("--set", nargs="+", action="extend", default=[], metavar="KEY=VALUE",
                          help="any other option of the configuration")
    args = parser.parse_args()
    if not args.task and not args.eval:
        parser.error("choose a task with --task, or a trained model with --eval")
    return args


def build_config(args):
    """Settings of the selected task with the changes of the command line."""
    config = load_task_config(args.config, args.task, args.set)
    for argument, option in OPTIONS.items():
        value = getattr(args, argument)
        if value is not None:
            section, _, key = option.rpartition(".")
            if section and key not in config[section]:
                raise SystemExit(f"--{argument} is not an option of the task {args.task}.")
            set_option(config, option, value)
            if section == "training" and key in config["fine_tuning"]:
                config["fine_tuning"][key] = value
    config["data"]["root"] = args.data_path or config["data"].get("root", DATA_PATHS[args.task])
    config["encoder"]["checkpoint"] = args.checkpoint or config["encoder"].get("checkpoint", CHECKPOINT)
    config.setdefault("output", {"directory": str(Path(OUTPUT_DIR) / args.task)})
    if args.output_dir:
        config["output"]["directory"] = args.output_dir
    return config


def main():
    args = parse_arguments()
    if args.eval:
        output = Path(args.eval).parent / f"evaluation_{args.split}.json"
        results = evaluate(args.eval, args.split, args.data_path, args.device, output)
        print(json.dumps({key: results[key] for key in ("task", "split", "summary")}, indent=2))
        print(f"Results of all models are stored in {output}")
    else:
        run_dir = create_task(build_config(args)).run()
        print(f"Finished. Results are stored in {run_dir}")


if __name__ == "__main__":
    main()
