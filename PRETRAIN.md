# Pretraining TempoWiMAE-v2

## Data

1. Download the WiFo datasets and convert them as described in [DATASET.md](DATASET.md#pretraining).
2. Set the folder at the top of `main_pretrain.py`, or pass it with `--data_path`:

```python
DATA_PATH = "datasets/pretraining"      # Folder with train/D1.h5, val/D1.h5, ...
OUTPUT_DIR = "outputs/pretraining"      # Every run creates its own sub-folder
```

## Training

The default settings are those of the released model: 200 epochs on all sixteen datasets, batch size 128,
AdamW, learning rate 10⁻³ with 5 warm-up epochs.

```bash
python main_pretrain.py
```

Frequently used options:

```bash
python main_pretrain.py --data_path /path/to/pretraining --output_dir /path/to/outputs
python main_pretrain.py --datasets 4 7 12 16 --epochs 25 --batch_size 64 --lr 5e-4
python main_pretrain.py --device cpu
```

A run folder contains:

| File | Content |
|---|---|
| `config.yaml` | All settings of the run |
| `history.json` | Losses and validation error of every epoch |
| `checkpoint_epoch<N>.pth` | Model every 100 epochs and after the last epoch. The released models are of this type |
| `checkpoint_best.pth` | Model with the lowest validation reconstruction error |
| `checkpoint_last.pth` | Complete training state |

An interrupted run continues with the same random states, so the result equals that of an uninterrupted run:

```bash
python main_pretrain.py --resume outputs/pretraining/<run>/checkpoint_last.pth
```

Use the new model in a downstream task with
`python main_downstream.py --task TASK --checkpoint outputs/pretraining/<run>/checkpoint_epoch200.pth`.

## Matched pretraining of the paper

The comparison with other models uses four datasets and 25 epochs (about 6 minutes on an RTX 6000 Ada GPU):

```bash
python main_pretrain.py --datasets 4 7 12 16 --epochs 25 --set data.max_validation_samples_per_dataset=null
```

## Ablations of the paper

Every ablation changes one option of the matched pretraining. `--set` changes any option of
[configs/pretrain.yaml](configs/pretrain.yaml):

```bash
MATCHED="--datasets 4 7 12 16 --epochs 25 --set data.max_validation_samples_per_dataset=null"
python main_pretrain.py $MATCHED model.attention=joint                  # joint instead of factored attention
python main_pretrain.py $MATCHED model.attention_scope=encoder          # factored attention only in the encoder
python main_pretrain.py $MATCHED model.positional_encoding=flat         # flat positional encoding
python main_pretrain.py $MATCHED model.tokenization=sequential          # consecutive antennas per token
python main_pretrain.py $MATCHED objectives.mlcc.weight=0               # without MLCC
python main_pretrain.py $MATCHED objectives.ctcl.weight=0               # without CTCL
python main_pretrain.py $MATCHED 'masking.patterns={random: {weight: 1.0, ratio: 0.6}}'     # one masking pattern
python main_pretrain.py $MATCHED model.size=tiny                        # larger model
```

The rows of the original TempoWiMAE in the paper were obtained with its own implementation, which is not
part of this repository.

## Options

All options and their supported values are explained in [configs/pretrain.yaml](configs/pretrain.yaml). The
masking patterns and the losses are implemented in sections 1 and 2 of
[tempowimae/pretraining.py](tempowimae/pretraining.py).

| Option | Values | Default |
|---|---|---|
| `model.size` | `nano`, `tiny`, `little`, `small`, `base` | `nano` |
| `model.tokenization` | `geometry_aware`, `sequential` | `geometry_aware` |
| `model.attention` | `factored`, `joint` | `factored` |
| `model.attention_scope` | `both`, `encoder`, `decoder` | `both` |
| `model.positional_encoding` | `factored`, `flat`, `none` (only with a rotary encoding) | `factored` |
| `masking.patterns` | `random`, `tube`, `temporal_frame`, `temporal_tail`, `antenna_tube`, `frequency_tube`, each with weight and ratio | all six, ratio 0.60 |
| `objectives.mlcc.weight` | non-negative, 0 disables the loss | 0.5 |
| `objectives.ctcl.weight` | non-negative, 0 disables the loss | 0.1 |

The reconstruction loss is the mean squared error of token values that were standardised per token (zero
mean, unit variance).

## Short test

Two epochs on 256 samples of one dataset:

```bash
python main_pretrain.py --datasets 4 --epochs 2 --set data.max_train_samples_per_dataset=256 data.max_validation_samples_per_dataset=128 optimization.warmup_epochs=1
```

## Troubleshooting

| Problem | Solution |
|---|---|
| `Pretraining file not found` | Set `DATA_PATH` at the top of `main_pretrain.py` or pass `--data_path`. |
| CUDA out of memory | Reduce `--batch_size`. |
| Not enough main memory | `--set data.preload_to_memory=false` reads from disk, which is slower. |
| Data-loader or shared-memory errors | `--set data.num_workers=0` |
