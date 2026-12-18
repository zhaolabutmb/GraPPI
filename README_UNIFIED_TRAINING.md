# Unified Training Pipeline

This document describes the `train_unified.py` entry point, the YAML configuration system, and each downstream training task.

## Overview

`train_unified.py` is the single entry point for all training in EntroPPI. It loads a YAML config, sets the seed and device, then dispatches to one or more task modules in sequence:

```
train_unified.py  →  YAML config
                      ↓
              ┌───────────────────────────────────────────────────┐
              │  training_task list selects which phases to run:  │
              │                                                   │
              │  ssl         → SSL_train_module.py                │
              │  dg_reg      → finetune_dG_module.py              │
              │  mutation    → finetune_ddG_module.py             │
              │  disc_binder → finetune_disc_binder_module.py     │
              │  baseline    → baseline_test_modules.py           │
              └───────────────────────────────────────────────────┘
```

All downstream tasks (dg_reg, mutation, disc_binder) follow a **precomputed-embedding** paradigm:

1. Load pretrained SSL encoder (frozen, eval mode)
2. Forward-pass every graph through the encoder to get node-level embeddings
3. Optionally concatenate ESM features or use JK-Net aggregation
4. Store enriched embeddings in `graph.x`; delete the encoder from memory
5. Train a lightweight **Pool + Head** model on the precomputed embeddings

## Files

| File | Purpose |
|------|---------|
| `train_unified.py` | Entry point — config loader and task dispatcher |
| `SSL_train_module.py` | SSL masked edge prediction training loop |
| `finetune_dG_module.py` | Binding affinity regression with 5-fold CV + held-out test |
| `finetune_ddG_module.py` | Mutant binding affinity regression (paired mut/wt graphs) |
| `finetune_disc_binder_module.py` | Binary binder classification |
| `baseline_test_modules.py` | Baseline NN (MLP) and sklearn ML models |
| `model_configs/config_full_pipeline.yaml` | Full pipeline config template |
| `model_configs/config_ssl.yaml` | SSL-only config |
| `run_multiple_ssl.sh` | Batch SSL training across architecture grid |
| `run_multiple_finetune.sh` | Batch finetune across pretrained checkpoints |

## Quick Start

### Run SSL pre-training only

```bash
python train_unified.py -config model_configs/config_ssl.yaml
```

### Run downstream fine-tuning only

Set `pretrained_path` in the task section of your config to an existing SSL checkpoint, then run:

```bash
python train_unified.py -config model_configs/config_full_pipeline.yaml
```

### Run full pipeline (SSL → downstream)

Include both `ssl` and the desired downstream tasks in `training_task`:

```yaml
training_task:
  - ssl
  - dg_reg
  - mutation
  - disc_binder
```

The SSL checkpoint path is passed automatically to each downstream task.

## Required graph preprocessing before training

Training reads precomputed graph pickles; the checkpoint archives do not
include them. The two stages below build base graphs on CPUs and then add
ESM-2 features on a GPU (or CPU). Run commands from the repository root in
the GraPPI environment. Use only trusted pickle files.

Extract the source PDB datasets into `GraPPI_data/PDB/` as described in the
[README](README.md), and check that all structures needed by the selected
tables are present. Set an **absolute** data root:

```bash
DATA_ROOT=/absolute/path/to/GraPPI_data
mkdir -p "$DATA_ROOT/curated_db"
```

### 1. Generate base graphs

[mp_pdb_process.py](database_process/mp_pdb_process.py) reads a CSV table,
constructs graphs in parallel and saves `StructureToHeteroGraph` wrappers
with their labels. Example:

```bash
python database_process/mp_pdb_process.py \
  --table database_process/saved_tables/wt_table.csv \
  --data-root "$DATA_ROOT" --output-dir "$DATA_ROOT/curated_db/unmut_sthg_8A" \
  --mode standard --workers 4
```

Use the same command with the following table, mode and output combinations:

| Table in `database_process/saved_tables/` | Mode | Output directory under `curated_db/` |
|---|---|---|
| `dimer_table.csv` | `standard` | `dimer_sthg_8A` |
| `wt_table.csv` | `standard` | `unmut_sthg_8A` |
| `mutant_table.csv` | `mutant` | `mutant_sthg_8A` |
| `dimer_table.csv` | `random-mut` | `random_mut_sthg_8A` |
| `preppi_db.csv` | `standard` | `preppi_sthg_8A` |
| `swapped_table.csv` | `standard` | `swapped_sthg_8A` |
| `AbEpiTope_table.csv` | `standard` | `swapped_abag_sthg_8A` |

For example, build the FoldX mutant and random-perturbation sets with:

```bash
python database_process/mp_pdb_process.py \
  --table database_process/saved_tables/mutant_table.csv \
  --data-root "$DATA_ROOT" --output-dir "$DATA_ROOT/curated_db/mutant_sthg_8A" \
  --mode mutant --workers 4
python database_process/mp_pdb_process.py \
  --table database_process/saved_tables/dimer_table.csv \
  --data-root "$DATA_ROOT" --output-dir "$DATA_ROOT/curated_db/random_mut_sthg_8A" \
  --mode random-mut --workers 4 --seed 42
```

`standard` reads `paths`; `mutant` reads **`mut_paths`**, the FoldX mutant
structure, and names the output using `new_pdb_name`. It does not apply the
mutation again to the wild-type structure. `random-mut` creates interface
perturbations in feature space from `paths`; it does not run FoldX. Its
defaults are five mutations per partner and seed 42, configurable with
`--num-mutations` and `--seed`.

The CSV needs `PDB`, `Receptor Chains`, `Ligand Chains`, the relevant path
column, and numeric `affinity` except for `random-mut`. Mutant tables also
need `new_pdb_name`. Relative paths are resolved under `--data-root`; the
historical `../../GraPPI_data/` prefix is replaced by that root. Absolute
paths remain absolute and may need editing on another machine.

The default distance is 8 Å. `--distance` and `--max-residues` can change
processing; use matching output folder names and training configuration.
Existing graph files are never overwritten: by default they are reported as
errors. `--skip-existing` is for resuming **only when inputs and settings
are unchanged**; it does not verify existing contents. Each run writes a
JSON report of its parameters and per-sample outcomes. No-interface and
oversized samples are reported as skipped; `no_interface` also includes
insufficient interface residues for random perturbation. Other failures cause
a nonzero exit status. Inspect the report before training.

### 2. Add ESM features

[add_esm_to_graphs.py](database_process/add_esm_to_graphs.py) loads ESM-2
once, obtains sequences from each saved graph (including perturbations), and
creates new pickles with the same graph structure and labels:

```bash
python database_process/add_esm_to_graphs.py \
  --input-dir "$DATA_ROOT/curated_db/unmut_sthg_8A" \
  --output-dir "$DATA_ROOT/curated_db/unmut_sthg_esm_8A" \
  --device cuda:0
```

Repeat for each base directory, naming the corresponding output as expected
by training, e.g. `mutant_sthg_esm_8A`, `random_mut_sthg_esm_8A`,
`preppi_sthg_esm_8A`, `swapped_sthg_esm_8A`, and
`swapped_abag_sthg_esm_8A`. Default ESM-1280 features give 1285 node
features; fair-esm downloads the model on first use if not cached. Use
`--device cpu` without a GPU. `--esm-dim 480` selects the older ESM-480
model and requires matching `esm480` directory names. Input and output
directories must differ. Existing outputs, run reports, errors and
`--skip-existing` follow the same rules as stage 1.

These scripts generate ESM-enriched graphs directly, not the separate
sequence-embedding dictionaries needed by `+esm` and `only_esm` modes. The
historical [Include_esm.ipynb](database_process/Include_esm.ipynb) documents
that separate workflow.

### 3. Assemble training and held-out pools

The commands above generate individual datasets, not the final benchmark
splits. Assemble the positive SSL folder from the appropriate dimer and
wild-type graphs, using the wild-type graph for overlapping names. Configure
`data.pdb_root` to the resulting `curated_db` directory. Training expects
`pos_sthg_8A` / `pos_sthg_esm_8A` for SSL,
`unmut_sthg_8A` / `unmut_sthg_esm_8A` for affinity training, and the matching
mutant and classifier-negative folders above.

**Do not train directly on all generated graphs when reproducing the
benchmarks.** The affinity and mutation pipelines additionally expect
`testset` / `testset_esm` and `testset_mut` / `testset_mut_esm`; the latter
contains both mutant and wild-type graphs. Select the historical held-out
samples and exclude them from the relevant training and SSL pools before
assembling the folders. The scripts do not currently create these benchmark
pools or establish their historical membership. The earlier notebook
[get_test_dataset_for_all_models.ipynb](database_process/get_test_dataset_for_all_models.ipynb)
contains historical preparation steps, some requiring external split files
and path updates; it is not an automated reproducibility guarantee.

Replay the saved SSL and CV manifests below after reconstructing the matching
pools. A matching sample split does not prove that regenerated graphs
exactly match historical graph caches, particularly for mutant structures
and random perturbations.

## Reproducible sample splits

Graph filenames are loaded in sorted order before seeded splitting. With the
same input graphs, configuration, seed and software, this makes **new** split
membership independent of directory enumeration order. It does not reproduce
historical splits that were originally generated from an unsorted directory.

To replay a historical split, set `split_path` in the relevant configuration
section to the matching saved JSON file:

```yaml
ssl:
  split_path: /path/to/trained_data_ssl_finetune/2layers_10hdim_esm/ssl_train_val_split.json
dg_reg:
  split_path: /path/to/trained_data_ssl_finetune/2layers_10hdim_esm_jkmean/wt_dg_jkmean_5fold_splits.json
mutation:
  split_path: /path/to/trained_data_ssl_finetune/2layers_10hdim_esm_jkmean/ddg_5fold_jkmean_splits.json
disc_binder:
  split_path: /path/to/trained_data_ssl_finetune/2layers_10hdim_esm_jkmean/disc_binder_jkmean_5fold_splits.json
```

Choose the split file matching the actual model and task; ML runs have their
own `ml_*_splits.json` files. For classifier CV, set `n_folds` and
`cv_split_mode` to match the saved experiment; single-split runs use a
`disc_binder*_splits.json` file. The loader replays the saved order and
rejects missing, duplicate or label-mismatched samples and unexpected samples
in the loaded pool. Classifier replay loads only the samples named in the
manifest, ignoring other available graphs. Classifier CV also checks saved
seen/unseen flags against the selected SSL encoder.
Base and ESM baseline mutation runs accept `mutation_split_path` in their
respective `baseline` or `esm_baseline` section; their other tasks already
read saved splits through `split_source_dir`.

Use absolute paths for `data.pdb_root`, task `pretrained_path`, `split_path`
and `save_dir`, or resolve relative paths from the current working directory.
Use a **new output directory** for retraining so saved checkpoints and split
manifests are not overwritten. Replaying a split does not guarantee bitwise
identical training across devices, software versions or stochastic operations.
Inference batch results follow the rows of the supplied chains CSV.

## Configuration Reference

All settings live in a single YAML file. The top-level keys are:

### `training_task`

A list of phases to run in order. Valid values: `ssl`, `dg_reg`, `mutation`, `disc_binder`, `baseline`.

```yaml
training_task:
  - ssl
  - dg_reg
  - mutation
```

### `system`

```yaml
system:
  cuda_id: 0     # GPU device ID
  seed: 42       # Random seed
```

### `data`

```yaml
data:
  pdb_root: /path/to/curated_db
  dist: "8"                    # Distance threshold for graph edges (Angstroms)
  embedding_type: esm          # base | esm | esm480 | +esm | +esm480 | only_esm
  min_nodes: 5                 # Minimum nodes per chain
```

`embedding_type` controls node feature dimensionality (base=25, esm=1285, esm480=485). When loading a pretrained checkpoint, the saved `embedding_type` overrides this value.

### `ssl`

Controls the SSL masked edge prediction phase. See [README_SSL_EDGE_PREDICTOR.md](README_SSL_EDGE_PREDICTOR.md) for architecture details.

```yaml
ssl:
  # Edge masking
  edge_mask_ratio: 0.25
  use_intra_edges: True
  intra_edge_mask_ratio: 0.15
  intra_edge_beta: 0.65         # Loss = beta * L_inter + (1-beta) * L_intra
  negative_ratio: 1.0
  min_interface_edges: 5
  strategy_type: dynamic         # dynamic | stratified | curriculum | hard_negative

  # Encoder architecture
  num_layers: 2
  hidden_dim_power: 9            # Hidden dim = 2^power
  hgt_heads: 4
  dropout: 0.2
  message_style: gated_src       # gated_src | additive
  use_checkpoint: True

  # Training
  batch_size: 40
  n_epochs: 1000
  lr: 0.0001
  weight_decay: 0.001
  clip_max_norm: 5.0
  patience: 50
  scheduler_t0: 10

  save_dir: /path/to/output/
```

### `dg_reg`

Binding affinity regression with targets of −ΔG in kcal/mol. Trains a `PoolHeadRegressor` with stratified 5-fold CV and evaluates on a held-out test set per fold.

```yaml
dg_reg:
  pretrained_path: /path/to/ssl_edge_best.pt  # Auto-set if ssl phase runs first
  regressor_layers: 3
  ft_hdim: 512                    # Hidden dim for regression head

  # Encoder (frozen by default)
  freeze_encoder: True
  freeze_epochs: 1000

  # Architecture (null → auto-loaded from SSL config)
  num_layers: null
  hidden_dim_power: null
  hgt_heads: 4
  dropout: 0.3
  use_checkpoint: True
  message_style: null

  # Pooling
  pool_mode: cross_attn           # cross_attn | attn | mean | max | attn+mean | attn+max | attn+mean+max
  use_jk: True
  jk_mode: mean                   # sum | mean | max | concat
  cross_attn_queries: 2
  cross_attn_heads: 4

  # Loss
  loss_fun: logcosh               # mse | logcosh | l1 | huber
  gamma: 1.0
  delta: 1.0

  # Training
  batch_size: 30
  n_epochs: 1000
  lr: 0.0005
  weight_decay: 0.005
  clip_max_norm: 5.0
  patience: 50
  scheduler_t0: 10
  scheduler_t_mult: 2
  scheduler_eta_min: 1e-6

  save_dir: /path/to/output/
```

### `mutation`

Mutant binding affinity prediction. Trains a `PoolHeadDDGRegressor` that takes paired mutant and wild-type graphs and predicts the mutant's −ΔG in kcal/mol, not ΔΔG. See the [affinity sign convention](README.md#quick-start) for the conversion to ΔG and the derived mutation effect.

```yaml
mutation:
  pretrained_path: /path/to/ssl_edge_best.pt
  regressor_layers: 3
  ft_hdim: 512

  freeze_encoder: True
  freeze_epochs: 1000

  num_layers: null
  hidden_dim_power: null
  hgt_heads: 4
  dropout: 0.3
  use_checkpoint: True
  message_style: null

  pool_mode: cross_attn
  use_jk: True
  jk_mode: mean
  cross_attn_queries: 4
  cross_attn_heads: 2

  ddg_input_mode: concat_diff     # concat_diff | diff

  batch_size: 40
  n_epochs: 1000
  lr: 0.0001
  weight_decay: 0.005
  clip_max_norm: 5.0
  patience: 50
  scheduler_t0: 10
  scheduler_t_mult: 2
  scheduler_eta_min: 1e-6

  save_dir: /path/to/output/
```

`ddg_input_mode` determines how mutant and wild-type complex-level representations are combined before the regression head:
- `concat_diff`: `[h_mut ‖ h_wt ‖ h_mut − h_wt]`
- `diff`: `h_mut − h_wt`

### `disc_binder`

Binary classification (binder vs non-binder). Trains a `PoolHeadClassifier`.

```yaml
disc_binder:
  pretrained_path: /path/to/ssl_edge_best.pt
  classifier_layers: 2
  ft_hdim: 128

  freeze_encoder: True
  freeze_epochs: 1000

  num_layers: null
  hidden_dim_power: null
  hgt_heads: 4
  dropout: 0.6
  use_checkpoint: True
  message_style: null

  pool_mode: cross_attn
  use_jk: True
  jk_mode: mean
  cross_attn_queries: 2
  cross_attn_heads: 4

  label_smoothing: 0.1

  batch_size: 90
  n_epochs: 1000
  lr: 0.0002
  weight_decay: 0.02
  clip_max_norm: 5.0
  patience: 20
  scheduler_t0: 10
  scheduler_t_mult: 2
  scheduler_eta_min: 1e-6

  save_dir: /path/to/output/
```

## Pooling & Aggregation Options

All downstream tasks share the same pooling configuration keys:

| Key | Description |
|-----|-------------|
| `pool_mode` | How node embeddings are reduced to a graph-level vector. `cross_attn` uses a `CrossAttentionAggregator` with learnable queries and cross-chain interaction; other options are standard attention/mean/max or combinations. |
| `use_jk` / `jk_mode` | **Jumping Knowledge (JK-Net)**: when enabled, intermediate HGT layer outputs are aggregated (sum, mean, max, or concat) before pooling, giving each layer a voice in the final representation. |
| `cross_attn_queries` | Number of learnable query vectors per chain (only used when `pool_mode: cross_attn`). |
| `cross_attn_heads` | Number of attention heads in the cross-attention aggregator. |

When `use_jk: True`, the output directory gets a suffix like `_jkmean`, `_jksum`, etc. When `pool_mode: cross_attn`, the suffix `_cattn` is appended.

## Output Structure

### SSL output

```
<save_dir>/
└── 2layers_9hdim_esm/
    ├── ssl_edge_best.pt            # Best encoder checkpoint
    ├── ssl_edge_config.json        # Saved model architecture for downstream loading
    └── ssl_edge_training_log.json  # Per-epoch training metrics
```

### Downstream output (example: dg_reg with JK-mean + cross-attn)

```
<save_dir>/
└── 2layers_9hdim_esm_jkmean_cattn/
    ├── dg_reg_jkmean_fold1_best.pt   # Best model for fold 1
    ├── dg_reg_jkmean_fold2_best.pt
    ├── ...
    ├── dg_reg_jkmean_fold5_best.pt
    ├── test_results_fold1.json       # Held-out test metrics per fold
    └── dg_reg_cv_log.json            # CV training logs
```

Mutation and disc_binder follow the same pattern with prefixes `mut_ddg_` and `disc_binder_` respectively.

## Batch Training

### SSL grid search

`run_multiple_ssl.sh` iterates over `(num_layers, hidden_dim_power)` pairs, generates per-combo YAML configs, and launches `train_unified.py` for each:

```bash
bash run_multiple_ssl.sh
```

### Downstream grid search

`run_multiple_finetune.sh` finds existing SSL checkpoints and runs downstream tasks for each:

```bash
bash run_multiple_finetune.sh
```

Both scripts use `sed` to generate per-config YAML files under `model_configs/for_multirun/`.

## Key Design Decisions

### Precomputed embeddings (frozen encoder)

Rather than fine-tuning the encoder end-to-end, all downstream tasks:
1. Load the SSL encoder once
2. Precompute all node embeddings into `graph.x`
3. Delete the encoder from GPU memory
4. Train only the Pool + Head (pooling layer + task-specific MLP)

This makes downstream training significantly faster and more memory-efficient. The encoder architecture is auto-loaded from the `ssl_edge_config.json` saved alongside the SSL checkpoint — `num_layers`, `hidden_dim_power`, `hgt_heads`, `message_style`, and `embedding_type` from the task config can be left as `null`.

### Architecture auto-inheritance

When `pretrained_path` is set, each finetune module calls `load_ssl_config()` to read the encoder's saved config. Fields like `num_layers`, `hidden_dim_power`, and `embedding_type` are automatically filled in, ensuring the encoder instantiation matches the checkpoint.

### CosineAnnealingWarmRestarts scheduler

All tasks use `CosineAnnealingWarmRestarts` with configurable `T_0`, `T_mult`, and `eta_min`. Combined with AdamW and dynamic gradient clipping (`clip_max_norm`), this provides stable training across different model sizes.

## Troubleshooting

### "No samples loaded"

Check that `pdb_root` is correct and contains the expected data directories (e.g., `pos_sthg_8A` for SSL, `all_sthg_8A` for finetune).

### CUDA out of memory

1. Reduce `batch_size`
2. Enable `use_checkpoint: True` (gradient checkpointing in the encoder)
3. Reduce `hidden_dim_power`

### SSL config not found

If running downstream tasks only, ensure:
1. `pretrained_path` points to a valid checkpoint file
2. The same directory contains `ssl_edge_config.json`

### Architecture mismatch

Leave `num_layers`, `hidden_dim_power`, and `message_style` as `null` in the downstream config — they will be auto-loaded from the SSL config.
