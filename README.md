# GraPPI: A Self-Supervised Graph Encoder for Transferable Protein–Protein Interaction Modeling
## Overview

**GraPPI** is a self-supervised graph representation-learning framework designed to learn transferable representations of protein–protein complexes. By integrating pretrained protein sequence embeddings with three-dimensional structural and physicochemical information, GraPPI captures protein-complex interaction context and supports multiple downstream protein–protein interaction (PPI) prediction tasks.
<p align="center">
<img src="Figures/GitHub_cover.jpg" width="850">
</p>
<p align="center">
  <em>
    Overview of GraPPI. Protein complexes are represented as heterogeneous
    residue graphs integrating ESM-2 embeddings, physicochemical features,
    and intermolecular geometry. PPIencoder is pretrained through self-supervised
    masked-edge prediction. The pretrained encoder is subsequently frozen,
    and task-specific prediction modules are trained for binding-mode
    classification, absolute binding-affinity prediction (ΔG), and
    mutant-complex binding-affinity prediction (mutant ΔG).
  </em>
</p>

GraPPI consists of two main components:

1. **Self-supervised pretraining:** A protein-complex graph encoder (**PPIencoder**) learns residue-level representations through masked-edge prediction without requiring experimental binding-affinity labels.
2. **Downstream applications:** The pretrained PPIencoder remains frozen, while task-specific prediction modules are trained using its learned representations for three complementary tasks:
   - **Binding-mode classification:** Distinguishing plausible protein–protein complexes from perturbed or decoy binding modes.
   - **Absolute binding-affinity prediction:** Predicting protein–protein binding free energy ($\Delta G$).
   - **Mutant-complex binding-affinity prediction:** Predicting binding free energy for mutant protein complexes (mutant $\Delta G$).

### Model Variants

- **GraPPI:** Uses pretrained ESM-2 residue embeddings together with structural and physicochemical features.

- **GraPPI-base:** Replaces ESM-2 embeddings with 20-dimensional amino-acid one-hot representations while retaining the same graph architecture and structural features.

Both variants use self-supervised masked-edge prediction during pretraining. For downstream applications, the pretrained encoder is frozen, and only the task-specific prediction modules are trained.


## Key Features

- **Unified training pipeline** via YAML configs (`train_unified.py`)
- **Heterogeneous graph representation** with gated edge message passing + HGT layers
- **Multiple Self-Supervised Learning (SSL) strategies**: dynamic, stratified, curriculum, hard negative sampling
- **Frozen-encoder paradigm**: precompute embeddings once, train lightweight heads efficiently
- **Jumping Knowledge (JK-Net)**: aggregate intermediate HGT layer outputs for richer representations
- **Cross-attention aggregation**: learnable queries with cross-chain interaction for graph-level pooling
- **Flexible node features**: base (25-dim), ESM-2 (1285-dim) or concatenated variants
- **Baseline comparison**: MLP and ML models (RandomForest, GradientBoosting, SVM) for benchmarking

## Data

The datasets generated and curated in this study have been deposited in Zenodo. The GraPPI-SSL
dataset, comprising curated protein–protein complexes used for self-supervised pretraining, is
available at https://zenodo.org/records/22946815. The NegaPPI dataset, comprising curated
negative and decoy protein–protein complexes for model development and benchmarking, is
available at https://zenodo.org/records/22968504.

After downloading `GraPPI-SSL_set.tar.gz` and `NegaPPI_set.tar.gz`, extract
them from the repository directory:

```bash
mkdir -p ../GraPPI_data/PDB
tar -xzf /path/to/GraPPI-SSL_set.tar.gz -C ../GraPPI_data/PDB
tar -xzf /path/to/NegaPPI_set.tar.gz -C ../GraPPI_data/PDB
```

These datasets are not needed to run inference on your own PDB files.

## Installation

**Verified versions:** Python 3.12, PyTorch 2.7.1+cu128, PyTorch Geometric 2.7.0

```bash
conda create -n GraPPI python=3.12
conda activate GraPPI
conda install -c bioconda usalign
pip install pandas biopython tqdm openpyxl matplotlib seaborn numpy networkx PyYAML
pip install scikit-learn==1.8.0
pip install torch==2.7.1+cu128 torchvision==0.22.1+cu128 torchaudio==2.7.1+cu128 --index-url https://download.pytorch.org/whl/cu128
pip install torch_geometric
pip install pyg_lib torch_scatter torch_sparse torch_cluster -f https://data.pyg.org/whl/torch-2.7.1+cu128.html
pip install fair-esm
```

For the distributed scikit-learn heads, use scikit-learn 1.8.0 as specified
in `environment.yml`; model pickles are not guaranteed to work across versions.

## Model checkpoints

The model archives are separate from the dataset archives and have not yet
been uploaded. Once available, download either the default inference bundle or
the complete checkpoint collection and extract it from the repository directory:

```bash
mkdir -p ../GraPPI_data
tar -xzf /path/to/GraPPI-models-default.tar.gz -C ../GraPPI_data
```

Use `GraPPI-models-complete.tar.gz` instead for the full collection. Both
create `../GraPPI_data/trained_data_ssl_finetune/`, the default model location
used by `GraPPI.py`. The archives include a model inventory and checksums.
The default ESM models also require the pretrained `esm2_t33_650M_UR50D`
model, which `fair-esm` downloads on first use if it is not already cached.

## Quick Start

| Task         | What it predicts                                | Default model                    |
|--------------|---------------------------------------------------|-----------------------------------|
| `embed`      | Per-residue encoder embeddings (no task head)      | `esm-6-1024` encoder              |
| `bind_score` | Binder probability (classification)                | `esm-2-1024` encoder + MLP head   |
| `dg`         | Binding affinity −ΔG (regression)                  | `esm-6-512` encoder + SVR head    |
| `mut_dg`     | Mutant binding affinity −ΔG (regression)           | `esm-2-1024` encoder + SVR head   |

**Affinity sign convention:** The affinity labels and direct outputs of `dg` and
`mut_dg` are −ΔG in kcal/mol; negate them to obtain physical binding ΔG. The
existing CSV columns `predicted_dG` and `predicted_ddG` retain their names for
compatibility. Despite its name, `predicted_ddG` is the mutant's −ΔG, not ΔΔG.
Given wild-type affinity $A_{\mathrm{wt}}=-\Delta G_{\mathrm{wt}}$ and mutant
affinity $A_{\mathrm{mut}}=-\Delta G_{\mathrm{mut}}$, the mutation effect is:

$$\Delta\Delta G=\Delta G_{\mathrm{mut}}-\Delta G_{\mathrm{wt}}=A_{\mathrm{wt}}-A_{\mathrm{mut}}$$

The ΔΔG shown in the overview figure should therefore be understood as a
derived quantity, not a direct model output.

#### Chain annotation syntax

Each complex is described as `"<side_A_chains>,<side_B_chains>"`:

```
"A,B"      -> side A = chain A,        side B = chain B
"AB,C"     -> side A = chains A and B, side B = chain C
"AA+BB,C"  -> use '+' to separate multi-character chain IDs
"A,B;A,C"  -> multiple complexes in one PDB, separated by ';'
```

#### Single-complex example

```bash
# Extract per-residue embeddings
python GraPPI.py -pdb complex.pdb -chains A,B -task embed

# Binder classification probability
python GraPPI.py -pdb complex.pdb -chains A,B -task bind_score

# Binding affinity (−ΔG) regression
python GraPPI.py -pdb complex.pdb -chains A,B -task dg

# Mutant binding affinity (−ΔG) regression (requires a mutant structure)
python GraPPI.py -pdb complex.pdb -chains A,B -task mut_dg -mut_pdb complex_mut.pdb
```

For an archive extracted outside the default location, add
`-model_root /path/to/trained_data_ssl_finetune`.

#### Batch mode (folder of PDBs)

Point `-pdb` at a folder and `-chains` at a CSV file with columns `pdb_file,chains`:

```csv
pdb_file,chains
1abc.pdb,"A,B"
2xyz.pdb,"AB,C"
```

```bash
python GraPPI.py -pdb pdb_folder/ -chains chains.csv -task dg -output_dir results/
```

For `-task mut_dg` in batch mode, `-mut_pdb` must also be a folder, with mutant files sharing the same filename as their wild-type counterpart in `-pdb`.

#### Reproduce the $\Delta G$ results

The repository provides `S79_test.csv` and `S90_test.csv`, with PDB identifiers,
chain assignments, structure paths, and experimental affinities. Place the
corresponding structures under `../GraPPI_data/PDB/S79/` and
`../GraPPI_data/PDB/S90/`, then run the default `esm-6-512` encoder + SVR model:

```bash
python GraPPI.py \
  -pdb ../GraPPI_data/PDB/S79 \
  -chains S79_test.csv \
  -task dg \
  -output_dir inference_results/S79 \
  -gpu_id 0

python GraPPI.py \
  -pdb ../GraPPI_data/PDB/S90 \
  -chains S90_test.csv \
  -task dg \
  -output_dir inference_results/S90 \
  -gpu_id 0
```

Predictions are written to `inference_results/S79/dg_results.csv` and
`inference_results/S90/dg_results.csv`. Each file starts with the columns
`PDB,predicted_dG`. Expected Pearson correlations against the `affinity` column
in the input tables are approximately 0.684 for S79, 0.690 for S90, and 0.6845
for the combined sets.


#### Other useful flags

- `-emb_type {esm,base}` — only used for `-task embed`; selects the default embedding-type encoder (`esm-6-1024` vs `6layers_10hdim` base encoder).
- `-output_dir` — where results/embeddings are written (default: current directory).
- `-gpu_id` — CUDA device index (default: 0; falls back to CPU if unavailable).
- `-dist` — distance cutoff (Å) for interface/edge construction (default: 8.0).
- `-model_root` — directory containing the standard encoder and `_jkmean` head folders; defaults to `../GraPPI_data/trained_data_ssl_finetune` relative to the repository.
- `-encoder_config_path` — use a custom SSL encoder instead of the default (directory, `ssl_edge_config.json`, or the `.pt` checkpoint itself).
- `-task_model_config_path` — use a custom task-head checkpoint directly (`.pt` for a PyTorch pool+head model, `.pkl` for a scikit-learn model). Requires `-encoder_config_path` to also be set.

Run `python GraPPI.py -h` for the full flag reference and more detail on default-checkpoint resolution.

## Repository Structure

```
train_unified.py              # Entry point — orchestrates all training phases
GraPPI.py                     # Inference CLI — embed / bind_score / dg / mut_dg on new complexes
SSL_train_module.py           # SSL pre-training orchestration
finetune_dG_module.py         # Binding affinity regression fine-tuning (5-fold CV + test)
finetune_ddG_module.py        # Mutant binding affinity fine-tuning (5-fold CV + test)
finetune_disc_binder_module.py# Binder discrimination fine-tuning
baseline_test_modules.py      # Baseline NN and ML model training

model_configs/                # YAML configuration files
  config_full_pipeline.yaml   #   Full SSL + finetune pipeline
  config_ssl.yaml             #   SSL pre-training only
  config_dG.yaml              #   Binding affinity regression only
  config_ddG.yaml             #   Mutant binding affinity only
  config_disc_binder.yaml     #   Binder discrimination only
  config_baseline.yaml        #   Baseline models
  for_multirun/               #   Auto-generated configs for grid search

model_collection/             # Model definitions
  EMP_HGT.py                 #   Core encoder: EdgeEnhancedHGT + CrossAttentionAggregator
  SSLModels.py                #   SSL models: SSLEdgePredictor, SSLInterIntraEdgePredictor
  FineTuneModels.py           #   Pool+Head models: Classifier, Regressor, Gated, DDG
  FineTune_baselineModels.py  #   Baseline MLP models
  HGTConv_fixed.py            #   Fixed HGTConv implementation
  HGTConv_with_attention.py   #   Attention extraction utilities

utils/
  gen_graphs_unified.py       #   Graph generation from PDB structures
  gen_heterograph_ba.py       #   Heterogeneous graph builder with binding affinity
  SSL_modules/                #   SSL data loading, masking strategies, transforms
  Training_modules/           #   Training loops, early stopping, data loaders
  Quantity_compute/           #   Loss functions, metrics, dimensionality reduction
  database_process/           #   Database curation utilities

run_multiple_ssl.sh           # Batch SSL training over architecture grid
run_multiple_finetune.sh      # Batch fine-tuning over architecture grid
```

## Documentation
- **[README_UNIFIED_TRAINING.md](README_UNIFIED_TRAINING.md)** — Unified training pipeline details and configuration reference
- **[README_SSL_EDGE_PREDICTOR.md](README_SSL_EDGE_PREDICTOR.md)** — SSL edge prediction model and training strategies
- **[MODEL_ARCHITECTURE.md](MODEL_ARCHITECTURE.md)** — Detailed model architecture with mathematical formulations

## Citation
Song, Z., Shi, Z., Sun, G., Negi, S., Fausther-Bovendo, H., & Zhao, H. (2026). [GraPPI: A Self-Supervised Graph Encoder for Transferable Protein—Protein Interaction Modeling](https://www.biorxiv.org/content/10.64898/2026.09.28.755140v1). bioRxiv, 2026-09. 




