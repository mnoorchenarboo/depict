# DEPICT: Domain-specific Explainable Pattern Integration and Convolutional Temporal Models

A research framework for **intrinsically explainable time-series energy load forecasting** across 10 building types. DEPICT combines feature-specific convolutional encoders with interpretable kernel types and hierarchical temporal attention, providing native feature-time attributions without post-hoc approximation.

**Status:** Revision 1 submitted to *Engineering Applications of Artificial Intelligence* (EAAI-25-22132R1), April 2026.

---

## Overview

DEPICT is benchmarked against 12 baseline models and evaluated on three XAI metrics:
- **Temporal Fidelity** — how well top attributions explain output variance
- **Reliability** — consistency of attributions under repeated runs with noise
- **Computation Time** — attribution time in milliseconds

It is also compared to LIME, SHAP, and intrinsic methods from TFT, N-BEATS, Autoformer, PatchTST, and iTransformer.

---

## Repository Structure

```
DEPICT/
│
├── Functions/                        # Core library modules
│   ├── depict_models.py              # DEPICT architecture (kernels, attention, bias network)
│   ├── benchmark_models.py           # 12 baseline model implementations
│   ├── preprocess.py                 # Data loading and preprocessing pipeline
│   ├── extract_feature_metadata.py   # Feature name extraction utility
│   └── utils.py                      # Jupyter notebook table display helpers
│
├── databases/
│   ├── raw/                          # Raw building energy datasets (SQLite)
│   │   ├── energy_data.db            # Energy Star data
│   │   ├── cofactor_buildings.db
│   │   ├── challenger_building.db
│   │   └── unicon_energy.db
│   └── results/                      # Experiment results (SQLite)
│       ├── benchmark_results.db      # Predictions & metrics for all 12 models × 10 datasets
│       ├── depict_prediction.db      # DEPICT training results (4 configurations)
│       ├── explainability.db         # XAI metrics: fidelity, reliability, time, BC, cosine
│       ├── stability_seeds.db        # Attribution stability across 5 random seeds
│       ├── stability_fidelity.db     # Extended stability metrics
│       └── counterfactual.db         # Feature ablation (top-10% masking) results
│
├── results/                          # Trained model checkpoints
│   └── [dataset]/
│       ├── *.pt                      # Benchmark model weights (lstm.pt, tft.pt, etc.)
│       └── depict/
│           ├── bias_norand/          # Main DEPICT config (used in paper)
│           ├── bias_rand/
│           ├── nobias_norand/
│           ├── nobias_rand/
│           └── stability/            # 5 models from different random seeds
│
├── Manuscript/                       # LaTeX manuscript files
│   ├── Manuscript2.tex               # Current manuscript (always edit this one)
│   ├── Reviewers2.tex                # Reviewer responses
│   ├── Refs.bib                      # Bibliography
│   └── *.pdf                         # Generated figures embedded in paper
│
├── overleaf/                         # Figures synced to Overleaf
│   ├── Explainability/               # Figure 7: fidelity/reliability/time comparisons
│   ├── Stability/                    # Stability analysis bar chart and heatmap
│   └── Figure [2-6]/                 # Architecture and results figures
│
├── figures/                          # Figure 6: temporal dependency visualizations
├── Docs/                             # Reference papers (PDF)
├── logs/                             # Script output logs
│
├── depict_runner.py                  # Train DEPICT with Optuna hyperparameter search
├── benchmark_runner.py               # Train all 12 benchmark models
├── xai_final.py                      # Main XAI evaluation pipeline
├── train_new_models.py               # Train PatchTST and iTransformer
├── run_new_xai.py                    # XAI evaluation for PatchTST and iTransformer only
├── stability_runner.py               # Explanation stability across 5 seeds
├── recompute_graph_indices.py        # Recompute fidelity with fixed sample indices
├── rerun_counterfactual_100.py       # Feature ablation experiment (100–200 samples)
├── generate_xai_figures.py           # Generate XAI comparison figures for manuscript
├── Results.ipynb                     # Analysis notebook with visualizations
└── sync.ps1                          # Sync figures to Overleaf directory
```

---

## Datasets

Ten building types drawn from multiple public and proprietary sources:

| Dataset          | Source             | Building Type        |
|------------------|--------------------|----------------------|
| `cofactor_daily` | Cofactor Buildings | Commercial portfolio |
| `education`      | BDG2               | Educational          |
| `food`           | BDG2               | Food service         |
| `health`         | BDG2               | Medical / clinic     |
| `industrial`     | BDG2               | Industrial           |
| `office`         | BDG2               | Office               |
| `residential`    | London Hydro       | Residential          |
| `retail`         | BDG2               | Retail               |
| `unicon`         | UNICON Energy      | Mixed commercial     |
| `warehouse`      | BDG2               | Warehouse            |

---

## DEPICT Architecture

DEPICT consists of three main components (see `Functions/depict_models.py`):

1. **FeatureSpecificKernel** — 1D convolution with 12 interpretable kernel types:
   Gaussian, derivative, periodic, spike, highpass, laplacian, lowpass, Mexican hat, Gabor, triangular, random, and learnable variants.

2. **TemporalAttention** — Scaled dot-product attention with residual connection and layer normalization for capturing long-range temporal dependencies.

3. **AdaptiveBiasNetwork** *(optional)* — Statistical feature augmentation, target-feature skip connection, learned output gate, and output magnitude regularization.

Four training configurations are evaluated: `bias_rand`, `bias_norand`, `nobias_rand`, `nobias_norand`. The **`bias_norand`** configuration is the primary variant reported in the paper.

---

## Baseline Models

Implemented in `Functions/benchmark_models.py`:

| Model         | Type                  |
|---------------|-----------------------|
| LSTM          | Recurrent             |
| GRU           | Recurrent             |
| TCN           | Convolutional         |
| Transformer   | Attention             |
| TFT           | Temporal Fusion       |
| Informer      | Efficient Transformer |
| Autoformer    | Decomposition-based   |
| N-BEATS       | Basis expansion       |
| DeepAR        | Probabilistic         |
| PatchTST      | Patch-based Transformer |
| iTransformer  | Inverted Transformer  |

---

## Running Experiments

### 1. Train DEPICT

```bash
python depict_runner.py
```

Trains all 4 configurations on all 10 datasets with Optuna hyperparameter optimization. Results saved to `databases/results/depict_prediction.db`.

### 2. Train Benchmark Models

```bash
python benchmark_runner.py
```

Trains 12 models with per-model hyperparameter search. Includes quality control (SMAPE < 15%, R² > 0.20). Results saved to `databases/results/benchmark_results.db`.

### 3. Train PatchTST and iTransformer

```bash
python train_new_models.py [--models patchtst itransformer] [--datasets office retail ...]
```

### 4. Run XAI Evaluation

```bash
# Interactive mode
python xai_final.py

# Non-interactive / automated
python xai_final.py --auto

# Recalculate existing results
python xai_final.py --recalculate

# Run on specific datasets
python xai_final.py --datasets office retail warehouse

# Stability analysis
python xai_final.py --stability

# Feature ablation (counterfactual)
python xai_final.py --counterfactual

# View stored results
python xai_final.py --view
```

Results saved to `databases/results/explainability.db`.

### 5. Compute XAI for PatchTST / iTransformer Only

```bash
python run_new_xai.py
```

Reuses existing sample/background indices from `explainability.db`.

### 6. Stability Analysis

```bash
python stability_runner.py
```

Trains DEPICT (bias\_norand) with 5 different seeds, computes Cosine similarity and Bhattacharyya Coefficient across all seed pairs, and generates figures to `overleaf/Stability/` and `Manuscript/`.

### 7. Feature Ablation

```bash
python rerun_counterfactual_100.py
```

Masks top-10% features, measures MAE change (100–200 samples per dataset). Results in `databases/results/counterfactual.db`.

### 8. Regenerate Figures

```bash
python generate_xai_figures.py
```

Produces fidelity, reliability, and computation-time comparison figures for all XAI methods. Outputs to `overleaf/Explainability/` and copies to `Manuscript/` with `07.` prefix.

---

## XAI Methods Evaluated

| Method                      | Type              |
|-----------------------------|-------------------|
| DEPICT-Gradient (bias_rand) | Gradient-based    |
| DEPICT-Gradient (bias_norand) | Gradient-based  |
| DEPICT-LIME (bias_norand)   | Perturbation      |
| DEPICT-SHAP (bias_norand)   | Shapley values    |
| TFT-Intrinsic               | VSN attention     |
| N-BEATS-Intrinsic           | Backcast gradient |
| Autoformer-Intrinsic        | Decoder gradient  |
| PatchTST-Gradient           | Autograd          |
| iTransformer-Gradient       | Autograd          |

Attribution outputs include: aggregated feature importance `[B, F]` and temporal feature importance `[B, T, F]`.

---

## Key Results

| Method                   | Fidelity | Reliability | Time (ms) |
|--------------------------|----------|-------------|-----------|
| DEPICT (bias_norand)     | 0.74     | —           | —         |
| PatchTST-Gradient        | -0.07    | —           | —         |
| iTransformer-Gradient    | 0.18     | —           | —         |

*(Full results across all 10 datasets in `databases/results/explainability.db` and `Results.ipynb`)*

---

## Manuscript

All manuscript files are in `Manuscript/`. **Always edit `Manuscript2.tex`** — other `.tex` files are backups. Figures are generated by the Python scripts above and referenced by the LaTeX source.

---

## Requirements

Python 3.13+. Key dependencies:

```
torch
optuna
pandas
numpy
scipy
matplotlib
seaborn
sqlite3 (stdlib)
```

*(Full environment not yet exported — see individual script imports for complete dependency list)*

---

## Citation

> *Paper under review.* Full citation will be added upon acceptance.  
> Submission: EAAI-25-22132R1, *Engineering Applications of Artificial Intelligence*, April 2026.
