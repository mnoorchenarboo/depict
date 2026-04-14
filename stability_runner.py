"""
stability_runner.py
===================
Reviewer 3 Comment 2.2 – Explanation Stability Across Independent Training Runs

Trains DEPICT (Bias-NoRand, the main configuration) 5 times with different
random seeds on ALL 10 datasets, reusing existing tuned hyperparameters so no
hyperopt is needed.  For each run, computes feature importance attributions
with compute_depict_gradient and then measures Cosine Similarity and
Bhattacharyya Coefficient (BC) of feature attributions across all seed pairs.

Metrics chosen to be consistent with the attribution-agreement analysis already
in the manuscript (Table BC/Cosine/MAD, Section 4.4).

Outputs
-------
  databases/results/stability_seeds.db      – raw per-pair cosine/BC values
  overleaf/Stability/stability_seeds.log    – full numeric table
  overleaf/Stability/stability_bar.pdf      – grouped bar chart: cosine & BC per dataset
  overleaf/Stability/stability_heatmap.pdf  – cosine similarity heatmap (seed pairs)
  Manuscript/08.stability_bar.pdf           – copy for manuscript
  Manuscript/08.stability_heatmap.pdf       – copy for manuscript
"""

import sys, os, sqlite3, json, time, shutil, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from itertools import combinations
from datetime import datetime

warnings.filterwarnings('ignore')

# ── paths ────────────────────────────────────────────────────────────────────
REPO_ROOT        = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

DEPICT_PRED_DB   = REPO_ROOT / "databases" / "results" / "depict_prediction.db"
STABILITY_DB     = REPO_ROOT / "databases" / "results" / "stability_seeds.db"
OUT_DIR          = REPO_ROOT / "overleaf" / "Stability"
MANUSCRIPT_DIR   = REPO_ROOT / "Manuscript"
MODEL_SAVE_ROOT  = REPO_ROOT / "results"

OUT_DIR.mkdir(parents=True, exist_ok=True)
MANUSCRIPT_DIR.mkdir(exist_ok=True)

from Functions.depict_models import DEPICTModel
from depict_runner import (
    train_depict_model, create_fast_dataloader, validate_data, device
)

# ── config ───────────────────────────────────────────────────────────────────
CONFIG_NAME  = "Bias-NoRand"
SEEDS        = [42, 123, 456, 789, 1001]
FINAL_EPOCHS = 30          # convergence-sufficient for explanation stability
BATCH_SIZE   = 64
N_ATTR_SAMPLES = 20        # samples per dataset for attribution
N_BACKGROUND   = 50        # background for perturbation
MAX_TRAIN_SAMPLES = 2000   # cap training set size for speed; stability analysis
                           # doesn't require optimal accuracy, only stable attributions

FONT_FAMILY  = "Arial"
FONT_SIZE    = 26
plt.rcParams.update({'font.family': FONT_FAMILY, 'font.size': FONT_SIZE})

DATASET_LABELS = {
    'cofactor_daily': 'COFACTOR', 'education': 'Education',
    'food': 'Food', 'health': 'Health', 'industrial': 'Industrial',
    'office': 'Office', 'residential': 'Residential',
    'retail': 'Retail', 'unicon': 'UNICON', 'warehouse': 'Warehouse',
}

# ── attribution import ───────────────────────────────────────────────────────
from xai_final import compute_depict_gradient


# ── similarity metrics ────────────────────────────────────────────────────────
def compute_cosine(a, b):
    """Cosine similarity between two attribution vectors."""
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na < 1e-10 or nb < 1e-10:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def compute_bc(a, b):
    """Bhattacharyya Coefficient: treats |attribution| as unnormalized distribution."""
    pa = np.abs(a); pa = pa / (pa.sum() + 1e-10)
    pb = np.abs(b); pb = pb / (pb.sum() + 1e-10)
    return float(np.sum(np.sqrt(pa * pb)))


# ── DB setup ─────────────────────────────────────────────────────────────────
def init_db():
    conn = sqlite3.connect(STABILITY_DB)
    # Migrate: if old Spearman schema exists, drop and recreate with cosine/BC
    existing_cols = {r[1] for r in conn.execute(
        "PRAGMA table_info(seed_stability)").fetchall()}
    if existing_cols and 'cosine_mean' not in existing_cols:
        conn.execute("DROP TABLE IF EXISTS seed_stability")
        print("  Migrated DB schema from Spearman → Cosine/BC")
    conn.execute("""CREATE TABLE IF NOT EXISTS seed_stability (
        primary_use   TEXT,
        seed_a        INTEGER,
        seed_b        INTEGER,
        n_samples     INTEGER,
        cosine_mean   REAL,
        cosine_std    REAL,
        bc_mean       REAL,
        bc_std        REAL,
        timestamp     TEXT,
        PRIMARY KEY (primary_use, seed_a, seed_b))""")
    conn.commit()
    conn.close()


def save_pair(pu, sa, sb, n, cos_mean, cos_std, bc_mean, bc_std):
    conn = sqlite3.connect(STABILITY_DB)
    conn.execute("""INSERT OR REPLACE INTO seed_stability
        (primary_use, seed_a, seed_b, n_samples,
         cosine_mean, cosine_std, bc_mean, bc_std, timestamp)
        VALUES (?,?,?,?,?,?,?,?,?)""",
        (pu, int(sa), int(sb), int(n),
         float(cos_mean), float(cos_std),
         float(bc_mean),  float(bc_std),
         datetime.now().isoformat()))
    conn.commit()
    conn.close()


def already_done(pu, sa, sb):
    conn = sqlite3.connect(STABILITY_DB)
    r = conn.execute(
        "SELECT COUNT(*) FROM seed_stability WHERE primary_use=? AND seed_a=? AND seed_b=?",
        (pu, int(sa), int(sb))).fetchone()[0]
    conn.close()
    return r > 0


# ── load tuned hyperparameters ───────────────────────────────────────────────
def load_best_params(pu):
    # Primary: depict_prediction.db (has config_name)
    try:
        conn = sqlite3.connect(DEPICT_PRED_DB)
        row = conn.execute(
            "SELECT best_hyperparameters FROM hyperparameter_optimization "
            "WHERE primary_use=? AND config_name=?", (pu, CONFIG_NAME)).fetchone()
        conn.close()
        if row:
            return json.loads(row[0])
    except Exception:
        pass
    # Fallback: benchmark_results.db (all datasets, model_name=DEPICT)
    try:
        bench_db = REPO_ROOT / "databases" / "results" / "benchmark_results.db"
        conn = sqlite3.connect(bench_db)
        row = conn.execute(
            "SELECT best_hyperparameters FROM hyperparameter_optimization "
            "WHERE primary_use=? AND model_name='DEPICT'", (pu,)).fetchone()
        conn.close()
        if row:
            return json.loads(row[0])
    except Exception:
        pass
    return None


# ── build model from params ──────────────────────────────────────────────────
def build_model(params, n_features, seq_len, pred_horizon):
    nl = params.get('num_layers', 3)
    kernel_sizes = [params.get(f'kernel_size_L{i}', 7) for i in range(nl)]
    kernel_types = [params.get(f'kernel_type_feat_{fi}', 'gaussian')
                    for fi in range(n_features)]
    agg_depth  = params.get('agg_depth', 2)
    agg_hidden = tuple([params.get(f'agg_hidden_{i}', 128) for i in range(agg_depth)])

    return DEPICTModel(
        n_features, seq_len, pred_horizon,
        kernel_types=kernel_types, kernel_sizes=kernel_sizes,
        hidden_channels=params.get('hidden_channels', 16),
        num_layers=nl,
        dropout=params.get('dropout', 0.2),
        feat_attn_hidden=params.get('feat_attn_hidden', 32),
        aggregation_hidden=agg_hidden,
        attention_temperature=params.get('attention_temperature', 1.0),
        use_adaptive_bias=True,
        bias_window_size=params.get('bias_window_size', 12),
        bias_hidden_dim=params.get('bias_hidden_dim', 32),
        bias_dropout=params.get('dropout', 0.2),
        bias_penalty_weight=0.01,
        use_random_kernels=False,
        l1_lambda=params.get('l1_lambda', 0.001),
        l2_lambda=params.get('l2_lambda', 0.001),
        dilation_mode=params.get('dilation_mode', 'exponential'),
    ).to(device)


# ── load data ────────────────────────────────────────────────────────────────
def load_dataset(pu):
    from Functions import preprocess
    source_map = {
        'cofactor_daily': 'cofactor_daily', 'unicon': 'unicon',
        'residential': 'london_hydro',
    }
    src = source_map.get(pu, 'bdg2')
    benchmark_db = REPO_ROOT / "databases" / "results" / "benchmark_results.db"
    conn = sqlite3.connect(benchmark_db)
    row = conn.execute(
        "SELECT option_number FROM prediction_performance WHERE primary_use=? LIMIT 1",
        (pu,)).fetchone()
    conn.close()
    opt = row[0] if row else 0
    return preprocess.load_and_preprocess_data_with_sequences(
        None, pu, opt, scaled=True, scale_type="both", data_source=src)


# ── train one seed ───────────────────────────────────────────────────────────
def train_seed(pu, seed, params, container):
    torch.manual_seed(seed)
    np.random.seed(seed)

    X_train_full = container.X_train
    y_train_full = container.y_train

    if len(X_train_full) > MAX_TRAIN_SAMPLES:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(X_train_full), MAX_TRAIN_SAMPLES, replace=False)
        idx = np.sort(idx)
        X_train_full = X_train_full[idx]
        y_train_full = y_train_full[idx]

    X_train = torch.FloatTensor(X_train_full)
    y_train = torch.FloatTensor(y_train_full)
    X_val   = torch.FloatTensor(container.X_val)
    y_val   = torch.FloatTensor(container.y_val)

    n_feat   = X_train.shape[2]
    seq_len  = X_train.shape[1]
    pred_h   = y_train.shape[1]

    train_loader = create_fast_dataloader(X_train, y_train, BATCH_SIZE, shuffle=True)
    val_loader   = create_fast_dataloader(X_val,   y_val,   BATCH_SIZE, shuffle=False)

    model = build_model(params, n_feat, seq_len, pred_h)
    lr    = params.get('learning_rate', 0.001)

    t0 = time.time()
    best_loss = train_depict_model(
        model, train_loader, val_loader, FINAL_EPOCHS, lr,
        patience=12, validation_interval=2, gradient_accumulation=2,
        device=device)
    print(f"      seed={seed:4d}  loss={best_loss:.5f}  {time.time()-t0:.0f}s")

    save_dir = MODEL_SAVE_ROOT / pu / "depict" / "stability"
    save_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = save_dir / f"seed_{seed}.pt"
    torch.save({
        'save_version': '2.0',
        'state_dict': model.state_dict(),
        'n_features': n_feat,
        'seq_length': seq_len,
        'prediction_horizon': pred_h,
        'seed': seed,
        'best_loss': best_loss,
    }, ckpt_path)

    return model


# ── compute feature attribution ──────────────────────────────────────────────
def get_attributions(model, X_test, X_bg):
    """Returns aggregated feature attribution (shape: N x F) for all samples."""
    model.eval()
    all_agg = []
    n = len(X_test)
    bsz = 8
    for start in range(0, n, bsz):
        x_batch = X_test[start:start+bsz].to(device)
        agg, _ = compute_depict_gradient(model, x_batch, X_bg=X_bg)
        all_agg.append(agg.cpu())
    return torch.cat(all_agg, dim=0).numpy()  # (N, F)


# ── main loop ────────────────────────────────────────────────────────────────
def run_stability(datasets=None):
    init_db()

    benchmark_db = REPO_ROOT / "databases" / "results" / "benchmark_results.db"
    conn = sqlite3.connect(benchmark_db)
    all_pus = [r[0] for r in conn.execute(
        "SELECT DISTINCT primary_use FROM prediction_performance ORDER BY primary_use").fetchall()]
    conn.close()

    if datasets:
        all_pus = [p for p in all_pus if p in datasets]

    print(f"\n{'='*70}")
    print(f"STABILITY ANALYSIS  ({len(SEEDS)} seeds × {len(all_pus)} datasets)")
    print(f"Config: {CONFIG_NAME}  |  Epochs: {FINAL_EPOCHS}  |  Seeds: {SEEDS}")
    print(f"{'='*70}\n")

    results = {}   # pu -> {seed -> agg_array (N,F)}

    for pu in all_pus:
        print(f"\n── {pu} ──────────────────────────────────────────")
        params = load_best_params(pu)
        if params is None:
            print(f"  No tuned hyperparams found, using defaults")
            params = {'num_layers': 3, 'hidden_channels': 16, 'dropout': 0.2,
                      'learning_rate': 0.001, 'attention_temperature': 1.0,
                      'l1_lambda': 0.001, 'l2_lambda': 0.001,
                      'dilation_mode': 'exponential', 'feat_attn_hidden': 32,
                      'bias_window_size': 12, 'bias_hidden_dim': 32,
                      'agg_depth': 2, 'agg_hidden_0': 128, 'agg_hidden_1': 128}
            for fi in range(11):
                params[f'kernel_type_feat_{fi}'] = 'gaussian'
            for i in range(3):
                params[f'kernel_size_L{i}'] = 7

        try:
            container = load_dataset(pu)
        except Exception as e:
            print(f"  ERROR loading {pu}: {e}"); continue

        X_test = torch.FloatTensor(container.X_test)
        idx = np.linspace(0, len(X_test)-1, N_ATTR_SAMPLES, dtype=int)
        X_sample = X_test[idx]

        rng = np.random.default_rng(0)
        bg_idx = rng.choice(len(container.X_train),
                             min(N_BACKGROUND, len(container.X_train)), replace=False)
        X_bg = torch.FloatTensor(container.X_train[bg_idx]).to(device)

        seed_attribs = {}

        for seed in SEEDS:
            ckpt = MODEL_SAVE_ROOT / pu / "depict" / "stability" / f"seed_{seed}.pt"

            if ckpt.exists():
                print(f"      seed={seed:4d}  loading existing checkpoint")
                try:
                    ck = torch.load(ckpt, map_location=device, weights_only=False)
                    n_feat  = ck['n_features']
                    seq_len = ck['seq_length']
                    pred_h  = ck['prediction_horizon']
                    model   = build_model(params, n_feat, seq_len, pred_h)
                    model.load_state_dict(ck['state_dict'], strict=False)
                    model.eval()
                except Exception as e:
                    print(f"      ERROR loading ckpt: {e}, retraining")
                    model = train_seed(pu, seed, params, container)
            else:
                model = train_seed(pu, seed, params, container)

            attribs = get_attributions(model, X_sample, X_bg)  # (N_ATTR_SAMPLES, F)
            seed_attribs[seed] = attribs

            del model
            torch.cuda.empty_cache()

        results[pu] = seed_attribs

        # Compute cosine similarity and BC for all seed pairs
        print(f"  Cosine / BC similarities:")
        for sa, sb in combinations(SEEDS, 2):
            if already_done(pu, sa, sb):
                continue
            n = len(seed_attribs[sa])
            cos_vals = [compute_cosine(seed_attribs[sa][i], seed_attribs[sb][i])
                        for i in range(n)]
            bc_vals  = [compute_bc(seed_attribs[sa][i], seed_attribs[sb][i])
                        for i in range(n)]
            cos_mean = float(np.nanmean(cos_vals))
            cos_std  = float(np.nanstd(cos_vals))
            bc_mean  = float(np.nanmean(bc_vals))
            bc_std   = float(np.nanstd(bc_vals))
            save_pair(pu, sa, sb, n, cos_mean, cos_std, bc_mean, bc_std)
            print(f"    seed {sa:4d} vs {sb:4d}: "
                  f"cos={cos_mean:.3f}±{cos_std:.3f}  BC={bc_mean:.3f}±{bc_std:.3f}")

    _generate_outputs()
    print("\nDone!")


# ── generate figures and log ─────────────────────────────────────────────────
def _generate_outputs():
    conn = sqlite3.connect(STABILITY_DB)
    df = pd.read_sql_query("SELECT * FROM seed_stability", conn)
    conn.close()

    if df.empty:
        print("No stability data yet."); return

    # ── aggregate per dataset ──────────────────────────────────────────────
    per_pu = df.groupby('primary_use').agg(
        cos_mean=('cosine_mean', 'mean'),
        cos_std=('cosine_mean', 'std'),
        bc_mean=('bc_mean', 'mean'),
        bc_std=('bc_mean', 'std'),
        n_pairs=('cosine_mean', 'count'),
    ).reset_index()
    per_pu['label'] = per_pu['primary_use'].map(lambda x: DATASET_LABELS.get(x, x))
    per_pu = per_pu.sort_values('primary_use')

    overall_cos_mean = df['cosine_mean'].mean()
    overall_cos_std  = df['cosine_mean'].std()
    overall_bc_mean  = df['bc_mean'].mean()
    overall_bc_std   = df['bc_mean'].std()

    # ── log ───────────────────────────────────────────────────────────────
    log_path = OUT_DIR / "stability_seeds.log"
    lines = []
    lines.append("=" * 88)
    lines.append("EXPLANATION STABILITY ACROSS 5 INDEPENDENT TRAINING RUNS (DEPICT Bias-NoRand)")
    lines.append(f"Seeds: {SEEDS}  |  Config: {CONFIG_NAME}  |  Epochs: {FINAL_EPOCHS}")
    lines.append("Metrics: Cosine Similarity and Bhattacharyya Coefficient (BC)")
    lines.append("         of per-sample feature attribution vectors across seed pairs")
    lines.append("=" * 88)

    lines.append(f"\n{'Dataset':<25} {'Pairs':>6} {'Cosine Mean':>12} {'Cosine Std':>11} "
                 f"{'BC Mean':>9} {'BC Std':>9}")
    lines.append("-" * 75)
    for _, row in per_pu.iterrows():
        lines.append(f"{row['label']:<25} {row['n_pairs']:>6.0f} "
                     f"{row['cos_mean']:>12.4f} {row['cos_std']:>11.4f} "
                     f"{row['bc_mean']:>9.4f} {row['bc_std']:>9.4f}")
    lines.append("-" * 75)
    lines.append(f"{'OVERALL':<25} {len(df):>6} "
                 f"{overall_cos_mean:>12.4f} {overall_cos_std:>11.4f} "
                 f"{overall_bc_mean:>9.4f} {overall_bc_std:>9.4f}")
    lines.append("=" * 88)

    lines.append("\nPer-pair breakdown:")
    for pu, grp in df.groupby('primary_use'):
        lab = DATASET_LABELS.get(pu, pu)
        lines.append(f"\n  {lab}:")
        for _, r in grp.iterrows():
            lines.append(f"    seed {r['seed_a']:4d} vs {r['seed_b']:4d}: "
                         f"cos={r['cosine_mean']:.4f}±{r['cosine_std']:.4f}  "
                         f"BC={r['bc_mean']:.4f}±{r['bc_std']:.4f}  "
                         f"(n={r['n_samples']})")

    with open(log_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print(f"Saved log: {log_path}")

    # ── grouped bar chart: cosine (blue) and BC (orange) per dataset ──────
    fig, ax = plt.subplots(figsize=(16, 8))
    labels  = per_pu['label'].tolist()
    x       = np.arange(len(labels))
    width   = 0.38

    cos_vals = per_pu['cos_mean'].tolist()
    bc_vals  = per_pu['bc_mean'].tolist()

    ax.bar(x - width/2, cos_vals, width,
           color='#2980B9', edgecolor='black', linewidth=1.0,
           alpha=0.88, label='Cosine Similarity')
    ax.bar(x + width/2, bc_vals,  width,
           color='#E67E22', edgecolor='black', linewidth=1.0,
           alpha=0.88, label='Bhattacharyya Coefficient')

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=FONT_SIZE)
    ax.set_ylabel('Attribution Agreement', fontweight='bold', fontsize=FONT_SIZE)
    ax.set_ylim(0, 1.15)
    ax.legend(fontsize=FONT_SIZE - 2, loc='upper center',
              ncol=2, bbox_to_anchor=(0.5, 1.0))
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)
    plt.tight_layout()
    bar_path = OUT_DIR / "stability_bar.pdf"
    fig.savefig(bar_path, format='pdf', dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved bar chart: {bar_path}")

    # ── copy to Manuscript ────────────────────────────────────────────────
    shutil.copy2(bar_path, MANUSCRIPT_DIR / "08.stability_bar.pdf")
    print(f"Copied -> {MANUSCRIPT_DIR / '08.stability_bar.pdf'}")

    # ── print summary ─────────────────────────────────────────────────────
    print("\n" + "=" * 88)
    print("STABILITY SUMMARY")
    print("=" * 88)
    print(f"\n{'Dataset':<25} {'Pairs':>6} {'Cosine Mean':>12} {'Cosine Std':>11} "
          f"{'BC Mean':>9} {'BC Std':>9}")
    print("-" * 75)
    for _, row in per_pu.iterrows():
        print(f"{row['label']:<25} {row['n_pairs']:>6.0f} "
              f"{row['cos_mean']:>12.4f} {row['cos_std']:>11.4f} "
              f"{row['bc_mean']:>9.4f} {row['bc_std']:>9.4f}")
    print("-" * 75)
    print(f"{'OVERALL':<25} {len(df):>6} "
          f"{overall_cos_mean:>12.4f} {overall_cos_std:>11.4f} "
          f"{overall_bc_mean:>9.4f} {overall_bc_std:>9.4f}")
    print("=" * 88)
    print(f"\nOverall: cosine = {overall_cos_mean:.4f} ± {overall_cos_std:.4f}"
          f"   BC = {overall_bc_mean:.4f} ± {overall_bc_std:.4f}")

    return overall_cos_mean, overall_cos_std, overall_bc_mean, overall_bc_std, per_pu


# ── fidelity / reliability per seed ──────────────────────────────────────────
def compute_fidelity_reliability_per_seed():
    """For each dataset x seed, compute fidelity/reliability (per-sample),
    store all 20 values, then run one-way ANOVA per dataset across 5 runs."""
    from xai_final import compute_temporal_fidelity, compute_reliability, compute_depict_gradient
    from scipy import stats as scipy_stats

    FIDELITY_DB = REPO_ROOT / "databases" / "results" / "stability_fidelity.db"

    # Fresh DB with per-sample storage
    conn = sqlite3.connect(FIDELITY_DB)
    conn.execute("""CREATE TABLE IF NOT EXISTS fidelity_samples (
        primary_use   TEXT,
        seed          INTEGER,
        sample_index  INTEGER,
        fidelity      REAL,
        reliability   REAL,
        timestamp     TEXT,
        PRIMARY KEY (primary_use, seed, sample_index))""")
    conn.commit(); conn.close()

    benchmark_db = REPO_ROOT / "databases" / "results" / "benchmark_results.db"
    conn = sqlite3.connect(benchmark_db)
    all_pus = [r[0] for r in conn.execute(
        "SELECT DISTINCT primary_use FROM prediction_performance ORDER BY primary_use").fetchall()]
    conn.close()

    DATASET_LABELS = {
        'cofactor_daily': 'COFACTOR', 'education': 'Education',
        'food': 'Food', 'health': 'Health', 'industrial': 'Industrial',
        'office': 'Office', 'residential': 'Residential',
        'retail': 'Retail', 'unicon': 'UNICON', 'warehouse': 'Warehouse',
    }

    # pu -> seed -> [fid_s0..s19], [rel_s0..s19]
    results = {}

    for pu in all_pus:
        label = DATASET_LABELS.get(pu, pu)
        print(f"\n-- {label} --")
        params = load_best_params(pu)
        if params is None:
            params = {'num_layers': 3, 'hidden_channels': 16, 'dropout': 0.2,
                      'learning_rate': 0.001, 'attention_temperature': 1.0,
                      'l1_lambda': 0.001, 'l2_lambda': 0.001,
                      'dilation_mode': 'exponential', 'feat_attn_hidden': 32,
                      'bias_window_size': 12, 'bias_hidden_dim': 32,
                      'agg_depth': 2, 'agg_hidden_0': 128, 'agg_hidden_1': 128}
            for fi in range(11):
                params[f'kernel_type_feat_{fi}'] = 'gaussian'
            for i in range(3):
                params[f'kernel_size_L{i}'] = 7
        try:
            container = load_dataset(pu)
        except Exception as e:
            print(f"  ERROR: {e}"); continue

        X_test   = torch.FloatTensor(container.X_test)
        idx      = np.linspace(0, len(X_test)-1, N_ATTR_SAMPLES, dtype=int)
        X_sample = X_test[idx]

        rng    = np.random.default_rng(0)
        bg_idx = rng.choice(len(container.X_train),
                             min(N_BACKGROUND, len(container.X_train)), replace=False)
        X_bg   = torch.FloatTensor(container.X_train[bg_idx]).to(device)
        baseline = X_bg.mean(0, keepdim=True)

        seed_results = {}
        for seed in SEEDS:
            # Check if already computed
            conn = sqlite3.connect(FIDELITY_DB)
            n_done = conn.execute(
                "SELECT COUNT(*) FROM fidelity_samples WHERE primary_use=? AND seed=?",
                (pu, seed)).fetchone()[0]
            conn.close()
            if n_done == N_ATTR_SAMPLES:
                # Load from DB
                conn = sqlite3.connect(FIDELITY_DB)
                rows = conn.execute(
                    "SELECT fidelity, reliability FROM fidelity_samples "
                    "WHERE primary_use=? AND seed=? ORDER BY sample_index",
                    (pu, seed)).fetchall()
                conn.close()
                fids = [r[0] for r in rows]
                rels = [r[1] for r in rows]
                print(f"    seed={seed:4d}  loaded from DB  fidelity={np.mean(fids):.3f}  reliability={np.mean(rels):.3f}")
                seed_results[seed] = (fids, rels)
                continue

            ckpt = MODEL_SAVE_ROOT / pu / "depict" / "stability" / f"seed_{seed}.pt"
            if not ckpt.exists():
                print(f"    seed={seed}: checkpoint missing, skipping"); continue
            try:
                ck    = torch.load(ckpt, map_location=device, weights_only=False)
                model = build_model(params, ck['n_features'], ck['seq_length'],
                                    ck['prediction_horizon'])
                model.load_state_dict(ck['state_dict'], strict=False)
                model.eval()
            except Exception as e:
                print(f"    seed={seed}: load error {e}"); continue

            fids, rels = [], []
            for i in range(len(X_sample)):
                x_i = X_sample[i:i+1].to(device)
                _, temp = compute_depict_gradient(model, x_i, X_bg=X_bg)
                fid = compute_temporal_fidelity(model, x_i, temp[0],
                                                baseline=baseline[:, :x_i.shape[1], :])
                def attr_fn(x, _model=model): return compute_depict_gradient(_model, x, X_bg=X_bg)
                rel = compute_reliability(model, x_i, attr_fn, n_runs=5, noise=0.001)
                fids.append(fid); rels.append(rel)

            print(f"    seed={seed:4d}  fidelity={np.mean(fids):.3f}  reliability={np.mean(rels):.3f}")

            # Save all per-sample values
            conn = sqlite3.connect(FIDELITY_DB)
            conn.executemany("""INSERT OR REPLACE INTO fidelity_samples
                (primary_use, seed, sample_index, fidelity, reliability, timestamp)
                VALUES (?,?,?,?,?,?)""",
                [(pu, int(seed), i, float(fids[i]), float(rels[i]),
                  datetime.now().isoformat()) for i in range(len(fids))])
            conn.commit(); conn.close()

            seed_results[seed] = (fids, rels)
            del model; torch.cuda.empty_cache()

        results[pu] = seed_results

    # ── print tables with ANOVA ───────────────────────────────────────────────
    W = 125
    for metric_idx, metric_name in enumerate(['FIDELITY', 'RELIABILITY']):
        print(f"\n\n{'='*W}")
        print(f"PANEL {'AB'[metric_idx]} -- {metric_name} per seed + one-way ANOVA (H0: all run means equal)")
        print(f"{'='*W}")
        print(f"{'Dataset':<14} | {'Run1':>7} {'Run2':>7} {'Run3':>7} {'Run4':>7} {'Run5':>7} | "
              f"{'Mean+/-Std':>13} | {'Min':>6} | {'F':>6} | {'p-value':>9} | {'Sig':>4}")
        print(f"{'-'*W}")

        all_vals = []
        for pu in all_pus:
            label = DATASET_LABELS.get(pu, pu)
            if pu not in results or not results[pu]:
                print(f"{label:<14} | {'N/A':>7} {'N/A':>7} {'N/A':>7} {'N/A':>7} {'N/A':>7} | "
                      f"{'N/A':>13} | {'N/A':>6} | {'N/A':>6} | {'N/A':>9} | {'':>4}")
                continue

            groups = []
            means  = []
            for seed in SEEDS:
                if seed in results[pu]:
                    vals = results[pu][seed][metric_idx]
                    groups.append(vals)
                    means.append(np.mean(vals))
                else:
                    groups.append([float('nan')])
                    means.append(float('nan'))

            valid_groups = [g for g in groups if not np.isnan(g[0])]
            if len(valid_groups) >= 2:
                f_stat, p_val = scipy_stats.f_oneway(*valid_groups)
            else:
                f_stat, p_val = float('nan'), float('nan')

            sig = '****' if p_val < 0.0001 else ('***' if p_val < 0.001 else
                  ('**'  if p_val < 0.01   else ('*'  if p_val < 0.05  else 'n.s.')))

            valid_means = [m for m in means if not np.isnan(m)]
            mean_v = np.mean(valid_means)
            std_v  = np.std(valid_means)
            min_v  = np.min(valid_means)
            all_vals.extend(valid_means)

            means_str = ' '.join([f'{m:>7.3f}' if not np.isnan(m) else f'{"N/A":>7}' for m in means])
            print(f"{label:<14} | {means_str} | {mean_v:>6.3f}+/-{std_v:<4.3f} | {min_v:>6.3f} | "
                  f"{f_stat:>6.2f} | {p_val:>9.4f} | {sig:>4}")

        print(f"{'-'*W}")
        print(f"{'Overall':<14} | {'':>39} | {np.mean(all_vals):>6.3f}+/-{np.std(all_vals):<4.3f} | "
              f"{np.min(all_vals):>6.3f} |")
        print(f"\n  n.s. = p>=0.05 (runs not significantly different); * p<0.05; ** p<0.01")


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--datasets', nargs='+', default=None)
    parser.add_argument('--view', action='store_true')
    parser.add_argument('--fidelity', action='store_true',
                        help='Compute fidelity/reliability per seed and print table')
    args = parser.parse_args()

    if args.view:
        _generate_outputs()
    elif args.fidelity:
        compute_fidelity_reliability_per_seed()
    else:
        run_stability(datasets=args.datasets)
