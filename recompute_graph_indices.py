"""
recompute_graph_indices.py
==========================
Recomputes temporal_fidelity and reliability for the fully-trained
DEPICT-Bias-NoRand-Gradient model using exactly sample indices 0-19
(same indices as the stability table) for ALL datasets.

Inserts/replaces these rows in explainability.db, then regenerates figures.

No model retraining needed — loads existing bias_norand.pt files.
"""

import sys, os, io, sqlite3, json, time, warnings
from pathlib import Path
import numpy as np
import torch

# Fix Unicode output on Windows
if sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

warnings.filterwarnings('ignore')

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

XAI_DB    = REPO_ROOT / "databases" / "results" / "explainability.db"
RESULTS   = REPO_ROOT / "results"

SAMPLE_INDICES = list(range(20))   # 0..19, same as stability table
N_BACKGROUND   = 50
METHOD_NAME    = "DEPICT-Bias-NoRand-Gradient"
CONFIG_NAME    = "Bias-NoRand"

DATASETS = [
    "cofactor_daily", "education", "food", "health",
    "industrial", "office", "residential", "retail",
    "unicon", "warehouse",
]

# Option numbers per dataset (from sample_indices table in explainability.db)
DATASET_OPTIONS = {
    "cofactor_daily": 0,
    "education":      0,
    "food":           0,
    "health":         0,
    "industrial":     4,
    "office":         1,
    "residential":   16,
    "retail":         0,
    "unicon":         1,
    "warehouse":      0,
}

from depict_runner import device
from xai_final import (
    compute_temporal_fidelity, compute_reliability,
    compute_depict_gradient,
)
from Functions.depict_models import DEPICTModelLoader
from xai_final import DEPICT_PREDICTION_DB
from Functions import preprocess


def load_data(pu):
    src = {"cofactor_daily": "cofactor_daily",
           "unicon": "unicon",
           "residential": "london_hydro"}.get(pu, "bdg2")
    opt = DATASET_OPTIONS.get(pu, 0)
    return preprocess.load_and_preprocess_data_with_sequences(
        None, pu, opt, scaled=True, scale_type="both", data_source=src)


def save_result(conn, pu, s_idx, temp_attr, agg_attr,
                fidelity, reliability, time_ms):
    conn.execute("""
        INSERT OR REPLACE INTO results
        (primary_use, method_name, config_name, sample_index,
         temporal_importance_json, aggregated_importance_json,
         temporal_fidelity, reliability, time_ms, timestamp)
        VALUES (?,?,?,?,?,?,?,?,?,datetime('now'))
    """, (pu, METHOD_NAME, CONFIG_NAME, int(s_idx),
          json.dumps(temp_attr.tolist() if hasattr(temp_attr, 'tolist') else temp_attr),
          json.dumps(agg_attr.tolist() if hasattr(agg_attr, 'tolist') else agg_attr),
          float(fidelity), float(reliability), float(time_ms)))


def main():
    loader = DEPICTModelLoader(DEPICT_PREDICTION_DB)
    conn   = sqlite3.connect(XAI_DB)
    conn.execute("PRAGMA journal_mode=WAL")

    for pu in DATASETS:
        print(f"\n{'='*60}")
        print(f"Dataset: {pu}")

        # --- load model ---
        model_path = RESULTS / pu / "depict" / "bias_norand" / "bias_norand.pt"
        if not model_path.exists():
            print(f"  ⚠️  Model not found: {model_path} — skipping")
            continue
        model = loader.load_model(str(model_path), CONFIG_NAME, device)
        if model is None:
            print(f"  ⚠️  Failed to load model — skipping"); continue
        model.eval()

        # --- load test data ---
        try:
            container = load_data(pu)
            X_test = torch.FloatTensor(container.X_test).to(device)
        except Exception as e:
            print(f"  ⚠️  Data load failed: {e} — skipping"); continue

        n_test = len(X_test)
        s_idx  = [i for i in SAMPLE_INDICES if i < n_test]
        bg_pool = [i for i in range(n_test) if i not in s_idx]
        b_idx  = np.random.choice(bg_pool,
                                   min(N_BACKGROUND, len(bg_pool)),
                                   replace=False)
        X_bg   = X_test[b_idx]
        baseline = X_bg.mean(dim=0, keepdim=True)

        print(f"  Test samples: {n_test} | Using indices: {s_idx[:5]}...{s_idx[-1]} ({len(s_idx)} total)")
        print(f"  Background: {len(b_idx)} samples")

        fids, rels, times = [], [], []

        for idx in s_idx:
            x = X_test[idx:idx+1]
            t0 = time.time()

            # gradient attribution
            agg, temp = compute_depict_gradient(model, x, X_bg=X_bg)

            # fidelity & reliability
            fid = compute_temporal_fidelity(model, x, temp[0], baseline=baseline)
            rel = compute_reliability(
                model, x,
                lambda xx: compute_depict_gradient(model, xx),
                n_runs=5, noise=0.001
            )
            elapsed = (time.time() - t0) * 1000.0

            save_result(conn, pu, idx, temp[0], agg[0], fid, rel, elapsed)
            fids.append(fid); rels.append(rel); times.append(elapsed)
            print(f"    idx={idx:4d}  fid={fid:.4f}  rel={rel:.4f}  {elapsed:.1f}ms")

        conn.commit()
        print(f"  ✅ Mean fid={np.mean(fids):.4f}  rel={np.mean(rels):.4f}  "
              f"time={np.mean(times):.1f}ms")

    conn.close()
    print("\n✅ Done. Run generate_xai_figures.py to regenerate figures.")


if __name__ == "__main__":
    main()
