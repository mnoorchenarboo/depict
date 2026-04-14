"""
rerun_counterfactual_100.py
===========================
Re-runs the counterfactual feature-ablation experiment with N_SAMPLES=100
(instead of the original 30) for all 10 datasets.

Only writes to databases/results/counterfactual.db.
Does NOT touch explainability.db, stability_fidelity.db, or any other file.
"""

import sys, io, os, sqlite3, warnings
import numpy as np
import torch
import pandas as pd
from pathlib import Path

# Fix Unicode output on Windows
if sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

warnings.filterwarnings('ignore')

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

from depict_runner import device
from xai_final import compute_depict_gradient, DEPICT_PREDICTION_DB, EPS, HORIZON_IDX, _select_output
from Functions.depict_models import DEPICTModelLoader
from Functions import preprocess

COUNTERFACTUAL_DB = REPO_ROOT / "databases" / "results" / "counterfactual.db"

N_SAMPLES  = 200
TOP_K_PCT  = 0.1

DATASETS = [
    ("cofactor_daily", 0,  "cofactor_daily"),
    ("education",      0,  "bdg2"),
    ("food",           0,  "bdg2"),
    ("health",         0,  "bdg2"),
    ("industrial",     4,  "bdg2"),
    ("office",         1,  "bdg2"),
    ("residential",    16, "london_hydro"),
    ("retail",         0,  "bdg2"),
    ("unicon",         1,  "unicon"),
    ("warehouse",      0,  "bdg2"),
]

CFG_MAP = {
    "Bias-NoRand": "bias_norand",
}


def main():
    loader = DEPICTModelLoader(DEPICT_PREDICTION_DB)

    conn = sqlite3.connect(COUNTERFACTUAL_DB)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS counterfactual (
            primary_use   TEXT,
            config_name   TEXT,
            top_k_pct     REAL,
            n_samples     INTEGER,
            mae_original  REAL,
            mae_ablated   REAL,
            delta_mae     REAL,
            delta_mae_pct REAL,
            timestamp     TEXT,
            PRIMARY KEY (primary_use, config_name, top_k_pct)
        )""")
    conn.commit()

    print(f"\n{'='*70}")
    print(f"COUNTERFACTUAL ABLATION — top-{int(TOP_K_PCT*100)}% masking | N={N_SAMPLES}")
    print(f"{'='*70}")

    for pu, opt, src in DATASETS:
        print(f"\nDataset: {pu}")
        try:
            container = preprocess.load_and_preprocess_data_with_sequences(
                None, pu, opt, scaled=True, scale_type="both", data_source=src)
            X_test = torch.FloatTensor(container.X_test).to(device)
            y_test = torch.FloatTensor(container.y_test).to(device)
        except Exception as e:
            print(f"  Data load failed: {e} — skipping"); continue

        n_test = len(X_test)
        n_s    = min(N_SAMPLES, n_test)
        np.random.seed(42)
        s_idx  = np.random.choice(n_test, n_s, replace=False)
        X_bg_mean = X_test.mean(dim=0, keepdim=True)

        model_path = REPO_ROOT / "results" / pu / "depict" / "bias_norand" / "bias_norand.pt"
        if not model_path.exists():
            print(f"  Model not found — skipping"); continue

        model = loader.load_model(str(model_path), "Bias-NoRand", device)
        if model is None:
            print(f"  Model load failed — skipping"); continue
        model.eval()

        mae_orig_list, mae_abl_list = [], []
        for idx in s_idx:
            x = X_test[idx:idx+1]
            y = y_test[idx, 0, 0].item()

            with torch.no_grad():
                pred_orig = _select_output(model(x)).item()

            try:
                agg, temp = model.get_feature_attributions(
                    x, horizon_idx=HORIZON_IDX, return_temporal=True)
                temp_attr = temp[0]
            except Exception:
                _, temp_full = compute_depict_gradient(model, x, X_bg=X_bg_mean)
                temp_attr = temp_full[0]

            T_, F_ = temp_attr.shape
            flat   = temp_attr.detach().cpu().numpy().flatten()
            k      = max(1, int(len(flat) * TOP_K_PCT))
            top_k  = np.argpartition(flat, -k)[-k:]

            x_abl = x.clone()
            for ri in top_k:
                x_abl[0, ri // F_, ri % F_] = X_bg_mean[0, ri // F_, ri % F_]

            with torch.no_grad():
                pred_abl = _select_output(model(x_abl)).item()

            mae_orig_list.append(abs(pred_orig - y))
            mae_abl_list.append(abs(pred_abl  - y))

        mae_orig  = float(np.mean(mae_orig_list))
        mae_abl   = float(np.mean(mae_abl_list))
        delta     = mae_abl - mae_orig
        delta_pct = (delta / (mae_orig + EPS)) * 100

        print(f"  MAE_orig={mae_orig:.4f}  MAE_ablated={mae_abl:.4f}  "
              f"delta={delta:+.4f}  ({delta_pct:+.1f}%)  [n={n_s}]")

        conn.execute(
            "INSERT OR REPLACE INTO counterfactual VALUES (?,?,?,?,?,?,?,?,?)",
            (pu, "Bias-NoRand", TOP_K_PCT, n_s, mae_orig, mae_abl,
             delta, delta_pct, pd.Timestamp.now().isoformat()))
        conn.commit()
        del model
        torch.cuda.empty_cache()

    conn.close()
    print(f"\n{'='*70}")
    print("Done. Results saved to counterfactual.db.")

    # Print summary
    conn2 = sqlite3.connect(COUNTERFACTUAL_DB)
    df = pd.read_sql_query(
        "SELECT primary_use, n_samples, mae_original, mae_ablated, delta_mae_pct "
        "FROM counterfactual WHERE config_name='Bias-NoRand' ORDER BY primary_use", conn2)
    conn2.close()
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
