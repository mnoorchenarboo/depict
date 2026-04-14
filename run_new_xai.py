"""
run_new_xai.py
==============
Compute XAI metrics (fidelity, reliability, time) ONLY for PatchTST and
iTransformer, reusing the sample/background indices already stored in the
explainability DB.  Leaves all existing rows untouched.

Usage
-----
  python run_new_xai.py                          # all datasets
  python run_new_xai.py --datasets education     # one dataset
"""

import sys, argparse, sqlite3, time, warnings
from pathlib import Path
import numpy as np
import torch

warnings.filterwarnings('ignore')

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

from xai_final import (
    ExplainabilityRunner,
    ExplainabilityDatabase,
    compute_patchtst_gradient,
    compute_itransformer_gradient,
    compute_temporal_fidelity,
    compute_reliability,
    DEPICT_EXPLAINABILITY_DB,
    BENCHMARK_DB,
)
from Functions.benchmark_models import BenchmarkModelLoader

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def run_new_models(datasets=None):
    db             = ExplainabilityDatabase()
    bench_loader   = BenchmarkModelLoader(BENCHMARK_DB)
    runner         = ExplainabilityRunner()

    # Datasets available in benchmark DB
    conn = sqlite3.connect(BENCHMARK_DB)
    avail = conn.execute(
        "SELECT DISTINCT primary_use, option_number FROM prediction_performance "
        "ORDER BY primary_use"
    ).fetchall()
    conn.close()

    if datasets:
        avail = [(pu, opt) for pu, opt in avail if pu in datasets]

    # Remove duplicates keeping the first occurrence per primary_use
    seen = set()
    avail_dedup = []
    for pu, opt in avail:
        if pu not in seen:
            seen.add(pu)
            avail_dedup.append((pu, opt))
    avail = avail_dedup

    print(f"\n{'='*65}")
    print(f"XAI evaluation: PatchTST-Gradient + iTransformer-Gradient")
    print(f"Datasets: {len(avail)}")
    print(f"{'='*65}\n")

    for pu, opt in avail:
        print(f"\n── {pu} ──────────────────────────────────────")

        # Load data
        try:
            container = runner._load_data(pu, opt)
        except Exception as e:
            print(f"  ERROR loading data: {e}"); continue

        X_test = torch.FloatTensor(container.X_test).to(device)

        # Reuse existing sample/background indices
        s_idx, b_idx = db.get_indices(pu)
        if s_idx is None:
            print(f"  No existing indices — generating new ones")
            cfg    = db.load_config()
            n_s    = min(cfg["n_samples"], len(X_test))
            s_idx  = np.random.choice(len(X_test), n_s, replace=False)
            avail_bg = np.setdiff1d(np.arange(len(X_test)), s_idx)
            n_bg   = min(cfg["n_background"], len(avail_bg))
            b_idx  = np.random.choice(avail_bg, n_bg, replace=False)
            db.save_indices(pu, opt, s_idx, b_idx)

        s_idx = s_idx[s_idx < len(X_test)]
        b_idx = b_idx[b_idx < len(X_test)]
        X_bg  = X_test[b_idx]

        n_pert = db.load_config().get("n_perturbations", 200)

        # Available benchmark models for this dataset
        available_models = bench_loader.get_available_models(pu)

        for model_name, method_name, intrinsic_fn in [
            ("PatchTST",     "PatchTST-Gradient",     compute_patchtst_gradient),
            ("iTransformer", "iTransformer-Gradient",  compute_itransformer_gradient),
        ]:
            # Find checkpoint
            model_path = next(
                (mp for mn, mp, r2, sm in available_models if mn == model_name), None)
            if model_path is None:
                print(f"  {model_name}: checkpoint not found, skipping"); continue

            model = bench_loader.load_model(model_path, model_name, device=str(device))
            if model is None:
                print(f"  {model_name}: failed to load, skipping"); continue

            print(f"\n  ── {method_name} ──")
            fids, rels, times = [], [], []

            for idx in s_idx:
                x = X_test[idx:idx+1]
                t0 = time.time()

                try:
                    agg, temp = intrinsic_fn(model, x, X_bg=X_bg)
                except Exception as e:
                    print(f"    ERROR at idx={idx}: {e}"); continue

                elapsed = (time.time() - t0) * 1000.0
                baseline = runner._baseline(x, X_bg)
                fid = compute_temporal_fidelity(model, x, temp[0], baseline=baseline)
                rel = compute_reliability(
                    model, x, lambda xx: intrinsic_fn(model, xx, X_bg=X_bg))

                db.save_result(
                    pu, method_name, model_name, int(idx),
                    temp[0], agg[0], fid, rel, elapsed,
                    bc=None, cosine=None)

                fids.append(fid); rels.append(rel); times.append(elapsed)

            if fids:
                print(f"  Fid={np.mean(fids):.4f}  Rel={np.mean(rels):.4f}  "
                      f"Time={np.mean(times):.1f}ms  (n={len(fids)})")

            del model
            torch.cuda.empty_cache()

    print("\n\nDone!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--datasets', nargs='+', default=None)
    args = parser.parse_args()
    run_new_models(datasets=args.datasets)
