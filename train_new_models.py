"""
train_new_models.py
===================
Train PatchTST (Nie et al., ICLR 2023) and iTransformer (Liu et al., ICLR 2024)
on all 10 building-type datasets, store results in benchmark_results.db.

Usage
-----
  python train_new_models.py                        # all datasets, both models
  python train_new_models.py --models PatchTST      # one model only
  python train_new_models.py --datasets education   # one dataset only
"""

import sys, argparse, sqlite3, json, time, warnings
from pathlib import Path
import numpy as np
import torch

warnings.filterwarnings('ignore')

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

BENCHMARK_DB = REPO_ROOT / "databases" / "results" / "benchmark_results.db"

from benchmark_runner import TimeSeriesPredictor
from Functions import preprocess

DATASETS = [
    ('cofactor_daily', 'cofactor_daily', 0),
    ('education',      'bdg2',           0),
    ('food',           'bdg2',           0),
    ('health',         'bdg2',           0),
    ('industrial',     'bdg2',           4),
    ('office',         'bdg2',           1),
    ('residential',    'london_hydro',  16),
    ('retail',         'bdg2',           0),
    ('unicon',         'unicon',         1),
    ('warehouse',      'bdg2',           0),
]

NEW_MODELS = ['PatchTST', 'iTransformer']


def already_trained(pu, model_name):
    conn = sqlite3.connect(BENCHMARK_DB)
    r = conn.execute(
        "SELECT COUNT(*) FROM prediction_performance WHERE primary_use=? AND model_name=?",
        (pu, model_name)).fetchone()[0]
    conn.close()
    return r > 0


def train_dataset(pu, src, opt, models_to_train):
    print(f"\n{'='*60}")
    print(f"  Dataset: {pu}")
    print(f"{'='*60}")

    try:
        container = preprocess.load_and_preprocess_data_with_sequences(
            None, pu, opt, scaled=True, scale_type="both", data_source=src)
    except Exception as e:
        print(f"  ERROR loading {pu}: {e}"); return

    predictor = TimeSeriesPredictor(
        container, pu, opt,
        epochs=10, final_epochs=40,
        batch_size=32, force_replace=False,
        smape_threshold=99.0, r2_threshold=-999.0,
        auto_retry_on_poor_performance=False, max_retries=1
    )

    for model_name in models_to_train:
        if already_trained(pu, model_name):
            print(f"  {model_name}: already in DB, skipping")
            continue

        print(f"\n  >> {model_name}")
        try:
            t0 = time.time()
            predictor.optimize_hyperparameters(model_name, n_trials=5)
            predictor.train_best_model(model_name)
            print(f"  {model_name} done in {time.time()-t0:.0f}s")
        except Exception as e:
            print(f"  ERROR training {model_name} on {pu}: {e}")
            import traceback; traceback.print_exc()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--models',   nargs='+', default=NEW_MODELS,
                        choices=NEW_MODELS,
                        help='Models to train (default: all new models)')
    parser.add_argument('--datasets', nargs='+', default=None,
                        help='Datasets to process (default: all 10)')
    args = parser.parse_args()

    datasets = [(pu, src, opt) for pu, src, opt in DATASETS
                if args.datasets is None or pu in args.datasets]

    print(f"\nTraining {args.models} on {len(datasets)} dataset(s)")
    print(f"Benchmark DB: {BENCHMARK_DB}\n")

    for pu, src, opt in datasets:
        train_dataset(pu, src, opt, args.models)

    print("\n\nAll done!")
    print("\nNext step: run XAI evaluation:")
    print("  python xai_final.py --auto")


if __name__ == "__main__":
    main()
