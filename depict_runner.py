"""
Name of this file: depict_runner.py
DEPICT Prediction Runner - Maximum Speed Optimized
====================================================
Clean bias network + maximum Optuna parallelization + speed optimizations
FIXED: Handles inf trials and training failures gracefully
"""

import numpy as np
import pandas as pd
import sqlite3
import time
import json
import os
import multiprocessing as mp
from datetime import datetime
from pathlib import Path
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from torch.cuda.amp import autocast, GradScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import optuna
from optuna.samplers import TPESampler

import warnings
warnings.filterwarnings('ignore')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

# ============================================================================
# 📁 PATHS
# ============================================================================
REPO_ROOT = Path(__file__).resolve().parent
DB_ROOT = REPO_ROOT / "databases"
RAW_DIR = DB_ROOT / "raw"
DB_RESULTS_DIR = DB_ROOT / "results"

RAW_DIR.mkdir(parents=True, exist_ok=True)
DB_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

ENERGY_DB = RAW_DIR / "energy_data.db"
COFACTOR_DB = RAW_DIR / "cofactor_buildings.db"
CHALLENGER_DB = RAW_DIR / "challenger_building.db"
UNICON_DB = RAW_DIR / "unicon_energy.db"

BENCHMARK_DB = DB_RESULTS_DIR / "benchmark_results.db"
DEPICT_PREDICTION_DB = DB_RESULTS_DIR / "depict_prediction.db"

from Functions.depict_models import DEPICTModel

# ============================================================================
# 🔧 CONFIGURATIONS
# ============================================================================
DEPICT_CONFIGURATIONS = [
    {'use_network_bias': False, 'use_random_kernels': False, 'name': 'NoBias-NoRand'},
    {'use_network_bias': False, 'use_random_kernels': True,  'name': 'NoBias-Rand'},
    {'use_network_bias': True,  'use_random_kernels': False, 'name': 'Bias-NoRand'},
    {'use_network_bias': True,  'use_random_kernels': True,  'name': 'Bias-Rand'},
]

_BIAS_TO_NOBIAS = {
    'Bias-NoRand': 'NoBias-NoRand',
    'Bias-Rand':   'NoBias-Rand',
}


# ============================================================================
# 📏 METRICS
# ============================================================================

def calculate_metrics(y_true, y_pred):
    """📏 Calculate prediction metrics."""
    y_true = y_true.cpu().numpy() if torch.is_tensor(y_true) else np.array(y_true)
    y_pred = y_pred.cpu().numpy() if torch.is_tensor(y_pred) else np.array(y_pred)
    y_true_flat, y_pred_flat = y_true.flatten(), y_pred.flatten()
    mask = np.isfinite(y_true_flat) & np.isfinite(y_pred_flat)
    yt, yp = y_true_flat[mask], y_pred_flat[mask]
    if len(yt) == 0:
        return {'MSE': 0.0, 'MAE': 0.0, 'R2': 0.0, 'MAPE': 0.0, 'SMAPE': 0.0}
    return {
        'MSE': float(mean_squared_error(yt, yp)),
        'MAE': float(mean_absolute_error(yt, yp)),
        'R2': float(r2_score(yt, yp)),
        'MAPE': float(np.mean(np.abs((yt - yp) / (np.abs(yt) + 1e-8))) * 100),
        'SMAPE': float(np.mean(2 * np.abs(yt - yp) / (np.abs(yt) + np.abs(yp) + 1e-8)) * 100),
    }


# ============================================================================
# 🛡️ DATA VALIDATION
# ============================================================================

def validate_data(X, y, name="data"):
    """Check for NaN/inf in data."""
    if torch.isnan(X).any() or torch.isinf(X).any():
        print(f"    ⚠️ WARNING: {name} X contains NaN/inf values!")
        return False
    if torch.isnan(y).any() or torch.isinf(y).any():
        print(f"    ⚠️ WARNING: {name} y contains NaN/inf values!")
        return False
    return True


# ============================================================================
# 🚀 SPEED OPTIMIZATION UTILITIES
# ============================================================================

def create_fast_dataloader(X, y, batch_size, shuffle=True, num_workers=None, for_optuna=False):
    """
    Create optimized DataLoader with parallel loading and pinned memory.
    
    Args:
        for_optuna: If True, disable workers to avoid multiprocessing conflicts
                    with parallel Optuna trials
    """
    if num_workers is None:
        if for_optuna:
            # Disable workers when using parallel Optuna to avoid conflicts
            num_workers = 0
        else:
            # Use multiple workers for datasets > 1000 samples
            num_workers = min(4, mp.cpu_count() // 2) if len(X) > 1000 else 0
    
    dataset = TensorDataset(X, y)
    
    # Pin memory only if tensors are on CPU (can't pin CUDA tensors)
    use_pin_memory = torch.cuda.is_available() and not for_optuna and not X.is_cuda
    
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
        persistent_workers=num_workers > 0 and not for_optuna,
        prefetch_factor=2 if num_workers > 0 and not for_optuna else None,
        drop_last=shuffle
    )
    
    return loader


def compile_model_if_available(model, device):
    """
    Use torch.compile() for 20-30% speedup on PyTorch 2.0+.
    Falls back to non-compiled model if compilation fails or Triton is unavailable.
    """
    # Skip compilation on Windows as Triton often doesn't work
    import platform
    if platform.system() == 'Windows':
        return model
    
    if hasattr(torch, 'compile') and device.type == 'cuda':
        try:
            compiled_model = torch.compile(
                model, 
                mode="reduce-overhead",
                fullgraph=False
            )
            # Test the compiled model with a dummy input to catch Triton errors
            dummy_input = torch.randn(1, model.input_length, model.num_features).to(device)
            _ = compiled_model(dummy_input)
            return compiled_model
        except Exception as e:
            print(f"    ⚠️ Model compilation failed ({type(e).__name__}), using eager mode")
            return model
    return model


# ============================================================================
# 🗄️ DATABASE MANAGER
# ============================================================================

class DEPICTPredictionDatabase:
    """🗄️ Database manager for DEPICT prediction results."""

    def __init__(self, db_path=DEPICT_PREDICTION_DB):
        self.db_path = db_path
        self._init_database()

    def _init_database(self):
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute('''CREATE TABLE IF NOT EXISTS hyperparameter_optimization (
            primary_use TEXT, config_name TEXT, option_number INTEGER,
            best_hyperparameters TEXT, best_value REAL, optimization_time REAL,
            n_trials INTEGER, optuna_db_path TEXT, timestamp TEXT,
            PRIMARY KEY (primary_use, config_name))''')
        c.execute('''CREATE TABLE IF NOT EXISTS prediction_performance (
            primary_use TEXT, config_name TEXT, option_number INTEGER,
            mse REAL, mae REAL, r2 REAL, mape REAL, smape REAL,
            n_parameters INTEGER, training_time REAL, model_path TEXT,
            true_values_json TEXT, predicted_values_json TEXT,
            retry_count INTEGER DEFAULT 0, timestamp TEXT,
            PRIMARY KEY (primary_use, config_name))''')
        c.execute('''CREATE TABLE IF NOT EXISTS user_configuration (
            config_id INTEGER PRIMARY KEY CHECK (config_id = 1),
            smape_threshold REAL DEFAULT 15.0,
            r2_threshold REAL DEFAULT 0.20,
            n_trials INTEGER DEFAULT 50,
            epochs INTEGER DEFAULT 10,
            final_epochs INTEGER DEFAULT 50,
            batch_size INTEGER DEFAULT 64,
            max_retries INTEGER DEFAULT 3,
            hidden_channels INTEGER DEFAULT 16,
            num_layers INTEGER DEFAULT 3,
            run_hyperopt INTEGER DEFAULT 1,
            validation_interval INTEGER DEFAULT 2,
            optuna_fresh_start INTEGER DEFAULT 1,
            bias_window_size INTEGER DEFAULT 12,
            bias_hidden_dim INTEGER DEFAULT 32,
            bias_penalty_weight REAL DEFAULT 0.01,
            max_params INTEGER DEFAULT 0,
            paired_ablation INTEGER DEFAULT 1,
            gradient_accumulation INTEGER DEFAULT 2,
            num_optuna_jobs INTEGER DEFAULT 4,
            last_updated TEXT)''')
        conn.commit()
        conn.close()
        print(f"✅ Prediction database initialized: {self.db_path}")

    def get_available_primary_uses(self):
        conn = sqlite3.connect(BENCHMARK_DB)
        c = conn.cursor()
        c.execute('SELECT DISTINCT primary_use, option_number FROM prediction_performance ORDER BY primary_use')
        results = c.fetchall()
        conn.close()
        return results

    def load_user_config(self):
        """⚙️ Load configuration."""
        default = {
            'smape_threshold': 30.0, 'r2_threshold': 0.40, 'n_trials': 10,
            'epochs': 10, 'final_epochs': 50, 'batch_size': 64,
            'max_retries': 2, 'hidden_channels': 16, 'num_layers': 3,
            'run_hyperopt': True, 'validation_interval': 2,
            'optuna_fresh_start': True, 'bias_window_size': 12,
            'bias_hidden_dim': 32, 'bias_penalty_weight': 0.01,
            'max_params': 0, 'paired_ablation': True,
            'gradient_accumulation': 2,
            'num_optuna_jobs': min(4, max(1, mp.cpu_count() - 2)),
        }
        try:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            c = conn.cursor()
            c.execute('SELECT * FROM user_configuration WHERE config_id = 1')
            r = c.fetchone()
            conn.close()
            if r:
                keys = r.keys()
                def _get(k, cast=float):
                    val = r[k] if k in keys and r[k] is not None else default.get(k)
                    if val is None:
                        return default.get(k)
                    # Handle string values that might have text (like num_optuna_jobs)
                    if cast == int and isinstance(val, str):
                        try:
                            val = int(val.split()[0])  # Extract number from "4 (warning text)"
                        except (ValueError, IndexError):
                            val = default.get(k)
                    return cast(val)
                return {
                    'smape_threshold': _get('smape_threshold'),
                    'r2_threshold': _get('r2_threshold'),
                    'n_trials': _get('n_trials', int),
                    'epochs': _get('epochs', int),
                    'final_epochs': _get('final_epochs', int),
                    'batch_size': _get('batch_size', int),
                    'max_retries': _get('max_retries', int),
                    'hidden_channels': _get('hidden_channels', int),
                    'num_layers': _get('num_layers', int),
                    'run_hyperopt': bool(_get('run_hyperopt', int)),
                    'validation_interval': _get('validation_interval', int),
                    'optuna_fresh_start': bool(_get('optuna_fresh_start', int)),
                    'bias_window_size': _get('bias_window_size', int),
                    'bias_hidden_dim': _get('bias_hidden_dim', int),
                    'bias_penalty_weight': _get('bias_penalty_weight'),
                    'max_params': _get('max_params', int),
                    'paired_ablation': bool(_get('paired_ablation', int)),
                    'gradient_accumulation': _get('gradient_accumulation', int),
                    'num_optuna_jobs': _get('num_optuna_jobs', int),
                }
        except Exception:
            pass
        return default

    def save_user_config(self, config):
        """💾 Save configuration."""
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute('''INSERT OR REPLACE INTO user_configuration
            (config_id, smape_threshold, r2_threshold, n_trials, epochs, final_epochs,
             batch_size, max_retries, hidden_channels, num_layers, run_hyperopt,
             validation_interval, optuna_fresh_start, bias_window_size, bias_hidden_dim,
             bias_penalty_weight,
             max_params, paired_ablation, gradient_accumulation, num_optuna_jobs, last_updated)
            VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)''',
            (config['smape_threshold'], config['r2_threshold'], config['n_trials'],
             config['epochs'], config['final_epochs'], config['batch_size'],
             config['max_retries'], config['hidden_channels'], config['num_layers'],
             int(config.get('run_hyperopt', False)), config.get('validation_interval', 2),
             int(config.get('optuna_fresh_start', True)),
             int(config.get('bias_window_size', 12)),
             int(config.get('bias_hidden_dim', 32)),
             config.get('bias_penalty_weight', 0.01),
             int(config.get('max_params', 0)),
             int(config.get('paired_ablation', True)),
             int(config.get('gradient_accumulation', 2)),
             int(config.get('num_optuna_jobs', 4)),
             datetime.now().isoformat()))
        conn.commit()
        conn.close()

    def save_hyperparameters(self, primary_use, config_name, option_number, params,
                            best_value, n_trials, opt_time, optuna_db_path=None):
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute('''INSERT OR REPLACE INTO hyperparameter_optimization
            (primary_use, config_name, option_number, best_hyperparameters, best_value,
             optimization_time, n_trials, optuna_db_path, timestamp)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)''',
            (primary_use, config_name, option_number, json.dumps(params), float(best_value),
             float(opt_time), n_trials, str(optuna_db_path) if optuna_db_path else None,
             datetime.now().isoformat()))
        conn.commit()
        conn.close()

    def save_prediction_performance(self, primary_use, config_name, option_number, metrics,
                                   training_time, n_params, model_path, y_true, y_pred, retry_count=0):
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        if hasattr(y_true, 'cpu'): y_true = y_true.cpu().numpy()
        if hasattr(y_pred, 'cpu'): y_pred = y_pred.cpu().numpy()
        c.execute('''INSERT OR REPLACE INTO prediction_performance
            (primary_use, config_name, option_number, mse, mae, r2, mape, smape,
             n_parameters, training_time, model_path, true_values_json, predicted_values_json,
             retry_count, timestamp) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)''',
            (primary_use, config_name, option_number,
             float(metrics.get('MSE', 0)), float(metrics.get('MAE', 0)),
             float(metrics.get('R2', 0)), float(metrics.get('MAPE', 0)),
             float(metrics.get('SMAPE', 0)), int(n_params), float(training_time),
             str(model_path), json.dumps(y_true.flatten().tolist()),
             json.dumps(y_pred.flatten().tolist()), retry_count,
             datetime.now().isoformat()))
        conn.commit()
        conn.close()

    def load_hyperparameters(self, primary_use, config_name):
        """📂 Load previously saved hyperparameters."""
        try:
            conn = sqlite3.connect(self.db_path)
            c = conn.cursor()
            c.execute(
                'SELECT best_hyperparameters FROM hyperparameter_optimization '
                'WHERE primary_use = ? AND config_name = ?',
                (primary_use, config_name))
            row = c.fetchone()
            conn.close()
            if row:
                return json.loads(row[0])
        except Exception:
            pass
        return None

    def delete_existing_results(self, primary_use, config_name):
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute('DELETE FROM prediction_performance WHERE primary_use = ? AND config_name = ?',
                  (primary_use, config_name))
        c.execute('DELETE FROM hyperparameter_optimization WHERE primary_use = ? AND config_name = ?',
                  (primary_use, config_name))
        deleted = c.rowcount
        conn.commit()
        conn.close()
        return deleted

    def check_existing_results(self, primary_use, config_name):
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute('SELECT COUNT(*) FROM prediction_performance WHERE primary_use = ? AND config_name = ?',
                  (primary_use, config_name))
        has = c.fetchone()[0] > 0
        conn.close()
        return has


# ============================================================================
# 🔬 HYPERPARAMETER OPTIMIZATION - PARALLEL OPTUNA (FIXED)
# ============================================================================

class DEPICTHyperoptimizer:
    """🔬 Hyperparameter optimizer with maximum parallelization."""

    def __init__(self, n_features, seq_length, pred_horizon, train_loader, val_loader,
                 use_network_bias, use_random_kernels, epochs=10, device='cpu',
                 study_name=None, storage_path=None, validation_interval=2,
                 fresh_start=True, optuna_objective='mse', max_params=500_000,
                 locked_pattern_params=None, config=None, n_jobs=1):
        self.n_features = n_features
        self.seq_length = seq_length
        self.pred_horizon = pred_horizon
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.use_network_bias = use_network_bias
        self.use_random_kernels = use_random_kernels
        self.optuna_objective = str(optuna_objective).lower().strip()
        self.epochs = epochs
        self.device = device
        self.study_name = study_name
        self.storage_path = storage_path
        self.validation_interval = validation_interval
        self.fresh_start = fresh_start
        self.max_params = max_params
        self.locked_pattern_params = locked_pattern_params
        self.config = config or {}
        self.use_amp = torch.cuda.is_available() and device.type == 'cuda'
        self.gradient_accumulation = config.get('gradient_accumulation', 2)
        self.n_jobs = n_jobs  # Store for error handling

    def objective(self, trial):
        """Optuna objective function with robust error handling."""
        model = None
        try:
            # Sample hyperparameters
            if self.locked_pattern_params is not None:
                lp = self.locked_pattern_params
                hc = lp.get('hidden_channels', 16)
                nl = lp.get('num_layers', 3)
                dr = lp.get('dropout', 0.2)
                lr = lp.get('learning_rate', 0.001)
                at = lp.get('attention_temperature', 1.0)
                l1 = lp.get('l1_lambda', 0.001)
                l2 = lp.get('l2_lambda', 0.001)
                feat_attn_hidden = lp.get('feat_attn_hidden', 32)
                dilation_mode = lp.get('dilation_mode', 'exponential')
                agg_depth = lp.get('agg_depth', 2)
                agg_hidden = tuple([lp.get(f'agg_hidden_{i}', 128) for i in range(agg_depth)])
                kernel_sizes = [lp.get(f'kernel_size_L{i}', 7) for i in range(nl)]
                if self.use_random_kernels:
                    kernel_types = ['random'] * self.n_features
                else:
                    kernel_types = [lp.get(f'kernel_type_feat_{fi}', 'gaussian')
                                    for fi in range(self.n_features)]
            else:
                # More conservative sampling for stability
                hc = trial.suggest_categorical('hidden_channels', [8, 16, 32])
                nl = trial.suggest_int('num_layers', 2, 4)
                dr = trial.suggest_float('dropout', 0.1, 0.3)
                lr = trial.suggest_float('learning_rate', 1e-4, 1e-2, log=True)
                at = trial.suggest_float('attention_temperature', 0.8, 1.5)
                l1 = trial.suggest_float('l1_lambda', 1e-5, 1e-3, log=True)
                l2 = trial.suggest_float('l2_lambda', 1e-5, 1e-3, log=True)
                feat_attn_hidden = trial.suggest_categorical('feat_attn_hidden', [16, 32])
                dilation_mode = trial.suggest_categorical('dilation_mode',
                                                          ['linear', 'exponential'])
                if self.use_random_kernels:
                    kernel_types = ['random'] * self.n_features
                else:
                    available = ['gaussian', 'derivative', 'periodic', 'spike', 
                               'mexican_hat', 'lowpass']
                    kernel_types = [trial.suggest_categorical(f'kernel_type_feat_{fi}', available)
                                    for fi in range(self.n_features)]
                kernel_sizes = [trial.suggest_categorical(f'kernel_size_L{i}', [3, 5, 7, 9])
                                for i in range(nl)]
                agg_depth = trial.suggest_int('agg_depth', 1, 2)
                agg_hidden = tuple([trial.suggest_categorical(f'agg_hidden_{i}', [64, 128])
                                    for i in range(agg_depth)])

            # Bias network hyperparameters
            if self.use_network_bias:
                bias_window = trial.suggest_int('bias_window_size', 6, 18)
                bias_hidden = trial.suggest_categorical('bias_hidden_dim', [16, 32])
            else:
                bias_window = self.config.get('bias_window_size', 12)
                bias_hidden = self.config.get('bias_hidden_dim', 32)

            # Create model
            try:
                model = DEPICTModel(
                    self.n_features, self.seq_length, self.pred_horizon,
                    kernel_types=kernel_types, kernel_sizes=kernel_sizes,
                    hidden_channels=hc, num_layers=nl, dropout=dr,
                    feat_attn_hidden=feat_attn_hidden, aggregation_hidden=agg_hidden,
                    attention_temperature=at, use_adaptive_bias=self.use_network_bias,
                    bias_window_size=bias_window, bias_hidden_dim=bias_hidden,
                    bias_dropout=dr,
                    bias_penalty_weight=self.config.get('bias_penalty_weight', 0.01),
                    use_random_kernels=self.use_random_kernels,
                    l1_lambda=l1, l2_lambda=l2, dilation_mode=dilation_mode,
                ).to(self.device)

                n_params = model.count_parameters()
                
                # Check parameter limit
                if self.max_params and self.max_params > 0 and n_params > self.max_params:
                    if trial.number < 3:
                        print(f"      ⚠️ Trial {trial.number}: {n_params:,} params > {self.max_params:,} limit")
                    del model
                    torch.cuda.empty_cache()
                    return float('inf')
                
                if trial.number < 3:
                    print(f"      ℹ️ Trial {trial.number}: {n_params:,} parameters, lr={lr:.6f}")

            except Exception as e:
                print(f"      ❌ Trial {trial.number} model creation failed: {e}")
                if model is not None:
                    del model
                torch.cuda.empty_cache()
                return float('inf')

            # Initialize optimizer with more conservative settings
            if self.use_amp and hasattr(torch.optim.AdamW, '__dict__') and 'fused' in str(torch.optim.AdamW.__init__.__code__.co_varnames):
                optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5, fused=True)
            else:
                optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
            
            criterion = nn.MSELoss()
            scaler = GradScaler() if self.use_amp else None

            best_val = float('inf')
            patience_ctr = 0
            grad_accum = self.gradient_accumulation
            nan_count = 0
            max_nans = 5  # Allow some NaNs before failing

            for epoch in range(self.epochs):
                model.train()
                optimizer.zero_grad(set_to_none=True)
                epoch_loss = 0.0
                batch_count = 0
                
                for batch_idx, (bx, by) in enumerate(self.train_loader):
                    try:
                        bx, by = bx.to(self.device, non_blocking=True), by.to(self.device, non_blocking=True)
                    except (KeyError, RuntimeError) as e:
                        # DataLoader iterator errors in parallel mode
                        if self.n_jobs > 1:
                            # Multiprocessing conflict - fail this trial
                            print(f"      ⚠️ DataLoader error in parallel mode: {type(e).__name__}")
                            del model
                            torch.cuda.empty_cache()
                            return float('inf')
                        raise
                    
                    # Check for NaN in input
                    if torch.isnan(bx).any() or torch.isnan(by).any():
                        print(f"      ⚠️ NaN in training data at batch {batch_idx}")
                        nan_count += 1
                        if nan_count > max_nans:
                            del model
                            torch.cuda.empty_cache()
                            return float('inf')
                        continue
                    
                    if self.use_amp:
                        with autocast():
                            pred = model(bx)
                            loss = criterion(pred, by) / grad_accum
                            if self.use_network_bias:
                                loss = loss + (model.compute_regularization_loss() + model.compute_bias_penalty()) / grad_accum
                            else:
                                loss = loss + model.compute_regularization_loss() / grad_accum
                        
                        if not torch.isfinite(loss):
                            nan_count += 1
                            if nan_count > max_nans:
                                del model
                                torch.cuda.empty_cache()
                                return float('inf')
                            optimizer.zero_grad(set_to_none=True)
                            continue
                        
                        scaler.scale(loss).backward()
                        if (batch_idx + 1) % grad_accum == 0:
                            scaler.unscale_(optimizer)
                            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                            scaler.step(optimizer)
                            scaler.update()
                            optimizer.zero_grad(set_to_none=True)
                    else:
                        pred = model(bx)
                        loss = criterion(pred, by) / grad_accum
                        if self.use_network_bias:
                            loss = loss + (model.compute_regularization_loss() + model.compute_bias_penalty()) / grad_accum
                        else:
                            loss = loss + model.compute_regularization_loss() / grad_accum
                        
                        if not torch.isfinite(loss):
                            nan_count += 1
                            if nan_count > max_nans:
                                del model
                                torch.cuda.empty_cache()
                                return float('inf')
                            optimizer.zero_grad(set_to_none=True)
                            continue
                        
                        loss.backward()
                        if (batch_idx + 1) % grad_accum == 0:
                            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                            optimizer.step()
                            optimizer.zero_grad(set_to_none=True)
                    
                    epoch_loss += loss.item() * grad_accum
                    batch_count += 1

                # Skip validation on some epochs
                if epoch % self.validation_interval != 0 and epoch < self.epochs - 1:
                    continue

                # Validation
                model.eval()
                val_mse, val_abs_sum, val_smape_sum, val_count = 0.0, 0.0, 0.0, 0
                with torch.no_grad():
                    for bx, by in self.val_loader:
                        try:
                            bx, by = bx.to(self.device, non_blocking=True), by.to(self.device, non_blocking=True)
                        except (KeyError, RuntimeError) as e:
                            if self.n_jobs > 1:
                                print(f"      ⚠️ DataLoader error in validation: {type(e).__name__}")
                                del model
                                torch.cuda.empty_cache()
                                return float('inf')
                            raise
                        
                        # Check for NaN in validation data
                        if torch.isnan(bx).any() or torch.isnan(by).any():
                            continue
                        
                        if self.use_amp:
                            with autocast():
                                pred = model(bx)
                        else:
                            pred = model(bx)
                        
                        if torch.isnan(pred).any() or torch.isinf(pred).any():
                            nan_count += 1
                            if nan_count > max_nans:
                                del model
                                torch.cuda.empty_cache()
                                return float('inf')
                            continue
                        
                        val_mse += nn.MSELoss()(pred, by).item()
                        ad = (pred - by).abs()
                        val_abs_sum += ad.sum().item()
                        denom = pred.abs() + by.abs() + 1e-8
                        val_smape_sum += (2.0 * ad / denom).sum().item()
                        val_count += pred.numel()

                if val_count == 0:
                    del model
                    torch.cuda.empty_cache()
                    return float('inf')

                val_mse /= max(1, len(self.val_loader))
                val_mae = val_abs_sum / max(1, val_count)
                val_smape = 100.0 * (val_smape_sum / max(1, val_count))

                metric = {'smape': val_smape, 'mae': val_mae}.get(self.optuna_objective, val_mse)
                trial.report(metric, epoch)
                if trial.should_prune():
                    raise optuna.TrialPruned()

                if metric < best_val:
                    best_val = metric
                    patience_ctr = 0
                else:
                    patience_ctr += 1
                
                if patience_ctr >= 5:
                    break

            del model
            torch.cuda.empty_cache()
            return best_val
            
        except optuna.TrialPruned:
            if model is not None:
                del model
            torch.cuda.empty_cache()
            raise
        except (KeyError, AssertionError, RuntimeError) as e:
            # Common errors in parallel Optuna:
            # - KeyError: DataLoader iterator conflicts
            # - AssertionError: CUDA/model architecture issues  
            # - RuntimeError: Pin memory thread errors
            error_msg = str(e) if str(e) else type(e).__name__
            if trial.number < 3 or len(error_msg) > 10:  # Log first few or informative errors
                print(f"      ❌ Trial {trial.number} failed: {type(e).__name__}: {error_msg[:100]}")
            if model is not None:
                del model
            torch.cuda.empty_cache()
            return float('inf')
        except Exception as e:
            print(f"      ❌ Trial {trial.number} failed: {type(e).__name__}: {str(e)[:100]}")
            if model is not None:
                del model
            torch.cuda.empty_cache()
            return float('inf')

    def optimize(self, n_trials=10, n_jobs=1):
        """🚀 Run hyperparameter optimization with parallel trials."""
        
        # Fix SQLite locking for parallel jobs
        if self.storage_path and n_jobs > 1:
            import sqlite3
            storage_path_str = str(self.storage_path)
            
            if self.fresh_start and Path(self.storage_path).exists():
                print(f"    🔄 Fresh start: deleting existing Optuna DB")
                Path(self.storage_path).unlink()
            
            # Create database with WAL mode for better concurrency
            conn = sqlite3.connect(storage_path_str, timeout=30.0)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA busy_timeout=30000")
            conn.close()
            
            storage = f"sqlite:///{storage_path_str}?timeout=30"
            
            study = optuna.create_study(
                study_name=self.study_name, storage=storage, direction='minimize',
                sampler=TPESampler(n_startup_trials=min(5, n_trials // 3)),
                pruner=optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=2, interval_steps=1),
                load_if_exists=not self.fresh_start)
            
            if not self.fresh_start:
                print(f"    📊 Continuing from {len(study.trials)} existing trials")
        elif self.storage_path:
            # Single job - normal storage
            storage = f"sqlite:///{self.storage_path}"
            if self.fresh_start and Path(self.storage_path).exists():
                print(f"    🔄 Fresh start: deleting existing Optuna DB")
                Path(self.storage_path).unlink()
            study = optuna.create_study(
                study_name=self.study_name, storage=storage, direction='minimize',
                sampler=TPESampler(n_startup_trials=min(5, n_trials // 3)),
                pruner=optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=2, interval_steps=1),
                load_if_exists=not self.fresh_start)
            if not self.fresh_start:
                print(f"    📊 Continuing from {len(study.trials)} existing trials")
        else:
            # In-memory study
            study = optuna.create_study(
                direction='minimize',
                sampler=TPESampler(n_startup_trials=min(5, n_trials // 3)),
                pruner=optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=2))
        
        # PARALLEL OPTIMIZATION
        if n_jobs > 1:
            print(f"    🚀 Running {n_trials} trials with {n_jobs} parallel jobs")
            try:
                study.optimize(self.objective, n_trials=n_trials, n_jobs=n_jobs, show_progress_bar=True)
            except Exception as e:
                if "database is locked" in str(e).lower():
                    print(f"    ⚠️ Database locking detected, reducing to {n_jobs // 2} parallel jobs")
                    study.optimize(self.objective, n_trials=n_trials, n_jobs=max(1, n_jobs // 2), show_progress_bar=True)
                else:
                    raise
        else:
            print(f"    🚀 Running {n_trials} trials (sequential)")
            study.optimize(self.objective, n_trials=n_trials, show_progress_bar=True)
        
        return study.best_params, study.best_value, study


# ============================================================================
# 🏋️ TRAINING - OPTIMIZED (FIXED)
# ============================================================================

def train_depict_model(model, train_loader, val_loader, epochs, lr,
                       use_reg=True, patience=15, validation_interval=2,
                       gradient_accumulation=1, device=None):
    """🏋️ Speed-optimized training with gradient accumulation and robust error handling."""
    use_amp = torch.cuda.is_available() and next(model.parameters()).is_cuda
    scaler = GradScaler() if use_amp else None
    criterion = nn.MSELoss()
    has_bias = model.bias_network is not None and model.use_adaptive_bias

    # Use fused optimizer if available
    if use_amp and hasattr(torch.optim.AdamW, '__dict__') and 'fused' in str(torch.optim.AdamW.__init__.__code__.co_varnames):
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5, fused=True)
    else:
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    best_loss, best_state, pat_ctr = float('inf'), None, 0
    nan_count = 0
    max_nans = 10

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        epoch_loss = 0.0
        batch_count = 0
        
        for batch_idx, (bx, by) in enumerate(train_loader):
            try:
                bx, by = bx.to(device, non_blocking=True), by.to(device, non_blocking=True)
            except (KeyError, RuntimeError) as e:
                # DataLoader errors - skip batch
                print(f"    ⚠️ Skipping batch due to {type(e).__name__}")
                continue
            
            # Check for NaN in data
            if torch.isnan(bx).any() or torch.isnan(by).any():
                nan_count += 1
                if nan_count > max_nans:
                    print(f"    ❌ Too many NaN values in training data")
                    return float('inf')
                continue
            
            if use_amp:
                with autocast():
                    pred = model(bx)
                    loss = criterion(pred, by) / gradient_accumulation
                    if use_reg:
                        loss = loss + model.compute_regularization_loss() / gradient_accumulation
                    if has_bias:
                        loss = loss + model.compute_bias_penalty() / gradient_accumulation
                
                if not torch.isfinite(loss):
                    nan_count += 1
                    if nan_count > max_nans:
                        print(f"    ❌ Training loss became NaN/inf at epoch {epoch+1}")
                        return float('inf')
                    optimizer.zero_grad(set_to_none=True)
                    continue
                
                scaler.scale(loss).backward()
                if (batch_idx + 1) % gradient_accumulation == 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
            else:
                pred = model(bx)
                loss = criterion(pred, by) / gradient_accumulation
                if use_reg:
                    loss = loss + model.compute_regularization_loss() / gradient_accumulation
                if has_bias:
                    loss = loss + model.compute_bias_penalty() / gradient_accumulation
                
                if not torch.isfinite(loss):
                    nan_count += 1
                    if nan_count > max_nans:
                        print(f"    ❌ Training loss became NaN/inf at epoch {epoch+1}")
                        return float('inf')
                    optimizer.zero_grad(set_to_none=True)
                    continue
                
                loss.backward()
                if (batch_idx + 1) % gradient_accumulation == 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
            
            epoch_loss += loss.item() * gradient_accumulation
            batch_count += 1

        # Handle remaining gradients
        if (batch_idx + 1) % gradient_accumulation != 0:
            if use_amp:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

        if epoch % validation_interval != 0 and epoch < epochs - 1:
            continue

        # Validation
        model.eval()
        val_loss = 0.0
        val_count = 0
        with torch.no_grad():
            for bx, by in val_loader:
                try:
                    bx, by = bx.to(device, non_blocking=True), by.to(device, non_blocking=True)
                except (KeyError, RuntimeError):
                    continue
                
                if torch.isnan(bx).any() or torch.isnan(by).any():
                    continue
                
                if use_amp:
                    with autocast():
                        pred = model(bx)
                        batch_loss = criterion(pred, by).item()
                else:
                    pred = model(bx)
                    batch_loss = criterion(pred, by).item()
                
                if torch.isnan(pred).any() or not np.isfinite(batch_loss):
                    nan_count += 1
                    if nan_count > max_nans:
                        print(f"    ❌ Validation predictions became NaN/inf")
                        return float('inf')
                    continue
                
                val_loss += batch_loss
                val_count += 1
        
        if val_count == 0:
            print(f"    ❌ No valid validation batches")
            return float('inf')
        
        val_loss /= val_count
        scheduler.step(val_loss)
        
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            pat_ctr = 0
        else:
            pat_ctr += 1
        
        if (epoch + 1) % 10 == 0:
            msg = f"    Epoch {epoch+1}: val_loss={val_loss:.6f}"
            if has_bias:
                stats = model.bias_network.get_stats()
                msg += f", bias_mag={stats['bias_magnitude']:.5f}"
            print(msg)
        
        if pat_ctr >= patience:
            print(f"    Early stopping at epoch {epoch+1}")
            break

    if best_state:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    
    print(f"    ✅ Training complete: best_val_loss={best_loss:.6f}")
    return best_loss


# ============================================================================
# 🖥️ USER INTERFACE
# ============================================================================

def get_user_inputs(db_manager):
    """🖥️ Get user inputs."""
    print("\n" + "="*80)
    print("🚀 DEPICT PREDICTION RUNNER - FIXED VERSION v2")
    print("   ⚡ Parallel Optuna trials with fixed multiprocessing")
    print("   ⚡ Robust error handling for NaN/inf values")
    print("   ⚡ Sequential dataloaders during hyperopt (stability)")
    print("   ⚡ Fast dataloaders for final training (speed)")
    print("="*80)

    config = db_manager.load_user_config()

    print("\n📊 Configuration:")
    config_items = [
        ('smape_threshold', config['smape_threshold']),
        ('r2_threshold', config['r2_threshold']),
        ('n_trials', config['n_trials']),
        ('epochs', config['epochs']),
        ('final_epochs', config['final_epochs']),
        ('batch_size', config['batch_size']),
        ('max_retries', config['max_retries']),
        ('hidden_channels', config['hidden_channels']),
        ('num_layers', config['num_layers']),
        ('run_hyperopt', 'Yes' if config.get('run_hyperopt') else 'No'),
        ('validation_interval', config.get('validation_interval', 2)),
        ('bias_window_size', config.get('bias_window_size', 12)),
        ('bias_hidden_dim', config.get('bias_hidden_dim', 32)),
        ('bias_penalty_weight', config.get('bias_penalty_weight', 0.01)),
        ('gradient_accumulation', config.get('gradient_accumulation', 2)),
        ('num_optuna_jobs', f"{config.get('num_optuna_jobs', 4)}"),
        ('paired_ablation', 'Yes' if config.get('paired_ablation') else 'No'),
    ]

    for i, (k, v) in enumerate(config_items, 1):
        print(f"  [{i:2d}] {k}: {v}")
    
    print(f"\n💡 Tips:")
    print(f"    • If trials fail with KeyError/RuntimeError, reduce num_optuna_jobs to 1")
    print(f"    • Start with n_trials=5 for faster testing")
    print(f"    • Sequential Optuna (n_jobs=1) is more stable but slower")

    modify = input("\n✏️ Modify config? (Enter numbers, or Enter): ").strip()
    if modify:
        keys = [item[0] for item in config_items]
        for idx in modify.split(','):
            try:
                i = int(idx.strip()) - 1
                if 0 <= i < len(keys):
                    k = keys[i]
                    if k in ['run_hyperopt', 'paired_ablation']:
                        config[k] = input(f"  {k} (Y/n): ").strip().lower() != 'n'
                    else:
                        current_val = config.get(k)
                        if isinstance(current_val, str):
                            current_val = current_val.split()[0]
                        v = input(f"  {k} [{current_val}]: ").strip()
                        if v:
                            if k == 'max_params' and v.lower() in ['unlimited', '0']:
                                config[k] = 0
                            else:
                                config[k] = float(v) if '.' in v else int(v)
            except (ValueError, IndexError):
                print(f"    ⚠️ Invalid input, skipping")
                continue
        db_manager.save_user_config(config)

    available = db_manager.get_available_primary_uses()
    print(f"\n📋 Available primary uses ({len(available)}):")
    for i, (pu, opt) in enumerate(available):
        print(f"  [{i}] {pu} (option: {opt})")

    pu_input = input("\n🎯 Select primary uses (comma-separated, 'all', or Enter): ").strip()
    selected_pu = available if not pu_input or pu_input.lower() == 'all' else \
                  [available[int(x.strip())] for x in pu_input.split(',')
                   if 0 <= int(x.strip()) < len(available)]

    print(f"\n🔧 DEPICT Configurations:")
    for i, cfg in enumerate(DEPICT_CONFIGURATIONS):
        bias_s = "✅ ACTIVE" if cfg['use_network_bias'] else "❌ INACTIVE"
        kern_s = "🎲 Random" if cfg['use_random_kernels'] else "🎯 Predefined"
        print(f"  [{i}] {cfg['name']:<20} | Bias: {bias_s} | Kernels: {kern_s}")

    cfg_input = input("\n🎯 Select configurations (comma-separated, 'all', or Enter): ").strip()
    selected_cfg = DEPICT_CONFIGURATIONS if not cfg_input or cfg_input.lower() == 'all' else \
                   [DEPICT_CONFIGURATIONS[int(x.strip())] for x in cfg_input.split(',')
                    if 0 <= int(x.strip()) < len(DEPICT_CONFIGURATIONS)]

    return {'config': config, 'primary_uses': selected_pu, 'configurations': selected_cfg}


# ============================================================================
# 📊 PREDICTION SUMMARY
# ============================================================================

def print_prediction_summary(primary_use, db_manager):
    """📊 Print prediction performance summary."""
    print(f"\n{'='*90}")
    print(f"📊 PREDICTION PERFORMANCE SUMMARY - {primary_use.upper()}")
    print(f"{'='*90}")

    conn_bm = sqlite3.connect(BENCHMARK_DB)
    bm_df = pd.read_sql_query(
        f"SELECT model_name, r2, smape, mape, mae, mse FROM prediction_performance "
        f"WHERE primary_use = '{primary_use}'", conn_bm)
    conn_bm.close()
    bm_df = bm_df.rename(columns={'model_name': 'Model'})
    bm_df['Type'] = 'Benchmark'

    conn_dp = sqlite3.connect(db_manager.db_path)
    dp_df = pd.read_sql_query(
        f"SELECT config_name, r2, smape, mape, mae, mse FROM prediction_performance "
        f"WHERE primary_use = '{primary_use}'", conn_dp)
    conn_dp.close()
    dp_df = dp_df.rename(columns={'config_name': 'Model'})
    dp_df['Model'] = 'DEPICT-' + dp_df['Model']
    dp_df['Type'] = 'DEPICT'

    if bm_df.empty and dp_df.empty:
        print("  No results available.")
        return

    combined = pd.concat([bm_df, dp_df], ignore_index=True)
    best_r2, best_smape = combined['r2'].max(), combined['smape'].min()
    best_mape, best_mae, best_mse = combined['mape'].min(), combined['mae'].min(), combined['mse'].min()

    print(f"{'Model':<30} {'R²':>10} {'SMAPE':>10} {'MAPE':>10} {'MAE':>10} {'MSE':>12}")
    print("-" * 90)
    for _, row in combined.iterrows():
        marks = {
            'r2': " ✅" if abs(row['r2'] - best_r2) < 1e-6 else "",
            'smape': " ✅" if abs(row['smape'] - best_smape) < 1e-6 else "",
            'mape': " ✅" if abs(row['mape'] - best_mape) < 1e-6 else "",
            'mae': " ✅" if abs(row['mae'] - best_mae) < 1e-6 else "",
            'mse': " ✅" if abs(row['mse'] - best_mse) < 1e-6 else "",
        }
        print(f"{row['Model']:<30} {row['r2']:>7.4f}{marks['r2']:<3} {row['smape']:>7.2f}{marks['smape']:<3} "
              f"{row['mape']:>7.2f}{marks['mape']:<3} {row['mae']:>7.4f}{marks['mae']:<3} "
              f"{row['mse']:>9.6f}{marks['mse']:<3}")
    print(f"{'='*90}")


# ============================================================================
# 🚀 MAIN PREDICTION RUNNER (FIXED)
# ============================================================================

class DEPICTPredictionRunner:
    """🚀 Main prediction runner - Maximum Speed with Robust Error Handling."""

    def __init__(self):
        self.db_manager = DEPICTPredictionDatabase()
        self.results_dir = Path("results")

    def load_data(self, primary_use, option_number):
        from Functions import preprocess
        source_map = {
            'cofactor': 'cofactor', 'cofactor_daily': 'cofactor_daily',
            'challenger': 'challenger', 'unicon': 'unicon', 'residential': 'london_hydro',
        }
        data_source = source_map.get(primary_use, 'bdg2')
        return preprocess.load_and_preprocess_data_with_sequences(
            None, primary_use, option_number, scaled=True,
            scale_type="both", data_source=data_source)

    def _get_model_dir(self, primary_use, config_name):
        d = self.results_dir / primary_use / "depict" / config_name.lower().replace('-', '_')
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _build_default_params(self, cfg, n_features, config, locked_pattern_params=None):
        if locked_pattern_params:
            params = dict(locked_pattern_params)
        else:
            params = {
                'hidden_channels': config['hidden_channels'],
                'num_layers': config['num_layers'],
                'dropout': 0.2, 'learning_rate': 0.001,
                'attention_temperature': 1.0,
                'l1_lambda': 0.001, 'l2_lambda': 0.001,
                'dilation_mode': 'exponential', 'feat_attn_hidden': 32,
            }
            if cfg['use_random_kernels']:
                for fi in range(n_features):
                    params[f'kernel_type_feat_{fi}'] = 'random'
            else:
                default_types = ['gaussian', 'derivative', 'periodic', 'spike',
                               'mexican_hat', 'lowpass']
                for fi in range(n_features):
                    params[f'kernel_type_feat_{fi}'] = default_types[fi % len(default_types)]

        if cfg['use_network_bias']:
            params.update({
                'bias_window_size': config.get('bias_window_size', 12),
                'bias_hidden_dim': config.get('bias_hidden_dim', 32),
            })
        params['use_adaptive_bias'] = cfg['use_network_bias']
        return params

    def run(self):
        """🚀 Run prediction training with maximum speed and robust error handling."""
        inputs = get_user_inputs(self.db_manager)
        config = inputs['config']
        paired_ablation = config.get('paired_ablation', True)
        max_params = int(config.get('max_params', 0))
        gradient_accumulation = int(config.get('gradient_accumulation', 2))
        num_optuna_jobs = int(config.get('num_optuna_jobs', 4))

        print("\n" + "="*80)
        print("🚀 STARTING DEPICT PREDICTION TRAINING (FIXED v2)")
        print(f"   Paired ablation       : {'ON' if paired_ablation else 'OFF'}")
        print(f"   Gradient accumulation : {gradient_accumulation}x")
        print(f"   Parallel Optuna jobs  : {num_optuna_jobs}")
        if num_optuna_jobs > 1:
            print(f"   📌 Note: Using sequential dataloaders during hyperopt for stability")
            print(f"            Fast dataloaders will be used for final training")
        print("="*80)

        keep_existing = None

        for primary_use, option_number in tqdm(inputs['primary_uses'], desc="🏃 Primary Uses"):
            print(f"\n{'─'*80}")
            print(f"📊 Processing: {primary_use} (option: {option_number})")
            print(f"{'─'*80}")

            try:
                container = self.load_data(primary_use, option_number)

                # Keep tensors on CPU for DataLoader (pin_memory will handle GPU transfer)
                X_train = torch.FloatTensor(container.X_train)
                y_train = torch.FloatTensor(container.y_train)
                X_val = torch.FloatTensor(container.X_val)
                y_val = torch.FloatTensor(container.y_val)
                X_test = torch.FloatTensor(container.X_test).to(device)  # Only test stays on device
                y_test = torch.FloatTensor(container.y_test).to(device)

                # Validate data
                print(f"  📋 Validating data...")
                if not validate_data(X_train, y_train, "train"):
                    print(f"  ❌ Training data contains NaN/inf, skipping {primary_use}")
                    continue
                if not validate_data(X_val, y_val, "validation"):
                    print(f"  ❌ Validation data contains NaN/inf, skipping {primary_use}")
                    continue
                if not validate_data(X_test, y_test, "test"):
                    print(f"  ❌ Test data contains NaN/inf, skipping {primary_use}")
                    continue
                print(f"  ✅ Data validation passed")

                n_features = X_train.shape[2]
                seq_length = X_train.shape[1]
                pred_horizon = y_train.shape[1]

                # Create dataloaders
                # Use for_optuna=True when doing parallel hyperopt to avoid multiprocessing conflicts
                use_parallel_optuna = config.get('run_hyperopt') and num_optuna_jobs > 1
                
                if use_parallel_optuna:
                    print(f"  ⚙️ Using sequential dataloaders for parallel Optuna (avoiding conflicts)")
                
                train_loader = create_fast_dataloader(
                    X_train, y_train, config['batch_size'], 
                    shuffle=True, for_optuna=use_parallel_optuna)
                val_loader = create_fast_dataloader(
                    X_val, y_val, config['batch_size'], 
                    shuffle=False, for_optuna=use_parallel_optuna)
                
                # For final training, we can use fast loaders
                train_loader_final = create_fast_dataloader(
                    X_train, y_train, config['batch_size'], shuffle=True, for_optuna=False)
                val_loader_final = create_fast_dataloader(
                    X_val, y_val, config['batch_size'], shuffle=False, for_optuna=False)

                existing_configs = [c for c in inputs['configurations']
                                   if self.db_manager.check_existing_results(primary_use, c['name'])]

                if existing_configs and keep_existing is None:
                    print(f"\n  📋 Found {len(existing_configs)} existing configs:")
                    for c in existing_configs: print(f"     - {c['name']}")
                    keep_existing = input("  ⚠️ KEEP existing results? (y/N): ").strip().lower() == 'y'

                if keep_existing:
                    configs_to_process = [c for c in inputs['configurations']
                                          if c not in existing_configs]
                else:
                    configs_to_process = inputs['configurations']
                    for cfg in existing_configs:
                        deleted = self.db_manager.delete_existing_results(primary_use, cfg['name'])
                        if deleted: print(f"     ✅ Deleted existing: {cfg['name']}")

                cached_pattern_params = {}

                for cfg in configs_to_process:
                    cfg_name = cfg['name']
                    is_bias_cfg = cfg['use_network_bias']

                    print(f"\n  🔧 Training {cfg_name}...")
                    print(f"     Bias Network: {'✅ ACTIVE' if is_bias_cfg else '❌ INACTIVE'}")
                    print(f"     Kernel Init:  {'🎲 Random' if cfg['use_random_kernels'] else '🎯 Predefined'}")

                    locked_pattern = None
                    if paired_ablation and is_bias_cfg:
                        nobias_name = _BIAS_TO_NOBIAS.get(cfg_name)
                        if nobias_name:
                            locked_pattern = cached_pattern_params.get(nobias_name)
                            if locked_pattern is None:
                                locked_pattern = self.db_manager.load_hyperparameters(
                                    primary_use, nobias_name)
                            if locked_pattern:
                                print(f"     🔒 Pattern params locked from {nobias_name}")

                    model_dir = self._get_model_dir(primary_use, cfg_name)
                    best_params = None

                    if config.get('run_hyperopt'):
                        optuna_db_path = model_dir / f"HP_{cfg_name.lower().replace('-', '_')}.db"
                        hyperopt = DEPICTHyperoptimizer(
                            n_features, seq_length, pred_horizon,
                            train_loader, val_loader,  # Use optuna-safe loaders
                            cfg['use_network_bias'], cfg['use_random_kernels'],
                            config['epochs'], device,
                            f"{primary_use}_{cfg_name}", str(optuna_db_path),
                            validation_interval=config.get('validation_interval', 2),
                            fresh_start=config.get('optuna_fresh_start', True),
                            max_params=max_params if max_params > 0 else 500_000,
                            locked_pattern_params=locked_pattern,
                            config=config,
                            n_jobs=num_optuna_jobs,  # Pass n_jobs for error handling
                        )

                        start_time = time.time()
                        best_params, best_value, _ = hyperopt.optimize(
                            config['n_trials'],
                            n_jobs=num_optuna_jobs
                        )
                        opt_time = time.time() - start_time

                        # Check if optimization failed
                        if best_value == float('inf'):
                            print(f"    ⚠️ All hyperparameter trials failed (returned inf)")
                            print(f"       Common causes:")
                            print(f"       1. Models exceed max_params limit ({max_params:,})")
                            print(f"       2. Training instability (NaN/inf losses)")
                            print(f"       3. Data issues (check for NaN/outliers)")
                            print(f"    🔧 Using conservative fallback parameters...")
                            
                            best_params = self._build_default_params(
                                cfg, n_features, config, locked_pattern_params=locked_pattern)
                            # Conservative overrides
                            best_params['hidden_channels'] = 8
                            best_params['num_layers'] = 2
                            best_params['agg_depth'] = 1
                            best_params['agg_hidden_0'] = 64
                            best_params['learning_rate'] = 0.0005
                            for i in range(best_params['num_layers']):
                                best_params[f'kernel_size_L{i}'] = 5

                        self.db_manager.save_hyperparameters(
                            primary_use, cfg_name, option_number,
                            best_params, best_value, config['n_trials'], opt_time, optuna_db_path)
                        print(f"    ✅ Hyperopt done ({opt_time:.1f}s), best_value={best_value:.6f}")

                        if not is_bias_cfg:
                            cached_pattern_params[cfg_name] = best_params
                    else:
                        best_params = self._build_default_params(
                            cfg, n_features, config, locked_pattern_params=locked_pattern)
                        if not is_bias_cfg:
                            cached_pattern_params[cfg_name] = best_params

                    # Training loop with retries
                    retry_count = 0
                    success = False
                    model = None
                    metrics = None
                    predictions = None
                    training_time = 0.0

                    print(f"    🏗️ Building final model with best hyperparameters...")

                    while retry_count < config['max_retries'] and not success:
                        if retry_count > 0:
                            print(f"    🔄 Retry {retry_count}/{config['max_retries']}")

                        try:
                            print(f"    🔍 Extracting model parameters from best_params...")
                            nl = best_params.get('num_layers', config['num_layers'])
                            kernel_sizes = [best_params.get(f'kernel_size_L{i}', 7) for i in range(nl)]
                            kernel_types = [best_params.get(f'kernel_type_feat_{fi}', 'gaussian')
                                           for fi in range(n_features)]
                            agg_depth = best_params.get('agg_depth', 2)
                            agg_hidden = tuple([best_params.get(f'agg_hidden_{i}', 128)
                                                for i in range(agg_depth)])

                            print(f"    🔧 Creating DEPICTModel with num_layers={nl}, kernel_sizes={kernel_sizes}")
                            model = DEPICTModel(
                                n_features, seq_length, pred_horizon,
                                kernel_types=kernel_types, kernel_sizes=kernel_sizes,
                                hidden_channels=best_params.get('hidden_channels', config['hidden_channels']),
                                num_layers=nl, dropout=best_params.get('dropout', 0.2),
                                feat_attn_hidden=best_params.get('feat_attn_hidden', 32),
                                aggregation_hidden=agg_hidden,
                                attention_temperature=best_params.get('attention_temperature', 1.0),
                                use_adaptive_bias=best_params.get('use_adaptive_bias', is_bias_cfg),
                                bias_window_size=best_params.get('bias_window_size', config.get('bias_window_size', 12)),
                                bias_hidden_dim=best_params.get('bias_hidden_dim', config.get('bias_hidden_dim', 32)),
                                bias_dropout=best_params.get('dropout', 0.2),
                                bias_penalty_weight=config.get('bias_penalty_weight', 0.01),
                                use_random_kernels=cfg['use_random_kernels'],
                                l1_lambda=best_params.get('l1_lambda', 0.001),
                                l2_lambda=best_params.get('l2_lambda', 0.001),
                                dilation_mode=best_params.get('dilation_mode', 'exponential'),
                            ).to(device)

                            n_params = model.count_parameters()
                            print(f"    📢 Model parameters: {n_params:,}")
                            print(f"    📊 Max params limit: {max_params if max_params > 0 else 'unlimited'}")

                            # Check parameter limit
                            if max_params > 0 and n_params > max_params:
                                print(f"    ⚠️ Model exceeds max_params ({n_params:,} > {max_params:,})")
                                print(f"    💡 Tip: Increase max_params in config or use smaller model")
                                del model
                                model = None
                                torch.cuda.empty_cache()
                                break

                            # Compile model
                            model = compile_model_if_available(model, device)

                            start_time = time.time()
                            final_loss = train_depict_model(
                                model, train_loader_final, val_loader_final,  # Use fast loaders for final training
                                config['final_epochs'],
                                best_params.get('learning_rate', 0.001),
                                validation_interval=config.get('validation_interval', 2),
                                gradient_accumulation=gradient_accumulation,
                                device=device)
                            training_time = time.time() - start_time

                            # Check if training failed
                            if final_loss == float('inf'):
                                print(f"    ❌ Training returned inf loss")
                                retry_count += 1
                                if model is not None:
                                    del model
                                    model = None
                                torch.cuda.empty_cache()
                                continue

                            # Evaluation
                            model.eval()
                            with torch.no_grad():
                                if torch.cuda.is_available() and device.type == 'cuda':
                                    with autocast():
                                        predictions = model(X_test).cpu().numpy()
                                else:
                                    predictions = model(X_test).cpu().numpy()

                            # Check for NaN in predictions
                            if np.isnan(predictions).any() or np.isinf(predictions).any():
                                print(f"    ❌ Predictions contain NaN/inf")
                                retry_count += 1
                                if model is not None:
                                    del model
                                    model = None
                                torch.cuda.empty_cache()
                                continue

                            metrics = calculate_metrics(y_test.cpu().numpy(), predictions)
                            print(f"    📊 R²: {metrics['R2']:.4f}, "
                                  f"SMAPE: {metrics['SMAPE']:.2f}%, "
                                  f"MAE: {metrics['MAE']:.4f}")

                            if (metrics['R2'] >= config['r2_threshold'] and
                                    metrics['SMAPE'] <= config['smape_threshold']):
                                success = True
                                print(f"    ✅ Meets thresholds!")
                            else:
                                retry_count += 1
                                if retry_count < config['max_retries']:
                                    print(f"    ⚠️ Below thresholds, retrying...")
                                    if model is not None:
                                        del model
                                        model = None
                                    torch.cuda.empty_cache()

                        except Exception as e:
                            print(f"    ❌ Error during model creation/training: {type(e).__name__}")
                            print(f"    📝 Error message: {str(e)[:300]}")
                            import traceback
                            print(f"    🔍 Full traceback:")
                            traceback.print_exc()
                            retry_count += 1
                            if model is not None:
                                del model
                                model = None
                            torch.cuda.empty_cache()
                            if retry_count >= config['max_retries']:
                                print(f"    ⚠️ Max retries reached")
                                break

                    # Save model if successful
                    if model is None or metrics is None:
                        if retry_count == 0:
                            print(f"    ⚠️ Skipping {cfg_name} - training could not start (likely model exceeds max_params or initialization error)")
                            print(f"       Debug: model={model}, metrics={metrics}, max_params={max_params}")
                        else:
                            print(f"    ⚠️ Skipping {cfg_name} - training failed after {retry_count} retries")
                            print(f"       Debug: model={model is not None}, metrics={metrics is not None}")
                        continue

                    model_path = model_dir / f"{cfg_name.lower().replace('-', '_')}.pt"
                    
                    # Get original model for saving
                    try:
                        if hasattr(model, '_orig_mod'):
                            save_model_state = model._orig_mod.state_dict()
                            save_model_obj = model._orig_mod
                        else:
                            save_model_state = model.state_dict()
                            save_model_obj = model
                    except Exception:
                        save_model_state = model.state_dict()
                        save_model_obj = model
                    
                    torch.save({
                        'state_dict': save_model_state,
                        'config_name': cfg_name,
                        'use_network_bias': cfg['use_network_bias'],
                        'use_random_kernels': cfg['use_random_kernels'],
                        'n_features': n_features, 'seq_length': seq_length,
                        'pred_horizon': pred_horizon,
                        'hyperparameters': best_params, 'metrics': metrics,
                        'kernel_types': save_model_obj.kernel_types,
                        'use_adaptive_bias': best_params.get('use_adaptive_bias', is_bias_cfg),
                        'paired_ablation': paired_ablation,
                        'locked_pattern': locked_pattern is not None,
                        'version': 'speed_optimized_fixed',
                    }, model_path)

                    self.db_manager.save_prediction_performance(
                        primary_use, cfg_name, option_number, metrics,
                        training_time, save_model_obj.count_parameters(), str(model_path),
                        y_test.cpu().numpy(), predictions, retry_count)

                    print(f"    💾 Saved to {model_path}")
                    del model, save_model_obj, save_model_state
                    torch.cuda.empty_cache()

                print_prediction_summary(primary_use, self.db_manager)

            except Exception as e:
                print(f"  ❌ Error processing {primary_use}: {e}")
                import traceback
                traceback.print_exc()

        print("\n" + "="*80)
        print("🎉 PREDICTION TRAINING COMPLETE!")
        print(f"📁 Results: {self.db_manager.db_path}")
        print("="*80)


# ============================================================================
# 📊 RESULTS VIEWER
# ============================================================================

def view_prediction_results(db_path=DEPICT_PREDICTION_DB):
    """📊 View prediction results."""
    conn = sqlite3.connect(db_path)
    print("\n" + "="*80)
    print("📊 DEPICT PREDICTION RESULTS")
    print("="*80)
    try:
        df = pd.read_sql_query(
            """SELECT primary_use, config_name,
               ROUND(r2,4) as r2, ROUND(smape,2) as smape,
               ROUND(mape,2) as mape, n_parameters, retry_count
               FROM prediction_performance ORDER BY primary_use, r2 DESC""", conn)
        print(df.to_string(index=False) if not df.empty else "  No data")
    except Exception as e:
        print(f"  ❌ Error: {e}")
    conn.close()


# ============================================================================
# 🚀 MAIN
# ============================================================================

if __name__ == "__main__":
    print("\n🚀 DEPICT PREDICTION RUNNER - FIXED v2 (Multiprocessing Conflicts Resolved)")
    print("  [1] 🏋️ Train Models  [2] 📊 View Results")
    choice = input("Select [1]: ").strip() or "1"
    if choice == "1":
        DEPICTPredictionRunner().run()
    else:
        view_prediction_results()