"""
Name of this file: benchmark_runner.py
BENCHMARK Prediction Runner - V5 PERFORMANCE ENHANCED
====================================================
UPDATED: Now imports BENCHMARK models from Functions.benchmark_models
"""
import numpy as np
import pandas as pd
import sqlite3
import time
import json
import pickle
import os
from datetime import datetime
from pathlib import Path
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import torch.nn.functional as F

from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import optuna
from optuna.samplers import TPESampler

import warnings
warnings.filterwarnings('ignore')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
DB_ROOT = REPO_ROOT / "databases"

RAW_DIR = DB_ROOT / "raw"
DB_RESULTS_DIR = DB_ROOT / "results"

RAW_DIR.mkdir(parents=True, exist_ok=True)
DB_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Raw data DBs
ENERGY_DB = RAW_DIR / "energy_data.db"
COFACTOR_DB = RAW_DIR / "cofactor_buildings.db"
CHALLENGER_DB = RAW_DIR / "challenger_building.db"
UNICON_DB = RAW_DIR / "unicon_energy.db"

# Results DB
BENCHMARK_DB = DB_RESULTS_DIR / "benchmark_results.db"

# ============================================================================
# IMPORT BENCHMARK MODELS
# ============================================================================
from Functions.benchmark_models import (
    MODEL_REGISTRY,
    LSTMModel,
    GRUModel,
    TCNModel,
    TSTModel,
    TFTModel,
    InformerModel,
    AutoformerModel,
    NBEATSModel,
    DeepARModel,
    PatchTSTModel,
    iTransformerModel,
)


# ============================================================================
# TIME SERIES PREDICTOR CLASS
# ============================================================================

class TimeSeriesPredictor:
    def __init__(self, container, primary_use, option_number,
                 results_base_dir=DB_RESULTS_DIR, db_path=BENCHMARK_DB,
                 epochs=10, final_epochs=30, batch_size=32, force_replace=False,
                 smape_threshold=15.0, r2_threshold=0.20,
                 auto_retry_on_poor_performance=True, max_retries=3):
        self.container = container
        self.primary_use = primary_use
        self.option_number = option_number
        self.results_base_dir = results_base_dir
        self.db_path = db_path
        self.force_replace = force_replace
        
        self.epochs = epochs
        self.final_epochs = final_epochs
        self.batch_size = batch_size
        
        # Quality control settings
        self.smape_threshold = smape_threshold
        self.r2_threshold = r2_threshold
        self.auto_retry_on_poor_performance = auto_retry_on_poor_performance
        self.max_retries = max_retries
        
        self.X_train = torch.FloatTensor(container.X_train).to(device)
        self.y_train = torch.FloatTensor(container.y_train).to(device)
        self.X_val = torch.FloatTensor(container.X_val).to(device)
        self.y_val = torch.FloatTensor(container.y_val).to(device)
        self.X_test = torch.FloatTensor(container.X_test).to(device)
        self.y_test = torch.FloatTensor(container.y_test).to(device)
        
        self.seq_length = self.X_train.shape[1]
        self.n_features = self.X_train.shape[2]
        self.prediction_horizon = self.y_train.shape[1]
        
        self.models = {}
        self.best_params = {}
        self.studies = {}
        self.results = {}
        
        self._create_directory_structure()
        self._init_database()
    
    def _create_directory_structure(self):
        """Create directory structure: results/{primary_use}/ only (no option_number)"""
        self.main_dir = Path(self.results_base_dir) / self.primary_use
        self.main_dir.mkdir(parents=True, exist_ok=True)
        
        self.model_subdirs = {}
        model_types = list(MODEL_REGISTRY.keys())
        for model_type in model_types:
            # Models saved directly in primary_use folder
            self.model_subdirs[model_type] = self.main_dir
    
    def _init_database(self):
        """Initialize database with primary_use as primary key (no option_number)"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS hyperparameter_optimization (
                primary_use TEXT,
                model_name TEXT,
                option_number INTEGER,
                best_hyperparameters TEXT,
                best_value REAL,
                optimization_time REAL,
                n_trials INTEGER,
                timestamp TEXT,
                PRIMARY KEY (primary_use, model_name)
            )
        ''')

        cursor.execute('''
            CREATE TABLE IF NOT EXISTS prediction_performance (
                primary_use TEXT,
                model_name TEXT,
                option_number INTEGER,
                mse REAL,
                mae REAL,
                r2 REAL,
                mape REAL,
                smape REAL,
                n_parameters INTEGER,
                training_time REAL,
                model_path TEXT,
                true_values_json TEXT,
                predicted_values_json TEXT,
                timestamp TEXT,
                PRIMARY KEY (primary_use, model_name)
            )
        ''')
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS user_configuration (
                config_id INTEGER PRIMARY KEY CHECK (config_id = 1),
                smape_threshold REAL DEFAULT 15.0,
                r2_threshold REAL DEFAULT 0.20,
                n_trials INTEGER DEFAULT 5,
                epochs INTEGER DEFAULT 5,
                final_epochs INTEGER DEFAULT 10,
                batch_size INTEGER DEFAULT 64,
                auto_retry_on_poor_performance INTEGER DEFAULT 1,
                max_retries INTEGER DEFAULT 3,
                last_updated TEXT
            )
        ''')

        conn.commit()
        conn.close()
    
    def calculate_metrics(self, y_true, y_pred):
        y_true_np = y_true.cpu().numpy() if torch.is_tensor(y_true) else y_true
        y_pred_np = y_pred.cpu().numpy() if torch.is_tensor(y_pred) else y_pred
        
        y_true_flat = y_true_np.flatten()
        y_pred_flat = y_pred_np.flatten()
        
        mask = np.isfinite(y_true_flat) & np.isfinite(y_pred_flat)
        y_true_clean = y_true_flat[mask]
        y_pred_clean = y_pred_flat[mask]
        
        if len(y_true_clean) == 0:
            return {'MSE': 0.0, 'MAE': 0.0, 'R2': 0.0, 'MAPE': 0.0, 'SMAPE': 0.0}
        
        mse = float(mean_squared_error(y_true_clean, y_pred_clean))
        mae = float(mean_absolute_error(y_true_clean, y_pred_clean))
        r2 = float(r2_score(y_true_clean, y_pred_clean))
        
        mape_values = np.abs((y_true_clean - y_pred_clean) / (np.abs(y_true_clean) + 1e-8))
        mape = float(np.mean(mape_values[np.isfinite(mape_values)]) * 100) if np.any(np.isfinite(mape_values)) else 0.0
        
        smape_denom = np.abs(y_true_clean) + np.abs(y_pred_clean) + 1e-8
        smape_values = 2 * np.abs(y_true_clean - y_pred_clean) / smape_denom
        smape = float(np.mean(smape_values[np.isfinite(smape_values)]) * 100) if np.any(np.isfinite(smape_values)) else 0.0
        
        mse = float(mse) if np.isfinite(mse) else 0.0
        mae = float(mae) if np.isfinite(mae) else 0.0
        r2 = float(r2) if np.isfinite(r2) else 0.0
        
        print(f"    📊 Calculated metrics: MSE={mse}, MAE={mae}, R2={r2}, MAPE={mape}, SMAPE={smape}")
        
        return {'MSE': mse, 'MAE': mae, 'R2': r2, 'MAPE': mape, 'SMAPE': smape}
    
    def count_parameters(self, model):
        return sum(p.numel() for p in model.parameters() if p.requires_grad)

    def objective(self, trial, model_type):
        try:
            # LSTM Model
            if model_type == 'LSTM':
                n_layers = trial.suggest_int('n_layers', 1, 3)
                lstm_units = trial.suggest_int('lstm_units', 32, 128, step=32)
                dropout = trial.suggest_float('dropout', 0.1, 0.5)
                learning_rate = trial.suggest_float('learning_rate', 1e-4, 1e-2, log=True)
                
                model = LSTMModel(self.n_features, self.seq_length, self.prediction_horizon,
                                n_layers, lstm_units, dropout).to(device)
            
            # GRU Model
            elif model_type == 'GRU':
                n_layers = trial.suggest_int('n_layers', 1, 3)
                gru_units = trial.suggest_int('gru_units', 32, 128, step=32)
                dropout = trial.suggest_float('dropout', 0.1, 0.5)
                learning_rate = trial.suggest_float('learning_rate', 1e-4, 1e-2, log=True)
                
                model = GRUModel(self.n_features, self.seq_length, self.prediction_horizon,
                            n_layers, gru_units, dropout).to(device)
            
            # TCN Model
            elif model_type == 'TCN':
                n_filters = trial.suggest_int('n_filters', 32, 128, step=32)
                kernel_size = trial.suggest_int('kernel_size', 3, 7, step=2)
                n_layers = trial.suggest_int('n_layers', 2, 6)
                dropout = trial.suggest_float('dropout', 0.1, 0.4)
                learning_rate = trial.suggest_float('learning_rate', 1e-4, 1e-2, log=True)
                
                model = TCNModel(self.n_features, self.seq_length, self.prediction_horizon,
                            n_filters, kernel_size, n_layers, dropout).to(device)
            
            # TST Model
            elif model_type == 'TST':
                d_model = trial.suggest_categorical('d_model', [64, 128, 256])
                valid_heads = [h for h in [4, 8] if d_model % h == 0]
                if not valid_heads:
                    valid_heads = [4]
                n_heads = trial.suggest_categorical('n_heads', valid_heads)
                n_layers = trial.suggest_int('n_layers', 2, 4)
                dropout = trial.suggest_float('dropout', 0.1, 0.3)
                learning_rate = trial.suggest_float('learning_rate', 1e-4, 1e-2, log=True)
                
                model = TSTModel(self.n_features, self.seq_length, self.prediction_horizon,
                                d_model, n_heads, n_layers, dropout).to(device)
            
            # TFT Model
            elif model_type == 'TFT':
                d_model = trial.suggest_categorical('d_model', [64, 128, 256])
                valid_heads = [h for h in [4, 8] if d_model % h == 0]
                if not valid_heads:
                    valid_heads = [4]
                n_heads = trial.suggest_categorical('n_heads', valid_heads)
                n_layers = trial.suggest_int('n_layers', 2, 4)
                dropout = trial.suggest_float('dropout', 0.1, 0.3)
                learning_rate = trial.suggest_float('learning_rate', 1e-4, 1e-2, log=True)
                
                model = TFTModel(self.n_features, self.seq_length, self.prediction_horizon,
                                d_model, n_heads, n_layers, dropout).to(device)
            
            # Informer Model
            elif model_type == 'Informer':
                d_model = trial.suggest_categorical('d_model', [64, 128, 256])
                valid_heads = [h for h in [4, 8] if d_model % h == 0]
                if not valid_heads:
                    valid_heads = [4]
                n_heads = trial.suggest_categorical('n_heads', valid_heads)
                n_layers = trial.suggest_int('n_layers', 2, 4)
                dropout = trial.suggest_float('dropout', 0.1, 0.3)
                learning_rate = trial.suggest_float('learning_rate', 1e-4, 1e-2, log=True)
                
                model = InformerModel(self.n_features, self.seq_length, self.prediction_horizon,
                                     d_model, n_heads, n_layers, dropout).to(device)
            
            # Autoformer Model
            elif model_type == 'Autoformer':
                d_model = trial.suggest_categorical('d_model', [64, 128, 256])
                valid_heads = [h for h in [4, 8] if d_model % h == 0]
                if not valid_heads:
                    valid_heads = [4]
                n_heads = trial.suggest_categorical('n_heads', valid_heads)
                n_layers = trial.suggest_int('n_layers', 2, 4)
                dropout = trial.suggest_float('dropout', 0.1, 0.3)
                learning_rate = trial.suggest_float('learning_rate', 1e-4, 1e-2, log=True)
                
                model = AutoformerModel(self.n_features, self.seq_length, self.prediction_horizon,
                                       d_model, n_heads, n_layers, dropout).to(device)
            
            # N-BEATS Model
            elif model_type == 'NBEATS':
                n_stacks = trial.suggest_int('n_stacks', 2, 4)
                n_blocks = trial.suggest_int('n_blocks', 2, 4)
                hidden_size = trial.suggest_int('hidden_size', 64, 256, step=64)
                theta_size = trial.suggest_int('theta_size', 8, 32, step=8)
                dropout = trial.suggest_float('dropout', 0.1, 0.3)
                learning_rate = trial.suggest_float('learning_rate', 1e-4, 1e-2, log=True)
                
                model = NBEATSModel(self.n_features, self.seq_length, self.prediction_horizon,
                                   n_stacks, n_blocks, hidden_size, theta_size, dropout).to(device)
            
            # DeepAR Model
            elif model_type == 'DeepAR':
                hidden_size = trial.suggest_int('hidden_size', 32, 128, step=32)
                n_layers = trial.suggest_int('n_layers', 1, 3)
                dropout = trial.suggest_float('dropout', 0.1, 0.4)
                learning_rate = trial.suggest_float('learning_rate', 1e-4, 1e-2, log=True)

                model = DeepARModel(self.n_features, self.seq_length, self.prediction_horizon,
                                   hidden_size, n_layers, dropout).to(device)

            # PatchTST Model
            elif model_type == 'PatchTST':
                d_model = trial.suggest_categorical('d_model', [64, 128, 256])
                valid_heads = [h for h in [4, 8] if d_model % h == 0]
                if not valid_heads:
                    valid_heads = [4]
                n_heads = trial.suggest_categorical('n_heads', valid_heads)
                n_layers = trial.suggest_int('n_layers', 2, 4)
                dropout = trial.suggest_float('dropout', 0.1, 0.3)
                learning_rate = trial.suggest_float('learning_rate', 1e-4, 1e-2, log=True)

                model = PatchTSTModel(self.n_features, self.seq_length, self.prediction_horizon,
                                      d_model, n_heads, n_layers, dropout).to(device)

            # iTransformer Model
            elif model_type == 'iTransformer':
                d_model = trial.suggest_categorical('d_model', [64, 128, 256])
                valid_heads = [h for h in [4, 8] if d_model % h == 0]
                if not valid_heads:
                    valid_heads = [4]
                n_heads = trial.suggest_categorical('n_heads', valid_heads)
                n_layers = trial.suggest_int('n_layers', 2, 4)
                dropout = trial.suggest_float('dropout', 0.1, 0.3)
                learning_rate = trial.suggest_float('learning_rate', 1e-4, 1e-2, log=True)

                model = iTransformerModel(self.n_features, self.seq_length, self.prediction_horizon,
                                          d_model, n_heads, n_layers, dropout).to(device)

            else:
                raise ValueError(f"Unknown model type: {model_type}")
            
            optimizer = optim.Adam(model.parameters(), lr=learning_rate)
            criterion = nn.MSELoss()
            
            train_dataset = TensorDataset(self.X_train, self.y_train.squeeze())
            train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)
            
            val_dataset = TensorDataset(self.X_val, self.y_val.squeeze())
            val_loader = DataLoader(val_dataset, batch_size=self.batch_size)
            
            best_val_loss = float('inf')
            patience_counter = 0
            
            for epoch in range(self.epochs):
                model.train()
                for X_batch, y_batch in train_loader:
                    optimizer.zero_grad()
                    y_pred = model(X_batch)
                    loss = criterion(y_pred, y_batch)
                    
                    if not torch.isfinite(loss):
                        loss = torch.tensor(1e6, device=device, dtype=torch.float32)
                    
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                
                model.eval()
                val_loss = 0
                with torch.no_grad():
                    for X_batch, y_batch in val_loader:
                        y_pred = model(X_batch)
                        val_loss += criterion(y_pred, y_batch).item()
                
                val_loss /= len(val_loader)
                
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                else:
                    patience_counter += 1
                
                if patience_counter >= 5:
                    break
            
            del model
            torch.cuda.empty_cache()
            
            return best_val_loss
        
        except Exception as e:
            print(f"⚠️ Trial failed for {model_type}: {e}")
            torch.cuda.empty_cache()
            return float('inf')

    def optimize_hyperparameters(self, model_type, n_trials=5):
        print(f"\n🔍 Optimizing hyperparameters for {model_type} ({n_trials} trials)...")
        
        study = optuna.create_study(direction='minimize', sampler=TPESampler())
        
        start_time = time.time()
        study.optimize(lambda trial: self.objective(trial, model_type), n_trials=n_trials, show_progress_bar=True)
        optimization_time = time.time() - start_time
        
        self.studies[model_type] = study
        self.best_params[model_type] = study.best_params
        
        self._save_hyperparameters(model_type, study.best_params, study.best_value, n_trials, optimization_time)
        
        print(f"✅ Optimization completed for {model_type}. Best value: {study.best_value:.6f}")
        print(f"⏱️ Optimization time: {optimization_time:.2f} seconds")
        print(f"🎯 Best params: {study.best_params}")
        
        return study.best_params
    
    def train_best_model(self, model_type):
        print(f"\n🚀 Training {model_type} with best hyperparameters...")
        
        params = self.best_params[model_type]
        learning_rate = params.get('learning_rate', 0.001)
        
        try:
            # LSTM Model
            if model_type == 'LSTM':
                model = LSTMModel(self.n_features, self.seq_length, self.prediction_horizon,
                                params['n_layers'], params['lstm_units'], params['dropout']).to(device)
            
            # GRU Model
            elif model_type == 'GRU':
                model = GRUModel(self.n_features, self.seq_length, self.prediction_horizon,
                               params['n_layers'], params['gru_units'], params['dropout']).to(device)
            
            # TCN Model
            elif model_type == 'TCN':
                model = TCNModel(self.n_features, self.seq_length, self.prediction_horizon,
                               params['n_filters'], params['kernel_size'], params['n_layers'],
                               params['dropout']).to(device)
            
            # TST Model
            elif model_type == 'TST':
                model = TSTModel(self.n_features, self.seq_length, self.prediction_horizon,
                                params['d_model'], params['n_heads'], params['n_layers'],
                                params['dropout']).to(device)
            
            # TFT Model
            elif model_type == 'TFT':
                model = TFTModel(self.n_features, self.seq_length, self.prediction_horizon,
                                params['d_model'], params['n_heads'], params['n_layers'],
                                params['dropout']).to(device)
            
            # Informer Model
            elif model_type == 'Informer':
                model = InformerModel(self.n_features, self.seq_length, self.prediction_horizon,
                                     params['d_model'], params['n_heads'], params['n_layers'],
                                     params['dropout']).to(device)
            
            # Autoformer Model
            elif model_type == 'Autoformer':
                model = AutoformerModel(self.n_features, self.seq_length, self.prediction_horizon,
                                       params['d_model'], params['n_heads'], params['n_layers'],
                                       params['dropout']).to(device)
            
            # N-BEATS Model
            elif model_type == 'NBEATS':
                model = NBEATSModel(self.n_features, self.seq_length, self.prediction_horizon,
                                   params['n_stacks'], params['n_blocks'], params['hidden_size'],
                                   params['theta_size'], params['dropout']).to(device)
            
            # DeepAR Model
            elif model_type == 'DeepAR':
                model = DeepARModel(self.n_features, self.seq_length, self.prediction_horizon,
                                   params['hidden_size'], params['n_layers'], params['dropout']).to(device)

            # PatchTST Model
            elif model_type == 'PatchTST':
                model = PatchTSTModel(self.n_features, self.seq_length, self.prediction_horizon,
                                      params['d_model'], params['n_heads'], params['n_layers'],
                                      params['dropout']).to(device)

            # iTransformer Model
            elif model_type == 'iTransformer':
                model = iTransformerModel(self.n_features, self.seq_length, self.prediction_horizon,
                                          params['d_model'], params['n_heads'], params['n_layers'],
                                          params['dropout']).to(device)

            else:
                raise ValueError(f"Unknown model type: {model_type}")
            
            print(f"🧠 Model built. Parameters: {self.count_parameters(model):,}")
            
            optimizer = optim.Adam(model.parameters(), lr=learning_rate)
            criterion = nn.MSELoss()
            
            train_dataset = TensorDataset(self.X_train, self.y_train.squeeze())
            train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)
            
            val_dataset = TensorDataset(self.X_val, self.y_val.squeeze())
            val_loader = DataLoader(val_dataset, batch_size=self.batch_size)
            
            best_val_loss = float('inf')
            patience_counter = 0
            
            print(f"🔄 Training for {self.final_epochs} epochs...")
            start_time = time.time()
            
            for epoch in range(self.final_epochs):
                model.train()
                for X_batch, y_batch in train_loader:
                    optimizer.zero_grad()
                    y_pred = model(X_batch)
                    loss = criterion(y_pred, y_batch)
                    
                    if not torch.isfinite(loss):
                        loss = torch.tensor(1e6, device=device, dtype=torch.float32)
                    
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                
                model.eval()
                val_loss = 0
                with torch.no_grad():
                    for X_batch, y_batch in val_loader:
                        y_pred = model(X_batch)
                        val_loss += criterion(y_pred, y_batch).item()
                
                val_loss /= len(val_loader)
                
                if (epoch + 1) % 10 == 0:
                    print(f"📈 Epoch {epoch + 1}/{self.final_epochs}, Val Loss: {val_loss:.6f}")
                
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                else:
                    patience_counter += 1
                
                if patience_counter >= 10:
                    break
            
            training_time = time.time() - start_time
            print(f"✅ Training completed in {training_time:.2f} seconds")
            
            model.eval()
            with torch.no_grad():
                predictions = model(self.X_test).cpu().numpy()
            
            predictions = predictions.reshape(-1, self.prediction_horizon, 1)
            
            metrics = self.calculate_metrics(self.y_test, predictions)
            n_parameters = self.count_parameters(model)
            
            model_path = self._save_model(model_type, model)
            
            self.models[model_type] = model
            self.results[model_type] = {**metrics, 'training_time': training_time, 'n_parameters': n_parameters, 'model_path': str(model_path)}
            
            self._save_performance_metrics(model_type, metrics, training_time, n_parameters, str(model_path), predictions)
            
            print(f"\n🎯 {model_type} Results Summary:")
            print(f"  📊 R² Score: {metrics['R2']:.4f}")
            print(f"  📉 RMSE: {metrics['MSE']**0.5:.4f}")
            print(f"  📏 MAE: {metrics['MAE']:.4f}")
            print(f"  📐 MAPE: {metrics['MAPE']:.2f}%")
            print(f"  📊 SMAPE: {metrics['SMAPE']:.2f}%")
            print(f"  🔢 Parameters: {n_parameters:,}")
            print(f"  ⏱️ Training Time: {training_time:.2f}s")
            
            return model, predictions
        
        except Exception as e:
            print(f"❌ ERROR in train_best_model for {model_type}: {e}")
            import traceback
            traceback.print_exc()
            raise

    def _save_model(self, model_type, model):
        """Save model: results/{primary_use}/{model_type}.pt"""
        try:
            model_path = self.main_dir / f"{model_type.lower()}.pt"
            params = self.best_params.get(model_type, {})
            
            checkpoint = {
                'model_type': model_type,
                'state_dict': model.state_dict(),
                'hyperparameters': params,
                'seq_length': self.seq_length,
                'n_features': self.n_features,
                'prediction_horizon': self.prediction_horizon,
                'n_parameters': self.count_parameters(model),
                'primary_use': self.primary_use,
                'option_number': self.option_number,
                'training_config': {
                    'epochs': self.epochs,
                    'final_epochs': self.final_epochs,
                    'batch_size': self.batch_size,
                    'learning_rate': params.get('learning_rate', 0.001)
                },
                'timestamp': datetime.now().isoformat(),
                'pytorch_version': torch.__version__,
                'cuda_available': torch.cuda.is_available(),
                'save_version': '2.0'
            }
            
            torch.save(checkpoint, str(model_path))
            print(f"💾 Saved {model_type} model to {model_path}")
            
            return model_path

        except Exception as e:
            print(f"❌ Could not save model: {e}")
            import traceback
            traceback.print_exc()
            return None

    def _save_hyperparameters(self, model_name, params, best_value, n_trials, opt_time):
        """Save hyperparameters to database (primary_use only)"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT OR REPLACE INTO hyperparameter_optimization 
                (primary_use, model_name, option_number, best_hyperparameters, best_value, 
                 optimization_time, n_trials, timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ''', (self.primary_use, model_name, self.option_number, json.dumps(params), 
                  best_value, opt_time, n_trials, datetime.now().isoformat()))
            
            conn.commit()
            conn.close()
            print(f"💾 Saved hyperparameters to database")
        except Exception as e:
            print(f"⚠️ Could not save hyperparameters: {e}")
    
    def _save_performance_metrics(self, model_name, metrics, training_time, n_parameters, model_path, predictions):
        """Save performance metrics including predictions as JSON (primary_use only)"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            mse = float(metrics.get('MSE', 0.0))
            mae = float(metrics.get('MAE', 0.0))
            r2 = float(metrics.get('R2', 0.0))
            mape = float(metrics.get('MAPE', 0.0))
            smape = float(metrics.get('SMAPE', 0.0))
            training_time = float(training_time) if training_time else 0.0
            n_parameters = int(n_parameters) if n_parameters else 0
            
            y_true_np = self.y_test.cpu().numpy() if torch.is_tensor(self.y_test) else self.y_test
            y_pred_np = predictions.cpu().numpy() if torch.is_tensor(predictions) else predictions
            
            y_true_flat = y_true_np.flatten().tolist()
            y_pred_flat = y_pred_np.flatten().tolist()
            
            true_values_json = json.dumps(y_true_flat)
            predicted_values_json = json.dumps(y_pred_flat)
            
            print(f"    📊 Saving {len(y_true_flat)} predictions to database")
            
            cursor.execute('''
                INSERT OR REPLACE INTO prediction_performance 
                (primary_use, model_name, option_number, mse, mae, r2, mape, smape, 
                 n_parameters, training_time, model_path, true_values_json, predicted_values_json, timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (self.primary_use, model_name, self.option_number, mse, mae, r2, mape, smape,
                  n_parameters, training_time, model_path, true_values_json, predicted_values_json,
                  datetime.now().isoformat()))
            
            conn.commit()
            conn.close()
            print(f"💾 Saved performance metrics to database")
            print(f"📊 MSE: {mse:.4f}, MAE: {mae:.4f}, R2: {r2:.4f}, MAPE: {mape:.2f}%, SMAPE: {smape:.2f}%")
        except Exception as e:
            print(f"❌ ERROR saving performance metrics: {e}")
            import traceback
            traceback.print_exc()
    
    def _check_all_models_status(self, models):
        """Check status of all models at once - returns complete, incomplete, and missing"""
        complete_models = []
        incomplete_models = []
        missing_models = []
        
        for model_type in models:
            status = self._check_existing_results(model_type)
            
            if status['complete']:
                complete_models.append(model_type)
            elif status['hyperparameters'] or status['performance'] or status['file_exists']:
                # Has some parts but not all - incomplete
                incomplete_models.append(model_type)
            else:
                # Nothing exists
                missing_models.append(model_type)
        
        return {
            'complete': complete_models,
            'incomplete': incomplete_models,
            'missing': missing_models
        }
    
    def _get_existing_option_number(self):
        """Extract option_number from existing results in database"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT option_number FROM prediction_performance 
                WHERE primary_use = ? 
                LIMIT 1
            ''', (self.primary_use,))
            
            result = cursor.fetchone()
            conn.close()
            
            if result and result[0] is not None:
                return int(result[0])
            
            return None
        except Exception as e:
            print(f"⚠️ Could not get existing option_number: {e}")
            return None
    
    def _check_existing_results(self, model_name):
        """Check if complete results exist in BOTH database AND files (primary_use only)"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Check hyperparameter_optimization table
        cursor.execute('''
            SELECT COUNT(*) FROM hyperparameter_optimization 
            WHERE primary_use = ? AND model_name = ?
        ''', (self.primary_use, model_name))
        has_hyperparams = cursor.fetchone()[0] > 0

        # Check prediction_performance table
        cursor.execute('''
            SELECT COUNT(*) FROM prediction_performance 
            WHERE primary_use = ? AND model_name = ?
        ''', (self.primary_use, model_name))
        has_performance = cursor.fetchone()[0] > 0

        # Check if predictions exist in database
        cursor.execute('''
            SELECT true_values_json, predicted_values_json FROM prediction_performance 
            WHERE primary_use = ? AND model_name = ?
        ''', (self.primary_use, model_name))
        result = cursor.fetchone()
        has_predictions = bool(result and result[0] not in (None, '', '[]') and result[1] not in (None, '', '[]'))

        # Check if model file actually exists on disk
        cursor.execute('''
            SELECT model_path FROM prediction_performance 
            WHERE primary_use = ? AND model_name = ?
        ''', (self.primary_use, model_name))
        path_result = cursor.fetchone()
        
        file_exists = False
        if path_result and path_result[0]:
            model_file = Path(path_result[0])
            file_exists = model_file.exists()
            if not file_exists:
                print(f"  ⚠️ Database has entry but file missing: {model_file}")

        conn.close()

        return {
            'hyperparameters': has_hyperparams,
            'performance': has_performance,
            'predictions': has_predictions,
            'file_exists': file_exists,
            'complete': has_hyperparams and has_performance and has_predictions and file_exists
        }
    
    def _load_existing_hyperparameters(self, model_name):
        """Load hyperparameters from database (primary_use only)"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT best_hyperparameters FROM hyperparameter_optimization 
                WHERE primary_use = ? AND model_name = ?
            ''', (self.primary_use, model_name))
            
            result = cursor.fetchone()
            if result:
                self.best_params[model_name] = json.loads(result[0])
                print(f"📂 Loaded existing hyperparameters for {model_name}")
            
            conn.close()
        except Exception as e:
            print(f"⚠️ Could not load hyperparameters: {e}")
    
    def _validate_and_cleanup_database(self, model_type):
        """Validate database entries match actual files and cleanup stale entries (primary_use only)"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Check if model file path exists in database
            cursor.execute('''
                SELECT model_path FROM prediction_performance 
                WHERE primary_use = ? AND model_name = ?
            ''', (self.primary_use, model_type))
            
            result = cursor.fetchone()
            if result and result[0]:
                model_path = Path(result[0])
                
                # Always delete entries (either stale or for replacement)
                if not model_path.exists():
                    print(f"  🔧 Database entry exists but model file missing: {model_path}")
                
                print(f"  🗑️ Removing database entries for {model_type}...")
                
                # Delete from both tables
                cursor.execute('''
                    DELETE FROM prediction_performance 
                    WHERE primary_use = ? AND model_name = ?
                ''', (self.primary_use, model_type))
                
                cursor.execute('''
                    DELETE FROM hyperparameter_optimization 
                    WHERE primary_use = ? AND model_name = ?
                ''', (self.primary_use, model_type))
                
                conn.commit()
                print(f"  ✅ Cleaned up entries for {model_type}")
            
            conn.close()
        except Exception as e:
            print(f"  ⚠️ Error during validation: {e}")
    
    def run_single_model_evaluation(self, model_type, n_trials=5):
        """Evaluate single model with progressive epoch increase on retries"""
        print(f"\n{'='*70}")
        print(f"🤖 EVALUATING {model_type}")
        print(f"🏢 Primary Use: {self.primary_use} | 📊 Option: {self.option_number}")
        if self.auto_retry_on_poor_performance:
            print(f"🔄 Auto-retry enabled: Will retry if R² < {self.r2_threshold} or SMAPE > {self.smape_threshold}")
            print(f"📈 Epochs will increase: {self.final_epochs} → {self.final_epochs*2} → {self.final_epochs*4}")
        print(f"{'='*70}")
        
        existing = self._check_existing_results(model_type)
        
        retry_count = 0
        performance_met = False
        
        while retry_count <= self.max_retries and not performance_met:
            try:
                # Calculate epochs for this iteration (double each retry)
                current_final_epochs = self.final_epochs * (2 ** retry_count)
                
                if retry_count > 0:
                    print(f"\n🔄 RETRY ATTEMPT {retry_count}/{self.max_retries}")
                    print(f"   Previous results did not meet thresholds.")
                    print(f"   📈 Increasing final_epochs: {self.final_epochs * (2 ** (retry_count-1))} → {current_final_epochs}")
                
                # Load or optimize hyperparameters
                if not existing['hyperparameters'] or retry_count > 0:
                    print(f"\n🔍 STEP 1/2: Optimizing hyperparameters for {model_type}...")
                    self.optimize_hyperparameters(model_type, n_trials)
                else:
                    print(f"\n📂 STEP 1/2: Loading existing hyperparameters for {model_type}")
                    self._load_existing_hyperparameters(model_type)
                
                # Train model with current epoch count
                if model_type in self.best_params or existing['hyperparameters']:
                    print(f"\n🚀 STEP 2/2: Training {model_type} with {current_final_epochs} epochs...")
                    
                    # Temporarily override final_epochs for this training
                    original_final_epochs = self.final_epochs
                    self.final_epochs = current_final_epochs
                    
                    model, predictions = self.train_best_model(model_type)
                    
                    # Restore original
                    self.final_epochs = original_final_epochs
                    
                    # Check if performance meets thresholds
                    if model_type in self.results:
                        metrics = self.results[model_type]
                        r2 = metrics.get('R2', -999)
                        smape = metrics.get('SMAPE', 999)
                        
                        meets_r2 = r2 >= self.r2_threshold
                        meets_smape = smape <= self.smape_threshold
                        
                        print(f"\n📊 Quality Check (Epochs: {current_final_epochs}):")
                        print(f"   R²: {r2:.4f} {'✅' if meets_r2 else '❌'} (threshold: {self.r2_threshold})")
                        print(f"   SMAPE: {smape:.2f}% {'✅' if meets_smape else '❌'} (threshold: {self.smape_threshold})")
                        
                        if meets_r2 and meets_smape:
                            performance_met = True
                            print(f"   ✅ Performance thresholds MET!")
                        elif self.auto_retry_on_poor_performance and retry_count < self.max_retries:
                            print(f"   ⚠️ Performance thresholds NOT met")
                            retry_count += 1
                            # Clean up for retry
                            self._validate_and_cleanup_database(model_type)
                        else:
                            # Either auto_retry disabled or max retries reached
                            if not self.auto_retry_on_poor_performance:
                                print(f"   ℹ️ Auto-retry disabled - keeping results")
                            else:
                                print(f"   ⚠️ Max retries ({self.max_retries}) reached - keeping best results")
                            performance_met = True  # Stop retrying
                    else:
                        performance_met = True  # No metrics, stop retrying
                
                if performance_met:
                    print(f"\n🎉 {model_type} evaluation COMPLETED!")
                    break
            
            except Exception as e:
                print(f"\n❌ ERROR with {model_type}: {e}")
                import traceback
                traceback.print_exc()
                torch.cuda.empty_cache()
                
                if retry_count < self.max_retries and self.auto_retry_on_poor_performance:
                    print(f"   🔄 Will retry due to error...")
                    retry_count += 1
                else:
                    break
    
    def run_complete_evaluation(self, models=None, n_trials=5):
        """Run complete evaluation for all models with smart pre-checking"""
        if models is None:
            models = list(MODEL_REGISTRY.keys())
        
        print("="*80)
        print("🚀 PYTORCH TIME SERIES PREDICTION EVALUATION")
        print(f"🏢 Primary Use: {self.primary_use}")
        print(f"💾 Database: {self.db_path}")
        print(f"📁 Results Directory: {self.main_dir}")
        print(f"⚙️ Epochs: {self.epochs} (optimization) / {self.final_epochs} (final training)")
        print(f"🤖 Models to evaluate: {', '.join(models)}")
        print("="*80)
        
        # STEP 1: Check status of all models
        print("\n🔍 Checking existing results for all models...")
        status = self._check_all_models_status(models)
        
        complete_models = status['complete']
        incomplete_models = status['incomplete']
        missing_models = status['missing']
        
        print(f"\n📊 Status Summary:")
        print(f"  ✅ Complete (all 3 parts): {len(complete_models)} models")
        if complete_models:
            print(f"     {', '.join(complete_models)}")
        print(f"  ⚠️  Incomplete (missing parts): {len(incomplete_models)} models")
        if incomplete_models:
            print(f"     {', '.join(incomplete_models)}")
        print(f"  ❌ Not started: {len(missing_models)} models")
        if missing_models:
            print(f"     {', '.join(missing_models)}")
        
        # STEP 2: Ask user about replacement ONCE if any complete models exist
        user_wants_replace = False
        if complete_models and not self.force_replace:
            print(f"\n{'='*80}")
            print(f"📢 EXISTING RESULTS FOUND")
            print(f"{'='*80}")
            print(f"The following models already have complete results:")
            for model in complete_models:
                print(f"  ✓ {model}")
            print()
            
            replace_input = input("❓ Do you want to REPLACE these existing results? (Y/n): ").strip().lower()
            user_wants_replace = (replace_input != 'n')
            
            if user_wants_replace:
                print("🔄 User chose to REPLACE existing results")
            else:
                print("⭐ User chose to SKIP existing results")
        elif self.force_replace:
            user_wants_replace = True
            print("\n🔄 Force replace enabled - will overwrite all existing results")
        
        # STEP 3: Determine which models to process
        models_to_process = []
        
        # Add incomplete models (auto-fix without asking)
        for model in incomplete_models:
            models_to_process.append(model)
            print(f"  🔧 {model}: Incomplete - will auto-fix")
        
        # Add missing models
        for model in missing_models:
            models_to_process.append(model)
            print(f"  ▶️ {model}: Not started - will process")
        
        # Add complete models if user wants to replace
        if user_wants_replace:
            for model in complete_models:
                models_to_process.append(model)
                print(f"  🔄 {model}: Will replace existing")
        else:
            for model in complete_models:
                print(f"  ⭐ {model}: Skipping (complete)")
        
        if not models_to_process:
            print(f"\n✅ All selected models are complete and user chose not to replace.")
            print(f"Nothing to do!")
            return
        
        print(f"\n📋 Models to process: {', '.join(models_to_process)}")
        
        # STEP 4: Process models
        print(f"\n{'='*80}")
        print(f"🔄 PROCESSING MODELS")
        print(f"{'='*80}")
        
        for model_type in tqdm(models_to_process, desc="🔄 Evaluating Models", unit="model"):
            # Clean up incomplete results first
            if model_type in incomplete_models or user_wants_replace:
                self._validate_and_cleanup_database(model_type)
            
            self.run_single_model_evaluation(model_type, n_trials)
            torch.cuda.empty_cache()
        
        print("\n" + "="*80)
        print("🎉 EVALUATION COMPLETED")
        print(f"📁 Results saved to: {self.main_dir}")
        print(f"💾 Database: {self.db_path}")
        print("="*80)


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def run_time_series_evaluation(container, primary_use, option_number,
                              models=None, n_trials=5, results_base_dir="results",
                              db_path=BENCHMARK_DB,
                              epochs=10, final_epochs=30, batch_size=32, force_replace=False,
                              smape_threshold=15.0, r2_threshold=0.20,
                              auto_retry_on_poor_performance=True, max_retries=3):
    if models is None:
        models = list(MODEL_REGISTRY.keys())
    
    predictor = TimeSeriesPredictor(
        container=container,
        primary_use=primary_use,
        option_number=option_number,
        results_base_dir=results_base_dir,
        db_path=db_path,
        epochs=epochs,
        final_epochs=final_epochs,
        batch_size=batch_size,
        force_replace=force_replace,
        smape_threshold=smape_threshold,
        r2_threshold=r2_threshold,
        auto_retry_on_poor_performance=auto_retry_on_poor_performance,
        max_retries=max_retries
    )
    
    predictor.run_complete_evaluation(models, n_trials)
    return predictor


def query_results_from_database(db_path=BENCHMARK_DB, primary_use=None, model_name=None):
    """Query results from database (primary_use only)"""
    conn = sqlite3.connect(db_path)
    
    where_conditions = []
    params = []
    
    if primary_use:
        where_conditions.append("primary_use = ?")
        params.append(primary_use)
    
    if model_name:
        where_conditions.append("model_name = ?")
        params.append(model_name)
    
    where_clause = ""
    if where_conditions:
        where_clause = "WHERE " + " AND ".join(where_conditions)
    
    hyperparams_query = f"SELECT * FROM hyperparameter_optimization {where_clause}"
    hyperparams_df = pd.read_sql_query(hyperparams_query, conn, params=params)
    
    performance_query = f"SELECT * FROM prediction_performance {where_clause}"
    performance_df = pd.read_sql_query(performance_query, conn, params=params)
    
    conn.close()
    
    return {
        'hyperparameters': hyperparams_df,
        'performance': performance_df
    }


def get_best_models_by_primary_use(db_path=BENCHMARK_DB):
    """Get best model for each primary_use"""
    conn = sqlite3.connect(db_path)
    
    query = '''
        SELECT 
            primary_use,
            model_name,
            option_number,
            r2,
            mse,
            mae,
            mape,
            smape,
            training_time,
            n_parameters
        FROM prediction_performance
        WHERE (primary_use, r2) IN (
            SELECT primary_use, MAX(r2)
            FROM prediction_performance
            GROUP BY primary_use
        )
        ORDER BY primary_use
    '''
    
    best_models_df = pd.read_sql_query(query, conn)
    conn.close()
    return best_models_df


primary_use_options = {
    # BDG2 Dataset (hourly)
    'parking': 23, 'lodging': 149, 'office': 296, 'education': 604,
    'retail': 11, 'assembly': 203, 'other': 26, 'public': 166,
    'warehouse': 14, 'food': 6, 'utility': 4, 'health': 27,
    'religion': 3, 'science': 7, 'industrial': 11, 'services': 9,
    'unknown': 19,
    # London Hydro (hourly)
    'residential': 19,
    # COFACTOR (hourly and daily)
    'cofactor': 45,
    'cofactor_daily': 45,
    # Challenger (10-minute intervals, 0=total + 1-8=zones)
    'challenger': 9,
    # UNICON (15-minute intervals)
    'unicon': 64
}


def find_good_option(primary_use, db_path=ENERGY_DB, scale_type="both", smape_threshold=15, r2_threshold=0.20, device='cpu'):
    """Find a good option for the given primary_use with robust error handling"""
    from Functions import preprocess
    
    if isinstance(device, str):
        device = torch.device(device)
    
    def calculate_metrics(y_true, y_pred):
        y_true_np = y_true.cpu().numpy() if torch.is_tensor(y_true) else y_true
        y_pred_np = y_pred.cpu().numpy() if torch.is_tensor(y_pred) else y_pred
        y_true_flat = y_true_np.flatten()
        y_pred_flat = y_pred_np.flatten()
        mask = np.isfinite(y_true_flat) & np.isfinite(y_pred_flat)
        y_true_clean = y_true_flat[mask]
        y_pred_clean = y_pred_flat[mask]
        
        if len(y_true_clean) == 0:
            return {'smape': np.inf, 'r2': -np.inf}
        
        smape = np.mean(2 * np.abs(y_true_clean - y_pred_clean) / 
                        (np.abs(y_true_clean) + np.abs(y_pred_clean) + 1e-8)) * 100
        
        r2 = r2_score(y_true_clean, y_pred_clean)
        
        return {'smape': smape, 'r2': r2}
    
    max_option = primary_use_options.get(primary_use, 0)
    
    if max_option == 0:
        print(f"⚠️ WARNING: No options available for '{primary_use}', using option 0")
        return 0
    
    print(f"\n{'='*70}")
    print(f"🔍 Finding good option for '{primary_use}' (max: {max_option})")
    print(f"🎯 SMAPE threshold: < {smape_threshold}")
    print(f"🎯 R² threshold: > {r2_threshold}")
    print(f"{'='*70}\n")
    
    # Determine data source and database path
    if primary_use == 'cofactor':
        data_source = 'cofactor'
        db_path = COFACTOR_DB if db_path is None else db_path
    elif primary_use == 'cofactor_daily':
        data_source = 'cofactor_daily'
        db_path = COFACTOR_DB if db_path is None else db_path
    elif primary_use == 'challenger':
        data_source = 'challenger'
        db_path = CHALLENGER_DB if db_path is None else db_path
    elif primary_use == 'unicon':
        data_source = 'unicon'
        db_path = UNICON_DB if db_path is None else db_path
    elif primary_use == 'residential':
        data_source = 'london_hydro'
        db_path = ENERGY_DB if db_path is None else db_path
    else:
        data_source = 'bdg2'
        db_path = ENERGY_DB if db_path is None else db_path

    db_path = Path(db_path).resolve()
    if not db_path.exists():
        raise FileNotFoundError(f"Data DB not found: {db_path}")
    
    valid_options = []
    
    for option in range(max_option):
        print(f"🔄 Checking option {option}/{max_option-1} for {primary_use}...")
        
        try:
            container = preprocess.load_and_preprocess_data_with_sequences(
                str(db_path),
                primary_use,
                option,
                scaled=True,
                scale_type=scale_type,
                data_source=data_source
            )
            
            min_samples_train = 10
            min_samples_test = 5
            
            if (container.X_train.shape[0] < min_samples_train or 
                container.X_test.shape[0] < min_samples_test):
                print(f"  ❌ Option {option}: Dataset too small")
                continue
            
            X_train = torch.FloatTensor(container.X_train).to(device)
            y_train = torch.FloatTensor(container.y_train).to(device)
            X_test = torch.FloatTensor(container.X_test).to(device)
            y_test = torch.FloatTensor(container.y_test).to(device)
            
            seq_length = X_train.shape[1]
            n_features = X_train.shape[2]
            prediction_horizon = y_train.shape[1]
            
            model = GRUModel(n_features, seq_length, prediction_horizon, 1, 32, 0.2).to(device)
            optimizer = optim.Adam(model.parameters(), lr=0.001)
            criterion = nn.MSELoss()
            
            batch_size = min(32, max(4, X_train.shape[0] // 4))
            train_dataset = TensorDataset(X_train, y_train.squeeze())
            train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
            
            n_epochs = 10
            
            for epoch in range(n_epochs):
                model.train()
                for X_batch, y_batch in train_loader:
                    optimizer.zero_grad()
                    y_pred = model(X_batch)
                    loss = criterion(y_pred, y_batch)
                    
                    if not torch.isfinite(loss):
                        continue
                    
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
            
            model.eval()
            with torch.no_grad():
                pred = model(X_test).cpu().numpy()
            
            pred = pred.reshape(-1, prediction_horizon, 1)
            metrics = calculate_metrics(y_test.cpu().numpy(), pred)
            smape = metrics['smape']
            r2 = metrics['r2']
            
            smape_status = "✅" if smape < smape_threshold else "❌"
            r2_status = "✅" if r2 > r2_threshold else "❌"
            
            print(f"  📊 Option {option}: SMAPE = {smape:.2f} {smape_status} | R² = {r2:.4f} {r2_status}")
            
            del model, optimizer, X_train, y_train, X_test, y_test
            torch.cuda.empty_cache()
            
            if smape < smape_threshold and r2 > r2_threshold:
                print(f"\n  🎉 FOUND GOOD OPTION {option}\n")
                return option
            
            valid_options.append((option, smape, r2))
        
        except Exception as e:
            print(f"  ❌ Option {option}: Failed - {type(e).__name__}: {str(e)}")
            torch.cuda.empty_cache()
            continue
    
    if valid_options:
        valid_options.sort(key=lambda x: (-x[2], x[1]))
        best_option = valid_options[0][0]
        print(f"\n  🎯 Using best option {best_option}\n")
        return best_option
    
    print(f"\n  ⚠️ Using fallback option 0\n")
    return 0

def load_data(primary_use, option_number, **kwargs):
    from Functions import preprocess
    
    # Determine data source based on primary_use
    if primary_use == 'cofactor':
        data_source = 'cofactor'
    elif primary_use == 'cofactor_daily':
        data_source = 'cofactor_daily'
    elif primary_use == 'challenger':
        data_source = 'challenger'
    elif primary_use == 'unicon':
        data_source = 'unicon'
    elif primary_use == 'residential':
        data_source = 'london_hydro'
    else:
        data_source = 'bdg2'
    
    return preprocess.load_and_preprocess_data_with_sequences(
        None,  # db_path will be auto-selected based on data_source
        primary_use,
        option_number,
        scaled=True,
        scale_type="both",
        data_source=data_source
    )


def get_user_inputs_ts():
    print("🚀 === PyTorch Time Series Model Evaluation Configuration ===")
    
    # Load saved configuration
    saved_config = load_user_configuration(BENCHMARK_DB)
    
    print("\n📊 Current Default Settings:")
    print(f"   SMAPE threshold: {saved_config['smape_threshold']}")
    print(f"   R² threshold: {saved_config['r2_threshold']}")
    print(f"   Optimization trials: {saved_config['n_trials']}")
    print(f"   Optimization epochs: {saved_config['epochs']}")
    print(f"   Final training epochs: {saved_config['final_epochs']}")
    print(f"   Batch size: {saved_config['batch_size']}")
    print(f"   Auto-retry on poor performance: {'Yes' if saved_config['auto_retry_on_poor_performance'] else 'No'}")
    print(f"   Max retries: {saved_config['max_retries']}")
    
    # ADD THIS SECTION:
    print("\n⏱️ Default Sequence Lengths (input→output):")
    print("   Hourly data (BDG2/London/COFACTOR): 48→24 hours")
    print("   Daily data (COFACTOR): 14→7 days")
    print("   10-min data (Challenger): 48→24 steps (8→4 hours)")
    print("   15-min data (UNICON): 32→16 steps (8→4 hours)")
    print("   💡 To modify: edit load_and_preprocess_data_with_sequences() in preprocess.py")
    
    available_primary_uses = [
        # BDG2 (hourly)
        'parking', 'lodging', 'office', 'education', 'retail', 'assembly',
        'other', 'public', 'warehouse', 'food', 'utility', 'health',
        'religion', 'science', 'industrial', 'services', 'unknown',
        # London Hydro (hourly)
        'residential',
        # COFACTOR (hourly and daily)
        'cofactor', 'cofactor_daily',
        # Challenger (10-minute)
        'challenger',
        # UNICON (15-minute)
        'unicon'
    ]
    
    print("\n📋 Available primary uses:")
    for i, use in enumerate(available_primary_uses):
        if use == 'cofactor':
            marker = " (45 buildings, hourly)"
        elif use == 'cofactor_daily':
            marker = " (45 buildings, daily)"
        elif use == 'challenger':
            marker = " (1 building + 8 zones, 10-min)"
        elif use == 'unicon':
            marker = " (64 buildings, 15-min)"
        elif use == 'residential':
            marker = " (19 buildings, hourly)"
        else:
            marker = " (BDG2, hourly)"
        print(f"  {i}: {use}{marker}")
    
    primary_uses_input = input("🎯 Enter primary use numbers (comma-separated, or 'all'): ").strip()
    
    if primary_uses_input.lower() == 'all':
        primary_uses = available_primary_uses
    else:
        selected_indices = [int(idx.strip()) for idx in primary_uses_input.split(',')]
        primary_uses = [available_primary_uses[idx] for idx in selected_indices if 0 <= idx < len(available_primary_uses)]
    
    available_models = list(MODEL_REGISTRY.keys())
    print("\n🤖 Available models:")
    for i, model in enumerate(available_models):
        print(f"  {i}: {model}")
    
    models_input = input("🎯 Enter model numbers (comma-separated, or press Enter for all): ").strip()
    
    if not models_input:
        models = available_models
    else:
        selected_indices = [int(idx.strip()) for idx in models_input.split(',')]
        models = [available_models[idx] for idx in selected_indices if 0 <= idx < len(available_models)]
    
    
    print("\n⚙️ Training Configuration (press Enter to keep current defaults):")
    
    smape_input = input(f"📊 SMAPE threshold (current: {saved_config['smape_threshold']}): ").strip()
    smape_threshold = float(smape_input) if smape_input else saved_config['smape_threshold']
    
    r2_input = input(f"📊 R² threshold between 0-1 (current: {saved_config['r2_threshold']}): ").strip()
    r2_threshold = float(r2_input) if r2_input else saved_config['r2_threshold']
    
    n_trials_input = input(f"🔢 Optimization trials (current: {saved_config['n_trials']}): ").strip()
    n_trials = int(n_trials_input) if n_trials_input else saved_config['n_trials']
    
    epochs_input = input(f"⚙️ Optimization epochs (current: {saved_config['epochs']}): ").strip()
    epochs = int(epochs_input) if epochs_input else saved_config['epochs']
    
    final_epochs_input = input(f"⚙️ Final training epochs (current: {saved_config['final_epochs']}): ").strip()
    final_epochs = int(final_epochs_input) if final_epochs_input else saved_config['final_epochs']
    
    batch_size_input = input(f"📦 Batch size (current: {saved_config['batch_size']}): ").strip()
    batch_size = int(batch_size_input) if batch_size_input else saved_config['batch_size']
    
    print("\n🎯 Quality Control Settings:")
    
    auto_retry_current = 'Yes' if saved_config['auto_retry_on_poor_performance'] else 'No'
    auto_retry_input = input(f"🔄 Auto-retry if R²/SMAPE thresholds not met? (current: {auto_retry_current}) [Y/n]: ").strip().lower()
    
    if auto_retry_input == '':
        auto_retry = saved_config['auto_retry_on_poor_performance']
    else:
        auto_retry = auto_retry_input != 'n'
    
    if auto_retry:
        max_retries_input = input(f"🔢 Max retry attempts (current: {saved_config['max_retries']}): ").strip()
        max_retries = int(max_retries_input) if max_retries_input else saved_config['max_retries']
    else:
        max_retries = saved_config['max_retries']
    
    # Create new configuration
    new_config = {
        'smape_threshold': smape_threshold,
        'r2_threshold': r2_threshold,
        'n_trials': n_trials,
        'epochs': epochs,
        'final_epochs': final_epochs,
        'batch_size': batch_size,
        'auto_retry_on_poor_performance': auto_retry,
        'max_retries': max_retries
    }
    
    # Check if configuration changed
    config_changed = any(new_config[k] != saved_config[k] for k in new_config.keys())
    
    if config_changed:
        print("\n🔄 Configuration has changed from saved defaults.")
        save_choice = input("💾 Save these settings as new defaults? (Y/n): ").strip().lower()
        if save_choice != 'n':
            save_user_configuration(new_config, BENCHMARK_DB)
            print("✅ New configuration saved!")
        else:
            print("⭐ Using new settings for this run only (not saved)")
    else:
        print("\n✅ Using saved configuration")
    
    return {
        'primary_uses': primary_uses,
        'models': models,
        'smape_threshold': smape_threshold,
        'r2_threshold': r2_threshold,
        'n_trials': n_trials,
        'epochs': epochs,
        'final_epochs': final_epochs,
        'batch_size': batch_size,
        'auto_retry_on_poor_performance': auto_retry,
        'max_retries': max_retries,
        'force_replace': False
    }

# ============================================================================
# MODEL LOADING FUNCTIONS
# ============================================================================

def load_complete_model(model_path, device='cpu', return_metadata=False):
    if isinstance(device, str):
        device = torch.device(device)
    
    try:
        checkpoint = torch.load(model_path, map_location=device)
        
        model_type = checkpoint['model_type']
        params = checkpoint['hyperparameters']
        n_features = checkpoint['n_features']
        seq_length = checkpoint['seq_length']
        prediction_horizon = checkpoint['prediction_horizon']
        
        model_cls = MODEL_REGISTRY[model_type]
        
        if model_type == 'LSTM':
            model = model_cls(
                n_features=n_features,
                seq_length=seq_length,
                prediction_horizon=prediction_horizon,
                n_layers=params['n_layers'],
                lstm_units=params['lstm_units'],
                dropout=params['dropout']
            )
        
        elif model_type == 'GRU':
            model = model_cls(
                n_features=n_features,
                seq_length=seq_length,
                prediction_horizon=prediction_horizon,
                n_layers=params['n_layers'],
                gru_units=params['gru_units'],
                dropout=params['dropout']
            )
        
        elif model_type == 'TCN':
            model = model_cls(
                n_features=n_features,
                seq_length=seq_length,
                prediction_horizon=prediction_horizon,
                n_filters=params['n_filters'],
                kernel_size=params['kernel_size'],
                n_layers=params['n_layers'],
                dropout=params['dropout']
            )
        
        elif model_type in ['TST', 'TFT', 'Informer', 'Autoformer']:
            model = model_cls(
                n_features=n_features,
                seq_length=seq_length,
                prediction_horizon=prediction_horizon,
                d_model=params['d_model'],
                n_heads=params['n_heads'],
                n_layers=params['n_layers'],
                dropout=params['dropout']
            )
        
        elif model_type == 'NBEATS':
            model = model_cls(
                n_features=n_features,
                seq_length=seq_length,
                prediction_horizon=prediction_horizon,
                n_stacks=params['n_stacks'],
                n_blocks=params['n_blocks'],
                hidden_size=params['hidden_size'],
                theta_size=params['theta_size'],
                dropout=params['dropout']
            )
        
        elif model_type == 'DeepAR':
            model = model_cls(
                n_features=n_features,
                seq_length=seq_length,
                prediction_horizon=prediction_horizon,
                hidden_size=params['hidden_size'],
                n_layers=params['n_layers'],
                dropout=params['dropout']
            )
        
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        model.load_state_dict(checkpoint['state_dict'])
        model.to(device)
        model.eval()
        
        print(f"✅ Model loaded successfully")
        
        if return_metadata:
            metadata = {
                'model_type': model_type,
                'hyperparameters': params,
                'seq_length': seq_length,
                'n_features': n_features,
                'prediction_horizon': prediction_horizon,
                'n_parameters': checkpoint.get('n_parameters'),
                'primary_use': checkpoint.get('primary_use'),
                'option_number': checkpoint.get('option_number'),
            }
            return model, metadata
        
        return model
    
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        raise


def load_model_from_database(db_path, primary_use, model_name, device='cpu'):
    """Load model from database (primary_use only)"""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    cursor.execute('''
        SELECT model_path FROM prediction_performance
        WHERE primary_use = ? AND model_name = ?
    ''', (primary_use, model_name))
    
    result = cursor.fetchone()
    conn.close()
    
    if result is None:
        raise ValueError(f"Model not found: {primary_use}/{model_name}")
    
    model_path = result[0]
    
    if not Path(model_path).exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    return load_complete_model(model_path, device=device, return_metadata=True)


# ============================================================================
# MAIN EXECUTION FLOW
# ============================================================================

def main_ts():
    config = get_user_inputs_ts()
    
    print("\n📋 === Configuration Summary ===")
    for key, value in config.items():
        print(f"{key}: {value}")
    
    confirm = input("\n❓ Proceed? (Y/n): ").strip().lower()
    if confirm == 'n':
        print("❌ Cancelled.")
        return
    
    completed_configs = []
    
    for primary_use in config['primary_uses']:
        print(f"\n{'='*80}")
        print(f"🔍 PRE-CHECKING: {primary_use.upper()}")
        print(f"{'='*80}")
        
        # STEP 1: Check if ANY results exist for this primary_use
        existing_option = get_existing_option_number_for_primary_use(BENCHMARK_DB, primary_use)
        
        if existing_option is not None:
            print(f"📂 Found existing results for '{primary_use}' trained with option {existing_option}")
            option_number = existing_option
            
            # Check status of requested models using standalone function
            status = check_models_status(BENCHMARK_DB, primary_use, config['models'])
            
            complete_models = status['complete']
            incomplete_models = status['incomplete']
            missing_models = status['missing']
            
            print(f"\n📊 Status Summary:")
            print(f"  ✅ Complete (all 3 parts): {len(complete_models)} models")
            if complete_models:
                print(f"     {', '.join(complete_models)}")
            print(f"  ⚠️  Incomplete (missing parts): {len(incomplete_models)} models")
            if incomplete_models:
                print(f"     {', '.join(incomplete_models)}")
            print(f"  ❌ Not started: {len(missing_models)} models")
            if missing_models:
                print(f"     {', '.join(missing_models)}")
            
            # If all models are complete, ask if user wants to skip entirely
            if complete_models and not incomplete_models and not missing_models:
                print(f"\n✅ All requested models are complete for '{primary_use}'")
                
                if not config['force_replace']:
                    skip_input = input(f"⭐ Skip '{primary_use}' entirely? (y/N): ").strip().lower()
                    if skip_input == 'y':
                        print(f"⭐ Skipping '{primary_use}'")
                        continue
            
            print(f"▶️ Will use existing option_number: {option_number}")
        else:
            print(f"🔍 No existing results found for '{primary_use}'")
            print(f"🔍 Finding best option_number based on SMAPE < {config['smape_threshold']} and R² > {config['r2_threshold']}...")
            
            option_number = find_good_option(
                primary_use, 
                smape_threshold=config['smape_threshold'],
                r2_threshold=config['r2_threshold']
            )
            
            print(f"✅ Selected option_number: {option_number}")
        
        # STEP 2: Load data with the determined option_number
        print(f"\n{'='*80}")
        print(f"🚀 PROCESSING: {primary_use.upper()} - OPTION {option_number}")
        print(f"💾 Saving to: results/{primary_use}/")
        print(f"{'='*80}")
        
        try:
            # All datasets are hourly by default
            container = load_data(primary_use, option_number)
            
            predictor = run_time_series_evaluation(
                container=container,
                primary_use=primary_use,
                option_number=option_number,
                models=config['models'],
                n_trials=config['n_trials'],
                results_base_dir="results",
                db_path=BENCHMARK_DB,
                epochs=config['epochs'],
                final_epochs=config['final_epochs'],
                batch_size=config['batch_size'],
                force_replace=config['force_replace'],
                smape_threshold=config['smape_threshold'],
                r2_threshold=config['r2_threshold'],
                auto_retry_on_poor_performance=config['auto_retry_on_poor_performance'],
                max_retries=config['max_retries']
            )
            
            completed_configs.append({
                'primary_use': primary_use,
                'option_number': option_number,
                'predictor': predictor
            })
            
            print(f"✅ Completed {primary_use} with option {option_number}")
        
        except Exception as e:
            print(f"❌ Error processing {primary_use}: {e}")
            import traceback
            traceback.print_exc()
            torch.cuda.empty_cache()
            continue
    
    print(f"\n{'='*80}")
    print(f"🎉 EVALUATION COMPLETE!")
    print(f"📊 Processed {len(completed_configs)} primary_use categories")
    print(f"{'='*80}")
    
    return completed_configs


def load_user_configuration(db_path=BENCHMARK_DB):
    """Load user configuration from database, return defaults if not found"""
    default_config = {
        'smape_threshold': 40,
        'r2_threshold': 0.30,
        'n_trials': 5,
        'epochs': 5,
        'final_epochs': 10,
        'batch_size': 64,
        'auto_retry_on_poor_performance': True,
        'max_retries': 2
    }
    
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        # Create table if it doesn't exist
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS user_configuration (
                config_id INTEGER PRIMARY KEY CHECK (config_id = 1),
                smape_threshold REAL DEFAULT 40.0,
                r2_threshold REAL DEFAULT 0.30,
                n_trials INTEGER DEFAULT 5,
                epochs INTEGER DEFAULT 5,
                final_epochs INTEGER DEFAULT 10,
                batch_size INTEGER DEFAULT 64,
                auto_retry_on_poor_performance INTEGER DEFAULT 1,
                max_retries INTEGER DEFAULT 3,
                last_updated TEXT
            )
        ''')
        
        cursor.execute('SELECT * FROM user_configuration WHERE config_id = 1')
        result = cursor.fetchone()
        
        if result:
            # Extract values (skip config_id and last_updated)
            config = {
                'smape_threshold': result[1],
                'r2_threshold': result[2],
                'n_trials': result[3],
                'epochs': result[4],
                'final_epochs': result[5],
                'batch_size': result[6],
                'auto_retry_on_poor_performance': bool(result[7]) if len(result) > 7 else True,
                'max_retries': result[8] if len(result) > 8 else 3
            }
            print(f"📂 Loaded user configuration from database")
            print(f"   Last updated: {result[-1]}")
        else:
            config = default_config
            print(f"📋 Using default configuration (no saved settings found)")
        
        conn.close()
        return config
    
    except Exception as e:
        print(f"⚠️ Could not load configuration: {e}")
        return default_config


def save_user_configuration(config, db_path=BENCHMARK_DB):
    """Save user configuration to database"""
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        # Create table if it doesn't exist
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS user_configuration (
                config_id INTEGER PRIMARY KEY CHECK (config_id = 1),
                smape_threshold REAL DEFAULT 15.0,
                r2_threshold REAL DEFAULT 0.20,
                n_trials INTEGER DEFAULT 5,
                epochs INTEGER DEFAULT 5,
                final_epochs INTEGER DEFAULT 10,
                batch_size INTEGER DEFAULT 64,
                auto_retry_on_poor_performance INTEGER DEFAULT 1,
                max_retries INTEGER DEFAULT 3,
                last_updated TEXT
            )
        ''')
        
        cursor.execute('''
            INSERT OR REPLACE INTO user_configuration 
            (config_id, smape_threshold, r2_threshold, n_trials, epochs, final_epochs, batch_size, 
             auto_retry_on_poor_performance, max_retries, last_updated)
            VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            config['smape_threshold'],
            config['r2_threshold'],
            config['n_trials'],
            config['epochs'],
            config['final_epochs'],
            config['batch_size'],
            int(config.get('auto_retry_on_poor_performance', True)),
            config.get('max_retries', 3),
            datetime.now().isoformat()
        ))
        
        conn.commit()
        conn.close()
        print(f"💾 Saved user configuration to database")
        
    except Exception as e:
        print(f"⚠️ Could not save configuration: {e}")


def reset_user_configuration(db_path=BENCHMARK_DB):
    """Reset user configuration to defaults"""
    default_config = {
        'smape_threshold': 15.0,
        'r2_threshold': 0.20,
        'n_trials': 5,
        'epochs': 5,
        'final_epochs': 10,
        'batch_size': 64,
        'auto_retry_on_poor_performance': True,
        'max_retries': 3
    }
    
    save_user_configuration(default_config, db_path)
    print("🔄 Reset configuration to factory defaults")


def view_user_configuration(db_path=BENCHMARK_DB):
    """View current user configuration"""
    config = load_user_configuration(db_path)
    
    print("\n" + "="*60)
    print("⚙️ CURRENT USER CONFIGURATION")
    print("="*60)
    print(f"📊 SMAPE threshold:        {config['smape_threshold']}")
    print(f"📊 R² threshold:           {config['r2_threshold']}")
    print(f"🔢 Optimization trials:    {config['n_trials']}")
    print(f"⚙️ Optimization epochs:    {config['epochs']}")
    print(f"⚙️ Final training epochs:  {config['final_epochs']}")
    print(f"📦 Batch size:             {config['batch_size']}")
    print(f"🔄 Auto-retry on poor performance: {'Yes' if config['auto_retry_on_poor_performance'] else 'No'}")
    print(f"🔁 Max retries:            {config['max_retries']}")
    print("="*60)
    
    return config


def update_user_configuration(db_path=BENCHMARK_DB, **kwargs):
    """Update specific configuration values
    
    Example:
        update_user_configuration(epochs=50, batch_size=128)
    """
    config = load_user_configuration(db_path)
    
    # Update only provided values
    for key, value in kwargs.items():
        if key in config:
            old_value = config[key]
            config[key] = value
            print(f"✏️ Updated {key}: {old_value} → {value}")
        else:
            print(f"⚠️ Unknown configuration key: {key}")
    
    save_user_configuration(config, db_path)
    print("✅ Configuration updated!")
    
    return config


def check_models_status(db_path, primary_use, models):
    """Check status of all models for a primary_use without needing container"""
    complete_models = []
    incomplete_models = []
    missing_models = []
    
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    for model_type in models:
        # Check hyperparameter_optimization table
        cursor.execute('''
            SELECT COUNT(*) FROM hyperparameter_optimization 
            WHERE primary_use = ? AND model_name = ?
        ''', (primary_use, model_type))
        has_hyperparams = cursor.fetchone()[0] > 0

        # Check prediction_performance table
        cursor.execute('''
            SELECT COUNT(*) FROM prediction_performance 
            WHERE primary_use = ? AND model_name = ?
        ''', (primary_use, model_type))
        has_performance = cursor.fetchone()[0] > 0

        # Check if predictions exist in database
        cursor.execute('''
            SELECT true_values_json, predicted_values_json FROM prediction_performance 
            WHERE primary_use = ? AND model_name = ?
        ''', (primary_use, model_type))
        result = cursor.fetchone()
        has_predictions = bool(result and result[0] not in (None, '', '[]') and result[1] not in (None, '', '[]'))

        # Check if model file actually exists on disk
        cursor.execute('''
            SELECT model_path FROM prediction_performance 
            WHERE primary_use = ? AND model_name = ?
        ''', (primary_use, model_type))
        path_result = cursor.fetchone()
        
        file_exists = False
        if path_result and path_result[0]:
            model_file = Path(path_result[0])
            file_exists = model_file.exists()
        
        # Categorize model
        is_complete = has_hyperparams and has_performance and has_predictions and file_exists
        
        if is_complete:
            complete_models.append(model_type)
        elif has_hyperparams or has_performance or file_exists:
            incomplete_models.append(model_type)
        else:
            missing_models.append(model_type)
    
    conn.close()
    
    return {
        'complete': complete_models,
        'incomplete': incomplete_models,
        'missing': missing_models
    }


def get_existing_option_number_for_primary_use(db_path, primary_use):
    """Get option_number from existing results for a primary_use"""
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT option_number FROM prediction_performance 
            WHERE primary_use = ? 
            LIMIT 1
        ''', (primary_use,))
        
        result = cursor.fetchone()
        conn.close()
        
        if result and result[0] is not None:
            return int(result[0])
        
        return None
    except Exception as e:
        print(f"⚠️ Could not get existing option_number: {e}")
        return None


if __name__ == "__main__":
    results = main_ts()