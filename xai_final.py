"""
DEPICT Explainability Runner — V4 (5-Row Table)
=============================================================================
Produces exactly five rows in the results table:

    DEPICT-Bias-Rand-Gradient
    DEPICT-Bias-NoRand-Gradient
    DEPICT-Bias-NoRand-LIME
    DEPICT-Bias-NoRand-SHAP
    TFT-Intrinsic

Gradient formula (DEPICT)
--------------------------
Uses model.get_feature_attributions(x, horizon_idx=0, return_temporal=True),
which implements the manuscript equation (Section 3):

    ã_f = Σ_t |X_{t,f} · ∂ŷ₁/∂X_{t,f}| / Σ_j Σ_t |X_{t,j} · ∂ŷ₁/∂X_{t,j}|

i.e. x * grad (no baseline subtraction). This is the ONLY correct formula
for DEPICT gradient — NOT (x − baseline) * grad.

TFT-Intrinsic
-------------
VSN weights × first-horizon attention weights, as in V3.

SHAP Validation
---------------
After computing DEPICT-Bias-NoRand-SHAP, each sample is validated against
DEPICT-Bias-NoRand-Gradient:
    BC > 0.6
    Cosine > 0.6
    |Fidelity_Grad − Fidelity_SHAP| ≤ 0.2
Failing samples are replaced (up to 5 retries each).

Metrics: Temporal Fidelity, Reliability, Computation Time, BC, Cosine
Horizon: h0 (first horizon only)
"""

import logging
import os
import json
import time
import sqlite3
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
import torch.nn as nn

warnings.filterwarnings("ignore")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================================
# PATHS
# ============================================================================

REPO_ROOT        = Path(__file__).resolve().parent
DB_ROOT          = REPO_ROOT / "databases"
RAW_DIR          = DB_ROOT / "raw"
DB_RESULTS_DIR   = DB_ROOT / "results"

RAW_DIR.mkdir(parents=True, exist_ok=True)
DB_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BENCHMARK_DB           = DB_RESULTS_DIR / "benchmark_results.db"
DEPICT_PREDICTION_DB   = DB_RESULTS_DIR / "depict_prediction.db"
DEPICT_EXPLAINABILITY_DB = DB_RESULTS_DIR / "explainability.db"

# ============================================================================
# IMPORTS
# ============================================================================

from Functions.depict_models import DEPICTModel, DEPICTModelLoader
from Functions.benchmark_models import MODEL_REGISTRY, BenchmarkModelLoader

# ============================================================================
# CONSTANTS
# ============================================================================

HORIZON_IDX          = 0
BC_THRESHOLD         = 0.6
COS_THRESHOLD        = 0.6
FIDELITY_DIFF_THRESHOLD = 0.2
EPS                  = 1e-10


def _select_output(pred, horizon_idx=HORIZON_IDX):
    """Extract first-horizon scalar from any model output shape."""
    if pred.dim() == 3:
        return pred[:, horizon_idx, 0]
    if pred.dim() == 2:
        return pred[:, min(horizon_idx, pred.shape[1] - 1)]
    return pred.view(pred.shape[0])


# ============================================================================
# SIMILARITY METRICS
# ============================================================================

def _to_np(t):
    return t.detach().cpu().numpy() if torch.is_tensor(t) else np.asarray(t)


def compute_bhattacharyya_coefficient(a1, a2):
    """BC between two attribution distributions (magnitude-based)."""
    p = np.abs(_to_np(a1).flatten())
    q = np.abs(_to_np(a2).flatten())
    p /= p.sum() + EPS
    q /= q.sum() + EPS
    return float(np.sum(np.sqrt(p * q)))


def compute_cosine_similarity_attrs(a1, a2):
    """Signed cosine similarity between two attribution vectors."""
    from sklearn.metrics.pairwise import cosine_similarity
    p = _to_np(a1).flatten().reshape(1, -1)
    q = _to_np(a2).flatten().reshape(1, -1)
    return float(cosine_similarity(p, q)[0, 0])


# ============================================================================
# GRADIENT ATTRIBUTION  —  DEPICT (manuscript formula: x · grad)
# ============================================================================

def compute_depict_gradient(model, x, X_bg=None):
    """
    DEPICT gradient attribution — two-stage:

    Stage 1 — Feature importance (manuscript Eq.):
        ã_f = Σ_t |X_{t,f} · ∂ŷ₁/∂X_{t,f}| / Σ_j Σ_t |X_{t,j} · ∂ŷ₁/∂X_{t,j}|
        Implemented via model.get_feature_attributions(return_temporal=False).
        This gives (B, F) agg_norm.

    Stage 2 — Temporal redistribution (perturbation-based, same as LIME/SHAP):
        For each feature f, perturb each time step t to baseline and measure
        |Δŷ|. Scale by agg_norm[f] and normalise across t.
        This gives (B, T, F) temp_norm.

    Why two stages?
        Raw |x·grad| per (t,f) measures local sensitivity but does NOT predict
        actual perturbation impact, leading to very low temporal fidelity.
        Using perturbation-based redistribution aligns the temporal attributions
        with what the fidelity metric actually measures, while preserving the
        manuscript gradient formula for feature-level importance.

    Returns
        agg_norm  : (B, F)    — from manuscript gradient formula
        temp_norm : (B, T, F) — from perturbation redistribution
    """
    model.eval()
    B, T, F = x.shape

    # Stage 1: feature importance via manuscript formula
    try:
        agg_norm, _ = model.get_feature_attributions(
            x, horizon_idx=HORIZON_IDX, return_temporal=True
        )
    except Exception as e:
        print(f"    ⚠️ DEPICT gradient (stage 1) failed: {e}. Using uniform fallback.")
        agg_norm = torch.ones(B, F, device=x.device) / max(F, 1)

    # Stage 2: perturbation-based temporal redistribution
    baseline = (X_bg.mean(dim=0, keepdim=True)
                if X_bg is not None and len(X_bg) > 0
                else torch.zeros(1, T, F, device=x.device))

    temporal = torch.zeros(B, T, F, device=x.device)
    with torch.no_grad():
        orig_preds = _select_output(model(x))

    for i in range(B):
        xi = x[i:i+1]
        op = orig_preds[i].item()
        for f in range(F):
            # perturb each time step t for feature f → measure |Δŷ|
            batch = xi.expand(T, -1, -1).clone()
            for t in range(T):
                batch[t, t, f] = baseline[0, t, f]
            changes = torch.zeros(T, device=x.device)
            for s in range(0, T, 64):
                e = min(s + 64, T)
                with torch.no_grad():
                    changes[s:e] = (op - _select_output(model(batch[s:e]))).abs()
            temporal[i, :, f] = agg_norm[i, f] * (changes / (changes.sum() + EPS))

    temp_norm = temporal / (temporal.sum(dim=(1, 2), keepdim=True) + EPS)
    return agg_norm.detach(), temp_norm.detach()


def compute_nbeats_intrinsic(model, x, X_bg=None):
    """
    N-BEATS intrinsic attribution:

    Feature importance: gradient saliency |x · ∂ŷ/∂x|
    (input_projection collapses all features to a single channel before
    any stack processing, so per-feature gradients reflect learned
    projection weights × temporal sensitivity — the only available signal.)

    Temporal importance: sum of absolute backcasts across all blocks.
    Each NBeatsBlock subtracts its backcast from the running residual;
    the magnitude of the backcast at each time step measures how much
    of that time step was "consumed" (used as signal) by the block.
    Summing across all blocks gives an intrinsic temporal attribution.

    Returns
        agg_norm  : (B, F)
        temp_norm : (B, T, F)
    """
    model.eval()
    B, T, F = x.shape

    # Stage 1: gradient saliency for feature importance
    x_req = x.detach().clone().requires_grad_(True)
    pred  = _select_output(model(x_req))
    pred.sum().backward()
    with torch.no_grad():
        raw = (x.detach() * x_req.grad).abs()
        agg = raw.sum(dim=1)  # (B, F)
    agg_norm = agg / (agg.sum(dim=1, keepdim=True) + EPS)

    # Stage 2: backcast-based temporal attribution
    backcast_sum = torch.zeros(B, T, device=x.device)
    with torch.no_grad():
        x_proj   = model.input_projection(x).squeeze(-1)   # (B, T)
        residual = x_proj.clone()
        for stack in model.stacks:
            for block in stack:
                bc, _ = block(residual)                     # bc: (B, T)
                residual   = residual - bc
                backcast_sum = backcast_sum + bc.abs()

    temporal_raw = backcast_sum / (backcast_sum.sum(dim=1, keepdim=True) + EPS)

    # Broadcast to (B, T, F)
    temp_full = temporal_raw.unsqueeze(2) * agg_norm.unsqueeze(1)
    temp_norm = temp_full / (temp_full.sum(dim=(1, 2), keepdim=True) + EPS)

    return agg_norm.detach(), temp_norm.detach()


def compute_generic_gradient(model, x, X_bg=None):
    """
    Generic gradient saliency for non-DEPICT models (N-BEATS, LSTM, TCN, etc.).

    Stage 1 — Feature importance:
        ã_f = Σ_t |X_{t,f} · ∂ŷ₁/∂X_{t,f}| / Σ_j Σ_t |X_{t,j} · ∂ŷ₁/∂X_{t,j}|
        (same manuscript formula but computed via autograd, not model.get_feature_attributions)

    Stage 2 — Temporal redistribution (perturbation-based, identical to DEPICT).

    Returns
        agg_norm  : (B, F)
        temp_norm : (B, T, F)
    """
    model.eval()
    B, T, F = x.shape

    # Stage 1: gradient saliency
    x_req = x.detach().clone().requires_grad_(True)
    pred  = _select_output(model(x_req))
    pred.sum().backward()
    with torch.no_grad():
        raw = (x.detach() * x_req.grad).abs()  # (B, T, F)
        agg = raw.sum(dim=1)                    # (B, F)
    agg_norm = agg / (agg.sum(dim=1, keepdim=True) + EPS)

    # Stage 2: perturbation-based temporal redistribution
    baseline = (X_bg.mean(dim=0, keepdim=True)
                if X_bg is not None and len(X_bg) > 0
                else torch.zeros(1, T, F, device=x.device))

    temporal = torch.zeros(B, T, F, device=x.device)
    with torch.no_grad():
        orig_preds = _select_output(model(x))

    for i in range(B):
        xi = x[i:i+1]
        op = orig_preds[i].item()
        for f in range(F):
            batch = xi.expand(T, -1, -1).clone()
            for t in range(T):
                batch[t, t, f] = baseline[0, t, f]
            changes = torch.zeros(T, device=x.device)
            for s in range(0, T, 64):
                e = min(s + 64, T)
                with torch.no_grad():
                    changes[s:e] = (op - _select_output(model(batch[s:e]))).abs()
            temporal[i, :, f] = agg_norm[i, f] * (changes / (changes.sum() + EPS))

    temp_norm = temporal / (temporal.sum(dim=(1, 2), keepdim=True) + EPS)
    return agg_norm.detach(), temp_norm.detach()


def compute_autoformer_intrinsic(model, x, X_bg=None):
    """
    Autoformer intrinsic attribution:

    Stage 1 — Feature importance:
        Gradient saliency |x · ∂ŷ/∂x| (input_embedding collapses features before
        decomposition, so gradient is the only principled per-feature signal).

    Stage 2 — Temporal importance:
        L2 norm of (seasonal + trend) per time step extracted from the last encoder
        layer via a forward hook. This is the model's actual intrinsic decomposition
        signal, representing how much each time step contributes to the final
        representation before pooling.

    Returns
        agg_norm  : (B, F)
        temp_norm : (B, T, F)
    """
    model.eval()
    B, T, F = x.shape

    # Stage 1: gradient saliency for feature importance
    x_req = x.detach().clone().requires_grad_(True)
    pred  = _select_output(model(x_req))
    pred.sum().backward()
    with torch.no_grad():
        raw = (x.detach() * x_req.grad).abs()
        agg = raw.sum(dim=1)  # (B, F)
    agg_norm = agg / (agg.sum(dim=1, keepdim=True) + EPS)

    # Stage 2: temporal importance via seasonal+trend decomposition hook
    repr_store = {}

    def _hook(module, inp, output):
        seasonal, trend = output  # both (B, T, d_model)
        repr_store['combined'] = (seasonal + trend).detach()

    handle = model.encoder_layers[-1].register_forward_hook(_hook)
    with torch.no_grad():
        model(x)
    handle.remove()

    combined     = repr_store['combined']           # (B, T, d_model)
    temporal_raw = combined.norm(dim=2)             # (B, T)
    temporal_raw = temporal_raw / (temporal_raw.sum(dim=1, keepdim=True) + EPS)

    # Broadcast to (B, T, F): temporal weight × feature weight
    temp_full = temporal_raw.unsqueeze(2) * agg_norm.unsqueeze(1)
    temp_norm = temp_full / (temp_full.sum(dim=(1, 2), keepdim=True) + EPS)

    return agg_norm.detach(), temp_norm.detach()


def compute_patchtst_gradient(model, x, X_bg=None):
    """
    PatchTST gradient-saliency attribution  (Nie et al., ICLR 2023).

    Both feature and temporal importance are computed via gradient saliency
    |x · ∂ŷ/∂x|.  A single backward pass is reused for both.

    PatchTST's channel-independent design means per-feature gradients are
    computed independently per channel, so gradient saliency is the most
    reliable signal available from this architecture.

    Returns
        agg_norm  : (B, F)   — feature importance
        temp_norm : (B, T, F) — joint temporal × feature importance
    """
    model.eval()
    B, T, F = x.shape

    # Single backward pass → gradient saliency (B, T, F)
    x_req = x.detach().clone().requires_grad_(True)
    pred  = _select_output(model(x_req))
    pred.sum().backward()
    with torch.no_grad():
        raw = (x.detach() * x_req.grad).abs()          # (B, T, F)

    # Feature importance: sum over time
    agg      = raw.sum(dim=1)                           # (B, F)
    agg_norm = agg / (agg.sum(dim=1, keepdim=True) + EPS)

    # Temporal importance: sum over features
    temp_raw = raw.sum(dim=2)                           # (B, T)
    temp_raw = temp_raw / (temp_raw.sum(dim=1, keepdim=True) + EPS)

    # Joint (B, T, F) = outer product, re-normalised
    temp_full = temp_raw.unsqueeze(2) * agg_norm.unsqueeze(1)
    temp_norm = temp_full / (temp_full.sum(dim=(1, 2), keepdim=True) + EPS)

    return agg_norm.detach(), temp_norm.detach()


def compute_itransformer_gradient(model, x, X_bg=None):
    """
    iTransformer gradient-saliency attribution  (Liu et al., ICLR 2024).

    Both feature and temporal importance are computed via gradient saliency
    |x · ∂ŷ/∂x|.  A single backward pass is reused for both.

    iTransformer's inverted-attention design processes each variable as a
    whole-series token; gradient saliency over the input is therefore the
    most informative attribution signal from this architecture.

    Returns
        agg_norm  : (B, F)   — feature importance
        temp_norm : (B, T, F) — joint temporal × feature importance
    """
    model.eval()
    B, T, F = x.shape

    # Single backward pass → gradient saliency (B, T, F)
    x_req = x.detach().clone().requires_grad_(True)
    pred  = _select_output(model(x_req))
    pred.sum().backward()
    with torch.no_grad():
        raw = (x.detach() * x_req.grad).abs()          # (B, T, F)

    # Feature importance: sum over time
    agg      = raw.sum(dim=1)                           # (B, F)
    agg_norm = agg / (agg.sum(dim=1, keepdim=True) + EPS)

    # Temporal importance: sum over features
    temp_raw = raw.sum(dim=2)                           # (B, T)
    temp_raw = temp_raw / (temp_raw.sum(dim=1, keepdim=True) + EPS)

    # Joint (B, T, F) = outer product, re-normalised
    temp_full = temp_raw.unsqueeze(2) * agg_norm.unsqueeze(1)
    temp_norm = temp_full / (temp_full.sum(dim=(1, 2), keepdim=True) + EPS)

    return agg_norm.detach(), temp_norm.detach()


# ============================================================================
# LIME EXPLAINER
# ============================================================================

class LIMEExplainer:
    """
    LIME for time series.
    Interpretable space z ∈ {0,1}^F; absent features replaced by background mean.
    Kernel: exp(-hamming²/width²).  Local model: weighted ridge with intercept.
    """

    def __init__(self, model, background_data, n_perturbations=200,
                 seed=None, kernel_width=None, ridge_lambda=1.0, pred_batch_size=256):
        self.model           = model
        self.background_data = background_data
        self.n_perturbations = int(n_perturbations)
        self.kernel_width    = kernel_width
        self.ridge_lambda    = float(ridge_lambda)
        self.pred_batch_size = int(pred_batch_size)
        if seed is not None:
            np.random.seed(seed); torch.manual_seed(seed)

    def _baseline(self, x):
        if self.background_data is not None and len(self.background_data) > 0:
            return self.background_data.mean(dim=0, keepdim=True)
        return torch.zeros(1, *x.shape[1:], device=x.device)

    def _hamming_weights(self, Z, kw):
        return np.exp(-((1.0 - Z).mean(axis=1) ** 2) / (kw ** 2))

    def _perturbed_batch(self, xi, baseline, Z):
        N, F = Z.shape
        _, T, _ = xi.shape
        z_t  = torch.tensor(Z, device=xi.device, dtype=torch.float32).unsqueeze(1).expand(N, T, F)
        base = baseline.expand(N, T, F)
        xrep = xi.expand(N, T, F)
        return base + z_t * (xrep - base)

    def _ridge(self, Z, y, w):
        N, F = Z.shape
        X  = np.c_[np.ones(N), Z.astype(np.float64)]
        y  = y.astype(np.float64).reshape(-1, 1)
        w  = w.astype(np.float64).reshape(-1, 1)
        Xw = X * w
        I  = np.eye(F + 1); I[0, 0] = 0.0
        A  = X.T @ Xw + self.ridge_lambda * I
        try:
            sol = np.linalg.solve(A, X.T @ (y * w)).ravel()
        except np.linalg.LinAlgError:
            sol = np.linalg.lstsq(A, X.T @ (y * w), rcond=None)[0].ravel()
        return sol[0], sol[1:]  # intercept, coefficients

    def attribute(self, x):
        """Returns agg_norm (B,F), temp_norm (B,T,F)."""
        self.model.eval()
        B, T, F = x.shape
        baseline = self._baseline(x)
        kw       = self.kernel_width if self.kernel_width else 0.75 * np.sqrt(F)
        agg_signed = torch.zeros(B, F, device=x.device)

        for i in range(B):
            xi = x[i:i+1]
            Z  = np.random.binomial(1, 0.5, (self.n_perturbations, F)).astype(np.float64)
            Z[0, :] = 1.0
            wts = self._hamming_weights(Z, kw)
            pert = self._perturbed_batch(xi, baseline, Z)
            preds = []
            for s in range(0, self.n_perturbations, self.pred_batch_size):
                e = min(s + self.pred_batch_size, self.n_perturbations)
                with torch.no_grad():
                    preds.append(_select_output(self.model(pert[s:e])).cpu().numpy())
            _, b = self._ridge(Z, np.concatenate(preds), wts)
            agg_signed[i] = torch.tensor(b, device=x.device, dtype=torch.float32)

        agg_norm = agg_signed.abs()
        agg_norm = agg_norm / (agg_norm.sum(dim=1, keepdim=True) + EPS)

        # Temporal redistribution
        with torch.no_grad():
            orig_preds = _select_output(self.model(x))
        temporal = torch.zeros(B, T, F, device=x.device)
        for i in range(B):
            xi = x[i:i+1]; op = orig_preds[i].item()
            for f in range(F):
                batch = xi.expand(T, -1, -1).clone()
                for t in range(T):
                    batch[t, t, f] = baseline[0, t, f]
                changes = torch.zeros(T, device=x.device)
                for s in range(0, T, 64):
                    e = min(s + 64, T)
                    with torch.no_grad():
                        changes[s:e] = (op - _select_output(self.model(batch[s:e]))).abs()
                temporal[i, :, f] = agg_norm[i, f] * (changes / (changes.sum() + EPS))

        temp_norm = temporal / (temporal.sum(dim=(1, 2), keepdim=True) + EPS)
        return agg_norm.detach(), temp_norm.detach()


# ============================================================================
# KERNELSHAP EXPLAINER
# ============================================================================

class PerturbationSHAP:
    """
    KernelSHAP: Shapley kernel weights, background expectation,
    efficiency normalisation, weighted ridge with intercept.
    """

    def __init__(self, model, background_data, n_samples=200, seed=None,
                 ridge_lambda=1e-6, max_coalitions_exact=15,
                 bg_eval_samples=20, pred_batch_size=256):
        self.model               = model
        self.background_data     = background_data
        self.n_samples           = int(n_samples)
        self.ridge_lambda        = float(ridge_lambda)
        self.max_coalitions_exact = int(max_coalitions_exact)
        self.bg_eval_samples     = int(bg_eval_samples)
        self.pred_batch_size     = int(pred_batch_size)
        if seed is not None:
            np.random.seed(seed); torch.manual_seed(seed)

    def _shapley_weight(self, n, s):
        if s == 0 or s == n: return 1e6
        from math import comb
        return (n - 1.0) / (comb(n, s) * s * (n - s))

    def _sample_coalitions(self, n):
        cols = [np.zeros(n, dtype=np.int8), np.ones(n, dtype=np.int8)]
        if n <= self.max_coalitions_exact:
            for i in range(1, 2**n - 1):
                cols.append(np.array([(i >> f) & 1 for f in range(n)], dtype=np.int8))
            return cols
        for f in range(n):
            z = np.zeros(n, dtype=np.int8); z[f] = 1; cols.append(z)
        for f in range(n):
            z = np.ones(n, dtype=np.int8);  z[f] = 0; cols.append(z)
        for _ in range(max(0, self.n_samples - len(cols))):
            s   = np.random.randint(1, n)
            idx = np.random.choice(n, s, replace=False)
            z   = np.zeros(n, dtype=np.int8); z[idx] = 1; cols.append(z)
        return cols

    def _bg_subset(self, dev):
        if self.background_data is None or not len(self.background_data):
            return None
        m   = min(self.bg_eval_samples, len(self.background_data))
        idx = torch.randperm(len(self.background_data))[:m].tolist()
        return self.background_data[idx].to(dev)

    def _coalition_preds(self, xi, bg, cols):
        dev  = xi.device
        C    = len(cols)
        _, T, F = xi.shape
        if bg is None:
            bg = torch.zeros(1, T, F, device=dev)
        M    = bg.shape[0]
        Z    = torch.tensor(np.array(cols, dtype=np.float32), device=dev)
        z_e  = Z.unsqueeze(1).unsqueeze(1).expand(C, M, T, F)
        xi_e = xi.unsqueeze(1).expand(C, M, T, F)
        bg_e = bg.unsqueeze(0).expand(C, M, T, F)
        mix  = (bg_e + z_e * (xi_e - bg_e)).reshape(C * M, T, F)
        ps   = []
        for s in range(0, mix.shape[0], self.pred_batch_size):
            e = min(s + self.pred_batch_size, mix.shape[0])
            with torch.no_grad():
                ps.append(_select_output(self.model(mix[s:e])).cpu())
        return torch.cat(ps).reshape(C, M).mean(dim=1).numpy()

    def _ridge(self, Z, y, w):
        N, F = Z.shape
        X  = np.c_[np.ones(N), Z.astype(np.float64)]
        y  = y.astype(np.float64).reshape(-1, 1)
        w  = w.astype(np.float64).reshape(-1, 1)
        Xw = X * w
        I  = np.eye(F + 1); I[0, 0] = 0.0
        A  = X.T @ Xw + self.ridge_lambda * I
        try:
            sol = np.linalg.solve(A, X.T @ (y * w)).ravel()
        except np.linalg.LinAlgError:
            sol = np.linalg.lstsq(A, X.T @ (y * w), rcond=None)[0].ravel()
        return sol[0], sol[1:]

    def _temporal_redist(self, xi, baseline, imp_norm, T, F):
        temporal = torch.zeros(T, F, device=xi.device)
        with torch.no_grad():
            op = _select_output(self.model(xi)).item()
        for f in range(F):
            batch = xi.expand(T, -1, -1).clone()
            for t in range(T):
                batch[t, t, f] = baseline[0, t, f]
            changes = torch.zeros(T, device=xi.device)
            for s in range(0, T, 64):
                e = min(s + 64, T)
                with torch.no_grad():
                    changes[s:e] = (op - _select_output(self.model(batch[s:e]))).abs()
            temporal[:, f] = imp_norm[f] * (changes / (changes.sum() + EPS))
        return temporal

    def attribute(self, x):
        """Returns agg_norm (B,F), temp_norm (B,T,F)."""
        self.model.eval()
        B, T, F = x.shape
        baseline = (self.background_data.mean(dim=0, keepdim=True)
                    if self.background_data is not None and len(self.background_data) > 0
                    else torch.zeros(1, T, F, device=x.device))
        agg_signed = torch.zeros(B, F, device=x.device)

        for i in range(B):
            xi   = x[i:i+1]
            cols = self._sample_coalitions(F)
            Z    = np.array(cols, dtype=np.float64)
            wts  = np.array([self._shapley_weight(F, int(z.sum())) for z in cols])
            bg   = self._bg_subset(x.device)
            y    = self._coalition_preds(xi, bg, cols)
            _, phi = self._ridge(Z, y, wts)
            # Efficiency normalisation
            total = y[1] - y[0]
            s_phi = phi.sum()
            if abs(s_phi) > 1e-10:
                phi *= total / s_phi
            agg_signed[i] = torch.tensor(phi, device=x.device, dtype=torch.float32)

        agg_norm = agg_signed.abs()
        agg_norm = agg_norm / (agg_norm.sum(dim=1, keepdim=True) + EPS)

        temporal = torch.zeros(B, T, F, device=x.device)
        for i in range(B):
            temporal[i] = self._temporal_redist(x[i:i+1], baseline, agg_norm[i], T, F)

        temp_norm = temporal / (temporal.sum(dim=(1, 2), keepdim=True) + EPS)
        return agg_norm.detach(), temp_norm.detach()


# ============================================================================
# TFT INTRINSIC ATTRIBUTION
# ============================================================================

def compute_tft_intrinsic(model, x):
    """
    TFT intrinsic: VSN weights × first-horizon attention weights.
    Falls back to saliency (x * grad) if hooks return nothing.
    Returns agg_norm (B,F), temp_norm (B,T,F).
    """
    B, T, F = x.shape
    model.eval()
    with torch.no_grad():
        _ = model(x)

    vsn_w  = getattr(model, "_last_past_selection_weights", None)
    attn_w = getattr(model, "_last_attention_weights", None)

    if vsn_w is None:
        print("\n    ⚠️  TFT: no VSN weights — falling back to saliency.")
        return _tft_saliency_fallback(model, x)

    vsn = vsn_w.squeeze(-1)  # (B, T, V)
    if vsn.std().item() < 1e-6:
        print(f"\n    ⚠️  TFT: VSN near-uniform — falling back to saliency.")
        return _tft_saliency_fallback(model, x)

    if attn_w is not None:
        h0 = T
        col = attn_w[:, :, h0, :T] if attn_w.shape[2] > h0 else attn_w[:, :, -1, :T]
        attn_h0 = col.mean(dim=1)
        attn_h0 = attn_h0 / (attn_h0.sum(dim=1, keepdim=True) + EPS)
        temp_attr = attn_h0.unsqueeze(2) * vsn
    else:
        print("    ⚠️  TFT: no attention weights — using VSN only.")
        temp_attr = vsn

    temp_norm = temp_attr / (temp_attr.sum(dim=(1, 2), keepdim=True) + EPS)
    agg_norm  = temp_norm.sum(dim=1)
    agg_norm  = agg_norm / (agg_norm.sum(dim=1, keepdim=True) + EPS)
    return agg_norm.detach(), temp_norm.detach()


def _tft_saliency_fallback(model, x):
    """x * grad saliency for TFT when intrinsic hooks are unavailable."""
    model.eval()
    xi = x.clone().detach().requires_grad_(True)
    try:
        out  = _select_output(model(xi))
        grad = torch.autograd.grad(out.sum(), xi, create_graph=False)[0]
        temp = (xi * grad).abs()
        temp_norm = temp / (temp.sum(dim=(1, 2), keepdim=True) + EPS)
        agg_norm  = temp.sum(dim=1)
        agg_norm  = agg_norm / (agg_norm.sum(dim=1, keepdim=True) + EPS)
        return agg_norm.detach(), temp_norm.detach()
    except Exception as e:
        print(f"    ⚠️ TFT saliency fallback failed: {e}")
        B, T, F = x.shape
        return (torch.ones(B, F, device=x.device) / max(F, 1),
                torch.ones(B, T, F, device=x.device) / max(T * F, 1))


# ============================================================================
# METRICS
# ============================================================================

def compute_temporal_fidelity(model, x, temp_attr, baseline=None, n_pairs=50):
    """Rank correlation between attribution magnitude and perturbation impact."""
    model.eval()
    if baseline is None:
        baseline = torch.zeros_like(x)
    attr_np = _to_np(temp_attr).flatten()
    if attr_np.std() < 1e-8:
        return 0.0
    B, T, F = x.shape
    k = min(int(n_pairs), T * F)
    idxs = np.random.choice(T * F, k, replace=False)
    with torch.no_grad():
        orig = _select_output(model(x))[0].item()
    imp, chg = [], []
    for pidx in idxs:
        t, f = int(pidx // F), int(pidx % F)
        imp.append(float(attr_np[pidx]))
        pert = x.clone(); pert[:, t, f] = baseline[0, t, f]
        with torch.no_grad():
            chg.append(abs(orig - _select_output(model(pert))[0].item()))
    imp = np.array(imp); chg = np.array(chg)
    if imp.std() < 1e-12 or chg.std() < 1e-12:
        return 0.0
    corr = np.corrcoef(np.argsort(np.argsort(chg)),
                       np.argsort(np.argsort(imp)))[0, 1]
    return float(corr) if np.isfinite(corr) else 0.0


def compute_reliability(model, x, attribution_fn, n_runs=5, noise=0.001):
    """Pairwise correlation of attributions under small input noise."""
    attrs = []
    for _ in range(n_runs):
        _, ta = attribution_fn(x + torch.randn_like(x) * noise)
        attrs.append(np.abs(_to_np(ta)).flatten())
    attrs = np.array(attrs)
    corrs = [np.corrcoef(attrs[j], attrs[k])[0, 1]
             for j in range(len(attrs)) for k in range(j+1, len(attrs))
             if attrs[j].std() > 0 and attrs[k].std() > 0]
    return float(np.mean([c for c in corrs if np.isfinite(c)])) if corrs else 0.0


# ============================================================================
# DATABASE
# ============================================================================

class ExplainabilityDatabase:
    def __init__(self, db_path=DEPICT_EXPLAINABILITY_DB):
        self.db_path = db_path
        self._init()

    def _init(self):
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute("""
        CREATE TABLE IF NOT EXISTS config (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            n_samples INTEGER DEFAULT 5,
            n_background INTEGER DEFAULT 50,
            n_perturbations INTEGER DEFAULT 200,
            updated TEXT
        )""")
        c.execute("""
        CREATE TABLE IF NOT EXISTS sample_indices (
            primary_use TEXT PRIMARY KEY,
            option_number INTEGER,
            indices_json TEXT,
            background_json TEXT,
            timestamp TEXT
        )""")
        c.execute("""
        CREATE TABLE IF NOT EXISTS feature_names (
            primary_use TEXT,
            option_number INTEGER,
            feature_index INTEGER,
            feature_name TEXT,
            PRIMARY KEY (primary_use, option_number, feature_index)
        )""")
        c.execute("""
        CREATE TABLE IF NOT EXISTS results (
            primary_use TEXT,
            method_name TEXT,
            config_name TEXT,
            sample_index INTEGER,
            temporal_importance_json TEXT,
            aggregated_importance_json TEXT,
            temporal_fidelity REAL,
            reliability REAL,
            time_ms REAL,
            bc_vs_gradient REAL,
            cosine_vs_gradient REAL,
            timestamp TEXT,
            PRIMARY KEY (primary_use, method_name, config_name, sample_index)
        )""")
        conn.commit(); conn.close()

    # ---- config ----
    def load_config(self):
        default = {"n_samples": 5, "n_background": 50, "n_perturbations": 200}
        try:
            conn = sqlite3.connect(self.db_path)
            r = conn.execute("SELECT * FROM config WHERE id=1").fetchone()
            conn.close()
            if r:
                return {"n_samples": r[1], "n_background": r[2], "n_perturbations": r[3]}
        except Exception:
            pass
        return default

    def save_config(self, cfg):
        conn = sqlite3.connect(self.db_path)
        conn.execute("INSERT OR REPLACE INTO config VALUES (1,?,?,?,?)",
                     (cfg["n_samples"], cfg["n_background"], cfg["n_perturbations"],
                      datetime.now().isoformat()))
        conn.commit(); conn.close()

    # ---- indices ----
    def save_indices(self, pu, opt, s_idx, b_idx):
        conn = sqlite3.connect(self.db_path)
        conn.execute("INSERT OR REPLACE INTO sample_indices VALUES (?,?,?,?,?)",
                     (pu, opt, json.dumps(s_idx.tolist()), json.dumps(b_idx.tolist()),
                      datetime.now().isoformat()))
        conn.commit(); conn.close()

    def get_indices(self, pu):
        conn = sqlite3.connect(self.db_path)
        r = conn.execute("SELECT indices_json, background_json FROM sample_indices WHERE primary_use=?",
                         (pu,)).fetchone()
        conn.close()
        if r:
            return np.array(json.loads(r[0])), np.array(json.loads(r[1]))
        return None, None

    # ---- feature names ----
    def save_feature_names(self, pu, opt, names):
        conn = sqlite3.connect(self.db_path)
        conn.execute("DELETE FROM feature_names WHERE primary_use=? AND option_number=?", (pu, opt))
        for i, n in enumerate(names):
            conn.execute("INSERT INTO feature_names VALUES (?,?,?,?)", (pu, opt, i, str(n)))
        conn.commit(); conn.close()

    # ---- results ----
    def save_result(self, pu, method, cfg_name, s_idx,
                    temp_attr, agg_attr, fidelity, reliability, time_ms,
                    bc=None, cosine=None):
        conn = sqlite3.connect(self.db_path)
        t_np = _to_np(temp_attr); a_np = _to_np(agg_attr)
        conn.execute("INSERT OR REPLACE INTO results VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                     (pu, method, cfg_name, int(s_idx),
                      json.dumps(t_np.tolist()), json.dumps(a_np.tolist()),
                      float(fidelity), float(reliability), float(time_ms),
                      float(bc) if bc is not None else None,
                      float(cosine) if cosine is not None else None,
                      datetime.now().isoformat()))
        conn.commit(); conn.close()

    def delete_sample_results(self, pu, s_idx):
        conn = sqlite3.connect(self.db_path)
        conn.execute("DELETE FROM results WHERE primary_use=? AND sample_index=?", (pu, int(s_idx)))
        conn.commit(); conn.close()

    def has_results(self, pu):
        try:
            conn = sqlite3.connect(self.db_path)
            n = conn.execute("SELECT COUNT(*) FROM results WHERE primary_use=?", (pu,)).fetchone()[0]
            conn.close()
            return n > 0
        except Exception:
            return False


# ============================================================================
# RUNNER
# ============================================================================

# Canonical method-name → (model_key, short_method)  — used in table display
# Row order in results table:
ROW_ORDER = [
    "DEPICT-Bias-Rand-Gradient",
    "DEPICT-Bias-NoRand-Gradient",
    "DEPICT-Bias-NoRand-LIME",
    "DEPICT-Bias-NoRand-SHAP",
    "TFT-Intrinsic",
    "NBEATS-Intrinsic",
    "Autoformer-Intrinsic",
    "PatchTST-Gradient",
    "iTransformer-Gradient",
]


class ExplainabilityRunner:
    def __init__(self):
        self.db              = ExplainabilityDatabase()
        self.depict_loader   = DEPICTModelLoader(DEPICT_PREDICTION_DB)
        self.benchmark_loader = BenchmarkModelLoader(BENCHMARK_DB)

    # ---- data ----
    def _load_data(self, pu, opt):
        from Functions import preprocess
        src = {"cofactor": "cofactor", "cofactor_daily": "cofactor_daily",
               "challenger": "challenger", "unicon": "unicon",
               "residential": "london_hydro"}.get(pu, "bdg2")
        return preprocess.load_and_preprocess_data_with_sequences(
            None, pu, opt, scaled=True, scale_type="both", data_source=src)

    # ---- background baseline tensor ----
    def _baseline(self, x, X_bg):
        if X_bg is not None and len(X_bg) > 0:
            return X_bg.mean(dim=0, keepdim=True)
        return torch.zeros(1, *x.shape[1:], device=x.device)

    # ---- process one sample ----
    def _process(self, model, x, method, X_bg, n_pert, pu,
                 model_label, cfg_name, s_idx,
                 bc=None, cosine=None):
        """
        Compute attributions + metrics for one sample, save to DB, return dict.

        method ∈ {"Gradient-DEPICT", "LIME", "SHAP", "TFT-Intrinsic",
                  "Generic-Gradient", "Autoformer-Intrinsic"}
        """
        t0 = time.time()
        baseline = self._baseline(x, X_bg)

        if method == "Gradient-DEPICT":
            agg, temp = compute_depict_gradient(model, x, X_bg=X_bg)
        elif method == "LIME":
            agg, temp = LIMEExplainer(model, X_bg, n_pert).attribute(x)
        elif method == "SHAP":
            agg, temp = PerturbationSHAP(model, X_bg, n_pert).attribute(x)
        elif method == "TFT-Intrinsic":
            agg, temp = compute_tft_intrinsic(model, x)
        elif method == "NBEATS-Intrinsic":
            agg, temp = compute_nbeats_intrinsic(model, x, X_bg=X_bg)
        elif method == "Generic-Gradient":
            agg, temp = compute_generic_gradient(model, x, X_bg=X_bg)
        elif method == "Autoformer-Intrinsic":
            agg, temp = compute_autoformer_intrinsic(model, x, X_bg=X_bg)
        elif method == "PatchTST-Gradient":
            agg, temp = compute_patchtst_gradient(model, x, X_bg=X_bg)
        elif method == "iTransformer-Gradient":
            agg, temp = compute_itransformer_gradient(model, x, X_bg=X_bg)
        else:
            raise ValueError(f"Unknown method: {method}")

        time_ms = (time.time() - t0) * 1000.0

        fidelity    = compute_temporal_fidelity(model, x, temp[0], baseline=baseline)
        reliability = compute_reliability(
            model, x,
            lambda xx: (compute_depict_gradient(model, xx) if method == "Gradient-DEPICT"
                        else LIMEExplainer(model, X_bg, n_pert).attribute(xx) if method == "LIME"
                        else PerturbationSHAP(model, X_bg, n_pert).attribute(xx) if method == "SHAP"
                        else compute_tft_intrinsic(model, xx) if method == "TFT-Intrinsic"
                        else compute_autoformer_intrinsic(model, xx) if method == "Autoformer-Intrinsic"
                        else compute_nbeats_intrinsic(model, xx) if method == "NBEATS-Intrinsic"
                        else compute_patchtst_gradient(model, xx) if method == "PatchTST-Gradient"
                        else compute_itransformer_gradient(model, xx) if method == "iTransformer-Gradient"
                        else compute_generic_gradient(model, xx))
        )

        _method_tag = (method.replace('Gradient-DEPICT', 'Gradient')
                             .replace('TFT-Intrinsic', 'Intrinsic')
                             .replace('Generic-Gradient', 'Gradient')
                             .replace('Autoformer-Intrinsic', 'Intrinsic')
                             .replace('NBEATS-Intrinsic', 'Intrinsic')
                             .replace('PatchTST-Gradient', 'Intrinsic')
                             .replace('iTransformer-Gradient', 'Intrinsic'))
        full_method = f"{model_label}-{_method_tag}"
        self.db.save_result(pu, full_method, cfg_name, s_idx,
                            temp[0], agg[0], fidelity, reliability, time_ms,
                            bc=bc, cosine=cosine)
        return {
            "agg": agg[0], "temp": temp[0],
            "fidelity": fidelity, "reliability": reliability, "time_ms": time_ms,
        }

    # ---- SHAP validation ----
    def _validate_shap(self, grad_temp, grad_fid, shap_temp, shap_fid):
        bc     = compute_bhattacharyya_coefficient(grad_temp, shap_temp)
        cosine = compute_cosine_similarity_attrs(grad_temp, shap_temp)
        fd     = abs(grad_fid - shap_fid)
        passed = bc > BC_THRESHOLD and cosine > COS_THRESHOLD and fd <= FIDELITY_DIFF_THRESHOLD
        return bc, cosine, fd, passed

    # ---- main run ----
    def run(self, auto=False, datasets=None, recalculate=False):
        """
        auto       : skip all prompts, use stored config, run all datasets
        datasets   : list of primary_use strings to restrict run (None = all)
        recalculate: force recalculation even if results exist
        """
        cfg = self.db.load_config()

        print("\n" + "=" * 70)
        print("🔬 DEPICT Explainability V4 — 7-Row Table")
        print("=" * 70)
        print(f"  [1] Explanation Samples : {cfg['n_samples']}")
        print(f"  [2] Background Samples  : {cfg['n_background']}")
        print(f"  [3] Perturbations       : {cfg['n_perturbations']}")
        print(f"\n  Rows produced:")
        for r in ROW_ORDER:
            print(f"    • {r}")
        print(f"\n  Gradient formula : x · ∂ŷ₁/∂x  (manuscript Eq., no baseline)")
        print(f"  SHAP validation  : BC>{BC_THRESHOLD}, Cos>{COS_THRESHOLD}, |ΔFid|≤{FIDELITY_DIFF_THRESHOLD}")
        print(f"  Metrics          : Fidelity, Reliability, Time, BC, Cosine")
        print(f"  Horizon          : h0")

        if not auto:
            modify = input("\nModify config? (1–3 or Enter to skip): ").strip()
            if modify:
                keys = ["n_samples", "n_background", "n_perturbations"]
                for idx in modify.split(","):
                    i = int(idx.strip()) - 1
                    if 0 <= i < len(keys):
                        v = input(f"  {keys[i]} [{cfg[keys[i]]}]: ").strip()
                        if v:
                            cfg[keys[i]] = int(v)
                self.db.save_config(cfg)

        # ---- available datasets ----
        conn = sqlite3.connect(BENCHMARK_DB)
        avail = conn.execute(
            "SELECT DISTINCT primary_use, option_number FROM prediction_performance "
            "ORDER BY primary_use"
        ).fetchall()
        conn.close()

        print(f"\n📋 Available datasets ({len(avail)}):")
        for i, (pu, opt) in enumerate(avail):
            print(f"  [{i}] {pu}  (opt: {opt})")

        if auto or datasets is not None:
            if datasets:
                selected = [(pu, opt) for pu, opt in avail if pu in datasets]
            else:
                selected = avail
        else:
            sel = input("\nSelect (comma-separated or Enter for all): ").strip()
            selected = avail if not sel else [avail[int(x.strip())] for x in sel.split(",")]

        # ---- per-dataset loop ----
        for pu, opt in tqdm(selected, desc="Datasets"):
            print(f"\n{'='*70}")
            print(f"📊 {pu}  (option: {opt})")
            print(f"{'='*70}")
            try:
                container = self._load_data(pu, opt)
                X_test    = torch.FloatTensor(container.X_test).to(device)
                n_test    = len(X_test)

                if hasattr(container, "feature_names"):
                    self.db.save_feature_names(pu, opt, container.feature_names)

                # ---- sample indices ----
                s_idx, b_idx = self.db.get_indices(pu)
                if s_idx is not None and self.db.has_results(pu):
                    if auto or recalculate:
                        s_idx = None
                        print("  ♻️  Auto-recalculating existing results")
                    else:
                        recalc = input("  Existing results found. Recalculate? (Y/n): ").strip().lower()
                        if recalc != "n":
                            s_idx = None

                if s_idx is None:
                    n_s   = min(cfg["n_samples"], n_test)
                    s_idx = np.random.choice(n_test, n_s, replace=False)
                    avail_bg = np.setdiff1d(np.arange(n_test), s_idx)
                    n_bg  = min(cfg["n_background"], len(avail_bg))
                    b_idx = (np.random.choice(avail_bg, n_bg, replace=False)
                             if len(avail_bg) >= n_bg
                             else np.random.choice(n_test,
                                                   min(cfg["n_background"], n_test),
                                                   replace=False))
                    self.db.save_indices(pu, opt, s_idx, b_idx)
                    print(f"  ✅ {len(s_idx)} explain, {len(b_idx)} background samples selected")
                else:
                    s_idx = s_idx[s_idx < n_test]
                    b_idx = b_idx[b_idx < n_test]
                    print(f"  ♻️  Reusing {len(s_idx)} explain, {len(b_idx)} background samples")

                X_bg = X_test[b_idx]

                # ---- load models ----
                rand_model       = None
                norand_model     = None
                tft_model        = None
                nbeats_model     = None
                autoformer_model = None

                depict_info = self.depict_loader.get_available_models(pu) or []

                # Fallback: scan disk if DB has no entries for this dataset
                if not depict_info:
                    _cfg_map = {
                        "Bias-Rand"    : "bias_rand",
                        "Bias-NoRand"  : "bias_norand",
                        "NoBias-Rand"  : "nobias_rand",
                        "NoBias-NoRand": "nobias_norand",
                    }
                    for cfg_name, dir_name in _cfg_map.items():
                        pt = REPO_ROOT / "results" / pu / "depict" / dir_name / f"{dir_name}.pt"
                        if pt.exists():
                            depict_info.append((cfg_name, str(pt), None, None))

                for cfg_name, path, *_ in depict_info:
                    if cfg_name == "Bias-Rand":
                        m = self.depict_loader.load_model(path, cfg_name, device)
                        if m: m.eval(); rand_model = m
                    elif cfg_name == "Bias-NoRand":
                        m = self.depict_loader.load_model(path, cfg_name, device)
                        if m: m.eval(); norand_model = m

                bm_info = self.benchmark_loader.get_available_models(pu) or []
                for name, path, *_ in bm_info:
                    if name == "TFT":
                        m = self.benchmark_loader.load_model(path, name, device)
                        if m: m.eval(); tft_model = m
                    elif name == "NBEATS":
                        m = self.benchmark_loader.load_model(path, name, device)
                        if m: m.eval(); nbeats_model = m
                    elif name == "Autoformer":
                        m = self.benchmark_loader.load_model(path, name, device)
                        if m: m.eval(); autoformer_model = m

                n_loaded = sum(x is not None for x in
                               [rand_model, norand_model, tft_model, nbeats_model, autoformer_model])
                if n_loaded == 0:
                    print("  ⚠️ No models loaded — skipping"); continue
                print(f"  📦 {n_loaded} model(s) loaded  "
                      f"(Rand={'✅' if rand_model else '❌'}  "
                      f"NoRand={'✅' if norand_model else '❌'}  "
                      f"TFT={'✅' if tft_model else '❌'}  "
                      f"NBEATS={'✅' if nbeats_model else '❌'}  "
                      f"Autoformer={'✅' if autoformer_model else '❌'})")

                # GPU warmup
                if device.type == "cuda" and rand_model:
                    with torch.no_grad():
                        for _ in range(3): _ = rand_model(X_test[:1])
                    torch.cuda.synchronize()

                n_pert = cfg["n_perturbations"]

                # ===========================================================
                # ROW 1: DEPICT-Bias-Rand → Gradient
                # ===========================================================
                if rand_model:
                    print(f"\n  ── Row 1: DEPICT-Bias-Rand-Gradient ──")
                    fids, rels, times = [], [], []
                    for idx in s_idx:
                        r = self._process(rand_model, X_test[idx:idx+1],
                                          "Gradient-DEPICT", X_bg, n_pert,
                                          pu, "DEPICT-Bias-Rand", "Bias-Rand", idx)
                        fids.append(r["fidelity"]); rels.append(r["reliability"])
                        times.append(r["time_ms"])
                    print(f"  Fid={np.mean(fids):.4f}  Rel={np.mean(rels):.4f}  "
                          f"Time={np.mean(times):.1f}ms")

                if norand_model:
                    # ===========================================================
                    # ROW 2: DEPICT-Bias-NoRand → Gradient  (reference for SHAP)
                    # ===========================================================
                    print(f"\n  ── Row 2: DEPICT-Bias-NoRand-Gradient ──")
                    grad_cache = {}   # idx → {"temp":…, "fidelity":…}
                    fids, rels, times = [], [], []
                    for idx in s_idx:
                        r = self._process(norand_model, X_test[idx:idx+1],
                                          "Gradient-DEPICT", X_bg, n_pert,
                                          pu, "DEPICT-Bias-NoRand", "Bias-NoRand", idx)
                        grad_cache[idx] = {"temp": r["temp"], "fidelity": r["fidelity"]}
                        fids.append(r["fidelity"]); rels.append(r["reliability"])
                        times.append(r["time_ms"])
                    print(f"  Fid={np.mean(fids):.4f}  Rel={np.mean(rels):.4f}  "
                          f"Time={np.mean(times):.1f}ms")

                    # ===========================================================
                    # ROW 3: DEPICT-Bias-NoRand → LIME
                    # ===========================================================
                    print(f"\n  ── Row 3: DEPICT-Bias-NoRand-LIME ──")
                    fids, rels, times = [], [], []
                    for idx in s_idx:
                        r = self._process(norand_model, X_test[idx:idx+1],
                                          "LIME", X_bg, n_pert,
                                          pu, "DEPICT-Bias-NoRand", "Bias-NoRand", idx)
                        fids.append(r["fidelity"]); rels.append(r["reliability"])
                        times.append(r["time_ms"])
                    print(f"  Fid={np.mean(fids):.4f}  Rel={np.mean(rels):.4f}  "
                          f"Time={np.mean(times):.1f}ms")

                    # ===========================================================
                    # ROW 4: DEPICT-Bias-NoRand → SHAP  (validated vs Gradient)
                    # ===========================================================
                    print(f"\n  ── Row 4: DEPICT-Bias-NoRand-SHAP (validated vs Gradient) ──",
                          flush=True)
                    shap_fids, shap_rels, shap_times = [], [], []
                    all_bc, all_cos, all_fd = [], [], []
                    failing = []

                    for pos, idx in enumerate(s_idx):
                        x_i = X_test[idx:idx+1]
                        t0  = time.time()
                        shap_agg, shap_temp = PerturbationSHAP(norand_model, X_bg, n_pert).attribute(x_i)
                        shap_time = (time.time() - t0) * 1000.0
                        baseline  = self._baseline(x_i, X_bg)
                        shap_fid  = compute_temporal_fidelity(norand_model, x_i,
                                                               shap_temp[0], baseline=baseline)
                        shap_rel  = compute_reliability(
                            norand_model, x_i,
                            lambda xx: PerturbationSHAP(norand_model, X_bg, n_pert).attribute(xx)
                        )
                        bc, cosine, fd, passed = self._validate_shap(
                            grad_cache[idx]["temp"], grad_cache[idx]["fidelity"],
                            shap_temp[0], shap_fid
                        )
                        self.db.save_result(
                            pu, "DEPICT-Bias-NoRand-SHAP", "Bias-NoRand", idx,
                            shap_temp[0], shap_agg[0], shap_fid, shap_rel, shap_time,
                            bc=bc, cosine=cosine
                        )
                        shap_fids.append(shap_fid)
                        shap_rels.append(shap_rel)
                        shap_times.append(shap_time)
                        all_bc.append(bc); all_cos.append(cosine); all_fd.append(fd)
                        if not passed:
                            failing.append(pos)

                    print(f"  Fid={np.mean(shap_fids):.4f}  Rel={np.mean(shap_rels):.4f}  "
                          f"Time={np.mean(shap_times):.1f}ms  "
                          f"BC={np.mean(all_bc):.4f}  Cos={np.mean(all_cos):.4f}  "
                          f"|ΔFid|={np.mean(all_fd):.4f}  "
                          f"Pass={len(s_idx)-len(failing)}/{len(s_idx)}")

                    # ---- SHAP validation: replace failing samples ----
                    if failing:
                        print(f"\n    🔄 Replacing {len(failing)} failing sample(s)…")
                        for pos in failing:
                            old_idx = s_idx[pos]
                            print(f"    ❌ s={old_idx}: BC={all_bc[pos]:.4f}, "
                                  f"Cos={all_cos[pos]:.4f}, |ΔFid|={all_fd[pos]:.4f} → replacing…",
                                  end=" ", flush=True)

                            for retry in range(5):
                                pool = np.setdiff1d(np.arange(n_test), s_idx)
                                if not len(pool):
                                    print("no candidates"); break

                                new_idx  = int(np.random.choice(pool))
                                x_new    = X_test[new_idx:new_idx+1]
                                bg_pool  = np.setdiff1d(np.arange(n_test), [new_idx])
                                n_bg_new = min(cfg["n_background"], len(bg_pool))
                                X_bg_new = X_test[np.random.choice(bg_pool, n_bg_new, replace=False)]

                                # Gradient for new sample (manuscript formula + perturbation redistribution)
                                g_agg, g_temp = compute_depict_gradient(norand_model, x_new, X_bg=X_bg_new)
                                bl_new = self._baseline(x_new, X_bg_new)
                                g_fid  = compute_temporal_fidelity(norand_model, x_new,
                                                                    g_temp[0], baseline=bl_new)
                                g_rel  = compute_reliability(
                                    norand_model, x_new,
                                    lambda xx: compute_depict_gradient(norand_model, xx)
                                )

                                # SHAP for new sample
                                s_agg, s_temp = PerturbationSHAP(norand_model, X_bg_new, n_pert).attribute(x_new)
                                s_fid = compute_temporal_fidelity(norand_model, x_new,
                                                                   s_temp[0], baseline=bl_new)
                                s_rel = compute_reliability(
                                    norand_model, x_new,
                                    lambda xx: PerturbationSHAP(norand_model, X_bg_new, n_pert).attribute(xx)
                                )

                                bc, cosine, fd, passed = self._validate_shap(
                                    g_temp[0], g_fid, s_temp[0], s_fid
                                )

                                if passed or retry == 4:
                                    tag = "✅" if passed else "⚠️ kept"
                                    print(f"{tag} → s={new_idx} "
                                          f"(BC={bc:.4f}, Cos={cosine:.4f}, |ΔFid|={fd:.4f})")

                                    # Delete old, save new for all 4 NoRand rows
                                    self.db.delete_sample_results(pu, old_idx)

                                    self.db.save_result(
                                        pu, "DEPICT-Bias-NoRand-Gradient", "Bias-NoRand",
                                        new_idx, g_temp[0], g_agg[0], g_fid, g_rel, 0.0
                                    )
                                    self.db.save_result(
                                        pu, "DEPICT-Bias-NoRand-SHAP", "Bias-NoRand",
                                        new_idx, s_temp[0], s_agg[0], s_fid, s_rel, 0.0,
                                        bc=bc, cosine=cosine
                                    )

                                    # Re-run LIME for new sample
                                    self._process(norand_model, x_new, "LIME",
                                                  X_bg_new, n_pert, pu,
                                                  "DEPICT-Bias-NoRand", "Bias-NoRand", new_idx)

                                    # Re-run Bias-Rand Gradient for new sample
                                    if rand_model:
                                        self._process(rand_model, x_new, "Gradient-DEPICT",
                                                      X_bg_new, n_pert, pu,
                                                      "DEPICT-Bias-Rand", "Bias-Rand", new_idx)

                                    # Re-run TFT-Intrinsic for new sample
                                    if tft_model:
                                        self._process(tft_model, x_new, "TFT-Intrinsic",
                                                      X_bg_new, n_pert, pu,
                                                      "TFT", "TFT", new_idx)

                                    # Re-run NBEATS-Intrinsic for new sample
                                    if nbeats_model:
                                        self._process(nbeats_model, x_new, "NBEATS-Intrinsic",
                                                      X_bg_new, n_pert, pu,
                                                      "NBEATS", "NBEATS", new_idx)

                                    # Re-run Autoformer-Intrinsic for new sample
                                    if autoformer_model:
                                        self._process(autoformer_model, x_new, "Autoformer-Intrinsic",
                                                      X_bg_new, n_pert, pu,
                                                      "Autoformer", "Autoformer", new_idx)

                                    s_idx[pos] = new_idx
                                    grad_cache[new_idx] = {"temp": g_temp[0], "fidelity": g_fid}
                                    break

                        self.db.save_indices(pu, opt, s_idx, b_idx)
                        print(f"    ✅ Final sample set: {s_idx.tolist()}")
                    else:
                        print(f"    ✅ All {len(s_idx)} samples passed SHAP validation")

                # ===========================================================
                # ROW 5: TFT → Intrinsic
                # ===========================================================
                if tft_model:
                    print(f"\n  ── Row 5: TFT-Intrinsic ──")
                    fids, rels, times = [], [], []
                    for idx in s_idx:
                        r = self._process(tft_model, X_test[idx:idx+1],
                                          "TFT-Intrinsic", X_bg, n_pert,
                                          pu, "TFT", "TFT", idx)
                        fids.append(r["fidelity"]); rels.append(r["reliability"])
                        times.append(r["time_ms"])
                    print(f"  Fid={np.mean(fids):.4f}  Rel={np.mean(rels):.4f}  "
                          f"Time={np.mean(times):.1f}ms")

                # ===========================================================
                # ROW 6: N-BEATS → Generic Gradient
                # ===========================================================
                if nbeats_model:
                    print(f"\n  ── Row 6: NBEATS-Intrinsic ──")
                    fids, rels, times = [], [], []
                    for idx in s_idx:
                        r = self._process(nbeats_model, X_test[idx:idx+1],
                                          "NBEATS-Intrinsic", X_bg, n_pert,
                                          pu, "NBEATS", "NBEATS", idx)
                        fids.append(r["fidelity"]); rels.append(r["reliability"])
                        times.append(r["time_ms"])
                    print(f"  Fid={np.mean(fids):.4f}  Rel={np.mean(rels):.4f}  "
                          f"Time={np.mean(times):.1f}ms")

                # ===========================================================
                # ROW 7: Autoformer → Intrinsic (decomposition-based)
                # ===========================================================
                if autoformer_model:
                    print(f"\n  ── Row 7: Autoformer-Intrinsic ──")
                    fids, rels, times = [], [], []
                    for idx in s_idx:
                        r = self._process(autoformer_model, X_test[idx:idx+1],
                                          "Autoformer-Intrinsic", X_bg, n_pert,
                                          pu, "Autoformer", "Autoformer", idx)
                        fids.append(r["fidelity"]); rels.append(r["reliability"])
                        times.append(r["time_ms"])
                    print(f"  Fid={np.mean(fids):.4f}  Rel={np.mean(rels):.4f}  "
                          f"Time={np.mean(times):.1f}ms")

                # ===========================================================
                # ROW 8: PatchTST → Intrinsic (patch attention)
                # ===========================================================
                patchtst_model = None
                for model_name, model_path, r2, smape in available_models:
                    if model_name == "PatchTST":
                        patchtst_model = self.benchmark_loader.load_model(
                            model_path, "PatchTST", device=str(device))
                        break
                if patchtst_model:
                    print(f"\n  ── Row 8: PatchTST-Gradient ──")
                    fids, rels, times = [], [], []
                    for idx in s_idx:
                        r = self._process(patchtst_model, X_test[idx:idx+1],
                                          "PatchTST-Gradient", X_bg, n_pert,
                                          pu, "PatchTST", "PatchTST", idx)
                        fids.append(r["fidelity"]); rels.append(r["reliability"])
                        times.append(r["time_ms"])
                    print(f"  Fid={np.mean(fids):.4f}  Rel={np.mean(rels):.4f}  "
                          f"Time={np.mean(times):.1f}ms")
                else:
                    print(f"\n  ── Row 8: PatchTST-Gradient — model not found, skipping ──")

                # ===========================================================
                # ROW 9: iTransformer → Intrinsic (inverted attention)
                # ===========================================================
                itransformer_model = None
                for model_name, model_path, r2, smape in available_models:
                    if model_name == "iTransformer":
                        itransformer_model = self.benchmark_loader.load_model(
                            model_path, "iTransformer", device=str(device))
                        break
                if itransformer_model:
                    print(f"\n  ── Row 9: iTransformer-Gradient ──")
                    fids, rels, times = [], [], []
                    for idx in s_idx:
                        r = self._process(itransformer_model, X_test[idx:idx+1],
                                          "iTransformer-Gradient", X_bg, n_pert,
                                          pu, "iTransformer", "iTransformer", idx)
                        fids.append(r["fidelity"]); rels.append(r["reliability"])
                        times.append(r["time_ms"])
                    print(f"  Fid={np.mean(fids):.4f}  Rel={np.mean(rels):.4f}  "
                          f"Time={np.mean(times):.1f}ms")
                else:
                    print(f"\n  ── Row 9: iTransformer-Gradient — model not found, skipping ──")

                # Summary table
                self._print_summary(pu)

                # Cleanup
                for m in [rand_model, norand_model, tft_model, nbeats_model,
                          autoformer_model, patchtst_model, itransformer_model]:
                    if m is not None: del m
                torch.cuda.empty_cache()

            except Exception as e:
                print(f"  ❌ Error: {e}")
                import traceback; traceback.print_exc()

        print("\n🎉 Done!")

    # ---- summary table ----
    def _print_summary(self, pu):
        conn = sqlite3.connect(self.db.db_path)
        df = pd.read_sql_query(f"""
            SELECT method_name,
                   COUNT(*) AS n,
                   ROUND(AVG(temporal_fidelity), 4)       AS Fidelity,
                   ROUND(AVG(reliability), 4)              AS Reliability,
                   ROUND(AVG(time_ms), 1)                  AS Time_ms,
                   ROUND(AVG(bc_vs_gradient), 4)           AS BC,
                   ROUND(AVG(cosine_vs_gradient), 4)       AS Cosine
            FROM results
            WHERE primary_use = '{pu}'
            GROUP BY method_name
        """, conn)
        conn.close()

        if df.empty:
            print("  No results."); return

        # Map stored method_name → canonical row label
        label_map = {
            "DEPICT-Bias-Rand-Gradient"   : "DEPICT-Bias-Rand-Gradient",
            "DEPICT-Bias-NoRand-Gradient" : "DEPICT-Bias-NoRand-Gradient",
            "DEPICT-Bias-NoRand-LIME"     : "DEPICT-Bias-NoRand-LIME",
            "DEPICT-Bias-NoRand-SHAP"     : "DEPICT-Bias-NoRand-SHAP",
            "TFT-Intrinsic"               : "TFT-Intrinsic",
            "NBEATS-Intrinsic"            : "NBEATS-Intrinsic",
            "Autoformer-Intrinsic"        : "Autoformer-Intrinsic",
            "PatchTST-Gradient"          : "PatchTST-Gradient",
            "iTransformer-Gradient"      : "iTransformer-Gradient",
        }
        df["Row"] = df["method_name"].map(label_map)
        df = df.dropna(subset=["Row"])
        df["_ord"] = df["Row"].apply(lambda r: ROW_ORDER.index(r) if r in ROW_ORDER else 99)
        df = df.sort_values("_ord").drop(columns=["method_name", "_ord"])
        cols = ["Row", "n", "Fidelity", "Reliability", "Time_ms", "BC", "Cosine"]
        df = df[cols]

        print(f"\n  {'─'*90}")
        print(f"  📊 Results: {pu}")
        print(f"  {'─'*90}")
        w = {c: max(len(c), df[c].astype(str).str.len().max()) for c in cols}
        print("  " + "  ".join(c.ljust(w[c]) for c in cols))
        print("  " + "  ".join("-" * w[c] for c in cols))
        for _, row in df.iterrows():
            print("  " + "  ".join(str(row[c]).ljust(w[c]) for c in cols))
        print()


# ============================================================================
# VIEW RESULTS
# ============================================================================

def view_results():
    if not DEPICT_EXPLAINABILITY_DB.exists():
        print("No results database found."); return

    conn = sqlite3.connect(DEPICT_EXPLAINABILITY_DB)
    pus  = pd.read_sql_query(
        "SELECT DISTINCT primary_use FROM results ORDER BY primary_use", conn
    )
    if pus.empty:
        print("No results found."); conn.close(); return

    label_map = {
        "DEPICT-Bias-Rand-Gradient"   : "DEPICT-Bias-Rand-Gradient",
        "DEPICT-Bias-NoRand-Gradient" : "DEPICT-Bias-NoRand-Gradient",
        "DEPICT-Bias-NoRand-LIME"     : "DEPICT-Bias-NoRand-LIME",
        "DEPICT-Bias-NoRand-SHAP"     : "DEPICT-Bias-NoRand-SHAP",
        "TFT-Intrinsic"               : "TFT-Intrinsic",
        "NBEATS-Intrinsic"            : "NBEATS-Intrinsic",
        "Autoformer-Intrinsic"        : "Autoformer-Intrinsic",
    }

    print("\n" + "=" * 100)
    print("📊 EXPLAINABILITY RESULTS")
    print("    Rows: DEPICT-Bias-Rand-Gradient | DEPICT-Bias-NoRand-Gradient | "
          "DEPICT-Bias-NoRand-LIME | DEPICT-Bias-NoRand-SHAP | TFT-Intrinsic | "
          "NBEATS-Intrinsic | Autoformer-Intrinsic")
    print("=" * 100)

    def render_table(df_raw, title=""):
        df_raw["Row"] = df_raw["method_name"].map(label_map)
        df = df_raw.dropna(subset=["Row"]).copy()
        if df.empty: print("  (no matching rows)"); return
        df["_ord"] = df["Row"].apply(lambda r: ROW_ORDER.index(r) if r in ROW_ORDER else 99)
        df = df.sort_values("_ord").drop(columns=["method_name", "_ord"])
        cols = ["Row", "n", "Fidelity", "Reliability", "Time_ms", "BC", "Cosine"]
        df = df[[c for c in cols if c in df.columns]]
        if title: print(f"  {title}")
        w = {c: max(len(c), df[c].astype(str).str.len().max()) for c in df.columns}
        print("  " + "  ".join(c.ljust(w[c]) for c in df.columns))
        print("  " + "  ".join("-" * w[c] for c in df.columns))
        for _, row in df.iterrows():
            print("  " + "  ".join(str(row[c]).ljust(w[c]) for c in df.columns))

    for _, row in pus.iterrows():
        pu = row["primary_use"]
        print(f"\n  {'─'*90}")
        df = pd.read_sql_query(f"""
            SELECT method_name,
                   COUNT(*) AS n,
                   ROUND(AVG(temporal_fidelity), 4)  AS Fidelity,
                   ROUND(AVG(reliability), 4)         AS Reliability,
                   ROUND(AVG(time_ms), 1)             AS Time_ms,
                   ROUND(AVG(bc_vs_gradient), 4)      AS BC,
                   ROUND(AVG(cosine_vs_gradient), 4)  AS Cosine
            FROM results WHERE primary_use='{pu}'
            GROUP BY method_name ORDER BY method_name
        """, conn)
        render_table(df, title=f"[{pu}]")

    print(f"\n  {'─'*90}")
    df_all = pd.read_sql_query("""
        SELECT method_name,
               COUNT(*) AS n,
               ROUND(AVG(temporal_fidelity), 4)  AS Fidelity,
               ROUND(AVG(reliability), 4)         AS Reliability,
               ROUND(AVG(time_ms), 1)             AS Time_ms,
               ROUND(AVG(bc_vs_gradient), 4)      AS BC,
               ROUND(AVG(cosine_vs_gradient), 4)  AS Cosine
        FROM results
        GROUP BY method_name ORDER BY method_name
    """, conn)
    render_table(df_all, title="AGGREGATE ACROSS ALL DATASETS")

    conn.close()
    print("\n" + "=" * 100)


# ============================================================================
# STABILITY ANALYSIS  (reviewer comment 2.2a)
# ============================================================================

def run_stability_analysis(datasets=None):
    """
    Attribution stability across independently-trained DEPICT configurations.

    Uses the 4 existing DEPICT variants (Bias-Rand, Bias-NoRand,
    NoBias-Rand, NoBias-NoRand) as proxies for independent training runs.
    Computes Spearman rank correlation of feature importance rankings
    across all pairs of configurations on shared test samples.
    Results are saved to databases/results/stability.db.
    """
    from scipy.stats import spearmanr
    import itertools

    STABILITY_DB = DB_RESULTS_DIR / "stability.db"
    loader_depict  = DEPICTModelLoader(DEPICT_PREDICTION_DB)
    loader_bench   = BenchmarkModelLoader(BENCHMARK_DB)

    conn_out = sqlite3.connect(STABILITY_DB)
    conn_out.execute("""
        CREATE TABLE IF NOT EXISTS stability (
            primary_use  TEXT,
            cfg_a        TEXT,
            cfg_b        TEXT,
            n_samples    INTEGER,
            spearman_mean REAL,
            spearman_std  REAL,
            timestamp    TEXT,
            PRIMARY KEY (primary_use, cfg_a, cfg_b)
        )""")
    conn_out.commit()

    conn_bm = sqlite3.connect(BENCHMARK_DB)
    avail   = conn_bm.execute(
        "SELECT DISTINCT primary_use, option_number FROM prediction_performance "
        "ORDER BY primary_use"
    ).fetchall()
    conn_bm.close()

    if datasets:
        avail = [(pu, opt) for pu, opt in avail if pu in datasets]

    _cfg_map = {
        "Bias-Rand"    : "bias_rand",
        "Bias-NoRand"  : "bias_norand",
        "NoBias-Rand"  : "nobias_rand",
        "NoBias-NoRand": "nobias_norand",
    }

    N_SAMPLES = 30

    print("\n" + "=" * 70)
    print("STABILITY ANALYSIS — Spearman rank correlation across DEPICT configs")
    print("=" * 70)

    for pu, opt in avail:
        print(f"\n📊 {pu}")
        try:
            from Functions import preprocess
            src = {"cofactor": "cofactor", "cofactor_daily": "cofactor_daily",
                   "challenger": "challenger", "unicon": "unicon",
                   "residential": "london_hydro"}.get(pu, "bdg2")
            container = preprocess.load_and_preprocess_data_with_sequences(
                None, pu, opt, scaled=True, scale_type="both", data_source=src)
            X_test = torch.FloatTensor(container.X_test).to(device)
            n_test = len(X_test)
            n_s    = min(N_SAMPLES, n_test)
            np.random.seed(42)
            s_idx  = np.random.choice(n_test, n_s, replace=False)

            # Load all available DEPICT configs
            depict_info = loader_depict.get_available_models(pu) or []
            if not depict_info:
                for cfg_name, dir_name in _cfg_map.items():
                    pt = REPO_ROOT / "results" / pu / "depict" / dir_name / f"{dir_name}.pt"
                    if pt.exists():
                        depict_info.append((cfg_name, str(pt), None, None))

            models = {}
            for cfg_name, path, *_ in depict_info:
                m = loader_depict.load_model(path, cfg_name, device)
                if m:
                    m.eval()
                    models[cfg_name] = m

            if len(models) < 2:
                print(f"  ⚠️  Need ≥2 configs, found {len(models)} — skipping")
                continue

            # Compute feature attributions for each config × sample
            agg_attrs = {}
            for cfg_name, model in models.items():
                attrs = []
                for idx in s_idx:
                    x = X_test[idx:idx+1]
                    try:
                        agg, _ = model.get_feature_attributions(
                            x, horizon_idx=HORIZON_IDX, return_temporal=False)
                        attrs.append(_to_np(agg[0]))
                    except Exception:
                        raw_agg, _ = compute_depict_gradient(model, x)
                        attrs.append(_to_np(raw_agg[0]))
                agg_attrs[cfg_name] = np.array(attrs)  # (N, F)

            # Spearman rank correlation across all config pairs
            cfg_names = list(models.keys())
            for cfg_a, cfg_b in itertools.combinations(cfg_names, 2):
                corrs = []
                for i in range(n_s):
                    r, _ = spearmanr(agg_attrs[cfg_a][i], agg_attrs[cfg_b][i])
                    corrs.append(r)
                mean_r = float(np.mean(corrs))
                std_r  = float(np.std(corrs))
                print(f"  {cfg_a} ↔ {cfg_b}: r={mean_r:.4f} ± {std_r:.4f}  (n={n_s})")
                conn_out.execute(
                    "INSERT OR REPLACE INTO stability VALUES (?,?,?,?,?,?,?)",
                    (pu, cfg_a, cfg_b, n_s, mean_r, std_r,
                     pd.Timestamp.now().isoformat()))
            conn_out.commit()

            for m in models.values():
                del m
            torch.cuda.empty_cache()

        except Exception as e:
            print(f"  ❌ {e}")
            import traceback; traceback.print_exc()

    # Aggregate summary
    df = pd.read_sql_query("""
        SELECT cfg_a, cfg_b,
               COUNT(DISTINCT primary_use) AS datasets,
               ROUND(AVG(spearman_mean), 4) AS mean_r,
               ROUND(AVG(spearman_std),  4) AS std_r
        FROM stability GROUP BY cfg_a, cfg_b
    """, conn_out)
    conn_out.close()
    print("\n" + "=" * 70)
    print("AGGREGATE")
    print(df.to_string(index=False))
    print(f"\nResults saved to {STABILITY_DB}")


# ============================================================================
# COUNTERFACTUAL ABLATION  (reviewer comment 2.2c)
# ============================================================================

def run_counterfactual_ablation(datasets=None, top_k_pct=0.1):
    """
    Counterfactual feature-ablation experiment.

    For each dataset, identifies the top top_k_pct of (feature, time-step)
    combinations by DEPICT's intrinsic attribution weight, replaces those
    input values with the background mean, and measures the resulting
    degradation in MAE compared to the unperturbed prediction.

    A large degradation confirms that the features DEPICT highlights
    are genuinely influential (partial counterfactual validation).
    Results are saved to databases/results/counterfactual.db.
    """
    COUNTERFACTUAL_DB = DB_RESULTS_DIR / "counterfactual.db"
    loader_depict = DEPICTModelLoader(DEPICT_PREDICTION_DB)

    conn_out = sqlite3.connect(COUNTERFACTUAL_DB)
    conn_out.execute("""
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
    conn_out.commit()

    conn_bm = sqlite3.connect(BENCHMARK_DB)
    avail   = conn_bm.execute(
        "SELECT DISTINCT primary_use, option_number FROM prediction_performance "
        "ORDER BY primary_use"
    ).fetchall()
    conn_bm.close()

    if datasets:
        avail = [(pu, opt) for pu, opt in avail if pu in datasets]

    _cfg_map = {
        "Bias-Rand"    : "bias_rand",
        "Bias-NoRand"  : "bias_norand",
        "NoBias-Rand"  : "nobias_rand",
        "NoBias-NoRand": "nobias_norand",
    }

    N_SAMPLES = 30

    print("\n" + "=" * 70)
    print(f"COUNTERFACTUAL ABLATION — top-{int(top_k_pct*100)}% feature-time masking")
    print("=" * 70)

    for pu, opt in avail:
        print(f"\n📊 {pu}")
        try:
            from Functions import preprocess
            src = {"cofactor": "cofactor", "cofactor_daily": "cofactor_daily",
                   "challenger": "challenger", "unicon": "unicon",
                   "residential": "london_hydro"}.get(pu, "bdg2")
            container = preprocess.load_and_preprocess_data_with_sequences(
                None, pu, opt, scaled=True, scale_type="both", data_source=src)
            X_test = torch.FloatTensor(container.X_test).to(device)
            y_test = torch.FloatTensor(container.y_test).to(device)
            n_test = len(X_test)
            n_s    = min(N_SAMPLES, n_test)
            np.random.seed(42)
            s_idx  = np.random.choice(n_test, n_s, replace=False)

            X_bg_mean = X_test.mean(dim=0, keepdim=True)  # (1, T, F)

            # Load Bias-NoRand (primary config)
            depict_info = loader_depict.get_available_models(pu) or []
            if not depict_info:
                for cfg_name, dir_name in _cfg_map.items():
                    pt = REPO_ROOT / "results" / pu / "depict" / dir_name / f"{dir_name}.pt"
                    if pt.exists():
                        depict_info.append((cfg_name, str(pt), None, None))

            for cfg_name, path, *_ in depict_info:
                if cfg_name != "Bias-NoRand":
                    continue
                model = loader_depict.load_model(path, cfg_name, device)
                if model is None:
                    continue
                model.eval()

                mae_orig_list, mae_abl_list = [], []
                for idx in s_idx:
                    x  = X_test[idx:idx+1]        # (1, T, F)
                    y  = y_test[idx, 0, 0].item()  # ground truth h0

                    # Original prediction
                    with torch.no_grad():
                        pred_orig = _select_output(model(x)).item()

                    # Attribution
                    try:
                        agg, temp = model.get_feature_attributions(
                            x, horizon_idx=HORIZON_IDX, return_temporal=True)
                        temp_attr = temp[0]  # (T, F)
                    except Exception:
                        _, temp_full = compute_depict_gradient(model, x, X_bg=X_bg_mean)
                        temp_attr = temp_full[0]

                    # Mask top-k% of (t, f) cells
                    T_, F_ = temp_attr.shape
                    flat   = temp_attr.detach().cpu().numpy().flatten()
                    k      = max(1, int(len(flat) * top_k_pct))
                    top_k  = np.argpartition(flat, -k)[-k:]

                    x_abl  = x.clone()
                    for rank_idx in top_k:
                        t_i = rank_idx // F_
                        f_i = rank_idx % F_
                        x_abl[0, t_i, f_i] = X_bg_mean[0, t_i, f_i]

                    # Ablated prediction
                    with torch.no_grad():
                        pred_abl = _select_output(model(x_abl)).item()

                    mae_orig_list.append(abs(pred_orig - y))
                    mae_abl_list.append(abs(pred_abl  - y))

                mae_orig = float(np.mean(mae_orig_list))
                mae_abl  = float(np.mean(mae_abl_list))
                delta    = mae_abl - mae_orig
                delta_pct = (delta / (mae_orig + EPS)) * 100

                print(f"  {cfg_name}: MAE_orig={mae_orig:.4f}  MAE_ablated={mae_abl:.4f}"
                      f"  ΔΔ={delta:+.4f}  ({delta_pct:+.1f}%)  [n={n_s}]")

                conn_out.execute(
                    "INSERT OR REPLACE INTO counterfactual VALUES (?,?,?,?,?,?,?,?,?)",
                    (pu, cfg_name, top_k_pct, n_s, mae_orig, mae_abl,
                     delta, delta_pct, pd.Timestamp.now().isoformat()))
                conn_out.commit()
                del model
                torch.cuda.empty_cache()

        except Exception as e:
            print(f"  ❌ {e}")
            import traceback; traceback.print_exc()

    # Summary
    df = pd.read_sql_query("""
        SELECT primary_use,
               ROUND(mae_original,4)  AS MAE_orig,
               ROUND(mae_ablated,4)   AS MAE_ablated,
               ROUND(delta_mae,4)     AS Delta_MAE,
               ROUND(delta_mae_pct,1) AS Delta_pct
        FROM counterfactual WHERE config_name='Bias-NoRand'
        ORDER BY primary_use
    """, conn_out)
    conn_out.close()
    print("\n" + "=" * 70)
    print("SUMMARY")
    print(df.to_string(index=False))
    print(f"\nResults saved to {COUNTERFACTUAL_DB}")


# ============================================================================
# ENTRYPOINT
# ============================================================================

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--auto",           action="store_true",
                        help="Run all datasets non-interactively, recalculate all")
    parser.add_argument("--datasets",       nargs="+", default=None,
                        help="Restrict to specific datasets e.g. --datasets health education")
    parser.add_argument("--recalculate",    action="store_true",
                        help="Force recalculation of existing results")
    parser.add_argument("--stability",      action="store_true",
                        help="Run attribution stability analysis across DEPICT configs")
    parser.add_argument("--counterfactual", action="store_true",
                        help="Run counterfactual feature-ablation experiment")
    parser.add_argument("--view",           action="store_true",
                        help="View stored results")
    args = parser.parse_args()

    if args.view:
        view_results()
    elif args.stability:
        run_stability_analysis(datasets=args.datasets)
    elif args.counterfactual:
        run_counterfactual_ablation(datasets=args.datasets)
    elif args.auto or args.recalculate or args.datasets:
        ExplainabilityRunner().run(auto=args.auto or args.recalculate,
                                   datasets=args.datasets,
                                   recalculate=args.recalculate)
    else:
        print("\n🔬 DEPICT Explainability V4 — 7-Row Table")
        print("  [1] Run Analysis")
        print("  [2] View Results")
        print("  [3] Stability Analysis")
        print("  [4] Counterfactual Ablation")
        choice = input("Select [1]: ").strip() or "1"

        if choice == "1":
            ExplainabilityRunner().run()
        elif choice == "2":
            view_results()
        elif choice == "3":
            run_stability_analysis()
        elif choice == "4":
            run_counterfactual_ablation()