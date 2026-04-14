"""
Name of this file: depict_models.py
DEPICT Model Components and Model Loader
=========================================
Improved AdaptiveBiasNetwork:
  - Statistical feature augmentation  (mean, std, slope, last-value)
  - Target-feature skip connection     (level anchor)
  - Learned output gate                (learn WHEN to correct)
  - Output magnitude regularization    (direct penalty on ŷ_bias)
"""

import math
import sqlite3
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# DEPICT MODEL COMPONENTS (Pattern Network — unchanged)
# ============================================================================

class FeatureSpecificKernel(nn.Module):
    """1D Conv block with interpretable kernel initialization."""
    def __init__(self, kernel_type, kernel_size, in_channels=1, out_channels=16,
                 jitter=0.1, normalize=True, bias=False, activation_fn=None,
                 dilation=1, causal=False):
        super().__init__()
        assert kernel_size >= 3
        self.kernel_type = kernel_type
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.causal = causal
        self.jitter = jitter
        self.normalize = normalize

        pad = (kernel_size - 1) * dilation if causal else (kernel_size // 2) * dilation
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size,
                              padding=pad, dilation=dilation, bias=bias)
        self._initialize_kernels(out_channels)
        self.register_buffer('initial_weights', self.conv.weight.detach().clone())
        self.bn = nn.BatchNorm1d(out_channels)
        self.activation = activation_fn if activation_fn is not None else nn.LeakyReLU(0.1)

    def _initialize_kernels(self, out_channels):
        with torch.no_grad():
            for i in range(out_channels):
                base = self._create_kernel_pattern(self.kernel_type, self.kernel_size, i)
                w = base * (1 + self.jitter * torch.randn_like(base)) if self.jitter > 0 else base.clone()
                if self.normalize:
                    w = w - w.mean()
                if w.abs().sum() > 0:
                    w = w / w.abs().sum()
                self.conv.weight[i, 0, :] = w

    def _create_kernel_pattern(self, kernel_type, kernel_size, channel_idx=0):
        if kernel_type == 'gaussian':
            x = torch.linspace(-3, 3, kernel_size)
            sigma = 0.5 + 1.5 * (channel_idx % 8) / 7
            return torch.exp(-x**2 / (2 * sigma**2))
        elif kernel_type == 'derivative':
            x = torch.linspace(-2, 2, kernel_size)
            sigma = 0.5 + 1.0 * (channel_idx % 8) / 7
            return -x * torch.exp(-x**2 / (2 * sigma**2))
        elif kernel_type == 'periodic':
            x = torch.linspace(0, 4*math.pi, kernel_size)
            freq = 0.5 + 2.0 * (channel_idx % 8) / 7
            phase = math.pi * (channel_idx % 8) / 7
            return torch.sin(freq * x + phase)
        elif kernel_type == 'spike':
            base = torch.zeros(kernel_size)
            c = kernel_size // 2
            w = max(1, (channel_idx % 8) // 2)
            for j in range(-w, w + 1):
                if 0 <= c + j < kernel_size:
                    base[c + j] = 1.0 / (2 * w + 1)
            for j in range(-w-2, w+3):
                if 0 <= c + j < kernel_size and abs(j) > w:
                    base[c + j] = -0.2
            return base
        elif kernel_type == 'highpass':
            base = torch.ones(kernel_size) / kernel_size
            base[kernel_size // 2] = -(kernel_size - 1) / kernel_size
            return base
        elif kernel_type == 'laplacian':
            if kernel_size == 3:
                return torch.tensor([1., -2., 1.])
            base = torch.zeros(kernel_size)
            c = kernel_size // 2
            base[c] = -2.0
            if c > 0: base[c-1] = 1.0
            if c < kernel_size - 1: base[c+1] = 1.0
            return base
        elif kernel_type == 'lowpass':
            return torch.ones(kernel_size) / kernel_size
        elif kernel_type == 'mexican_hat':
            x = torch.linspace(-2, 2, kernel_size)
            sigma = 0.3 + 1.0 * (channel_idx % 8) / 7
            return (1 - x**2 / sigma**2) * torch.exp(-x**2 / (2 * sigma**2))
        elif kernel_type == 'gabor':
            x = torch.linspace(-2, 2, kernel_size)
            freq = 1.0 + 3.0 * (channel_idx % 8) / 7
            sigma = 0.3 + 0.7 * (channel_idx % 8) / 7
            return torch.exp(-x**2 / (2 * sigma**2)) * torch.cos(2 * math.pi * freq * x)
        elif kernel_type == 'triangular':
            c = kernel_size // 2
            base = torch.zeros(kernel_size)
            for j in range(kernel_size):
                base[j] = 1.0 - abs(j - c) / (c + 1)
            return base
        elif kernel_type == 'random':
            return torch.randn(kernel_size)
        else:
            print(f"    ⚠️ Unknown kernel type '{kernel_type}', using Gaussian")
            x = torch.linspace(-2, 2, kernel_size)
            return torch.exp(-x**2)

    def forward(self, x):
        y = self.conv(x)
        if self.causal:
            right = (self.kernel_size - 1) * self.dilation
            if right > 0:
                y = y[:, :, :-right]
        return self.activation(self.bn(y))

    def get_kernel_weights(self):
        return self.conv.weight.detach().cpu().numpy()


class TemporalAttention(nn.Module):
    """Scaled dot-product attention over time with residual, dropout & layer-norm."""
    def __init__(self, hidden_dim, seq_len, attn_drop=0.1, resid_drop=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.seq_len = seq_len
        self.query = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.key   = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.value = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.output_proj   = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.attn_dropout  = nn.Dropout(attn_drop)
        self.resid_dropout = nn.Dropout(resid_drop)
        self.layer_norm    = nn.LayerNorm(hidden_dim)

    def forward(self, x, mask=None):
        x_t = x.transpose(1, 2)
        Q, K, V = self.query(x_t), self.key(x_t), self.value(x_t)
        scale = math.sqrt(self.hidden_dim)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / scale
        if mask is not None:
            scores = scores.masked_fill(~mask.unsqueeze(1), float('-inf'))
        attn_w = self.attn_dropout(torch.softmax(scores, dim=-1))
        proj   = self.output_proj(torch.matmul(attn_w, V))
        normed = self.layer_norm(x_t + self.resid_dropout(proj))
        return normed.transpose(1, 2), attn_w


class ExplainableFeatureTCN(nn.Module):
    """Per-feature encoder: stack of (FeatureKernel → Attention) blocks."""
    def __init__(self, kernel_type, kernel_sizes, hidden_channels=16, num_layers=3,
                 seq_len=48, use_dilation=True, dilation_mode='exponential',
                 use_causal=True, use_residual=True, dropout=0.1):
        super().__init__()
        self.seq_len = seq_len
        self.use_residual = use_residual
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.dilation_mode = dilation_mode
        self.layers = nn.ModuleList()
        self.attn   = nn.ModuleList()
        self.residual_projections = nn.ModuleList()
        in_ch = 1

        for i in range(num_layers):
            k = kernel_sizes[i] if i < len(kernel_sizes) else kernel_sizes[-1]
            if use_dilation:
                if dilation_mode == "exponential": d = 2 ** i
                elif dilation_mode == "linear":    d = i + 1
                elif dilation_mode == "fibonacci":
                    fib = [1, 1, 2, 3, 5, 8, 13, 21]
                    d = fib[min(i, len(fib) - 1)]
                else: d = 2 ** i
            else:
                d = 1

            self.layers.append(FeatureSpecificKernel(
                kernel_type=kernel_type, kernel_size=k, in_channels=in_ch,
                out_channels=hidden_channels, dilation=d, causal=use_causal))
            self.attn.append(TemporalAttention(hidden_channels, seq_len))
            self.residual_projections.append(
                nn.Conv1d(in_ch, hidden_channels, kernel_size=1, bias=False)
                if in_ch != hidden_channels else nn.Identity())
            in_ch = hidden_channels

        self.final_conv = nn.Conv1d(hidden_channels, 1, kernel_size=1)

    def forward(self, x, return_intermediates=False):
        intermediates, att_maps = [], []
        for conv_blk, attn_blk, res_proj in zip(self.layers, self.attn, self.residual_projections):
            res = x if self.use_residual else None
            x = conv_blk(x)
            x, w = attn_blk(x)
            if self.use_residual and res is not None:
                rp = res_proj(res)
                if rp.shape[2] != x.shape[2]:
                    rp = F.pad(rp, (0, x.shape[2] - rp.shape[2])) if rp.shape[2] < x.shape[2] \
                         else rp[:, :, :x.shape[2]]
                x = self.dropout(x + rp)
            else:
                x = self.dropout(x)
            if return_intermediates:
                intermediates.append(x.clone())
                att_maps.append(w)
        out = self.final_conv(x)
        if return_intermediates:
            return out, intermediates, att_maps
        return out

    def get_kernels(self):
        return [blk.get_kernel_weights() for blk in self.layers]


class FeatureAttentionFusion(nn.Module):
    """Feature attention fusion."""
    def __init__(self, input_length, num_features, hidden_dim=32, dropout=0.2):
        super().__init__()
        self.num_features = num_features
        self.input_length = input_length
        self.importance_mlps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_length, hidden_dim), nn.LayerNorm(hidden_dim),
                nn.ReLU(), nn.Dropout(dropout * 0.5), nn.Linear(hidden_dim, 1))
            for _ in range(num_features)])

    def forward(self, feature_encodings, temperature=1.0):
        logits = torch.cat([mlp(sf) for sf, mlp in zip(feature_encodings, self.importance_mlps)], dim=1)
        alpha  = F.softmax(logits / max(temperature, 1e-6), dim=1)
        S_stacked    = torch.stack(feature_encodings, dim=1)
        contributions = alpha.unsqueeze(-1) * S_stacked
        return alpha, contributions


class AggregationMLP(nn.Module):
    """Aggregation MLP."""
    def __init__(self, num_features, input_length, output_length, hidden_sizes=(128, 64), dropout=0.2):
        super().__init__()
        layers, prev_dim = [], num_features * input_length
        for h in hidden_sizes:
            layers.extend([nn.Linear(prev_dim, h), nn.LayerNorm(h), nn.ReLU(), nn.Dropout(dropout)])
            prev_dim = h
        self.hidden_layers = nn.Sequential(*layers)
        self.output_layer  = nn.Linear(prev_dim, output_length)

    def forward(self, contributions):
        B = contributions.shape[0]
        return self.output_layer(self.hidden_layers(contributions.reshape(B, -1)))


# ============================================================================
# IMPROVED ADAPTIVE BIAS NETWORK
# ============================================================================

class AdaptiveBiasNetwork(nn.Module):
    """
    Improved Adaptive Bias Network.

    Improvements over base version
    --------------------------------
    1. Statistical feature augmentation
       Pre-computes per-feature mean, per-feature std, linear slope of the
       target feature, and its last observed value.  These are concatenated
       with the raw flattened window so the MLP does not have to rediscover
       level/trend signals from scratch.

    2. Target-feature skip connection
       A direct learnable linear projection from the scalar recent-mean of
       the target (energy) feature to the H-step output.  Provides a level
       anchor and accelerates convergence.

    3. Learned output gate  ← most important for fixing the observed
       performance degradation where Bias configs were WORSE than NoBias.
       A lightweight branch produces g ∈ (0,1).  The MLP output is multiplied
       by g before adding the skip, so the network learns WHEN to apply a
       correction rather than always adding one.

    4. Output magnitude regularization
       Penalises the L2 norm of the actual bias predictions (not just the
       weights) to keep corrections small on well-modeled periods.

    All improvements default to ON.  Flags allow independent ablation.
    """

    def __init__(
        self,
        num_features: int,
        input_length: int,
        output_length: int,
        bias_window_size: int = 12,
        hidden_dim: int = 32,
        dropout: float = 0.3,
        use_stat_features: bool = True,
        use_skip_connection: bool = True,
        use_output_gate: bool = True,
        bias_output_penalty_weight: float = 0.01,
        target_feature_idx: int = 0,
    ):
        super().__init__()
        self.num_features   = int(num_features)
        self.input_length   = int(input_length)
        self.output_length  = int(output_length)
        self.bias_window_size = min(int(bias_window_size), self.input_length)
        self.use_stat_features   = use_stat_features
        self.use_skip_connection = use_skip_connection
        self.use_output_gate     = use_output_gate
        self.bias_output_penalty_weight = float(bias_output_penalty_weight)
        self.target_feature_idx  = int(target_feature_idx)

        raw_dim  = self.bias_window_size * self.num_features
        stat_dim = (2 * self.num_features + 2) if use_stat_features else 0
        self.aug_input_dim = raw_dim + stat_dim

        # Main MLP — matches manuscript structure
        self.bias_net = nn.Sequential(
            nn.Linear(self.aug_input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden_dim, self.output_length)
        )

        # Improvement 2: skip projection — initialized near-zero
        if self.use_skip_connection:
            self.skip_proj = nn.Linear(1, self.output_length, bias=True)
            nn.init.normal_(self.skip_proj.weight, mean=0.0, std=0.01)
            nn.init.zeros_(self.skip_proj.bias)

        # Improvement 3: learned gate
        if self.use_output_gate:
            gate_hidden = max(8, hidden_dim // 4)
            self.gate_net = nn.Sequential(
                nn.Linear(self.aug_input_dim, gate_hidden),
                nn.ReLU(),
                nn.Linear(gate_hidden, 1),
                nn.Sigmoid()
            )
            nn.init.zeros_(self.gate_net[-2].bias)  # start gate ≈ 0.5

        self.register_buffer('running_bias_magnitude', torch.zeros(1))
        self.register_buffer('update_count', torch.zeros(1))
        # Improvement 4: stores last output for penalty computation
        self._last_output: torch.Tensor = None

    # ------------------------------------------------------------------
    # Improvement 1: build augmented input
    # ------------------------------------------------------------------
    def _build_augmented_input(self, x: torch.Tensor) -> torch.Tensor:
        B = x.size(0)
        recent = x[:, -self.bias_window_size:, :]          # (B, L_b, F)
        raw_flat = recent.reshape(B, -1)                    # (B, F*L_b)

        if not self.use_stat_features:
            return raw_flat

        feat_mean = recent.mean(dim=1)                      # (B, F)
        feat_std  = recent.std(dim=1).clamp_min(1e-6)       # (B, F)

        # Linear slope of target feature via closed-form least squares
        L = self.bias_window_size
        target_s = recent[:, :, self.target_feature_idx]    # (B, L)
        t = torch.arange(L, device=x.device, dtype=x.dtype)
        t_mean = t.mean()
        y_mean = target_s.mean(dim=1, keepdim=True)
        num = ((t - t_mean) * (target_s - y_mean)).sum(dim=1, keepdim=True)
        den = ((t - t_mean) ** 2).sum().clamp_min(1e-8)
        slope = num / den                                    # (B, 1)

        last_val = target_s[:, -1:]                         # (B, 1)

        return torch.cat([raw_flat, feat_mean, feat_std, slope, last_val], dim=1)

    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r_aug = self._build_augmented_input(x)   # (B, aug_input_dim)

        mlp_out = self.bias_net(r_aug)            # (B, H)

        # Improvement 3: gate (learns when to correct)
        if self.use_output_gate:
            gate    = self.gate_net(r_aug)        # (B, 1)
            mlp_out = gate * mlp_out

        # Improvement 2: level-anchor skip
        if self.use_skip_connection:
            target_mean = x[:, -self.bias_window_size:, self.target_feature_idx] \
                           .mean(dim=1, keepdim=True)       # (B, 1)
            bias_pred = mlp_out + self.skip_proj(target_mean)
        else:
            bias_pred = mlp_out

        # Improvement 4: store for output penalty
        self._last_output = bias_pred

        if self.training:
            with torch.no_grad():
                mom = 0.01
                self.running_bias_magnitude.mul_(1 - mom).add_(
                    mom * bias_pred.abs().mean())
                self.update_count += 1

        return bias_pred

    def output_penalty(self) -> torch.Tensor:
        """
        Improvement 4: direct L2 penalty on predicted bias magnitude.
        Called from DEPICTModel.compute_bias_penalty().
        """
        if self._last_output is None:
            return torch.tensor(0.0)
        return self.bias_output_penalty_weight * (self._last_output ** 2).mean()

    def get_stats(self) -> dict:
        return {
            'bias_magnitude': self.running_bias_magnitude.item(),
            'updates': int(self.update_count.item()),
        }


# ============================================================================
# DEPICT MODEL
# ============================================================================

class DEPICTModel(nn.Module):
    """DEPICT Model with improved AdaptiveBiasNetwork."""

    def __init__(self, num_features, input_length, output_length,
                 kernel_types=None, kernel_sizes=None, hidden_channels=16,
                 num_layers=3, dropout=0.2, feat_attn_hidden=32,
                 aggregation_hidden=(128, 64), attention_temperature=1.0,
                 use_adaptive_bias=True, bias_window_size=12,
                 bias_hidden_dim=32, bias_dropout=0.3, bias_penalty_weight=0.01,
                 use_random_kernels=False, l1_lambda=0.001, l2_lambda=0.001,
                 dilation_mode="exponential", return_3d_output=True,
                 # --- new kwargs for improved bias network ---
                 use_bias_stat_features: bool = True,
                 use_bias_skip: bool = True,
                 use_bias_gate: bool = True,
                 bias_output_penalty_weight: float = 0.01):
        super().__init__()

        self.num_features       = num_features
        self.input_length       = input_length
        self.output_length      = output_length
        self.hidden_channels    = hidden_channels
        self.num_layers         = num_layers
        self.dropout_rate       = dropout
        self.attention_temperature = attention_temperature
        self.use_adaptive_bias  = use_adaptive_bias
        self.use_random_kernels = use_random_kernels
        self.l1_lambda          = l1_lambda
        self.l2_lambda          = l2_lambda
        self.dilation_mode      = dilation_mode
        self.return_3d_output   = return_3d_output
        self.bias_penalty_weight = bias_penalty_weight

        if use_random_kernels:
            kernel_types = ['random'] * num_features
        elif kernel_types is None:
            default_types = ["gaussian", "derivative", "periodic", "spike",
                             "mexican_hat", "highpass", "laplacian", "gabor",
                             "triangular", "lowpass"]
            kernel_types = [default_types[i % len(default_types)] for i in range(num_features)]
        self.kernel_types = kernel_types

        if kernel_sizes is None:
            kernel_sizes = [max(3, 15 - 2 * i) for i in range(num_layers)]
            kernel_sizes = [k if k % 2 == 1 else k + 1 for k in kernel_sizes]
        self.kernel_sizes = kernel_sizes

        self.feature_encoders = nn.ModuleList([
            ExplainableFeatureTCN(
                kernel_type=kernel_types[i], kernel_sizes=self.kernel_sizes,
                hidden_channels=hidden_channels, num_layers=num_layers,
                seq_len=input_length, dropout=dropout, dilation_mode=dilation_mode)
            for i in range(num_features)
        ])

        self.feature_attention = FeatureAttentionFusion(
            input_length, num_features, hidden_dim=feat_attn_hidden, dropout=dropout)

        self.aggregation_mlp = AggregationMLP(
            num_features=num_features, input_length=input_length,
            output_length=output_length, hidden_sizes=aggregation_hidden, dropout=dropout)

        if use_adaptive_bias:
            self.bias_network = AdaptiveBiasNetwork(
                num_features=num_features,
                input_length=input_length,
                output_length=output_length,
                bias_window_size=bias_window_size,
                hidden_dim=bias_hidden_dim,
                dropout=bias_dropout,
                use_stat_features=use_bias_stat_features,
                use_skip_connection=use_bias_skip,
                use_output_gate=use_bias_gate,
                bias_output_penalty_weight=bias_output_penalty_weight,
                target_feature_idx=0,
            )
        else:
            self.bias_network = None

        self._l1_params = []
        self._l2_params = []
        self._cache_reg_params()

    def _cache_reg_params(self):
        self._l1_params, self._l2_params = [], []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if "feature_attention" in name and "weight" in name:
                self._l1_params.append(param)
            if "aggregation_mlp" in name and "weight" in name and param.dim() > 1:
                self._l2_params.append(param)

    def forward(self, x, return_explanations=False):
        feat_outs, all_inter, all_attn_maps = [], [], []
        for i, encoder in enumerate(self.feature_encoders):
            fi = x[:, :, i].unsqueeze(1)
            if return_explanations:
                out, inter, attn = encoder(fi, return_intermediates=True)
                all_inter.append(inter)
                all_attn_maps.append(attn)
            else:
                out = encoder(fi)
            feat_outs.append(out.squeeze(1))

        features_stacked = torch.stack(feat_outs, dim=1)
        alpha, contributions = self.feature_attention(
            [features_stacked[:, i, :] for i in range(self.num_features)],
            temperature=self.attention_temperature)
        pattern_pred = self.aggregation_mlp(contributions)

        if self.use_adaptive_bias and self.bias_network is not None:
            bias_pred  = self.bias_network(x)
            final_pred = pattern_pred + bias_pred
        else:
            bias_pred  = torch.zeros_like(pattern_pred)
            final_pred = pattern_pred

        output = final_pred.unsqueeze(-1) if self.return_3d_output else final_pred

        if not return_explanations:
            return output

        explanations = {
            'feature_outputs':        features_stacked,
            'feature_importance':     alpha.detach(),
            'temporal_contributions': contributions.detach(),
            'attention_maps':         all_attn_maps,
            'pattern_prediction':     pattern_pred.unsqueeze(-1) if self.return_3d_output else pattern_pred,
            'bias_prediction':        bias_pred.detach(),
            'intermediates':          all_inter,
        }
        return output, explanations

    def compute_regularization_loss(self):
        reg = 0.0
        if self._l1_params:
            reg += self.l1_lambda * sum(p.abs().mean() for p in self._l1_params)
        if self._l2_params:
            reg += self.l2_lambda * sum((p ** 2).mean() for p in self._l2_params)
        return reg

    def compute_bias_penalty(self):
        """
        Combined penalty:
          1. Weight penalty on bias_net parameters (existing, indirect)
          2. Output magnitude penalty on ŷ_bias   (new Improvement 4, direct)
        """
        if self.bias_network is None:
            return 0.0
        # Weight penalty (existing)
        weight_penalty = 0.0
        for param in self.bias_network.bias_net.parameters():
            if param.dim() > 1:
                weight_penalty += (param ** 2).mean()
        weight_term = self.bias_penalty_weight * weight_penalty
        # Output magnitude penalty (Improvement 4)
        output_term = self.bias_network.output_penalty()
        return weight_term + output_term

    def get_feature_attributions(self, x, horizon_idx=0, return_temporal=False):
        was_training = self.training
        self.eval()
        x_input = x.clone().detach().requires_grad_(True)
        pred = self.forward(x_input)
        pred2 = pred.squeeze(-1) if pred.dim() == 3 else pred
        target = pred2.mean(dim=1).sum() if horizon_idx == "average" \
                 else pred2[:, int(horizon_idx)].sum()
        grads = torch.autograd.grad(target, x_input, create_graph=False)[0]
        temporal_attr  = (x_input * grads).abs()
        aggregated_attr = temporal_attr.sum(dim=1)
        aggregated_attr = aggregated_attr / aggregated_attr.sum(dim=1, keepdim=True).clamp_min(1e-8)
        if was_training:
            self.train()
        if return_temporal:
            temporal_norm = temporal_attr / temporal_attr.sum(dim=(1,2), keepdim=True).clamp_min(1e-8)
            return aggregated_attr.detach(), temporal_norm.detach()
        return aggregated_attr.detach()

    def get_local_explanations(self, x, sample_idx=0):
        self.eval()
        with torch.no_grad():
            samp = x[sample_idx:sample_idx+1]
            preds, expl = self.forward(samp, return_explanations=True)
            result = {
                'prediction':             preds[0].cpu().numpy(),
                'feature_contributions':  expl['feature_outputs'][0].cpu().numpy(),
                'feature_importance':     expl['feature_importance'][0].cpu().numpy(),
                'temporal_attention':     [
                    [l[0].cpu().numpy() for l in feat]
                    for feat in expl['attention_maps']] if expl['attention_maps'] else None,
                'pattern_prediction':     expl['pattern_prediction'][0].cpu().numpy(),
            }
            if 'bias_prediction' in expl:
                result['bias_prediction'] = expl['bias_prediction'][0].cpu().numpy()
            return result

    def get_all_kernels(self):
        return {f'feature_{i}': enc.get_kernels() for i, enc in enumerate(self.feature_encoders)}

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ============================================================================
# MODEL LOADER
# ============================================================================

class DEPICTModelLoader:
    def __init__(self, prediction_db_path):
        self.prediction_db_path = prediction_db_path

    def get_available_models(self, primary_use):
        try:
            conn = sqlite3.connect(self.prediction_db_path)
            c = conn.cursor()
            c.execute(
                "SELECT config_name, model_path, r2, smape FROM prediction_performance "
                "WHERE primary_use = ?", (primary_use,))
            results = c.fetchall()
            conn.close()
            return results
        except sqlite3.OperationalError as e:
            if "no such table" in str(e):
                print(f"      ⚠️ No DEPICT models found for {primary_use}")
                return []
            raise

    def load_model(self, model_path, config_name, device="cpu"):
        if not Path(model_path).exists():
            print(f"      ❌ Model file not found: {model_path}")
            return None
        try:
            checkpoint = torch.load(model_path, map_location=device, weights_only=False)
            n_features   = checkpoint["n_features"]
            seq_length   = checkpoint["seq_length"]
            pred_horizon = checkpoint["pred_horizon"]

            use_network_bias   = checkpoint.get("use_network_bias", True)
            use_random_kernels = checkpoint.get("use_random_kernels", False)
            hp         = checkpoint.get("hyperparameters", {})
            state_dict = checkpoint["state_dict"]

            if "hidden_channels" not in hp:
                key = "feature_encoders.0.layers.0.conv.weight"
                hp["hidden_channels"] = state_dict[key].shape[0] if key in state_dict else 16

            num_layers   = hp.get("num_layers", 3)
            kernel_sizes = [hp.get(f"kernel_size_L{i}", 7) for i in range(num_layers)]
            agg_depth    = hp.get("agg_depth", 2)
            agg_hidden   = tuple(hp.get(f"agg_hidden_{i}", 128) for i in range(agg_depth))

            ckpt_kernel_types = checkpoint.get("kernel_types", None)
            kernel_types = ckpt_kernel_types if (ckpt_kernel_types and len(ckpt_kernel_types) == n_features) \
                           else [hp.get(f"kernel_type_feat_{i}", "gaussian") for i in range(n_features)]

            use_adaptive_bias = hp.get(
                "use_adaptive_bias",
                checkpoint.get("use_adaptive_bias", use_network_bias))

            bias_dropout = hp.get("bias_dropout", hp.get("dropout", 0.3))

            model = DEPICTModel(
                num_features=n_features,
                input_length=seq_length,
                output_length=pred_horizon,
                kernel_types=kernel_types,
                kernel_sizes=kernel_sizes,
                hidden_channels=hp.get("hidden_channels", 16),
                num_layers=num_layers,
                dropout=hp.get("dropout", 0.2),
                feat_attn_hidden=hp.get("feat_attn_hidden", 32),
                aggregation_hidden=agg_hidden,
                attention_temperature=hp.get("attention_temperature", 1.0),
                use_adaptive_bias=use_adaptive_bias,
                bias_window_size=hp.get("bias_window_size", 12),
                bias_hidden_dim=hp.get("bias_hidden_dim", 32),
                bias_dropout=bias_dropout,
                bias_penalty_weight=hp.get("bias_penalty_weight", 0.01),
                use_random_kernels=use_random_kernels,
                l1_lambda=hp.get("l1_lambda", 0.001),
                l2_lambda=hp.get("l2_lambda", 0.001),
                dilation_mode=hp.get("dilation_mode", "exponential"),
                return_3d_output=hp.get("return_3d_output", True),
                # improved bias kwargs — graceful fallback for old checkpoints
                use_bias_stat_features=hp.get("use_bias_stat_features", True),
                use_bias_skip=hp.get("use_bias_skip", True),
                use_bias_gate=hp.get("use_bias_gate", True),
                bias_output_penalty_weight=hp.get("bias_output_penalty_weight", 0.01),
            )

            if isinstance(device, str):
                device = torch.device(device)

            # Filter out state_dict keys that are shape-incompatible with the
            # current model (e.g. bias_network saved with an older architecture).
            # Those layers will remain at their random-init values.
            current_sd = model.state_dict()
            filtered   = {k: v for k, v in state_dict.items()
                          if k in current_sd and v.shape == current_sd[k].shape}
            skipped    = [k for k in state_dict if k not in filtered]
            if skipped:
                print(f"      ⚠️  Skipped {len(skipped)} mismatched key(s): "
                      f"{skipped[:3]}{'…' if len(skipped) > 3 else ''}")
            model.load_state_dict(filtered, strict=False)
            model.to(device)
            model.eval()
            print(f"      ✅ Loaded {config_name} ({model.count_parameters():,} params)")
            return model

        except Exception as e:
            print(f"      ❌ Error loading {config_name}: {e}")
            import traceback
            traceback.print_exc()
            return None