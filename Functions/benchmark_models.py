"""
Name of this file: benchmark_models.py
Benchmark Time Series Models and Model Loader
====================================================
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
import sqlite3
import math


# ============================================================================
# LSTM MODEL
# ============================================================================
class LSTMModel(nn.Module):
    def __init__(self, n_features, seq_length, prediction_horizon, n_layers, lstm_units, dropout):
        super(LSTMModel, self).__init__()
        self.lstm_units = lstm_units
        self.n_layers = n_layers
        
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=lstm_units,
            num_layers=n_layers,
            dropout=dropout if n_layers > 1 else 0,
            batch_first=True
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(lstm_units, prediction_horizon)
    
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        last_hidden = lstm_out[:, -1, :]
        out = self.dropout(last_hidden)
        out = self.fc(out)
        return out


# ============================================================================
# GRU MODEL
# ============================================================================
class GRUModel(nn.Module):
    def __init__(self, n_features, seq_length, prediction_horizon, n_layers, gru_units, dropout):
        super(GRUModel, self).__init__()
        self.gru = nn.GRU(
            input_size=n_features,
            hidden_size=gru_units,
            num_layers=n_layers,
            dropout=dropout if n_layers > 1 else 0,
            batch_first=True
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(gru_units, prediction_horizon)
    
    def forward(self, x):
        gru_out, _ = self.gru(x)
        last_hidden = gru_out[:, -1, :]
        out = self.dropout(last_hidden)
        out = self.fc(out)
        return out


# ============================================================================
# TCN (Temporal Convolutional Network)
# ============================================================================
class TemporalBlock(nn.Module):
    def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation, padding, dropout=0.2):
        super(TemporalBlock, self).__init__()

        # Store for causal left-padding
        self.padding = padding

        self.conv1 = nn.Conv1d(
            n_inputs, n_outputs, kernel_size,
            stride=stride, padding=0, dilation=dilation
        )
        self.bn1 = nn.BatchNorm1d(n_outputs)
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(
            n_outputs, n_outputs, kernel_size,
            stride=stride, padding=0, dilation=dilation
        )
        self.bn2 = nn.BatchNorm1d(n_outputs)
        self.dropout2 = nn.Dropout(dropout)

        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.relu = nn.ReLU()

    def _causal_pad(self, x):
        # Left pad only: (pad_left, pad_right) for last dim
        if self.padding > 0:
            return F.pad(x, (self.padding, 0))
        return x

    def forward(self, x):
        # x: (B, C, L)

        out = self._causal_pad(x)
        out = self.conv1(out)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.dropout1(out)

        out = self._causal_pad(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.dropout2(out)

        res = x if self.downsample is None else self.downsample(x)

        # Lengths now match by construction
        return self.relu(out + res)

class TCNModel(nn.Module):
    def __init__(self, n_features, seq_length, prediction_horizon, n_filters, kernel_size, n_layers, dropout):
        super(TCNModel, self).__init__()
        layers = []
        num_levels = n_layers

        for i in range(num_levels):
            dilation_size = 2 ** i
            in_channels = n_features if i == 0 else n_filters
            out_channels = n_filters

            # For causal conv, left padding size is (kernel_size - 1) * dilation
            padding = (kernel_size - 1) * dilation_size

            layers.append(
                TemporalBlock(
                    in_channels, out_channels, kernel_size,
                    stride=1, dilation=dilation_size,
                    padding=padding, dropout=dropout
                )
            )

        self.network = nn.Sequential(*layers)
        self.fc1 = nn.Linear(n_filters, 64)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(64, prediction_horizon)

    def forward(self, x):
        # x: (B, L, C_in)
        x = x.transpose(1, 2)          # (B, C_in, L)
        x = self.network(x)            # (B, n_filters, L)

        # Global average pooling over time
        x = torch.mean(x, dim=2)       # (B, n_filters)

        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)                # (B, prediction_horizon)
        return x


# ============================================================================
# TST (Time Series Transformer)
# ============================================================================
# Reference: "Time Series Transformer" (Zerveas et al., 2021)
class TSTModel(nn.Module):
    def __init__(self, n_features, seq_length, prediction_horizon, d_model, n_heads, n_layers, dropout):
        super(TSTModel, self).__init__()

        if d_model % n_heads != 0:
            d_model = (d_model // n_heads) * n_heads
            if d_model == 0:
                d_model = n_heads * 4

        self.d_model = d_model
        self.seq_length = seq_length

        self.input_embedding = nn.Linear(n_features, d_model)
        self.positional_encoding = nn.Parameter(torch.randn(1, seq_length, d_model))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(d_model, d_model // 2)
        self.fc2 = nn.Linear(d_model // 2, prediction_horizon)

    def forward(self, x):
        # x: (B, L, n_features)
        B, L, _ = x.shape

        x = self.input_embedding(x) * math.sqrt(self.d_model)  # (B, L, d_model)

        # Positional encoding robust to length mismatch
        if L == self.seq_length:
            pe = self.positional_encoding
        elif L < self.seq_length:
            pe = self.positional_encoding[:, :L, :]
        else:
            extra = L - self.seq_length
            last = self.positional_encoding[:, -1:, :].expand(1, extra, self.d_model)
            pe = torch.cat([self.positional_encoding, last], dim=1)

        x = x + pe
        x = self.transformer_encoder(x)  # (B, L, d_model)

        # Temporal mean pooling (common for downstream regression/classification)
        x = x.mean(dim=1)  # (B, d_model)

        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)  # (B, prediction_horizon)
        return x


# ============================================================================
# TFT (Temporal Fusion Transformer) - WITH EXPLAINABILITY SUPPORT
# ============================================================================
class GLU(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.fc = nn.Linear(dim, dim * 2)

    def forward(self, x):
        a, b = self.fc(x).chunk(2, dim=-1)
        return a * torch.sigmoid(b)


class GateAddNorm(nn.Module):
    def __init__(self, dim: int, dropout: float):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.glu = GLU(dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, residual):
        y = self.dropout(x)
        y = self.glu(y)
        return self.norm(y + residual)


class GRN(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, dropout: float, context_dim: int | None = None):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.context_fc = nn.Linear(context_dim, hidden_dim, bias=False) if context_dim is not None else None
        self.elu = nn.ELU()
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        self.gate_add_norm = GateAddNorm(output_dim, dropout)
        self.skip = nn.Linear(input_dim, output_dim) if input_dim != output_dim else None

    def forward(self, x, context=None):
        residual = self.skip(x) if self.skip is not None else x

        y = self.fc1(x)
        if context is not None and self.context_fc is not None:
            y = y + self.context_fc(context)

        y = self.elu(y)
        y = self.fc2(y)
        return self.gate_add_norm(y, residual)


class VariableSelectionNetwork(nn.Module):
    """
    Input:
      time varying: (B, T, V, D)
      static:       (B, V, D)
    Output:
      selected: (B, T, D) or (B, D)
      weights:  (B, T, V, 1) or (B, V, 1)
    """
    def __init__(self, num_vars: int, emb_dim: int, hidden_dim: int, dropout: float, context_dim: int | None = None):
        super().__init__()
        self.num_vars = num_vars
        self.emb_dim = emb_dim

        self.var_grns = nn.ModuleList([
            GRN(emb_dim, hidden_dim, emb_dim, dropout, context_dim=context_dim)
            for _ in range(num_vars)
        ])

        self.weight_grn = GRN(num_vars * emb_dim, hidden_dim, num_vars, dropout, context_dim=context_dim)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, context=None):
        is_static = (x.dim() == 3)  # (B, V, D)
        if is_static:
            B, V, D = x.shape
            T = 1
            x_t = x.unsqueeze(1)  # (B, 1, V, D)
        else:
            B, T, V, D = x.shape
            x_t = x

        var_outs = []
        for i, grn in enumerate(self.var_grns):
            xi = x_t[:, :, i, :]            # (B, T, D)
            yi = grn(xi, context=context)   # (B, T, D)
            var_outs.append(yi)

        var_stack = torch.stack(var_outs, dim=2)          # (B, T, V, D)
        flat = var_stack.reshape(B, T, V * D)             # (B, T, V*D)
        w = self.weight_grn(flat, context=context)        # (B, T, V)
        w = self.softmax(w).unsqueeze(-1)                 # (B, T, V, 1)
        selected = (var_stack * w).sum(dim=2)             # (B, T, D)

        if is_static:
            selected = selected.squeeze(1)                # (B, D)
            w = w.squeeze(1)                              # (B, V, 1)

        return selected, w


class InterpretableMultiHeadAttention(nn.Module):
    """
    TFT-style interpretable attention:
    - Separate Q,K per head
    - Shared V across heads
    - Returns per-head attention weights for explainability
    Input:
      x: (B, T, D)
    Output:
      y: (B, T, D)
      attn: (B, H, T, T)
    """
    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads.")

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)

        # Key TFT point, shared value projection
        self.v_proj = nn.Linear(d_model, self.d_head)

        # Project concatenated head outputs back to d_model
        self.out_proj = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, causal: bool = True):
        B, T, D = x.shape

        q = self.q_proj(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)  # (B,H,T,E)
        k = self.k_proj(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)  # (B,H,T,E)

        # Shared V: (B,T,E)
        v = self.v_proj(x)

        # Scores: (B,H,T,T)
        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.d_head ** 0.5)

        if causal:
            mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(mask.unsqueeze(0).unsqueeze(0), float("-inf"))

        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        # Apply attention to shared V
        # v: (B,T,E) -> (B,1,T,E) -> broadcast across heads
        v_b = v.unsqueeze(1)  # (B,1,T,E)
        head_out = torch.matmul(attn, v_b)  # (B,H,T,E)

        # Merge heads
        y = head_out.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.d_head)  # (B,T,D)
        y = self.out_proj(y)
        return y, attn


class TFTModel(nn.Module):
    """
    Compatibility goal:
      - model(x) works like your previous class.
      - x: (B, seq_len, n_features)
      - returns: (B, prediction_horizon)

    Optional:
      - x_future_known: (B, H, n_future_known_features)
      - x_static: (B, n_static_features)
    """
    def __init__(
        self,
        n_features,
        seq_length,
        prediction_horizon,
        d_model,
        n_heads,
        n_layers,
        dropout,
        n_future_known_features: int = 0,
        n_static_features: int = 0,
        hidden_dim: int | None = None,
    ):
        super().__init__()

        if d_model % n_heads != 0:
            d_model = max(n_heads * 4, (d_model // n_heads) * n_heads)

        self.n_features = n_features
        self.seq_length = seq_length
        self.prediction_horizon = prediction_horizon
        self.d_model = d_model
        self.hidden_dim = hidden_dim or d_model

        self.n_future = n_future_known_features
        self.n_static = n_static_features

        # Per variable embeddings
        self.past_var_emb = nn.ModuleList([nn.Linear(1, d_model) for _ in range(n_features)])
        self.future_var_emb = nn.ModuleList([nn.Linear(1, d_model) for _ in range(n_future_known_features)]) if n_future_known_features > 0 else None
        self.static_var_emb = nn.ModuleList([nn.Linear(1, d_model) for _ in range(n_static_features)]) if n_static_features > 0 else None

        # Static variable selection and contexts
        self.static_vsn = VariableSelectionNetwork(n_static_features, d_model, self.hidden_dim, dropout) if n_static_features > 0 else None
        self.static_context_for_vsn = GRN(d_model, self.hidden_dim, d_model, dropout) if n_static_features > 0 else None
        self.static_context_for_lstm = GRN(d_model, self.hidden_dim, d_model, dropout) if n_static_features > 0 else None
        self.static_context_for_enrich = GRN(d_model, self.hidden_dim, d_model, dropout) if n_static_features > 0 else None

        # VSN for past and future
        self.past_vsn = VariableSelectionNetwork(n_features, d_model, self.hidden_dim, dropout, context_dim=d_model if n_static_features > 0 else None)
        self.future_vsn = VariableSelectionNetwork(n_future_known_features, d_model, self.hidden_dim, dropout, context_dim=d_model if n_static_features > 0 else None) if n_future_known_features > 0 else None

        # LSTM encoder decoder
        self.lstm = nn.LSTM(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=n_layers,
            dropout=dropout if n_layers > 1 else 0.0,
            batch_first=True
        )

        self.post_lstm_gate = GateAddNorm(d_model, dropout)

        # Static enrichment
        self.static_enrich_grn = GRN(d_model, self.hidden_dim, d_model, dropout, context_dim=d_model if n_static_features > 0 else None)

        # Interpretable attention
        self.attn = InterpretableMultiHeadAttention(d_model, n_heads, dropout)
        self.post_attn_gate = GateAddNorm(d_model, dropout)

        self.pos_ff_grn = GRN(d_model, self.hidden_dim, d_model, dropout)
        self.post_ff_gate = GateAddNorm(d_model, dropout)

        # Output head
        self.proj = nn.Linear(d_model, 1)

        self.layer_norm = nn.LayerNorm(d_model)

        # Explainability caches
        self._last_past_selection_weights = None
        self._last_static_selection_weights = None
        self._last_attention_weights = None

    def _embed_time_vars(self, x, emb_list):
        # x: (B, T, V) -> (B, T, V, D)
        B, T, V = x.shape
        outs = []
        for i in range(V):
            xi = x[:, :, i].unsqueeze(-1)   # (B, T, 1)
            outs.append(emb_list[i](xi))    # (B, T, D)
        return torch.stack(outs, dim=2)     # (B, T, V, D)

    def _embed_static(self, x_static):
        # x_static: (B, V) -> (B, V, D)
        outs = []
        for i in range(x_static.shape[1]):
            xi = x_static[:, i].unsqueeze(-1)         # (B, 1)
            outs.append(self.static_var_emb[i](xi))   # (B, D)
        return torch.stack(outs, dim=1)               # (B, V, D)

    def forward(self, x, x_future_known=None, x_static=None):
        B, T, V = x.shape

        if T != self.seq_length:
            raise ValueError(f"Expected seq_length={self.seq_length}, got {T}.")
        if V != self.n_features:
            raise ValueError(f"Expected n_features={self.n_features}, got {V}.")

        static_ctx = None
        static_lstm_ctx = None
        static_enrich_ctx = None

        # Reset caches each forward
        self._last_past_selection_weights = None
        self._last_static_selection_weights = None
        self._last_attention_weights = None

        if self.n_static > 0:
            if x_static is None:
                raise ValueError("x_static is required when n_static_features > 0.")
            if x_static.shape[1] != self.n_static:
                raise ValueError(f"Expected n_static_features={self.n_static}, got {x_static.shape[1]}.")

            s_emb = self._embed_static(x_static)              # (B, Vs, D)
            s_sel, s_w = self.static_vsn(s_emb)               # (B, D), (B, Vs, 1)
            self._last_static_selection_weights = s_w.detach()

            static_ctx = self.static_context_for_vsn(s_sel)           # (B, D)
            static_lstm_ctx = self.static_context_for_lstm(s_sel)     # (B, D)
            static_enrich_ctx = self.static_context_for_enrich(s_sel) # (B, D)

        # Past variable selection
        past_emb = self._embed_time_vars(x, self.past_var_emb)                     # (B, T, Vp, D)
        past_sel, past_w = self.past_vsn(past_emb, context=static_ctx)             # (B, T, D), (B, T, Vp, 1)
        self._last_past_selection_weights = past_w.detach()

        # Future known selection
        if self.n_future > 0:
            if x_future_known is None:
                raise ValueError("x_future_known is required when n_future_known_features > 0.")
            if x_future_known.shape[1] != self.prediction_horizon:
                raise ValueError(f"Expected prediction_horizon={self.prediction_horizon}, got {x_future_known.shape[1]}.")
            if x_future_known.shape[2] != self.n_future:
                raise ValueError(f"Expected n_future_known_features={self.n_future}, got {x_future_known.shape[2]}.")

            fut_emb = self._embed_time_vars(x_future_known, self.future_var_emb)   # (B, H, Vf, D)
            fut_sel, _ = self.future_vsn(fut_emb, context=static_ctx)              # (B, H, D)
        else:
            fut_sel = torch.zeros(B, self.prediction_horizon, self.d_model, device=x.device, dtype=x.dtype)

        # LSTM over past + decoder horizon slots
        lstm_in = torch.cat([past_sel, fut_sel], dim=1)  # (B, T+H, D)

        if static_lstm_ctx is not None:
            h0 = static_lstm_ctx.unsqueeze(0).repeat(self.lstm.num_layers, 1, 1)  # (L, B, D)
            c0 = torch.zeros_like(h0)
            lstm_out, _ = self.lstm(lstm_in, (h0, c0))
        else:
            lstm_out, _ = self.lstm(lstm_in)

        lstm_out = self.post_lstm_gate(lstm_out, lstm_in)  # (B, T+H, D)

        # Static enrichment
        if static_enrich_ctx is not None:
            ctx = static_enrich_ctx.unsqueeze(1).expand(-1, lstm_out.size(1), -1)  # (B, T+H, D)
            enriched = self.static_enrich_grn(lstm_out, context=ctx)
        else:
            enriched = self.static_enrich_grn(lstm_out)

        # Causal interpretable attention
        attn_out, attn_w = self.attn(enriched, causal=True)
        self._last_attention_weights = attn_w.detach()  # (B, H, T+H, T+H)

        attn_out = self.post_attn_gate(attn_out, enriched)

        # Position-wise feedforward
        ff = self.pos_ff_grn(attn_out)
        ff = self.post_ff_gate(ff, attn_out)

        # Decoder range output
        dec = ff[:, -self.prediction_horizon:, :]      # (B, H, D)
        y = self.proj(dec).squeeze(-1)                 # (B, H)
        return y

    @torch.no_grad()
    def get_feature_importance(self, x, return_temporal=False):
        """
        Past feature importance from variable selection weights.

        Returns:
          feature_importance: (B, n_features)
          temporal_importance: (B, T, n_features) if return_temporal=True
        """
        self.eval()

        _ = self.forward(x)

        if self._last_past_selection_weights is None:
            B = x.shape[0]
            w = torch.ones(B, self.n_features, device=x.device) / self.n_features
            if return_temporal:
                T = x.shape[1]
                wt = torch.ones(B, T, self.n_features, device=x.device) / self.n_features
                return w, wt
            return w

        w = self._last_past_selection_weights.squeeze(-1)  # (B, T, V)

        feature_importance = w.mean(dim=1)  # (B, V)
        feature_importance = feature_importance / (feature_importance.sum(dim=1, keepdim=True) + 1e-8)

        if return_temporal:
            temporal_importance = w / (w.sum(dim=2, keepdim=True) + 1e-8)  # (B, T, V)
            return feature_importance, temporal_importance

        return feature_importance

    @torch.no_grad()
    def get_attention_weights(self, x, x_future_known=None, x_static=None):
        """
        Returns:
          attn: (B, n_heads, T_total, T_total) where T_total = seq_length + prediction_horizon
        """
        self.eval()
        _ = self.forward(x, x_future_known=x_future_known, x_static=x_static)
        return self._last_attention_weights

    @torch.no_grad()
    def get_static_importance(self, x, x_future_known=None, x_static=None):
        """
        Returns:
          static_weights: (B, n_static_features) normalized, or None if no static vars.
        """
        if self.n_static == 0:
            return None
        self.eval()
        _ = self.forward(x, x_future_known=x_future_known, x_static=x_static)
        if self._last_static_selection_weights is None:
            return None
        w = self._last_static_selection_weights.squeeze(-1)  # (B, Vs)
        w = w / (w.sum(dim=1, keepdim=True) + 1e-8)
        return w

# ============================================================================
# INFORMER
# ============================================================================
class ProbAttention(nn.Module):
    """
    ProbSparse attention (simplified, but matches main idea):
    - Sample keys to estimate sparsity.
    - Select top-u queries.
    - Compute full attention only for selected queries.
    - Use mean(V) as cheap context for the rest.
    Shapes:
      queries, keys, values: (B, L, H, D)
    Returns:
      context: (B, L_Q, H, D)
      attn: None (kept for API compatibility)
    """
    def __init__(self, mask_flag=True, factor=5, scale=None, attention_dropout=0.1):
        super(ProbAttention, self).__init__()
        self.factor = factor
        self.scale = scale
        self.mask_flag = mask_flag
        self.dropout = nn.Dropout(attention_dropout)

    def _causal_mask(self, L_Q, L_K, device):
        # mask True means "mask out"
        mask = torch.triu(torch.ones(L_Q, L_K, device=device, dtype=torch.bool), diagonal=1)
        return mask

    def forward(self, queries, keys, values):
        B, L_Q, H, D = queries.shape
        _, L_K, _, _ = keys.shape

        # (B,H,L,D)
        Q = queries.permute(0, 2, 1, 3).contiguous()
        K = keys.permute(0, 2, 1, 3).contiguous()
        V = values.permute(0, 2, 1, 3).contiguous()

        scale = self.scale if self.scale is not None else 1.0 / math.sqrt(D)

        # sample size for keys, top queries count
        U_part = min(self.factor * int(math.ceil(math.log(L_K + 1))), L_K)
        u = min(self.factor * int(math.ceil(math.log(L_Q + 1))), L_Q)

        # Sample keys indices once per forward, shared across (B,H) for simplicity
        if U_part < L_K:
            index_sample = torch.randint(low=0, high=L_K, size=(U_part,), device=Q.device)
            K_sample = K[:, :, index_sample, :]  # (B,H,U_part,D)
        else:
            K_sample = K  # (B,H,L_K,D)

        # Sparsity estimation: max score over sampled keys for each query
        # scores_sample: (B,H,L_Q,U_part)
        scores_sample = torch.matmul(Q, K_sample.transpose(-2, -1)) * scale
        M = scores_sample.max(dim=-1).values  # (B,H,L_Q)

        # Select top-u queries per (B,H)
        top_idx = torch.topk(M, k=u, dim=-1, largest=True, sorted=False).indices  # (B,H,u)

        # Default context is mean(V) broadcast across time
        V_mean = V.mean(dim=2, keepdim=True)  # (B,H,1,D)
        context = V_mean.repeat(1, 1, L_Q, 1)  # (B,H,L_Q,D)

        # Gather selected queries
        Q_top = torch.gather(
            Q,
            dim=2,
            index=top_idx.unsqueeze(-1).expand(-1, -1, -1, D)
        )  # (B,H,u,D)

        # Full attention for selected queries against all keys
        scores_top = torch.matmul(Q_top, K.transpose(-2, -1)) * scale  # (B,H,u,L_K)

        if self.mask_flag:
            # Causal mask for the selected query positions
            # Build full mask then gather rows for selected indices
            full_mask = self._causal_mask(L_Q, L_K, device=Q.device)  # (L_Q,L_K)
            sel_mask = torch.gather(
                full_mask.unsqueeze(0).unsqueeze(0).expand(B, H, -1, -1),
                dim=2,
                index=top_idx.unsqueeze(-1).expand(-1, -1, -1, L_K)
            )  # (B,H,u,L_K)
            scores_top = scores_top.masked_fill(sel_mask, float("-inf"))

        attn_top = torch.softmax(scores_top, dim=-1)
        attn_top = self.dropout(attn_top)

        context_top = torch.matmul(attn_top, V)  # (B,H,u,D)

        # Scatter back into context
        context.scatter_(
            dim=2,
            index=top_idx.unsqueeze(-1).expand(-1, -1, -1, D),
            src=context_top
        )

        # Back to (B,L_Q,H,D)
        context = context.permute(0, 2, 1, 3).contiguous()
        return context, None

class InformerEncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, dropout, factor=5):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.attn = ProbAttention(mask_flag=False, factor=factor, attention_dropout=dropout)

        self.dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def _split_heads(self, x):
        B, L, D = x.shape
        return x.view(B, L, self.n_heads, self.d_head)

    def _merge_heads(self, x):
        B, L, H, E = x.shape
        return x.contiguous().view(B, L, H * E)

    def forward(self, x):
        q = self._split_heads(self.q_proj(x))  # (B,L,H,E)
        k = self._split_heads(self.k_proj(x))
        v = self._split_heads(self.v_proj(x))

        attn_out, _ = self.attn(q, k, v)  # (B,L,H,E)
        attn_out = self._merge_heads(attn_out)  # (B,L,D)
        attn_out = self.out_proj(attn_out)

        x = self.norm1(x + self.dropout(attn_out))

        ffn_out = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_out))
        return x

class DistillingLayer(nn.Module):
    """
    Informer-style distilling to reduce sequence length between encoder layers.
    """
    def __init__(self, d_model, dropout):
        super().__init__()
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
        self.act = nn.ELU()
        self.pool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: (B,L,D) -> (B,D,L)
        x = x.transpose(1, 2)
        x = self.conv(x)
        x = self.act(x)
        x = self.pool(x)
        x = self.dropout(x)
        return x.transpose(1, 2)  # (B,L//2,D) approx

class InformerModel(nn.Module):
    def __init__(self, n_features, seq_length, prediction_horizon, d_model, n_heads, n_layers, dropout):
        super(InformerModel, self).__init__()

        if d_model % n_heads != 0:
            d_model = (d_model // n_heads) * n_heads
            if d_model == 0:
                d_model = n_heads * 4

        self.d_model = d_model
        self.n_heads = n_heads
        self.seq_length = seq_length
        self.prediction_horizon = prediction_horizon

        self.input_embedding = nn.Linear(n_features, d_model)
        self.positional_encoding = nn.Parameter(torch.randn(1, seq_length, d_model))

        # Encoder with ProbSparse attention
        self.encoder_layers = nn.ModuleList([
            InformerEncoderLayer(d_model=d_model, n_heads=n_heads, dropout=dropout, factor=5)
            for _ in range(n_layers)
        ])

        # Distilling between layers (not after last)
        self.distill_layers = nn.ModuleList([
            DistillingLayer(d_model=d_model, dropout=dropout)
            for _ in range(max(0, n_layers - 1))
        ])

        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(d_model, d_model // 2)
        self.fc2 = nn.Linear(d_model // 2, prediction_horizon)

    def forward(self, x):
        # Keep same I/O:
        # input:  (batch, seq_length, n_features)
        # output: (batch, prediction_horizon)
        x = self.input_embedding(x)
        x = x + self.positional_encoding[:, :x.shape[1], :]

        for i, layer in enumerate(self.encoder_layers):
            x = layer(x)
            if i < len(self.distill_layers):
                x = self.distill_layers[i](x)

        x = self.layer_norm(x)
        x = torch.mean(x, dim=1)
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

# ============================================================================
# AUTOFORMER
# ============================================================================
class AutoCorrelation(nn.Module):
    """
    Series-wise Auto-Correlation with time-delay aggregation (simplified).
    Input shapes follow multi-head format:
      queries, keys, values: (B, L, H, E)
    Returns:
      aggregated_values: (B, L, H, E)
      corr: (B, H, E, L)
    """
    def __init__(self, attention_dropout=0.1):
        super(AutoCorrelation, self).__init__()
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, queries, keys, values):
        B, L, H, E = queries.shape
        _, S, _, _ = values.shape

        # Align lengths
        if L > S:
            pad_len = L - S
            zeros_v = torch.zeros(B, pad_len, H, E, device=values.device, dtype=values.dtype)
            values = torch.cat([values, zeros_v], dim=1)
            keys = torch.cat([keys, zeros_v], dim=1)
        else:
            values = values[:, :L, :, :]
            keys = keys[:, :L, :, :]

        # FFT-based correlation
        q_fft = torch.fft.rfft(queries.permute(0, 2, 3, 1).contiguous(), dim=-1)  # (B,H,E,F)
class AutoCorrelation(nn.Module):
    """
    Series-wise Auto-Correlation with time-delay aggregation (vectorized).
    Input shapes:
      queries, keys, values: (B, L, H, E)
    Returns:
      aggregated_values: (B, L, H, E)
      corr: (B, H, E, L)
    """
    def __init__(self, attention_dropout=0.1):
        super(AutoCorrelation, self).__init__()
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, queries, keys, values):
        B, L, H, E = queries.shape
        _, S, _, _ = values.shape

        # Align lengths
        if L > S:
            pad_len = L - S
            zeros_v = torch.zeros(B, pad_len, H, E, device=values.device, dtype=values.dtype)
            values = torch.cat([values, zeros_v], dim=1)
            keys = torch.cat([keys, zeros_v], dim=1)
        else:
            values = values[:, :L, :, :]
            keys = keys[:, :L, :, :]

        # FFT-based correlation: corr (B,H,E,L)
        q_fft = torch.fft.rfft(queries.permute(0, 2, 3, 1).contiguous(), dim=-1)
        k_fft = torch.fft.rfft(keys.permute(0, 2, 3, 1).contiguous(), dim=-1)
        res = q_fft * torch.conj(k_fft)
        corr = torch.fft.irfft(res, n=L, dim=-1)

        # Pick top-k delays using channel-mean correlation: (B,H,L)
        corr_mean = corr.mean(dim=2)
        top_k = max(1, int(math.log(L + 1)))
        vals, idx = torch.topk(corr_mean, k=top_k, dim=-1)  # (B,H,K)

        weights = F.softmax(vals, dim=-1)  # (B,H,K)
        weights = self.dropout(weights)

        # Vectorized time-delay aggregation using gather on extended V
        # V: (B,H,L,E)
        V = values.permute(0, 2, 1, 3).contiguous()

        # Extend along time to implement circular shifts without python loops
        V_ext = torch.cat([V, V], dim=2)  # (B,H,2L,E)

        # Build indices for shifted gather:
        # base: (1,1,L,1)
        base = torch.arange(L, device=V.device).view(1, 1, L, 1)
        # idx: (B,H,1,K) so broadcast with base -> (B,H,L,K)
        shifts = idx.unsqueeze(2)  # (B,H,1,K)
        gather_idx = (base + shifts) % L  # (B,H,L,K)

        # We gather from V_ext on dim=2. Need indices shape (B,H,L,K,E) after expand.
        gather_idx = gather_idx.unsqueeze(-1).expand(-1, -1, -1, -1, E)  # (B,H,L,K,E)

        # Prepare V_ext for gather: (B,H,2L,E) -> unsqueeze K dim
        V_ext_k = V_ext.unsqueeze(3).expand(-1, -1, -1, top_k, -1)  # (B,H,2L,K,E)

        # Gather shifted sequences: (B,H,L,K,E)
        shifted = torch.gather(V_ext_k, dim=2, index=gather_idx)

        # Weighted sum over K: weights (B,H,K) -> (B,H,1,K,1)
        w = weights.unsqueeze(2).unsqueeze(-1)  # (B,H,1,K,1)
        agg = (shifted * w).sum(dim=3)  # (B,H,L,E)

        out = agg.permute(0, 2, 1, 3).contiguous()  # (B,L,H,E)
        return out, corr

class SeriesDecomp(nn.Module):
    """
    Moving-average decomposition: x = seasonal + trend
    x: (B, L, D)
    """
    def __init__(self, kernel_size=3):
        super().__init__()
        self.pool = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=kernel_size // 2)

    def forward(self, x):
        trend = self.pool(x.transpose(1, 2)).transpose(1, 2)
        seasonal = x - trend
        return seasonal, trend

class AutoformerEncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, dropout):
        super().__init__()
        assert d_model % n_heads == 0

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.autocorr = AutoCorrelation(attention_dropout=dropout)

        self.decomp1 = SeriesDecomp(kernel_size=3)
        self.decomp2 = SeriesDecomp(kernel_size=3)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
        )

        self.dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def _split_heads(self, x):
        B, L, D = x.shape
        return x.view(B, L, self.n_heads, self.d_head)

    def _merge_heads(self, x):
        B, L, H, E = x.shape
        return x.contiguous().view(B, L, H * E)

    def forward(self, x, trend_acc):
        q = self._split_heads(self.q_proj(x))
        k = self._split_heads(self.k_proj(x))
        v = self._split_heads(self.v_proj(x))

        attn_out, _ = self.autocorr(q, k, v)  # (B,L,H,E)
        attn_out = self._merge_heads(attn_out)  # (B,L,D)
        attn_out = self.out_proj(attn_out)

        x = self.norm1(x + self.dropout(attn_out))

        seasonal, trend1 = self.decomp1(x)
        trend_acc = trend_acc + trend1

        ffn_out = self.ffn(seasonal)
        seasonal = self.norm2(seasonal + self.dropout(ffn_out))

        seasonal, trend2 = self.decomp2(seasonal)
        trend_acc = trend_acc + trend2

        return seasonal, trend_acc

class AutoformerModel(nn.Module):
    def __init__(self, n_features, seq_length, prediction_horizon, d_model, n_heads, n_layers, dropout):
        super(AutoformerModel, self).__init__()

        if d_model % n_heads != 0:
            d_model = (d_model // n_heads) * n_heads
            if d_model == 0:
                d_model = n_heads * 4

        self.d_model = d_model
        self.n_heads = n_heads
        self.seq_length = seq_length
        self.prediction_horizon = prediction_horizon

        self.input_embedding = nn.Linear(n_features, d_model)
        self.positional_encoding = nn.Parameter(torch.randn(1, seq_length, d_model))

        self.init_decomp = SeriesDecomp(kernel_size=3)

        self.encoder_layers = nn.ModuleList([
            AutoformerEncoderLayer(d_model=d_model, n_heads=n_heads, dropout=dropout)
            for _ in range(n_layers)
        ])

        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(d_model, d_model // 2)
        self.fc2 = nn.Linear(d_model // 2, prediction_horizon)

    def forward(self, x):
        x = self.input_embedding(x)
        x = x + self.positional_encoding[:, :x.shape[1], :]

        seasonal, trend = self.init_decomp(x)

        for layer in self.encoder_layers:
            seasonal, trend = layer(seasonal, trend)

        rep = torch.mean(seasonal + trend, dim=1)
        rep = torch.relu(self.fc1(rep))
        rep = self.dropout(rep)
        out = self.fc2(rep)
        return out


# ============================================================================
# N-BEATS
# ============================================================================
class NBeatsBlock(nn.Module):
    def __init__(self, input_size, theta_size, hidden_size, num_layers, backcast_size, forecast_size, dropout):
        super(NBeatsBlock, self).__init__()

        layers = [nn.Linear(input_size, hidden_size), nn.ReLU()]
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(hidden_size, hidden_size))
            layers.append(nn.ReLU())

        self.fc_stack = nn.Sequential(*layers)

        # Block-specific parameterization
        self.theta_layer = nn.Linear(hidden_size, theta_size)

        # Block-specific backcast/forecast heads (key fix)
        self.backcast_fc = nn.Linear(theta_size, backcast_size)
        self.forecast_fc = nn.Linear(theta_size, forecast_size)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = self.fc_stack(x)
        theta = self.theta_layer(out)
        theta = self.dropout(theta)

        backcast = self.backcast_fc(theta)
        forecast = self.forecast_fc(theta)
        return backcast, forecast

class NBEATSModel(nn.Module):
    def __init__(self, n_features, seq_length, prediction_horizon, n_stacks, n_blocks,
                 hidden_size, theta_size, dropout):
        super(NBEATSModel, self).__init__()

        self.seq_length = seq_length
        self.prediction_horizon = prediction_horizon
        self.n_features = n_features

        # Keep same input/output shapes:
        # input: (batch, seq_length, n_features)
        # output: (batch, prediction_horizon)
        self.input_projection = nn.Linear(n_features, 1)

        self.stacks = nn.ModuleList()
        for _ in range(n_stacks):
            stack = nn.ModuleList()
            for _ in range(n_blocks):
                block = NBeatsBlock(
                    input_size=seq_length,
                    theta_size=theta_size,
                    hidden_size=hidden_size,
                    num_layers=4,
                    backcast_size=seq_length,
                    forecast_size=prediction_horizon,
                    dropout=dropout
                )
                stack.append(block)
            self.stacks.append(stack)

    def forward(self, x):
        batch_size = x.shape[0]

        # Project multivariate input to a single target-like series
        x = self.input_projection(x).squeeze(-1)  # (batch, seq_length)

        forecast = torch.zeros(batch_size, self.prediction_horizon, device=x.device, dtype=x.dtype)

        # Residual backcast, additive forecast
        for stack in self.stacks:
            for block in stack:
                backcast, block_forecast = block(x)
                x = x - backcast
                forecast = forecast + block_forecast

        return forecast


# ============================================================================
# DeepAR
# ============================================================================
class DeepARModel(nn.Module):
    def __init__(self, n_features, seq_length, prediction_horizon, hidden_size, n_layers, dropout):
        super(DeepARModel, self).__init__()

        self.hidden_size = hidden_size
        self.n_layers = n_layers
        self.prediction_horizon = prediction_horizon
        self.seq_length = seq_length
        self.n_features = n_features

        self.lstm = nn.LSTM(
            input_size=n_features + 1,
            hidden_size=hidden_size,
            num_layers=n_layers,
            dropout=dropout if n_layers > 1 else 0,
            batch_first=True
        )

        self.mu_layer = nn.Linear(hidden_size, 1)
        self.sigma_layer = nn.Linear(hidden_size, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, y_history=None):
        """
        Inputs
        - x: (batch, T, n_features)
          If T >= seq_length + prediction_horizon, it is treated as past + known future covariates:
            - context covariates: x[:, :seq_length, :]
            - future covariates:  x[:, seq_length:seq_length+prediction_horizon, :]
          If T == seq_length, future covariates are not available and zeros are used for rollout.

        - y_history: (batch, seq_length, 1) lagged targets aligned with context window.
          If None, zeros are used (works, but DeepAR training normally uses true lagged targets).

        Output
        - (batch, prediction_horizon)
        """
        batch_size = x.shape[0]
        T = x.shape[1]

        # Context covariates
        x_context = x[:, :self.seq_length, :]

        # Known future covariates if provided, else zeros
        if T >= self.seq_length + self.prediction_horizon:
            x_future = x[:, self.seq_length:self.seq_length + self.prediction_horizon, :]
        else:
            x_future = torch.zeros(batch_size, self.prediction_horizon, x.shape[-1], device=x.device, dtype=x.dtype)

        # y_history aligned with context
        if y_history is None:
            y_history = torch.zeros(batch_size, self.seq_length, 1, device=x.device, dtype=x.dtype)

        # LSTM over context using teacher forcing inputs (lagged y)
        x_with_y = torch.cat([x_context, y_history], dim=-1)
        lstm_out, (h, c) = self.lstm(x_with_y)

        # Start rollout from last context state
        last_hidden = lstm_out[:, -1:, :]  # (batch, 1, hidden_size)

        predictions = []

        for t in range(self.prediction_horizon):
            hidden_t = self.dropout(last_hidden)

            mu = self.mu_layer(hidden_t)  # (batch, 1, 1)
            sigma = F.softplus(self.sigma_layer(hidden_t)) + 1e-6  # (batch, 1, 1), strictly positive

            predictions.append(mu)

            # DeepAR-style autoregressive feedback:
            # - training: feed mu (stable)
            # - eval: sample from Normal(mu, sigma)
            if self.training:
                y_next = mu
            else:
                eps = torch.randn_like(mu)
                y_next = mu + sigma * eps

            # Use known future covariates if available (else zeros)
            x_next = x_future[:, t:t + 1, :]  # (batch, 1, n_features)
            next_input = torch.cat([x_next, y_next], dim=-1)  # (batch, 1, n_features+1)

            lstm_out, (h, c) = self.lstm(next_input, (h, c))
            last_hidden = lstm_out  # (batch, 1, hidden_size)

        output = torch.cat(predictions, dim=1).squeeze(-1)  # (batch, horizon)
        return output

# ============================================================================
# PatchTST  (Nie et al., ICLR 2023)
# Channel-independent transformer with patch tokenisation.
# ============================================================================

class _PatchEmbedding(nn.Module):
    """Segment a 1-D time series into overlapping patches and project."""
    def __init__(self, seq_length, patch_size, patch_stride, d_model, dropout):
        super().__init__()
        self.patch_size   = patch_size
        self.patch_stride = patch_stride
        self.n_patches    = max(1, (seq_length - patch_size) // patch_stride + 1)
        self.proj         = nn.Linear(patch_size, d_model)
        self.pos_embed    = nn.Parameter(torch.randn(1, self.n_patches, d_model) * 0.02)
        self.dropout      = nn.Dropout(dropout)

    def forward(self, x):
        # x : (B, T)
        patches = x.unfold(-1, self.patch_size, self.patch_stride)  # (B, n_patches, patch_size)
        return self.dropout(self.proj(patches) + self.pos_embed)    # (B, n_patches, d_model)


class _NoFastPathTEL(nn.TransformerEncoderLayer):
    """
    TransformerEncoderLayer subclass that bypasses the CUDA fast-path
    (``torch._transformer_encoder_layer_fwd``) which causes
    'invalid configuration argument' on some GPU configurations.

    State-dict keys are identical to ``nn.TransformerEncoderLayer`` so
    existing checkpoints load without any remapping.
    """
    def forward(self, src, src_mask=None, src_key_padding_mask=None,
                is_causal: bool = False):
        # Manually call the sub-modules to avoid the C++ fast-path.
        # Post-norm (norm_first=False) variant.
        x = src
        # need_weights=False triggers torch._native_multi_head_attention which
        # causes CUDA 'invalid configuration argument' on large batches.
        # Keeping default need_weights=True routes through the Python path.
        x2, _ = self.self_attn(x, x, x,
                                attn_mask=src_mask,
                                key_padding_mask=src_key_padding_mask)
        x = self.norm1(x + self.dropout1(x2))
        x2 = self.linear2(self.dropout(self.activation(self.linear1(x))))
        x = self.norm2(x + self.dropout2(x2))
        return x


class PatchTSTModel(nn.Module):
    """
    PatchTST: channel-independent Transformer that tokenises each feature's
    time series into non-overlapping (configurable) patches.

    Intrinsic XAI
    -------------
    Feature : gradient saliency — channel-independence means per-feature
              gradients directly reflect how each variable's patches influence
              the prediction.
    Temporal : L2-norm of the patch-level encoder representations mapped back
               to original time steps; stored in ``_last_patch_repr``.
    """
    def __init__(self, n_features, seq_length, prediction_horizon,
                 d_model=128, n_heads=8, n_layers=3, dropout=0.1):
        super().__init__()
        self.n_features        = n_features
        self.seq_length        = seq_length
        self.prediction_horizon = prediction_horizon

        # Adaptive patch sizing — keeps n_patches in [4, 16] for any seq_length
        patch_size   = max(4, seq_length // 8)
        patch_stride = max(2, patch_size // 2)
        if patch_size >= seq_length:
            patch_size   = max(2, seq_length // 2)
            patch_stride = max(1, patch_size // 2)
        n_patches = max(1, (seq_length - patch_size) // patch_stride + 1)

        # Ensure d_model is divisible by n_heads
        if d_model % n_heads != 0:
            d_model = max(n_heads, (d_model // n_heads) * n_heads)

        self.d_model      = d_model
        self.patch_size   = patch_size
        self.patch_stride = patch_stride
        self.n_patches    = n_patches

        self.patch_embed = _PatchEmbedding(seq_length, patch_size, patch_stride, d_model, dropout)

        # Use _NoFastPathTEL instead of plain TransformerEncoderLayer to avoid
        # torch._transformer_encoder_layer_fwd CUDA errors on some GPUs.
        # State-dict keys stay as encoder.layers.* for checkpoint compatibility.
        encoder_layer = _NoFastPathTEL(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4,
            dropout=dropout, batch_first=True, norm_first=False
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers,
                                             enable_nested_tensor=False)
        self.head    = nn.Linear(d_model * n_patches, prediction_horizon)
        self.dropout = nn.Dropout(dropout)

        # XAI store
        self._last_patch_repr = None  # (B, F, n_patches, d_model) detached

    def forward(self, x):
        # x : (B, T, F)
        B, T, F = x.shape

        # Process each feature independently
        x_flat  = x.permute(0, 2, 1).reshape(B * F, T)     # (B*F, T)
        x_patch = self.patch_embed(x_flat)                   # (B*F, n_patches, d_model)
        x_enc   = self.encoder(x_patch)                      # (B*F, n_patches, d_model)

        # Store for XAI (detached)
        self._last_patch_repr = x_enc.detach().reshape(B, F, self.n_patches, self.d_model)

        # Flatten → predict per feature → average across features
        x_flat2      = x_enc.reshape(B * F, -1)              # (B*F, n_patches*d_model)
        out_per_feat = self.head(self.dropout(x_flat2))       # (B*F, pred_h)
        return out_per_feat.reshape(B, F, self.prediction_horizon).mean(dim=1)  # (B, pred_h)


# ============================================================================
# iTransformer  (Liu et al., ICLR 2024)
# Inverted-attention Transformer: variate tokens, attention across features.
# ============================================================================

class _iTransformerLayer(nn.Module):
    """Single encoder layer with explicit attention-weight storage."""
    def __init__(self, d_model, n_heads, dropout):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * 4), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model), nn.Dropout(dropout),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x):
        # Pre-norm; return (output, attn_weights)
        h, w = self.self_attn(
            self.norm1(x), self.norm1(x), self.norm1(x),
            need_weights=True, average_attn_weights=True)
        x = x + h
        x = x + self.ff(self.norm2(x))
        return x, w   # w : (B, F, F)


class iTransformerModel(nn.Module):
    """
    iTransformer: treats each input variable's full time series as a token;
    self-attention runs *across variables*, directly producing feature-level
    inter-dependency weights.

    Intrinsic XAI
    -------------
    Feature : mean attention weights from the last encoder layer (B, F, F)
              → row-wise mean → (B, F). Genuinely intrinsic — no gradient needed.
    Temporal : gradient saliency — since the model embeds each variable's entire
               time series as one token, temporal attribution uses ∂ŷ/∂x.
    """
    def __init__(self, n_features, seq_length, prediction_horizon,
                 d_model=128, n_heads=8, n_layers=3, dropout=0.1):
        super().__init__()
        self.n_features         = n_features
        self.seq_length         = seq_length
        self.prediction_horizon = prediction_horizon

        if d_model % n_heads != 0:
            d_model = max(n_heads, (d_model // n_heads) * n_heads)
        self.d_model = d_model

        # Embed each variable's time series → d_model token
        self.input_proj  = nn.Linear(seq_length, d_model)
        self.dropout     = nn.Dropout(dropout)

        # Custom encoder layers (store attention weights)
        self.enc_layers  = nn.ModuleList(
            [_iTransformerLayer(d_model, n_heads, dropout) for _ in range(n_layers)])

        # Output: per-variable → prediction_horizon → mean across variables
        self.output_proj = nn.Linear(d_model, prediction_horizon)

        # XAI store
        self._last_attn_weights = None  # (B, F, F) from last encoder layer, detached

    def forward(self, x):
        # x : (B, T, F)
        B, T, F = x.shape

        # Invert: (B, T, F) → (B, F, T) → embed → (B, F, d_model)
        h = self.dropout(self.input_proj(x.permute(0, 2, 1)))

        last_w = None
        for layer in self.enc_layers:
            h, last_w = layer(h)

        # Store attention weights for XAI
        self._last_attn_weights = last_w.detach() if last_w is not None else None

        # (B, F, d_model) → (B, F, pred_h) → mean → (B, pred_h)
        return self.output_proj(h).mean(dim=1)


# ============================================================================
# MODEL REGISTRY
# ============================================================================
MODEL_REGISTRY = {
    "LSTM":         LSTMModel,
    "GRU":          GRUModel,
    "TCN":          TCNModel,
    "TST":          TSTModel,
    "TFT":          TFTModel,
    "Informer":     InformerModel,
    "Autoformer":   AutoformerModel,
    "NBEATS":       NBEATSModel,
    "DeepAR":       DeepARModel,
    "PatchTST":     PatchTSTModel,
    "iTransformer": iTransformerModel,
}


# ============================================================================
# BENCHMARK MODEL LOADER
# ============================================================================
class BenchmarkModelLoader:
    """Loads trained benchmark models from checkpoint files."""
    
    def __init__(self, benchmark_db_path):
        self.benchmark_db_path = benchmark_db_path
    
    def get_available_models(self, primary_use):
        """Get available models for a primary use from database."""
        conn = sqlite3.connect(self.benchmark_db_path)
        cursor = conn.cursor()
        cursor.execute(
            'SELECT model_name, model_path, r2, smape FROM prediction_performance WHERE primary_use = ?',
            (primary_use,)
        )
        results = cursor.fetchall()
        conn.close()
        return results
    
    def load_model(self, model_path, model_name, device='cpu'):
        """Load a benchmark model from checkpoint."""
        if not Path(model_path).exists():
            return None
        
        try:
            checkpoint = torch.load(model_path, map_location=device, weights_only=False)
            
            # Skip incompatible versions
            if 'save_version' not in checkpoint:
                print(f"      ⚠️ Skipping {model_name}: incompatible model version")
                return None
            
            model_type = checkpoint.get('model_type', model_name)
            params = checkpoint.get('hyperparameters', {})
            model = self._create_model(
                model_type,
                checkpoint['n_features'],
                checkpoint['seq_length'],
                checkpoint['prediction_horizon'],
                params,
                device
            )
            
            if model:
                model.load_state_dict(checkpoint['state_dict'])
                model.to(device).eval()
            
            return model
            
        except Exception as e:
            print(f"      ❌ Error loading {model_name}: {e}")
            return None
    
    def _create_model(self, model_type, n_feat, seq_len, pred_h, params, device):
        """Create a model instance based on type and parameters."""
        try:
            if model_type == 'LSTM':
                return LSTMModel(
                    n_feat, seq_len, pred_h,
                    params.get('n_layers', 2),
                    params.get('lstm_units', 64),
                    params.get('dropout', 0.2)
                )
            
            elif model_type == 'GRU':
                return GRUModel(
                    n_feat, seq_len, pred_h,
                    params.get('n_layers', 2),
                    params.get('gru_units', 64),
                    params.get('dropout', 0.2)
                )
            
            elif model_type == 'TCN':
                return TCNModel(
                    n_feat, seq_len, pred_h,
                    params.get('n_filters', 64),
                    params.get('kernel_size', 3),
                    params.get('n_layers', 4),
                    params.get('dropout', 0.2)
                )
            
            elif model_type in ['TST', 'TFT', 'Informer', 'Autoformer']:
                cls = MODEL_REGISTRY[model_type]
                return cls(
                    n_feat, seq_len, pred_h,
                    params.get('d_model', 64),
                    params.get('n_heads', 4),
                    params.get('n_layers', 2),
                    params.get('dropout', 0.1)
                )
            
            elif model_type == 'NBEATS':
                return NBEATSModel(
                    n_feat, seq_len, pred_h,
                    params.get('n_stacks', 2),
                    params.get('n_blocks', 2),
                    params.get('hidden_size', 128),
                    params.get('theta_size', 16),
                    params.get('dropout', 0.1)
                )
            
            elif model_type == 'DeepAR':
                return DeepARModel(
                    n_feat, seq_len, pred_h,
                    params.get('hidden_size', 64),
                    params.get('n_layers', 2),
                    params.get('dropout', 0.2)
                )

            elif model_type in ('PatchTST', 'iTransformer'):
                cls = MODEL_REGISTRY[model_type]
                return cls(
                    n_feat, seq_len, pred_h,
                    params.get('d_model', 128),
                    params.get('n_heads', 8),
                    params.get('n_layers', 3),
                    params.get('dropout', 0.1)
                )

        except Exception as e:
            print(f"      ⚠️ Could not create {model_type}: {e}")

        return None