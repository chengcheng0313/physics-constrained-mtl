"""
models.py - Model definitions.

Contains:
  - MMoE           : Multi-gate Mixture-of-Experts with a shared LSTM encoder.
  - LSTMSingleTask : Independent single-task LSTMs (one per indicator).
  - iTransformer   : Inverted Transformer (Liu et al., ICLR 2024) adapted for
                     multi-task regression.

All backbones predict four effluent indicators in the fixed order
  [NH3N, Nitrate, TN, COD].
"""

import torch
import torch.nn as nn


class MMoE(nn.Module):
    """Multi-gate Mixture-of-Experts with a shared single-layer LSTM encoder.

    An LSTM maps the input sequence to a hidden representation, which is fed to
    K shared experts. Each task has its own gating network that produces a
    weighted combination of the expert outputs, followed by a task-specific
    output head.
    """

    def __init__(self, input_dim=12, hidden_dim=64, num_experts=4,
                 num_tasks=4, lstm_hidden=64, dropout=0.2):
        super().__init__()
        self.num_tasks = num_tasks
        self.lstm = nn.LSTM(input_dim, lstm_hidden, batch_first=True)
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(lstm_hidden, hidden_dim), nn.ReLU(),
                          nn.Dropout(dropout))
            for _ in range(num_experts)
        ])
        self.gates = nn.ModuleList([
            nn.Sequential(nn.Linear(lstm_hidden, hidden_dim), nn.ReLU(),
                          nn.Linear(hidden_dim, num_experts), nn.Softmax(dim=-1))
            for _ in range(num_tasks)
        ])
        self.towers = nn.ModuleList([
            nn.Sequential(nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU(),
                          nn.Linear(hidden_dim // 2, 1))
            for _ in range(num_tasks)
        ])

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        shared = lstm_out[:, -1, :]
        expert_outputs = [expert(shared) for expert in self.experts]
        expert_stack = torch.stack(expert_outputs, dim=1)
        outputs = []
        for i in range(len(self.towers)):
            gate = self.gates[i](shared).unsqueeze(-1)
            weighted = (expert_stack * gate).sum(dim=1)
            out = self.towers[i](weighted).squeeze(-1)
            outputs.append(out)
        return torch.stack(outputs, dim=1)


class LSTMSingleTask(nn.Module):
    """Single-task baseline: one independent LSTM per indicator.

    Each task is modeled by a separate LSTM and output head, with no shared
    representation across tasks.
    """

    def __init__(self, input_dim=12, hidden_dim=64, num_tasks=4, dropout=0.2):
        super().__init__()
        self.num_tasks = num_tasks
        self.lstms = nn.ModuleList([
            nn.LSTM(input_dim, hidden_dim, batch_first=True)
            for _ in range(num_tasks)
        ])
        self.heads = nn.ModuleList([
            nn.Sequential(nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU(),
                          nn.Dropout(dropout), nn.Linear(hidden_dim // 2, 1))
            for _ in range(num_tasks)
        ])

    def forward(self, x):
        outputs = []
        for i in range(self.num_tasks):
            lstm_out, _ = self.lstms[i](x)
            out = self.heads[i](lstm_out[:, -1, :]).squeeze(-1)
            outputs.append(out)
        return torch.stack(outputs, dim=1)


class iTransformer(nn.Module):
    """iTransformer adapted for multi-task regression (Liu et al., ICLR 2024).

    Unlike a standard temporal Transformer, iTransformer embeds the entire time
    series of each variable as a single token and applies self-attention across
    the variable dimension, capturing inter-variable relationships.

    Input:  [batch, seq_len, input_dim]
    Output: [batch, num_tasks]
    """

    def __init__(self, input_dim=12, seq_len=48, d_model=128, num_heads=4,
                 num_layers=2, num_tasks=4, dropout=0.1):
        super().__init__()
        self.input_dim = input_dim
        self.seq_len = seq_len

        # Each variable's full time series is embedded as one token.
        self.variable_embedding = nn.Linear(seq_len, d_model)
        self.embed_dropout = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=num_heads, dim_feedforward=d_model * 4,
            dropout=dropout, batch_first=True, activation='gelu',
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.layer_norm = nn.LayerNorm(d_model)

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_dim * d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_tasks),
        )

    def forward(self, x):
        x = x.transpose(1, 2)             # [B, D_in, T]
        x = self.variable_embedding(x)    # [B, D_in, d_model]
        x = self.embed_dropout(x)
        x = self.transformer(x)           # [B, D_in, d_model]
        x = self.layer_norm(x)
        return self.head(x)               # [B, num_tasks]
