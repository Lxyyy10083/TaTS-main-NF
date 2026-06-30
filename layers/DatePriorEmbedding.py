import torch
import torch.nn as nn


class DatePriorEmbedding(nn.Module):
    def __init__(self, input_dim, d_model, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, date_features):
        if date_features.dim() == 3:
            date_features = date_features.mean(dim=1)
        elif date_features.dim() != 2:
            raise ValueError(
                "date_features must have shape [B, L, D_time] or [B, D_time]"
            )
        return self.net(date_features)


class FutureDatePriorEmbedding(nn.Module):
    def __init__(self, input_dim, d_model, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, date_prior_future):
        if date_prior_future.dim() != 3:
            raise ValueError("date_prior_future must have shape [B, pred_len, D_time]")
        return self.net(date_prior_future)
