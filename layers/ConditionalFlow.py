import math

import torch
import torch.nn as nn


class ConditionalAffineCoupling(nn.Module):
    def __init__(self, dim, cond_dim, hidden_dim=256, mask=None):
        super().__init__()
        if mask is None:
            mask = torch.arange(dim).float() % 2
        self.register_buffer("mask", mask.view(1, dim))
        self.net = nn.Sequential(
            nn.Linear(dim + cond_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2 * dim),
        )

    def _scale_shift(self, y_masked, cond):
        s, t = self.net(torch.cat([y_masked, cond], dim=-1)).chunk(2, dim=-1)
        s = torch.tanh(s) * (1.0 - self.mask)
        t = t * (1.0 - self.mask)
        return s, t

    def forward(self, y, cond, reverse=False):
        y_masked = y * self.mask
        s, t = self._scale_shift(y_masked, cond)
        if reverse:
            out = y_masked + (1.0 - self.mask) * ((y - t) * torch.exp(-s))
            log_det = -s.sum(dim=-1)
        else:
            out = y_masked + (1.0 - self.mask) * (y * torch.exp(s) + t)
            log_det = s.sum(dim=-1)
        return out, log_det


class ConditionalRealNVPFlow(nn.Module):
    def __init__(self, pred_len, c_out, cond_dim, flow_layers=4, hidden_dim=256):
        super().__init__()
        self.pred_len = pred_len
        self.c_out = c_out
        self.dim = pred_len * c_out
        layers = []
        base_mask = torch.arange(self.dim).float() % 2
        for i in range(flow_layers):
            mask = base_mask if i % 2 == 0 else 1.0 - base_mask
            layers.append(
                ConditionalAffineCoupling(
                    dim=self.dim,
                    cond_dim=cond_dim,
                    hidden_dim=hidden_dim,
                    mask=mask,
                )
            )
        self.layers = nn.ModuleList(layers)

    def forward(self, y, cond, reverse=False):
        batch_size = y.shape[0]
        out = y.reshape(batch_size, self.dim)
        log_det = torch.zeros(batch_size, device=y.device, dtype=y.dtype)

        layers = reversed(self.layers) if reverse else self.layers
        for layer in layers:
            out, layer_log_det = layer(out, cond, reverse=reverse)
            log_det = log_det + layer_log_det

        out = out.view(batch_size, self.pred_len, self.c_out)
        return out, log_det


class FlowConditionProjector(nn.Module):
    def __init__(self, input_dim, d_model, hidden_dim=256, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, *conditions):
        conditions = [cond for cond in conditions if cond is not None]
        if not conditions:
            raise ValueError("FlowConditionProjector requires at least one condition tensor")
        return self.net(torch.cat(conditions, dim=-1))


def flow_nll_loss(residual, cond, flow):
    z, log_det = flow(residual, cond, reverse=False)
    z_flat = z.reshape(z.shape[0], -1)
    log_pz = -0.5 * (z_flat ** 2 + math.log(2 * math.pi)).sum(dim=-1)
    log_px = log_pz + log_det
    return -log_px.mean(), z, log_det
