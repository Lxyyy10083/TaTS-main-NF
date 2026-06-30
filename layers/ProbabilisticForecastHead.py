import torch
import torch.nn as nn


class GaussianForecastHead(nn.Module):
    def __init__(self, input_dim, c_out=None, min_logvar=-10.0, max_logvar=5.0):
        super().__init__()
        self.c_out = c_out if c_out is not None else input_dim
        self.min_logvar = min_logvar
        self.max_logvar = max_logvar
        self.mu_proj = nn.Linear(input_dim, self.c_out)
        self.log_var_proj = nn.Linear(input_dim, self.c_out)
        self._init_stable_mean(input_dim)

    def _init_stable_mean(self, input_dim):
        nn.init.zeros_(self.mu_proj.weight)
        nn.init.zeros_(self.mu_proj.bias)
        copy_dim = min(input_dim, self.c_out)
        with torch.no_grad():
            self.mu_proj.weight[:copy_dim, :copy_dim] = torch.eye(copy_dim)
        nn.init.zeros_(self.log_var_proj.weight)
        nn.init.zeros_(self.log_var_proj.bias)

    def forward(self, hidden):
        mu = self.mu_proj(hidden)
        log_var = self.log_var_proj(hidden)
        log_var = torch.clamp(log_var, min=self.min_logvar, max=self.max_logvar)
        return mu, log_var


class ResidualGaussianForecastHead(nn.Module):
    def __init__(
        self,
        condition_dim,
        pred_len,
        c_out,
        hidden_dim=256,
        min_logvar=-6.0,
        max_logvar=2.0,
        dropout=0.1,
    ):
        super().__init__()
        self.pred_len = pred_len
        self.c_out = c_out
        self.min_logvar = min_logvar
        self.max_logvar = max_logvar
        self.backbone = nn.Sequential(
            nn.Linear(condition_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.delta_mu_proj = nn.Linear(hidden_dim, pred_len * c_out)
        self.log_var_proj = nn.Linear(hidden_dim, pred_len * c_out)
        self._init_output_layers()

    def _init_output_layers(self):
        nn.init.zeros_(self.delta_mu_proj.weight)
        nn.init.zeros_(self.delta_mu_proj.bias)
        nn.init.zeros_(self.log_var_proj.weight)
        nn.init.zeros_(self.log_var_proj.bias)

    def forward(self, condition):
        hidden = self.backbone(condition)
        delta_mu = self.delta_mu_proj(hidden).view(-1, self.pred_len, self.c_out)
        log_var = self.log_var_proj(hidden).view(-1, self.pred_len, self.c_out)
        log_var = torch.clamp(log_var, min=self.min_logvar, max=self.max_logvar)
        return delta_mu, log_var


def gaussian_nll_loss(y_true, mu, log_var, min_logvar=-10.0, max_logvar=5.0):
    log_var = torch.clamp(log_var, min=min_logvar, max=max_logvar)
    return 0.5 * (torch.exp(-log_var) * (y_true - mu) ** 2 + log_var).mean()
