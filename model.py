import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from config import CONFIG  # Import the global configuration

# =============================================================================
# Helper MLP for correlation networks
# =============================================================================
class CorrelationMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64) -> None:
        super(CorrelationMLP, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1)
    
    def forward(self, pair: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(pair))
        x = self.fc2(x)
        return torch.tanh(x)

# =============================================================================
# VAEModel Class
# =============================================================================
class VAEModel(nn.Module):
    def __init__(self, params: dict) -> None:
        super(VAEModel, self).__init__()
        self.input_dim = params.get("input_dim", 10)
        self.task = params.get("task", "time_series")
        self.gru_hidden = CONFIG.training.anomaly_detection.gru_hidden_units
        self.latent_dim = CONFIG.training.anomaly_detection.latent_dimension  # e.g., 3

        self.k_order_val = CONFIG.model.k_order[0]
        self.tree_structure = CONFIG.model.tree_structure  # For now, we only support chain structure (False)

        self.encoder_gru = nn.GRU(input_size=self.input_dim,
                                  hidden_size=self.gru_hidden,
                                  num_layers=1,
                                  batch_first=True)
        self.encoder_fc = nn.Linear(self.gru_hidden, self.latent_dim * 2)

        self.decoder_gru = nn.GRU(input_size=self.latent_dim,
                                  hidden_size=self.gru_hidden,
                                  num_layers=1,
                                  batch_first=True)
        self.decoder_fc = nn.Linear(self.gru_hidden, self.input_dim)

        self.corr_nets = nn.ModuleDict()
        for order in range(1, self.k_order_val + 1):
            key = f"order{order}"
            self.corr_nets[key] = CorrelationMLP(input_dim=2 * self.input_dim, hidden_dim=64)

    def encode(self, x: torch.Tensor) -> (torch.Tensor, torch.Tensor):
        batch_size, seq_len, _ = x.shape
        gru_out, _ = self.encoder_gru(x)  # gru_out: (B, seq_len, gru_hidden)
        latent_params = self.encoder_fc(gru_out)  # (B, seq_len, latent_dim * 2)
        mu, logvar = torch.chunk(latent_params, 2, dim=-1)  # Each of shape (B, seq_len, latent_dim)
        std = torch.exp(0.5 * logvar)
        return mu, std

    def compute_correlations(self, x: torch.Tensor) -> dict:
        batch_size, seq_len, _ = x.shape
        corr_dict = {}
        for order in range(1, self.k_order_val + 1):
            key = f"order{order}"
            x_i = x[:, :seq_len - order, :]       # (B, seq_len - order, input_dim)
            x_j = x[:, order:, :]                   # (B, seq_len - order, input_dim)
            pair = torch.cat([x_i, x_j], dim=-1)
            corr_out = self.corr_nets[key](pair)  # (B, seq_len-order, 1)
            corr_dict[key] = corr_out.squeeze(-1)  # (B, seq_len - order)
        return corr_dict

    def _map_conditional(self, corr_c: torch.Tensor) -> torch.Tensor:
        return corr_c  # Identity mapping; can be replaced with a more sophisticated mapping if needed.

    def _build_local_R(self, corr_dict: dict, start_idx: int, block_size: int, seq_len: int, batch_size: int) -> torch.Tensor:
        device = next(self.parameters()).device
        R = torch.eye(block_size, device=device).unsqueeze(0).repeat(batch_size, 1, 1)  # (B, block_size, block_size)
        for a in range(block_size):
            for b in range(a + 1, block_size):
                order = b - a  # order t needed
                key = f"order{order}"
                # Check index bounds: valid index for this order: start_idx + a must be <= seq_len - order - 1
                if start_idx + a < corr_dict[key].shape[1]:
                    value = corr_dict[key][:, start_idx + a]  # shape (B,)
                else:
                    value = torch.zeros(batch_size, device=device)
                # For orders >=2, apply mapping function
                if order >= 2:
                    value = self._map_conditional(value)
                # Set both symmetric positions
                R[:, a, b] = value
                R[:, b, a] = value
        return R  # shape (B, block_size, block_size)

    def sample_latent(self, mu: torch.Tensor, std: torch.Tensor, correlations: dict) -> torch.Tensor:
        B, N, D = mu.shape
        device = mu.device
        k = self.k_order_val  # number of dependencies
        z = torch.zeros_like(mu)  # (B, N, D)

        for d in range(D):
            eps_initial = torch.randn(B, k, device=device)
            z[:, :k, d] = mu[:, :k, d] + std[:, :k, d] * eps_initial
            for i in range(0, N - k):
                block_size = k + 1
                R_local = self._build_local_R(correlations, start_idx=i, block_size=block_size, seq_len=N, batch_size=B)
                R11 = R_local[:, :k, :k]  # shape (B, k, k)
                R12 = R_local[:, k, :k]   # shape (B, k)

                mu_block = mu[:, i:i+k, d]   # (B, k)
                std_block = std[:, i:i+k, d] # (B, k)
                z_block = z[:, i:i+k, d]     # (B, k)

                error = (z_block - mu_block) / (std_block + 1e-8)  # (B, k)
                R11_inv = torch.inverse(R11 + 1e-6 * torch.eye(k, device=device).unsqueeze(0))
                R12_unsq = R12.unsqueeze(1)  # (B, 1, k)
                error_unsq = error.unsqueeze(2)  # (B, k, 1)
                prod = torch.bmm(torch.bmm(R12_unsq, R11_inv), error_unsq)  # (B, 1, 1)
                prod = prod.squeeze()  # (B)

                mu_next = mu[:, i+k, d] + prod  # (B)
                R12_unsq2 = R12.unsqueeze(1)  # (B, 1, k)
                R12_T = R12.unsqueeze(2)      # (B, k, 1)
                var_factor = 1 - torch.bmm(torch.bmm(R12_unsq2, R11_inv), R12_T).squeeze()  # (B)
                var_factor = torch.clamp(var_factor, min=1e-6, max=1.0)
                std_next = std[:, i+k, d] * torch.sqrt(var_factor)  # (B)

                # Sample new latent value using reparameterization
                eps_next = torch.randn(B, device=device)
                z[:, i+k, d] = mu_next + std_next * eps_next
        return z

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        gru_out, _ = self.decoder_gru(z)
        x_recon = self.decoder_fc(gru_out)
        return x_recon

    def forward(self, x: torch.Tensor) -> (torch.Tensor, (torch.Tensor, torch.Tensor), torch.Tensor):
        mu, std = self.encode(x)  # Each of shape (B, seq_len, latent_dim)
        correlations = self.compute_correlations(x)  # Dict with keys "order1", "order2", ..., each (B, seq_len - order)
        z = self.sample_latent(mu, std, correlations)  # (B, seq_len, latent_dim)
        x_recon = self.decode(z)
        return x_recon, (mu, std), z
