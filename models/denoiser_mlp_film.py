import torch
import torch.nn as nn

class FiLM(nn.Module):
    def __init__(self, cond_dim, hidden):
        super().__init__()
        self.to_gamma = nn.Linear(cond_dim, hidden)
        self.to_beta  = nn.Linear(cond_dim, hidden)
    def forward(self, h, cond):
        gamma = self.to_gamma(cond)
        beta  = self.to_beta(cond)
        return h * (1 + gamma) + beta

class ZDenoiser(nn.Module):
    """
    Predict noise εθ(z_t, t, cond) for DDPM on latent vectors.
    """
    def __init__(self, z_dim=128, cond_dim=128, hidden=512, layers=6):
        super().__init__()
        self.embed_t = nn.Embedding(1024, hidden)  # naive timestep embedding
        self.inp = nn.Linear(z_dim, hidden)
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.SiLU(), nn.Linear(hidden, hidden)) for _ in range(layers-2)
        ])
        self.film = FiLM(cond_dim, hidden)
        self.out = nn.Sequential(nn.SiLU(), nn.Linear(hidden, z_dim))
    def forward(self, zt, t, cond):
        # t: [B] int64 timesteps in [0, 999]
        h = self.inp(zt) + self.embed_t(t)
        for blk in self.blocks:
            h = blk(h)
            h = self.film(h, cond)
        return self.out(h)
