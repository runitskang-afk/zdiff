import torch
import torch.nn.functional as F

class DDPMParams:
    def __init__(self, timesteps=1000, beta_start=1e-4, beta_end=0.02, device='cpu'):
        self.T = timesteps
        self.device = device
        beta = torch.linspace(beta_start, beta_end, timesteps, device=device)
        alpha = 1.0 - beta
        alpha_bar = torch.cumprod(alpha, dim=0)
        self.beta = beta
        self.alpha = alpha
        self.alpha_bar = alpha_bar

def noise_pred_loss(denoiser, ddpm, z0, cond, p_uncond=0.1):
    """
    Standard ε-prediction loss with classifier-free guidance training.
    Randomly drop conditioning with prob p_uncond.
    """
    B = z0.size(0)
    device = z0.device
    t = torch.randint(0, ddpm.T, (B,), device=device, dtype=torch.long)
    eps = torch.randn_like(z0)
    a_bar = ddpm.alpha_bar[t].view(B, 1)
    zt = (a_bar.sqrt()) * z0 + (1 - a_bar).sqrt() * eps

    # Drop cond
    if p_uncond > 0.0:
        mask = (torch.rand(B, device=device) < p_uncond).float().view(B, 1)
        cond_dropped = torch.zeros_like(cond)
        cond = cond * (1 - mask) + cond_dropped * mask

    eps_pred = denoiser(zt, t, cond)
    return F.mse_loss(eps_pred, eps)

@torch.no_grad()
def ddim_sample(denoiser, ddpm, shape, cond, steps=20, eta=0.0, cfg_scale=2.0, cond_uncond=None):
    """
    DDIM sampling on latent vectors.
    - shape: (B, z_dim)
    - cond: [B, cond_dim] conditioning
    - cond_uncond: [B, cond_dim] unconditional conditioning (usually zeros)
    """
    device = cond.device
    T = ddpm.T
    import numpy as np
    ts = np.linspace(0, T-1, steps, dtype=int)[::-1].copy()  # descending
    tlist = torch.tensor(ts, device=device, dtype=torch.long)

    z = torch.randn(*shape, device=device)
    for i, t in enumerate(tlist):
        t_ = t.repeat(shape[0])
        a_bar = ddpm.alpha_bar[t]
        a = ddpm.alpha[t]
        eps_c = denoiser(z, t_, cond)
        if cond_uncond is not None and cfg_scale != 1.0:
            eps_u = denoiser(z, t_, cond_uncond)
            eps_c = eps_u + cfg_scale * (eps_c - eps_u)

        if i == steps - 1:
            z_prev = z.new_zeros(z.shape)
        else:
            t_next = tlist[i+1]
            a_bar_next = ddpm.alpha_bar[t_next]
            sigma = eta * ((1 - a_bar_next)/(1 - a_bar) * (1 - a_bar / a_bar_next))**0.5
            z_prev = (a_bar_next.sqrt()) * ( (z - (1 - a_bar).sqrt() * eps_c) / a_bar.sqrt() ) \
                     + sigma * torch.randn_like(z)
        z = z_prev
    return z
