from dataclasses import dataclass

@dataclass
class HyperCfg:
    latent_dim: int = 128
    hidden: int = 512
    act: str = "silu"
    use_data_term: bool = False
    data_term_weight: float = 0.1
    lr: float = 1e-3
    batch_size: int = 4
    epochs: int = 50
    save_every: int = 5

@dataclass
class DiffusionCfg:
    latent_dim: int = 128
    timesteps: int = 1000
    beta_start: float = 1e-4
    beta_end: float = 0.02
    lr: float = 2e-4
    batch_size: int = 16
    epochs: int = 200
    p_uncond: float = 0.1  # classifier-free guidance drop prob

@dataclass
class SampleCfg:
    steps: int = 20      # DDIM steps
    eta: float = 0.0     # DDIM stochasticity
    cfg_scale: float = 2.0
    refine_steps: int = 200
    refine_lr: float = 1e-3
