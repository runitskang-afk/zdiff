import torch
import torch.nn as nn

def make_mlp(in_dim, out_dim, hidden=512, act='silu', num_layers=4):
    acts = {
        'relu': nn.ReLU,
        'silu': nn.SiLU,
        'gelu': nn.GELU,
        'tanh': nn.Tanh,
    }
    A = acts.get(act, nn.SiLU)
    layers = [nn.Linear(in_dim, hidden), A()]
    for _ in range(num_layers-2):
        layers += [nn.Linear(hidden, hidden), A()]
    layers += [nn.Linear(hidden, out_dim)]
    return nn.Sequential(*layers)

class WeightEncoder(nn.Module):
    # g(θ) -> z
    def __init__(self, theta_dim, latent_dim=128, hidden=512, act='silu'):
        super().__init__()
        self.net = make_mlp(theta_dim, latent_dim, hidden, act, num_layers=4)
    def forward(self, theta):
        return self.net(theta)

class HyperNet(nn.Module):
    # h(z) -> θ
    def __init__(self, latent_dim=128, theta_dim=100000, hidden=512, act='silu'):
        super().__init__()
        self.net = make_mlp(latent_dim, theta_dim, hidden, act, num_layers=5)
    def forward(self, z):
        return self.net(z)
