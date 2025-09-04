# models/siren.py
import numpy as np
import torch
from torch import nn

__all__ = ["SineLayer", "Siren"]

class SineLayer(nn.Module):
    """
    SIREN의 기본 Sine layer.
    - is_first=True일 때는 입력 차원에 기반한 균일 초기화
    - 그 외에는 omega_0를 고려한 SIREN 권장 초기화
    """
    def __init__(self, in_features, out_features, is_first: bool = False, omega_0: float = 30.0):
        super().__init__()
        self.omega_0 = omega_0
        self.linear = nn.Linear(in_features, out_features)
        self.init_weights(is_first)

    def init_weights(self, is_first: bool):
        with torch.no_grad():
            if is_first:
                # 첫 레이어는 입력 차원 기반 균일 초기화
                self.linear.weight.uniform_(-1 / self.linear.in_features, 1 / self.linear.in_features)
            else:
                # SIREN 권장 초기화
                bound = np.sqrt(6 / self.linear.in_features) / self.omega_0
                self.linear.weight.uniform_(-bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(self.omega_0 * self.linear(x))


class Siren(nn.Module):
    """
    SIREN 네트워크.
    기존 코드와 동일하게 forward가 (out, coords)를 반환합니다.
    - drop-in 호환을 위해 forward 기본 동작은 coords에 grad를 켭니다(requires_grad=True).
    - 추론 시엔 forward(..., requires_grad=False)로 호출하면 편합니다.
    """
    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        hidden_layers: int,
        out_features: int,
        outermost_linear: bool = True,
        first_omega_0: float = 30.0,
        hidden_omega_0: float = 30.0,
    ):
        super().__init__()
        layers = [SineLayer(in_features, hidden_features, is_first=True, omega_0=first_omega_0)]
        for _ in range(hidden_layers):
            layers.append(SineLayer(hidden_features, hidden_features, omega_0=hidden_omega_0))

        if outermost_linear:
            final_linear = nn.Linear(hidden_features, out_features)
            with torch.no_grad():
                bound = np.sqrt(6 / hidden_features) / hidden_omega_0
                final_linear.weight.uniform_(-bound, bound)
            layers.append(final_linear)
        else:
            layers.append(SineLayer(hidden_features, out_features, omega_0=hidden_omega_0))

        self.net = nn.Sequential(*layers)

    def forward(
        self,
        coords: torch.Tensor,
        *,
        requires_grad: bool = True,
        clone: bool = True,
    ):
        # 기본값은 기존 코드와 동일한 동작 (grad 켜짐)
        if clone:
            coords = coords.clone()
        coords = coords.detach().requires_grad_(requires_grad)
        return self.net(coords), coords


# 기존 코드와의 호환성을 위한 래퍼 클래스
class SIRENINR(nn.Module):
    """
    기존 코드와의 호환성을 위한 SIREN 래퍼.
    기존 SIRENINR과 동일한 인터페이스를 제공합니다.
    """
    def __init__(self, in_dim=2, hidden=256, layers=5, out_dim=1, w0=30.0):
        super().__init__()
        # 기존 체크포인트와 호환되도록 직접 레이어 구성
        layers_list = [SineLayer(in_dim, hidden, is_first=True, omega_0=w0)]
        for _ in range(layers):
            layers_list.append(SineLayer(hidden, hidden, omega_0=w0))
        
        # 마지막 레이어
        final_linear = nn.Linear(hidden, out_dim)
        with torch.no_grad():
            bound = np.sqrt(6 / hidden) / w0
            final_linear.weight.uniform_(-bound, bound)
        layers_list.append(final_linear)
        
        self.net = nn.Sequential(*layers_list)
    
    def forward(self, coords):
        # coords: [..., 2] normalized to [-1,1]
        # 기존 코드와 동일하게 coords만 반환 (grad는 켜진 상태)
        return self.net(coords)


def flatten_inr_params(model: nn.Module):
    """
    Flatten all parameters to a single vector θ (requires no tied params).
    새로운 SIREN 구조와 호환됩니다.
    """
    with torch.no_grad():
        vec = torch.cat([p.detach().flatten() for p in model.parameters()])
    return vec


def assign_flat_params(model: nn.Module, theta: torch.Tensor):
    """
    Assign θ vector back to model parameters (in-place).
    새로운 SIREN 구조와 호환됩니다.
    """
    offset = 0
    with torch.no_grad():
        for p in model.parameters():
            n = p.numel()
            p.copy_(theta[offset:offset+n].view_as(p))
            offset += n
    assert offset == theta.numel(), "θ length mismatch"
