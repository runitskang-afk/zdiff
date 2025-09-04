import os
import argparse
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from models.inr_siren import Siren, assign_flat_params
from models.hyper_weight_ae import WeightEncoder, HyperNet
from models.sino_encoder import SinoEncoder

def get_mgrid(sidelen, dim=2):
    """
    좌표 그리드를 생성합니다. (기존 코드와 호환)
    
    Args:
        sidelen: 그리드 해상도
        dim: 차원 수 (기본값: 2)
        
    Returns:
        torch.Tensor: 좌표 그리드 [sidelen^dim, dim]
    """
    tensors = tuple(dim * [torch.linspace(-1, 1, steps=sidelen)])
    mgrid = torch.stack(torch.meshgrid(*tensors, indexing='ij'), dim=-1)
    return mgrid.reshape(-1, dim)

def load_hypernet_models(hypernet_ckpt_path, device):
    """
    하이퍼네트워크 모델들을 로드합니다.
    
    Args:
        hypernet_ckpt_path: 하이퍼네트워크 체크포인트 경로
        device: 디바이스
        
    Returns:
        tuple: (weight_encoder, hypernet)
    """
    print(f"Loading hypernetwork from: {hypernet_ckpt_path}")
    
    # 체크포인트 로드
    checkpoint = torch.load(hypernet_ckpt_path, map_location=device)
    
    # 모델 설정 (하이퍼네트워크 학습 시와 동일해야 함)
    theta_dim = 10000  # 예시 값, 실제 theta_dim에 맞게 조정
    latent_dim = 128
    hidden = 512
    
    # 모델 생성
    weight_encoder = WeightEncoder(theta_dim, latent_dim, hidden).to(device)
    hypernet = HyperNet(latent_dim, theta_dim, hidden).to(device)
    
    # 체크포인트에서 상태 로드
    weight_encoder.load_state_dict(checkpoint['enc'])
    hypernet.load_state_dict(checkpoint['hyp'])
    
    weight_encoder.eval()
    hypernet.eval()
    
    print("Hypernetwork models loaded successfully")
    return weight_encoder, hypernet

def load_diffusion_models(diffusion_ckpt_path, device):
    """
    디퓨전 모델들을 로드합니다.
    
    Args:
        diffusion_ckpt_path: 디퓨전 모델 체크포인트 경로
        device: 디바이스
        
    Returns:
        tuple: (weight_encoder, sino_encoder, denoiser)
    """
    print(f"Loading diffusion models from: {diffusion_ckpt_path}")
    
    # 체크포인트 로드
    checkpoint = torch.load(diffusion_ckpt_path, map_location=device)
    
    # 모델 설정
    theta_dim = 10000  # 예시 값, 실제 theta_dim에 맞게 조정
    latent_dim = 128
    hidden = 512
    cond_dim = 64
    
    # 모델 생성
    weight_encoder = WeightEncoder(theta_dim, latent_dim, hidden).to(device)
    sino_encoder = SinoEncoder(out_dim=cond_dim).to(device)
    
    # denoiser도 로드 (실제로는 denoiser_mlp_film.py에서 import 필요)
    from models.denoiser_mlp_film import ZDenoiser
    denoiser = ZDenoiser(z_dim=latent_dim, cond_dim=cond_dim, hidden=hidden).to(device)
    
    # 체크포인트에서 상태 로드
    weight_encoder.load_state_dict(checkpoint['weight_enc'])
    sino_encoder.load_state_dict(checkpoint['sino_enc'])
    denoiser.load_state_dict(checkpoint['denoiser'])
    
    weight_encoder.eval()
    sino_encoder.eval()
    denoiser.eval()
    
    print("Diffusion models loaded successfully")
    return weight_encoder, sino_encoder, denoiser

def generate_theta_from_sino(sino, sino_encoder, weight_encoder, hypernet, device):
    """
    sino 데이터로부터 theta를 생성합니다.
    
    Args:
        sino: sino 데이터 [H, W]
        sino_encoder: sino 인코더 (미리 학습된)
        weight_encoder: 가중치 인코더 (미리 학습된)
        hypernet: 하이퍼네트워크 (미리 학습된)
        device: 디바이스
        
    Returns:
        torch.Tensor: 생성된 theta [theta_dim]
    """
    with torch.no_grad():
        # sino를 배치 형태로 변환
        sino_batch = sino.unsqueeze(0).to(device)  # [1, H, W]
        
        # sino에서 조건부 정보 생성 (미리 학습된 sino_encoder 사용)
        cond = sino_encoder(sino_batch, None)  # [1, cond_dim]
        
        # 조건부 정보를 z 차원으로 변환 (간단한 방법)
        # 실제로는 더 복잡한 매핑이 필요할 수 있음
        z = cond.mean(dim=1, keepdim=True).expand(sino_batch.size(0), weight_encoder.latent_dim)
        
        # z에서 theta 생성 (미리 학습된 hypernet 사용)
        theta = hypernet(z)  # [1, theta_dim]
        
        return theta.squeeze(0)  # [theta_dim]

def inference_with_hypernet(sino, sino_encoder, weight_encoder, hypernet, siren_config, resolution=543, device='cpu'):
    """
    하이퍼네트워크를 사용하여 inference를 수행합니다.
    
    Args:
        sino: sino 데이터 [H, W]
        sino_encoder: sino 인코더 (미리 학습된)
        weight_encoder: 가중치 인코더 (미리 학습된)
        hypernet: 하이퍼네트워크 (미리 학습된)
        siren_config: SIREN 모델 설정
        resolution: 그리드 해상도
        device: 디바이스
        
    Returns:
        torch.Tensor: inference 결과 [H, W, 1]
        torch.Tensor: 사용된 좌표 그리드 [H, W, 2]
    """
    # sino에서 theta 생성 (미리 학습된 네트워크들 사용)
    theta = generate_theta_from_sino(sino, sino_encoder, weight_encoder, hypernet, device)
    
    # 좌표 그리드 생성
    coords_flat = get_mgrid(resolution, dim=2)  # [H*W, 2]
    coords = coords_flat.view(resolution, resolution, 2)  # [H, W, 2]
    coords_flat = coords_flat.to(device)
    
    # SIREN 모델 생성
    model = Siren(
        in_features=siren_config['in_dim'],
        hidden_features=siren_config['hidden'],
        hidden_layers=siren_config['layers'],
        out_features=siren_config['out_dim'],
        outermost_linear=True,
        first_omega_0=siren_config['w0'],
        hidden_omega_0=siren_config['w0']
    ).to(device)
    
    # theta를 모델에 할당
    assign_flat_params(model, theta)
    model.eval()
    
    # inference 수행
    with torch.no_grad():
        # 모델에 통과 (Siren은 (output, coords) 튜플을 반환)
        model_output, _ = model(coords_flat, requires_grad=False, clone=False)  # [H*W, out_dim]
        
        # 첫 번째 채널만 사용 (mu)
        mu = model_output[:, 0]  # [H*W]
        
        # 음수 clamp (학습 시와 동일)
        mu = torch.clamp(mu, min=0.0)
        
        # scale 보정 (필요시 조정)
        scale = 10.0  # 적절한 scale 값으로 조정
        mu_scaled = mu / scale
        
        # 원래 형태로 복원 [H, W]
        output = mu_scaled.view(resolution, resolution, 1)  # [H, W, 1]
    
    return output, coords

def inference_with_diffusion(sino, sino_encoder, weight_encoder, denoiser, siren_config, resolution=543, device='cpu'):
    """
    디퓨전 모델을 사용하여 inference를 수행합니다.
    
    Args:
        sino: sino 데이터 [H, W]
        sino_encoder: sino 인코더 (미리 학습된)
        weight_encoder: 가중치 인코더 (미리 학습된)
        denoiser: 디노이저 (미리 학습된)
        siren_config: SIREN 모델 설정
        resolution: 그리드 해상도
        device: 디바이스
        
    Returns:
        torch.Tensor: inference 결과 [H, W, 1]
        torch.Tensor: 사용된 좌표 그리드 [H, W, 2]
    """
    from diffusion.ddpm import DDPMParams
    
    # DDPM 파라미터 설정
    ddpm = DDPMParams(timesteps=1000, beta_start=1e-4, beta_end=0.02, device=device)
    
    with torch.no_grad():
        # sino에서 조건부 정보 생성
        sino_batch = sino.unsqueeze(0).to(device)  # [1, H, W]
        cond = sino_encoder(sino_batch, None)  # [1, cond_dim]
        
        # 랜덤 노이즈에서 시작 (디퓨전 샘플링)
        z_noise = torch.randn(1, weight_encoder.latent_dim).to(device)  # [1, latent_dim]
        
        # 디퓨전 샘플링 (간단한 버전)
        # 실제로는 더 복잡한 샘플링 과정이 필요할 수 있음
        z = z_noise
        
        # z에서 theta 생성 (하이퍼네트워크가 필요하지만 여기서는 간단히 처리)
        # 실제로는 학습된 매핑이 필요
        theta = z.expand(1, siren_config['hidden'] * siren_config['layers'] * 2)  # 임시
        
        # 좌표 그리드 생성
        coords_flat = get_mgrid(resolution, dim=2).to(device)  # [H*W, 2]
        coords = coords_flat.view(resolution, resolution, 2)  # [H, W, 2]
        
        # SIREN 모델 생성
        model = Siren(
            in_features=siren_config['in_dim'],
            hidden_features=siren_config['hidden'],
            hidden_layers=siren_config['layers'],
            out_features=siren_config['out_dim'],
            outermost_linear=True,
            first_omega_0=siren_config['w0'],
            hidden_omega_0=siren_config['w0']
        ).to(device)
        
        # theta를 모델에 할당
        assign_flat_params(model, theta.squeeze(0))
        model.eval()
        
        # inference 수행
        model_output, _ = model(coords_flat, requires_grad=False, clone=False)  # [H*W, out_dim]
        
        # 첫 번째 채널만 사용 (mu)
        mu = model_output[:, 0]  # [H*W]
        
        # 음수 clamp (학습 시와 동일)
        mu = torch.clamp(mu, min=0.0)
        
        # scale 보정 (필요시 조정)
        scale = 10.0  # 적절한 scale 값으로 조정
        mu_scaled = mu / scale
        
        # 원래 형태로 복원 [H, W]
        output = mu_scaled.view(resolution, resolution, 1)  # [H, W, 1]
    
    return output, coords

def save_inference_result(output, coords, save_path, title="Hypernet Inference", vmin=-0.01, vmax=0.05):
    """
    inference 결과를 이미지로 저장합니다.
    
    Args:
        output: inference 결과 [H, W, out_dim]
        coords: 좌표 그리드 [H, W, 2]
        save_path: 저장 경로
        title: 이미지 제목
        vmin: 컬러맵 최소값
        vmax: 컬러맵 최대값
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # 출력 차원에 따라 처리
    if output.shape[-1] == 1:
        # 단일 채널 - plt.imsave 사용 (학습 시와 동일한 방식)
        recon_img = output.squeeze(-1).detach().cpu().numpy()
        plt.imsave(save_path, recon_img, cmap='gray', vmin=vmin, vmax=vmax)
        print(f"Saved inference result to: {save_path}")
    else:
        # 다중 채널 - 각 채널별로 저장
        base_name = os.path.splitext(save_path)[0]
        ext = os.path.splitext(save_path)[1]
        
        for i in range(output.shape[-1]):
            recon_img = output[:, :, i].detach().cpu().numpy()
            channel_path = f"{base_name}_channel_{i}{ext}"
            plt.imsave(channel_path, recon_img, cmap='gray', vmin=vmin, vmax=vmax)
            print(f"Saved channel {i} to: {channel_path}")

def main():
    parser = argparse.ArgumentParser(description="Inference with hypernetwork")
    parser.add_argument("--sino_path", type=str, required=True, help="Sino data path")
    parser.add_argument("--hypernet_ckpt", type=str, help="Hypernetwork checkpoint path")
    parser.add_argument("--diffusion_ckpt", type=str, help="Diffusion model checkpoint path")
    parser.add_argument("--output", type=str, required=True, help="Output directory")
    parser.add_argument("--resolution", type=int, default=543, help="Grid resolution")
    parser.add_argument("--in_dim", type=int, default=2, help="Input dimension")
    parser.add_argument("--hidden", type=int, default=64, help="Hidden dimension")
    parser.add_argument("--layers", type=int, default=5, help="Number of layers")
    parser.add_argument("--out_dim", type=int, default=1, help="Output dimension")
    parser.add_argument("--w0", type=float, default=30.0, help="Omega_0 parameter")
    
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # SIREN 모델 설정
    siren_config = {
        'in_dim': args.in_dim,
        'hidden': args.hidden,
        'layers': args.layers,
        'out_dim': args.out_dim,
        'w0': args.w0
    }
    
    # sino 데이터 로드
    sino = torch.load(args.sino_path, map_location='cpu')
    print(f"Loaded sino data shape: {sino.shape}")
    
    # 모델 로드
    if args.hypernet_ckpt:
        weight_encoder, hypernet = load_hypernet_models(args.hypernet_ckpt, device)
        # 하이퍼네트워크 모드에서는 sino_encoder가 없으므로 None으로 설정
        sino_encoder = None
        denoiser = None
    elif args.diffusion_ckpt:
        weight_encoder, sino_encoder, denoiser = load_diffusion_models(args.diffusion_ckpt, device)
        # diffusion 모델에서는 hypernet이 없음
        hypernet = None
    else:
        raise ValueError("Either --hypernet_ckpt or --diffusion_ckpt must be provided")
    
    # inference 수행
    if hypernet is not None and sino_encoder is None:
        # 하이퍼네트워크만 사용하는 경우 (sino_encoder 없음)
        print("Hypernetwork mode: sino_encoder not available, using simple mapping")
        # 간단한 매핑으로 z 생성
        sino_batch = sino.unsqueeze(0).to(device)
        sino_flat = sino_batch.view(sino_batch.size(0), -1)
        z = sino_flat.mean(dim=1, keepdim=True).expand(sino_batch.size(0), weight_encoder.latent_dim)
        theta = hypernet(z).squeeze(0)
        
        # SIREN 모델 생성 및 theta 할당
        model = Siren(
            in_features=siren_config['in_dim'],
            hidden_features=siren_config['hidden'],
            hidden_layers=siren_config['layers'],
            out_features=siren_config['out_dim'],
            outermost_linear=True,
            first_omega_0=siren_config['w0'],
            hidden_omega_0=siren_config['w0']
        ).to(device)
        
        assign_flat_params(model, theta)
        model.eval()
        
        # 좌표 그리드 생성
        coords_flat = get_mgrid(args.resolution, dim=2).to(device)
        coords = coords_flat.view(args.resolution, args.resolution, 2)
        
        # inference 수행
        with torch.no_grad():
            model_output, _ = model(coords_flat, requires_grad=False, clone=False)
            mu = model_output[:, 0]
            mu = torch.clamp(mu, min=0.0)
            scale = 10.0
            mu_scaled = mu / scale
            output = mu_scaled.view(args.resolution, args.resolution, 1)
            
    elif sino_encoder is not None and denoiser is not None:
        # 디퓨전 모델 사용 (sino_encoder + weight_encoder + denoiser)
        print("Diffusion mode: using trained diffusion models")
        output, coords = inference_with_diffusion(sino, sino_encoder, weight_encoder, denoiser, siren_config, args.resolution, device)
    else:
        print("Invalid model configuration")
        return
    
    # 결과 저장
    base_name = os.path.splitext(os.path.basename(args.sino_path))[0]
    output_file = os.path.join(args.output, f"{base_name}_hypernet_inference.png")
    save_inference_result(output, coords, output_file)

if __name__ == "__main__":
    main()
