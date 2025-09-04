import os
import argparse
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from models.inr_siren import Siren, assign_flat_params

def load_theta(theta_path):
    """
    저장된 theta 파일을 로드합니다.
    
    Args:
        theta_path: theta .pt 파일 경로
        
    Returns:
        torch.Tensor: flatten된 theta 벡터
    """
    print(f"Loading theta from: {theta_path}")
    theta = torch.load(theta_path, map_location='cpu')
    print(f"Loaded theta shape: {theta.shape}")
    return theta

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

def create_coordinate_grid(resolution=543, domain=(-1, 1)):
    """
    좌표 그리드를 생성합니다. (get_mgrid와 호환)
    
    Args:
        resolution: 그리드 해상도 (기본값: 256)
        domain: 좌표 범위 (기본값: (-1, 1))
        
    Returns:
        torch.Tensor: 좌표 그리드 [resolution, resolution, 2]
    """
    # get_mgrid와 동일한 방식으로 생성
    tensors = tuple(2 * [torch.linspace(domain[0], domain[1], steps=resolution)])
    mgrid = torch.stack(torch.meshgrid(*tensors, indexing='ij'), dim=-1)
    return mgrid  # [H, W, 2] 형태로 반환

def inference_with_theta(theta, model_config, coords=None, resolution=543, domain=(-1, 1)):
    """
    flatten된 theta를 사용하여 모델에 inference를 수행합니다.
    
    Args:
        theta: flatten된 theta 벡터
        model_config: 모델 설정 딕셔너리
        coords: 좌표 그리드 (None이면 자동 생성)
        resolution: 그리드 해상도
        domain: 좌표 범위
        
    Returns:
        torch.Tensor: inference 결과 [H, W, out_dim]
        torch.Tensor: 사용된 좌표 그리드 [H, W, 2]
    """
    # 좌표 그리드 생성
    if coords is None:
        # get_mgrid를 사용하여 좌표 생성
        coords_flat = get_mgrid(resolution, dim=2)  # [H*W, 2]
        # 원래 형태로 변환 [H, W, 2]
        coords = coords_flat.view(resolution, resolution, 2)
    else:
        # 기존 좌표를 사용하는 경우
        coords_flat = coords.view(-1, coords.shape[-1])
    
    # SIREN 모델 생성
    model = Siren(
        in_features=model_config['in_dim'],
        hidden_features=model_config['hidden'],
        hidden_layers=model_config['layers'],
        out_features=model_config['out_dim'],
        outermost_linear=True,
        first_omega_0=model_config['w0'],
        hidden_omega_0=model_config['w0']
    )
    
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

def save_inference_result(output, coords, save_path, title="SIREN Inference", vmin=-0.01, vmax=0.05):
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
        
        # 전체 채널을 하나의 이미지로도 저장 (subplot)
        fig, axes = plt.subplots(1, output.shape[-1], figsize=(4*output.shape[-1], 4))
        if output.shape[-1] == 1:
            axes = [axes]
        
        for i in range(output.shape[-1]):
            recon_img = output[:, :, i].detach().cpu().numpy()
            im = axes[i].imshow(recon_img, cmap='gray', vmin=vmin, vmax=vmax, origin='lower')
            axes[i].set_title(f'Channel {i}')
            axes[i].set_xlabel('X')
            axes[i].set_ylabel('Y')
            plt.colorbar(im, ax=axes[i])
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved multi-channel plot to: {save_path}")

def compare_theta_inference(theta1_path, theta2_path, model_config, save_path=None):
    """
    두 개의 theta를 사용하여 inference 결과를 비교합니다.
    
    Args:
        theta1_path: 첫 번째 theta 파일 경로
        theta2_path: 두 번째 theta 파일 경로
        model_config: 모델 설정
        save_path: 비교 결과 저장 경로
    """
    # 두 theta 로드
    theta1 = load_theta(theta1_path)
    theta2 = load_theta(theta2_path)
    
    # 동일한 좌표 그리드로 inference
    coords_flat = get_mgrid(256, dim=2)  # [H*W, 2]
    coords = coords_flat.view(256, 256, 2)  # [H, W, 2]
    
    output1, _ = inference_with_theta(theta1, model_config, coords)
    output2, _ = inference_with_theta(theta2, model_config, coords)
    
    # 차이 계산
    diff = torch.abs(output1 - output2)
    
    # 결과 시각화 및 저장
    if save_path:
        base_name = os.path.splitext(save_path)[0]
        ext = os.path.splitext(save_path)[1]
        
        # 개별 이미지 저장
        img1 = output1.squeeze(-1).numpy()
        img2 = output2.squeeze(-1).numpy()
        diff_img = diff.squeeze(-1).numpy()
        
        plt.imsave(f"{base_name}_theta1{ext}", img1, cmap='gray', vmin=-0.01, vmax=0.05)
        plt.imsave(f"{base_name}_theta2{ext}", img2, cmap='gray', vmin=-0.01, vmax=0.05)
        plt.imsave(f"{base_name}_diff{ext}", diff_img, cmap='hot', vmin=0, vmax=0.01)
        
        print(f"Saved individual images to: {base_name}_theta1{ext}, {base_name}_theta2{ext}, {base_name}_diff{ext}")
        
        # 비교 플롯도 저장
        fig, axes = plt.subplots(2, 2, figsize=(12, 12))
        
        axes[0, 0].imshow(img1, cmap='gray', vmin=-0.01, vmax=0.05, origin='lower')
        axes[0, 0].set_title('Theta 1')
        axes[0, 0].set_xlabel('X')
        axes[0, 0].set_ylabel('Y')
        
        axes[0, 1].imshow(img2, cmap='gray', vmin=-0.01, vmax=0.05, origin='lower')
        axes[0, 1].set_title('Theta 2')
        axes[0, 1].set_xlabel('X')
        axes[0, 1].set_ylabel('Y')
        
        im = axes[1, 0].imshow(diff_img, cmap='hot', vmin=0, vmax=0.01, origin='lower')
        axes[1, 0].set_title('Difference (|Theta1 - Theta2|)')
        axes[1, 0].set_xlabel('X')
        axes[1, 0].set_ylabel('Y')
        plt.colorbar(im, ax=axes[1, 0])
        
        axes[1, 1].hist(diff.flatten().numpy(), bins=50, alpha=0.7)
        axes[1, 1].set_title('Difference Distribution')
        axes[1, 1].set_xlabel('Absolute Difference')
        axes[1, 1].set_ylabel('Frequency')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved comparison plot to: {save_path}")
        plt.close()
    else:
        # 화면에 표시
        fig, axes = plt.subplots(2, 2, figsize=(12, 12))
        
        img1 = output1.squeeze(-1).numpy()
        img2 = output2.squeeze(-1).numpy()
        diff_img = diff.squeeze(-1).numpy()
        
        axes[0, 0].imshow(img1, cmap='gray', vmin=-0.01, vmax=0.05, origin='lower')
        axes[0, 0].set_title('Theta 1')
        axes[0, 0].set_xlabel('X')
        axes[0, 0].set_ylabel('Y')
        
        axes[0, 1].imshow(img2, cmap='gray', vmin=-0.01, vmax=0.05, origin='lower')
        axes[0, 1].set_title('Theta 2')
        axes[0, 1].set_xlabel('X')
        axes[0, 1].set_ylabel('Y')
        
        im = axes[1, 0].imshow(diff_img, cmap='hot', vmin=0, vmax=0.01, origin='lower')
        axes[1, 0].set_title('Difference (|Theta1 - Theta2|)')
        axes[1, 0].set_xlabel('X')
        axes[1, 0].set_ylabel('Y')
        plt.colorbar(im, ax=axes[1, 0])
        
        axes[1, 1].hist(diff.flatten().numpy(), bins=50, alpha=0.7)
        axes[1, 1].set_title('Difference Distribution')
        axes[1, 1].set_xlabel('Absolute Difference')
        axes[1, 1].set_ylabel('Frequency')
        
        plt.tight_layout()
        plt.show()
        plt.close()
    
    return output1, output2, diff

def batch_inference_theta(theta_dir, output_dir, model_config, resolution=256):
    """
    디렉토리 내의 모든 theta 파일에 대해 inference를 수행합니다.
    
    Args:
        theta_dir: theta 파일들이 있는 디렉토리
        output_dir: 결과를 저장할 디렉토리
        model_config: 모델 설정
        resolution: 그리드 해상도
    """
    import glob
    
    # theta 파일 찾기
    theta_files = glob.glob(os.path.join(theta_dir, "*_theta.pt"))
    
    if not theta_files:
        print(f"No theta files found in {theta_dir}")
        return
    
    print(f"Found {len(theta_files)} theta files")
    
    # 좌표 그리드 생성 (모든 파일에 동일하게 사용)
    coords_flat = get_mgrid(resolution, dim=2)  # [H*W, 2]
    coords = coords_flat.view(resolution, resolution, 2)  # [H, W, 2]
    
    for theta_file in theta_files:
        try:
            # theta 로드
            theta = load_theta(theta_file)
            
            # inference 수행
            output, _ = inference_with_theta(theta, model_config, coords)
            
            # 결과 저장
            base_name = os.path.splitext(os.path.basename(theta_file))[0]
            output_file = os.path.join(output_dir, f"{base_name}_inference.png")
            save_inference_result(output, coords, output_file, f"Inference: {base_name}")
            
        except Exception as e:
            print(f"Error processing {theta_file}: {e}")
            continue

def main():
    parser = argparse.ArgumentParser(description="Inference with flattened theta")
    parser.add_argument("--theta", type=str, required=True, help="Theta .pt file or directory")
    parser.add_argument("--output", type=str, required=True, help="Output directory")
    parser.add_argument("--batch", action="store_true", help="Process all theta files in directory")
    parser.add_argument("--compare", type=str, help="Second theta file for comparison")
    parser.add_argument("--resolution", type=int, default=543, help="Grid resolution")
    parser.add_argument("--in_dim", type=int, default=2, help="Input dimension")
    parser.add_argument("--hidden", type=int, default=64, help="Hidden dimension")
    parser.add_argument("--layers", type=int, default=5, help="Number of layers")
    parser.add_argument("--out_dim", type=int, default=1, help="Output dimension")
    parser.add_argument("--w0", type=float, default=30.0, help="Omega_0 parameter")
    
    args = parser.parse_args()
    
    # 모델 설정
    model_config = {
        'in_dim': args.in_dim,
        'hidden': args.hidden,
        'layers': args.layers,
        'out_dim': args.out_dim,
        'w0': args.w0
    }
    
    if args.compare:
        # 두 theta 비교
        compare_theta_inference(args.theta, args.compare, model_config, 
                               os.path.join(args.output, "comparison.png"))
    elif args.batch:
        # 배치 처리
        batch_inference_theta(args.theta, args.output, model_config, args.resolution)
    else:
        # 단일 파일 처리
        if os.path.isdir(args.theta):
            print("Input is a directory. Use --batch flag for batch processing.")
            return
        
        # theta 로드 및 inference
        theta = load_theta(args.theta)
        output, coords = inference_with_theta(theta, model_config, resolution=args.resolution)
        
        # 결과 저장
        base_name = os.path.splitext(os.path.basename(args.theta))[0]
        output_file = os.path.join(args.output, f"{base_name}_inference.png")
        save_inference_result(output, coords, output_file)

if __name__ == "__main__":
    main()
