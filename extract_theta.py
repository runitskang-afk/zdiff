import os
import argparse
import torch
import torch.nn as nn
from models.inr_siren import Siren, flatten_inr_params

def extract_theta_from_checkpoint(checkpoint_path, output_path, model_config=None):
    """
    체크포인트 파일에서 모델을 로드하고 flatten된 theta를 추출합니다.
    
    Args:
        checkpoint_path: 로드할 .pt 파일 경로
        output_path: theta를 저장할 .pt 파일 경로
        model_config: 모델 설정 딕셔너리 (선택사항)
    """
    print(f"Loading checkpoint from: {checkpoint_path}")
    
    # 체크포인트 로드
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    # 모델 설정 (기본값)
    if model_config is None:
        model_config = {
            'in_dim': 2,
            'hidden': 64,
            'layers': 5,
            'out_dim': 1,
            'w0': 30.0
        }
    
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
    
    # 체크포인트에서 모델 상태 로드
    if 'model' in checkpoint:
        model.load_state_dict(checkpoint['model'])
    elif 'state_dict' in checkpoint:
        model.load_state_dict(checkpoint['state_dict'])
    else:
        # 체크포인트 자체가 state_dict인 경우
        model.load_state_dict(checkpoint)
    
    # 모델을 평가 모드로 설정
    model.eval()
    
    # flatten된 theta 추출
    with torch.no_grad():
        theta = flatten_inr_params(model)
    
    print(f"Extracted theta shape: {theta.shape}")
    print(f"Total parameters: {theta.numel()}")
    
    # theta 저장
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    torch.save(theta, output_path)
    print(f"Saved theta to: {output_path}")
    
    return theta

def extract_theta_from_model_file(model_path, output_path, model_config=None):
    """
    모델 파일에서 직접 theta를 추출합니다.
    
    Args:
        model_path: 모델 .pt 파일 경로
        output_path: theta를 저장할 .pt 파일 경로
        model_config: 모델 설정 딕셔너리 (선택사항)
    """
    print(f"Loading model from: {model_path}")
    
    # 모델 설정 (기본값)
    if model_config is None:
        model_config = {
            'in_dim': 2,
            'hidden': 64,
            'layers': 5,
            'out_dim': 1,
            'w0': 30.0
        }
    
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
    
    # 모델 상태 로드
    model.load_state_dict(torch.load(model_path, map_location='cpu'))
    model.eval()
    
    # flatten된 theta 추출
    with torch.no_grad():
        theta = flatten_inr_params(model)
    
    print(f"Extracted theta shape: {theta.shape}")
    print(f"Total parameters: {theta.numel()}")
    
    # theta 저장
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    torch.save(theta, output_path)
    print(f"Saved theta to: {output_path}")
    
    return theta

def batch_extract_theta(input_dir, output_dir, model_config=None, file_pattern="*.pt"):
    """
    디렉토리 내의 모든 .pt 파일에서 theta를 추출합니다.
    
    Args:
        input_dir: 입력 디렉토리
        output_dir: 출력 디렉토리
        model_config: 모델 설정 딕셔너리
        file_pattern: 파일 패턴 (기본값: "*.pt")
    """
    import glob
    
    # 입력 디렉토리에서 .pt 파일 찾기
    pt_files = glob.glob(os.path.join(input_dir, file_pattern))
    
    if not pt_files:
        print(f"No .pt files found in {input_dir}")
        return
    
    print(f"Found {len(pt_files)} .pt files")
    
    for pt_file in pt_files:
        # 출력 파일명 생성
        base_name = os.path.splitext(os.path.basename(pt_file))[0]
        output_file = os.path.join(output_dir, f"{base_name}_theta.pt")
        
        try:
            # theta 추출 시도
            extract_theta_from_checkpoint(pt_file, output_file, model_config)
            
        except Exception as e:
            print(f"Error processing {pt_file}: {e}")
            continue

def main():
    parser = argparse.ArgumentParser(description="Extract flattened theta from model checkpoints")
    parser.add_argument("--input", type=str, required=True, help="Input .pt file or directory")
    parser.add_argument("--output", type=str, required=True, help="Output .pt file or directory")
    parser.add_argument("--batch", action="store_true", help="Process all .pt files in input directory")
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
    
    if args.batch:
        # 배치 처리
        batch_extract_theta(args.input, args.output, model_config)
    else:
        # 단일 파일 처리
        if os.path.isdir(args.input):
            print("Input is a directory. Use --batch flag for batch processing.")
            return
        
        extract_theta_from_checkpoint(args.input, args.output, model_config)

if __name__ == "__main__":
    main()
