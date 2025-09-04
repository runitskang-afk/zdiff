import os, argparse, math
import torch
from torch.utils.data import DataLoader

from dataio.dataset import ThetaSinoDataset
from models.hyper_weight_ae import WeightEncoder  # to compute z from θ
from models.sino_encoder import SinoEncoder
from models.denoiser_mlp_film import ZDenoiser
from diffusion.ddpm import DDPMParams, noise_pred_loss

def load_encoder_from_hyper(hyper_ckpt_path, theta_dim, latent_dim, hidden, device):
    enc = WeightEncoder(theta_dim, latent_dim, hidden).to(device)
    if not os.path.exists(hyper_ckpt_path):
        raise FileNotFoundError(f"Hyper checkpoint not found: {hyper_ckpt_path}")
    state = torch.load(hyper_ckpt_path, map_location=device)
    if "enc" not in state:
        raise KeyError(f"'enc' not found in checkpoint: {hyper_ckpt_path}. Keys: {list(state.keys())}")
    enc.load_state_dict(state["enc"])
    enc.eval()
    for p in enc.parameters():
        p.requires_grad = False
    return enc

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=str, required=True)
    ap.add_argument("--val_root", type=str, required=True)
    ap.add_argument("--save_dir", type=str, default="ckpts/diff")
    ap.add_argument("--latent_dim", type=int, default=128)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--p_uncond", type=float, default=0.1)
    ap.add_argument("--hyper_ckpt", type=str, required=True, help="Path to ckpts/hyper/best.pt from train_hypernet.py")
    ap.add_argument("--sino_out_dim", type=int, default=64, help="Condition embedding dim from SinoEncoder")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr = ThetaSinoDataset(args.data_root)
    va = ThetaSinoDataset(args.val_root)

    theta_dim = tr[0][0].numel()

    # 1) Load and FREEZE pre-trained WeightEncoder from HyperNet checkpoint
    enc = load_encoder_from_hyper(args.hyper_ckpt, theta_dim, args.latent_dim, args.hidden, device)

    # 2) Build conditional encoders and denoiser
    sino_enc = SinoEncoder(out_dim=args.sino_out_dim).to(device)
    cond_dim = args.sino_out_dim  # extend if you append geometry tokens
    denoiser = ZDenoiser(z_dim=args.latent_dim, cond_dim=cond_dim, hidden=args.hidden).to(device)
    ddpm = DDPMParams(timesteps=1000, beta_start=1e-4, beta_end=0.02, device=device)

    # 3) Optimizer EXCLUDES enc (it's frozen)
    opt = torch.optim.AdamW(list(denoiser.parameters()) + list(sino_enc.parameters()), lr=args.lr)

    def loop(dl, train=True):
        if train:
            denoiser.train(); sino_enc.train()  # enc stays in eval mode
        else:
            denoiser.eval(); sino_enc.eval()

        loss_sum = 0.0
        for theta, sino, geom in dl:
            theta = theta.to(device)
            sino = sino.to(device)
            with torch.no_grad():
                z = enc(theta)  # fixed mapping θ->z
            cond = sino_enc(sino, None)  # geometry tokens can be concatenated inside SinoEncoder
            loss = noise_pred_loss(denoiser, ddpm, z, cond, p_uncond=args.p_uncond)
            if train:
                opt.zero_grad()
                loss.backward()
                opt.step()
            loss_sum += loss.item() * theta.size(0)
        return loss_sum / len(dl.dataset)

    tr_loader = DataLoader(tr, batch_size=args.batch_size, shuffle=True, num_workers=0)
    va_loader = DataLoader(va, batch_size=args.batch_size, shuffle=False, num_workers=0)

    best = math.inf
    os.makedirs(args.save_dir, exist_ok=True)
    for ep in range(1, args.epochs+1):
        tl = loop(tr_loader, train=True)
        vl = loop(va_loader, train=False)
        print(f"[epoch {ep}] train {tl:.6f} | val {vl:.6f}")
        if vl < best:
            best = vl
            torch.save({
                "denoiser": denoiser.state_dict(),
                "sino_enc": sino_enc.state_dict(),
                "meta": {"latent_dim": args.latent_dim, "sino_out_dim": args.sino_out_dim, "theta_dim": int(theta_dim)}
            }, os.path.join(args.save_dir, "best.pt"))
            print("[save] best.pt")

if __name__ == "__main__":
    main()
