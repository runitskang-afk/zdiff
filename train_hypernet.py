import os, argparse, math
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from configs import HyperCfg
from dataio.dataset import ThetaSinoDataset
from models.hyper_weight_ae import WeightEncoder, HyperNet
from models.sino_encoder import SinoEncoder
from ops.radon_ops import get_radon_backend

def save_ckpt(save_dir, step, enc, hyp, best=False):
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, ("best.pt" if best else f"epoch_{step}.pt"))
    torch.save({
        "enc": enc.state_dict(),
        "hyp": hyp.state_dict(),
    }, path)
    print(f"[save] {path}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=str, required=True)
    ap.add_argument("--val_root", type=str, required=True)
    ap.add_argument("--save_dir", type=str, default="ckpts/hyper")
    ap.add_argument("--latent_dim", type=int, default=128)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch_size", int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--use_data_term", action="store_true")
    ap.add_argument("--data_term_weight", type=float, default=0.1)
    ap.add_argument("--radon_kind", type=str, default="dummy")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr = ThetaSinoDataset(args.data_root)
    va = ThetaSinoDataset(args.val_root)

    theta_dim = tr[0][0].numel()
    enc = WeightEncoder(theta_dim, args.latent_dim, args.hidden).to(device)
    hyp = HyperNet(args.latent_dim, theta_dim, args.hidden).to(device)
    sino_enc = SinoEncoder(out_dim=64).to(device)  # only used if --use_data_term

    opt = torch.optim.AdamW(list(enc.parameters()) + list(hyp.parameters()), lr=args.lr)
    radon = get_radon_backend(args.radon_kind)

    def data_term(theta, sino, geom_tokens):
        # optional projection data-consistency (placeholder; replace with real A(f_theta))
        # Here we don't rebuild INR; we regularize in θ-space very weakly for demo.
        # For real usage, rebuild INR weights and forward-project image -> compare with sino.
        sino_pred = sino.mean()  # dummy
        return (sino_pred - sino).pow(2).mean()

    def loop(dl, train=True):
        if train:
            enc.train(); hyp.train()
        else:
            enc.eval(); hyp.eval()
        loss_sum = 0.0
        for theta, sino, geom in dl:
            theta = theta.to(device)
            sino = sino.to(device)
            z = enc(theta)
            theta_hat = hyp(z)
            rec = (theta_hat - theta).pow(2).mean()
            loss = rec
            if args.use_data_term:
                loss += args.data_term_weight * data_term(theta_hat, sino, None)
            if train:
                opt.zero_grad()
                loss.backward()
                opt.step()
            loss_sum += loss.item() * theta.size(0)
        return loss_sum / len(dl.dataset)

    tr_loader = DataLoader(tr, batch_size=args.batch_size, shuffle=True, num_workers=0)
    va_loader = DataLoader(va, batch_size=args.batch_size, shuffle=False, num_workers=0)

    best = math.inf
    for ep in range(1, args.epochs+1):
        tl = loop(tr_loader, train=True)
        vl = loop(va_loader, train=False)
        print(f"[epoch {ep}] train {tl:.6f} | val {vl:.6f}")
        if ep % 5 == 0:
            save_ckpt(args.save_dir, ep, enc, hyp, best=False)
        if vl < best:
            best = vl
            save_ckpt(args.save_dir, ep, enc, hyp, best=True)

if __name__ == "__main__":
    main()
