import os, argparse, json
import torch
from models.hyper_weight_ae import WeightEncoder, HyperNet
from models.sino_encoder import SinoEncoder
from models.denoiser_mlp_film import ZDenoiser
from diffusion.ddpm import DDPMParams, ddim_sample
from ops.radon_ops import get_radon_backend

def load_ckpt(path):
    return torch.load(path, map_location="cpu")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sino", type=str, required=True)
    ap.add_argument("--meta", type=str, required=False, default=None)
    ap.add_argument("--hyper", type=str, required=True)
    ap.add_argument("--diff", type=str, required=True)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--eta", type=float, default=0.0)
    ap.add_argument("--cfg_scale", type=float, default=2.0)
    ap.add_argument("--latent_dim", type=int, default=128)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--refine_steps", type=int, default=200)
    ap.add_argument("--refine_lr", type=float, default=1e-3)
    ap.add_argument("--out", type=str, default="theta_star.pt")
    ap.add_argument("--radon_kind", type=str, default="dummy")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sino = torch.load(args.sino).float()
    if sino.dim() == 2: sino = sino.unsqueeze(0)
    sino = sino.unsqueeze(0).to(device)  # [1,1,H,W]

    geom_tokens = None
    if args.meta and os.path.exists(args.meta):
        meta = json.load(open(args.meta, "r", encoding="utf-8"))
        if "geom_tokens" in meta:
            g = torch.tensor(meta["geom_tokens"], dtype=torch.float32, device=device).unsqueeze(0)
            geom_tokens = g

    diff_ckpt = load_ckpt(args.diff)
    hyper_ckpt = load_ckpt(args.hyper)

    # Build diffusion modules
    denoiser = ZDenoiser(z_dim=args.latent_dim, cond_dim=64, hidden=args.hidden).to(device)
    sino_enc = SinoEncoder(out_dim=64).to(device)
    denoiser.load_state_dict(diff_ckpt["denoiser"])
    sino_enc.load_state_dict(diff_ckpt["sino_enc"])

    # HyperNet
    hyp = HyperNet(latent_dim=args.latent_dim, theta_dim=1, hidden=args.hidden).to(device)
    try:
        hyp.load_state_dict(hyper_ckpt["hyp"])
    except RuntimeError as e:
        print("[error] Could not load HyperNet. Ensure latent_dim/hidden/theta_dim match. Error:\n", e)
        return

    with torch.no_grad():
        z_dummy = torch.zeros(1, args.latent_dim, device=device)
        theta_dummy = hyp(z_dummy)
        theta_dim = theta_dummy.shape[-1]
    print("[info] inferred theta_dim:", theta_dim)

    ddpm = DDPMParams(device=device)
    cond = sino_enc(sino, geom_tokens)
    cond_u = torch.zeros_like(cond)

    # Sample z* with DDIM + CFG
    with torch.no_grad():
        z_star = ddim_sample(denoiser, ddpm, (1, args.latent_dim), cond, steps=args.steps, eta=args.eta,
                             cfg_scale=args.cfg_scale, cond_uncond=cond_u)
        theta_star = hyp(z_star).squeeze(0).cpu()

    # Optional refinement (placeholder)
    if args.refine_steps > 0:
        theta_star = theta_star.clone().to(device).requires_grad_(True)
        opt = torch.optim.Adam([theta_star], lr=args.refine_lr)
        radon = get_radon_backend(args.radon_kind)

        for it in range(args.refine_steps):
            opt.zero_grad()
            loss = (sino.mean() - sino).pow(2).mean()  # placeholder
            loss.backward()
            opt.step()
            if (it+1) % 50 == 0:
                print(f"[refine] step {it+1}/{args.refine_steps}, loss={loss.item():.6f}")
        theta_star = theta_star.detach().cpu()

    torch.save(theta_star, args.out)
    print("[done] saved:", args.out)

if __name__ == "__main__":
    main()
