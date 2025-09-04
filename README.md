# INR Parameter Generation via Latent z Diffusion + HyperNetwork (Prototype)

This is a **minimal PyTorch scaffold** to implement the "Method 1" pipeline:
- Collect trained INR weights `θ_i` (for images or volumes) → compress to latent `z_i = Enc(θ_i)`
- Train a **HyperNetwork** `h(z) → θ` to reconstruct all INR weights
- Train a **conditional diffusion prior** on `z` conditioned by a **sinogram encoder** `c = Enc_sino(y, geom)`
- At test time, given a target sinogram `y*` (+ geometry tokens), run **DDIM + Classifier-Free Guidance** to sample `z*`
- Decode `θ* = h(z*)` and (optionally) do a short **data-consistency refinement** with a differentiable Radon operator

> This scaffold aims to be **readable** and **easy to extend**, not SOTA or fully optimized.

## Quickstart

### 0) Requirements
- Python 3.9+
- PyTorch 2.1+
- (Optional) [`torch-radon`](https://github.com/matteo-ronchetti/torch-radon) or ODL for differentiable projections

### 1) Prepare data
You need pairs of **INR parameter vectors** and **sinograms**:

```
data/
  train/
    thetas/xxx.pt        # torch.float32, shape [L] (flattened INR weights)
    sinos/xxx.pt         # torch.float32, shape [1,H,W] (or [H,W])
    meta/xxx.json        # optional geometry tokens, scanner params
  val/
    thetas/yyy.pt
    sinos/yyy.pt
    meta/yyy.json
```

- `L` must match `models/inr_siren.py::flatten_inr_params()` output length.
- If you don't have `θ_i` yet, first train your INR on each sample and save its flattened params.

### 2) Train HyperNet + Weight-Encoder (Autoencoder on θ)
```bash
python train_hypernet.py --data_root data/train --val_root data/val \
  --latent_dim 128 --hidden 512 --epochs 50 --save_dir ckpts/hyper
```

This learns:
- `g(θ) → z` (encoder over weights)
- `h(z) → θ` (hypernetwork restoring all INR weights)
Optionally adds a **data-consistency term** using projections if `--use_data_term` and a Radon backend are available.

### 3) Train diffusion prior over z (conditional on sinogram)
```bash
python train_diffusion.py --data_root data/train --val_root data/val \
  --latent_dim 128 --epochs 200 --save_dir ckpts/diff
```

### 4) Sample θ* from y* (DDIM + CFG) and refine (optional)
```bash
python sample_params.py --sino path/to/y_star.pt --meta path/to/meta.json \
  --hyper ckpts/hyper/best.pt --diff ckpts/diff/best.pt \
  --steps 20 --cfg_scale 2.0 --refine_steps 200 --out theta_star.pt
```

If a Radon backend is available, `--refine_steps` performs short data-consistency refinement.

## Notes
- Everything here is in **vector-latent space**; the diffusion model is a simple MLP denoiser with FiLM conditioning from the sinogram encoder.
- Swap in a UNet/Transformer denoiser if you want more capacity.
- Geometry tokens are read from JSON `meta/*.json` and concatenated to the sinogram encoder output.

---

**DISCLAIMER**: This is a starting point. You'll likely adjust dimensions, losses, schedules, and training details for your dataset and geometry.
