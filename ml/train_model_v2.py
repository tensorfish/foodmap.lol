"""
Train FlavorNet-V2 (D_in=768 with 128 open-vocab char n-gram hash buckets,
SwiGLU Gated Residual Block [256], z_soul[64] ⊥ kit_logits[16], Conditional
Kitchen Decoder [80 -> 256 -> 640]) on Apple Silicon MPS over 500k–1M+ recipes.

Saves:
  - ml/processed_v2/flavornet_v2.pt
"""

from __future__ import annotations
import json
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

BASE_DIR = Path(__file__).resolve().parent
PROC_DIR = BASE_DIR / "processed_v2"


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lambd: float) -> torch.Tensor:
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.lambd * grad_output, None


def grad_reverse(x: torch.Tensor, lambd: float) -> torch.Tensor:
    return _GradReverse.apply(x, lambd)


class FlavorNetV2(nn.Module):
    """
    FlavorNet-V2:
      Input x[768] = [580 canonical ings | 60 craft tokens | 128 signed char 3/4-gram hash]
      -> Linear(768->256) + LN + GELU
      -> SwiGLU Gated Residual Block (256->256)
      -> Dual Disentangled Heads: z_soul[64] (L2-norm) ⊥ kit_logits[16]
      -> Conditional Kitchen Decoder: [z_soul(64) ⊕ E_kitchen(16)] -> 256 -> 640
    """

    def __init__(
        self,
        d_in: int = 768,
        d_struct: int = 640,
        d_hidden: int = 256,
        d_soul: int = 64,
        n_kitchens: int = 16,
        n_formats: int = 16,
        n_bases: int = 8,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_struct = d_struct
        self.d_hidden = d_hidden
        self.d_soul = d_soul
        self.n_kitchens = n_kitchens

        # Stem
        self.enc1 = nn.Linear(d_in, d_hidden)
        self.enc_ln = nn.LayerNorm(d_hidden)

        # SwiGLU Gated Residual Block (captures nonlinear multi-ingredient synergies!)
        self.res_ln = nn.LayerNorm(d_hidden)
        self.res_gate = nn.Linear(d_hidden, d_hidden)
        self.res_val = nn.Linear(d_hidden, d_hidden)
        self.res_proj = nn.Linear(d_hidden, d_hidden)

        # Dual Latent Heads
        self.soul_head = nn.Linear(d_hidden, d_soul)
        self.kit_head = nn.Linear(d_hidden, n_kitchens)

        # Soul Auxiliary Heads (flavor_head exported to browser)
        self.flavor_head = nn.Linear(d_soul, 6)
        self.format_head = nn.Linear(d_soul, n_formats)
        self.base_head = nn.Linear(d_soul, n_bases)

        # Adversarial Kitchen Classifier on z_soul (training only)
        self.adv_kit = nn.Sequential(
            nn.Linear(d_soul, 96),
            nn.GELU(),
            nn.Linear(96, n_kitchens),
        )

        # Conditional Kitchen Decoder (exported to browser)
        self.kitchen_emb = nn.Embedding(n_kitchens, 16)
        self.dec1 = nn.Linear(d_soul + 16, d_hidden)
        self.dec2 = nn.Linear(d_hidden, d_struct)

    def encode(self, x: torch.Tensor):
        h = F.gelu(self.enc_ln(self.enc1(x)))
        hn = self.res_ln(h)
        h = h + self.res_proj(F.silu(self.res_gate(hn)) * self.res_val(hn))
        z_soul = F.normalize(self.soul_head(h), p=2, dim=-1, eps=1e-6)
        kit_logits = self.kit_head(h)
        flavor = torch.sigmoid(self.flavor_head(z_soul))
        return h, z_soul, kit_logits, flavor

    def decode(self, z_soul: torch.Tensor, kitchen_idx: torch.Tensor) -> torch.Tensor:
        ek = self.kitchen_emb(kitchen_idx)
        d_in = torch.cat([z_soul, ek], dim=-1)
        dh = F.gelu(self.dec1(d_in))
        return self.dec2(dh)

    def forward(self, x: torch.Tensor, kitchen_idx: torch.Tensor, grl_lambda: float = 0.0):
        h, z_soul, kit_logits, flavor = self.encode(x)
        fmt_logits = self.format_head(z_soul)
        base_logits = self.base_head(z_soul)
        adv_logits = self.adv_kit(grad_reverse(z_soul, grl_lambda))
        recon_logits = self.decode(z_soul, kitchen_idx)
        return {
            "z_soul": z_soul,
            "kit_logits": kit_logits,
            "flavor": flavor,
            "fmt_logits": fmt_logits,
            "base_logits": base_logits,
            "adv_logits": adv_logits,
            "recon_logits": recon_logits,
        }


def cross_kitchen_contrastive_loss(
    z_soul: torch.Tensor,
    y_kit: torch.Tensor,
    y_fmt: torch.Tensor,
    y_base: torch.Tensor,
    y_flav: torch.Tensor,
    temp: float = 0.14,
) -> torch.Tensor:
    B = z_soul.size(0)
    sim = torch.matmul(z_soul, z_soul.T) / temp
    eye = torch.eye(B, dtype=torch.bool, device=z_soul.device)

    same_fmt = y_fmt.unsqueeze(1) == y_fmt.unsqueeze(0)
    same_base = y_base.unsqueeze(1) == y_base.unsqueeze(0)
    diff_kit = y_kit.unsqueeze(1) != y_kit.unsqueeze(0)
    flav_dist = torch.cdist(y_flav, y_flav, p=1) / 6.0

    pos_mask = diff_kit & same_fmt & same_base & (flav_dist < 0.20) & (~eye)
    has_pos = pos_mask.any(dim=1)
    if not has_pos.any():
        return z_soul.new_tensor(0.0)

    sim_masked = sim.masked_fill(eye, -1e9)
    log_prob = sim_masked - torch.logsumexp(sim_masked, dim=1, keepdim=True)
    pos_counts = pos_mask.sum(dim=1).clamp(min=1)
    loss_per_row = -(log_prob * pos_mask.float()).sum(dim=1) / pos_counts
    return loss_per_row[has_pos].mean()


def orthogonality_loss(z_soul: torch.Tensor, kit_probs: torch.Tensor) -> torch.Tensor:
    zs = z_soul - z_soul.mean(dim=0, keepdim=True)
    kp = kit_probs - kit_probs.mean(dim=0, keepdim=True)
    cov = torch.matmul(zs.T, kp) / max(1, z_soul.size(0) - 1)
    return (cov ** 2).mean()


def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"=== Training FlavorNet-V2 (SwiGLU + CharHash + z_soul[64]) on {device} ===")

    npz = np.load(PROC_DIR / "train_data_v2.npz")
    X_csr = sp.csr_matrix(
        (npz["tr_data"], npz["tr_indices"], npz["tr_indptr"]),
        shape=(len(npz["tr_indptr"]) - 1, 640),
    )
    tr_hash_q = npz["tr_hash_q"]  # int8 [N, 128] scaled by 0.55 / 127
    hash_scale = float(npz["hash_scale"])

    X_cat_csr = sp.csr_matrix(
        (npz["cat_data"], npz["cat_indices"], npz["cat_indptr"]),
        shape=(len(npz["cat_indptr"]) - 1, 640),
    )
    cat_hash_q = npz["cat_hash_q"]

    y_kit = npz["y_kitchen"]
    y_flav = npz["y_flavor"]
    y_fmt = npz["y_format"]
    y_base = npz["y_base"]

    N = X_csr.shape[0]
    N_cat = X_cat_csr.shape[0]
    print(f"  Training samples: {N:,} | Catalog dishes: {N_cat:,} | Input dim: 768 (640 struct + 128 char-hash)")

    # Balanced kitchen sampling across all 16 world kitchens
    kit_counts = np.bincount(y_kit, minlength=16).astype(np.float64)
    kit_weights = np.where(kit_counts > 0, kit_counts ** (-0.68), 0.0)
    sample_weights = kit_weights[y_kit]
    sample_probs = sample_weights / sample_weights.sum()

    pos_weight = torch.full((640,), 14.0, device=device)
    pos_weight[580:640] = 6.0

    fmt_counts = np.bincount(y_fmt, minlength=16).astype(np.float32)
    fmt_w = torch.tensor(np.clip((fmt_counts.mean() / np.maximum(fmt_counts, 1.0)) ** 0.35, 0.5, 3.0), device=device)
    base_counts = np.bincount(y_base, minlength=8).astype(np.float32)
    base_w = torch.tensor(np.clip((base_counts.mean() / np.maximum(base_counts, 1.0)) ** 0.35, 0.5, 3.0), device=device)

    model = FlavorNetV2(d_in=768, d_struct=640, d_hidden=256, d_soul=64, n_kitchens=16, n_formats=16, n_bases=8).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Model parameters: {n_params:,}")

    EPOCHS = 24
    STEPS_PER_EPOCH = 280
    BATCH_SIZE = 512

    opt = torch.optim.AdamW(model.parameters(), lr=2.4e-3, weight_decay=1.2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS * STEPS_PER_EPOCH, eta_min=1.2e-4)

    t0 = time.time()
    rng = np.random.default_rng(42)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        progress = max(0.0, (epoch - 2) / (EPOCHS - 4))
        grl_lambda = float(0.48 * min(1.0, progress))

        tot_loss = tot_rec = tot_xkit = 0.0
        kit_correct = adv_correct = fmt_correct = base_correct = total_seen = 0

        for _step in range(STEPS_PER_EPOCH):
            idx = rng.choice(N, size=BATCH_SIZE, replace=True, p=sample_probs)
            xs_np = X_csr[idx].toarray().astype(np.float32)
            xh_np = tr_hash_q[idx].astype(np.float32) * hash_scale
            x_target_np = (xs_np > 0).astype(np.float32)

            # Augmentation 1 (24%): Pantry-only dropout (drops craft tokens [580..639] + 45% ingredients)
            pantry_mask = rng.random(BATCH_SIZE) < 0.24
            if pantry_mask.any():
                xs_np[pantry_mask, 580:] = 0.0
                drop_ing = rng.random((pantry_mask.sum(), 580)) < 0.45
                sub = xs_np[pantry_mask, :580]
                kept = sub * (~drop_ing)
                too_few = (kept > 0).sum(axis=1) < 2
                kept[too_few] = sub[too_few]
                norms = np.linalg.norm(kept, axis=1, keepdims=True)
                norms = np.where(norms > 1e-6, norms, 1.0)
                xs_np[pantry_mask, :580] = kept / norms

            # Augmentation 2 (10%): Open-vocab char-hash-only dropout (zeroes fixed vocab [0..639])
            # Teaches FlavorNet-V2 to infer kitchen, soul & flavor even from 100% unseen ingredients!
            hash_only = rng.random(BATCH_SIZE) < 0.10
            if hash_only.any():
                xs_np[hash_only] = 0.0

            xb_np = np.concatenate([xs_np, xh_np], axis=1)
            # Overall L2 normalize so full-recipe, pantry-only, and hash-only live on the same norm scale
            b_norms = np.linalg.norm(xb_np, axis=1, keepdims=True)
            b_norms = np.where(b_norms > 1e-6, b_norms, 1.0)
            xb_np /= b_norms

            xb = torch.from_numpy(xb_np).to(device)
            xt = torch.from_numpy(x_target_np).to(device)
            yk = torch.from_numpy(y_kit[idx]).to(device)
            yf = torch.from_numpy(y_flav[idx]).to(device)
            yfm = torch.from_numpy(y_fmt[idx]).to(device)
            yb = torch.from_numpy(y_base[idx]).to(device)

            out = model(xb, yk, grl_lambda=grl_lambda)

            l_rec = F.binary_cross_entropy_with_logits(out["recon_logits"], xt, pos_weight=pos_weight)
            l_kit = F.cross_entropy(out["kit_logits"], yk, label_smoothing=0.04)
            l_adv = F.cross_entropy(out["adv_logits"], yk)
            l_flav = F.smooth_l1_loss(out["flavor"], yf, beta=0.07)
            l_fmt = F.cross_entropy(out["fmt_logits"], yfm, weight=fmt_w, label_smoothing=0.03)
            l_base = F.cross_entropy(out["base_logits"], yb, weight=base_w, label_smoothing=0.03)
            l_orth = orthogonality_loss(out["z_soul"], F.softmax(out["kit_logits"].detach(), dim=-1))
            l_xkit = cross_kitchen_contrastive_loss(out["z_soul"], yk, yfm, yb, yf)

            loss = (
                1.30 * l_rec
                + 0.72 * l_kit
                + 0.65 * l_adv
                + 3.50 * l_flav
                + 0.65 * l_fmt
                + 0.55 * l_base
                + 1.20 * l_orth
                + 0.45 * l_xkit
            )

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()

            tot_loss += loss.item()
            tot_rec += l_rec.item()
            tot_xkit += l_xkit.item()

            with torch.no_grad():
                kit_correct += (out["kit_logits"].argmax(dim=-1) == yk).sum().item()
                adv_correct += (out["adv_logits"].argmax(dim=-1) == yk).sum().item()
                fmt_correct += (out["fmt_logits"].argmax(dim=-1) == yfm).sum().item()
                base_correct += (out["base_logits"].argmax(dim=-1) == yb).sum().item()
                total_seen += BATCH_SIZE

        if epoch in (1, 6, 12, 18, 22, EPOCHS):
            print(
                f"  Epoch {epoch:2d}/{EPOCHS} (λ={grl_lambda:.2f}) | "
                f"loss={tot_loss/STEPS_PER_EPOCH:.3f} rec={tot_rec/STEPS_PER_EPOCH:.3f} "
                f"xkit={tot_xkit/STEPS_PER_EPOCH:.3f} | "
                f"kit={100*kit_correct/total_seen:5.1f}% "
                f"adv={100*adv_correct/total_seen:5.1f}% "
                f"fmt={100*fmt_correct/total_seen:5.1f}% "
                f"base={100*base_correct/total_seen:5.1f}%"
            )

    print(f"  Training complete in {time.time()-t0:.1f}s!")

    # Encode full ~10,000-dish catalog in batches
    model.eval()
    cat_z_list = []
    cat_f_list = []
    with torch.no_grad():
        for start in range(0, N_cat, 1024):
            end = min(N_cat, start + 1024)
            xs = X_cat_csr[start:end].toarray().astype(np.float32)
            xh = cat_hash_q[start:end].astype(np.float32) * hash_scale
            xb = np.concatenate([xs, xh], axis=1)
            norms = np.linalg.norm(xb, axis=1, keepdims=True)
            xb /= np.where(norms > 1e-6, norms, 1.0)
            _, zs, _, fl = model.encode(torch.from_numpy(xb).to(device))
            cat_z_list.append(zs.cpu().numpy())
            cat_f_list.append(fl.cpu().numpy())

    cat_z_soul_np = np.concatenate(cat_z_list, axis=0).astype(np.float32)
    cat_flavor_np = np.concatenate(cat_f_list, axis=0).astype(np.float32)

    torch.save({
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "cat_z_soul": cat_z_soul_np,
        "cat_flavor": cat_flavor_np,
        "config": {
            "d_in": 768,
            "d_struct": 640,
            "d_hidden": 256,
            "d_soul": 64,
            "n_kitchens": 16,
            "n_formats": 16,
            "n_bases": 8,
        },
    }, PROC_DIR / "flavornet_v2.pt")
    print(f"[DONE] Saved FlavorNet-V2 checkpoint ({N_cat:,} dishes) to {PROC_DIR / 'flavornet_v2.pt'}")


if __name__ == "__main__":
    main()
