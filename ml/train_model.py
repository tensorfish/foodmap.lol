"""
Train FlavorNet-Tiny (SPEC.md §4) on Apple Silicon MPS / CPU using the real
100k+ recipe corpus in ml/processed/train_data.npz.

Saves:
  - ml/processed/flavornet_tiny.pt  (full PyTorch checkpoint + catalog z_soul/flavor predictions + metrics)
"""

from __future__ import annotations
import json
import math
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

BASE_DIR = Path(__file__).resolve().parent
PROC_DIR = BASE_DIR / "processed"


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


class FlavorNetTiny(nn.Module):
    """Disentangled Dual-Head Culinary Autoencoder (D_in=640 -> h=192 -> z_soul=48 ⊥ z_kitchen=16)."""

    def __init__(
        self,
        d_in: int = 640,
        d_hidden: int = 192,
        d_soul: int = 48,
        n_kitchens: int = 16,
        n_formats: int = 16,
        n_bases: int = 8,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_hidden = d_hidden
        self.d_soul = d_soul
        self.n_kitchens = n_kitchens

        # Shared Encoder Trunk
        self.enc1 = nn.Linear(d_in, d_hidden)
        self.enc_ln = nn.LayerNorm(d_hidden)

        # Dual Latent Heads
        self.soul_head = nn.Linear(d_hidden, d_soul)
        self.kit_head = nn.Linear(d_hidden, n_kitchens)

        # Soul Auxiliary Heads (flavor_head is exported to browser!)
        self.flavor_head = nn.Linear(d_soul, 6)
        self.format_head = nn.Linear(d_soul, n_formats)
        self.base_head = nn.Linear(d_soul, n_bases)

        # Adversarial Kitchen Classifier on z_soul (training only; enforces kitchen-invariance)
        self.adv_kit = nn.Sequential(
            nn.Linear(d_soul, 64),
            nn.GELU(),
            nn.Linear(64, n_kitchens),
        )

        # Conditional Kitchen Decoder (exported to browser for live cross-kitchen synthesis!)
        self.kitchen_emb = nn.Embedding(n_kitchens, 16)
        self.dec1 = nn.Linear(d_soul + 16, d_hidden)
        self.dec2 = nn.Linear(d_hidden, d_in)

    def encode(self, x: torch.Tensor):
        h = F.gelu(self.enc_ln(self.enc1(x)))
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
    """Pull recipes from DIFFERENT kitchens with same (format, base) & similar flavor together in z_soul."""
    B = z_soul.size(0)
    sim = torch.matmul(z_soul, z_soul.T) / temp  # [B, B]
    eye = torch.eye(B, dtype=torch.bool, device=z_soul.device)

    same_fmt = y_fmt.unsqueeze(1) == y_fmt.unsqueeze(0)
    same_base = y_base.unsqueeze(1) == y_base.unsqueeze(0)
    diff_kit = y_kit.unsqueeze(1) != y_kit.unsqueeze(0)
    flav_dist = torch.cdist(y_flav, y_flav, p=1) / 6.0  # mean L1 in [0,1]

    # Positive pairs: cross-kitchen structural twins (same format & base, close flavor)
    pos_mask = diff_kit & same_fmt & same_base & (flav_dist < 0.20) & (~eye)
    has_pos = pos_mask.any(dim=1)
    if not has_pos.any():
        return z_soul.new_tensor(0.0)

    # Mask out self-similarity in denominator
    sim_masked = sim.masked_fill(eye, -1e9)
    log_prob = sim_masked - torch.logsumexp(sim_masked, dim=1, keepdim=True)
    pos_counts = pos_mask.sum(dim=1).clamp(min=1)
    loss_per_row = -(log_prob * pos_mask.float()).sum(dim=1) / pos_counts
    return loss_per_row[has_pos].mean()


def orthogonality_loss(z_soul: torch.Tensor, kit_probs: torch.Tensor) -> torch.Tensor:
    """Penalize linear cross-covariance between z_soul and kitchen probabilities."""
    zs = z_soul - z_soul.mean(dim=0, keepdim=True)
    kp = kit_probs - kit_probs.mean(dim=0, keepdim=True)
    cov = torch.matmul(zs.T, kp) / max(1, z_soul.size(0) - 1)
    return (cov ** 2).mean()


def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"=== Training FlavorNet-Tiny on device: {device} ===")

    npz = np.load(PROC_DIR / "train_data.npz")
    X_csr = sp.csr_matrix(
        (npz["tr_data"], npz["tr_indices"], npz["tr_indptr"]),
        shape=(len(npz["tr_indptr"]) - 1, 640),
    )
    X_cat_csr = sp.csr_matrix(
        (npz["cat_data"], npz["cat_indices"], npz["cat_indptr"]),
        shape=(len(npz["cat_indptr"]) - 1, 640),
    )
    y_kit = npz["y_kitchen"]
    y_flav = npz["y_flavor"]
    y_fmt = npz["y_format"]
    y_base = npz["y_base"]

    N = X_csr.shape[0]
    print(f"  Training samples: {N:,} | Catalog dishes: {X_cat_csr.shape[0]:,} | Features: {X_csr.shape[1]}")

    # Balanced sampling probabilities across the 16 kitchens
    kit_counts = np.bincount(y_kit, minlength=16).astype(np.float64)
    kit_weights = np.where(kit_counts > 0, kit_counts ** (-0.65), 0.0)
    sample_weights = kit_weights[y_kit]
    sample_probs = sample_weights / sample_weights.sum()

    # Positive class weight for sparse multi-label reconstruction BCE (~12 actives out of 640)
    pos_weight = torch.full((640,), 14.0, device=device)
    # Give ingredients (0..579) strong reconstruction weight, and formats/techniques moderate weight
    pos_weight[580:640] = 6.0

    # Inverse-frequency weights for format & base heads so rare formats (dumpling, egg_brunch, etc.) stay sharp
    fmt_counts = np.bincount(y_fmt, minlength=16).astype(np.float32)
    fmt_w = torch.tensor(np.clip((fmt_counts.mean() / np.maximum(fmt_counts, 1.0)) ** 0.35, 0.5, 3.0), device=device)
    base_counts = np.bincount(y_base, minlength=8).astype(np.float32)
    base_w = torch.tensor(np.clip((base_counts.mean() / np.maximum(base_counts, 1.0)) ** 0.35, 0.5, 3.0), device=device)

    model = FlavorNetTiny(d_in=640, d_hidden=192, d_soul=48, n_kitchens=16, n_formats=16, n_bases=8).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Model parameters: {n_params:,}")

    EPOCHS = 22
    STEPS_PER_EPOCH = 180
    BATCH_SIZE = 512

    opt = torch.optim.AdamW(model.parameters(), lr=2.8e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS * STEPS_PER_EPOCH, eta_min=1.5e-4)

    t0 = time.time()
    rng = np.random.default_rng(42)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        # Smoothly ramp GRL adversary strength from 0.0 -> 0.45
        progress = max(0.0, (epoch - 2) / (EPOCHS - 4))
        grl_lambda = float(0.45 * min(1.0, progress))

        tot_loss = tot_rec = tot_kit = tot_adv = tot_xkit = tot_aux = 0.0
        kit_correct = adv_correct = fmt_correct = base_correct = total_seen = 0

        for step in range(STEPS_PER_EPOCH):
            idx = rng.choice(N, size=BATCH_SIZE, replace=True, p=sample_probs)
            xb_np = X_csr[idx].toarray().astype(np.float32)
            # Ground-truth binary targets for reconstruction BEFORE pantry dropout!
            x_target_np = (xb_np > 0).astype(np.float32)

            # Pantry-only dropout on 25% of batch so live browser fridge-ingredient encoding is rock-solid!
            pantry_mask = rng.random(BATCH_SIZE) < 0.25
            if pantry_mask.any():
                # Zero out technique/format/texture tokens for those samples & keep 2..6 random ingredients
                xb_np[pantry_mask, 580:] = 0.0
                drop_ing = rng.random((pantry_mask.sum(), 580)) < 0.45
                sub = xb_np[pantry_mask, :580]
                kept = sub * (~drop_ing)
                # Ensure at least 2 ingredients remain
                too_few = (kept > 0).sum(axis=1) < 2
                kept[too_few] = sub[too_few]
                # Renormalize L2
                norms = np.linalg.norm(kept, axis=1, keepdims=True)
                norms = np.where(norms > 1e-6, norms, 1.0)
                xb_np[pantry_mask, :580] = kept / norms

            xb = torch.from_numpy(xb_np).to(device)
            xt = torch.from_numpy(x_target_np).to(device)
            yk = torch.from_numpy(y_kit[idx]).to(device)
            yf = torch.from_numpy(y_flav[idx]).to(device)
            yfm = torch.from_numpy(y_fmt[idx]).to(device)
            yb = torch.from_numpy(y_base[idx]).to(device)

            out = model(xb, yk, grl_lambda=grl_lambda)

            l_rec = F.binary_cross_entropy_with_logits(out["recon_logits"], xt, pos_weight=pos_weight)
            l_kit = F.cross_entropy(out["kit_logits"], yk, label_smoothing=0.05)
            l_adv = F.cross_entropy(out["adv_logits"], yk)
            l_flav = F.smooth_l1_loss(out["flavor"], yf, beta=0.08)
            l_fmt = F.cross_entropy(out["fmt_logits"], yfm, weight=fmt_w, label_smoothing=0.04)
            l_base = F.cross_entropy(out["base_logits"], yb, weight=base_w, label_smoothing=0.04)
            l_orth = orthogonality_loss(out["z_soul"], F.softmax(out["kit_logits"].detach(), dim=-1))
            l_xkit = cross_kitchen_contrastive_loss(out["z_soul"], yk, yfm, yb, yf)

            loss = (
                1.30 * l_rec
                + 0.70 * l_kit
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
            tot_kit += l_kit.item()
            tot_adv += l_adv.item()
            tot_xkit += l_xkit.item()
            tot_aux += (l_flav.item() + l_fmt.item() + l_base.item())

            with torch.no_grad():
                kit_correct += (out["kit_logits"].argmax(dim=-1) == yk).sum().item()
                adv_correct += (out["adv_logits"].argmax(dim=-1) == yk).sum().item()
                fmt_correct += (out["fmt_logits"].argmax(dim=-1) == yfm).sum().item()
                base_correct += (out["base_logits"].argmax(dim=-1) == yb).sum().item()
                total_seen += BATCH_SIZE

        if epoch in (1, 5, 10, 15, 19, EPOCHS):
            print(
                f"  Epoch {epoch:2d}/{EPOCHS} (λ={grl_lambda:.2f}) | "
                f"loss={tot_loss/STEPS_PER_EPOCH:.3f} rec={tot_rec/STEPS_PER_EPOCH:.3f} "
                f"xkit={tot_xkit/STEPS_PER_EPOCH:.3f} | "
                f"kit_acc={100*kit_correct/total_seen:5.1f}% "
                f"adv_acc={100*adv_correct/total_seen:5.1f}% "
                f"fmt_acc={100*fmt_correct/total_seen:5.1f}% "
                f"base_acc={100*base_correct/total_seen:5.1f}%"
            )

    print(f"  Training complete in {time.time()-t0:.1f}s!")

    # Evaluate disentanglement & encode entire ~4,000-dish catalog
    model.eval()
    cat_X = torch.from_numpy(X_cat_csr.toarray().astype(np.float32)).to(device)
    with torch.no_grad():
        _, cat_z_soul, cat_kit_logits, cat_flavor = model.encode(cat_X)
        cat_z_soul_np = cat_z_soul.cpu().numpy().astype(np.float32)
        cat_flavor_np = cat_flavor.cpu().numpy().astype(np.float32)
        cat_kit_probs_np = F.softmax(cat_kit_logits, dim=-1).cpu().numpy().astype(np.float32)

    # Quick qualitative check on Butter Chicken -> Japanese, Chinese, French, Mexican & Cacio e Pepe -> Chinese, Japanese
    with open(PROC_DIR / "catalog.json") as f:
        catalog = json.load(f)
    name_to_id = {d["name"]: d["id"] for d in catalog}
    with torch.no_grad():
        def preview_flight(dish_name: str, target_kid: str):
            oid = name_to_id.get(dish_name)
            if oid is None:
                return
            orig = catalog[oid]
            zs = torch.from_numpy(cat_z_soul_np[oid:oid+1]).to(device)
            tk_idx = [k["id"] for k in __import__("taxonomy").KITCHENS].index(target_kid)
            dec_probs = torch.sigmoid(model.decode(zs, torch.tensor([tk_idx], device=device)))[0, :580].cpu().numpy()

            cands = []
            for d in catalog:
                if d["kitchen_id"] != target_kid:
                    continue
                did = d["id"]
                s_soul = float(np.dot(cat_z_soul_np[oid], cat_z_soul_np[did]))
                ing_ids = d["ing_ids"]
                s_dec = float(dec_probs[ing_ids].mean()) if ing_ids else 0.0
                s_fmt = 1.0 if d["fmt_idx"] == orig["fmt_idx"] else 0.0
                s_base = 1.0 if d["base_idx"] == orig["base_idx"] else 0.0
                score = 0.56 * s_soul + 0.24 * s_dec + 0.13 * s_fmt + 0.07 * s_base
                cands.append((score, d["name"]))
            cands.sort(reverse=True)
            print(f"    {dish_name:18s} -> {target_kid:10s}: {[x[1] for x in cands[:4]]}")

        print("\n=== Quick Neural Disentanglement Preview ===")
        for dn, tk in [
            ("Butter Chicken", "japanese"),
            ("Butter Chicken", "chinese"),
            ("Butter Chicken", "french"),
            ("Butter Chicken", "mexican"),
            ("Butter Chicken", "thai"),
            ("Cacio e Pepe", "japanese"),
            ("Cacio e Pepe", "chinese"),
            ("Tacos al Pastor", "korean"),
            ("Tacos al Pastor", "levantine"),
            ("Mapo Tofu", "indian"),
            ("Mapo Tofu", "italian"),
        ]:
            preview_flight(dn, tk)

    # Save PyTorch checkpoint & precomputed catalog vectors
    torch.save({
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "cat_z_soul": cat_z_soul_np,
        "cat_flavor": cat_flavor_np,
        "cat_kit_probs": cat_kit_probs_np,
        "config": {"d_in": 640, "d_hidden": 192, "d_soul": 48, "n_kitchens": 16, "n_formats": 16, "n_bases": 8},
    }, PROC_DIR / "flavornet_tiny.pt")
    print(f"\n[DONE] Saved checkpoint to {PROC_DIR / 'flavornet_tiny.pt'}")


if __name__ == "__main__":
    main()
