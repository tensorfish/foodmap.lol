"""
Train FlavorNet-V5 (~2.44M params, D_in=1344 [1024 multilingual canonical ings + 64 tech/fmt/tex/course +
256 UTF-8 multilingual char hash], 2x SwiGLU Gated Residual Blocks [448], z_soul[80] ⊥ region[112],
10 Macro-Regions, 7-lane Craft head, 4-class Course head, 112-Region Conditional Decoder [112->448->1088])
on Apple Silicon MPS!

Saves:
  - ml/processed_v5/flavornet_v5.pt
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
PROC_DIR = BASE_DIR / "processed_v5"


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


class SwiGLUResBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(dim)
        self.gate = nn.Linear(dim, dim)
        self.val = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        hn = self.ln(h)
        return h + self.proj(F.silu(self.gate(hn)) * self.val(hn))


class FlavorNetV5(nn.Module):
    def __init__(
        self,
        d_in: int = 1344,
        d_struct: int = 1088,
        d_hidden: int = 448,
        d_soul: int = 80,
        n_regions: int = 112,
        n_macros: int = 10,
        n_formats: int = 16,
        n_bases: int = 8,
        n_courses: int = 4,
        n_crafts: int = 7,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_struct = d_struct
        self.d_hidden = d_hidden
        self.d_soul = d_soul
        self.n_regions = n_regions
        self.n_macros = n_macros

        self.enc1 = nn.Linear(d_in, d_hidden)
        self.enc_ln = nn.LayerNorm(d_hidden)
        self.res1 = SwiGLUResBlock(d_hidden)
        self.res2 = SwiGLUResBlock(d_hidden)

        self.soul_head = nn.Linear(d_hidden, d_soul)
        self.reg_head = nn.Linear(d_hidden, n_regions)
        self.macro_head = nn.Linear(d_hidden, n_macros)

        # Disentangled Soul heads
        self.flavor_head = nn.Linear(d_soul, 6)
        self.format_head = nn.Linear(d_soul, n_formats)
        self.base_head = nn.Linear(d_soul, n_bases)
        self.course_head = nn.Linear(d_soul, n_courses)
        self.craft_head = nn.Linear(d_soul, n_crafts)

        # Adversarial 112-region classifier on z_soul (training only)
        self.adv_reg = nn.Sequential(
            nn.Linear(d_soul, 192),
            nn.GELU(),
            nn.Linear(192, n_regions),
        )

        # Conditional 112-Region Decoder (exported to browser!)
        self.region_emb = nn.Embedding(n_regions, 32)
        self.dec1 = nn.Linear(d_soul + 32, d_hidden)
        self.dec2 = nn.Linear(d_hidden, d_struct)

    def encode(self, x: torch.Tensor):
        h = F.gelu(self.enc_ln(self.enc1(x)))
        h = self.res1(h)
        h = self.res2(h)
        z_soul = F.normalize(self.soul_head(h), p=2, dim=-1, eps=1e-6)
        reg_logits = self.reg_head(h)
        macro_logits = self.macro_head(h)
        flavor = torch.sigmoid(self.flavor_head(z_soul))
        return h, z_soul, reg_logits, macro_logits, flavor

    def decode(self, z_soul: torch.Tensor, region_idx: torch.Tensor) -> torch.Tensor:
        er = self.region_emb(region_idx)
        dh = F.gelu(self.dec1(torch.cat([z_soul, er], dim=-1)))
        return self.dec2(dh)

    def forward(self, x: torch.Tensor, region_idx: torch.Tensor, grl_lambda: float = 0.0):
        h, z_soul, reg_logits, macro_logits, flavor = self.encode(x)
        return {
            "z_soul": z_soul,
            "reg_logits": reg_logits,
            "macro_logits": macro_logits,
            "flavor": flavor,
            "fmt_logits": self.format_head(z_soul),
            "base_logits": self.base_head(z_soul),
            "course_logits": self.course_head(z_soul),
            "craft_logits": self.craft_head(z_soul),
            "adv_logits": self.adv_reg(grad_reverse(z_soul, grl_lambda)),
            "recon_logits": self.decode(z_soul, region_idx),
        }


def cross_region_contrastive_loss(
    z_soul: torch.Tensor,
    y_reg: torch.Tensor,
    y_course: torch.Tensor,
    y_craft: torch.Tensor,
    y_base: torch.Tensor,
    y_flav: torch.Tensor,
    temp: float = 0.14,
) -> torch.Tensor:
    B = z_soul.size(0)
    sim = torch.matmul(z_soul, z_soul.T) / temp
    eye = torch.eye(B, dtype=torch.bool, device=z_soul.device)

    diff_reg = y_reg.unsqueeze(1) != y_reg.unsqueeze(0)
    same_course = y_course.unsqueeze(1) == y_course.unsqueeze(0)
    same_craft = y_craft.unsqueeze(1) == y_craft.unsqueeze(0)
    same_base = y_base.unsqueeze(1) == y_base.unsqueeze(0)
    flav_dist = torch.cdist(y_flav, y_flav, p=1) / 6.0

    pos_mask = diff_reg & same_course & same_craft & same_base & (flav_dist < 0.22) & (~eye)
    has_pos = pos_mask.any(dim=1)
    if not has_pos.any():
        return z_soul.new_tensor(0.0)

    sim_masked = sim.masked_fill(eye, -1e9)
    log_prob = sim_masked - torch.logsumexp(sim_masked, dim=1, keepdim=True)
    pos_counts = pos_mask.sum(dim=1).clamp(min=1)
    loss_per_row = -(log_prob * pos_mask.float()).sum(dim=1) / pos_counts
    return loss_per_row[has_pos].mean()


def orthogonality_loss(z_soul: torch.Tensor, reg_probs: torch.Tensor) -> torch.Tensor:
    zs = z_soul - z_soul.mean(dim=0, keepdim=True)
    rp = reg_probs - reg_probs.mean(dim=0, keepdim=True)
    cov = torch.matmul(zs.T, rp) / max(1, z_soul.size(0) - 1)
    return (cov ** 2).mean()


def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    vocab = json.loads((PROC_DIR / "vocab_v5.json").read_text(encoding="utf-8"))
    n_regions = int(vocab["n_regions"])
    n_macros = int(vocab["n_macros"])
    d_struct = int(vocab["d_struct"])  # 1088
    d_in = int(vocab["d_in"])          # 1344
    n_ing = len(vocab["ingredients"])  # 1024

    print(f"=== Training FlavorNet-V5 ({n_regions} Regions, {n_macros} Macros, 2x SwiGLU[448], z_soul[80]) on {device} ===")

    npz = np.load(PROC_DIR / "train_data_v5.npz")
    X_csr = sp.csr_matrix(
        (npz["tr_data"], npz["tr_indices"], npz["tr_indptr"]),
        shape=(len(npz["tr_indptr"]) - 1, d_struct),
    )
    tr_hash_q = npz["tr_hash_q"]
    hash_scale = float(npz["hash_scale"])

    X_cat_csr = sp.csr_matrix(
        (npz["cat_data"], npz["cat_indices"], npz["cat_indptr"]),
        shape=(len(npz["cat_indptr"]) - 1, d_struct),
    )
    cat_hash_q = npz["cat_hash_q"]

    y_reg = npz["y_region"]
    y_macro = npz["y_macro"]
    y_flav = npz["y_flavor"]
    y_fmt = npz["y_format"]
    y_base = npz["y_base"]
    y_course = npz["y_course"]
    y_craft = npz["y_craft"]

    N = X_csr.shape[0]
    N_cat = X_cat_csr.shape[0]
    print(f"  Training samples: {N:,} | Catalog dishes: {N_cat:,} | Input dim: {d_in} ({d_struct} struct + 256 char-hash)")

    # Balanced global sampling across ALL 112 regions so Russian, Ukrainian, Polish, Swahili, Cape Malay,
    # Bahian, Argentine, Chilean, Tex-Mex, Quebecois, Hawaiian all learn sharp regional signatures!
    reg_counts = np.bincount(y_reg, minlength=n_regions).astype(np.float64)
    reg_weights = np.where(reg_counts > 0, reg_counts ** (-0.75), 0.0)
    sample_weights = reg_weights[y_reg]
    sample_probs = sample_weights / sample_weights.sum()

    pos_weight = torch.full((d_struct,), 16.0, device=device)
    pos_weight[n_ing:d_struct] = 6.0

    craft_counts = np.bincount(y_craft, minlength=7).astype(np.float32)
    craft_w = torch.tensor(np.clip((craft_counts.mean() / np.maximum(craft_counts, 1.0)) ** 0.35, 0.5, 3.0), device=device)
    course_counts = np.bincount(y_course, minlength=4).astype(np.float32)
    course_w = torch.tensor(np.clip((course_counts.mean() / np.maximum(course_counts, 1.0)) ** 0.30, 0.6, 2.5), device=device)

    model = FlavorNetV5(d_in=d_in, d_struct=d_struct, d_hidden=448, d_soul=80, n_regions=n_regions, n_macros=n_macros).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Model parameters: {n_params:,}")

    EPOCHS = 26
    STEPS_PER_EPOCH = 340
    BATCH_SIZE = 512

    opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=1.2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS * STEPS_PER_EPOCH, eta_min=1.0e-4)

    t0 = time.time()
    rng = np.random.default_rng(42)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        progress = max(0.0, (epoch - 2) / (EPOCHS - 4))
        grl_lambda = float(0.45 * min(1.0, progress))

        tot_loss = tot_rec = tot_xreg = 0.0
        reg_ok = macro_ok = adv_ok = craft_ok = course_ok = seen = 0

        for _ in range(STEPS_PER_EPOCH):
            idx = rng.choice(N, size=BATCH_SIZE, replace=True, p=sample_probs)
            xs_np = X_csr[idx].toarray().astype(np.float32)
            xh_np = tr_hash_q[idx].astype(np.float32) * hash_scale
            x_target_np = (xs_np > 0).astype(np.float32)

            pantry_mask = rng.random(BATCH_SIZE) < 0.24
            if pantry_mask.any():
                xs_np[pantry_mask, n_ing:] = 0.0
                drop_ing = rng.random((pantry_mask.sum(), n_ing)) < 0.45
                sub = xs_np[pantry_mask, :n_ing]
                kept = sub * (~drop_ing)
                too_few = (kept > 0).sum(axis=1) < 2
                kept[too_few] = sub[too_few]
                norms = np.linalg.norm(kept, axis=1, keepdims=True)
                xs_np[pantry_mask, :n_ing] = kept / np.where(norms > 1e-6, norms, 1.0)

            hash_only = rng.random(BATCH_SIZE) < 0.10
            if hash_only.any():
                xs_np[hash_only] = 0.0

            xb_np = np.concatenate([xs_np, xh_np], axis=1)
            b_norms = np.linalg.norm(xb_np, axis=1, keepdims=True)
            xb_np /= np.where(b_norms > 1e-6, b_norms, 1.0)

            xb = torch.from_numpy(xb_np).to(device)
            xt = torch.from_numpy(x_target_np).to(device)
            yr = torch.from_numpy(y_reg[idx]).to(device)
            ym = torch.from_numpy(y_macro[idx]).to(device)
            yf = torch.from_numpy(y_flav[idx]).to(device)
            yfm = torch.from_numpy(y_fmt[idx]).to(device)
            yb = torch.from_numpy(y_base[idx]).to(device)
            yco = torch.from_numpy(y_course[idx]).to(device)
            ycr = torch.from_numpy(y_craft[idx]).to(device)

            out = model(xb, yr, grl_lambda=grl_lambda)

            l_rec = F.binary_cross_entropy_with_logits(out["recon_logits"], xt, pos_weight=pos_weight)
            l_reg = F.cross_entropy(out["reg_logits"], yr, label_smoothing=0.05)
            l_mac = F.cross_entropy(out["macro_logits"], ym, label_smoothing=0.03)
            l_adv = F.cross_entropy(out["adv_logits"], yr)
            l_flav = F.smooth_l1_loss(out["flavor"], yf, beta=0.07)
            l_fmt = F.cross_entropy(out["fmt_logits"], yfm, label_smoothing=0.03)
            l_base = F.cross_entropy(out["base_logits"], yb, label_smoothing=0.03)
            l_course = F.cross_entropy(out["course_logits"], yco, weight=course_w, label_smoothing=0.02)
            l_craft = F.cross_entropy(out["craft_logits"], ycr, weight=craft_w, label_smoothing=0.03)
            l_orth = orthogonality_loss(out["z_soul"], F.softmax(out["reg_logits"].detach(), dim=-1))
            l_xreg = cross_region_contrastive_loss(out["z_soul"], yr, yco, ycr, yb, yf)

            loss = (
                1.30 * l_rec
                + 0.80 * l_reg
                + 0.32 * l_mac
                + 0.55 * l_adv
                + 3.50 * l_flav
                + 0.50 * l_fmt
                + 0.50 * l_base
                + 0.70 * l_course
                + 0.65 * l_craft
                + 0.40 * l_orth
                + 0.35 * l_xreg
            )

            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.5)
            opt.step()
            sched.step()

            tot_loss += float(loss.item())
            tot_rec += float(l_rec.item())
            tot_xreg += float(l_xreg.item())
            reg_ok += int((out["reg_logits"].argmax(dim=-1) == yr).sum().item())
            macro_ok += int((out["macro_logits"].argmax(dim=-1) == ym).sum().item())
            adv_ok += int((out["adv_logits"].argmax(dim=-1) == yr).sum().item())
            craft_ok += int((out["craft_logits"].argmax(dim=-1) == ycr).sum().item())
            course_ok += int((out["course_logits"].argmax(dim=-1) == yco).sum().item())
            seen += BATCH_SIZE

        if epoch in (1, 6, 12, 18, 22, EPOCHS):
            print(
                f"  Epoch {epoch:2d}/{EPOCHS} (λ={grl_lambda:.2f}) | "
                f"loss={tot_loss/STEPS_PER_EPOCH:.3f} rec={tot_rec/STEPS_PER_EPOCH:.3f} xreg={tot_xreg/STEPS_PER_EPOCH:.3f} | "
                f"reg112={100*reg_ok/seen:5.1f}% mac10={100*macro_ok/seen:5.1f}% adv={100*adv_ok/seen:4.1f}% "
                f"craft7={100*craft_ok/seen:5.1f}% course4={100*course_ok/seen:5.1f}%",
                flush=True,
            )

    print(f"  Training complete in {time.time()-t0:.1f}s!")

    model.eval()
    cat_z = np.zeros((N_cat, 80), dtype=np.float32)
    cat_f = np.zeros((N_cat, 6), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, N_cat, 1024):
            end = min(N_cat, start + 1024)
            xs_np = X_cat_csr[start:end].toarray().astype(np.float32)
            xh_np = cat_hash_q[start:end].astype(np.float32) * hash_scale
            xb_np = np.concatenate([xs_np, xh_np], axis=1)
            b_norms = np.linalg.norm(xb_np, axis=1, keepdims=True)
            xb_np /= np.where(b_norms > 1e-6, b_norms, 1.0)
            _, zs, _, _, fl = model.encode(torch.from_numpy(xb_np).to(device))
            cat_z[start:end] = zs.cpu().numpy()
            cat_f[start:end] = fl.cpu().numpy()

    ckpt = {
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "cat_z_soul": cat_z,
        "cat_flavor": cat_f,
        "config": {
            "d_in": d_in,
            "d_struct": d_struct,
            "d_hidden": 448,
            "d_soul": 80,
            "n_regions": n_regions,
            "n_macros": n_macros,
            "n_ing": n_ing,
            "n_params": n_params,
        },
    }
    out_path = PROC_DIR / "flavornet_v5.pt"
    torch.save(ckpt, out_path)
    print(f"[DONE] Saved FlavorNet-V5 checkpoint ({N_cat:,} dishes, {n_params:,} params) to {out_path}")


if __name__ == "__main__":
    main()
