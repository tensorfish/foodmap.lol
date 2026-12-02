"""
FlavorNet-V11 Trainer — Disentangled Culinary Soul (z_soul[80]) + Flavor/Method-Invariant
Core DNA (z_core[48]) + Calibrated Flavor & Method×Time Physics on Apple Silicon MPS.

Key V11 Upgrades over V10:
  1. Deeper offline backbone (3x SwiGLU[576], ZERO browser cost since V11 weights.bin
     ships decoder-only FAL9 v11 flags=3!) + compact browser decoder (d_hidden=464).
  2. Dual Disentangled Latent Spaces:
     - `z_soul[80]`: Global cross-cultural equivalence space (preserves/beats V10
       Globe Top-1 Archetype & Lineage retrieval with dual geography GRL).
     - `z_core[48]`: Flavor- & Method-Invariant Culinary DNA trained with:
         * `core_supcon_loss`: pulls same-hero / same-lineage / same-polarity dishes
           together ACROSS differing flavor profiles, craft lanes & cook times.
         * Quadruple Adversarial GRL on `z_core` (`adv_flavor`, `adv_craft`, `adv_cook`,
           `adv_country`) to strip *how it's spiced/cooked* while preserving culinary soul.
         * Cross-Modal Analogy InfoNCE (`(z_core_A + Δflavor) -> z_soul_B` and
           `(z_core_A + craft_B + log_cook_B) -> z_soul_B`).
  3. Dedicated Full-Backbone Calibrated Heads (`h -> flavor_cal[6]`, `h -> craft_probs[7]`,
     `h -> log_cook[5m..360m]`) trained against V11 decorrelated flavor chemistry, soft
     multi-label thermal craft, and continuous active cook time (`log1p(360)`).
  4. Comprehensive Held-Out Validation Benchmark: Globe Twins + Flavor-Shift Retrieval +
     Method×Time Physics (R², MAE, Craft Acc, Cross-Method Retrieval) + z_core invariance.

Saves `processed_v9_countries/flavornet_v11.pt` (and mirrors to `flavornet_v9.pt` if desired).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BASE_DIR = Path(__file__).resolve().parent
MAIN_REPO_ML = Path(os.environ.get("FOODMAP_ML_DATA_DIR", "/Users/k/Development/tensorfish/foodmap.lol/ml"))

N_CONTEXT = 20
N_CLIMATE = 4
N_HERO_GROUPS = 15
TEXT_SVD_SCALE = 0.55
CTX_INPUT_SCALE = 0.50
CLIMATE_INPUT_SCALE = 0.25
LOG_COOK_CAP_V11 = math.log1p(360.0)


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


class FlavorNetV11(nn.Module):
    """
    FlavorNet-V11 Architecture:
      Offline Encoder: d_in(1496) -> d_enc(576) -> 3x SwiGLUResBlock[576]
      Latent A (Globe):  z_soul[80] (L2-norm)
      Latent B (F & M):  z_core[48] (L2-norm, flavor/method/time/country-invariant culinary DNA)
      Calibrated Heads (from h): flavor_cal[6], craft_cal[7], cook_cal[1]
      Cross-Modal Analogy Heads: flavor_analogy([z_core, Δflav]) -> z_soul,
                                 method_analogy([z_core, craft_soft, log_cook]) -> z_soul
      Browser-Exported Decoder (FAL9 v11 flags=3): [z_soul(80), region_emb(32)] -> d_dec(464) -> 1088
    """

    def __init__(
        self,
        d_in: int = 1496,
        d_struct: int = 1088,
        d_enc: int = 576,
        d_dec: int = 464,
        d_soul: int = 80,
        d_core: int = 48,
        n_regions: int = 213,
        n_countries: int = 213,
        n_macros: int = 8,
        n_archetypes: int = 24,
        n_formats: int = 16,
        n_bases: int = 8,
        n_courses: int = 4,
        n_crafts: int = 7,
        n_context: int = N_CONTEXT,
        n_lineages: int = 48,
        n_heroes: int = N_HERO_GROUPS,
        emb_dim: int = 32,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_struct = d_struct
        self.d_enc = d_enc
        self.d_hidden = d_dec  # exported decoder width
        self.d_soul = d_soul
        self.d_core = d_core
        self.n_regions = n_regions
        self.n_countries = n_countries
        self.n_macros = n_macros
        self.n_archetypes = n_archetypes
        self.n_context = n_context
        self.n_lineages = max(1, int(n_lineages))
        self.emb_dim = emb_dim

        # Deeper offline encoder backbone (zero browser byte cost!)
        self.enc1 = nn.Linear(d_in, d_enc)
        self.enc_ln = nn.LayerNorm(d_enc)
        self.res1 = SwiGLUResBlock(d_enc)
        self.res2 = SwiGLUResBlock(d_enc)
        self.res3 = SwiGLUResBlock(d_enc)

        # Dual disentangled projections
        self.soul_head = nn.Linear(d_enc, d_soul)
        self.core_head = nn.Sequential(
            nn.Linear(d_enc, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, d_core),
        )

        # Geography heads on h
        self.reg_head = nn.Linear(d_enc, n_regions)
        self.country_head = nn.Linear(d_enc, n_countries)
        self.macro_head = nn.Linear(d_enc, n_macros)

        # Full-capacity calibrated Flavor & Method×Time physics heads on h (used for catalog export!)
        self.flavor_cal_head = nn.Sequential(
            nn.Linear(d_enc, 192),
            nn.GELU(),
            nn.Linear(192, 6),
        )
        self.craft_cal_head = nn.Sequential(
            nn.Linear(d_enc, 192),
            nn.GELU(),
            nn.Linear(192, n_crafts),
        )
        self.cook_cal_head = nn.Sequential(
            nn.Linear(d_enc, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )

        # Culinary soul heads on z_soul
        self.flavor_head = nn.Linear(d_soul, 6)
        self.archetype_head = nn.Linear(d_soul, n_archetypes)
        self.course_head = nn.Linear(d_soul, n_courses)
        self.craft_head = nn.Linear(d_soul, n_crafts)
        self.format_head = nn.Linear(d_soul, n_formats)
        self.base_head = nn.Linear(d_soul, n_bases)
        self.cook_head = nn.Linear(d_soul, 1)
        self.context_head = nn.Linear(d_soul, n_context)
        self.lineage_head = nn.Linear(d_soul, self.n_lineages)

        # Core DNA retention heads on z_core (what MUST survive flavor/method shifts!)
        self.core_hero_head = nn.Linear(d_core, n_heroes)
        self.core_course_head = nn.Linear(d_core, n_courses)
        self.core_lineage_head = nn.Linear(d_core, self.n_lineages)
        self.core_ctx_head = nn.Linear(d_core, n_context)

        # Cross-Modal Analogy Projectors (explicitly train vector arithmetic!)
        self.flavor_analogy = nn.Sequential(
            nn.Linear(d_core + 6, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Linear(192, d_soul),
        )
        self.method_analogy = nn.Sequential(
            nn.Linear(d_core + n_crafts + 1, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Linear(192, d_soul),
        )

        # Dual geography GRL on z_soul
        self.adv_reg = nn.Sequential(nn.Linear(d_soul, 224), nn.GELU(), nn.Linear(224, n_regions))
        self.adv_country = nn.Sequential(nn.Linear(d_soul, 192), nn.GELU(), nn.Linear(192, n_countries))

        # Quadruple invariance GRL on z_core (strip flavor, craft, cook time, and country!)
        self.adv_core_flavor = nn.Sequential(nn.Linear(d_core, 128), nn.GELU(), nn.Linear(128, 6))
        self.adv_core_craft = nn.Sequential(nn.Linear(d_core, 128), nn.GELU(), nn.Linear(128, n_crafts))
        self.adv_core_cook = nn.Sequential(nn.Linear(d_core, 96), nn.GELU(), nn.Linear(96, 1))
        self.adv_core_country = nn.Sequential(nn.Linear(d_core, 160), nn.GELU(), nn.Linear(160, n_countries))

        # Browser-Exported Conditional Hyperregional Decoder (FAL9 v11 flags=3)
        self.region_emb = nn.Embedding(n_regions, emb_dim)
        self.dec1 = nn.Linear(d_soul + emb_dim, d_dec)
        self.dec2 = nn.Linear(d_dec, d_struct)

    def encode(self, x: torch.Tensor):
        h = F.gelu(self.enc_ln(self.enc1(x)))
        h = self.res1(h)
        h = self.res2(h)
        h = self.res3(h)
        z_soul = F.normalize(self.soul_head(h), p=2, dim=-1, eps=1e-6)
        z_core = F.normalize(self.core_head(h), p=2, dim=-1, eps=1e-6)
        flav_cal = torch.sigmoid(self.flavor_cal_head(h))
        craft_cal_logits = self.craft_cal_head(h)
        cook_cal = torch.sigmoid(self.cook_cal_head(h)).squeeze(-1)
        return h, z_soul, z_core, flav_cal, craft_cal_logits, cook_cal

    def decode(self, z_soul: torch.Tensor, region_idx: torch.Tensor) -> torch.Tensor:
        er = self.region_emb(region_idx)
        dh = F.gelu(self.dec1(torch.cat([z_soul, er], dim=-1)))
        return self.dec2(dh)

    def forward(
        self,
        x: torch.Tensor,
        region_idx: torch.Tensor,
        grl_lambda: float = 0.0,
        core_grl_lambda: float = 0.0,
        recon_slice: int = 0,
    ) -> Dict[str, torch.Tensor]:
        h, z_soul, z_core, flav_cal, craft_cal_logits, cook_cal = self.encode(x)
        z_rev = grad_reverse(z_soul, grl_lambda)
        zc_rev = grad_reverse(z_core, core_grl_lambda)
        rs = recon_slice if (0 < recon_slice < z_soul.size(0)) else z_soul.size(0)
        return {
            "z_soul": z_soul,
            "z_core": z_core,
            "reg_logits": self.reg_head(h),
            "country_logits": self.country_head(h),
            "macro_logits": self.macro_head(h),
            "flav_cal": flav_cal,
            "craft_cal_logits": craft_cal_logits,
            "cook_cal": cook_cal,
            "flavor": torch.sigmoid(self.flavor_head(z_soul)),
            "arch_logits": self.archetype_head(z_soul),
            "course_logits": self.course_head(z_soul),
            "craft_logits": self.craft_head(z_soul),
            "fmt_logits": self.format_head(z_soul),
            "base_logits": self.base_head(z_soul),
            "cook_pred": torch.sigmoid(self.cook_head(z_soul)).squeeze(-1),
            "ctx_logits": self.context_head(z_soul),
            "lineage_logits": self.lineage_head(z_soul),
            "core_hero_logits": self.core_hero_head(z_core),
            "core_course_logits": self.core_course_head(z_core),
            "core_lineage_logits": self.core_lineage_head(z_core),
            "core_ctx_logits": self.core_ctx_head(z_core),
            "adv_reg_logits": self.adv_reg(z_rev),
            "adv_country_logits": self.adv_country(z_rev),
            "adv_core_flav": torch.sigmoid(self.adv_core_flavor(zc_rev)),
            "adv_core_craft": self.adv_core_craft(zc_rev),
            "adv_core_cook": torch.sigmoid(self.adv_core_cook(zc_rev)).squeeze(-1),
            "adv_core_country": self.adv_core_country(zc_rev),
            "recon_logits": self.decode(z_soul[:rs], region_idx[:rs]),
        }


# ---------------------------------------------------------------------------
# Contrastive, Disentanglement & Cross-Modal Analogy Objectives
# ---------------------------------------------------------------------------

def cross_country_supcon_loss(
    z_soul: torch.Tensor,
    y_country: torch.Tensor,
    y_arch: torch.Tensor,
    y_course: torch.Tensor,
    y_craft: torch.Tensor,
    y_base: torch.Tensor,
    y_flav: torch.Tensor,
    y_ctx: torch.Tensor | None = None,
    temp: float = 0.09,
    max_sub: int = 512,
) -> torch.Tensor:
    M = min(max_sub, z_soul.size(0))
    z, yc, ya, yco, ycr, yb, yf = (
        z_soul[:M], y_country[:M], y_arch[:M], y_course[:M], y_craft[:M], y_base[:M], y_flav[:M]
    )
    sim = torch.matmul(z, z.T) / temp
    eye = torch.eye(M, dtype=torch.bool, device=z.device)
    diff_country = yc.unsqueeze(1) != yc.unsqueeze(0)
    same_arch = ya.unsqueeze(1) == ya.unsqueeze(0)
    same_course = yco.unsqueeze(1) == yco.unsqueeze(0)
    same_craft = ycr.unsqueeze(1) == ycr.unsqueeze(0)
    same_base = yb.unsqueeze(1) == yb.unsqueeze(0)
    flav_dist = torch.cdist(yf, yf, p=1) * (1.0 / 6.0)

    pos_mask = diff_country & same_arch & same_course & (flav_dist < 0.30) & (~eye)
    has_pos = pos_mask.any(dim=1)
    if not has_pos.any():
        return z.new_tensor(0.0)

    pos_w = pos_mask.float() * (
        1.0 + 0.45 * same_craft.float() + 0.35 * same_base.float() + 0.35 * (flav_dist < 0.16).float()
    )
    thermal_clash = None
    if y_ctx is not None:
        yctx_sub = y_ctx[:M]
        ctx_norm = F.normalize(yctx_sub, p=2, dim=-1, eps=1e-6)
        ctx_sim = torch.matmul(ctx_norm, ctx_norm.T).clamp(0.0, 1.0)
        warm = yctx_sub[:, 6]
        cool = torch.maximum(yctx_sub[:, 7], yctx_sub[:, 9])
        thermal_clash = ((warm.unsqueeze(1) > 0.65) & (cool.unsqueeze(0) > 0.65)) | (
            (cool.unsqueeze(1) > 0.65) & (warm.unsqueeze(0) > 0.65)
        )
        pos_w = pos_w + pos_mask.float() * (0.35 * ctx_sim)
        pos_w = torch.where(thermal_clash, pos_w * 0.45, pos_w)

    same_country_hard_neg = (~diff_country) & ((~same_arch) | (~same_course)) & (~eye)
    sim_adj = sim + same_country_hard_neg.float() * (0.09 / temp)
    if thermal_clash is not None:
        sim_adj = sim_adj + (thermal_clash & same_arch & (~eye)).float() * (0.03 / temp)
    sim_adj = sim_adj.masked_fill(eye, -1e9)
    log_prob = sim_adj - torch.logsumexp(sim_adj, dim=1, keepdim=True)
    return (-(log_prob * pos_w).sum(dim=1) / pos_w.sum(dim=1).clamp(min=1e-6))[has_pos].mean()


def cross_country_lineage_supcon_loss(
    z_soul: torch.Tensor,
    y_country: torch.Tensor,
    y_lineage: torch.Tensor,
    y_course: torch.Tensor,
    y_ctx: torch.Tensor | None = None,
    temp: float = 0.08,
    max_sub: int = 768,
) -> torch.Tensor:
    valid_idx = torch.nonzero(y_lineage >= 0, as_tuple=False).squeeze(-1)
    if valid_idx.numel() < 16:
        return z_soul.new_tensor(0.0)
    if valid_idx.numel() > max_sub:
        valid_idx = valid_idx[:max_sub]
    z = z_soul[valid_idx]
    yc = y_country[valid_idx]
    yl = y_lineage[valid_idx]
    yco = y_course[valid_idx]
    M = z.size(0)
    sim = torch.matmul(z, z.T) / temp
    eye = torch.eye(M, dtype=torch.bool, device=z.device)
    diff_country = yc.unsqueeze(1) != yc.unsqueeze(0)
    same_lineage = yl.unsqueeze(1) == yl.unsqueeze(0)
    same_course = yco.unsqueeze(1) == yco.unsqueeze(0)
    pos_mask = diff_country & same_lineage & (~eye)
    has_pos = pos_mask.any(dim=1)
    if not has_pos.any():
        return z.new_tensor(0.0)

    pos_w = pos_mask.float() * (1.0 + 0.25 * same_course.float())
    sim_adj = sim + ((~diff_country) & (~same_lineage) & (~eye)).float() * (0.09 / temp)
    if y_ctx is not None:
        yctx_sub = y_ctx[valid_idx]
        ctx_norm = F.normalize(yctx_sub, p=2, dim=-1, eps=1e-6)
        ctx_sim = torch.matmul(ctx_norm, ctx_norm.T).clamp(0.0, 1.0)
        warm = yctx_sub[:, 6]
        cool = torch.maximum(yctx_sub[:, 7], yctx_sub[:, 9])
        thermal_clash = ((warm.unsqueeze(1) > 0.65) & (cool.unsqueeze(0) > 0.65)) | (
            (cool.unsqueeze(1) > 0.65) & (warm.unsqueeze(0) > 0.65)
        )
        pos_w = pos_w + pos_mask.float() * (0.40 * ctx_sim)
        pos_w = torch.where(thermal_clash, pos_w * 0.50, pos_w)
        sim_adj = sim_adj + (thermal_clash & (~same_lineage) & (~eye)).float() * (0.06 / temp)
        sim_adj = sim_adj + ((ctx_sim < 0.25) & same_course & (~same_lineage) & (~eye)).float() * (0.04 / temp)

    sim_adj = sim_adj.masked_fill(eye, -1e9)
    log_prob = sim_adj - torch.logsumexp(sim_adj, dim=1, keepdim=True)
    return (-(log_prob * pos_w).sum(dim=1) / pos_w.sum(dim=1).clamp(min=1e-6))[has_pos].mean()


def core_invariance_supcon_loss(
    z_core: torch.Tensor,
    y_hero: torch.Tensor,
    y_lineage: torch.Tensor,
    y_arch: torch.Tensor,
    y_course: torch.Tensor,
    y_flav: torch.Tensor,
    y_craft: torch.Tensor,
    y_cook: torch.Tensor,
    y_ctx: torch.Tensor | None = None,
    temp: float = 0.09,
    max_sub: int = 640,
) -> torch.Tensor:
    """
    Flavor- & Method-Invariant Core DNA SupCon Loss on `z_core[48]`.
    Pulls together dishes sharing the same culinary core (same sweet/savory polarity +
    same hero protein/fruit OR same lineage/archetype) WITH EXTRA REWARD when their
    flavor profile differs OR their craft lane differs OR their cook time differs!
    Hard-negatives: different-hero/different-lineage dishes that happen to share
    the same flavor or cooking craft!
    """
    M = min(max_sub, z_core.size(0))
    z = z_core[:M]
    yh = y_hero[:M]
    yl = y_lineage[:M]
    ya = y_arch[:M]
    yco = y_course[:M]
    yf = y_flav[:M]
    ycr = y_craft[:M]
    yck = y_cook[:M]

    sim = torch.matmul(z, z.T) / temp
    eye = torch.eye(M, dtype=torch.bool, device=z.device)

    is_sw = yco == 3
    same_pol = is_sw.unsqueeze(1) == is_sw.unsqueeze(0)
    same_hero = yh.unsqueeze(1) == yh.unsqueeze(0)
    both_lin = (yl.unsqueeze(1) >= 0) & (yl.unsqueeze(0) >= 0)
    same_lin = both_lin & (yl.unsqueeze(1) == yl.unsqueeze(0))
    same_arch = ya.unsqueeze(1) == ya.unsqueeze(0)
    same_course = yco.unsqueeze(1) == yco.unsqueeze(0)

    # Core culinary twins: same polarity AND (same hero + same course/arch, OR same lineage)
    pos_mask = same_pol & ((same_hero & (same_course | same_arch)) | same_lin) & (~eye)
    has_pos = pos_mask.any(dim=1)
    if not has_pos.any():
        return z.new_tensor(0.0)

    # Extra importance when flavor OR craft lane OR cook time actually TRANSFORMS!
    flav_dist = torch.cdist(yf, yf, p=1) * (1.0 / 6.0)
    diff_craft = (ycr.unsqueeze(1) != ycr.unsqueeze(0)).float()
    diff_time = ((yck.unsqueeze(1) - yck.unsqueeze(0)).abs() > 0.16).float()
    diff_flav = (flav_dist > 0.18).float()

    pos_w = pos_mask.float() * (
        1.0
        + 0.75 * same_lin.float()
        + 0.55 * same_hero.float()
        + 0.70 * diff_flav
        + 0.75 * diff_craft
        + 0.45 * diff_time
    )
    if y_ctx is not None:
        # Preserve role/occasion similarity (dims 0..5, 10..15) while ignoring thermal dims 6..9!
        role_cols = [0, 1, 2, 3, 4, 5, 10, 11, 13, 14, 15]
        r_ctx = F.normalize(y_ctx[:M, role_cols], p=2, dim=-1, eps=1e-6)
        role_sim = torch.matmul(r_ctx, r_ctx.T).clamp(0.0, 1.0)
        pos_w = pos_w + pos_mask.float() * (0.30 * role_sim)

    # Hard negatives: different hero & different lineage that happen to share the same craft or flavor!
    diff_core = (~same_hero) & (~same_lin) & (~eye)
    same_craft_neg = diff_core & (ycr.unsqueeze(1) == ycr.unsqueeze(0))
    same_flav_neg = diff_core & (flav_dist < 0.14)
    sim_adj = sim + same_craft_neg.float() * (0.07 / temp) + same_flav_neg.float() * (0.07 / temp)
    sim_adj = sim_adj.masked_fill(eye, -1e9)

    log_prob = sim_adj - torch.logsumexp(sim_adj, dim=1, keepdim=True)
    return (-(log_prob * pos_w).sum(dim=1) / pos_w.sum(dim=1).clamp(min=1e-6))[has_pos].mean()


def cross_modal_analogy_loss(
    model: FlavorNetV11,
    z_core: torch.Tensor,
    z_soul: torch.Tensor,
    y_hero: torch.Tensor,
    y_lineage: torch.Tensor,
    y_course: torch.Tensor,
    y_flav: torch.Tensor,
    y_craft_soft: torch.Tensor,
    y_craft: torch.Tensor,
    y_cook: torch.Tensor,
    max_sub: int = 512,
    temp: float = 0.08,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Explicit Vector-Arithmetic Analogy Supervision:
      1) Flavor Analogy:  f(z_core[A], flav[B] - flav[A]) -> z_soul[B]
         on pairs (A, B) sharing core hero/lineage & polarity with genuine flavor shift!
      2) Method Analogy:  g(z_core[A], craft_soft[B], log_cook[B]) -> z_soul[B]
         on pairs (A, B) sharing core hero/lineage & polarity with different craft/time!
    """
    M = min(max_sub, z_core.size(0))
    zc = z_core[:M]
    zs = z_soul[:M].detach()  # target manifold anchor; grads sculpt z_core + analogy net!
    yh = y_hero[:M]
    yl = y_lineage[:M]
    yco = y_course[:M]
    yf = y_flav[:M]
    ycs = y_craft_soft[:M]
    ycr = y_craft[:M]
    yck = y_cook[:M]

    eye = torch.eye(M, dtype=torch.bool, device=zc.device)
    is_sw = yco == 3
    same_pol = is_sw.unsqueeze(1) == is_sw.unsqueeze(0)
    same_hero = yh.unsqueeze(1) == yh.unsqueeze(0)
    both_lin = (yl.unsqueeze(1) >= 0) & (yl.unsqueeze(0) >= 0)
    same_lin = both_lin & (yl.unsqueeze(1) == yl.unsqueeze(0))
    same_core = same_pol & (same_hero | same_lin) & (~eye)

    # 1. Flavor-shift analogy pairs: same core + meaningful flavor shift (L1 > 0.16)
    flav_dist = torch.cdist(yf, yf, p=1) * (1.0 / 6.0)
    f_cand = same_core & (flav_dist > 0.16)
    f_has = f_cand.any(dim=1)
    l_f_analogy = zc.new_tensor(0.0)
    if f_has.sum() >= 16:
        # Pick the strongest flavor-shifted same-core partner B for each A
        f_score = torch.where(f_cand, flav_dist + 0.15 * same_lin.float(), zc.new_tensor(-1.0))
        b_idx = f_score.argmax(dim=1)[f_has]
        a_idx = torch.nonzero(f_has, as_tuple=False).squeeze(-1)
        df = yf[b_idx] - yf[a_idx]
        pred_z = F.normalize(model.flavor_analogy(torch.cat([zc[a_idx], df], dim=-1)), p=2, dim=-1, eps=1e-6)
        logits = torch.matmul(pred_z, zs.T) / temp
        l_f_analogy = F.cross_entropy(logits, b_idx)

    # 2. Method×Time-shift analogy pairs: same core + different craft lane or big time shift
    diff_method = (ycr.unsqueeze(1) != ycr.unsqueeze(0)) | ((yck.unsqueeze(1) - yck.unsqueeze(0)).abs() > 0.18)
    m_cand = same_core & diff_method
    m_has = m_cand.any(dim=1)
    l_m_analogy = zc.new_tensor(0.0)
    if m_has.sum() >= 16:
        m_score = torch.where(
            m_cand,
            (yck.unsqueeze(1) - yck.unsqueeze(0)).abs() + 0.25 * (ycr.unsqueeze(1) != ycr.unsqueeze(0)).float() + 0.15 * same_lin.float(),
            zc.new_tensor(-1.0),
        )
        b_idx = m_score.argmax(dim=1)[m_has]
        a_idx = torch.nonzero(m_has, as_tuple=False).squeeze(-1)
        m_in = torch.cat([zc[a_idx], ycs[b_idx], yck[b_idx].unsqueeze(-1)], dim=-1)
        pred_z = F.normalize(model.method_analogy(m_in), p=2, dim=-1, eps=1e-6)
        logits = torch.matmul(pred_z, zs.T) / temp
        l_m_analogy = F.cross_entropy(logits, b_idx)

    return l_f_analogy, l_m_analogy


def orthogonality_loss(z: torch.Tensor, cond_probs: torch.Tensor) -> torch.Tensor:
    zs = z - z.mean(dim=0, keepdim=True)
    gp = cond_probs - cond_probs.mean(dim=0, keepdim=True)
    cov = torch.matmul(zs.T, gp) / max(1, z.size(0) - 1)
    return (cov ** 2).mean()


def pack_csr_to_padded(indptr: np.ndarray, indices: np.ndarray, data: np.ndarray, k_max: int = 40) -> Tuple[np.ndarray, np.ndarray]:
    n = len(indptr) - 1
    lens = np.diff(indptr)
    row_ids = np.repeat(np.arange(n, dtype=np.int32), lens)
    starts = np.repeat(indptr[:-1], lens)
    col_pos = np.arange(len(indices), dtype=np.int32) - starts
    keep = col_pos < k_max
    pad_idx = np.zeros((n, k_max), dtype=np.int16)
    pad_val = np.zeros((n, k_max), dtype=np.float16)
    pad_idx[row_ids[keep], col_pos[keep]] = indices[keep].astype(np.int16)
    pad_val[row_ids[keep], col_pos[keep]] = data[keep].astype(np.float16)
    return pad_idx, pad_val


# ---------------------------------------------------------------------------
# Held-Out Benchmark (Globe + Flavor-Shift + Method×Time Physics + Invariance)
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_heldout(
    model: FlavorNetV11,
    val_idx: torch.Tensor,
    t_idx: torch.Tensor,
    t_val: torch.Tensor,
    t_hash: torch.Tensor,
    hash_scale: float,
    t_reg: torch.Tensor,
    t_country: torch.Tensor,
    t_mac: torch.Tensor,
    t_flav: torch.Tensor,
    t_arch: torch.Tensor,
    t_fmt: torch.Tensor,
    t_base: torch.Tensor,
    t_course: torch.Tensor,
    t_craft: torch.Tensor,
    t_craft_soft: torch.Tensor,
    t_cook: torch.Tensor,
    t_hero: torch.Tensor,
    d_struct: int,
    device: torch.device,
    t_text_svd: torch.Tensor | None = None,
    t_ctx: torch.Tensor | None = None,
    t_clim_oh: torch.Tensor | None = None,
    t_lineage: torch.Tensor | None = None,
) -> Dict[str, float]:
    model.eval()
    n_val = int(val_idx.numel())
    has_ctx = t_ctx is not None
    has_svd = t_text_svd is not None
    has_lin = t_lineage is not None

    all_zs = torch.empty((n_val, model.d_soul), device=device, dtype=torch.float32)
    all_zc = torch.empty((n_val, model.d_core), device=device, dtype=torch.float32)
    all_pf = torch.empty((n_val, 6), device=device, dtype=torch.float32)
    all_pcr = torch.empty((n_val, 7), device=device, dtype=torch.float32)
    all_pck = torch.empty((n_val,), device=device, dtype=torch.float32)

    reg_ok = country_ok = mac_ok = arch_ok = course_ok = craft_ok = craft_cal_ok = fmt_ok = base_ok = 0
    adv_c_ok = core_hero_ok = core_course_ok = adv_core_craft_ok = adv_core_c_ok = 0
    flav_mae_sum = flav_cal_mae_sum = cook_mae_min_sum = 0.0
    cook_ss_res = 0.0
    ctx_mae_sum = 0.0
    lin_ok = lin_tot = 0

    BS = 2048
    xs_buf = torch.zeros((BS, d_struct), device=device, dtype=torch.float32)
    val_true_cook = t_cook[val_idx]
    cook_mean = float(val_true_cook.mean().item())
    cook_ss_tot = float(((val_true_cook - cook_mean) ** 2).sum().item())

    for start in range(0, n_val, BS):
        end = min(n_val, start + BS)
        b = end - start
        idx = val_idx[start:end]
        xs = xs_buf[:b]
        xs.zero_()
        xs.scatter_(1, t_idx[idx].long(), t_val[idx].float())
        xh = t_hash[idx].float() * hash_scale
        parts = [xs, xh]
        if has_svd: parts.append(t_text_svd[idx] * TEXT_SVD_SCALE)
        if has_ctx: parts.append(t_ctx[idx] * CTX_INPUT_SCALE)
        if t_clim_oh is not None: parts.append(t_clim_oh[idx])
        xb = F.normalize(torch.cat(parts, dim=1), p=2, dim=1, eps=1e-6)

        yr, yc, ym = t_reg[idx].long(), t_country[idx].long(), t_mac[idx].long()
        yf, ya, yfm, yb = t_flav[idx], t_arch[idx].long(), t_fmt[idx].long(), t_base[idx].long()
        yco, ycr, yck, yh = t_course[idx].long(), t_craft[idx].long(), t_cook[idx], t_hero[idx].long()

        out = model(xb, yr, grl_lambda=0.0, core_grl_lambda=0.0)
        all_zs[start:end] = out["z_soul"]
        all_zc[start:end] = out["z_core"]
        all_pf[start:end] = out["flav_cal"]
        all_pcr[start:end] = F.softmax(out["craft_cal_logits"], dim=-1)
        all_pck[start:end] = out["cook_cal"]

        reg_ok += int((out["reg_logits"].argmax(-1) == yr).sum().item())
        country_ok += int((out["country_logits"].argmax(-1) == yc).sum().item())
        mac_ok += int((out["macro_logits"].argmax(-1) == ym).sum().item())
        arch_ok += int((out["arch_logits"].argmax(-1) == ya).sum().item())
        course_ok += int((out["course_logits"].argmax(-1) == yco).sum().item())
        craft_ok += int((out["craft_logits"].argmax(-1) == ycr).sum().item())
        craft_cal_ok += int((out["craft_cal_logits"].argmax(-1) == ycr).sum().item())
        fmt_ok += int((out["fmt_logits"].argmax(-1) == yfm).sum().item())
        base_ok += int((out["base_logits"].argmax(-1) == yb).sum().item())
        adv_c_ok += int((out["adv_country_logits"].argmax(-1) == yc).sum().item())

        core_hero_ok += int((out["core_hero_logits"].argmax(-1) == yh).sum().item())
        core_course_ok += int((out["core_course_logits"].argmax(-1) == yco).sum().item())
        adv_core_craft_ok += int((out["adv_core_craft"].argmax(-1) == ycr).sum().item())
        adv_core_c_ok += int((out["adv_core_country"].argmax(-1) == yc).sum().item())

        flav_mae_sum += float((out["flavor"] - yf).abs().mean(-1).sum().item())
        flav_cal_mae_sum += float((out["flav_cal"] - yf).abs().mean(-1).sum().item())

        pred_mins = torch.expm1(out["cook_cal"].clamp(0, 1) * LOG_COOK_CAP_V11)
        true_mins = torch.expm1(yck.clamp(0, 1) * LOG_COOK_CAP_V11)
        cook_mae_min_sum += float((pred_mins - true_mins).abs().sum().item())
        cook_ss_res += float(((out["cook_cal"] - yck) ** 2).sum().item())

        if has_ctx:
            ctx_mae_sum += float((torch.sigmoid(out["ctx_logits"]) - t_ctx[idx]).abs().mean(-1).sum().item())
        if has_lin:
            ylin = t_lineage[idx].long()
            valid = ylin >= 0
            if valid.any():
                lin_ok += int((out["lineage_logits"][valid].argmax(-1) == ylin[valid]).sum().item())
                lin_tot += int(valid.sum().item())

    # 1. Cross-Country Globe Twin Retrieval (z_soul[80])
    q_n = min(3072, n_val)
    val_country = t_country[val_idx]
    val_arch = t_arch[val_idx]
    val_course = t_course[val_idx]
    val_hero = t_hero[val_idx]
    val_craft = t_craft[val_idx]
    val_flav = t_flav[val_idx]
    val_lin = t_lineage[val_idx] if has_lin else None
    val_ctx_norm = F.normalize(t_ctx[val_idx], p=2, dim=-1, eps=1e-6) if has_ctx else None

    top1_arch = top5_arch = top1_course = top1_lin = top5_lin = lin_q_tot = 0
    twin_ctx_cos = 0.0
    for qs in range(0, q_n, 512):
        qe = min(q_n, qs + 512)
        sim = torch.matmul(all_zs[qs:qe], all_zs.T)
        sim.masked_fill_(val_country[qs:qe].unsqueeze(1) == val_country.unsqueeze(0), -1e9)
        top5 = sim.topk(5, dim=1).indices
        t1 = top5[:, 0]
        top1_arch += int((val_arch[t1] == val_arch[qs:qe]).sum().item())
        top5_arch += int((val_arch[top5] == val_arch[qs:qe].unsqueeze(1)).any(dim=1).sum().item())
        top1_course += int((val_course[t1] == val_course[qs:qe]).sum().item())
        if val_ctx_norm is not None:
            twin_ctx_cos += float((val_ctx_norm[t1] * val_ctx_norm[qs:qe]).sum(-1).sum().item())
        if val_lin is not None:
            ql = val_lin[qs:qe]
            qv = ql >= 0
            if qv.any():
                lin_q_tot += int(qv.sum().item())
                top1_lin += int((val_lin[t1][qv] == ql[qv]).sum().item())
                top5_lin += int((val_lin[top5][qv] == ql[qv].unsqueeze(1)).any(dim=1).sum().item())

    # 2. V11 Flavor-Shift Retrieval Benchmark (z_core[48] + calibrated flavor vs z_soul[80] baseline!)
    # For 1,024 queries across all 6 axes (+0.45 pull), measure:
    #   - hero/polarity preservation %
    #   - genuine flavor-shift hit rate % (candidate moves >= +0.18 on pulled axis!)
    f_qn = min(1024, n_val)
    f_hero_ok_v11 = f_shift_ok_v11 = f_hero_ok_soul = f_shift_ok_soul = 0
    f_total = 0
    val_is_sw = (val_course == 3)
    for ax in range(6):
        # Test pulling axis `ax` UP on queries where axis `ax` < 0.65
        q_mask = (val_flav[:f_qn, ax] < 0.65)
        if ax == 1:  # fiery shift mainly meaningful on savory
            q_mask = q_mask & (~val_is_sw[:f_qn])
        q_ids = torch.nonzero(q_mask, as_tuple=False).squeeze(-1)[:256]
        if q_ids.numel() == 0:
            continue
        # Pool score: 0.55*coreDot + 0.45*(target_ax_delta - 0.25*other_drift) within same polarity
        same_pol = val_is_sw[q_ids].unsqueeze(1) == val_is_sw.unsqueeze(0)
        not_self = q_ids.unsqueeze(1) != torch.arange(n_val, device=device).unsqueeze(0)
        valid_m = same_pol & not_self
        delta_ax = all_pf[:, ax].unsqueeze(0) - all_pf[q_ids, ax].unsqueeze(1)
        # V11 z_core
        sc_v11 = 0.58 * torch.matmul(all_zc[q_ids], all_zc.T) + 0.52 * delta_ax
        sc_v11.masked_fill_(~valid_m, -1e9)
        t1_v11 = sc_v11.argmax(dim=1)
        # Baseline z_soul
        sc_soul = 0.58 * torch.matmul(all_zs[q_ids], all_zs.T) + 0.52 * delta_ax
        sc_soul.masked_fill_(~valid_m, -1e9)
        t1_soul = sc_soul.argmax(dim=1)

        f_total += int(q_ids.numel())
        f_hero_ok_v11 += int((val_hero[t1_v11] == val_hero[q_ids]).sum().item())
        f_shift_ok_v11 += int(((val_flav[t1_v11, ax] - val_flav[q_ids, ax]) >= 0.18).sum().item())
        f_hero_ok_soul += int((val_hero[t1_soul] == val_hero[q_ids]).sum().item())
        f_shift_ok_soul += int(((val_flav[t1_soul, ax] - val_flav[q_ids, ax]) >= 0.18).sum().item())

    # 3. V11 Method×Time-Shift Retrieval Benchmark (cross-lane shift preserving hero!)
    m_qn = min(1024, n_val)
    m_hero_ok_v11 = m_lane_ok_v11 = m_hero_ok_soul = m_lane_ok_soul = 0
    m_total = 0
    for target_lane in (0, 1, 2, 3, 5, 6):
        q_ids = torch.nonzero((val_craft[:m_qn] != target_lane) & (~val_is_sw[:m_qn]), as_tuple=False).squeeze(-1)[:200]
        if q_ids.numel() == 0:
            continue
        same_pol = (~val_is_sw).unsqueeze(0).expand(q_ids.numel(), -1)
        not_self = q_ids.unsqueeze(1) != torch.arange(n_val, device=device).unsqueeze(0)
        valid_m = same_pol & not_self
        lane_p = all_pcr[:, target_lane].unsqueeze(0)

        sc_v11 = 0.55 * torch.matmul(all_zc[q_ids], all_zc.T) + 0.45 * lane_p
        sc_v11.masked_fill_(~valid_m, -1e9)
        t1_v11 = sc_v11.argmax(dim=1)

        sc_soul = 0.55 * torch.matmul(all_zs[q_ids], all_zs.T) + 0.45 * lane_p
        sc_soul.masked_fill_(~valid_m, -1e9)
        t1_soul = sc_soul.argmax(dim=1)

        m_total += int(q_ids.numel())
        m_hero_ok_v11 += int((val_hero[t1_v11] == val_hero[q_ids]).sum().item())
        m_lane_ok_v11 += int((val_craft[t1_v11] == target_lane).sum().item())
        m_hero_ok_soul += int((val_hero[t1_soul] == val_hero[q_ids]).sum().item())
        m_lane_ok_soul += int((val_craft[t1_soul] == target_lane).sum().item())

    cook_r2 = 1.0 - (cook_ss_res / max(1e-6, cook_ss_tot))

    return {
        "val_n": n_val,
        "leaf_acc": 100.0 * reg_ok / n_val,
        "country_acc": 100.0 * country_ok / n_val,
        "macro_acc": 100.0 * mac_ok / n_val,
        "arch_acc": 100.0 * arch_ok / n_val,
        "course_acc": 100.0 * course_ok / n_val,
        "craft_acc": 100.0 * craft_ok / n_val,
        "craft_cal_acc": 100.0 * craft_cal_ok / n_val,
        "fmt_acc": 100.0 * fmt_ok / n_val,
        "base_acc": 100.0 * base_ok / n_val,
        "adv_country_acc": 100.0 * adv_c_ok / n_val,
        "flav_mae": flav_mae_sum / n_val,
        "flav_cal_mae": flav_cal_mae_sum / n_val,
        "cook_mae_min": cook_mae_min_sum / n_val,
        "cook_log_r2": cook_r2,
        "ctx_mae": ctx_mae_sum / n_val if has_ctx else 0.0,
        "lineage_acc": 100.0 * lin_ok / max(1, lin_tot),
        "xcountry_twin_top1_arch": 100.0 * top1_arch / q_n,
        "xcountry_twin_top5_arch": 100.0 * top5_arch / q_n,
        "xcountry_twin_top1_course": 100.0 * top1_course / q_n,
        "xcountry_twin_top1_lineage": 100.0 * top1_lin / max(1, lin_q_tot),
        "xcountry_twin_top5_lineage": 100.0 * top5_lin / max(1, lin_q_tot),
        "xcountry_twin_ctx_cos": twin_ctx_cos / q_n if has_ctx else 0.0,
        # V11 Disentangled z_core metrics
        "core_hero_acc": 100.0 * core_hero_ok / n_val,
        "core_course_acc": 100.0 * core_course_ok / n_val,
        "adv_core_craft_acc": 100.0 * adv_core_craft_ok / n_val,
        "adv_core_country_acc": 100.0 * adv_core_c_ok / n_val,
        "flavor_shift_hero_v11": 100.0 * f_hero_ok_v11 / max(1, f_total),
        "flavor_shift_hit_v11": 100.0 * f_shift_ok_v11 / max(1, f_total),
        "flavor_shift_hero_soul": 100.0 * f_hero_ok_soul / max(1, f_total),
        "flavor_shift_hit_soul": 100.0 * f_shift_ok_soul / max(1, f_total),
        "method_shift_hero_v11": 100.0 * m_hero_ok_v11 / max(1, m_total),
        "method_shift_lane_v11": 100.0 * m_lane_ok_v11 / max(1, m_total),
        "method_shift_hero_soul": 100.0 * m_hero_ok_soul / max(1, m_total),
        "method_shift_lane_soul": 100.0 * m_lane_ok_soul / max(1, m_total),
    }


def resolve_proc_dir(override: str | None = None) -> Path:
    if override:
        return Path(override)
    for cand in (BASE_DIR / "processed_v9_countries", MAIN_REPO_ML / "processed_v9_countries", BASE_DIR / "processed_v9"):
        if (cand / "train_data_v9.npz").exists():
            return cand
    return BASE_DIR / "processed_v9_countries"


def main() -> None:
    ap = argparse.ArgumentParser(description="Train FlavorNet-V11 on Apple Silicon MPS")
    ap.add_argument("--proc-dir", type=str, default=None)
    ap.add_argument("--epochs", type=int, default=26)
    ap.add_argument("--steps-per-epoch", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=4.2e-3)
    ap.add_argument("--d-enc", type=int, default=576)
    ap.add_argument("--d-dec", type=int, default=464)
    ap.add_argument("--d-soul", type=int, default=80)
    ap.add_argument("--d-core", type=int, default=48)
    args = ap.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)

    proc_dir = resolve_proc_dir(args.proc_dir)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    vocab = json.loads((proc_dir / "vocab_v9.json").read_text(encoding="utf-8"))
    n_regions = int(vocab["n_regions"])
    n_countries = int(vocab["n_countries"])
    n_macros = int(vocab["n_macros"])
    n_archetypes = int(vocab.get("n_archetypes", 24))
    d_struct = int(vocab["d_struct"])
    base_d_in = int(vocab["d_in"])
    n_ing = len(vocab["ingredients"])
    EMB_DIM = 32
    K_MAX = 40

    t_load0 = time.perf_counter()
    npz = np.load(proc_dir / "train_data_v9.npz")
    v11 = np.load(proc_dir / "v11_targets.npz")
    ctx_npz = np.load(proc_dir / "context_v10.npz")
    ctx_meta = json.loads((proc_dir / "context_meta_v10.json").read_text(encoding="utf-8"))
    lineage_names = list(ctx_meta.get("lineage_names") or [])

    tr_pad_idx, tr_pad_val = pack_csr_to_padded(npz["tr_indptr"], npz["tr_indices"], npz["tr_data"], k_max=K_MAX)
    cat_pad_idx, cat_pad_val = pack_csr_to_padded(npz["cat_indptr"], npz["cat_indices"], npz["cat_data"], k_max=K_MAX)
    hash_scale = float(npz["hash_scale"])

    y_reg_np = npz["y_region"].astype(np.int64)
    y_country_np = npz["y_country"].astype(np.int64)
    y_arch_np = npz["y_archetype"].astype(np.int64)
    y_course_np = npz["y_course"].astype(np.int64)
    y_craft_np = v11["tr_craft_v11"].astype(np.int64)
    is_val_np = npz["is_val"].astype(bool)

    N = len(y_reg_np)
    N_cat = cat_pad_idx.shape[0]
    train_pool_np = np.nonzero(~is_val_np)[0].astype(np.int32)
    val_pool_np = np.nonzero(is_val_np)[0].astype(np.int32)

    tr_svd_np = np.asarray(ctx_npz["tr_text_svd"], dtype=np.float32)
    cat_svd_np = np.asarray(ctx_npz["cat_text_svd"], dtype=np.float32)
    n_text_svd = int(tr_svd_np.shape[1])

    tr_ctx_np = np.clip(np.asarray(ctx_npz["tr_ctx"], dtype=np.float32), 0.0, 1.0)
    cat_ctx_np = np.clip(np.asarray(ctx_npz["cat_ctx"], dtype=np.float32), 0.0, 1.0)
    n_context = int(tr_ctx_np.shape[1])

    tr_cl_np = np.clip(np.asarray(ctx_npz["tr_climate"], dtype=np.int64), 0, N_CLIMATE - 1)
    cat_cl_np = np.clip(np.asarray(ctx_npz["cat_climate"], dtype=np.int64), 0, N_CLIMATE - 1)

    tr_lineage_np = np.asarray(ctx_npz["tr_equiv_lineage"], dtype=np.int32)
    n_lineages = max(len(lineage_names), int(tr_lineage_np.max()) + 1)

    d_in = base_d_in + n_text_svd + n_context + N_CLIMATE

    print(
        f"=== Training FlavorNet-V11 ({n_regions} Countries / {n_archetypes} Arch / {n_lineages} Lineages / "
        f"3x SwiGLU[{args.d_enc}] -> z_soul[{args.d_soul}] + z_core[{args.d_core}], dec[{args.d_dec}]) on {device} ===",
        flush=True,
    )

    # Move all tensors resident onto MPS
    t_idx = torch.from_numpy(tr_pad_idx).to(device)
    t_val = torch.from_numpy(tr_pad_val).to(device)
    t_hash = torch.from_numpy(npz["tr_hash_q"]).to(device)
    t_text_svd = torch.from_numpy(tr_svd_np).to(device)
    c_text_svd = torch.from_numpy(cat_svd_np).to(device)
    t_ctx = torch.from_numpy(tr_ctx_np).to(device)
    c_ctx = torch.from_numpy(cat_ctx_np).to(device)
    t_clim_oh = F.one_hot(torch.from_numpy(tr_cl_np).to(device), num_classes=N_CLIMATE).float() * CLIMATE_INPUT_SCALE
    c_clim_oh = F.one_hot(torch.from_numpy(cat_cl_np).to(device), num_classes=N_CLIMATE).float() * CLIMATE_INPUT_SCALE
    t_lineage = torch.from_numpy(tr_lineage_np).to(device)

    t_reg = torch.from_numpy(y_reg_np.astype(np.int32)).to(device)
    t_country = torch.from_numpy(y_country_np.astype(np.int32)).to(device)
    t_mac = torch.from_numpy(npz["y_macro"].astype(np.int32)).to(device)
    t_flav = torch.from_numpy(v11["tr_flavor_v11"].astype(np.float32)).to(device)
    t_arch = torch.from_numpy(y_arch_np.astype(np.int32)).to(device)
    t_fmt = torch.from_numpy(npz["y_format"].astype(np.int32)).to(device)
    t_base = torch.from_numpy(npz["y_base"].astype(np.int32)).to(device)
    t_course = torch.from_numpy(y_course_np.astype(np.int32)).to(device)
    t_craft = torch.from_numpy(y_craft_np.astype(np.int32)).to(device)
    t_craft_soft = torch.from_numpy(v11["tr_craft_soft"].astype(np.float32)).to(device)
    t_cook = torch.from_numpy(v11["tr_log_cook_v11"].astype(np.float32)).to(device)
    t_hero = torch.from_numpy(v11["tr_core_hero"].astype(np.int32)).to(device)
    val_idx_t = torch.from_numpy(val_pool_np).to(device)

    if device.type == "mps":
        torch.mps.synchronize()
    print(f"  Loaded & packed {N:,} recipes ({len(train_pool_np):,} train / {len(val_pool_np):,} val) + {N_cat:,} catalog in {time.perf_counter()-t_load0:.2f}s", flush=True)

    # Balanced sampling weights over train_pool_np
    tr_regs = y_reg_np[train_pool_np]
    tr_archs = y_arch_np[train_pool_np]
    reg_counts = np.bincount(tr_regs, minlength=n_regions).astype(np.float64)
    arch_counts = np.bincount(tr_archs, minlength=n_archetypes).astype(np.float64)
    w_reg = np.where(reg_counts > 0, reg_counts ** (-0.76), 0.0)[tr_regs]
    w_arch = np.where(arch_counts > 0, arch_counts ** (-0.22), 0.0)[tr_archs]
    sample_probs = w_reg * w_arch
    sample_probs /= sample_probs.sum()
    sample_cdf = np.cumsum(sample_probs)
    sample_cdf[-1] = 1.0

    pos_weight = torch.full((d_struct,), 16.0, device=device)
    pos_weight[n_ing:d_struct] = 6.0

    craft_c = np.bincount(y_craft_np[train_pool_np], minlength=7).astype(np.float32)
    craft_w = torch.tensor(np.clip((craft_c.mean() / np.maximum(craft_c, 1.0)) ** 0.35, 0.5, 3.0), device=device)
    course_c = np.bincount(y_course_np[train_pool_np], minlength=4).astype(np.float32)
    course_w = torch.tensor(np.clip((course_c.mean() / np.maximum(course_c, 1.0)) ** 0.30, 0.6, 2.5), device=device)
    arch_c = np.bincount(tr_archs, minlength=n_archetypes).astype(np.float32)
    arch_w = torch.tensor(np.clip((arch_c.mean() / np.maximum(arch_c, 1.0)) ** 0.30, 0.5, 3.0), device=device)
    tr_lins_pos = tr_lineage_np[train_pool_np]
    tr_lins_pos = tr_lins_pos[tr_lins_pos >= 0]
    lin_c = np.bincount(tr_lins_pos, minlength=n_lineages).astype(np.float32)
    lin_w = torch.tensor(np.clip((float(lin_c[lin_c > 0].mean()) / np.maximum(lin_c, 1.0)) ** 0.25, 0.5, 3.0), device=device)
    hero_c = np.bincount(v11["tr_core_hero"][train_pool_np], minlength=N_HERO_GROUPS).astype(np.float32)
    hero_w = torch.tensor(np.clip((float(hero_c[hero_c > 0].mean()) / np.maximum(hero_c, 1.0)) ** 0.25, 0.6, 2.5), device=device)

    model = FlavorNetV11(
        d_in=d_in,
        d_struct=d_struct,
        d_enc=args.d_enc,
        d_dec=args.d_dec,
        d_soul=args.d_soul,
        d_core=args.d_core,
        n_regions=n_regions,
        n_countries=n_countries,
        n_macros=n_macros,
        n_archetypes=n_archetypes,
        n_context=n_context,
        n_lineages=n_lineages,
        n_heroes=N_HERO_GROUPS,
        emb_dim=EMB_DIM,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Model parameters: {n_params:,} (decoder-only browser export!)", flush=True)

    EPOCHS = args.epochs
    STEPS = args.steps_per_epoch
    BS = args.batch_size
    total_steps = EPOCHS * STEPS

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1.5e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=total_steps, pct_start=0.12,
        anneal_strategy="cos", div_factor=10.0, final_div_factor=35.0,
    )

    rng = np.random.default_rng(42)
    RECON_SLICE = min(1024, BS)
    xs_buf = torch.zeros((BS, d_struct), device=device, dtype=torch.float32)
    xt_buf = torch.zeros((RECON_SLICE, d_struct), device=device, dtype=torch.float32)

    t0 = time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        progress = max(0.0, (epoch - 2) / max(1, EPOCHS - 5))
        grl_lambda = float(0.36 * min(1.0, progress))
        core_grl_lambda = float(0.42 * min(1.0, progress))

        draw_pos = np.searchsorted(sample_cdf, rng.random((STEPS, BS)))
        epoch_idx_t = torch.from_numpy(train_pool_np[draw_pos]).to(device)

        acc_loss = torch.zeros((), device=device)
        acc_core = torch.zeros((), device=device)
        acc_ana = torch.zeros((), device=device)
        acc_arch_ok = torch.zeros((), device=device)
        acc_hero_ok = torch.zeros((), device=device)
        acc_ccraft_ok = torch.zeros((), device=device)

        for step in range(STEPS):
            idx = epoch_idx_t[step]
            f_idx = t_idx[idx].long()
            f_val = t_val[idx].float()

            xs_buf.zero_()
            xt_buf.zero_()
            xt_buf.scatter_(1, f_idx[:RECON_SLICE], (f_val[:RECON_SLICE] > 0).float())

            # On-device pantry/hash dropout augmentation
            r_aug = torch.rand(BS, device=device)
            pantry = r_aug < 0.20
            hash_only = (r_aug >= 0.20) & (r_aug < 0.28)
            drop_mask = pantry.unsqueeze(1) & ((f_idx >= n_ing) | (torch.rand((BS, K_MAX), device=device) < 0.42))
            kept = torch.where(drop_mask, torch.zeros_like(f_val), f_val)
            too_few = (kept > 0).sum(dim=1) < 2
            aug_val = torch.where(too_few.unsqueeze(1), f_val, kept)
            aug_val = torch.where(hash_only.unsqueeze(1), torch.zeros_like(aug_val), aug_val)
            anorm = aug_val.norm(dim=1, keepdim=True).clamp(min=1e-6)
            aug_val = torch.where(pantry.unsqueeze(1), aug_val / anorm, aug_val)
            xs_buf.scatter_(1, f_idx, aug_val)

            xh = t_hash[idx].float() * hash_scale
            xsvd_raw = t_text_svd[idx]
            xsvd = torch.where((torch.rand(BS, device=device) < 0.20).unsqueeze(1), torch.zeros_like(xsvd_raw), xsvd_raw) * TEXT_SVD_SCALE
            yctx = t_ctx[idx]
            xctx = torch.where((torch.rand(BS, device=device) < 0.25).unsqueeze(1), torch.zeros_like(yctx), yctx) * CTX_INPUT_SCALE
            xb = F.normalize(torch.cat([xs_buf, xh, xsvd, xctx, t_clim_oh[idx]], dim=1), p=2, dim=1, eps=1e-6)

            yr, yc, ym = t_reg[idx].long(), t_country[idx].long(), t_mac[idx].long()
            yf, ya, yfm, yb = t_flav[idx], t_arch[idx].long(), t_fmt[idx].long(), t_base[idx].long()
            yco, ycr, ycs, yck = t_course[idx].long(), t_craft[idx].long(), t_craft_soft[idx], t_cook[idx]
            ylin, yh = t_lineage[idx].long(), t_hero[idx].long()

            out = model(xb, yr, grl_lambda=grl_lambda, core_grl_lambda=core_grl_lambda, recon_slice=RECON_SLICE)

            # A. Global Soul + Decoder + Geography + Calibrated Physics Heads
            l_rec = F.binary_cross_entropy_with_logits(out["recon_logits"], xt_buf, pos_weight=pos_weight)
            l_reg = F.cross_entropy(out["reg_logits"], yr, label_smoothing=0.04)
            l_ctry = F.cross_entropy(out["country_logits"], yc, label_smoothing=0.03)
            l_mac = F.cross_entropy(out["macro_logits"], ym, label_smoothing=0.02)
            l_adv_r = F.cross_entropy(out["adv_reg_logits"], yr)
            l_adv_c = F.cross_entropy(out["adv_country_logits"], yc)

            # Full-backbone calibrated flavor, soft-craft, and log-cook(360m) physics!
            l_flav_cal = F.smooth_l1_loss(out["flav_cal"], yf, beta=0.05)
            l_craft_cal = (
                0.55 * F.cross_entropy(out["craft_cal_logits"], ycr, weight=craft_w, label_smoothing=0.02)
                + 0.45 * (-(ycs * F.log_softmax(out["craft_cal_logits"], dim=-1)).sum(dim=-1).mean())
            )
            l_cook_cal = F.smooth_l1_loss(out["cook_cal"], yck, beta=0.05)

            l_flav = F.smooth_l1_loss(out["flavor"], yf, beta=0.06)
            l_cook = F.smooth_l1_loss(out["cook_pred"], yck, beta=0.07)
            l_arch = F.cross_entropy(out["arch_logits"], ya, weight=arch_w, label_smoothing=0.02)
            l_course = F.cross_entropy(out["course_logits"], yco, weight=course_w, label_smoothing=0.02)
            l_craft = F.cross_entropy(out["craft_logits"], ycr, weight=craft_w, label_smoothing=0.02)
            l_fmt = F.cross_entropy(out["fmt_logits"], yfm, label_smoothing=0.02)
            l_base = F.cross_entropy(out["base_logits"], yb, label_smoothing=0.02)
            l_ctx = F.binary_cross_entropy_with_logits(out["ctx_logits"], yctx)

            l_orth = (
                orthogonality_loss(out["z_soul"], F.softmax(out["country_logits"].detach(), dim=-1))
                + orthogonality_loss(out["z_core"], F.softmax(out["craft_cal_logits"].detach(), dim=-1))
                + orthogonality_loss(out["z_core"], out["flav_cal"].detach())
            )
            l_supcon = cross_country_supcon_loss(out["z_soul"], yc, ya, yco, ycr, yb, yf, y_ctx=yctx)

            lin_valid = ylin >= 0
            l_lin = F.cross_entropy(out["lineage_logits"][lin_valid], ylin[lin_valid], weight=lin_w, label_smoothing=0.08) if lin_valid.any() else out["z_soul"].new_tensor(0.0)
            l_linsup = cross_country_lineage_supcon_loss(out["z_soul"], yc, ylin, yco, y_ctx=yctx, temp=0.08, max_sub=768) if lin_valid.any() else out["z_soul"].new_tensor(0.0)

            # B. V11 Disentangled `z_core[48]` + Quadruple Adversarial Invariance + Cross-Modal Analogy!
            l_core_hero = F.cross_entropy(out["core_hero_logits"], yh, weight=hero_w, label_smoothing=0.03)
            l_core_course = F.cross_entropy(out["core_course_logits"], yco, weight=course_w, label_smoothing=0.02)
            l_core_lin = F.cross_entropy(out["core_lineage_logits"][lin_valid], ylin[lin_valid], weight=lin_w, label_smoothing=0.08) if lin_valid.any() else out["z_core"].new_tensor(0.0)
            # Context role retention (focus on non-thermal occasion/role dims)
            l_core_ctx = F.binary_cross_entropy_with_logits(out["core_ctx_logits"], yctx)

            l_core_sup = core_invariance_supcon_loss(out["z_core"], yh, ylin, ya, yco, yf, ycr, yck, y_ctx=yctx)

            # Quadruple GRL adversarial losses on z_core
            l_adv_cf = F.smooth_l1_loss(out["adv_core_flav"], yf, beta=0.06)
            l_adv_ccr = F.cross_entropy(out["adv_core_craft"], ycr)
            l_adv_cck = F.smooth_l1_loss(out["adv_core_cook"], yck, beta=0.06)
            l_adv_cct = F.cross_entropy(out["adv_core_country"], yc)

            # Cross-modal Flavor & Method×Time Analogy losses
            l_f_ana, l_m_ana = cross_modal_analogy_loss(
                model, out["z_core"], out["z_soul"], yh, ylin, yco, yf, ycs, ycr, yck, max_sub=512
            )

            loss = (
                1.20 * l_rec
                + 0.85 * l_reg
                + 0.45 * l_ctry
                + 0.25 * l_mac
                + 0.35 * l_adv_r
                + 0.30 * l_adv_c
                + 4.50 * l_flav_cal
                + 1.60 * l_craft_cal
                + 2.20 * l_cook_cal
                + 2.40 * l_flav
                + 0.70 * l_cook
                + 1.85 * l_arch
                + 0.95 * l_course
                + 0.75 * l_craft
                + 0.55 * l_fmt
                + 0.55 * l_base
                + 0.50 * l_orth
                + 1.45 * l_supcon
                + 1.55 * l_ctx
                + 1.50 * l_lin
                + 1.85 * l_linsup
                # V11 z_core + invariance + analogy
                + 1.50 * l_core_hero
                + 0.90 * l_core_course
                + 1.25 * l_core_lin
                + 0.90 * l_core_ctx
                + 1.90 * l_core_sup
                + 0.90 * l_adv_cf
                + 0.45 * l_adv_ccr
                + 0.60 * l_adv_cck
                + 0.30 * l_adv_cct
                + 0.65 * l_f_ana
                + 0.65 * l_m_ana
            )

            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.5)
            opt.step()
            sched.step()

            acc_loss += loss.detach()
            acc_core += l_core_sup.detach()
            acc_ana += (l_f_ana + l_m_ana).detach() * 0.5
            acc_arch_ok += (out["arch_logits"].argmax(-1) == ya).float().mean()
            acc_hero_ok += (out["core_hero_logits"].argmax(-1) == yh).float().mean()
            acc_ccraft_ok += (out["adv_core_craft"].argmax(-1) == ycr).float().mean()

        if epoch in (1, 6, 13, 20, EPOCHS):
            if device.type == "mps":
                torch.mps.synchronize()
            elapsed = time.perf_counter() - t0
            print(
                f"  Epoch {epoch:2d}/{EPOCHS} ({elapsed:5.1f}s, λ={grl_lambda:.2f}/{core_grl_lambda:.2f}) | "
                f"loss={acc_loss.item()/STEPS:.3f} coreSup={acc_core.item()/STEPS:.3f} ana={acc_ana.item()/STEPS:.3f} | "
                f"arch24={100*acc_arch_ok.item()/STEPS:5.1f}% coreHero={100*acc_hero_ok.item()/STEPS:5.1f}% "
                f"advCoreCraft(low=inv)={100*acc_ccraft_ok.item()/STEPS:4.1f}%",
                flush=True,
            )

    if device.type == "mps":
        torch.mps.synchronize()
    train_secs = time.perf_counter() - t0
    print(f"  Training complete in {train_secs:.2f}s! ({total_steps*BS/train_secs:,.0f} samples/s)", flush=True)

    # Held-out validation benchmark
    t_val0 = time.perf_counter()
    m = evaluate_heldout(
        model, val_idx_t, t_idx, t_val, t_hash, hash_scale,
        t_reg, t_country, t_mac, t_flav, t_arch, t_fmt, t_base, t_course, t_craft, t_craft_soft, t_cook, t_hero,
        d_struct, device, t_text_svd=t_text_svd, t_ctx=t_ctx, t_clim_oh=t_clim_oh, t_lineage=t_lineage,
    )
    print(f"\n=== HELD-OUT V11 BENCHMARK ({m['val_n']:,} UNSEEN RECIPES, {time.perf_counter()-t_val0:.2f}s) ===", flush=True)
    print(
        f"  Globe Twins (z_soul[80]):     Top-1 Arch={m['xcountry_twin_top1_arch']:.1f}% (Top-5 {m['xcountry_twin_top5_arch']:.1f}%) | "
        f"Top-1 Lineage={m['xcountry_twin_top1_lineage']:.1f}% (Top-5 {m['xcountry_twin_top5_lineage']:.1f}%) | "
        f"Course={m['xcountry_twin_top1_course']:.1f}% | CtxCos={m['xcountry_twin_ctx_cos']:.3f}",
        flush=True,
    )
    print(
        f"  Calibrated Flavor & Method:   FlavCal MAE={m['flav_cal_mae']:.4f} | CraftCal Acc={m['craft_cal_acc']:.1f}% | "
        f"Cook(5-360m) R²={m['cook_log_r2']:.3f} MAE={m['cook_mae_min']:.1f}m | Ctx20 MAE={m['ctx_mae']:.4f}",
        flush=True,
    )
    print(
        f"  Disentangled z_core[48]:      CoreHero={m['core_hero_acc']:.1f}% | CoreCourse={m['core_course_acc']:.1f}% | "
        f"AdvCoreCraft(low=good)={m['adv_core_craft_acc']:.1f}% | AdvCoreCountry={m['adv_core_country_acc']:.1f}%",
        flush=True,
    )
    print(
        f"  Flavor-Shift Retrieval:       z_core HeroKeep={m['flavor_shift_hero_v11']:.1f}% ShiftHit={m['flavor_shift_hit_v11']:.1f}%  "
        f"(vs z_soul: HeroKeep={m['flavor_shift_hero_soul']:.1f}% ShiftHit={m['flavor_shift_hit_soul']:.1f}%)",
        flush=True,
    )
    print(
        f"  Method×Time-Shift Retrieval:  z_core HeroKeep={m['method_shift_hero_v11']:.1f}% LaneHit={m['method_shift_lane_v11']:.1f}%  "
        f"(vs z_soul: HeroKeep={m['method_shift_hero_soul']:.1f}% LaneHit={m['method_shift_lane_soul']:.1f}%)",
        flush=True,
    )
    print(
        f"  Geography & Invariance:       Country={m['country_acc']:.1f}% | Continent={m['macro_acc']:.1f}% | AdvCountry={m['adv_country_acc']:.1f}%",
        flush=True,
    )

    # Encode all 21,605 catalog dishes on MPS
    model.eval()
    c_idx = torch.from_numpy(cat_pad_idx).to(device)
    c_val = torch.from_numpy(cat_pad_val).to(device)
    c_hash = torch.from_numpy(npz["cat_hash_q"]).to(device)

    cat_z_soul = np.zeros((N_cat, args.d_soul), dtype=np.float32)
    cat_z_core = np.zeros((N_cat, args.d_core), dtype=np.float32)
    cat_flav_cal = np.zeros((N_cat, 6), dtype=np.float32)
    cat_craft_probs = np.zeros((N_cat, 7), dtype=np.float32)
    cat_cook_pred = np.zeros((N_cat,), dtype=np.float32)
    cat_ctx_pred = np.zeros((N_cat, n_context), dtype=np.float32)
    cat_lin_pred = np.full((N_cat,), -1, dtype=np.int32)
    cat_lin_conf = np.zeros((N_cat,), dtype=np.float32)

    with torch.no_grad():
        c_buf = torch.zeros((2048, d_struct), device=device, dtype=torch.float32)
        for start in range(0, N_cat, 2048):
            end = min(N_cat, start + 2048)
            b = end - start
            xs = c_buf[:b]
            xs.zero_()
            xs.scatter_(1, c_idx[start:end].long(), c_val[start:end].float())
            xh = c_hash[start:end].float() * hash_scale
            xb = F.normalize(
                torch.cat([xs, xh, c_text_svd[start:end] * TEXT_SVD_SCALE, c_ctx[start:end] * CTX_INPUT_SCALE, c_clim_oh[start:end]], dim=1),
                p=2, dim=1, eps=1e-6,
            )
            _, zs, zc, fl, cr_logits, ck = model.encode(xb)
            cat_z_soul[start:end] = zs.cpu().numpy()
            cat_z_core[start:end] = zc.cpu().numpy()
            cat_flav_cal[start:end] = fl.cpu().numpy()
            cat_craft_probs[start:end] = F.softmax(cr_logits, dim=-1).cpu().numpy()
            cat_cook_pred[start:end] = torch.expm1(ck.clamp(0, 1) * LOG_COOK_CAP_V11).cpu().numpy()
            cat_ctx_pred[start:end] = torch.sigmoid(model.context_head(zs)).cpu().numpy()
            l_probs = F.softmax(model.lineage_head(zs), dim=-1)
            l_conf, l_pred = l_probs.max(dim=-1)
            cat_lin_pred[start:end] = l_pred.cpu().numpy().astype(np.int32)
            cat_lin_conf[start:end] = l_conf.cpu().numpy().astype(np.float32)

    ckpt = {
        "version": 11,
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "cat_z_soul": cat_z_soul,
        "cat_z_core": cat_z_core,
        "cat_flavor": cat_flav_cal,
        "cat_craft_probs": cat_craft_probs,
        "cat_cook_mins": cat_cook_pred,
        "cat_context": cat_ctx_pred,
        "cat_lineage_pred": cat_lin_pred,
        "cat_lineage_conf": cat_lin_conf,
        "val_metrics": m,
        "train_seconds": train_secs,
        "config": {
            "version": 11,
            "d_in": d_in,
            "d_struct": d_struct,
            "d_enc": args.d_enc,
            "d_hidden": args.d_dec,
            "d_soul": args.d_soul,
            "d_core": args.d_core,
            "emb_dim": EMB_DIM,
            "n_regions": n_regions,
            "n_countries": n_countries,
            "n_macros": n_macros,
            "n_archetypes": n_archetypes,
            "n_ing": n_ing,
            "n_context": n_context,
            "n_text_svd": n_text_svd,
            "n_lineages": n_lineages,
            "has_context": True,
            "n_params": n_params,
        },
    }
    out_path = proc_dir / "flavornet_v11.pt"
    torch.save(ckpt, out_path)
    print(f"\n[DONE] Saved FlavorNet-V11 checkpoint ({N_cat:,} dishes, {n_params:,} params) to {out_path}", flush=True)


if __name__ == "__main__":
    main()
