"""
src/utils/losses.py
-------------------
Training losses for PhysiGS.

Phase 2: photometric (L1 + D-SSIM)
Phase 3: + normal_consistency + material_smoothness
"""

import torch
import torch.nn.functional as F


# ── Helper: [H,W,3] → [1,3,H,W] for torchmetrics ────────────────────────────
def _to_nchw(t):
    t = t.clamp(0, 1)
    if t.dim() == 3 and t.shape[-1] == 3:
        t = t.permute(2, 0, 1)
    return t.unsqueeze(0) 


# ---------------------------------------------------------------------------
# Phase 2 loss
# ---------------------------------------------------------------------------

def photometric(pred: torch.Tensor, target: torch.Tensor,
                lambda_dssim: float = 0.2) -> torch.Tensor:
    """
    L = (1 - λ) · L1  +  λ · D-SSIM

    Both tensors: [H, W, 3]  float32  in [0,1].
    D-SSIM = (1 - SSIM) / 2  → in [0,1], lower is better.
    """
    from torchmetrics.functional import structural_similarity_index_measure as ssim_fn

    l1 = F.l1_loss(pred, target)

    dssim = (1.0 - ssim_fn(
        _to_nchw(pred), _to_nchw(target), data_range=1.0
    )) / 2.0

    return (1.0 - lambda_dssim) * l1 + lambda_dssim * dssim


# ---------------------------------------------------------------------------
# Phase 3 losses
# ---------------------------------------------------------------------------

def normal_consistency(normals: torch.Tensor,
                       xyz: torch.Tensor,
                       k: int = 8) -> torch.Tensor:
    """
    Encourages nearby Gaussians to share similar normals.
    Approx: penalise variance of normals within a random subsample.
    Full kNN version TODO in Phase 3.
    """
    if len(normals) < 2:
        return torch.tensor(0.0, device=normals.device, requires_grad=True)
    # Cheap proxy: total-variation on the sorted-by-x sequence
    idx   = xyz[:, 0].argsort()
    n_sorted = normals[idx]
    return (n_sorted[1:] - n_sorted[:-1]).pow(2).mean()


def material_smoothness(albedo: torch.Tensor,
                        roughness: torch.Tensor) -> torch.Tensor:
    """
    Total-variation regulariser on material attributes.
    Prevents noise in albedo / roughness maps.
    """
    tv = lambda x: (x[1:] - x[:-1]).abs().mean()
    return tv(albedo) + tv(roughness)


# ---------------------------------------------------------------------------
# Combined loss (Phase 3)
# ---------------------------------------------------------------------------

def total_loss(pred: torch.Tensor, target: torch.Tensor,
               gaussians, cfg) -> torch.Tensor:
    """
    Full PhysiGS loss combining photometric + regularisers.

    cfg needs:  lambda_dssim, lambda_normal, lambda_smooth
    """
    L = photometric(pred, target, cfg.lambda_dssim)
    L = L + cfg.lambda_normal * normal_consistency(
                gaussians.normals, gaussians.xyz)
    L = L + cfg.lambda_smooth * material_smoothness(
                gaussians.albedo, gaussians.roughness)
    return L
