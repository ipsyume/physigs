"""
src/gaussian/rasterizer.py
--------------------------
Thin differentiable rasterizer wrapper around gsplat.

Phase 2: uses SH coefficients directly (degree 0→3 via active_sh warmup).
Phase 3: caller passes pbr_colors=[N,3] to override SH with PBR shading.

FIX: Previously called sh_color() which pre-converted SH→RGB, then passed
the result to gsplat with sh_degree=0, causing gsplat to apply the SH
evaluation a second time. This crushed the effective color range to ~10%
of [0,1] and hard-capped PSNR at ~18 dB.

Correct behaviour: pass raw _features_dc / _features_rest coefficients
and let gsplat evaluate SH exactly once at the current view direction.
This also enables the active_sh warmup in the trainer (previously a no-op).
"""

import torch
import torch.nn.functional as F


def render(gaussians, cam: dict,
           bg=(1.0, 1.0, 1.0),
           pbr_colors: torch.Tensor = None):
    """
    Differentiable Gaussian rasterization.

    Args:
        gaussians  : GaussianModel
        cam        : dict with keys —
                       c2w    [4,4]  camera-to-world (float32, on device)
                       fx, fy, cx, cy  float  intrinsics (pixels)
                       H, W   int    image resolution
                       device str    "cuda" or "cpu"
        bg         : (R,G,B) background colour, default white
        pbr_colors : [N,3] per-Gaussian colours from PBR shader.
                     If None, uses SH coefficients up to active_sh degree.

    Returns:
        image  : [H, W, 3]  rendered RGB, float32, [0,1]
        alpha  : [H, W, 1]  accumulated opacity
    """
    from gsplat import rasterization

    device = cam["device"]

    # ── World-to-camera ───────────────────────────────────────────────────
    # Blender/NeRF uses OpenGL convention (camera looks down -Z, Y up).
    # gsplat expects OpenCV convention (camera looks down +Z, Y down).
    # Convert: c2w_opencv = c2w_nerf @ diag([1, -1, -1, 1])
    c2w = cam["c2w"].to(device)
    c2w_cv = c2w.clone()
    c2w_cv[:3, 1:3] *= -1
    w2c = torch.linalg.inv(c2w_cv)
 
    # ── Intrinsics matrix K (gsplat expects [1,3,3]) ─────────────────────
    Ks = torch.tensor(
        [[[cam["fx"],   0.0,       cam["cx"]],
          [0.0,         cam["fy"], cam["cy"]],
          [0.0,         0.0,       1.0      ]]],
        dtype=torch.float32, device=device
    )

    # ── Per-Gaussian colours ──────────────────────────────────────────────
    if pbr_colors is not None:
        # PBR mode: pre-computed RGB colors, pass as degree-0 SH coefficients.
        # Convert RGB → SH DC coefficient: coeff = (rgb - 0.5) / 0.28209
        # so that gsplat's evaluation (coeff * 0.28209 + 0.5) recovers rgb.
        rgb = pbr_colors.to(device).clamp(0, 1)
        sh_coeff = (rgb - 0.5) / 0.28209
        colors = sh_coeff.unsqueeze(1)              # [N, 1, 3]
        sh_deg  = 0
    else:
        # SH mode: pass raw coefficients; gsplat evaluates at view direction.
        # This is the critical fix — do NOT pre-convert via sh_color().
        # gsplat evaluates: rgb = C0 * sh0 + 0.5  (for degree 0)
        # Higher degrees are activated as active_sh increases during training.
        sh_deg = gaussians.active_sh
        num_coeffs = (sh_deg + 1) ** 2

        if sh_deg == 0:
            colors = gaussians._features_dc.to(device)            # [N, 1, 3]
        else:
            colors = torch.cat([
                gaussians._features_dc,
                gaussians._features_rest[:, :num_coeffs - 1, :]
            ], dim=1).to(device)                                   # [N, K, 3]

    # ── Rasterize ─────────────────────────────────────────────────────────
    out_rgb, out_alpha, _ = rasterization(
        means     = gaussians.xyz.to(device),
        quats     = gaussians.rotation.to(device),
        scales    = gaussians.scaling.to(device),
        opacities = gaussians.opacity.to(device).squeeze(-1),
        colors    = colors,
        viewmats  = w2c.unsqueeze(0),           # [1,4,4]
        Ks        = Ks,
        width     = cam["W"],
        height    = cam["H"],
        near_plane = 0.01,
        far_plane  = 200.0,
        sh_degree  = sh_deg,
        packed     = False,
    )

    # out_rgb   : [1, H, W, 3]
    # out_alpha : [1, H, W, 1]
    rgb   = out_rgb[0]                          # [H,W,3]
    alpha = out_alpha[0]                        # [H,W,1]

    bg_t  = torch.tensor(bg, dtype=torch.float32, device=device)
    image = rgb + (1.0 - alpha) * bg_t          # composite over background

    return image, alpha
