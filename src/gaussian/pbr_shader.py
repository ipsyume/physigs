"""
src/gaussian/pbr_shader.py
--------------------------
Differentiable Cook-Torrance PBR shader for PhysiGS Phase 3.

Given per-Gaussian material attributes (albedo, roughness, normals) and a
learnable EnvMap, computes physically based RGB colours that are passed to
the rasterizer as pbr_colors.

Physics model:
  colour = diffuse + specular

  diffuse  = (kD × albedo / π) × L_diffuse(n)
  specular = (F × D × G) / (4 n·v n·l) × L_specular(r)

  where:
    F  = Schlick Fresnel
    D  = GGX normal distribution
    G  = Smith geometry term (IBL variant)
    kD = (1 - F) × (1 - metallic)   energy-conservation

For training efficiency on T4 we use single-sample environment lookups:
  - L_diffuse  at the surface normal   (adequate for diffuse)
  - L_specular at the reflection dir   (adequate for specular)

Two helper functions for Phase 3 warm-starting are also provided:
  warm_start_albedo()   — copy Phase 2 SH colours into albedo
  init_normals_from_geometry() — set normals from minimum-variance axis
"""

import math
import torch
import torch.nn.functional as F

from src.gaussian.env_map import EnvMap


# ── BRDF component functions ──────────────────────────────────────────────────

def _schlick_fresnel(cos_theta: torch.Tensor,
                     F0: torch.Tensor) -> torch.Tensor:
    """
    Schlick Fresnel approximation.
    cos_theta : [N, 1]  clamped HdotV
    F0        : [N, 3]  reflectance at normal incidence
    Returns     [N, 3]
    """
    return F0 + (1.0 - F0) * (1.0 - cos_theta).clamp(0, 1).pow(5)


def _ggx_ndf(NdotH: torch.Tensor,
             alpha2: torch.Tensor) -> torch.Tensor:
    """
    GGX (Trowbridge-Reitz) normal distribution function.
    NdotH  : [N, 1]  dot(normal, half-vector)
    alpha2 : [N, 1]  roughness^4  (perceptual roughness → alpha = r^2)
    Returns  [N, 1]
    """
    denom = (NdotH * NdotH * (alpha2 - 1.0) + 1.0).clamp(min=1e-7)
    return alpha2 / (math.pi * denom * denom + 1e-7)


def _smith_geometry(NdotV: torch.Tensor,
                    NdotL: torch.Tensor,
                    roughness: torch.Tensor) -> torch.Tensor:
    """
    Smith combined geometry term (IBL remapping: k = alpha^2 / 2).
    For single-sample IBL, NdotL is passed as NdotV (same tensor),
    giving G = gv^2 which is a reasonable approximation.
    """
    k  = roughness * roughness / 2.0
    gv = NdotV / (NdotV * (1.0 - k) + k + 1e-7)
    gl = NdotL / (NdotL * (1.0 - k) + k + 1e-7)
    return gv * gl


# ── Main shading function ─────────────────────────────────────────────────────

def shade(gaussians,
          cam_center: torch.Tensor,
          env_map: EnvMap,
          metallic: float = 0.0) -> torch.Tensor:
    """
    Cook-Torrance PBR shading — one forward pass for all N Gaussians.

    Args:
        gaussians  : GaussianModel  (uses .xyz, .albedo, .roughness, .normals)
        cam_center : [3]  camera centre in world space  (c2w[:3, 3])
        env_map    : EnvMap  (learnable or preset)
        metallic   : float  global metallic factor [0, 1].
                     0 = dielectric (plastic, rubber) — correct for lego.
                     1 = metallic   (gold, steel).

    Returns:
        pbr_colors : [N, 3]  clamped RGB in [0, 1]
    """
    device = gaussians.xyz.device

    # ── Material attributes ───────────────────────────────────────────────
    albedo    = gaussians.albedo                     # [N, 3]  sigmoid activated
    roughness = gaussians.roughness                  # [N, 1]  sigmoid activated
    normals   = gaussians.normals                    # [N, 3]  unit

    # ── Geometric quantities ──────────────────────────────────────────────
    xyz = gaussians.xyz.detach()                     # geometry frozen in Phase 3
    v   = F.normalize(cam_center.to(device) - xyz, dim=-1)  # view dir  [N,3]

    NdotV   = (normals * v).sum(-1, keepdim=True).clamp(1e-4, 1.0)

    # Reflection direction: r = 2(n·v)n - v
    reflect = F.normalize(2.0 * NdotV * normals - v, dim=-1)  # [N,3]

    # Half-vector (between view and normal — approximation for IBL)
    h     = F.normalize(v + normals, dim=-1)
    NdotH = (normals * h).sum(-1, keepdim=True).clamp(0.0, 1.0)
    HdotV = (h * v).sum(-1, keepdim=True).clamp(0.0, 1.0)

    # ── Base reflectance F0 ───────────────────────────────────────────────
    # Dielectric: F0 ≈ 0.04.  Metallic: F0 = albedo.
    F0 = (torch.full_like(albedo, 0.04) * (1.0 - metallic)
          + albedo * metallic)                        # [N, 3]

    # ── Cook-Torrance specular terms ──────────────────────────────────────
    alpha   = roughness * roughness                  # perceptual remapping [N,1]
    alpha2  = alpha * alpha                          # for GGX             [N,1]

    F_term  = _schlick_fresnel(HdotV, F0)            # [N, 3]
    D_term  = _ggx_ndf(NdotH, alpha2)                # [N, 1]
    # For IBL single-sample, treat NdotL ≈ NdotV
    G_term  = _smith_geometry(NdotV, NdotV, roughness)  # [N, 1]

    # Standard IBL Cook-Torrance denominator: 4 × NdotV × NdotL.
    # For single-sample IBL the Smith G term already accounts for NdotL,
    # so we only divide by 4 × NdotV here (squaring it over-darkens specular).
    specular_brdf = (D_term * G_term * F_term) / (
        4.0 * NdotV + 1e-7)                          # [N, 3]

    # ── Environment map queries ───────────────────────────────────────────
    L_diffuse  = env_map.query(normals)              # [N, 3]  irradiance
    L_specular = env_map.query(reflect)              # [N, 3]  radiance

    # ── Energy-conserving combination ─────────────────────────────────────
    kS = F_term                                      # fraction going to specular
    kD = (1.0 - kS) * (1.0 - metallic)              # fraction going to diffuse

    diffuse  = kD * albedo / math.pi * L_diffuse     # [N, 3]
    specular = specular_brdf * L_specular            # [N, 3]

    return (diffuse + specular).clamp(0.0, 1.0)      # [N, 3]


# ── Warm-start helpers ────────────────────────────────────────────────────────

def warm_start_albedo(gaussians):
    """
    Copy Phase 2 SH DC colours into the albedo parameter so Phase 3
    training starts from a meaningful colour rather than mid-grey.

    Must be called BEFORE freezing geometry / building Phase3Trainer.
    """
    with torch.no_grad():
        # sh_color() returns [N, 3] in [0,1]
        rgb = gaussians.sh_color().clamp(0.01, 0.99)
        # _albedo is pre-sigmoid, so invert via logit
        gaussians._albedo.data = torch.logit(rgb)
    print('[Phase 3] Albedo warm-started from Phase 2 SH colours')


def init_normals_from_geometry(gaussians):
    """
    Initialise surface normals from the minimum-scale axis of each Gaussian.

    Each Gaussian's covariance is an ellipsoid defined by its scale and
    rotation.  The axis with the smallest scale is the "thinnest" direction
    — a good proxy for the local surface normal.

    Must be called before Phase3Trainer freezes parameters.
    """
    with torch.no_grad():
        # Quaternion → rotation matrix  (w, x, y, z convention)
        q = gaussians.rotation                       # [N, 4] normalised
        w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]

        # Columns of rotation matrix are the local axes in world space
        col0 = torch.stack([1-2*(y*y+z*z), 2*(x*y+w*z), 2*(x*z-w*y)], dim=-1)
        col1 = torch.stack([2*(x*y-w*z), 1-2*(x*x+z*z), 2*(y*z+w*x)], dim=-1)
        col2 = torch.stack([2*(x*z+w*y), 2*(y*z-w*x), 1-2*(x*x+y*y)], dim=-1)

        # Find the axis with minimum scale
        min_axis = gaussians.scaling.argmin(dim=-1)   # [N]

        normals = torch.zeros_like(gaussians._xyz)
        normals[min_axis == 0] = col0[min_axis == 0]
        normals[min_axis == 1] = col1[min_axis == 1]
        normals[min_axis == 2] = col2[min_axis == 2]

        gaussians._normals.data = F.normalize(normals, dim=-1)

    print('[Phase 3] Normals initialised from Gaussian geometry (min-scale axis)')
