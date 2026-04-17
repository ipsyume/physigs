"""
src/gaussian/model.py
---------------------
GaussianModel — the scene representation for PhysiGS.

STANDARD 3DGS parameters (Phase 2):
  _xyz        [N, 3]   — Gaussian centres in world space
  _scaling    [N, 3]   — log-scale (exp gives actual scale)
  _rotation   [N, 4]   — unit quaternion (w, x, y, z)
  _opacity    [N, 1]   — pre-sigmoid opacity
  _features_dc   [N, 1, 3]   — degree-0 SH (DC colour term)
  _features_rest [N, D-1, 3] — higher-degree SH coefficients

PHYSIGS PBR parameters (activated in Phase 3):
  _albedo     [N, 3]   — base colour (pre-sigmoid → [0,1])
  _roughness  [N, 1]   — surface roughness (pre-sigmoid → [0,1])
  _normals    [N, 3]   — surface normals (l2-normalised)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class GaussianModel(nn.Module):

    def __init__(self, sh_degree: int = 3):
        super().__init__()
        self.sh_degree  = sh_degree
        self.active_sh  = 0          # incremented during training (SH warmup)
        self._built     = False

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def init_from_pointcloud(self, pts: torch.Tensor,
                              colors: torch.Tensor = None):
        """
        Seed Gaussians from a point cloud.

        Args:
            pts    : [N, 3]  world-space positions  (float32)
            colors : [N, 3]  RGB in [0,1], optional. If None → grey.
        """
        N = pts.shape[0]
        device = pts.device

        # ── positions ────────────────────────────────────────────────
        self._xyz = nn.Parameter(pts.float())

        # ── scale — initialise as small isotropic Gaussians ──────────
        # Use mean nearest-neighbour distance so they tile the cloud
        dist = self._mean_nn_dist(pts)
        scale_val = (dist * 0.5).clamp(min=1e-4, max=0.01)
        log_scale = torch.log(scale_val.unsqueeze(-1).expand(N, 3))
        self._scaling = nn.Parameter(log_scale)

        # ── rotation — identity quaternion (w=1, x=y=z=0) ───────────
        quats = torch.zeros(N, 4, device=device)
        quats[:, 0] = 1.0
        self._rotation = nn.Parameter(quats)

        # ── opacity — FIX: init NEAR-ZERO so each Gaussian earns its place ──
        # sigmoid(0)  = 0.50 — 100k Gaussians start as an opaque blob.
        #   Only the front Gaussians receive gradient through alpha compositing.
        #   The rest see near-zero gradient, never improve, and get mass-pruned.
        #   (You saw 9,137 pruned at step 500 — that's this bug.)
        #
        # sigmoid(-4) = 0.018 — nearly transparent.  Every Gaussian can receive
        #   gradient and learns whether it should grow opaque.  Densification
        #   then grows the count where needed rather than immediately pruning.
        self._opacity = nn.Parameter(
            torch.full((N, 1), -4.0, device=device)   # sigmoid(-4) ≈ 0.018
        )

        # ── SH colour ────────────────────────────────────────────────
        num_sh = (self.sh_degree + 1) ** 2
        self._features_dc   = nn.Parameter(torch.zeros(N, 1, 3, device=device))
        self._features_rest = nn.Parameter(torch.zeros(N, num_sh - 1, 3, device=device))

        if colors is not None:
            # Convert RGB → SH DC coefficient:  c = (rgb - 0.5) / 0.2821
            dc = (colors.float().to(device) - 0.5) / 0.2821
            self._features_dc.data[:, 0, :] = dc

        # ── PhysiGS PBR attributes (used in Phase 3) ─────────────────
        self._albedo    = nn.Parameter(torch.zeros(N, 3, device=device))   # sigmoid → 0.5
        self._roughness = nn.Parameter(torch.zeros(N, 1, device=device))   # sigmoid → 0.5
        self._normals   = nn.Parameter(F.normalize(torch.randn(N, 3, device=device), dim=-1))

        self._built = True
        print(f"[GaussianModel] Initialised with {N:,} Gaussians.")

    def init_random(self, n: int, radius: float = 0.5, device='cuda'):
        """
        Random initialisation when no point cloud is available.
        Used as a fallback before COLMAP is integrated.
        """
        pts = (torch.rand(n, 3, device=device) - 0.5) * 2 * radius
        self.init_from_pointcloud(pts)

    # ------------------------------------------------------------------
    # Properties (activated parameters with proper activations)
    # ------------------------------------------------------------------

    @property
    def xyz(self) -> torch.Tensor:
        return self._xyz

    @property
    def opacity(self) -> torch.Tensor:
        return torch.sigmoid(self._opacity)           # [N,1] in (0,1)

    @property
    def scaling(self) -> torch.Tensor:
        return torch.exp(self._scaling)               # [N,3] > 0

    @property
    def rotation(self) -> torch.Tensor:
        return F.normalize(self._rotation, dim=-1)    # [N,4] unit quaternion

    @property
    def albedo(self) -> torch.Tensor:
        return torch.sigmoid(self._albedo)            # [N,3] in (0,1)

    @property
    def roughness(self) -> torch.Tensor:
        return torch.sigmoid(self._roughness)         # [N,1] in (0,1)

    @property
    def normals(self) -> torch.Tensor:
        return F.normalize(self._normals, dim=-1)     # [N,3] unit

    def sh_color(self) -> torch.Tensor:
        """
        Return flat (degree-0) colour from SH DC term.
        Used by the rasterizer in Phase 2 before PBR is active.
        Returns [N, 3] in [0, 1].
        """
        return (self._features_dc.squeeze(1) * 0.2821 + 0.5).clamp(0, 1)

    # ------------------------------------------------------------------
    # Densification helpers (called by trainer)
    # ------------------------------------------------------------------

    def get_xyz_grad_norm(self) -> torch.Tensor:
        """Mean gradient norm of _xyz — used for densification."""
        if self._xyz.grad is None:
            return torch.zeros(len(self._xyz), device=self._xyz.device)
        return self._xyz.grad.norm(dim=-1)

    def prune_gaussians(self, mask: torch.Tensor):
        """
        Remove Gaussians where mask is True.
        mask : [N] bool
        """
        keep = ~mask
        self._xyz           = nn.Parameter(self._xyz.data[keep])
        self._scaling       = nn.Parameter(self._scaling.data[keep])
        self._rotation      = nn.Parameter(self._rotation.data[keep])
        self._opacity       = nn.Parameter(self._opacity.data[keep])
        self._features_dc   = nn.Parameter(self._features_dc.data[keep])
        self._features_rest = nn.Parameter(self._features_rest.data[keep])
        self._albedo        = nn.Parameter(self._albedo.data[keep])
        self._roughness     = nn.Parameter(self._roughness.data[keep])
        self._normals       = nn.Parameter(self._normals.data[keep])
        pruned = int(mask.sum())
        if pruned > 0:
            print(f"  [prune] removed {pruned:,} Gaussians → {len(self._xyz):,} remain")

    def clone_gaussians(self, mask: torch.Tensor):
        """
        Clone under-reconstructed Gaussians (small scale, large grad).
        Originals are KEPT; one copy is appended for each masked Gaussian.
        Net change: +mask.sum() Gaussians.
        """
        N_new = int(mask.sum())
        if N_new == 0:
            return
        for attr in ['_xyz', '_scaling', '_rotation', '_opacity',
                     '_features_dc', '_features_rest',
                     '_albedo', '_roughness', '_normals']:
            old = getattr(self, attr)
            sel = old.data[mask]
            setattr(self, attr, nn.Parameter(torch.cat([old.data, sel], dim=0)))
        print(f"  [clone]  added {N_new:,} Gaussians → {len(self._xyz):,} total")

    def split_gaussians(self, mask: torch.Tensor, scale_factor: float = 1.6):
        """
        Split over-reconstructed Gaussians (large scale, large grad).
        Originals ARE REMOVED; two smaller children replace each one.
        Net change: +mask.sum() Gaussians (remove N, add 2N).
        """
        N_new = int(mask.sum())
        if N_new == 0:
            return

        keep = ~mask   # originals NOT selected for splitting

        # ── build child positions (jitter along Gaussian's own std) ───
        xyz_sel   = self._xyz.data[mask]
        std       = self.scaling[mask].mean(dim=-1, keepdim=True)
        jitter    = torch.randn_like(xyz_sel) * std * 0.5
        xyz_new1  = xyz_sel + jitter
        xyz_new2  = xyz_sel - jitter
        new_scale = torch.log((self.scaling[mask] / scale_factor).clamp(min=1e-7))

        # ── xyz and scaling get special child values ───────────────────
        self._xyz = nn.Parameter(torch.cat(
            [self._xyz.data[keep], xyz_new1, xyz_new2], dim=0))
        self._scaling = nn.Parameter(torch.cat(
            [self._scaling.data[keep], new_scale, new_scale], dim=0))

        # ── all other attrs: keep survivors + duplicate selected ───────
        for attr in ['_rotation', '_opacity', '_features_dc',
                     '_features_rest', '_albedo', '_roughness', '_normals']:
            old = getattr(self, attr)
            sel = old.data[mask]
            setattr(self, attr, nn.Parameter(torch.cat(
                [old.data[keep], sel, sel], dim=0)))

        print(f"  [split]  replaced {N_new:,} → {2*N_new:,} children  "
              f"total={len(self._xyz):,}")

    def reset_opacity(self):
        with torch.no_grad():
            val = torch.logit(torch.tensor(0.10, device=self._opacity.device))
            self._opacity.data.clamp_(max=val.item())   # logit(0.10) ≈ -2.2

    # ------------------------------------------------------------------
    # Save / load
    # ------------------------------------------------------------------

    def state_dict_custom(self) -> dict:
        return {
            'xyz':           self._xyz.data,
            'scaling':       self._scaling.data,
            'rotation':      self._rotation.data,
            'opacity':       self._opacity.data,
            'features_dc':   self._features_dc.data,
            'features_rest': self._features_rest.data,
            'albedo':        self._albedo.data,
            'roughness':     self._roughness.data,
            'normals':       self._normals.data,
            'sh_degree':     self.sh_degree,
            'active_sh':     self.active_sh,
        }

    def load_state_dict_custom(self, d: dict):
        self._xyz           = nn.Parameter(d['xyz'])
        self._scaling       = nn.Parameter(d['scaling'])
        self._rotation      = nn.Parameter(d['rotation'])
        self._opacity       = nn.Parameter(d['opacity'])
        self._features_dc   = nn.Parameter(d['features_dc'])
        self._features_rest = nn.Parameter(d['features_rest'])
        self._albedo        = nn.Parameter(d['albedo'])
        self._roughness     = nn.Parameter(d['roughness'])
        self._normals       = nn.Parameter(d['normals'])
        self.sh_degree  = d.get('sh_degree', 3)
        self.active_sh  = d.get('active_sh', 0)
        self._built = True

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @staticmethod
    def _mean_nn_dist(pts: torch.Tensor, k: int = 3) -> torch.Tensor:
        """
        Approximate mean k-nearest-neighbour distance for each point.
        Used to set initial Gaussian scale.
        Runs on CPU for memory safety with large point clouds.
        """
        pts_np = pts.detach().cpu().numpy()
        N = len(pts_np)
        # sample at most 20k points to keep it fast
        if N > 20000:
            idx = np.random.choice(N, 20000, replace=False)
            sub = pts_np[idx]
        else:
            sub = pts_np

        from scipy.spatial import KDTree
        tree  = KDTree(sub)
        dists, _ = tree.query(pts_np, k=k+1)   # k+1 because first result is self
        mean_d = dists[:, 1:].mean(axis=1)      # exclude self-distance
        return torch.from_numpy(mean_d.astype(np.float32)).to(pts.device)

    def __repr__(self) -> str:
        n = len(self._xyz) if self._built else 0
        return f"GaussianModel(N={n:,}, sh_degree={self.sh_degree}, active_sh={self.active_sh})"
