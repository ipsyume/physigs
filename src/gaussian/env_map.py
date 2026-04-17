"""
src/gaussian/env_map.py
-----------------------
Learnable spherical HDR environment map for PhysiGS Phase 3.

Represents environment lighting as a learnable latitude-longitude (equirect)
map parameterised in log-radiance so values are always positive.

Resolution 16×32 is enough for diffuse + low-frequency specular and is fast
on a Colab T4.  Set height=32, width=64 if you have Colab Pro.

Usage:
    env = EnvMap(height=16, width=32).to(device)
    radiance = env.query(directions)       # [N, 3]  float32 HDR
    img      = env.to_image()              # [H, W, 3] tone-mapped for plt
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class EnvMap(nn.Module):
    """
    Learnable latitude-longitude HDR environment map.

    Internal storage: log-radiance [1, 3, H, W]
    so that exp() activation keeps radiance always > 0.

    Initialised to log(π) so that the diffuse BRDF term (albedo/π × L)
    gives output ≈ albedo at neutral lighting — avoids the near-black
    sanity render that log(0.5) produces after the /π scale-down.
    """

    def __init__(self, height: int = 16, width: int = 32):
        super().__init__()
        self.H = height
        self.W = width
        # log-radiance initialised so exp(_log_map) = π
        # → diffuse = kD × albedo / π × π  ≈  kD × albedo  (neutral brightness)
        self._log_map = nn.Parameter(
            torch.full((1, 3, height, width), math.log(math.pi))
        )

    # ── Activation ────────────────────────────────────────────────────────

    @property
    def radiance(self) -> torch.Tensor:
        """HDR radiance map [1, 3, H, W], always positive."""
        return torch.exp(self._log_map)

    # ── Query ─────────────────────────────────────────────────────────────

    def query(self, dirs: torch.Tensor) -> torch.Tensor:
        """
        Differentiable bilinear query of the environment map.

        Args:
            dirs : [N, 3]  unit direction vectors in world space
        Returns:
            [N, 3]  HDR radiance, float32
        """
        device = dirs.device

        x = dirs[:, 0]
        y = dirs[:, 1].clamp(-1 + 1e-6, 1 - 1e-6)
        z = dirs[:, 2]

        # Spherical coordinates
        phi   = torch.atan2(x, z)                  # azimuth  [-π,  π]
        theta = torch.acos(y)                       # polar    [ 0,  π]

        # Normalise to [-1, 1] for F.grid_sample
        u = phi   / math.pi                         # [-1, 1]
        v = (theta / math.pi) * 2.0 - 1.0          # [-1, 1]

        # grid_sample expects [B, H_out, W_out, 2]
        grid = torch.stack([u, v], dim=-1)          # [N, 2]
        grid = grid.unsqueeze(0).unsqueeze(1)       # [1, 1, N, 2]

        sampled = F.grid_sample(
            self.radiance.to(device),
            grid,
            mode='bilinear',
            padding_mode='border',
            align_corners=True
        )                                            # [1, 3, 1, N]

        return sampled[0, :, 0, :].T.contiguous()   # [N, 3]

    # ── Visualisation ─────────────────────────────────────────────────────

    def to_image(self) -> torch.Tensor:
        """
        Reinhard tone-mapped [H, W, 3] float32 in [0,1] for matplotlib.
        """
        with torch.no_grad():
            r = self.radiance[0].permute(1, 2, 0)   # [H, W, 3]
            return (r / (r + 1.0)).clamp(0, 1)

    # ── Presets ───────────────────────────────────────────────────────────

    @classmethod
    def make_studio(cls, height=16, width=32, device='cuda'):
        """
        Factory: soft top-down white studio light.
        Used for relighting demos — no training required.
        """
        env = cls(height, width).to(device)
        with torch.no_grad():
            h_idx = height // 4           # top quarter of map = zenith
            env._log_map.data[:, :, :h_idx, :] = math.log(3.0 * math.pi)   # bright top
            env._log_map.data[:, :, h_idx:, :] = math.log(0.3 * math.pi)   # dim bottom
        return env

    @classmethod
    def make_sunset(cls, height=16, width=32, device='cuda'):
        """
        Factory: warm orange side-light sunset.
        """
        env = cls(height, width).to(device)
        with torch.no_grad():
            env._log_map.data[:, :, :, :] = math.log(0.1 * math.pi)   # dark sky
            # Right side warm burst (azimuth ~ +90°)
            w_start = width * 5 // 8
            w_end   = width * 7 // 8
            h_mid   = height // 2
            env._log_map.data[0, 0, h_mid-2:h_mid+2, w_start:w_end] = math.log(4.0 * math.pi)  # R
            env._log_map.data[0, 1, h_mid-2:h_mid+2, w_start:w_end] = math.log(2.0 * math.pi)  # G
            env._log_map.data[0, 2, h_mid-2:h_mid+2, w_start:w_end] = math.log(0.5 * math.pi)  # B
        return env

    @classmethod
    def make_moonlight(cls, height=16, width=32, device='cuda'):
        """
        Factory: cool blue night / moonlight.
        """
        env = cls(height, width).to(device)
        with torch.no_grad():
            env._log_map.data[:, :, :, :]  = math.log(0.05 * math.pi)  # very dark
            env._log_map.data[0, 0, :, :]  = math.log(0.05 * math.pi)  # R low
            env._log_map.data[0, 1, :, :]  = math.log(0.08 * math.pi)  # G mid
            env._log_map.data[0, 2, :, :]  = math.log(0.20 * math.pi)  # B high → blue
            # Small bright moon at top-left
            env._log_map.data[0, :, 1:3, 2:5] = math.log(1.5 * math.pi)
        return env

    def __repr__(self):
        return f"EnvMap(H={self.H}, W={self.W})"
