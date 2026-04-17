"""
src/trainer.py
--------------
Phase 2 trainer for PhysiGS — 3D Gaussian Splatting baseline.

Ties together:
  GaussianModel  → model.py
  render()       → rasterizer.py
  photometric()  → losses.py
  evaluate()     → metrics.py

Training loop (30 000 iterations, following 3DGS paper):
  1. Sample a random training camera each iteration
  2. Render with gsplat
  3. Compute photometric loss (L1 + D-SSIM)
  4. Backprop + per-parameter LR step
  5. Adaptive densification (clone / split / prune) every N iters
  6. Opacity reset every 3 000 iters to kill floaters
  7. Log metrics every 500, eval on val set every 2 000
  8. Save checkpoint every 5 000
"""

import os
import time
import random

import torch
import torch.optim as optim
from omegaconf import OmegaConf

from src.gaussian.model      import GaussianModel
from src.gaussian.rasterizer import render
from src.utils.losses        import photometric
from src.utils.metrics       import evaluate


# ─────────────────────────────────────────────────────────────────────────────
# Tiny helper: build the per-parameter optimizer 3DGS uses
# ─────────────────────────────────────────────────────────────────────────────

def _build_optimizer(gaussians: GaussianModel, cfg) -> optim.Adam:
    """
    Each Gaussian attribute gets its own learning rate, exactly as in the
    original 3DGS paper (Kerbl et al. 2023).
    """
    t = cfg.training
    param_groups = [
        {"params": [gaussians._xyz],           "lr": t.lr_xyz,     "name": "xyz"},
        {"params": [gaussians._features_dc],   "lr": t.lr_feature, "name": "f_dc"},
        {"params": [gaussians._features_rest], "lr": t.lr_feature / 20.0, "name": "f_rest"},
        {"params": [gaussians._opacity],       "lr": t.lr_opacity, "name": "opacity"},
        {"params": [gaussians._scaling],       "lr": t.lr_scaling, "name": "scaling"},
        {"params": [gaussians._rotation],      "lr": t.lr_rotation,"name": "rotation"},
    ]
    return optim.Adam(param_groups, lr=0.0, eps=1e-15)


def _update_optimizer_for_new_gaussians(optimizer: optim.Adam,
                                        gaussians: GaussianModel, cfg):
    """
    After densification the parameter tensors change size.
    We rebuild fresh Adam states so the optimizer doesn't crash.
    This is the standard approach in 3DGS implementations.
    """
    optimizer.__init__(_build_optimizer(gaussians, cfg).param_groups,
                       lr=0.0, eps=1e-15)


# ─────────────────────────────────────────────────────────────────────────────
# Main Trainer class
# ─────────────────────────────────────────────────────────────────────────────

class Trainer:
    """
    Phase 2 Trainer — pure 3DGS photometric optimisation.

    Args:
        gaussians  : GaussianModel (already initialised with a point cloud)
        train_ds   : BlenderDataset  (split="train")
        val_ds     : BlenderDataset  (split="val")
        cfg        : OmegaConf config (default.yaml)
        ckpt_dir   : path to save .pt checkpoints
        device     : "cuda" or "cpu"
    """

    def __init__(self, gaussians, train_ds, val_ds, cfg,
                 ckpt_dir: str = "ckpts", device: str = "cuda"):
        self.gaussians  = gaussians
        self.train_ds   = train_ds
        self.val_ds     = val_ds
        self.cfg        = cfg
        self.ckpt_dir   = ckpt_dir
        self.device     = device
        os.makedirs(ckpt_dir, exist_ok=True)

        self.optimizer  = _build_optimizer(gaussians, cfg)

        # running accumulators for densification
        self._xyz_grad_accum = torch.zeros(
            len(gaussians._xyz), device=device)
        self._denom          = torch.zeros(
            len(gaussians._xyz), device=device)

        # history for plotting
        self.loss_history  = []
        self.psnr_history  = []
        self.iter_history  = []

    # ── public entry point ────────────────────────────────────────────────────

    def train(self, start_iter: int = 0):
        """
        Run the full training loop.
        Call after __init__.  Saves final checkpoint to ckpt_dir/final.pt
        """
        cfg    = self.cfg
        t_cfg  = cfg.training
        g_cfg  = cfg.gaussian
        total  = t_cfg.iterations
        device = self.device

        # indices we can shuffle
        n_train = len(self.train_ds)
        indices = list(range(n_train))

        print(f"\n{'='*60}")
        print(f"  PhysiGS Phase 2 Training")
        print(f"  {total:,} iterations  |  {n_train} training views")
        print(f"  Device: {device}")
        print(f"{'='*60}\n")

        t0 = time.time()

        for step in range(start_iter, total):

            # ── 1. Pick a random training view ───────────────────────────────
            idx    = random.randint(0, n_train - 1)
            sample = self.train_ds[idx]
            cam    = self._sample_to_cam(sample)
            gt     = sample["image"].to(device)          # [H,W,3]

            # ── 2. Render — always white background ───────────────────────────
            # FIX: The lego dataset has white backgrounds.  Using a random black
            # background made pred render black where GT is white, producing a
            # loss of 1.0 per background pixel on black-bg steps and teaching
            # the model to make everything white.  Always use white bg so the
            # loss signal is purely about the object's geometry and colour.
            bg_color = (1.0, 1.0, 1.0) if cfg.dataset.white_background else (0.0, 0.0, 0.0)
            pred, alpha = render(self.gaussians, cam, bg=bg_color)   # [H,W,3], [H,W,1]

            # ── 3. Loss ───────────────────────────────────────────────────────
            loss = photometric(pred, gt, t_cfg.lambda_dssim)

            # ── 4. Backprop ───────────────────────────────────────────────────
            self.optimizer.zero_grad()
            loss.backward()

            # accumulate xyz grad norms for densification decision
            with torch.no_grad():
                if self.gaussians._xyz.grad is not None:
                    grad_norm = self.gaussians._xyz.grad.norm(dim=-1)
                    # make sure accum buffer matches current N
                    N = len(self.gaussians._xyz)
                    if len(self._xyz_grad_accum) != N:
                        self._xyz_grad_accum = torch.zeros(N, device=device)
                        self._denom          = torch.zeros(N, device=device)
                    self._xyz_grad_accum += grad_norm
                    self._denom          += 1

            self.optimizer.step()

            # xyz learning rate decay
            if step % 100 == 0:
                progress = step / cfg.training.iterations
                new_lr = cfg.training.lr_xyz * (1e-2 ** progress)
                for group in self.optimizer.param_groups:
                    if group.get("name") == "xyz":
                        group["lr"] = new_lr

            # ── 5. SH degree warmup (like original 3DGS) ─────────────────────
            # FIX: guard with step > 0 so active_sh does NOT jump from 0 → 1
            # at the very first iteration.  Degree-0 must be stable for the
            # first 1 000 steps before higher-order SH coefficients are unlocked.
            if step > 0 and step % 1000 == 0:
                self.gaussians.active_sh = min(
                    self.gaussians.active_sh + 1, self.gaussians.sh_degree)

            # ── 6. Densification ──────────────────────────────────────────────
            if (step > 500
                    and step < g_cfg.densify_until
                    and step % g_cfg.densify_interval == 0):
                self._densify_and_prune(step)

            # ── 7. Opacity reset ──────────────────────────────────────────────
            if (step > 0
                    and g_cfg.opacity_reset_interval < 100000
                    and step % g_cfg.opacity_reset_interval == 0
                    and step < g_cfg.densify_until):
                self.gaussians.reset_opacity()
                print(f"  [iter {step:>6}] opacity reset")

            # ── 8. Logging ────────────────────────────────────────────────────
            if step % t_cfg.log_interval == 0:
                loss_val = loss.item()
                elapsed  = time.time() - t0
                iters_s  = (step - start_iter + 1) / max(elapsed, 1e-6)
                eta_s    = (total - step) / max(iters_s, 1e-6)
                n_gauss  = len(self.gaussians._xyz)
                print(f"  iter {step:>6}/{total}  "
                      f"loss={loss_val:.4f}  "
                      f"N={n_gauss:,}  "
                      f"speed={iters_s:.1f}it/s  "
                      f"ETA={eta_s/60:.1f}min")
                self.loss_history.append(loss_val)
                self.iter_history.append(step)

            # ── 9. Validation eval ────────────────────────────────────────────
            if step % t_cfg.eval_interval == 0 and step > 0:
                psnr_val = self._eval_val()
                self.psnr_history.append(psnr_val)
                passed = "✓ PASS" if psnr_val > cfg.evaluation.psnr_target else "✗"
                print(f"\n  ── Val PSNR @ iter {step}: {psnr_val:.2f} dB  {passed}\n")

            # ── 10. Checkpoint ────────────────────────────────────────────────
            if step % t_cfg.save_interval == 0 and step > 0:
                self._save(step)

        # ── final save ───────────────────────────────────────────────────────
        self._save("final")
        elapsed = time.time() - t0
        print(f"\n{'='*60}")
        print(f"  Training complete in {elapsed/60:.1f} min")
        print(f"  Final checkpoint: {self.ckpt_dir}/final.pt")
        print(f"{'='*60}\n")

    # ── internal helpers ──────────────────────────────────────────────────────

    def _sample_to_cam(self, sample: dict) -> dict:
        return {
            "c2w":    sample["c2w"].to(self.device),
            "fx":     sample["fx"],
            "fy":     sample["fy"],
            "cx":     sample["cx"],
            "cy":     sample["cy"],
            "H":      sample["H"],
            "W":      sample["W"],
            "device": self.device,
        }

    @torch.no_grad()
    def _eval_val(self, n_views: int = 10) -> float:
        """Evaluate PSNR on a random subset of validation views."""
        self.gaussians.eval()        # freeze BN/dropout (none here, but good habit)
        indices = random.sample(range(len(self.val_ds)),
                                min(n_views, len(self.val_ds)))
        psnr_sum = 0.0
        for i in indices:
            sample = self.val_ds[i]
            cam    = self._sample_to_cam(sample)
            gt     = sample["image"].to(self.device)
            pred, _ = render(self.gaussians, cam,
                 bg=(1.0, 1.0, 1.0) if self.cfg.dataset.white_background else (0.0, 0.0, 0.0))
            result  = evaluate(pred, gt)
            psnr_sum += result["psnr"]
        self.gaussians.train()
        return psnr_sum / len(indices)

    def _densify_and_prune(self, step: int):
        """
        Adaptive density control following 3DGS §5.2.
        1. Clone Gaussians with small scale but large grad  (under-reconstruction)
        2. Split  Gaussians with large scale and large grad (over-reconstruction)
        3. Prune  transparent and oversized Gaussians
        """
        g_cfg = self.cfg.gaussian
        N     = len(self.gaussians._xyz)

        if len(self._xyz_grad_accum) != N:
            # size mismatch after a previous densification — reset
            self._xyz_grad_accum = torch.zeros(N, device=self.device)
            self._denom          = torch.zeros(N, device=self.device)
            return

        # average grad norm per Gaussian
        avg_grad = self._xyz_grad_accum / (self._denom + 1e-8)

        grad_mask = avg_grad > g_cfg.densify_grad_threshold

        # Compute masks BEFORE any modification (N is stable here)
        with torch.no_grad():
            scale_max_before = self.gaussians.scaling.max(dim=-1).values
        clone_mask = grad_mask & (scale_max_before <= 0.5)
        split_mask = grad_mask & (scale_max_before >  0.5)

        # Clone first — appends new Gaussians, keeps originals
        N_orig = len(self.gaussians._xyz)
        if clone_mask.sum() > 0:
            self.gaussians.clone_gaussians(clone_mask)

        # Split — N may have grown after clone, so pad split_mask
        if split_mask.sum() > 0:
            N_now   = len(self.gaussians._xyz)
            padding = torch.zeros(N_now - N_orig, dtype=torch.bool,
                                  device=self.device)
            split_mask_padded = torch.cat([split_mask, padding], dim=0)
            self.gaussians.split_gaussians(split_mask_padded, scale_factor=1.6)

        # Prune — recompute entirely against final N
        with torch.no_grad():
            scale_max_final = self.gaussians.scaling.max(dim=-1).values
        prune_mask = (self.gaussians.opacity.squeeze(-1)
                      < g_cfg.prune_opacity_threshold)
        prune_mask = prune_mask | (scale_max_final > 50.0)
        self.gaussians.prune_gaussians(prune_mask)

        # reset accumulators to match new N
        new_N = len(self.gaussians._xyz)
        self._xyz_grad_accum = torch.zeros(new_N, device=self.device)
        self._denom          = torch.zeros(new_N, device=self.device)

        # rebuild optimizer so Adam states match new tensor sizes
        _update_optimizer_for_new_gaussians(self.optimizer, self.gaussians, self.cfg)

    def _save(self, tag):
        path = os.path.join(self.ckpt_dir, f"ckpt_{tag}.pt")
        torch.save({
            "gaussians":    self.gaussians.state_dict_custom(),
            "loss_history": self.loss_history,
            "psnr_history": self.psnr_history,
            "iter_history": self.iter_history,
        }, path)
        print(f"  [save] checkpoint → {path}")

    @classmethod
    def load_checkpoint(cls, path: str, gaussians: GaussianModel,
                        train_ds, val_ds, cfg, device: str = "cuda"):
        """Resume training from a saved checkpoint."""
        ckpt = torch.load(path, map_location=device)
        gaussians.load_state_dict_custom(ckpt["gaussians"])
        trainer = cls(gaussians, train_ds, val_ds, cfg,
                      ckpt_dir=os.path.dirname(path), device=device)
        trainer.loss_history = ckpt.get("loss_history", [])
        trainer.psnr_history = ckpt.get("psnr_history", [])
        trainer.iter_history = ckpt.get("iter_history", [])
        print(f"[Trainer] Resumed from {path}")
        return trainer
