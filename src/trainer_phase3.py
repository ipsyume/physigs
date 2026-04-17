"""
src/trainer_phase3.py
---------------------
Phase 3 Trainer — Inverse Rendering & Material Decomposition.

Loads a Phase 2 checkpoint (geometry already optimised) and fine-tunes:
  • per-Gaussian PBR attributes: albedo, roughness, normals
  • learnable HDR environment map

Geometry is FROZEN:
  _xyz, _scaling, _rotation, _features_dc, _features_rest, _opacity
  → gradients disabled, not included in optimiser.

Loss:
  L_total = L_photometric(pred, gt)          ← L1 + D-SSIM as in Phase 2
           + λ_normal × L_normal_unit        ← normals stay unit length
           + λ_smooth × L_albedo_tv          ← optional albedo TV smoothness

Training: 10 000 iterations (~30 min on T4).

Relighting: after training, swap env_map for any EnvMap preset
(make_studio / make_sunset / make_moonlight) and call render_relit().
"""

import os
import time
import random

import torch
import torch.nn.functional as F
import torch.optim as optim
from omegaconf import OmegaConf

from src.gaussian.model      import GaussianModel
from src.gaussian.rasterizer import render
from src.gaussian.env_map    import EnvMap
from src.gaussian.pbr_shader import shade
from src.utils.losses        import photometric
from src.utils.metrics       import evaluate


class Phase3Trainer:
    """
    Fine-tunes PBR materials from a Phase 2 Gaussian checkpoint.

    Args:
        gaussians : GaussianModel  (loaded from Phase 2 ckpt_final.pt)
        env_map   : EnvMap         (freshly initialised, NOT from Phase 2)
        train_ds  : BlenderDataset (split='train')
        val_ds    : BlenderDataset (split='val')
        cfg       : OmegaConf config (must contain training_phase3 block)
        ckpt_dir  : directory for saving checkpoints
        device    : 'cuda' or 'cpu'
    """

    def __init__(self, gaussians: GaussianModel, env_map: EnvMap,
                 train_ds, val_ds, cfg,
                 ckpt_dir: str = 'ckpts', device: str = 'cuda'):

        self.gaussians = gaussians
        self.env_map   = env_map
        self.train_ds  = train_ds
        self.val_ds    = val_ds
        self.cfg       = cfg
        self.ckpt_dir  = ckpt_dir
        self.device    = device
        os.makedirs(ckpt_dir, exist_ok=True)

        # ── Freeze geometry params ────────────────────────────────────────
        _freeze = ('_xyz', '_scaling', '_rotation',
                   '_features_dc', '_features_rest', '_opacity')
        for name, p in gaussians.named_parameters():
            if name in _freeze:
                p.requires_grad_(False)
        print('[Phase3Trainer] Geometry frozen.')
        n_trainable = sum(p.numel() for p in gaussians.parameters()
                          if p.requires_grad)
        print(f'[Phase3Trainer] Trainable params: '
              f'{n_trainable:,} (albedo + roughness + normals)')

        # ── Optimiser ─────────────────────────────────────────────────────
        p3 = cfg.training_phase3
        self.optimizer = optim.Adam([
            {'params': [gaussians._albedo],
             'lr': p3.lr_albedo,    'name': 'albedo'},
            {'params': [gaussians._roughness],
             'lr': p3.lr_roughness, 'name': 'roughness'},
            {'params': [gaussians._normals],
             'lr': p3.lr_normals,   'name': 'normals'},
            {'params': list(env_map.parameters()),
             'lr': p3.lr_env_map,   'name': 'env_map'},
        ], lr=0.0, eps=1e-15)

        # History for plotting
        self.loss_history = []
        self.psnr_history = []
        self.iter_history = []

    # ── Public entry point ────────────────────────────────────────────────

    def train(self, start_iter: int = 0):
        cfg    = self.cfg
        p3     = cfg.training_phase3
        total  = p3.iterations
        device = self.device
        n_train = len(self.train_ds)

        print(f'\n{"="*60}')
        print(f'  PhysiGS Phase 3 — Inverse Rendering')
        print(f'  {total:,} iterations  |  {n_train} training views')
        print(f'  Device: {device}')
        print(f'{"="*60}\n')

        t0 = time.time()

        for step in range(start_iter, total):

            # ── 1. Random training view ───────────────────────────────────
            idx    = random.randint(0, n_train - 1)
            sample = self.train_ds[idx]
            gt     = sample['image'].to(device)          # [H,W,3]

            c2w        = sample['c2w'].to(device)        # [4,4]
            cam_center = c2w[:3, 3]                      # [3] world cam pos

            cam = {
                'c2w': c2w,
                'fx': sample['fx'], 'fy': sample['fy'],
                'cx': sample['cx'], 'cy': sample['cy'],
                'H':  sample['H'],  'W':  sample['W'],
                'device': device,
            }

            # ── 2. PBR shading → per-Gaussian colours ─────────────────────
            pbr_colors = shade(
                self.gaussians, cam_center, self.env_map,
                metallic=float(p3.get('metallic', 0.0))
            )                                            # [N, 3]

            # ── 3. Differentiable rasterisation ───────────────────────────
            pred, _ = render(
                self.gaussians, cam,
                bg=(1.0, 1.0, 1.0),
                pbr_colors=pbr_colors
            )                                            # [H, W, 3]

            # ── 4. Loss ───────────────────────────────────────────────────
            loss_photo = photometric(pred, gt, cfg.training.lambda_dssim)

            # Normal unit-length regularisation (normals are re-normalised
            # after each step, so this is just a small stability term)
            loss_normal = (self.gaussians.normals.norm(dim=-1) - 1.0).pow(2).mean()

            total_loss = (loss_photo
                          + float(p3.lambda_normal) * loss_normal)

            # ── 5. Backprop ───────────────────────────────────────────────
            self.optimizer.zero_grad()
            total_loss.backward()
            self.optimizer.step()

            # Re-normalise normals after gradient step
            with torch.no_grad():
                self.gaussians._normals.data = F.normalize(
                    self.gaussians._normals.data, dim=-1)

            # ── 6. Logging ────────────────────────────────────────────────
            if step % cfg.training.log_interval == 0:
                loss_val = total_loss.item()
                elapsed  = time.time() - t0
                iters_s  = (step - start_iter + 1) / max(elapsed, 1e-6)
                eta_s    = (total - step) / max(iters_s, 1e-6)
                print(f'  iter {step:>6}/{total}  '
                      f'loss={loss_val:.4f}  '
                      f'speed={iters_s:.1f}it/s  '
                      f'ETA={eta_s/60:.1f}min')
                self.loss_history.append(loss_val)
                self.iter_history.append(step)

            # ── 7. Validation ─────────────────────────────────────────────
            if step % cfg.training.eval_interval == 0 and step > 0:
                psnr_val = self._eval_val()
                self.psnr_history.append(psnr_val)
                passed = '✓ PASS' if psnr_val > cfg.evaluation.psnr_target else '✗'
                print(f'\n  ── Val PSNR @ iter {step}: {psnr_val:.2f} dB  {passed}\n')

            # ── 8. Checkpoint ─────────────────────────────────────────────
            if step % cfg.training.save_interval == 0 and step > 0:
                self._save(f'phase3_{step}')

        self._save('phase3_final')
        elapsed = time.time() - t0
        print(f'\n{"="*60}')
        print(f'  Phase 3 training complete in {elapsed/60:.1f} min')
        print(f'  Checkpoint: {self.ckpt_dir}/ckpt_phase3_final.pt')
        print(f'{"="*60}\n')

    # ── Relighting ────────────────────────────────────────────────────────

    @torch.no_grad()
    def render_relit(self, sample: dict, new_env_map: EnvMap) -> torch.Tensor:
        """
        Render a single view under a different environment map.
        The Gaussian materials (albedo, roughness, normals) are unchanged.
        Returns [H, W, 3] float32 in [0, 1].
        """
        device = self.device
        c2w        = sample['c2w'].to(device)
        cam_center = c2w[:3, 3]
        cam = {
            'c2w': c2w,
            'fx': sample['fx'], 'fy': sample['fy'],
            'cx': sample['cx'], 'cy': sample['cy'],
            'H':  sample['H'],  'W':  sample['W'],
            'device': device,
        }
        pbr_colors = shade(self.gaussians, cam_center, new_env_map)
        pred, _    = render(self.gaussians, cam,
                            bg=(1.0, 1.0, 1.0), pbr_colors=pbr_colors)
        return pred.clamp(0, 1)

    # ── Internal helpers ──────────────────────────────────────────────────

    @torch.no_grad()
    def _eval_val(self, n_views: int = 10) -> float:
        self.gaussians.eval()
        self.env_map.eval()
        indices = random.sample(range(len(self.val_ds)),
                                min(n_views, len(self.val_ds)))
        psnr_sum = 0.0
        for i in indices:
            sample     = self.val_ds[i]
            c2w        = sample['c2w'].to(self.device)
            cam_center = c2w[:3, 3]
            cam = {
                'c2w': c2w, 'fx': sample['fx'], 'fy': sample['fy'],
                'cx': sample['cx'], 'cy': sample['cy'],
                'H': sample['H'],   'W': sample['W'],
                'device': self.device,
            }
            pbr_colors = shade(self.gaussians, cam_center, self.env_map)
            pred, _    = render(self.gaussians, cam,
                                bg=(1.0, 1.0, 1.0), pbr_colors=pbr_colors)
            psnr_sum  += evaluate(pred,
                                  sample['image'].to(self.device))['psnr']
        self.gaussians.train()
        self.env_map.train()
        return psnr_sum / len(indices)

    def _save(self, tag: str):
        path = os.path.join(self.ckpt_dir, f'ckpt_{tag}.pt')
        torch.save({
            'gaussians':    self.gaussians.state_dict_custom(),
            'env_map':      self.env_map.state_dict(),
            'loss_history': self.loss_history,
            'psnr_history': self.psnr_history,
            'iter_history': self.iter_history,
        }, path)
        print(f'  [save] → {path}')

    # ── Resume ────────────────────────────────────────────────────────────

    @classmethod
    def load_checkpoint(cls, path: str,
                        gaussians: GaussianModel, env_map: EnvMap,
                        train_ds, val_ds, cfg,
                        device: str = 'cuda'):
        """Resume Phase 3 training from a saved checkpoint."""
        ckpt = torch.load(path, map_location=device)
        gaussians.load_state_dict_custom(ckpt['gaussians'])
        env_map.load_state_dict(ckpt['env_map'])
        trainer = cls(gaussians, env_map, train_ds, val_ds, cfg,
                      ckpt_dir=os.path.dirname(path), device=device)
        trainer.loss_history = ckpt.get('loss_history', [])
        trainer.psnr_history = ckpt.get('psnr_history', [])
        trainer.iter_history = ckpt.get('iter_history', [])
        print(f'[Phase3Trainer] Resumed from {path}')
        return trainer
