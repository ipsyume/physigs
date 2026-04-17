"""
src/utils/metrics.py
--------------------
Quantitative evaluation metrics.

Targets from PhysiGS proposal §VII.B:
  PSNR  > 28.0 dB
  SSIM  > 0.85
  FPS   > 60  (measured separately with torch.cuda.Event)
"""

import torch


def _to_nchw(t: torch.Tensor) -> torch.Tensor:
    t = t.detach().cpu().clamp(0, 1)
    if t.dim() == 3 and t.shape[-1] == 3:   # [H,W,3] → [3,H,W]
        t = t.permute(2, 0, 1)
    if t.dim() == 3:                         # [3,H,W] → [1,3,H,W]
        t = t.unsqueeze(0)
    return t                                 # always [1,3,H,W]


def psnr(pred: torch.Tensor, target: torch.Tensor) -> dict:
    """
    Peak Signal-to-Noise Ratio.
    Accepts [H,W,3] or [3,H,W] float32 in [0,1].
    """
    from torchmetrics.functional import peak_signal_noise_ratio as psnr_fn
    val = psnr_fn(_to_nchw(pred), _to_nchw(target), data_range=1.0).item()
    return {"psnr": round(val, 3), "psnr_pass": val > 28.0}


def ssim(pred: torch.Tensor, target: torch.Tensor) -> dict:
    """
    Structural Similarity Index.
    Accepts [H,W,3] or [3,H,W] float32 in [0,1].
    """
    from torchmetrics.functional import structural_similarity_index_measure as ssim_fn
    val = ssim_fn(_to_nchw(pred), _to_nchw(target), data_range=1.0).item()
    return {"ssim": round(val, 4), "ssim_pass": val > 0.85}


def evaluate(pred: torch.Tensor, target: torch.Tensor) -> dict:
    """
    Run all metrics and return a combined result dict.
    Accepts [H,W,3] or [3,H,W] float32 in [0,1].
    Adds overall_pass = True only if both PSNR and SSIM targets are met.
    """
    result = {**psnr(pred, target), **ssim(pred, target)}
    result["overall_pass"] = result["psnr_pass"] and result["ssim_pass"]
    return result


def measure_fps(gaussians, cam: dict, n_frames: int = 100) -> float:
    """
    Measure rendering FPS using CUDA events (accurate on GPU).
    Target: > 60 FPS.
    """
    from src.gaussian.rasterizer import render
    import torch

    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end   = torch.cuda.Event(enable_timing=True)

    # warm-up
    with torch.no_grad():
        for _ in range(5):
            render(gaussians, cam)
    torch.cuda.synchronize()

    start.record()
    with torch.no_grad():
        for _ in range(n_frames):
            render(gaussians, cam)
    end.record()
    torch.cuda.synchronize()

    elapsed_ms = start.elapsed_time(end)
    fps = n_frames / (elapsed_ms / 1000.0)
    passed = fps > 60.0
    print(f"  FPS: {fps:.1f}  ({'PASS' if passed else 'FAIL'} — target > 60)")
    return fps
