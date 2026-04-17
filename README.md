# PhysiGS — Physics-Based Inverse Rendering with 3D Gaussian Splatting

> Real-time PBR material decomposition and relighting using 3D Gaussian Splatting.  
> Undergraduate Capstone Project

---

## 🎯 Overview

PhysiGS extends baseline 3D Gaussian Splatting (3DGS) with a full **physically-based rendering (PBR)** pipeline that decomposes a scene into intrinsic material properties — albedo, roughness, and surface normals — alongside a learnable environment map. This enables **real-time relighting without any retraining**.

The project is implemented across two phases:

| Phase | Description | PSNR |
|-------|-------------|------|
| Phase 2 — Baseline 3DGS | Standard Gaussian Splatting with spherical harmonics | 20.00 dB |
| Phase 3 — Inverse Rendering | PBR decomposition + environment map learning | **25.33 dB** |

---

## ✨ Key Results

- 📈 **+5.33 dB PSNR improvement** over baseline (20.00 → 25.33 dB)
- ⚡ **173.1 FPS** real-time PBR rendering (target: >60 FPS)
- 💡 **Zero-retraining relighting** — swap environment maps instantly
- 📦 Compact representation with only **8,811 Gaussians**
- 🗺️ Learnable **256×512 environment map**

---

## 🖼️ Results

### Material Decomposition
Albedo, roughness, and surface normals extracted from a real COLMAP scene (Pikachu toy).

![Material Decomposition](assets/phase3_material_decomposition.png)

### Phase 2 vs Phase 3 Comparison
![Comparison](assets/phase3_comparison.png)

### Real-Time Relighting Demo
No retraining — just swap the environment map.

![Relighting](assets/phase3_relighting_demo.png)

### Training Curves
![Training Curves](assets/phase3_training_curves.png)

---

## 📁 Project Structure

```
physigs/
├── configs/
│   └── default.yaml              # All hyperparameters
├── src/
│   ├── data/
│   │   ├── dataset.py            # Blender/synthetic dataset loader
│   │   └── real_dataset.py       # COLMAP real-world dataset loader
│   ├── gaussian/
│   │   ├── model.py              # GaussianModel with PBR attributes
│   │   ├── rasterizer.py         # gsplat-based differentiable renderer
│   │   ├── env_map.py            # Learnable HDR environment map
│   │   └── pbr_shader.py         # PBR shading + material warm-start
│   ├── utils/
│   │   ├── losses.py             # Photometric + normal regularisation
│   │   └── metrics.py            # PSNR, SSIM, FPS measurement
│   ├── trainer.py                # Phase 2 trainer (baseline 3DGS)
│   └── trainer_phase3.py         # Phase 3 trainer (inverse rendering)
├── notebook/
│   ├── 00_setup.ipynb            # Environment setup
│   ├── 00b_colmap.ipynb          # COLMAP reconstruction pipeline
│   ├── 01_baseline_3dgs(LEGO).ipynb
│   ├── 01_baseline_3dgs(PIKACHU).ipynb
│   ├── 02_inverse_rendering(LEGO).ipynb
│   └── 02_inverse_rendering(PIKACHU).ipynb
└── assets/                       # Result images
```

---

## 🚀 Getting Started

### Prerequisites
- Google Colab with GPU (T4 or better)
- Google Drive with the dataset

### Installation
All dependencies are installed automatically in the setup notebook. Key packages:

```bash
pip install gsplat==1.5.3
pip install omegaconf imageio lpips torchmetrics
```

### Running the Project

Run the notebooks **in order**:

```
00_setup.ipynb              → Install dependencies
00b_colmap.ipynb            → Reconstruct camera poses
01_baseline_3dgs.ipynb      → Train Phase 2 (baseline)
02_inverse_rendering.ipynb  → Train Phase 3 (PBR)
```

---

## 🔧 Configuration

All hyperparameters are in `configs/default.yaml`. Key Phase 3 settings:

```yaml
training_phase3:
  iterations: 10000
  lr_albedo: 0.001
  lr_roughness: 0.0005
  lr_normals: 0.0005
  lr_env_map: 0.001
  lambda_normal: 0.05
  metallic: 0.0        # Pikachu is dielectric (plastic toy)

inverse:
  env_map_res: 256
```

---

## 📊 Dataset

- **Scene**: Pikachu toy (real-world capture)
- **Pipeline**: COLMAP → sparse reconstruction → camera poses
- **Splits**: train / val / test
- **Resolution**: 800×600
- **Background**: Dark (non-white)

---

## 🧠 Method Summary

### Phase 2 — Baseline 3DGS
Standard 3D Gaussian Splatting using spherical harmonics (SH) for appearance. Lighting is **baked** into the SH coefficients — cannot relight.

### Phase 3 — Inverse Rendering
Each Gaussian is extended with learnable PBR attributes:
- **Albedo** (RGB) — base colour
- **Roughness** (scalar) — surface micro-roughness
- **Normals** (3D vector) — surface orientation

A learnable **HDR environment map** models scene illumination. At render time, a Cook-Torrance BRDF shader combines these to produce physically plausible images. Because lighting and materials are separated, novel lighting can be applied **without retraining**.

---

## 📦 Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| gsplat | 1.5.3 | Differentiable Gaussian rasterizer |
| torch | ≥2.0 | Deep learning framework |
| omegaconf | latest | Config management |
| torchmetrics | latest | PSNR / SSIM metrics |
| lpips | latest | Perceptual loss |
| imageio | latest | Image I/O |

---

## 📝 Notes

- Checkpoints (`ckpts/`) and raw data (`data/`) are excluded from this repo due to size
- The PSNR metric must use `data_range=1.0` for images in [0,1] range
- Warm-starting albedo from Phase 2 SH colours significantly accelerates Phase 3 convergence

---

## 📄 License

This project is for academic purposes only.
