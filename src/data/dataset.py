"""
src/data/dataset.py
-------------------
BlenderDataset  —  loads the NeRF-Synthetic dataset (Blender format).

Compatible scenes (all free, ~100 MB each):
  lego | drums | ship | hotdog | chair | ficus | materials | mic

Dataset layout expected on disk:
  <root>/
      transforms_train.json
      transforms_val.json
      transforms_test.json
      train/
          r_000.png
          r_001.png
          ...
      val/   (same)
      test/  (same)

Each JSON has the structure:
  {
    "camera_angle_x": <float>,
    "frames": [
        {"file_path": "./train/r_000", "transform_matrix": [[...],[...],[...],[...]]},
        ...
    ]
  }

Usage:
  from src.data.dataset import BlenderDataset, build_camera_from_sample
  train_ds = BlenderDataset("/content/drive/MyDrive/physigs/data/lego",
                            split="train", resolution=400)
  sample = train_ds[0]
  # sample keys: "image" [H,W,3], "c2w" [4,4], "idx" int,
  #              "fx" float, "fy" float, "cx" float, "cy" float
"""

import os
import json
import math

import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class BlenderDataset(Dataset):
    """
    Loads one split (train / val / test) of a NeRF-Synthetic Blender scene.

    Args:
        root        : path to the scene folder containing transforms_*.json
        split       : "train" | "val" | "test"
        resolution  : output image size (square).  400 is safe on free Colab T4.
                      Use 800 if you have a Pro GPU with > 12 GB VRAM.
        white_bg    : composite RGBA onto white background (matches Blender renders)
        preload     : if True, loads all images to RAM up front (~1.2 GB at res=400)
                      Set False on free Colab to avoid OOM on the system RAM.
    """

    def __init__(
        self,
        root: str,
        split: str = "train",
        resolution: int = 400,
        white_bg: bool = True,
        preload: bool = False,
    ):
        super().__init__()
        self.root       = root
        self.split      = split
        self.resolution = resolution
        self.white_bg   = white_bg
        self.preload    = preload

        # ---- load JSON ------------------------------------------------
        json_path = os.path.join(root, f"transforms_{split}.json")
        if not os.path.exists(json_path):
            raise FileNotFoundError(
                f"Transforms file not found: {json_path}\n"
                f"Make sure the dataset is at: {root}"
            )
        with open(json_path) as f:
            meta = json.load(f)

        self.camera_angle_x: float = meta["camera_angle_x"]
        # NeRF-Synthetic test JSON interleaves depth map entries (r_0_depth_0001).
        # Filter to RGB-only frames so evaluation only uses real images.
        all_frames = meta["frames"]
        self.frames: list = [
            f for f in all_frames
            if "depth" not in f["file_path"] and "normal" not in f["file_path"]
        ]
        if len(self.frames) < len(all_frames):
            print(f"[BlenderDataset] {split}: kept {len(self.frames)} RGB frames "
                  f"(filtered out {len(all_frames)-len(self.frames)} depth/normal entries)")

        # ---- derived camera intrinsics (same for every frame) ---------
        # focal length from horizontal FOV
        self.focal = 0.5 * resolution / math.tan(0.5 * self.camera_angle_x)
        self.cx    = resolution / 2.0
        self.cy    = resolution / 2.0

        # ---- optional preload ----------------------------------------
        self._cache = {}
        if preload:
            print(f"[BlenderDataset] preloading {len(self.frames)} {split} images …")
            for i in range(len(self.frames)):
                self._cache[i] = self._load_image(i)
            print("[BlenderDataset] preload complete.")

    # ------------------------------------------------------------------
    # Core interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, idx: int) -> dict:
        image = self._cache[idx] if idx in self._cache else self._load_image(idx)
        c2w   = torch.tensor(
            self.frames[idx]["transform_matrix"], dtype=torch.float32
        )  # [4,4]

        return {
            "image": image,          # [H, W, 3]  float32  in [0,1]
            "c2w":   c2w,            # [4, 4]     camera-to-world matrix
            "idx":   idx,
            # intrinsics (handy to have per-sample for build_camera_from_sample)
            "fx": self.focal,
            "fy": self.focal,
            "cx": self.cx,
            "cy": self.cy,
            "H":  self.resolution,
            "W":  self.resolution,
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _load_image(self, idx: int) -> torch.Tensor:
        """Load, resize, composite, and return an RGB tensor [H,W,3]."""
        raw_path = self.frames[idx]["file_path"]
        # file_path may be "./train/r_000" (no extension) or full path
        if not raw_path.endswith(".png"):
            raw_path = raw_path + ".png"
        # strip leading "./" safely — lstrip('./')  is WRONG because lstrip
        # treats the argument as a set of characters to strip, not a prefix.
        # e.g. './train/r_0.png'.lstrip('./') = 'rain/r_0.png'  ← drops 't'!
        if raw_path.startswith("./"):
            raw_path = raw_path[2:]
        full_path = os.path.join(self.root, raw_path)

        img = Image.open(full_path).convert("RGBA")
        if img.size != (self.resolution, self.resolution):
            img = img.resize(
                (self.resolution, self.resolution), Image.LANCZOS
            )

        rgba = np.array(img, dtype=np.float32) / 255.0   # [H,W,4]
        alpha = rgba[..., 3:4]
        rgb   = rgba[..., :3]

        # composite over white or black background
        bg = 1.0 if self.white_bg else 0.0
        rgb = rgb * alpha + bg * (1.0 - alpha)
        return torch.from_numpy(rgb)                       # [H,W,3]

    def get_intrinsics(self) -> dict:
        """
        Returns a dict with camera intrinsics for this dataset.
        All values are in pixels at the current resolution.
        """
        return {
            "fx": self.focal,
            "fy": self.focal,
            "cx": self.cx,
            "cy": self.cy,
            "H":  self.resolution,
            "W":  self.resolution,
        }

    def get_all_c2ws(self) -> torch.Tensor:
        """
        Returns all camera-to-world matrices stacked as [N, 4, 4].
        Useful for computing scene bounds and initialising Gaussian positions.
        """
        return torch.stack([
            torch.tensor(f["transform_matrix"], dtype=torch.float32)
            for f in self.frames
        ])

    def scene_radius(self) -> float:
        """
        Rough scene radius: max distance from origin among all camera centres.
        Used to set Gaussian initialisation scale.
        """
        c2ws = self.get_all_c2ws()          # [N,4,4]
        cam_centres = c2ws[:, :3, 3]        # [N,3]
        return float(cam_centres.norm(dim=-1).max())

    def __repr__(self) -> str:
        return (
            f"BlenderDataset(root={self.root!r}, split={self.split!r}, "
            f"n={len(self)}, res={self.resolution}, "
            f"focal={self.focal:.1f}px)"
        )


# ---------------------------------------------------------------------------
# Camera dict builder
# ---------------------------------------------------------------------------

def build_camera_from_sample(sample: dict, device: str = "cuda") -> dict:
    """
    Convert a dataset sample into the camera dict expected by the rasterizer.

    Args:
        sample : one item from BlenderDataset.__getitem__
        device : "cuda" or "cpu"

    Returns:
        cam dict with keys: c2w, fx, fy, cx, cy, H, W, device
    """
    return {
        "c2w":    sample["c2w"].to(device),
        "fx":     sample["fx"],
        "fy":     sample["fy"],
        "cx":     sample["cx"],
        "cy":     sample["cy"],
        "H":      sample["H"],
        "W":      sample["W"],
        "device": device,
    }
