
"""
src/data/real_dataset.py
------------------------
Dataset loader for real-world captures processed by COLMAP.
Reads transforms_train/val/test.json produced by 00b_colmap.ipynb.
"""

import os
import json
import torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset


class RealDataset(Dataset):
    """
    Loads real-world captures from transforms_{split}.json.

    Args:
        root      : path to scene folder (e.g. physigs/data/pikachu)
        split     : 'train', 'val', or 'test'
        resolution: resize images to this on the long edge (-1 = no resize)
        white_bg  : if True, alpha-composite over white
    """

    def __init__(self, root: str, split: str = 'train',
                 resolution: int = 400, white_bg: bool = True):
        self.root       = root
        self.split      = split
        self.resolution = resolution
        self.white_bg   = white_bg

        tf_path = os.path.join(root, f'transforms_{split}.json')
        if not os.path.exists(tf_path):
            raise FileNotFoundError(f'Missing: {tf_path}')

        with open(tf_path) as f:
            meta = json.load(f)

        # Global intrinsics (may be overridden per frame)
        self._global_fl_x = float(meta.get('fl_x', meta.get('fl', 0)))
        self._global_fl_y = float(meta.get('fl_y', self._global_fl_x))
        self._global_cx   = float(meta.get('cx', 0))
        self._global_cy   = float(meta.get('cy', 0))
        self._global_W    = int(meta.get('w', 0))
        self._global_H    = int(meta.get('h', 0))

        self.frames = meta['frames']

        # Load COLMAP sparse pointcloud if available
        self.pointcloud = self._load_pointcloud(root)

    def _read_points3D_bin(self, path):
        """Parse COLMAP binary points3D.bin into a float32 tensor."""
        import struct
        pts = []
        with open(path, 'rb') as f:
            num_pts = struct.unpack('<Q', f.read(8))[0]
            for _ in range(num_pts):
                f.read(8)                          # point3D_id (uint64)
                x, y, z = struct.unpack('<ddd', f.read(24))
                f.read(3)                          # r, g, b
                f.read(8)                          # error (double)
                track_len = struct.unpack('<Q', f.read(8))[0]
                f.read(8 * track_len)              # track elements
                pts.append([x, y, z])
        return torch.tensor(pts, dtype=torch.float32) if pts else None

    def _read_points3D_bin(self, path):
        """Parse COLMAP binary points3D.bin into a float32 tensor."""
        import struct
        pts = []
        with open(path, 'rb') as f:
            num_pts = struct.unpack('<Q', f.read(8))[0]
            for _ in range(num_pts):
                f.read(8)                          # point3D_id (uint64)
                x, y, z = struct.unpack('<ddd', f.read(24))
                f.read(3)                          # r, g, b
                f.read(8)                          # error (double)
                track_len = struct.unpack('<Q', f.read(8))[0]
                f.read(8 * track_len)              # track elements
                pts.append([x, y, z])
        return torch.tensor(pts, dtype=torch.float32) if pts else None

    def _read_points3D_bin(self, path):
        """Parse COLMAP binary points3D.bin into a float32 tensor."""
        import struct
        pts = []
        with open(path, 'rb') as f:
            num_pts = struct.unpack('<Q', f.read(8))[0]
            for _ in range(num_pts):
                f.read(8)                          # point3D_id (uint64)
                x, y, z = struct.unpack('<ddd', f.read(24))
                f.read(3)                          # r, g, b
                f.read(8)                          # error (double)
                track_len = struct.unpack('<Q', f.read(8))[0]
                f.read(8 * track_len)              # track elements
                pts.append([x, y, z])
        return torch.tensor(pts, dtype=torch.float32) if pts else None

    def _read_points3D_bin(self, path):
        """Parse COLMAP binary points3D.bin into a float32 tensor."""
        import struct
        pts = []
        with open(path, 'rb') as f:
            num_pts = struct.unpack('<Q', f.read(8))[0]
            for _ in range(num_pts):
                f.read(8)                          # point3D_id (uint64)
                x, y, z = struct.unpack('<ddd', f.read(24))
                f.read(3)                          # r, g, b
                f.read(8)                          # error (double)
                track_len = struct.unpack('<Q', f.read(8))[0]
                f.read(8 * track_len)              # track elements
                pts.append([x, y, z])
        return torch.tensor(pts, dtype=torch.float32) if pts else None

    def _read_points3D_bin(self, path):
        """Parse COLMAP binary points3D.bin into a float32 tensor."""
        import struct
        pts = []
        with open(path, 'rb') as f:
            num_pts = struct.unpack('<Q', f.read(8))[0]
            for _ in range(num_pts):
                f.read(8)                          # point3D_id (uint64)
                x, y, z = struct.unpack('<ddd', f.read(24))
                f.read(3)                          # r, g, b
                f.read(8)                          # error (double)
                track_len = struct.unpack('<Q', f.read(8))[0]
                f.read(8 * track_len)              # track elements
                pts.append([x, y, z])
        return torch.tensor(pts, dtype=torch.float32) if pts else None

    def _read_points3D_bin(self, path):
        """Parse COLMAP binary points3D.bin into a float32 tensor."""
        import struct
        pts = []
        with open(path, 'rb') as f:
            num_pts = struct.unpack('<Q', f.read(8))[0]
            for _ in range(num_pts):
                f.read(8)                          # point3D_id (uint64)
                x, y, z = struct.unpack('<ddd', f.read(24))
                f.read(3)                          # r, g, b
                f.read(8)                          # error (double)
                track_len = struct.unpack('<Q', f.read(8))[0]
                f.read(8 * track_len)              # track elements
                pts.append([x, y, z])
        return torch.tensor(pts, dtype=torch.float32) if pts else None

    def _read_points3D_bin(self, path):
        """Parse COLMAP binary points3D.bin into a float32 tensor."""
        import struct
        pts = []
        with open(path, 'rb') as f:
            num_pts = struct.unpack('<Q', f.read(8))[0]
            for _ in range(num_pts):
                f.read(8)                          # point3D_id (uint64)
                x, y, z = struct.unpack('<ddd', f.read(24))
                f.read(3)                          # r, g, b
                f.read(8)                          # error (double)
                track_len = struct.unpack('<Q', f.read(8))[0]
                f.read(8 * track_len)              # track elements
                pts.append([x, y, z])
        return torch.tensor(pts, dtype=torch.float32) if pts else None

    def _load_pointcloud(self, root: str):
        """Load COLMAP sparse points from points3D.bin, .txt or .ply."""
        import os

        # .bin (binary) — most common COLMAP output
        bin_path = os.path.join(root, 'sparse', '0', 'points3D.bin')
        if os.path.exists(bin_path):
            try:
                pts = self._read_points3D_bin(bin_path)
                if pts is not None:
                    print(f'[RealDataset] Loaded {len(pts)} COLMAP points from .bin')
                    return pts
            except Exception as e:
                print(f'[RealDataset] .bin read failed: {e}')

        ply_path = os.path.join(root, 'sparse', '0', 'points3D.ply')
        txt_path = os.path.join(root, 'sparse', '0', 'points3D.txt')

        if os.path.exists(ply_path):
            try:
                import open3d as o3d
                pcd = o3d.io.read_point_cloud(ply_path)
                pts = torch.tensor(np.asarray(pcd.points), dtype=torch.float32)
                print(f'[RealDataset] Loaded {len(pts)} COLMAP points from .ply')
                return pts
            except ImportError:
                pass

        if os.path.exists(txt_path):
            pts = []
            with open(txt_path) as f:
                for line in f:
                    if line.startswith('#') or line.strip() == '':
                        continue
                    parts = line.split()
                    # points3D.txt format: ID X Y Z R G B ERROR TRACK...
                    pts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            if pts:
                pts = torch.tensor(pts, dtype=torch.float32)
                print(f'[RealDataset] Loaded {len(pts)} COLMAP points from .txt')
                return pts

        print('[RealDataset] No COLMAP pointcloud found — will use random init')
        return None

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, idx):
        frame = self.frames[idx]

        # ── Image ──────────────────────────────────────────────────────
        img_path = os.path.join(self.root, frame['file_path'])
        if not os.path.exists(img_path):
            # Try adding extension
            for ext in ['jpg', 'jpeg', 'png']:
                if os.path.exists(img_path + '.' + ext):
                    img_path += '.' + ext
                    break

        img = Image.open(img_path).convert('RGBA')
        W_orig, H_orig = img.size

        if self.resolution > 0:
            scale = self.resolution / max(W_orig, H_orig)
            W_new = int(W_orig * scale)
            H_new = int(H_orig * scale)
            img   = img.resize((W_new, H_new), Image.LANCZOS)
        else:
            W_new, H_new = W_orig, H_orig

        img_np = np.array(img).astype(np.float32) / 255.0  # [H, W, 4]

        if img_np.shape[-1] == 4:
            alpha = img_np[..., 3:4]
            bg_val = 1.0 if self.white_bg else 0.0
            img_np = img_np[..., :3] * alpha + (1.0 - alpha) * bg_val
        else:
            img_np = img_np[..., :3]

        image = torch.from_numpy(img_np)                   # [H, W, 3]

        # ── Camera pose ────────────────────────────────────────────────
        c2w = torch.tensor(frame['transform_matrix'], dtype=torch.float32)
                # COLMAP outputs OpenCV convention (Y down, Z forward)
        # 3DGS expects OpenGL convention (Y up, Z backward) — flip Y and Z axes

        # ── Intrinsics ─────────────────────────────────────────────────
        # Per-frame intrinsics override globals
        fl_x   = float(frame.get('fl_x', self._global_fl_x))
        fl_y   = float(frame.get('fl_y', self._global_fl_y))
        cx_raw = float(frame.get('cx',   self._global_cx))
        cy_raw = float(frame.get('cy',   self._global_cy))
        W_meta = int(frame.get('w',    self._global_W or W_orig))
        H_meta = int(frame.get('h',    self._global_H or H_orig))

        # Scale intrinsics to match resized image
        sx   = W_new / W_meta if W_meta > 0 else 1.0
        sy   = H_new / H_meta if H_meta > 0 else 1.0

        return {
            'image': image,               # [H, W, 3] float32
            'c2w'  : c2w,                 # [4, 4]  float32
            'fx'   : fl_x * sx,
            'fy'   : fl_y * sy,
            'cx'   : cx_raw * sx,
            'cy'   : cy_raw * sy,
            'H'    : H_new,
            'W'    : W_new,
        }

    def __repr__(self):
        return (f'RealDataset(split={self.split}, n={len(self)}, '
                f'res={self.resolution})')
