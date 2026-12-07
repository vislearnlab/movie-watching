"""
Box-mean pooling of a dense per-pixel map onto the 120-tile grid, using the exact square
footprint DeepMeaning crops for each fine patch (240px on the 1920x1080 canvas, centered on
the tile center), so motion/saliency/meaning/gaze all share tile centers.
"""

import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "preprocessing" / "stimulus_prep"))
from patch_grid import compute_patch_grid  # noqa: E402

DISPLAY_W, DISPLAY_H = 1920, 1080
PATCH_PX = 240  # matches DeepMeaning FINE_PATCH_SIZE
N_COLS = 15

CENTERS, _GRID_INFO = compute_patch_grid(PATCH_PX, N_COLS, DISPLAY_W, DISPLAY_H)
assert len(CENTERS) == 120


@lru_cache(maxsize=None)
def _box_bounds(src_w: int, src_h: int) -> tuple:
    # Same rounding as DeepMeaning's crop (round(c - size/2)), then mapped canvas -> source.
    sx, sy = src_w / DISPLAY_W, src_h / DISPLAY_H
    x0c = np.round(CENTERS["center_x"].to_numpy() - PATCH_PX / 2)
    y0c = np.round(CENTERS["center_y"].to_numpy() - PATCH_PX / 2)
    x0, x1 = np.round(x0c * sx).astype(int), np.round((x0c + PATCH_PX) * sx).astype(int)
    y0, y1 = np.round(y0c * sy).astype(int), np.round((y0c + PATCH_PX) * sy).astype(int)
    assert x0.min() >= 0 and y0.min() >= 0 and x1.max() <= src_w and y1.max() <= src_h
    return x0, x1, y0, y1


def tile_center_values(img_map: np.ndarray) -> np.ndarray:
    """(H, W) map in source-frame pixels -> (120,) row-major values of the pixel at each tile center."""
    h, w = img_map.shape
    x = np.clip(np.round(CENTERS["center_x"].to_numpy() * w / DISPLAY_W).astype(int), 0, w - 1)
    y = np.clip(np.round(CENTERS["center_y"].to_numpy() * h / DISPLAY_H).astype(int), 0, h - 1)
    return img_map[y, x].astype(np.float64)


MAP_SIGMA_PX = 46.0  # display px, same as gaze and face smoothing


@lru_cache(maxsize=None)
def _center_kernels(src_w: int, src_h: int) -> tuple:
    # Separable Gaussian evaluated at the tile centers; zero outside the frame (as in calc_face_tiles.py).
    s = MAP_SIGMA_PX * src_w / DISPLAY_W
    ux, ix = np.unique(CENTERS["center_x"].to_numpy() * src_w / DISPLAY_W, return_inverse=True)
    uy, iy = np.unique(CENTERS["center_y"].to_numpy() * src_h / DISPLAY_H, return_inverse=True)
    norm = 1 / (np.sqrt(2 * np.pi) * s)
    kx = norm * np.exp(-(np.arange(src_w)[None, :] - ux[:, None]) ** 2 / (2 * s ** 2))
    ky = norm * np.exp(-(np.arange(src_h)[None, :] - uy[:, None]) ** 2 / (2 * s ** 2))
    return kx, ky, ix, iy


def tile_center_map_values(img_map: np.ndarray) -> np.ndarray:
    """(H, W) map in source-frame pixels -> (120,) values of the Gaussian-blurred (sigma=46 display px) map at each tile center."""
    h, w = img_map.shape
    kx, ky, ix, iy = _center_kernels(w, h)
    return (ky @ img_map.astype(np.float64) @ kx.T)[iy, ix]


def tile_box_means(img_map: np.ndarray) -> np.ndarray:
    """(H, W) map in source-frame pixels -> (120,) row-major tile means."""
    h, w = img_map.shape
    x0, x1, y0, y1 = _box_bounds(w, h)
    ii = cv2.integral(np.ascontiguousarray(img_map, dtype=np.float64))
    sums = ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0]
    return sums / ((x1 - x0) * (y1 - y0))
