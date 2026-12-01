"""Synthetic tissue, tiles and MAF files for the tests."""

import os

import numpy as np
import scipy.ndimage
import skimage.io


def tissue(shape, seed=0):
    """Nucleus-like blobs on a dark background, values in [0, 1]."""
    rng = np.random.default_rng(seed)
    img = np.zeros(shape, np.float32)
    n = shape[0] * shape[1] // 250
    img[rng.integers(0, shape[0], n), rng.integers(0, shape[1], n)] = rng.uniform(0.3, 1.0, n)
    img = scipy.ndimage.gaussian_filter(img, 2.5)
    return img / img.max()


def to_uint16(img):
    return np.clip(img * 50000 + 1000, 0, 65535).astype(np.uint16)


def grid(rows, cols, tile, overlap):
    """Nominal ``(y, x)`` positions of a raster of tiles, row by row."""
    step = int(round(tile * (1 - overlap)))
    return np.array([[r * step, c * step] for r in range(rows) for c in range(cols)], float)


def crop(canvas, yx, tile):
    y, x = (int(round(v)) for v in yx)
    return canvas[y : y + tile, x : x + tile]


def write_round(root, name, tiles, token="ch03"):
    """Write tiles as ``<root>/<name>/PositionXXX/<name>_PositionXXX_<token>.tif``; returns the round dir."""
    round_dir = os.path.join(root, name)
    for k, img in enumerate(tiles, 1):
        d = os.path.join(round_dir, f"Position{k:03d}")
        os.makedirs(d, exist_ok=True)
        skimage.io.imsave(os.path.join(d, f"{name}_Position{k:03d}_{token}.tif"), img, check_contrast=False)
    return round_dir


def write_maf(path, positions_yx, pixel_size_um, extra_before=0):
    """A LAS X-style MAF with the stage points of ``positions_yx`` (pixels), after ``extra_before`` dummy points."""
    pts = [(-1e-3 * (i + 1), -1e-3 * (i + 1)) for i in range(extra_before)]
    pts += [(float(x) * pixel_size_um * 1e-6 + 0.01, float(y) * pixel_size_um * 1e-6 + 0.02) for y, x in positions_yx]
    with open(path, "w") as f:
        f.write('<?xml version="1.0" encoding="utf-8"?>\n<StagePositionList>\n')
        for i, (sx, sy) in enumerate(pts):
            f.write(f'  <XYZStagePointDefinition PositionIdentifier="P{i + 1}" StageXPos="{sx!r}" StageYPos="{sy!r}" StageZPos="0"/>\n')
        f.write("</StagePositionList>\n")
    return path
