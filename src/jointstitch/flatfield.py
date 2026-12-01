"""Flat-field (illumination) correction.

A flat field is a smooth profile of the tile, mean 1, in raw sensor orientation: the mean
of the maximum projections of many tiles, Gaussian-smoothed. Dividing every tile by it
removes the darker tile edges that otherwise show up as dark seams in the overlaps.
"""

import logging
import os
from pathlib import Path

import numpy as np
import scipy.ndimage
import skimage.io

from .layout import find_channel_file, parse_channels, sorted_position_dirs
from .tileconfig import read_tile_config

log = logging.getLogger(__name__)


def _mip(path):
    img = skimage.io.imread(path)
    return (np.max(img, axis=0) if img.ndim == 3 else img).astype(np.float64)


def _corner_to_centre(ff):
    h, w = ff.shape
    c = ff[h // 2 - h // 8 : h // 2 + h // 8, w // 2 - w // 8 : w // 2 + w // 8].mean()
    return ff[: h // 20, : w // 20].mean() / c


def normalise(ff, source=""):
    """Check that ``ff`` is a positive 2D profile and scale it to mean 1 (float32)."""
    ff = np.asarray(ff, dtype=np.float32)
    if ff.ndim != 2 or np.any(ff <= 0):
        raise ValueError(f"Flat field must be a positive 2D image: {source}")
    ff /= ff.mean()
    log.info(
        "Flat field %s: shape %s, corner/centre %.3f, min/max %.3f/%.3f",
        source,
        ff.shape,
        _corner_to_centre(ff),
        ff.min(),
        ff.max(),
    )
    return ff


def tile_paths(config_file, input_dir=None, files=None, channel_from=None, channel_to=None):
    """Paths of the tiles listed in a TileConfiguration (``files`` maps names to paths)."""
    names = [d["filename"] for d in read_tile_config(config_file, channel_from, channel_to)]
    if files is not None:
        return [files[n] for n in names]
    return [os.path.join(input_dir, n) for n in names]


def estimate_flat_field(paths, sigma=64.0):
    """Mean of the maximum projections of the tiles at ``paths``, Gaussian-smoothed (not normalised)."""
    acc = None
    for path in paths:
        img = _mip(path)
        acc = img if acc is None else acc + img
    if acc is None:
        raise ValueError("No tiles to estimate a flat field from")
    return scipy.ndimage.gaussian_filter(acc / len(paths), sigma)


def load_or_estimate_flat_field(
    spec, config_file, input_dir=None, files=None, sigma=64.0, channel_from=None, channel_to=None
):
    """Flat field for one channel, or None.

    ``spec``: ``none`` / None (no correction), ``auto`` (estimated from the tiles of this
    TileConfiguration) or the path of a tile-sized ``.tif`` / ``.npy`` profile.
    """
    if spec is None or str(spec).lower() == "none":
        return None
    if str(spec).lower() == "auto":
        paths = tile_paths(config_file, input_dir, files, channel_from, channel_to)
        ff = estimate_flat_field(paths, sigma)
        source = f"auto ({len(paths)} tiles, sigma {sigma:g} px)"
    else:
        spec = str(spec)
        ff = np.load(spec) if spec.endswith(".npy") else skimage.io.imread(spec)
        source = spec
    return normalise(ff, source)


def apply_flat_field(image, ff):
    """Divide by the flat field and return the original pixel type (rounded and clipped for integers)."""
    if ff is None:
        return image
    if image.shape != ff.shape:
        raise ValueError(
            f"Flat field shape {ff.shape} does not match tile shape {image.shape}"
        )
    out = image.astype(np.float32) / ff
    if np.issubdtype(image.dtype, np.integer):
        info = np.iinfo(image.dtype)
        return np.clip(np.rint(out), info.min, info.max).astype(image.dtype)
    return out.astype(image.dtype)


def estimate_pooled_flat_fields(data_dirs, round_name, channels, output_dir, sigma=64.0):
    """One flat field per channel, pooled over the tiles of several samples.

    Tiles are read in place from ``<data_dir>/<round_name>/PositionXXX/*<token>*.tif`` for
    every data dir. ``channels`` is a spec such as ``"ch00=561-CA9,ch03=DAPI"``; profiles
    are written as ``<output_dir>/<name>.tif`` (float32, mean 1), the layout that
    ``jointstitch mosaic-joint --flat-field <output_dir>`` reads. Pooling many samples
    averages out the tissue, so the profile is less noisy than one estimated from one
    sample. Returns ``{name: path}``.
    """
    os.makedirs(output_dir, exist_ok=True)
    written = {}
    for token, name in parse_channels(channels):
        acc, n, used = None, 0, 0
        for data_dir in data_dirs:
            round_dir = Path(data_dir) / round_name
            if not round_dir.is_dir():
                log.info("Flat field %s: skip %s (no %s)", name, data_dir, round_name)
                continue
            used += 1
            for pos_dir in sorted_position_dirs(round_dir):
                path = find_channel_file(pos_dir, token)
                img = _mip(path)
                if acc is not None and img.shape != acc.shape:
                    raise ValueError(
                        f"Tile shape {img.shape} differs from {acc.shape}: {path}"
                    )
                acc = img if acc is None else acc + img
                n += 1
        if acc is None:
            log.warning("Flat field %s: no tiles found, nothing written", name)
            continue
        ff = scipy.ndimage.gaussian_filter(acc / n, sigma).astype(np.float32)
        ff /= ff.mean()
        out = os.path.join(output_dir, f"{name}.tif")
        skimage.io.imsave(out, ff, check_contrast=False)
        log.info(
            "Flat field %s: %d tiles from %d samples, corner/centre %.3f -> %s",
            name,
            n,
            used,
            _corner_to_centre(ff),
            out,
        )
        written[name] = out
    return written
