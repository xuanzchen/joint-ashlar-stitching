"""Fiji / ImageJ TileConfiguration files.

Each tile is one line ``<file name>; ; (x, y, z)`` with the position of its top-left corner
in pixels. Internally positions are numpy rows of ``(y, x)``, as in ashlar.
"""

import logging
import os

import numpy as np

log = logging.getLogger(__name__)

HEADER = (
    "# Define the number of dimensions we are working on\n"
    "dim = 3\n"
    "\n"
    "# Define the image coordinates\n"
)


def tileconfig_name(fname):
    """File name part of a tile path (``/`` or ``\\`` separated)."""
    return os.path.basename(fname.replace("\\", "/"))


def replace_channel_path(fname, channel_from, channel_to):
    """Point a tile path at another channel.

    ``channel_from`` is matched against the folder names of the path first (e.g.
    ``DAPI/Position001.tif`` -> ``488-CD144/Position001.tif``), then as a token in the
    file name (e.g. ``..._ch03.tif`` -> ``..._ch01.tif``).
    """
    if not channel_from or not channel_to:
        return fname

    from_name = channel_from.strip().lower()
    to_name = channel_to.strip()
    parts = fname.replace("\\", "/").split("/")
    for idx, part in enumerate(parts):
        if part.lower() == from_name:
            parts[idx] = to_name
            return "/".join(parts)

    filename = parts[-1]
    token_idx = filename.lower().find(from_name)
    if token_idx >= 0:
        parts[-1] = (
            filename[:token_idx] + to_name + filename[token_idx + len(from_name) :]
        )
        return "/".join(parts)

    raise ValueError(
        f"Could not replace channel token '{channel_from}' in '{fname}'. "
        "Use a channel folder name such as DAPI/488-CD144, or a "
        "file name token such as ch03."
    )


def read_tile_config(config_file, channel_from=None, channel_to=None):
    """Tiles of a TileConfiguration in file order: ``[{'filename', 'x', 'y'}, ...]``."""
    data = []
    with open(config_file, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("dim"):
                continue
            if "(" not in line or ")" not in line:
                continue

            parts = line.split(";")
            fname = parts[0].strip()
            if channel_from and channel_to:
                fname = replace_channel_path(fname, channel_from, channel_to)
            coords_str = parts[-1].strip().replace("(", "").replace(")", "")
            try:
                vals = list(map(float, coords_str.split(",")))
                data.append({"filename": fname, "x": vals[0], "y": vals[1]})
            except Exception as e:  # malformed coordinates: skip the line
                log.warning("Skipping invalid line: %s -> %s", line, e)
    return data


def positions_yx(tiles):
    """``(n, 2)`` array of ``(y, x)`` positions of :func:`read_tile_config` entries."""
    return np.array([[d["y"], d["x"]] for d in tiles])


def write_tile_config(path, filenames, positions):
    """Write tiles at ``positions`` (rows of ``(y, x)``, pixels); file names are reduced to their base name."""
    with open(path, "w") as f:
        f.write(HEADER)
        for fname, (y, x) in zip(filenames, positions):
            f.write(f"{tileconfig_name(fname)}; ; ({x:.2f}, {y:.2f}, 0.0)\n")
