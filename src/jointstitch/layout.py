"""Raw-round file layout and pixel type conversion.

A raw round is a directory of position folders, one TIFF (2D image or z-stack) per channel:

    <round_dir>/Position001/<anything>_ch00.tif
    <round_dir>/Position001/<anything>_ch03.tif
    <round_dir>/Position002/...

A channel is selected by a token that occurs in its file name (e.g. ``ch03``).
"""

import logging
import re
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

POSITION_RE = re.compile(r"Position(\d+)", re.IGNORECASE)


def position_name(path):
    """``PositionXXX`` (three digits) for a path that contains a position number, else None."""
    match = POSITION_RE.search(str(path))
    if not match:
        return None
    return f"Position{int(match.group(1)):03d}"


def position_number(name):
    """Integer position number in a name such as ``Position012.tif``."""
    match = POSITION_RE.search(str(name))
    if not match:
        raise ValueError(f"No position number in {name!r}")
    return int(match.group(1))


def parse_channels(spec):
    """Parse ``"ch00=561-CA9,ch03=DAPI"`` (``:`` also works) into ``[(token, name), ...]``."""
    channels = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        sep = "=" if "=" in item else ":"
        if sep not in item:
            raise ValueError(
                f"Invalid channel spec '{item}'. Expected format like ch03=DAPI."
            )
        token, name = [x.strip() for x in item.split(sep, 1)]
        if not token or not name:
            raise ValueError(f"Invalid channel spec '{item}'.")
        channels.append((token, name))
    if not channels:
        raise ValueError("No channels configured.")
    return channels


def sorted_position_dirs(round_dir):
    """The ``PositionXXX`` sub-directories of a raw round, sorted by position number."""
    dirs = []
    for path in Path(round_dir).iterdir():
        if path.is_dir() and position_name(path):
            dirs.append(path)
    return sorted(dirs, key=lambda p: int(POSITION_RE.search(p.name).group(1)))


def find_channel_file(position_dir, token):
    """The TIFF in a position directory whose file name contains ``token`` (case-insensitive)."""
    token = token.lower()
    candidates = []
    for path in Path(position_dir).iterdir():
        if not path.is_file():
            continue
        if path.suffix.lower() not in {".tif", ".tiff"}:
            continue
        if token in path.name.lower():
            candidates.append(path)
    candidates = sorted(candidates, key=lambda p: p.name)
    if not candidates:
        raise FileNotFoundError(f"No *{token}*.tif found in {position_dir}")
    if len(candidates) > 1:
        log.warning(
            "Multiple files matched %s in %s; using %s",
            token,
            position_dir,
            candidates[0].name,
        )
    return candidates[0]


def raw_tile_files(round_dir, channel):
    """``{'PositionXXX.tif': path}`` of one channel of a raw round, read in place."""
    return {
        f"{position_name(d)}.tif": str(find_channel_file(d, channel))
        for d in sorted_position_dirs(round_dir)
    }


def convert_dtype(image, output_format):
    """Convert to ``uint8`` / ``uint16`` by full-range scaling, or keep (``preserve``)."""
    output_format = output_format.lower()
    if output_format == "preserve":
        return image
    if output_format == "uint8":
        if image.dtype == np.uint8:
            return image
        if np.issubdtype(image.dtype, np.integer):
            info = np.iinfo(image.dtype)
            return np.clip(image.astype(np.float32) / info.max * 255, 0, 255).astype(
                np.uint8
            )
        return (np.clip(image, 0, 1) * 255).astype(np.uint8)
    if output_format == "uint16":
        if image.dtype == np.uint16:
            return image
        if np.issubdtype(image.dtype, np.integer):
            info = np.iinfo(image.dtype)
            return np.clip(
                image.astype(np.float32) / info.max * 65535, 0, 65535
            ).astype(np.uint16)
        return (np.clip(image, 0, 1) * 65535).astype(np.uint16)
    raise ValueError(f"Unsupported output_format: {output_format}")


def output_dtype(input_dtype, output_format):
    """Pixel type that :func:`convert_dtype` returns for ``input_dtype``."""
    if output_format == "preserve":
        return input_dtype
    return np.dtype(output_format)
