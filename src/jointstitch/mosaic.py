"""Mosaics at precomputed tile positions, without registration (Auto_starFinder step 32).

:func:`render_mosaic` stitches one channel at the positions of a TileConfiguration (for
example ``TileConfiguration.joint_IF.txt``); :func:`render_joint_mosaics` renders the ref
DAPI and every IF channel of a joint stitch on one canvas.

With a tile transform (the IF->ref similarity that :func:`jointstitch.joint.joint_stitch`
recorded) every IF tile is resampled first. With a canvas config (the ref positions) the
IF mosaics get the ref DAPI mosaic's origin and size, so all channels and the reads share
one pixel grid (IF outside it is cropped). Optional flat-field correction divides every
tile by an illumination profile before rotation and transform. Blended overlap pixels are
rounded instead of truncated.
"""

import logging
import os

import numpy as np
import skimage.io

from .flatfield import load_or_estimate_flat_field
from .layout import raw_tile_files
from .output import write_mosaic
from .readers import TileReader
from .tileconfig import positions_yx, read_tile_config
from .transform import load_tile_transform

log = logging.getLogger(__name__)

# Channel names of each imaging mode; channel i is raw file token ch0i (ch00, ch01, ...).
CHANNEL_MODES = {
    "LeicaIF": "561-CA9,488-CD144,647-CD31,DAPI",
    "OlympusIF": "488-CD144,561-CA9,647-CD31,DAPI",
    "LeicaSeqE": "647-GCnt,561-GTrb,Padlayer,DAPI",
    "LeicaIFIndependent": "561-CA9,488-CD144,647-CD31",
    "OlympusIFIndependent": "488-CD144,561-CA9,647-CD31",
    "LeicaSeqEIndependent": "647-GCnt,561-GTrb",
}


class DirectAligner:
    """Minimal aligner interface required by ``ashlar.reg.Mosaic``: tiles at the reader's positions.

    ``canvas``: ``(y, x)`` tile positions that set the mosaic's origin and size (default:
    the reader's own).
    """

    def __init__(self, reader, canvas=None):
        self.reader = reader
        self.metadata = reader.metadata
        self.canvas = self.metadata.positions if canvas is None else canvas
        self.origin = self.canvas.min(axis=0)
        self.positions = self.metadata.positions - self.origin
        self.centers = self.positions + self.metadata.size / 2

    @property
    def mosaic_shape(self):
        upper = self.canvas - self.origin + self.metadata.size
        return tuple(np.ceil(upper.max(axis=0)).astype(int))


def render_mosaic(
    config_file,
    output_image_prefix,
    input_dir=None,
    raw_round_dir=None,
    raw_channel=None,
    channel_from=None,
    channel_to=None,
    make_3d=False,
    rotate90=False,
    pixel_size_um=1.0,
    slice_indices=(),
    output_format="preserve",
    tile_transform_json=None,
    canvas_config=None,
    flat_field="none",
    flat_field_sigma=64.0,
):
    """Stitch one channel at the positions of ``config_file``.

    Tiles come from ``input_dir`` (``<input_dir>/<file name in the config>``, optionally with
    ``channel_from`` -> ``channel_to`` replaced in the names) or straight from a raw round
    (``raw_round_dir`` + ``raw_channel``: ``PositionXXX/*<raw_channel>*.tif``). ``flat_field``:
    ``none``, ``auto`` (estimated from these tiles) or a profile file. Writes
    ``<output_image_prefix>_2d.ome.tif`` (maximum projection), ``_zNNN_2d.ome.tif`` per
    slice index, ``_3d.ome.tif`` with ``make_3d`` and ``_flatfield.tif`` when a flat field is
    used. Returns the path of the 2D mosaic.
    """
    if (input_dir is None) == (raw_round_dir is None):
        raise ValueError("Give either input_dir or raw_round_dir")
    out_dir = os.path.dirname(os.path.abspath(output_image_prefix))
    os.makedirs(out_dir, exist_ok=True)
    tile_transform = load_tile_transform(tile_transform_json)
    log.info(
        "Mosaic %s from %s; tile transform: %s",
        output_image_prefix,
        config_file,
        tile_transform_json if tile_transform else "none",
    )
    canvas = None
    if canvas_config:
        canvas = positions_yx(read_tile_config(canvas_config))
        log.info("Canvas: %s (%d tiles)", canvas_config, len(canvas))
    files = None
    if raw_round_dir:
        if not raw_channel:
            raise ValueError("raw_round_dir needs raw_channel")
        files = raw_tile_files(raw_round_dir, raw_channel)
        log.info("Raw input: %s (*%s*, %d positions)", raw_round_dir, raw_channel, len(files))
    source_dir = input_dir or raw_round_dir
    ff = load_or_estimate_flat_field(
        flat_field,
        config_file,
        input_dir=source_dir,
        files=files,
        sigma=flat_field_sigma,
        channel_from=channel_from,
        channel_to=channel_to,
    )
    if ff is not None:
        skimage.io.imsave(f"{output_image_prefix}_flatfield.tif", ff, check_contrast=False)

    def aligner(mode, slice_index=None):
        reader = TileReader(
            source_dir,
            config_file,
            mode=mode,
            rotate90=rotate90,
            pixel_size_um=pixel_size_um,
            slice_index=slice_index,
            files=files,
            output_format=output_format,
            tile_transform=tile_transform,
            flat_field=ff,
            channel_from=channel_from,
            channel_to=channel_to,
        )
        return DirectAligner(reader, canvas)

    path_2d = write_mosaic(aligner("mip"), f"{output_image_prefix}_2d.ome.tif", rounded=True)
    for slice_index in slice_indices:
        write_mosaic(
            aligner("slice", slice_index),
            f"{output_image_prefix}_z{slice_index:03d}_2d.ome.tif",
            rounded=True,
        )
    if make_3d:
        write_mosaic(aligner("stack"), f"{output_image_prefix}_3d.ome.tif", rounded=True)
    return path_2d


def _flat_field_for(spec, name):
    """Flat-field argument of one channel: ``none`` / ``auto`` as they are, a directory -> ``<dir>/<name>.tif``."""
    if spec is None or str(spec).lower() in ("", "none"):
        return "none"
    if str(spec).lower() == "auto":
        return "auto"
    return os.path.join(spec, f"{name}.tif")


def render_joint_mosaics(
    joint_dir,
    if_round_dir,
    ref_round_dir=None,
    channel_mode="LeicaIF",
    channels=None,
    input_config="TileConfiguration.joint_IF.txt",
    ref_input_config="TileConfiguration.joint_ref.txt",
    tile_transform_json="joint_ref-IF_summary.json",
    ref_channel="ch03",
    output_dir=None,
    output_prefix="stitched_joint",
    output_format="preserve",
    flat_field="none",
    flat_field_sigma=64.0,
    make_3d=False,
    rotate90=False,
    pixel_size_um=0.142,
    slice_indices=(),
):
    """Mosaics of a joint stitch: the ref DAPI and every IF channel on the ref canvas.

    ``joint_dir`` is the output directory of :func:`jointstitch.joint.joint_stitch`; relative
    config and json names are looked up in it. The ref DAPI (``<output_prefix>_refDAPI``) is drawn
    with ``ref_input_config`` from ``ref_round_dir``; set ``ref_input_config`` to None to
    skip it (the IF mosaics then use their own canvas). IF channel *i* of ``channel_mode``
    (or of an explicit ``channels`` list of names) is raw token ``ch0i`` of ``if_round_dir``.
    ``flat_field``: ``none``, ``auto`` or a directory with ``<channel name>.tif`` profiles
    (``refDAPI.tif`` for the ref DAPI), e.g. from :func:`jointstitch.flatfield.estimate_pooled_flat_fields`.
    Output goes to ``output_dir`` (default ``<joint_dir>/stitching_results``). Returns
    ``{name: 2D mosaic path}``.
    """
    if channels is None:
        if channel_mode not in CHANNEL_MODES:
            raise ValueError(f"Unknown channel mode {channel_mode!r}; known: {', '.join(CHANNEL_MODES)}")
        channels = CHANNEL_MODES[channel_mode].split(",")
    channels = [c.strip() for c in channels]
    output_dir = output_dir or os.path.join(joint_dir, "stitching_results")
    in_joint = lambda name: name if not name or os.path.isabs(name) else os.path.join(joint_dir, name)  # noqa: E731
    if flat_field and str(flat_field).lower() not in ("none", "auto"):
        needed = (["refDAPI"] if ref_input_config else []) + [c for c in channels if c]
        missing = [c for c in needed if not os.path.isfile(os.path.join(flat_field, f"{c}.tif"))]
        if missing:
            raise FileNotFoundError(f"Missing flat fields in {flat_field}: {', '.join(missing)}")
    common = dict(
        output_format=output_format,
        make_3d=make_3d,
        rotate90=rotate90,
        pixel_size_um=pixel_size_um,
        slice_indices=slice_indices,
        flat_field_sigma=flat_field_sigma,
    )
    written = {}
    if ref_input_config:
        if ref_round_dir is None:
            raise ValueError("ref_input_config needs ref_round_dir")
        written["refDAPI"] = render_mosaic(
            in_joint(ref_input_config),
            os.path.join(output_dir, f"{output_prefix}_refDAPI"),
            raw_round_dir=ref_round_dir,
            raw_channel=ref_channel,
            flat_field=_flat_field_for(flat_field, "refDAPI"),
            **common,
        )
    for i, name in enumerate(channels):
        if not name:
            continue
        written[name] = render_mosaic(
            in_joint(input_config),
            os.path.join(output_dir, f"{output_prefix}_{name}"),
            raw_round_dir=if_round_dir,
            raw_channel=f"ch{i:02d}",
            tile_transform_json=in_joint(tile_transform_json) if tile_transform_json else None,
            canvas_config=in_joint(ref_input_config) if ref_input_config else None,
            flat_field=_flat_field_for(flat_field, name),
            **common,
        )
    return written
