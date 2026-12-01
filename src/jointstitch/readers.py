"""ashlar reader over the tiles of a TileConfiguration."""

import logging
import os

import numpy as np
import skimage.io
from ashlar import reg

from .flatfield import apply_flat_field
from .layout import convert_dtype, output_dtype
from .tileconfig import positions_yx, read_tile_config

log = logging.getLogger(__name__)

MODES = ("mip", "stack", "slice")


class _Meta:
    pass


class TileReader(reg.PlateReader):
    """ashlar ``PlateReader`` for per-tile TIFF files at the positions of a TileConfiguration.

    Tiles are read from ``<directory>/<file name in the config>``, or from ``files[name]``
    when a mapping is given (e.g. the raw stacks of a round, see
    :func:`jointstitch.layout.raw_tile_files`). Positions and tile sizes are in pixels;
    ``pixel_size_um`` only converts ashlar's ``max_shift`` (microns) and goes into the
    OME metadata of the mosaics.

    ``mode``: ``mip`` (maximum projection of a z-stack), ``stack`` (z-plane *c* is
    channel *c*) or ``slice`` (the 1-based z-plane ``slice_index``). Every tile is
    processed as flat field (raw sensor orientation) -> 90 degree clockwise rotation
    (``rotate90``) -> ``tile_transform`` (a function of the image) -> ``output_format``.
    """

    def __init__(
        self,
        directory,
        config_file,
        mode="mip",
        rotate90=False,
        pixel_size_um=1.0,
        slice_index=None,
        files=None,
        output_format="preserve",
        tile_transform=None,
        flat_field=None,
        channel_from=None,
        channel_to=None,
    ):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
        self.path = directory
        self.files = files
        self.mode = mode
        self.rotate90 = rotate90
        self.pixel_size_um = pixel_size_um
        self.slice_index = slice_index
        self.output_format = output_format
        self.tile_transform = tile_transform
        self.flat_field = flat_field
        self.coords_data = read_tile_config(config_file, channel_from, channel_to)
        if not self.coords_data:
            raise ValueError(f"No tile coordinates in {config_file}")

        first_file = self.tile_path(self.coords_data[0]["filename"])
        img = skimage.io.imread(first_file)
        self.raw_ndim = img.ndim
        self.raw_shape = img.shape
        self.pixel_dtype = output_dtype(img.dtype, output_format)
        if self.raw_ndim == 3:
            self.z_depth = img.shape[0]
            self.tile_size_val = np.array(img.shape[-2:])  # (y, x)
        else:
            self.z_depth = 1
            self.tile_size_val = np.array(img.shape)
        if self.rotate90:
            self.tile_size_val = np.array([self.tile_size_val[1], self.tile_size_val[0]])
        if self.mode == "slice":
            if self.slice_index is None:
                raise ValueError("slice mode requires slice_index")
            if self.slice_index < 1 or self.slice_index > self.z_depth:
                raise ValueError(
                    f"slice_index {self.slice_index} out of range [1, {self.z_depth}]"
                )
        log.info(
            "%d tiles from %s (%s); first %s: shape %s, %s; tile (y, x) %s px",
            len(self.coords_data),
            config_file,
            mode if mode != "slice" else f"z-slice {slice_index}",
            os.path.basename(str(first_file)),
            img.shape,
            img.dtype,
            tuple(int(v) for v in self.tile_size_val),
        )

    def tile_path(self, fname):
        if self.files is not None:
            return self.files[fname]
        return os.path.join(self.path, fname)

    @property
    def metadata(self):
        m = _Meta()
        m.num_images = len(self.coords_data)
        m.num_channels = self.z_depth if self.mode == "stack" else 1
        m.pixel_size = self.pixel_size_um
        m.positions = positions_yx(self.coords_data)
        m.size = self.tile_size_val
        m.filename = [d["filename"] for d in self.coords_data]
        m.origin = m.positions.min(axis=0)
        m.pixel_dtype = self.pixel_dtype
        return m

    def _finalize(self, image):
        image = apply_flat_field(image, self.flat_field)
        if self.rotate90:
            image = np.rot90(image, k=3)  # clockwise
        if self.tile_transform is not None:
            image = self.tile_transform(image)
        return convert_dtype(image, self.output_format)

    def read(self, series, c):
        full_path = self.tile_path(self.coords_data[series]["filename"])
        img = skimage.io.imread(full_path)
        if self.mode == "mip":
            return self._finalize(np.max(img, axis=0) if img.ndim == 3 else img)
        if self.mode == "stack":
            if img.ndim == 3:
                return self._finalize(img[min(c, self.z_depth - 1), :, :])
            return self._finalize(img)
        # slice
        if img.ndim == 3:
            return self._finalize(img[self.slice_index - 1, :, :])
        if self.slice_index != 1:
            raise ValueError(f"2D input only supports slice_index=1: {full_path}")
        return self._finalize(img)
