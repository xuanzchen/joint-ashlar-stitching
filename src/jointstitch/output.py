"""Writing ashlar mosaics as pyramidal OME-TIFF."""

import contextlib
import logging

import numpy as np
from ashlar import utils
from ashlar.reg import Mosaic, PyramidWriter

log = logging.getLogger(__name__)


@contextlib.contextmanager
def rounded_blending():
    """Round ashlar's linear blend in integer mosaics.

    ashlar writes the float blend of overlapping tiles back into the integer mosaic,
    which truncates every blended (overlap) pixel by 0.5 count on average: a few percent
    darker seams in dim uint8 channels. Inside this context the blend is rounded instead.
    ``Mosaic.assemble_channel`` looks ``utils.pastefunc_blend`` up at call time.
    """
    original = utils.pastefunc_blend

    def blend_rounded(target, img):
        out = original(target, img)
        return np.rint(out) if np.issubdtype(target.dtype, np.integer) else out

    utils.pastefunc_blend = blend_rounded
    try:
        yield
    finally:
        utils.pastefunc_blend = original


def write_mosaic(aligner, path, rounded=False):
    """Assemble the tiles of ``aligner.reader`` at ``aligner.positions`` into a pyramidal OME-TIFF."""
    log.info("Writing %s", path)
    mosaic = Mosaic(aligner=aligner, shape=aligner.mosaic_shape, verbose=True)
    writer = PyramidWriter(mosaics=[mosaic], path=path, scale=2, tile_size=1024, verbose=True)
    if rounded:
        with rounded_blending():
            writer.run()
    else:
        writer.run()
    return path
