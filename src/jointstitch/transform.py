"""Similarity transform of a tile about its centre.

A similarity in the image plane is a complex number ``a`` acting on ``z = x + i*y`` as
``z -> a*z``: ``arg(a)`` is the rotation and ``|a|`` the scale.
"""

import json

import numpy as np
import scipy.ndimage


def tile_transform_matrix(a):
    """``(y, x)`` matrix of the similarity ``z -> a*z`` (z = x + i*y) and its inverse."""
    fwd = np.array([[a.real, a.imag], [-a.imag, a.real]])  # rows: y', x' from (y, x)
    return fwd, np.linalg.inv(fwd)


def resample_tile(img, a):
    """Resample a tile so that its content is mapped by ``z -> a*z`` about the tile centre.

    Pixels with no source data are set to 0: ashlar's mosaic blending keeps the
    existing mosaic wherever a tile is 0, which is how it supports rotated tiles.
    """
    _, inv = tile_transform_matrix(a)
    centre = (np.array(img.shape) - 1) / 2.0
    out = scipy.ndimage.affine_transform(
        img.astype(np.float32),
        inv,
        offset=centre - inv @ centre,
        order=1,
        mode="constant",
        cval=0.0,
    )
    return out.astype(img.dtype)


def load_tile_transform(summary_json):
    """Tile resampling function recorded in a joint-stitching summary json, or None.

    :func:`jointstitch.joint.joint_stitch` stores the IF->ref similarity it applied to the
    IF tiles as ``if_tile_transform``; mosaics of IF channels must apply the same.
    """
    if not summary_json:
        return None
    with open(summary_json) as f:
        tf = json.load(f).get("if_tile_transform")
    if tf is None:
        return None
    a = complex(*tf["complex_a"])
    return lambda img: resample_tile(img, a)
