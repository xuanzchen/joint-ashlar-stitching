"""Joint stitching of the reference round and the IF round in one frame (Auto_starFinder step 31).

All ref and IF FOVs are treated as tiles of a single mosaic. After a coarse
global offset puts every IF FOV on top of the ref FOVs it images, the neighbor
graph contains ref-ref, IF-IF and cross-round (ref-IF) edges, and
:class:`~jointstitch.mst.MSTEdgeAligner` (edge registration, consistency
check, loop rescue, global LSQ) solves all positions at once. The two output
TileConfigurations share one coordinate frame, so ref and IF coordinates
correspond exactly: the IF->ref offset of FOV k is pos_IF[k] - pos_ref[k]
(written per FOV to ``<prefix>_if_fov_shifts.csv``).

Inputs are the raw rounds (``<round>/PositionXXX/*<channel>*.tif``, read in
place) and the MAF stage positions. Positions imaged in both rounds are used;
their nominal TileConfiguration (+ tile_summary.csv) is written from the MAF
(:mod:`jointstitch.maf`). The coarse offset comes from low-resolution mosaics
at nominal positions; it is only used to find cross-round neighbors.

The IF round's global rotation/scale relative to the ref round is fitted from
the cross-round edges of a first pass, against single-round positions solved
from that pass's own ref-ref and IF-IF edges. If the rotation exceeds
``rotation_threshold_mdeg``, IF FOVs are resampled about their centres by that
similarity transform and the joint solve is repeated until the estimate is
stable. Translation-only tile placement cannot represent a rotation: a small one
is spread over every seam, a large one (e.g. a remounted slide, >1 deg) makes
cross-round matching fail altogether.
"""

import json
import logging
import os

import numpy as np
import pandas as pd
import scipy.ndimage
import skimage.registration
from ashlar import reg

from .layout import raw_tile_files
from .maf import write_nominal_config
from .mst import MSTEdgeAligner, write_mst_edge_diagnostics
from .readers import TileReader
from .tileconfig import tileconfig_name, write_tile_config
from .transform import resample_tile, tile_transform_matrix

log = logging.getLogger(__name__)

COARSE_SCALE = 16


class _Meta:
    pass


class JointReader(reg.PlateReader):
    """Ref tiles 0..N-1 followed by IF tiles N..2N-1 (IF placed at nominal + offset).

    IF tiles are optionally resampled by the similarity `if_transform` (complex
    a, z -> a*z about the tile centre). Raw tiles are cached across passes.
    """

    def __init__(self, ref_reader, if_reader, if_offset, if_transform=None, cache=None):
        self.ref, self.moving = ref_reader, if_reader
        self.if_transform = if_transform
        self._raw = {} if cache is None else cache
        self.n = ref_reader.metadata.num_images
        if if_reader.metadata.num_images != self.n:
            raise ValueError("ref and IF configs must list the same FOVs")

        m = _Meta()
        rm, im = ref_reader.metadata, if_reader.metadata
        m.num_images = 2 * self.n
        m.num_channels = 1
        m.pixel_size = rm.pixel_size
        m.positions = np.vstack([rm.positions, im.positions + if_offset])
        m.size = rm.size
        m.filename = [f"ref/{f}" for f in rm.filename] + [f"IF/{f}" for f in im.filename]
        m.origin = m.positions.min(axis=0)
        m.pixel_dtype = rm.pixel_dtype
        self._meta = m

    @property
    def metadata(self):
        return self._meta

    def read(self, series, c):
        if series not in self._raw:
            src = (
                self.ref.read(series, c)
                if series < self.n
                else self.moving.read(series - self.n, c)
            )
            self._raw[series] = src
        img = self._raw[series]
        if series >= self.n and self.if_transform is not None:
            img = resample_tile(img, self.if_transform)
        return img


def coarse_nominal_offset(reader, positions, scale=COARSE_SCALE):
    """Translation D (full-res px, y/x) of the IF round relative to the ref round.

    Both rounds are laid out at the same nominal positions in low-resolution
    mosaics; ref_mosaic(u + D) ~ if_mosaic(u).
    """
    n = reader.n
    size = (np.array(reader.metadata.size) // scale).astype(int)
    pos = np.round((positions - positions.min(axis=0)) / scale).astype(int)
    shape = pos.max(axis=0) + size
    mosaics = []
    for first in (0, n):
        m = np.zeros(shape, np.float32)
        for k in range(n):
            img = reader.read(first + k, 0).astype(np.float32)
            small = (
                img[: size[0] * scale, : size[1] * scale]
                .reshape(size[0], scale, size[1], scale)
                .mean(axis=(1, 3))
            )
            y, x = pos[k]
            m[y : y + size[0], x : x + size[1]] = small
        mosaics.append(scipy.ndimage.gaussian_filter(m, 1.5))
    pad = 2 * shape  # pad so the FFT does not wrap
    pa, pb = np.zeros(pad, np.float32), np.zeros(pad, np.float32)
    pa[: shape[0], : shape[1]], pb[: shape[0], : shape[1]] = mosaics
    shift, _, _ = skimage.registration.phase_cross_correlation(pa, pb, normalization=None)
    shift = np.where(shift > pad / 2, shift - pad, shift)
    return shift * scale


def single_round_positions(aligner, n):
    """Ref and IF positions solved separately from the within-round edges of a pass."""
    e = aligner.edge_table
    use = (e.inlier | (e.edge_source == "fallback")).to_numpy() & (
        e.group != "ref|IF"
    ).to_numpy()
    pos, _, _, _ = aligner.solve_lsq_positions(use)
    return pos[:n], pos[n:]


def fit_if_similarity(edge_table, n, p_ref, q_if):
    """Fit IF->ref similarity a, b (z_ref = a*z_if + b) from inlier cross-round edges.

    Each cross edge (ref k, IF j) observes IF tile j in the ref frame at
    p_ref[k] + measured relative position. p_ref / q_if must be single-round
    positions of unrotated FOVs: joint positions are already pulled toward each
    other and would underestimate the rotation.
    """
    e = edge_table
    x = e[(e.group == "ref|IF") & e.inlier]
    if len(x) < 3:
        raise ValueError(
            f"{len(x)} inlier ref|IF edges: the IF FOVs did not match the ref round "
            "(check the IF round, the channel and the coarse offset)"
        )
    obs = (
        p_ref[x.tile1.to_numpy()]
        + x[["nominal_delta_y_px", "nominal_delta_x_px"]].to_numpy()
        + x[["shift_y_px", "shift_x_px"]].to_numpy()
    )
    q = q_if[x.tile2.to_numpy() - n]
    zq, zo = q[:, 1] + 1j * q[:, 0], obs[:, 1] + 1j * obs[:, 0]
    keep = np.ones(len(zq), dtype=bool)
    for _ in range(3):
        A = np.c_[zq[keep], np.ones(keep.sum())]
        (a, b), *_ = np.linalg.lstsq(A, zo[keep], rcond=None)
        r = np.abs(a * zq + b - zo)
        mad = 1.4826 * np.median(np.abs(r[keep] - np.median(r[keep])))
        keep = r <= np.median(r[keep]) + 4 * max(mad, 0.1)
    return a, dict(
        rotation_mdeg=float(np.degrees(np.angle(a)) * 1000),
        scale_ppm=float((abs(a) - 1) * 1e6),
        edges_used=int(keep.sum()),
        residual_median_px=float(np.median(r[keep])),
    )


def _log_similarity(rotation):
    log.info(
        "IF->ref similarity: rotation %+.1f mdeg, scale %+.0f ppm (%d cross edges, fit residual median %.2f px)",
        rotation["rotation_mdeg"],
        rotation["scale_ppm"],
        rotation["edges_used"],
        rotation["residual_median_px"],
    )


def joint_stitch(
    ref_round_dir,
    if_round_dir,
    maf_file,
    output_dir,
    ref_channel="ch03",
    if_channel="ch03",
    position_offset=0,
    project_name="",
    pixel_size_um=0.142,
    image_xy=2048,
    overlap_ratio=0.1,
    invert_y=False,
    config_name="TileConfiguration.initial.txt",
    prefix="joint_ref-IF",
    ref_config_name="TileConfiguration.joint_ref.txt",
    if_config_name="TileConfiguration.joint_IF.txt",
    max_shift_frac=0.05,
    filter_sigma=3.0,
    shift_outlier_sigma=5.0,
    lsq_max_residual_px=3.0,
    rotate90=False,
    rotation_threshold_mdeg=10.0,
    plot_layout=False,
):
    """Stitch the ref round and the IF round in one solve; returns the summary dict.

    Writes into ``output_dir``: the nominal configs (``TileConfiguration.txt``,
    ``<config_name>``, ``tile_summary.csv``), ``<ref_config_name>`` and
    ``<if_config_name>`` in one frame, and ``<prefix>_coordinates.csv``,
    ``_edge_alignment.csv`` (``_pass1_edge_alignment.csv`` if the rotation was
    corrected), ``_if_fov_shifts.csv`` and ``_summary.json``.
    """
    os.makedirs(output_dir, exist_ok=True)
    out = os.path.join(output_dir, prefix)

    ref_files = raw_tile_files(ref_round_dir, ref_channel)
    if_files = raw_tile_files(if_round_dir, if_channel)
    names = sorted(set(ref_files) & set(if_files))
    if not names:
        raise ValueError("The ref and IF rounds share no positions")
    for rnd, a, b in (("ref", ref_files, if_files), ("IF", if_files, ref_files)):
        only = sorted(set(a) - set(b))
        if only:
            log.warning(
                "%d positions only in the %s round, not stitched: %s",
                len(only),
                rnd,
                " ".join(os.path.splitext(f)[0] for f in only),
            )
    config_file = write_nominal_config(
        output_dir,
        names,
        maf_file,
        position_offset=position_offset,
        pixel_size_um=pixel_size_um,
        image_xy=image_xy,
        overlap_ratio=overlap_ratio,
        invert_y=invert_y,
        config_name=config_name,
        project_name=project_name,
        plot_layout=plot_layout,
    )

    ref_reader = TileReader(ref_round_dir, config_file, mode="mip", rotate90=rotate90, files=ref_files)
    if_reader = TileReader(if_round_dir, config_file, mode="mip", rotate90=rotate90, files=if_files)
    n = ref_reader.metadata.num_images
    cache = {}

    D = coarse_nominal_offset(
        JointReader(ref_reader, if_reader, 0, cache=cache),
        ref_reader.metadata.positions,
    )
    log.info("Coarse IF offset vs ref (y, x) = (%.1f, %.1f) px (1/%d nominal mosaics)", D[0], D[1], COARSE_SCALE)

    max_shift_px = max_shift_frac * ref_reader.tile_size_val.astype(float)

    def solve(if_transform):
        reader = JointReader(ref_reader, if_reader, D, if_transform=if_transform, cache=cache)
        aligner = MSTEdgeAligner(
            reader,
            outlier_sigma=shift_outlier_sigma,
            position_solver="lsq",
            lsq_max_residual_px=lsq_max_residual_px,
            tile_group=["ref"] * n + ["IF"] * n,
            channel=0,
            max_shift=max_shift_px * reader.metadata.pixel_size,
            filter_sigma=filter_sigma,
            do_make_thumbnail=False,
            verbose=True,
        )
        aligner.run()
        return aligner

    aligner = solve(None)
    # Single-round positions of the unrotated FOVs, reused for every later fit.
    P, Q = single_round_positions(aligner, n)
    if_transform = None
    a_new, rotation = fit_if_similarity(aligner.edge_table, n, P, Q)
    _log_similarity(rotation)
    if abs(rotation["rotation_mdeg"]) > rotation_threshold_mdeg:
        write_mst_edge_diagnostics(aligner, f"{out}_pass1_edge_alignment.csv")
        # Cross matches improve once IF FOVs are rotated, which sharpens the
        # estimate; iterate until the fitted rotation stops changing.
        for _ in range(3):
            if_transform = a_new
            log.info("Re-solving with resampled IF FOVs")
            aligner = solve(if_transform)
            a_new, rotation = fit_if_similarity(aligner.edge_table, n, P, Q)
            _log_similarity(rotation)
            if abs(np.angle(a_new / if_transform)) < np.radians(1e-3):
                break
    else:
        log.info("Rotation below %g mdeg: IF FOVs used as they are", rotation_threshold_mdeg)
    write_mst_edge_diagnostics(aligner, f"{out}_edge_alignment.csv")

    pos = aligner.positions
    names = ref_reader.metadata.filename
    pd.DataFrame(
        {
            "round": ["ref"] * n + ["IF"] * n,
            "filename": list(names) * 2,
            "global_y": pos[:, 0],
            "global_x": pos[:, 1],
        }
    ).to_csv(f"{out}_coordinates.csv", index=False)
    cfg_ref = os.path.join(output_dir, ref_config_name)
    cfg_if = os.path.join(output_dir, if_config_name)
    write_tile_config(cfg_ref, names, pos[:n])
    write_tile_config(cfg_if, names, pos[n:])

    # Per-FOV IF->ref registration in the shared frame (replaces per-tile IF registration).
    shift = pos[n:] - pos[:n]
    pd.DataFrame(
        {
            "position": [os.path.splitext(tileconfig_name(f))[0] for f in names],
            "ref_y": pos[:n, 0],
            "ref_x": pos[:n, 1],
            "if_y": pos[n:, 0],
            "if_x": pos[n:, 1],
            "shift_y": shift[:, 0],
            "shift_x": shift[:, 1],
            "if_rotation_mdeg": rotation["rotation_mdeg"],
            "if_tile_transform_applied": if_transform is not None,
        }
    ).to_csv(f"{out}_if_fov_shifts.csv", index=False)

    # Direct stitching re-origins each config to its own minimum; record how the
    # two resulting canvases map onto each other.
    e = aligner.edge_table
    groups = {}
    for g, sub in e.groupby("group"):
        r = sub.loc[sub.lsq_active & sub.inlier, "lsq_residual_px"]
        groups[g] = dict(
            edges=int(len(sub)),
            inlier=int(sub.inlier.sum()),
            rescued=int(sub.rescued_by_loop.sum()),
            lsq_removed=int(sub.lsq_removed.sum()),
            residual_median=float(r.median()) if len(r) else None,
            residual_p90=float(r.quantile(0.9)) if len(r) else None,
            residual_max=float(r.max()) if len(r) else None,
        )
    origin_ref, origin_if = pos[:n].min(axis=0), pos[n:].min(axis=0)
    summary = dict(
        coarse_if_offset_yx=D.tolist(),
        edge_groups=groups,
        canvas_origin_ref_yx=origin_ref.tolist(),
        canvas_origin_if_yx=origin_if.tolist(),
        if_canvas_to_ref_canvas_yx=(origin_if - origin_ref).tolist(),
        estimated_if_to_ref_similarity=rotation,
        if_tile_transform=(
            None
            if if_transform is None
            else dict(
                complex_a=[float(if_transform.real), float(if_transform.imag)],
                matrix_yx=tile_transform_matrix(if_transform)[0].tolist(),
                note="each IF FOV is resampled about its centre by z -> a*z (z = x + i*y) before placement; "
                "direct stitching of IF channels must apply the same transform (--tile-transform-json)",
            )
        ),
        note="ref_canvas_px = if_canvas_px + if_canvas_to_ref_canvas_yx (canvases from direct stitching each config)",
        tile_config_ref=cfg_ref,
        tile_config_if=cfg_if,
        if_fov_shifts=f"{out}_if_fov_shifts.csv",
    )
    with open(f"{out}_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    for g, v in groups.items():
        res = "/".join(
            "n/a" if v[k] is None else f"{v[k]:.2f}"
            for k in ("residual_median", "residual_p90", "residual_max")
        )
        log.info(
            "%-7s edges=%4d inlier=%4d rescued=%3d residual median/p90/max = %s px",
            g,
            v["edges"],
            v["inlier"],
            v["rescued"],
            res,
        )
    d = summary["if_canvas_to_ref_canvas_yx"]
    log.info("ref_canvas = IF_canvas + (%.2f, %.2f) px", d[0], d[1])
    log.info("Wrote %s, %s, %s_if_fov_shifts.csv, %s_summary.json", cfg_ref, cfg_if, out, out)
    return summary
