"""Tile registration without a global error threshold: MST edge selection + robust global LSQ.

:class:`MSTEdgeAligner` replaces ashlar's ``EdgeAligner`` thresholding; :func:`stitch_round`
stitches one imaging round from a TileConfiguration (Auto_starFinder step 30).
"""

import logging
import os
import sys

import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse
import scipy.sparse.linalg
from ashlar.reg import EdgeAligner

from .output import write_mosaic
from .readers import TileReader
from .tileconfig import write_tile_config

log = logging.getLogger(__name__)


class MSTEdgeAligner(EdgeAligner):
    """EdgeAligner without a global max_error threshold.

    Every neighbor edge is registered, then Kruskal's minimum spanning tree over
    the alignment error picks the lowest-error edges until all tiles are
    connected. Edges whose shift exceeds max_shift, or disagrees with the robust
    shift distribution of same-direction edges, are suspected failures. A
    suspect is re-accepted if it closes its loops (robust LSQ over all edges
    within max_shift keeps it and it is not a bridge): real stage jumps are
    loop-consistent, failed registrations are not. Remaining suspects are only
    used as a last resort to connect a tile, with their shift replaced by the
    typical shift for that direction (i.e. trust the stage).

    With position_solver="lsq", the tree is only used to check connectivity;
    final positions come from a weighted least-squares fit over all
    shift-consistent edges (plus the tree's fallback edges), iteratively
    dropping the worst non-bridge edge while its residual > lsq_max_residual_px.

    tile_group: optional label per tile (e.g. the imaging round) for joint
    multi-round stitching; edges are grouped by label pair for the consistency check.
    """

    # MST: fallback edges sort after every measured edge.
    MST_FALLBACK_OFFSET = 1e6
    # LSQ: fallback edges only keep tiles connected, barely pull positions.
    LSQ_FALLBACK_WEIGHT = 1e-3

    def __init__(
        self,
        reader,
        outlier_sigma=5.0,
        outlier_floor_frac=0.005,
        position_solver="lsq",
        lsq_max_residual_px=3.0,
        tile_group=None,
        **kwargs,
    ):
        super().__init__(reader, max_error=np.inf, **kwargs)
        self.outlier_sigma = outlier_sigma
        self.outlier_floor_frac = outlier_floor_frac
        self.position_solver = position_solver
        self.lsq_max_residual_px = lsq_max_residual_px
        self.tile_group = None if tile_group is None else np.asarray(tile_group)

    def compute_threshold(self):
        if self.verbose:
            print("    MST mode: skipping global error threshold")

    def register_all(self):
        pos = self.metadata.positions
        n = self.neighbors_graph.size()
        rows = []
        for i, (t1, t2) in enumerate(self.neighbors_graph.edges, 1):
            if self.verbose:
                sys.stdout.write("\r    aligning edge %d/%d" % (i, n))
                sys.stdout.flush()
            a, b = sorted((t1, t2))
            shift, error = self.register_pair(a, b)
            delta = pos[b] - pos[a]
            axis = int(np.argmax(np.abs(delta)))
            direction = "V" if axis == 0 else "H"
            # Orient shifts so that tile2 is always "after" tile1 along the
            # main axis; systematic stage errors then share a sign.
            sign = 1.0 if delta[axis] >= 0 else -1.0
            group = direction
            if self.tile_group is not None:
                g1, g2 = self.tile_group[a], self.tile_group[b]
                if g1 == g2:
                    group = f"{g1}-{direction}"
                else:
                    # Cross-group edges mostly overlap fully; no orientation.
                    group, sign = f"{g1}|{g2}", 1.0
            rows.append(
                {
                    "tile1": a,
                    "tile2": b,
                    "direction": direction,
                    "group": group,
                    "sign": sign,
                    "nominal_delta_y_px": delta[0],
                    "nominal_delta_x_px": delta[1],
                    "nominal_overlap_y_px": self.metadata.size[0] - abs(delta[0]),
                    "nominal_overlap_x_px": self.metadata.size[1] - abs(delta[1]),
                    "shift_y_px": shift[0],
                    "shift_x_px": shift[1],
                    "raw_error": error,
                }
            )
        if self.verbose:
            print()
        self.classify_edges(pd.DataFrame(rows))

    def classify_edges(self, df):
        """Mark inlier edges and set the shift/weight each edge contributes."""
        if df.empty:
            self.edge_table = df
            return
        if "group" not in df:
            df["group"] = df["direction"]

        err = df["raw_error"].to_numpy()
        sign = df["sign"].to_numpy()[:, None]
        shifts = df[["shift_y_px", "shift_x_px"]].to_numpy()
        oriented = shifts * sign
        within_shift = np.isfinite(err) & np.all(
            np.abs(shifts) <= self.max_shift_pixels, axis=1
        )
        inlier = within_shift.copy()
        ref_oriented = np.zeros_like(oriented)
        floor = self.outlier_floor_frac * self.metadata.size

        for d in sorted(df["group"].unique()):
            in_dir = (df["group"] == d).to_numpy()
            m = in_dir & within_shift
            if not m.any():
                continue
            # Reference = lower-error half of this group's edges.
            best = m & (err <= np.median(err[m]))
            med = np.median(oriented[best], axis=0)
            ref_oriented[in_dir] = med
            if self.outlier_sigma > 0 and best.sum() >= 5:
                sigma = 1.4826 * np.median(np.abs(oriented[best] - med), axis=0)
                tol = np.maximum(self.outlier_sigma * sigma, floor)
                inlier[m] = np.all(np.abs(oriented[m] - med) <= tol, axis=1)
                if self.verbose:
                    print(
                        f"    [{d}] typical shift (y, x): ({med[0]:.1f}, {med[1]:.1f}) px, "
                        f"tolerance: ({tol[0]:.1f}, {tol[1]:.1f}) px"
                    )
        rescued = self._loop_consistent(df, shifts, err, within_shift) & ~inlier
        inlier |= rescued

        used = np.where(inlier[:, None], shifts, ref_oriented * sign)
        weight = np.where(
            inlier,
            err,
            self.MST_FALLBACK_OFFSET
            + np.where(np.isfinite(err), err, self.MST_FALLBACK_OFFSET),
        )

        df["within_max_shift"] = within_shift
        df["inlier"] = inlier
        df["rescued_by_loop"] = rescued
        df["used_shift_y_px"] = used[:, 0]
        df["used_shift_x_px"] = used[:, 1]
        df["mst_weight"] = weight
        self.edge_table = df
        self._cache = {
            (a, b): (used[i].copy(), weight[i])
            for i, (a, b) in enumerate(zip(df["tile1"], df["tile2"]))
        }

    def _loop_consistent(self, df, shifts, err, within_shift):
        """Edges kept by robust LSQ over all edges within max_shift, excluding bridges."""
        t1 = df["tile1"].to_numpy()
        t2 = df["tile2"].to_numpy()
        pos0 = self.metadata.positions
        target = pos0[t2] - pos0[t1] + shifts
        w = np.exp(-np.minimum(err, 50.0))
        _, _, active, _ = self._robust_lsq(
            t1, t2, target, w, within_shift, within_shift
        )
        bridges = self._bridges(t1[active], t2[active])
        not_bridge = np.array(
            [frozenset((a, b)) not in bridges for a, b in zip(t1, t2)]
        )
        return active & not_bridge

    def build_spanning_tree(self):
        g = nx.Graph()
        g.add_nodes_from(self.neighbors_graph)
        g.add_weighted_edges_from((a, b, w) for (a, b), (_, w) in self._cache.items())
        self.spanning_tree = nx.minimum_spanning_tree(g, algorithm="kruskal")

        df = self.edge_table
        if df.empty:
            return
        in_mst = np.array(
            [
                self.spanning_tree.has_edge(a, b)
                for a, b in zip(df["tile1"], df["tile2"])
            ]
        )
        df["in_mst"] = in_mst
        df["edge_source"] = np.where(
            ~in_mst, "unused", np.where(df["inlier"], "measured", "fallback")
        )

        if not self.verbose:
            return
        measured = df["edge_source"] == "measured"
        n_components = nx.number_connected_components(self.spanning_tree)
        print(f"[MST] Edges registered: {len(df)}")
        print(f"[MST] Within max_shift: {int(df['within_max_shift'].sum())}")
        print(
            f"[MST] Shift-consistent (inlier): {int(df['inlier'].sum())} "
            f"(incl. {int(df['rescued_by_loop'].sum())} rescued by loop consistency)"
        )
        print(
            f"[MST] Tree edges: {int(in_mst.sum())} = "
            f"{int(measured.sum())} measured + "
            f"{int((df['edge_source'] == 'fallback').sum())} fallback (stage-predicted shift)"
        )
        if measured.any():
            print(
                "[MST] Largest error used in tree (equivalent max_error): "
                f"{df.loc[measured, 'raw_error'].max():.3f}"
            )
        print(f"[MST] Connected components: {n_components} (1 = all tiles linked)")

    def calculate_positions(self):
        if self.position_solver != "lsq" or self.edge_table.empty:
            return super().calculate_positions()
        df = self.edge_table
        use = df["inlier"].to_numpy() | (df["edge_source"] == "fallback").to_numpy()
        pos, resid, active, removed = self.solve_lsq_positions(use)
        self.positions = pos
        self.shifts = pos - self.metadata.positions
        df["lsq_active"] = active
        df["lsq_removed"] = removed
        df["lsq_residual_px"] = resid
        if not self.verbose:
            return
        r = resid[active & df["inlier"].to_numpy()]
        print(
            f"[LSQ] Edges used: {int(active.sum())}, removed as inconsistent: "
            f"{int(removed.sum())} (max_residual={self.lsq_max_residual_px:g} px)"
        )
        if len(r):
            print(
                "[LSQ] Residual on used edges median/p90/max: "
                f"{np.median(r):.2f}/{np.percentile(r, 90):.2f}/{r.max():.2f} px"
            )

    def solve_lsq_positions(self, use):
        """Weighted LSQ over edges in boolean mask `use` (rows of edge_table)."""
        df = self.edge_table
        pos0 = self.metadata.positions
        t1 = df["tile1"].to_numpy()
        t2 = df["tile2"].to_numpy()
        inlier = df["inlier"].to_numpy()
        used = df[["used_shift_y_px", "used_shift_x_px"]].to_numpy()
        target = pos0[t2] - pos0[t1] + used
        # exp(-error) is the normalized cross-correlation of the edge.
        w = np.where(
            inlier,
            np.exp(-np.minimum(df["raw_error"].to_numpy(), 50.0)),
            self.LSQ_FALLBACK_WEIGHT,
        )
        return self._robust_lsq(t1, t2, target, w, use, inlier)

    def _robust_lsq(self, t1, t2, target, w, use, removable):
        """LSQ over `use`, dropping the worst `removable` non-bridge edge while
        its residual exceeds lsq_max_residual_px."""
        active = use.copy()
        removed = np.zeros(len(t1), dtype=bool)
        while True:
            pos = self._solve_lsq(t1[active], t2[active], target[active], w[active])
            resid = np.linalg.norm(pos[t2] - pos[t1] - target, axis=1)
            cand = np.flatnonzero(
                active & removable & (resid > self.lsq_max_residual_px)
            )
            if not len(cand):
                break
            bridges = self._bridges(t1[active], t2[active])
            cand = [i for i in cand if frozenset((t1[i], t2[i])) not in bridges]
            if not cand:
                break
            worst = max(cand, key=lambda i: resid[i])
            active[worst] = False
            removed[worst] = True
        return pos, resid, active, removed

    @staticmethod
    def _bridges(t1, t2):
        g = nx.Graph()
        g.add_edges_from(zip(t1, t2))
        return {frozenset(e) for e in nx.bridges(g)}

    def _solve_lsq(self, t1, t2, target, w):
        n = self.metadata.num_images
        g = nx.Graph()
        g.add_nodes_from(range(n))
        g.add_edges_from(zip(t1, t2))
        # One anchor per component (kept at its stage position) fixes the gauge.
        anchors = np.array([min(c) for c in nx.connected_components(g)])
        m, k = len(t1), len(anchors)
        sw = np.sqrt(w)
        mat = scipy.sparse.csr_matrix(
            (
                np.r_[sw, -sw, np.ones(k)],
                (
                    np.r_[np.arange(m), np.arange(m), m + np.arange(k)],
                    np.r_[t2, t1, anchors],
                ),
            ),
            shape=(m + k, n),
        )
        normal = (mat.T @ mat).tocsc()
        pos = np.empty((n, 2))
        for ax in range(2):
            b = np.r_[sw * target[:, ax], self.metadata.positions[anchors, ax]]
            pos[:, ax] = scipy.sparse.linalg.spsolve(normal, mat.T @ b)
        return pos


def write_mst_edge_diagnostics(aligner, path):
    """Edge table of an :class:`MSTEdgeAligner` run as CSV."""
    df = aligner.edge_table.drop(columns=["sign"], errors="ignore")
    if "lsq_active" in df:
        df["accepted"] = df["lsq_active"]
    elif "in_mst" in df:
        df["accepted"] = df["in_mst"]
    if "within_max_shift" in df:
        df["rejected_by_shift"] = ~df["within_max_shift"]
    df.to_csv(path, index=False)
    log.info("Edge alignment table: %s", path)


def write_edge_diagnostics(aligner, path):
    """Edge table of a plain ashlar ``EdgeAligner`` run as CSV."""
    edges = list(aligner.neighbors_graph.edges)
    raw_errors = getattr(aligner, "all_errors", np.repeat(np.nan, len(edges)))
    rows = []
    for i, edge in enumerate(edges):
        t1, t2 = edge
        key = tuple(sorted((t1, t2)))
        shift, filtered_error = aligner._cache.get(
            key, (np.array([np.nan, np.nan]), np.inf)
        )
        raw_error = raw_errors[i] if i < len(raw_errors) else np.nan
        nominal_delta = aligner.metadata.positions[t2] - aligner.metadata.positions[t1]
        nominal_overlap = aligner.metadata.size - np.abs(nominal_delta)
        max_error = getattr(aligner, "max_error", np.nan)
        rows.append(
            {
                "tile1": t1,
                "tile2": t2,
                "nominal_delta_y_px": nominal_delta[0],
                "nominal_delta_x_px": nominal_delta[1],
                "nominal_overlap_y_px": nominal_overlap[0],
                "nominal_overlap_x_px": nominal_overlap[1],
                "shift_y_px": shift[0],
                "shift_x_px": shift[1],
                "raw_error": raw_error,
                "max_error": max_error,
                "filtered_error": filtered_error,
                "accepted": np.isfinite(filtered_error),
                "rejected_by_shift": bool(
                    np.any(np.abs(shift) > aligner.max_shift_pixels)
                ),
                "rejected_by_error": bool(
                    np.isfinite(raw_error)
                    and np.isfinite(max_error)
                    and raw_error > max_error
                ),
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    if len(df):
        log.info(
            "Accepted edges: %d/%d; rejected by shift: %d, by error: %d",
            int(df["accepted"].sum()),
            len(df),
            int(df["rejected_by_shift"].sum()),
            int(df["rejected_by_error"].sum()),
        )
    log.info("Edge alignment table: %s", path)


def stitch_round(
    config_file,
    output_image_prefix,
    input_dir=None,
    files=None,
    registered_config_file=None,
    make_3d=False,
    rotate90=False,
    pixel_size_um=1.0,
    max_shift_px="auto",
    max_shift_frac=0.05,
    filter_sigma=3.0,
    stitch_alpha=0.01,
    max_error="mst",
    shift_outlier_sigma=5.0,
    position_solver="lsq",
    lsq_max_residual_px=3.0,
    slice_indices=(),
):
    """Register and stitch one round (Auto_starFinder step 30).

    Tiles are placed at the positions of ``config_file`` and registered with
    :class:`MSTEdgeAligner` (``max_error="mst"``) or ashlar's own threshold (``"auto"`` or a
    number). Writes, next to ``config_file``, ``<prefix name>_coordinates.csv``,
    ``<prefix name>_edge_alignment.csv`` and the registered TileConfiguration
    (``TileConfiguration.registered.txt`` unless ``registered_config_file`` is given), and
    the mosaics ``<output_image_prefix>_2d.ome.tif`` (maximum projection),
    ``_zNNN_2d.ome.tif`` for ``slice_indices`` and, with ``make_3d``, ``_3d.ome.tif``.
    Returns the registered positions (rows of ``(y, x)``).
    """
    os.makedirs(os.path.dirname(os.path.abspath(output_image_prefix)), exist_ok=True)
    diagnostics_dir = os.path.dirname(os.path.abspath(config_file))
    diagnostics_prefix = os.path.join(diagnostics_dir, os.path.basename(output_image_prefix))
    csv_path = f"{diagnostics_prefix}_coordinates.csv"
    edge_csv_path = f"{diagnostics_prefix}_edge_alignment.csv"

    def reader(mode, slice_index=None):
        return TileReader(
            input_dir,
            config_file,
            mode=mode,
            rotate90=rotate90,
            pixel_size_um=pixel_size_um,
            slice_index=slice_index,
            files=files,
        )

    reader_mip = reader("mip")
    auto_max_shift = str(max_shift_px).strip().lower() == "auto"
    if auto_max_shift:
        shift_px = max_shift_frac * reader_mip.tile_size_val.astype(float)
    else:
        shift_px = np.repeat(float(max_shift_px), 2)
    # Per-axis (y, x); ashlar compares |shift| element-wise, in microns.
    effective_max_shift = shift_px * pixel_size_um

    error_mode = str(max_error).strip().lower()
    use_mst = error_mode == "mst"
    explicit_max_error = None
    if not use_mst and error_mode not in {"", "auto", "none", "nan"}:
        explicit_max_error = float(max_error)

    common = dict(channel=0, max_shift=effective_max_shift, filter_sigma=filter_sigma, verbose=True)
    if use_mst:
        aligner = MSTEdgeAligner(
            reader_mip,
            outlier_sigma=shift_outlier_sigma,
            position_solver=position_solver,
            lsq_max_residual_px=lsq_max_residual_px,
            **common,
        )
        log.info(
            "max_shift (y, x) = (%.1f, %.1f) px; max_error: mst (shift_outlier_sigma %g, solver %s)",
            shift_px[0],
            shift_px[1],
            shift_outlier_sigma,
            position_solver,
        )
    else:
        aligner = EdgeAligner(reader_mip, alpha=stitch_alpha, max_error=explicit_max_error, **common)
        log.info(
            "max_shift (y, x) = (%.1f, %.1f) px; ashlar max_error %s (alpha %g)",
            shift_px[0],
            shift_px[1],
            explicit_max_error if explicit_max_error is not None else "auto",
            stitch_alpha,
        )

    def save_diagnostics():
        if use_mst:
            if hasattr(aligner, "edge_table"):
                write_mst_edge_diagnostics(aligner, edge_csv_path)
        elif hasattr(aligner, "_cache"):
            write_edge_diagnostics(aligner, edge_csv_path)

    try:
        aligner.run()
    except Exception:
        save_diagnostics()
        raise
    save_diagnostics()

    positions = aligner.positions
    filenames = reader_mip.metadata.filename
    raw_pos = reader_mip.metadata.positions
    pd.DataFrame(
        {
            "filename": filenames,
            "global_y": positions[:, 0],
            "global_x": positions[:, 1],
            "shift_y": positions[:, 0] - raw_pos[:, 0],
            "shift_x": positions[:, 1] - raw_pos[:, 1],
        }
    ).to_csv(csv_path, index=False)
    log.info("Coordinates: %s", csv_path)

    registered = registered_config_file or os.path.join(diagnostics_dir, "TileConfiguration.registered.txt")
    write_tile_config(registered, filenames, positions)
    log.info("Registered TileConfiguration: %s", registered)

    aligner.reader = reader("mip")
    write_mosaic(aligner, f"{output_image_prefix}_2d.ome.tif")
    for slice_index in slice_indices:
        aligner.reader = reader("slice", slice_index)
        write_mosaic(aligner, f"{output_image_prefix}_z{slice_index:03d}_2d.ome.tif")
    if make_3d:
        aligner.reader = reader("stack")
        write_mosaic(aligner, f"{output_image_prefix}_3d.ome.tif")
    return positions
