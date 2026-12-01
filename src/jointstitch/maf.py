"""Nominal tile positions from a Leica LAS X MAF (stage position list).

A MAF lists the stage points of an acquisition in order; one MAF can hold several samples
one after another. Position *k* of a sample is the ``(position_offset + k)``-th stage point
(1-based). Pixel positions are the stage positions in microns divided by the pixel size,
relative to the smallest stage x / y of the sample's points. This reproduces step 12 of
Auto_starFinder (``p12_leica2Stitching_configuration.py``) with the position matching
that step 31 used.
"""

import logging
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

from .layout import position_number
from .tileconfig import HEADER

log = logging.getLogger(__name__)

_X_KEYS = ("posx", "positionx", "stagex", "xpos")
_Y_KEYS = ("posy", "positiony", "stagey", "ypos")


def parse_maf(maf_path):
    """Stage points of a MAF in file order: ``[{'name', 'phys_x', 'phys_y'}, ...]`` in microns."""
    positions = []
    root = ET.parse(str(maf_path)).getroot()

    for elem in root.iter():
        tag = elem.tag.split("}")[-1] if "}" in elem.tag else elem.tag
        if tag == "XYZStagePointDefinition":
            sx = elem.attrib.get("StageXPos")
            sy = elem.attrib.get("StageYPos")
            if sx is not None and sy is not None:
                name = elem.attrib.get(
                    "PositionIdentifier",
                    elem.attrib.get("Name", f"Pos_{len(positions)}"),
                )
                positions.append(
                    {
                        "name": name,
                        "phys_x": float(sx) * 1e6,  # m -> um
                        "phys_y": float(sy) * 1e6,  # m -> um
                    }
                )
    if positions:
        log.info("MAF %s: %d stage points (LAS X)", maf_path, len(positions))
        return positions

    # Other MAF flavours: any element with x / y position attributes (values as stored).
    for elem in root.iter():
        attrs = elem.attrib
        phys_x = phys_y = None
        for key, val in attrs.items():
            key_lower = key.lower()
            if any(kw in key_lower for kw in _X_KEYS):
                try:
                    phys_x = float(val)
                except ValueError:
                    pass
            if any(kw in key_lower for kw in _Y_KEYS):
                try:
                    phys_y = float(val)
                except ValueError:
                    pass
        if phys_x is not None and phys_y is not None:
            name = attrs.get("Name", attrs.get("name", f"Pos_{len(positions)}"))
            positions.append({"name": name, "phys_x": phys_x, "phys_y": phys_y})
    log.info("MAF %s: %d stage points (attribute search)", maf_path, len(positions))
    return positions


def nominal_tiles(points, last_position, position_offset=0, pixel_size_um=0.142, invert_y=False):
    """Nominal pixel positions of Position001..Position<last_position>.

    Returns a DataFrame with ``relative_path`` (``PositionXXX.tif``), ``real_id``, the stage
    position ``phys_x`` / ``phys_y`` (um) and ``pos_x_px`` / ``pos_y_px``. If the MAF has fewer
    points than needed, only the positions it covers are returned. ``invert_y`` flips the y
    axis (stage y growing upwards).
    """
    if position_offset > 0:
        points = points[position_offset:]
    n_tiles = min(last_position, len(points))
    rows = [
        {
            "relative_path": f"Position{k:03d}.tif",
            "real_id": k,
            "phys_x": points[k - 1]["phys_x"],
            "phys_y": points[k - 1]["phys_y"],
        }
        for k in range(1, n_tiles + 1)
    ]
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    min_x = df["phys_x"].min()
    min_y = df["phys_y"].min()
    max_y = df["phys_y"].max()
    df["pos_x_px"] = (df["phys_x"] - min_x) / pixel_size_um
    if invert_y:
        df["pos_y_px"] = (max_y - df["phys_y"]) / pixel_size_um
    else:
        df["pos_y_px"] = (df["phys_y"] - min_y) / pixel_size_um
    return df


def tile_summary(df, tile_size_px):
    """Per-tile table written as ``tile_summary.csv`` (positions, centres and sizes in pixels)."""
    df = df.copy()
    df["center_x"] = df["pos_x_px"] + tile_size_px / 2
    df["center_y"] = df["pos_y_px"] + tile_size_px / 2
    df["center_x_px"] = df["pos_x_px"] + tile_size_px / 2
    df["center_y_px"] = df["pos_y_px"] + tile_size_px / 2
    df["width_px"] = tile_size_px
    df["height_px"] = tile_size_px
    return df.sort_values("real_id")


def write_nominal_config(
    output_dir,
    names,
    maf_file,
    position_offset=0,
    pixel_size_um=0.142,
    image_xy=2048,
    overlap_ratio=0.1,
    invert_y=False,
    config_name="TileConfiguration.initial.txt",
    project_name="",
    plot_layout=False,
):
    """Write the nominal TileConfiguration of the positions ``names`` (``PositionXXX.tif``).

    Writes ``TileConfiguration.txt`` and ``<config_name>`` (same content) and
    ``tile_summary.csv`` into ``output_dir``; with ``plot_layout`` also two PNG plots of
    the layout (needs matplotlib). Returns the path of ``<config_name>``.
    """
    keep = set(names)
    last = max(position_number(n) for n in names)
    os.makedirs(output_dir, exist_ok=True)
    points = parse_maf(maf_file)
    if not points:
        raise ValueError(f"No stage positions found in {maf_file}")
    df = nominal_tiles(points, last, position_offset, pixel_size_um, invert_y)
    if not df.empty and plot_layout:
        plot_tile_positions(
            df,
            image_xy,
            image_xy * (1 - overlap_ratio),
            Path(output_dir),
            project_name,
        )
    found = df[df["relative_path"].isin(keep)] if not df.empty else df
    if len(found) != len(keep):
        raise ValueError(
            f"MAF gives {len(found)} of {len(keep)} positions "
            f"(MAF too short for position offset {position_offset}?)"
        )
    lines = [
        f"{row['relative_path']}; ; ({row['pos_x_px']:.2f}, {row['pos_y_px']:.2f}, 0.0)\n"
        for _, row in found.iterrows()
    ]
    config_path = os.path.join(output_dir, config_name)
    for path in (os.path.join(output_dir, "TileConfiguration.txt"), config_path):
        with open(path, "w") as f:
            f.write(HEADER)
            f.writelines(lines)
    summary = tile_summary(df, image_xy)
    summary[summary["relative_path"].isin(keep)].to_csv(
        os.path.join(output_dir, "tile_summary.csv"), index=False
    )
    log.info(
        "Nominal config: %d of %d MAF positions -> %s", len(keep), last, config_path
    )
    return config_path


def plot_tile_positions(df, tile_size_px, non_overlap_len, output_dir, project_name, show_labels=True):
    """Two PNG plots of the nominal layout, to check the stage positions by eye
    (misplaced tiles, wrong snake direction ...)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    df = df.copy()
    df["center_x"] = df["pos_x_px"] + tile_size_px / 2
    df["center_y"] = df["pos_y_px"] + tile_size_px / 2

    min_x, max_x = df["pos_x_px"].min(), df["pos_x_px"].max()
    min_y, max_y = df["pos_y_px"].min(), df["pos_y_px"].max()
    x_range = max_x - min_x + tile_size_px
    y_range = max_y - min_y + tile_size_px
    padding = tile_size_px * 0.1

    # Figure 1: tile layout
    fig1, ax1 = plt.subplots(figsize=(20, 16))
    ax1.set_title(
        f"Tile layout (Leica MAF) | Sample: {project_name}",
        fontsize=16,
        fontweight="bold",
        pad=20,
    )
    ax1.set_xlabel("X position (pixels)", fontsize=12)
    ax1.set_ylabel("Y position (pixels)", fontsize=12)
    ax1.set_aspect("equal")
    ax1.set_xlim(min_x - padding, max_x + tile_size_px + padding)
    ax1.set_ylim(max_y + tile_size_px + padding, min_y - padding)
    colors = plt.cm.tab20c(np.linspace(0, 1, min(len(df), 20)))
    for idx, (_, row) in enumerate(df.iterrows()):
        base_color = colors[idx % len(colors)]
        facecolor = list(base_color)
        facecolor[3] = 0.3
        ax1.add_patch(
            Rectangle(
                (row["pos_x_px"], row["pos_y_px"]),
                tile_size_px,
                tile_size_px,
                linewidth=1.5,
                edgecolor=base_color,
                facecolor=facecolor,
            )
        )
        if show_labels:
            ax1.text(
                row["center_x"],
                row["center_y"],
                f"{int(row['real_id'])}",
                ha="center",
                va="center",
                fontsize=12,
                fontweight="bold",
                color="black",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8, edgecolor="none"),
            )
    ax1.grid(True, alpha=0.3, linestyle="--", linewidth=0.5)
    stats = (
        f"Total tiles: {len(df)}\nX range: {x_range:.1f} px\nY range: {y_range:.1f} px\n"
        f"Tile size: {tile_size_px} px\nOverlap: {tile_size_px - non_overlap_len:.1f} px\nSource: Leica MAF"
    )
    ax1.text(
        0.02,
        0.98,
        stats,
        transform=ax1.transAxes,
        fontsize=10,
        verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.85, edgecolor="brown", linewidth=1),
    )
    fig1.tight_layout()
    path1 = Path(output_dir) / "tile_layout_leica.png"
    fig1.savefig(path1, dpi=150, bbox_inches="tight", facecolor="white")

    # Figure 2: tile centres coloured by position number
    fig2, ax2 = plt.subplots(figsize=(20, 12))
    ax2.set_title("Tile centres (Leica MAF)", fontsize=16, fontweight="bold", pad=20)
    ax2.set_xlabel("X centre (pixels)", fontsize=12)
    ax2.set_ylabel("Y centre (pixels)", fontsize=12)
    ax2.invert_yaxis()
    size = 150 if len(df) < 20 else (120 if len(df) < 50 else (80 if len(df) < 100 else 50))
    scatter = ax2.scatter(
        df["center_x"],
        df["center_y"],
        c=df["real_id"],
        cmap="viridis",
        s=size,
        alpha=0.8,
        edgecolors="black",
        linewidth=1,
        zorder=3,
    )
    fig2.colorbar(scatter, ax=ax2, pad=0.02).set_label("Position", fontsize=11)
    ax2.grid(True, alpha=0.3, linestyle="--", linewidth=0.5, zorder=1)
    fig2.tight_layout()
    path2 = Path(output_dir) / "tile_centers_distribution_leica.png"
    fig2.savefig(path2, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig1)
    plt.close(fig2)
    log.info("Layout plots: %s, %s", path1, path2)
