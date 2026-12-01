"""Command line: ``jointstitch <command> ...`` (or ``python -m jointstitch``)."""

import argparse
import logging
import sys

from . import __version__


def _slices(spec):
    """Comma-separated 1-based z-slice indices, e.g. ``"10,20,30"``."""
    if not spec:
        return []
    indices = []
    for item in str(spec).replace(";", ",").split(","):
        item = item.strip()
        if not item:
            continue
        value = int(item)
        if value < 1:
            raise argparse.ArgumentTypeError("slice indices are 1-based and must be >= 1")
        indices.append(value)
    return indices


def _positions(spec):
    """Position numbers like ``"1-121,130"`` -> ``['Position001.tif', ...]``."""
    names = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if "-" in item:
            lo, hi = (int(v) for v in item.split("-", 1))
            names += [f"Position{k:03d}.tif" for k in range(lo, hi + 1)]
        else:
            names.append(f"Position{int(item):03d}.tif")
    if not names:
        raise argparse.ArgumentTypeError("no positions given")
    return names


def _add_nominal_options(p):
    g = p.add_argument_group("nominal positions (Leica MAF)")
    g.add_argument("--maf", required=True, help="Leica LAS X MAF with the stage positions")
    g.add_argument("--position-offset", type=int, default=0,
                   help="number of MAF points before this sample's first position (default 0)")
    g.add_argument("--pixel-size-um", type=float, default=0.142, help="microns per pixel (default 0.142)")
    g.add_argument("--image-xy", type=int, default=2048, help="tile size in pixels (default 2048)")
    g.add_argument("--overlap-ratio", type=float, default=0.1, help="nominal tile overlap (default 0.1)")
    g.add_argument("--invert-y", action="store_true", help="flip the stage y axis")
    g.add_argument("--config-name", default="TileConfiguration.initial.txt",
                   help="name of the nominal TileConfiguration (default TileConfiguration.initial.txt)")
    g.add_argument("--project-name", default="", help="sample name for the layout plots")
    g.add_argument("--plot-layout", action="store_true", help="also write PNG plots of the layout (needs matplotlib)")


def _add_mosaic_options(p, pixel_default):
    g = p.add_argument_group("mosaic output")
    g.add_argument("--output-format", choices=["preserve", "uint8", "uint16"], default="preserve",
                   help="pixel type of the mosaics (default: as the tiles)")
    g.add_argument("--slices", type=_slices, default=[], metavar="LIST",
                   help="1-based z-slices to write as extra 2D mosaics, e.g. 10,20,30")
    g.add_argument("--make-3d", action="store_true", help="also write the full z-stack mosaic")
    g.add_argument("--rotate90", action="store_true", help="rotate every tile 90 degrees clockwise")
    g.add_argument("--pixel-size-um", type=float, default=pixel_default,
                   help=f"pixel size written into the OME metadata (default {pixel_default:g})")
    g.add_argument("--flat-field-sigma", type=float, default=64.0,
                   help="Gaussian smoothing (px) of flat fields estimated with 'auto' (default 64)")


def build_parser():
    parser = argparse.ArgumentParser(
        prog="jointstitch",
        description="Joint ASHLAR stitching of a reference round and an IF round.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("-q", "--quiet", action="store_true", help="only print warnings and errors")
    sub = parser.add_subparsers(dest="command", required=True, metavar="command")

    # nominal ---------------------------------------------------------------------------------
    p = sub.add_parser("nominal", help="nominal TileConfiguration from a Leica MAF",
                       description="Write the nominal TileConfiguration (and tile_summary.csv) of a sample's positions from its MAF.")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--round", dest="rounds", action="append", metavar="DIR",
                     help="raw round directory; the positions present in all given rounds are used (repeatable)")
    src.add_argument("--positions", type=_positions, help="position numbers, e.g. 1-121")
    p.add_argument("--channel", default="ch03", help="file token used to find the tiles in --round (default ch03)")
    p.add_argument("--output-dir", required=True)
    _add_nominal_options(p)

    # mst -------------------------------------------------------------------------------------
    p = sub.add_parser("mst", help="register and stitch one round",
                       description="Register the tiles of one round (MST edge selection + robust global LSQ) and write the registered TileConfiguration and mosaics.")
    p.add_argument("--config", required=True, help="TileConfiguration with the starting (nominal) positions")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--input-dir", help="directory with the tiles named as in --config")
    src.add_argument("--raw-round", help="raw round directory (PositionXXX/*<channel>*.tif); --config names are PositionXXX.tif")
    p.add_argument("--channel", default="ch03", help="file token of the channel in --raw-round (default ch03)")
    p.add_argument("--output-prefix", required=True, help="mosaic path prefix, e.g. out/stitched_ref")
    p.add_argument("--registered-config", help="where to write the registered TileConfiguration (default: next to --config)")
    p.add_argument("--max-shift-px", default="auto", help="largest correction in px, or 'auto' = --max-shift-frac x tile size")
    p.add_argument("--max-shift-frac", type=float, default=0.05, help="(default 0.05)")
    p.add_argument("--filter-sigma", type=float, default=3.0,
                   help="sigma (px) of the LoG whitening before correlation; 2-3 suits DAPI nuclei (default 3)")
    p.add_argument("--max-error", default="mst",
                   help="'mst' (default): no threshold, MST + LSQ; 'auto': ashlar's threshold from --stitch-alpha; or a number")
    p.add_argument("--stitch-alpha", type=float, default=0.01, help="ashlar alpha for --max-error auto (default 0.01)")
    p.add_argument("--shift-outlier-sigma", type=float, default=5.0,
                   help="robust sigmas from the typical same-direction shift before an edge is suspect; 0 = off (default 5)")
    p.add_argument("--position-solver", choices=["lsq", "mst"], default="lsq",
                   help="'lsq' (default): global weighted least squares; 'mst': accumulate shifts along the tree")
    p.add_argument("--lsq-max-residual-px", type=float, default=3.0, help="(default 3)")
    _add_mosaic_options(p, pixel_default=0.142)

    # joint -----------------------------------------------------------------------------------
    p = sub.add_parser("joint", help="joint stitching of the ref round and the IF round",
                       description="Stitch the reference round and the IF round in one solve; both TileConfigurations share one frame.")
    p.add_argument("--ref-round", required=True, help="raw reference round, e.g. 01_data/round001")
    p.add_argument("--if-round", required=True, help="raw IF round, e.g. 01_data/IF")
    p.add_argument("--ref-channel", default="ch03", help="file token of the ref DAPI channel (default ch03)")
    p.add_argument("--if-channel", default="ch03", help="file token of the IF DAPI channel (default ch03)")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--prefix", default="joint_ref-IF", help="prefix of the diagnostics files (default joint_ref-IF)")
    p.add_argument("--ref-config-name", default="TileConfiguration.joint_ref.txt")
    p.add_argument("--if-config-name", default="TileConfiguration.joint_IF.txt")
    p.add_argument("--max-shift-frac", type=float, default=0.05, help="largest correction as a fraction of the tile (default 0.05)")
    p.add_argument("--filter-sigma", type=float, default=3.0, help="(default 3)")
    p.add_argument("--shift-outlier-sigma", type=float, default=5.0, help="(default 5)")
    p.add_argument("--lsq-max-residual-px", type=float, default=3.0, help="(default 3)")
    p.add_argument("--rotation-threshold-mdeg", type=float, default=10.0,
                   help="resample the IF tiles and solve again when |IF->ref rotation| exceeds this (default 10)")
    p.add_argument("--rotate90", action="store_true", help="rotate every tile 90 degrees clockwise")
    _add_nominal_options(p)

    # mosaic ----------------------------------------------------------------------------------
    p = sub.add_parser("mosaic", help="mosaic of one channel at given positions",
                       description="Stitch one channel at the positions of a TileConfiguration, without registration.")
    p.add_argument("--config", required=True, help="TileConfiguration with the tile positions")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--input-dir", help="directory with the tiles named as in --config")
    src.add_argument("--raw-round", help="raw round directory (PositionXXX/*<channel>*.tif)")
    p.add_argument("--channel", help="file token of the channel in --raw-round, e.g. ch01")
    p.add_argument("--channel-from", help="with --input-dir: channel folder or token in the config names ...")
    p.add_argument("--channel-to", help="... replaced by this one")
    p.add_argument("--output-prefix", required=True, help="mosaic path prefix, e.g. out/stitched_488-CD144")
    p.add_argument("--tile-transform-json", help="joint summary json whose IF tile transform is applied to every tile")
    p.add_argument("--canvas-config", help="TileConfiguration that sets the mosaic's origin and size (e.g. the joint_ref config)")
    p.add_argument("--flat-field", default="none", help="'none' (default), 'auto' or a .tif/.npy profile")
    _add_mosaic_options(p, pixel_default=0.142)

    # mosaic-joint ----------------------------------------------------------------------------
    p = sub.add_parser("mosaic-joint", help="mosaics of the ref DAPI and all IF channels of a joint stitch",
                       description="Render the ref DAPI and every IF channel of a joint stitch on the ref canvas.")
    p.add_argument("--joint-dir", required=True, help="output directory of 'jointstitch joint'")
    p.add_argument("--if-round", required=True, help="raw IF round")
    p.add_argument("--ref-round", help="raw reference round (for the ref DAPI mosaic)")
    p.add_argument("--channel-mode", default="LeicaIF",
                   help="IF channel names by raw channel ch00, ch01, ...; one of "
                        "LeicaIF, OlympusIF, LeicaSeqE, LeicaIFIndependent, OlympusIFIndependent, LeicaSeqEIndependent (default LeicaIF)")
    p.add_argument("--channels", help="explicit comma-separated channel names instead of --channel-mode")
    p.add_argument("--input-config", default="TileConfiguration.joint_IF.txt")
    p.add_argument("--ref-config", default="TileConfiguration.joint_ref.txt",
                   help="ref positions: the ref DAPI mosaic and the canvas of the IF mosaics; 'none' to skip both")
    p.add_argument("--tile-transform-json", default="joint_ref-IF_summary.json", help="'none' to skip the IF tile transform")
    p.add_argument("--ref-channel", default="ch03", help="file token of the ref DAPI channel (default ch03)")
    p.add_argument("--output-dir", help="default: <joint-dir>/stitching_results")
    p.add_argument("--output-prefix", default="stitched_joint")
    p.add_argument("--flat-field", default="none",
                   help="'none' (default), 'auto' or a directory with <channel>.tif profiles (refDAPI.tif for the ref DAPI)")
    _add_mosaic_options(p, pixel_default=0.142)

    # flatfield -------------------------------------------------------------------------------
    p = sub.add_parser("flatfield", help="flat fields pooled over several samples",
                       description="Estimate one flat field per channel from the tiles of several samples.")
    p.add_argument("--data-dirs", nargs="+", required=True, help="one data directory per sample, each holding the round")
    p.add_argument("--round", required=True, help="round directory inside each data dir, e.g. IF or round001")
    p.add_argument("--channels", required=True, help="token=name list, e.g. ch00=561-CA9,ch03=DAPI")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--sigma", type=float, default=64.0, help="Gaussian smoothing in px (default 64)")
    return parser


def _none(value):
    return None if value is None or str(value).lower() in ("", "none") else value


def main(argv=None):
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        stream=sys.stdout,
    )
    if args.command == "nominal":
        from .layout import raw_tile_files
        from .maf import write_nominal_config

        if args.rounds:
            sets = [set(raw_tile_files(r, args.channel)) for r in args.rounds]
            names = sorted(set.intersection(*sets))
        else:
            names = args.positions
        write_nominal_config(
            args.output_dir, names, args.maf, args.position_offset, args.pixel_size_um, args.image_xy,
            args.overlap_ratio, args.invert_y, args.config_name, args.project_name, args.plot_layout,
        )
    elif args.command == "mst":
        from .layout import raw_tile_files
        from .mst import stitch_round

        files = raw_tile_files(args.raw_round, args.channel) if args.raw_round else None
        stitch_round(
            args.config, args.output_prefix, input_dir=args.input_dir or args.raw_round, files=files,
            registered_config_file=args.registered_config, make_3d=args.make_3d, rotate90=args.rotate90,
            pixel_size_um=args.pixel_size_um, max_shift_px=args.max_shift_px, max_shift_frac=args.max_shift_frac,
            filter_sigma=args.filter_sigma, stitch_alpha=args.stitch_alpha, max_error=args.max_error,
            shift_outlier_sigma=args.shift_outlier_sigma, position_solver=args.position_solver,
            lsq_max_residual_px=args.lsq_max_residual_px, slice_indices=args.slices,
        )
    elif args.command == "joint":
        from .joint import joint_stitch

        joint_stitch(
            args.ref_round, args.if_round, args.maf, args.output_dir, ref_channel=args.ref_channel,
            if_channel=args.if_channel, position_offset=args.position_offset, project_name=args.project_name,
            pixel_size_um=args.pixel_size_um, image_xy=args.image_xy, overlap_ratio=args.overlap_ratio,
            invert_y=args.invert_y, config_name=args.config_name, prefix=args.prefix,
            ref_config_name=args.ref_config_name, if_config_name=args.if_config_name,
            max_shift_frac=args.max_shift_frac, filter_sigma=args.filter_sigma,
            shift_outlier_sigma=args.shift_outlier_sigma, lsq_max_residual_px=args.lsq_max_residual_px,
            rotate90=args.rotate90, rotation_threshold_mdeg=args.rotation_threshold_mdeg,
            plot_layout=args.plot_layout,
        )
    elif args.command == "mosaic":
        from .mosaic import render_mosaic

        if args.raw_round and not args.channel:
            build_parser().error("--raw-round needs --channel")
        render_mosaic(
            args.config, args.output_prefix, input_dir=args.input_dir, raw_round_dir=args.raw_round,
            raw_channel=args.channel, channel_from=args.channel_from, channel_to=args.channel_to,
            make_3d=args.make_3d, rotate90=args.rotate90, pixel_size_um=args.pixel_size_um,
            slice_indices=args.slices, output_format=args.output_format,
            tile_transform_json=args.tile_transform_json, canvas_config=args.canvas_config,
            flat_field=args.flat_field, flat_field_sigma=args.flat_field_sigma,
        )
    elif args.command == "mosaic-joint":
        from .mosaic import render_joint_mosaics

        ref_config = _none(args.ref_config)
        if ref_config and not args.ref_round:
            build_parser().error("--ref-round is needed for the ref DAPI mosaic (or give --ref-config none)")
        render_joint_mosaics(
            args.joint_dir, args.if_round, ref_round_dir=args.ref_round, channel_mode=args.channel_mode,
            channels=args.channels.split(",") if args.channels else None, input_config=args.input_config,
            ref_input_config=ref_config, tile_transform_json=_none(args.tile_transform_json),
            ref_channel=args.ref_channel, output_dir=args.output_dir, output_prefix=args.output_prefix,
            output_format=args.output_format, flat_field=args.flat_field, flat_field_sigma=args.flat_field_sigma,
            make_3d=args.make_3d, rotate90=args.rotate90, pixel_size_um=args.pixel_size_um,
            slice_indices=args.slices,
        )
    elif args.command == "flatfield":
        from .flatfield import estimate_pooled_flat_fields

        estimate_pooled_flat_fields(args.data_dirs, args.round, args.channels, args.output_dir, args.sigma)
    return 0


if __name__ == "__main__":
    sys.exit(main())
