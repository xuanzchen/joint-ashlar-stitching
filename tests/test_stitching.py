"""End-to-end tests on synthetic rounds (need ashlar): positions, rotation and mosaics are recovered."""

import importlib.util
import json
import os
import tempfile
import unittest

import numpy as np
import scipy.ndimage

from synthetic import crop, grid, tissue, to_uint16, write_maf, write_round

HAVE_ASHLAR = importlib.util.find_spec("ashlar") is not None
TILE, OVERLAP, MARGIN = 320, 0.25, 160


def jittered(nominal, amplitude, seed):
    """Nominal positions moved by up to ``amplitude`` px (whole pixels: tiles are cropped there)."""
    rng = np.random.default_rng(seed)
    return nominal + rng.integers(-amplitude, amplitude + 1, nominal.shape)


@unittest.skipUnless(HAVE_ASHLAR, "ashlar is not installed")
class MSTTest(unittest.TestCase):
    def test_recovers_jittered_positions(self):
        from jointstitch import tileconfig
        from jointstitch.mst import stitch_round

        nominal = grid(3, 3, TILE, OVERLAP)
        true = jittered(nominal, 6, seed=1)
        canvas = to_uint16(tissue((1200, 1200), seed=2))
        with tempfile.TemporaryDirectory() as d:
            r = write_round(d, "ref", [crop(canvas, p + MARGIN, TILE) for p in true])
            cfg = os.path.join(d, "TileConfiguration.initial.txt")
            tileconfig.write_tile_config(cfg, [f"Position{k:03d}.tif" for k in range(1, 10)], nominal)
            from jointstitch.layout import raw_tile_files

            pos = stitch_round(cfg, os.path.join(d, "out", "stitched"), input_dir=r,
                               files=raw_tile_files(r, "ch03"), max_shift_frac=0.05)
            err = (pos - pos[0]) - (true - true[0])
            self.assertLess(np.abs(err).max(), 0.5)
            self.assertTrue(os.path.exists(os.path.join(d, "out", "stitched_2d.ome.tif")))
            self.assertTrue(os.path.exists(os.path.join(d, "TileConfiguration.registered.txt")))


@unittest.skipUnless(HAVE_ASHLAR, "ashlar is not installed")
class JointTest(unittest.TestCase):
    def test_recovers_if_rotation_and_offset(self):
        from jointstitch import tileconfig
        from jointstitch.joint import joint_stitch

        angle_deg, if_shift = 0.6, np.array([25.0, -18.0])
        nominal = grid(3, 3, TILE, OVERLAP)
        ref_true = jittered(nominal, 5, seed=4)
        if_true = jittered(nominal, 5, seed=5)
        base = tissue((1300, 1300), seed=6)
        # The IF round images the same tissue, rotated and shifted on the stage.
        moved = scipy.ndimage.rotate(base, angle_deg, reshape=False, order=1)
        ref_canvas, if_canvas = to_uint16(base), to_uint16(moved)
        with tempfile.TemporaryDirectory() as d:
            ref = write_round(d, "round001", [crop(ref_canvas, p + MARGIN, TILE) for p in ref_true])
            ifr = write_round(d, "IF", [crop(if_canvas, p + MARGIN + if_shift, TILE) for p in if_true])
            maf = write_maf(os.path.join(d, "stage.maf"), nominal, pixel_size_um=0.5)
            out = os.path.join(d, "joint")
            summary = joint_stitch(ref, ifr, maf, out, pixel_size_um=0.5, image_xy=TILE,
                                   overlap_ratio=OVERLAP, max_shift_frac=0.1)

            rot = summary["estimated_if_to_ref_similarity"]["rotation_mdeg"]
            self.assertAlmostEqual(abs(rot), angle_deg * 1000, delta=40)
            self.assertIsNotNone(summary["if_tile_transform"])
            self.assertLess(summary["edge_groups"]["ref|IF"]["residual_median"], 1.0)
            ref_pos = tileconfig.positions_yx(tileconfig.read_tile_config(os.path.join(out, "TileConfiguration.joint_ref.txt")))
            err = (ref_pos - ref_pos[0]) - (ref_true - ref_true[0])
            self.assertLess(np.abs(err).max(), 1.0)
            for name in ("_coordinates.csv", "_edge_alignment.csv", "_pass1_edge_alignment.csv", "_if_fov_shifts.csv"):
                self.assertTrue(os.path.exists(os.path.join(out, "joint_ref-IF" + name)), name)

            from jointstitch.mosaic import render_joint_mosaics

            # IF channel 0 of the mosaic step is raw token ch00.
            write_round(d, "IF", [crop(if_canvas, p + MARGIN + if_shift, TILE) for p in if_true], token="ch00")
            written = render_joint_mosaics(out, ifr, ref_round_dir=ref, channels=["DAPI"], flat_field="auto",
                                           output_format="uint8")
            self.assertEqual(sorted(written), ["DAPI", "refDAPI"])
            for path in written.values():
                self.assertTrue(os.path.getsize(path) > 0)
            with open(os.path.join(out, "joint_ref-IF_summary.json")) as f:
                self.assertIn("complex_a", json.load(f)["if_tile_transform"])


@unittest.skipUnless(HAVE_ASHLAR, "ashlar is not installed")
class MosaicTest(unittest.TestCase):
    def test_tiles_are_pasted_unchanged(self):
        import tifffile

        from jointstitch import tileconfig
        from jointstitch.mosaic import render_mosaic

        pos = grid(2, 2, TILE, OVERLAP)
        canvas = to_uint16(tissue((900, 900), seed=7))
        tiles = [crop(canvas, p + MARGIN, TILE) for p in pos]
        with tempfile.TemporaryDirectory() as d:
            r = write_round(d, "IF", tiles, token="ch01")
            cfg = os.path.join(d, "TileConfiguration.txt")
            tileconfig.write_tile_config(cfg, [f"Position{k:03d}.tif" for k in range(1, 5)], pos)
            path = render_mosaic(cfg, os.path.join(d, "m"), raw_round_dir=r, raw_channel="ch01")
            with tifffile.TiffFile(path) as tif:
                mosaic = tif.series[0].levels[0].asarray()
            mosaic = np.squeeze(mosaic)
            step = int(round(TILE * (1 - OVERLAP)))
            # The part of tile 1 that no other tile covers is copied exactly.
            np.testing.assert_array_equal(mosaic[:step, :step], tiles[0][:step, :step])
            self.assertEqual(mosaic.shape, (step + TILE, step + TILE))


if __name__ == "__main__":
    unittest.main()
