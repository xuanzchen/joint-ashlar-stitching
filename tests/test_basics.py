"""Tests that need no ashlar: file layout, TileConfiguration, MAF, flat field, command line."""

import os
import tempfile
import unittest

import numpy as np
import pandas as pd
import skimage.io

from jointstitch import cli, flatfield, layout, maf, tileconfig
from synthetic import grid, tissue, to_uint16, write_maf, write_round


class LayoutTest(unittest.TestCase):
    def test_position_names(self):
        self.assertEqual(layout.position_name("a/Position7/x.tif"), "Position007")
        self.assertIsNone(layout.position_name("a/b.tif"))
        self.assertEqual(layout.position_number("Position012.tif"), 12)

    def test_parse_channels(self):
        self.assertEqual(layout.parse_channels("ch00=561-CA9, ch03:DAPI"), [("ch00", "561-CA9"), ("ch03", "DAPI")])
        with self.assertRaises(ValueError):
            layout.parse_channels("ch00")

    def test_raw_tile_files(self):
        with tempfile.TemporaryDirectory() as d:
            tiles = [np.full((8, 8), k, np.uint16) for k in range(3)]
            r = write_round(d, "IF", tiles, token="ch01")
            files = layout.raw_tile_files(r, "CH01")
            self.assertEqual(sorted(files), ["Position001.tif", "Position002.tif", "Position003.tif"])
            with self.assertRaises(FileNotFoundError):
                layout.raw_tile_files(r, "ch02")

    def test_convert_dtype(self):
        img = np.array([[0, 65535]], np.uint16)
        np.testing.assert_array_equal(layout.convert_dtype(img, "uint8"), [[0, 255]])
        self.assertIs(layout.convert_dtype(img, "preserve"), img)


class TileConfigTest(unittest.TestCase):
    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "TileConfiguration.txt")
            pos = np.array([[0.0, 0.0], [10.25, 1843.5]])
            tileconfig.write_tile_config(path, ["sub/Position001.tif", "Position002.tif"], pos)
            tiles = tileconfig.read_tile_config(path)
            self.assertEqual([t["filename"] for t in tiles], ["Position001.tif", "Position002.tif"])
            np.testing.assert_allclose(tileconfig.positions_yx(tiles), [[0, 0], [10.25, 1843.5]])
            with open(path) as f:
                self.assertIn("Position002.tif; ; (1843.50, 10.25, 0.0)\n", f.read())

    def test_replace_channel(self):
        self.assertEqual(tileconfig.replace_channel_path("DAPI/P1.tif", "dapi", "488-CD144"), "488-CD144/P1.tif")
        self.assertEqual(tileconfig.replace_channel_path("x_ch03.tif", "ch03", "ch01"), "x_ch01.tif")
        with self.assertRaises(ValueError):
            tileconfig.replace_channel_path("x.tif", "ch03", "ch01")


class MafTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = self.tmp.name
        self.pos = grid(2, 3, 100, 0.1)  # (y, x) pixels
        self.maf = write_maf(os.path.join(self.d, "stage.maf"), self.pos, 0.5, extra_before=2)

    def tearDown(self):
        self.tmp.cleanup()

    def test_parse_and_offset(self):
        points = maf.parse_maf(self.maf)
        self.assertEqual(len(points), 8)
        df = maf.nominal_tiles(points, 6, position_offset=2, pixel_size_um=0.5)
        np.testing.assert_allclose(df[["pos_y_px", "pos_x_px"]].to_numpy(), self.pos, atol=1e-6)
        flipped = maf.nominal_tiles(points, 6, position_offset=2, pixel_size_um=0.5, invert_y=True)
        np.testing.assert_allclose(flipped["pos_y_px"], self.pos[:, 0].max() - self.pos[:, 0], atol=1e-6)

    def test_write_nominal_config(self):
        names = ["Position002.tif", "Position004.tif", "Position006.tif"]
        path = maf.write_nominal_config(self.d, names, self.maf, position_offset=2, pixel_size_um=0.5, image_xy=100)
        tiles = tileconfig.read_tile_config(path)
        self.assertEqual([t["filename"] for t in tiles], names)
        np.testing.assert_allclose(tileconfig.positions_yx(tiles), self.pos[[1, 3, 5]], atol=0.01)
        summary = pd.read_csv(os.path.join(self.d, "tile_summary.csv"))
        self.assertEqual(list(summary["relative_path"]), names)
        self.assertIn("center_x_px", summary)
        with self.assertRaises(ValueError):  # the MAF has 6 points after the offset, not 7
            maf.write_nominal_config(self.d, ["Position007.tif"], self.maf, position_offset=2)

    def test_cli_nominal(self):
        out = os.path.join(self.d, "cli")
        cli.main(["-q", "nominal", "--positions", "1-6", "--maf", self.maf, "--position-offset", "2",
                  "--pixel-size-um", "0.5", "--output-dir", out])
        self.assertEqual(len(tileconfig.read_tile_config(os.path.join(out, "TileConfiguration.initial.txt"))), 6)


class FlatFieldTest(unittest.TestCase):
    def test_estimate_and_apply(self):
        yy, xx = np.mgrid[0:128, 0:128]
        vignette = 1 - 0.3 * ((yy - 63.5) ** 2 + (xx - 63.5) ** 2) / 63.5**2
        base = tissue((600, 600), seed=3)
        with tempfile.TemporaryDirectory() as d:
            paths = []
            for k in range(36):
                y, x = 70 * (k % 6), 70 * (k // 6)
                # tissue on a bright background, darkened towards the tile edges
                img = to_uint16((0.5 + 0.5 * base[y : y + 128, x : x + 128]) * vignette)
                paths.append(os.path.join(d, f"t{k}.tif"))
                skimage.io.imsave(paths[-1], img, check_contrast=False)
            ff = flatfield.normalise(flatfield.estimate_flat_field(paths, sigma=12))
            self.assertAlmostEqual(float(ff.mean()), 1.0, places=5)
            self.assertGreater(np.corrcoef(ff.ravel(), vignette.ravel())[0, 1], 0.9)
            img = skimage.io.imread(paths[0])
            out = flatfield.apply_flat_field(img, ff)
            self.assertEqual(out.dtype, np.uint16)
            self.assertIs(flatfield.apply_flat_field(img, None), img)

    def test_pooled(self):
        with tempfile.TemporaryDirectory() as d:
            for s in ("S1", "S2"):
                write_round(os.path.join(d, s), "IF", [to_uint16(tissue((64, 64), seed=k)) for k in range(3)], token="ch00")
            written = flatfield.estimate_pooled_flat_fields(
                [os.path.join(d, "S1"), os.path.join(d, "S2"), os.path.join(d, "missing")],
                "IF", "ch00=561-CA9", os.path.join(d, "ff"), sigma=8,
            )
            ff = skimage.io.imread(written["561-CA9"])
            self.assertEqual(ff.shape, (64, 64))
            self.assertAlmostEqual(float(ff.mean()), 1.0, places=4)


if __name__ == "__main__":
    unittest.main()
