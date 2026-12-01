# Validation

## On GBM samples (October 2026)

Joint stitching of GBM001–016 and GBM019–021 with the pipeline version of this code (Auto_starFinder steps 31 / 32).
These are self-consistency measures, not ground truth.

- **Nominal coordinates**: the `TileConfiguration.initial.txt` generated from the MAF equals the one of the old
  pipeline (step 12) for 14 samples. GBM019 / GBM021, whose two rounds imaged different tiles, agree with the old
  reference path (GBM019 up to one global shift); in GBM007 / GBM008 the old pipeline had removed 8 / 4 tiles by hand,
  the rest agree.
- **One mosaic**: all 16 samples connect into a single component. Median cross-round residuals 0.18–0.37 px; about
  1 px for GBM006–009, where the IF round is offset by about 1.5 tiles so every cross-round edge is a half overlap,
  and the two rounds differ by about 0.1% in geometry within the field of view (left uncorrected).
- **No drift**: cross-round residuals at the edges of the tissue equal those in the centre.
- **Rotation**: GBM001 / GBM002 have about −1.35° between the rounds and align only with the automatic rotation
  correction; GBM003–009 and GBM015 have 26–58 mdeg, and their seams return to 0.15–0.38 px after correction.
- **Seam brightness**: with the flat field and rounded blending, the relative brightness of the 488 / 647 seams of
  GBM001 / GBM006 goes from 0.91–0.92 to 0.98–1.00.
- **Raw data**: reading the uint16 reference round in place instead of uint8 copies moves positions by a median
  ≤ 0.014 px (max ≤ 0.14 px).
- Against an earlier implementation that took the coarse offset and the rotation from two single-round stitches:
  rotation estimates agree within 0.3 mdeg and cross-round residuals are equal or slightly lower; the absolute scale of
  the frame differs by up to about 60 ppm (1–2 px at the edge of a 25,000 px mosaic) and reference vs IF by about
  0.3 px overall, both within the uncertainty of the registration.

## Same results as the pipeline scripts (December 2026)

The package and the original scripts (Auto_starFinder branch `stitching-clustermap`, commit `0219ba1`) were run on the
same 4 × 4 block of GBM010 (Position037–073, 16 reference and 16 IF tiles of 2048 × 2048 px z-stacks), with Python
3.12.12, ASHLAR 1.19.0, numpy 2.4.1, scipy 1.16.3, scikit-image 0.26.0:

| Run | Compared outputs | Result |
|---|---|---|
| `joint`, default rotation threshold (10 mdeg) | nominal configs, `tile_summary.csv`, both joint TileConfigurations, coordinates, edge table, per-tile shifts, summary json | all identical (byte for byte; json key by key without paths) |
| `joint`, rotation threshold 0 (forces the rotation correction path) | the same plus the pass-1 edge table | all identical |
| `mosaic-joint` of the forced run (`LeicaIF`, flat field `auto`, uint8) | 5 mosaics (reference DAPI, 561-CA9, 488-CD144, 647-CD31, DAPI) and their 5 flat fields | pixel for pixel identical |

On this block the coarse IF offset was (48, 48) px, the IF→reference rotation −1.4 mdeg (64 cross-round edges, fit
residual median 0.45 px), and −1.7 mdeg (0.37 px) after resampling in the forced run. The only files the scripts wrote
in addition are the two layout plots, which the package writes only with `--plot-layout`.

## Tests

`python -m unittest discover -s tests` runs 14 tests (all pass in the environment above):

- file layout, TileConfiguration reading / writing, channel replacement, dtype conversion;
- MAF parsing with a position offset, nominal positions, `tile_summary.csv`, the "MAF too short" error, the `nominal`
  command;
- flat-field estimation recovers a synthetic vignette; pooled profiles over samples;
- **one round**: a 3 × 3 grid of synthetic tiles with stage errors of up to ±6 px is registered back to within 0.5 px;
- **joint**: a synthetic IF round shifted by (25, −18) px and rotated by 0.6° is matched to its reference round: the
  rotation is recovered within 40 mdeg, the IF tiles are resampled, the median cross-round residual is below 1 px and
  the reference positions are within 1 px; the mosaics of both rounds are written with an automatic flat field;
- **mosaic**: tile pixels that no other tile overlaps are copied into the mosaic unchanged.
