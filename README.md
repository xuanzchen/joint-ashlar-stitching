# jointstitch: joint ASHLAR stitching of the reference and IF rounds

`jointstitch` stitches the reference sequencing round and the immunofluorescence (IF) round of an in situ sequencing
experiment (STARmap / STATES) **in one ASHLAR solve**. Reference–reference, IF–IF and cross-round edges are registered
together, so both rounds get tile positions in one coordinate frame: transcripts, the reference DAPI and every protein
channel line up pixel for pixel, with no per-tile IF registration and no mosaic-to-mosaic transform.

- **Edge selection without a global error threshold**: every neighbour edge is registered; edges with implausible
  shifts are suspect unless they close their loops; a minimum spanning tree checks connectivity; positions come from a
  robust weighted least-squares fit over all accepted edges.
- **Rotation correction**: the IF round's rotation against the reference round is fitted from the cross-round edges;
  above 10 mdeg every IF tile is resampled and the joint solve repeated (a remounted slide can be off by more than 1°).
- **Mosaics on one canvas**: the reference DAPI and every IF channel, IF tiles resampled by the fitted transform,
  optional flat-field correction and rounded blending against dark seams.
- **Nominal positions from Leica MAF stage files**, raw z-stacks read in place (no intermediate copies).

The method, its checks on 16 GBM samples and the command reference are in [`docs/`](docs).

## Installation

ASHLAR needs `pyjnius`, which starts a Java VM when ASHLAR is imported, so a JDK must be present. The conda
environment provides everything:

```bash
git clone https://github.com/xuanzchen/joint-ashlar-stitching.git
cd joint-ashlar-stitching
conda env create -f environment.yml      # Python 3.12, ASHLAR 1.19, OpenJDK; installs jointstitch in editable mode
conda activate jointstitch               # activation sets JAVA_HOME
jointstitch --help
```

Into an existing environment that already has ASHLAR and a JDK: `pip install -e .` (add `[plot]` for the layout plots).

## Quick start

```bash
# 1. Joint stitching of the reference round (DAPI = ch03) and the IF round of one sample
jointstitch joint --ref-round GBM001/01_data/round001 --if-round GBM001/01_data/IF \
    --maf plate01.maf --position-offset 0 --output-dir GBM001/31_joint_ref_IF

# 2. Reference DAPI + all IF channels on the reference canvas
jointstitch mosaic-joint --joint-dir GBM001/31_joint_ref_IF \
    --ref-round GBM001/01_data/round001 --if-round GBM001/01_data/IF \
    --channel-mode LeicaIF --flat-field auto --output-format uint8
```

Step 1 writes `TileConfiguration.joint_ref.txt` and `TileConfiguration.joint_IF.txt` (one frame), the per-tile IF
shifts and `joint_ref-IF_summary.json` with the residuals of every edge group and the fitted rotation. Step 2 writes
`stitching_results/stitched_joint_<channel>_2d.ome.tif`. Other commands: `nominal` (TileConfiguration from a MAF),
`mst` (stitch one round), `mosaic` (one channel at given positions) and `flatfield` (profiles pooled over samples);
see [docs/usage.md](docs/usage.md).

Expected input: `<round>/PositionXXX/*<token>*.tif`, one TIFF (2D or z-stack) per position and channel, for example
`01_data/round001/Position001/..._ch03.tif` and `01_data/IF/Position001/..._ch00.tif`.

## Documentation

- [docs/algorithm.md](docs/algorithm.md): edge selection, joint solve, rotation correction, canvases, flat field
- [docs/usage.md](docs/usage.md): input layout, every command and its outputs, Python API, pipeline settings
- [docs/validation.md](docs/validation.md): results on GBM samples, equivalence with the pipeline scripts, tests

## Tests

```bash
python -m unittest discover -s tests -v     # with the package importable (pip install -e . or PYTHONPATH=src)
```

The tests build synthetic rounds with known tile positions, a known IF offset and a 0.6° IF rotation, and check that
the positions, the rotation and the mosaics are recovered; the tests that need ASHLAR are skipped without it.

## Origin

Written by Xuanzhi Chen in October 2026 as steps 30–33 of Auto_starFinder, the upstream pipeline of the STATES data of
our lab (branches `feature/joint-stitching` and `stitching-clustermap`), and released here as a package in December
2026; see [CHANGELOG.md](CHANGELOG.md). It builds on [ASHLAR](https://github.com/labsyspharm/ashlar)
(Muhlich et al., *Bioinformatics* 2022). MIT license, see [LICENSE](LICENSE).
