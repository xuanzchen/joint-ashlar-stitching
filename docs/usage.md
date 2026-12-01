# Usage

All commands are subcommands of `jointstitch` (or `python -m jointstitch`); `jointstitch <command> --help` lists
every option. Positions are in pixels, `(y, x)` inside the code and `(x, y)` in TileConfiguration files.

## Input layout

A raw round is a directory of position folders with one TIFF (2D image or z-stack) per channel; the channel is
found by a token in the file name:

```text
01_data/round001/Position001/<anything>_ch03.tif    reference round, DAPI = ch03
01_data/IF/Position001/<anything>_ch00.tif          IF round, channel i = ch0i
                     .../<anything>_ch03.tif        IF DAPI
```

Stage positions come from the Leica LAS X MAF file of the acquisition. One MAF can hold several samples one after
another; `--position-offset` is the number of MAF points before the sample's first position.

## Commands

### `joint`: stitch the reference and the IF round together

```bash
jointstitch joint --ref-round 01_data/round001 --if-round 01_data/IF \
    --maf stage.maf --position-offset 0 --output-dir 31_joint_ref_IF
```

| Option | Default | Meaning |
|---|---|---|
| `--ref-channel`, `--if-channel` | `ch03` | file token of the DAPI channel used for registration |
| `--pixel-size-um` | 0.142 | MAF microns to pixels |
| `--image-xy`, `--overlap-ratio` | 2048, 0.1 | tile size and nominal overlap (layout plots and summary) |
| `--invert-y` | off | flip the stage y axis |
| `--max-shift-frac` | 0.05 | largest correction per axis, as a fraction of the tile |
| `--filter-sigma` | 3.0 | LoG whitening before correlation (px) |
| `--shift-outlier-sigma` | 5.0 | robust sigmas before an edge is suspect (0 = off) |
| `--lsq-max-residual-px` | 3.0 | non-bridge edges above this residual are dropped |
| `--rotation-threshold-mdeg` | 10 | resample the IF tiles and solve again above this rotation |
| `--rotate90` | off | rotate every tile 90° clockwise |
| `--plot-layout` | off | PNG plots of the nominal layout (needs matplotlib) |

Outputs in `--output-dir`:

| File | Content |
|---|---|
| `TileConfiguration.initial.txt` (and `TileConfiguration.txt`), `tile_summary.csv` | nominal positions from the MAF |
| `TileConfiguration.joint_ref.txt` | reference tile positions: the common frame |
| `TileConfiguration.joint_IF.txt` | IF tile positions in the same frame |
| `joint_ref-IF_if_fov_shifts.csv` | per tile: reference and IF position, IF − reference shift, rotation |
| `joint_ref-IF_summary.json` | coarse offset, residuals per edge group, rotation / scale fit, IF tile transform, canvas origins |
| `joint_ref-IF_edge_alignment.csv` (`_pass1_*` when the rotation was corrected) | every edge: shift, group, inlier, LSQ residual |
| `joint_ref-IF_coordinates.csv` | final positions of all 2N tiles |

Transcripts should be placed with `TileConfiguration.joint_ref.txt`: their tile-local coordinates plus the reference
tile position put them on the canvas of the reference DAPI and protein mosaics.

### `mosaic-joint`: all mosaics of a joint stitch

```bash
jointstitch mosaic-joint --joint-dir 31_joint_ref_IF --ref-round 01_data/round001 --if-round 01_data/IF \
    --channel-mode LeicaIF --flat-field auto --output-format uint8 --slices 10,20,30
```

Writes `<joint-dir>/stitching_results/stitched_joint_{refDAPI,561-CA9,488-CD144,647-CD31,DAPI}_2d.ome.tif` (plus
`_zNNN_2d` slices, `_3d` with `--make-3d`, `_flatfield.tif` profiles). Channel modes (IF channel i = raw `ch0i`):

| Mode | Channels |
|---|---|
| `LeicaIF` | 561-CA9, 488-CD144, 647-CD31, DAPI |
| `OlympusIF` | 488-CD144, 561-CA9, 647-CD31, DAPI |
| `LeicaSeqE` | 647-GCnt, 561-GTrb, Padlayer, DAPI |
| `LeicaIFIndependent`, `OlympusIFIndependent`, `LeicaSeqEIndependent` | the same without DAPI / Padlayer |

`--channels a,b,c` names the channels directly. `--flat-field` is `none`, `auto` (per channel, from its own tiles) or a
directory with `<channel>.tif` profiles and `refDAPI.tif` (see `flatfield`). `--ref-config none` skips the reference
DAPI and draws the IF channels on their own canvas; `--tile-transform-json none` skips the IF tile transform.

### `mosaic`: one channel at given positions

```bash
jointstitch mosaic --config 31_joint_ref_IF/TileConfiguration.joint_IF.txt --raw-round 01_data/IF --channel ch01 \
    --tile-transform-json 31_joint_ref_IF/joint_ref-IF_summary.json \
    --canvas-config 31_joint_ref_IF/TileConfiguration.joint_ref.txt --output-prefix out/stitched_488-CD144
```

Tiles can also come from a folder of per-tile images named as in the config (`--input-dir`), with
`--channel-from DAPI --channel-to 488-CD144` to switch channel folders or file tokens.

### `flatfield`: profiles pooled over samples

```bash
jointstitch flatfield --round IF --channels ch00=561-CA9,ch01=488-CD144,ch02=647-CD31,ch03=DAPI \
    --data-dirs GBM001/01_data GBM002/01_data --output-dir flat_field_GBM
jointstitch flatfield --round round001 --channels ch03=refDAPI \
    --data-dirs GBM001/01_data GBM002/01_data --output-dir flat_field_GBM
```

### `nominal`: nominal TileConfiguration from the MAF

```bash
jointstitch nominal --round 01_data/round001 --round 01_data/IF --maf stage.maf --output-dir nominal
jointstitch nominal --positions 1-121 --maf stage.maf --position-offset 0 --output-dir nominal
```

Position *k* is MAF stage point `position_offset + k`; the positions present in all given rounds (or the listed
ones) are written.

### `mst`: register and stitch one round

```bash
jointstitch mst --config nominal/TileConfiguration.initial.txt --raw-round 01_data/round011 --channel ch03 \
    --output-prefix te/stitched_TE-DAPI --slices 10,20,30
```

Single-round stitching with the same edge selection and global LSQ, e.g. for QC or for rounds without IF. Writes
`TileConfiguration.registered.txt`, `<prefix name>_coordinates.csv` and `_edge_alignment.csv` next to `--config`, and
the mosaics at `--output-prefix`. `--max-error auto` or a number uses ASHLAR's own error threshold instead.

## Python

```python
from jointstitch.joint import joint_stitch
from jointstitch.mosaic import render_joint_mosaics

summary = joint_stitch("01_data/round001", "01_data/IF", "stage.maf", "31_joint_ref_IF", position_offset=0)
print(summary["estimated_if_to_ref_similarity"])
render_joint_mosaics("31_joint_ref_IF", "01_data/IF", ref_round_dir="01_data/round001",
                     flat_field="auto", output_format="uint8")
```

## Resources

On full GBM samples (100–200 tiles of 2048 × 2048 × ~30 per round) the lab pipeline ran `joint` with 16 cores and
256 GB nodes, and the mosaics with 60 cores and 512 GB nodes. Raw tiles are read in place, so no intermediate copies
are written.

## Auto_starFinder settings

The pipeline's `batch_config.upstream.ini` keys of steps 31 / 32 correspond to these options:

| ini key | option |
|---|---|
| `ashlar_joint_stitch_if_round`, round `round%03d` of `ref_round` | `joint --if-round`, `--ref-round` |
| `ashlar_joint_stitch_ref_channel_token`, `_if_channel_token` | `--ref-channel`, `--if-channel` |
| `prepare_tile_config_maf_file`, `_maf_offset`, `_pixel_size_um`, `_image_xy`, `_overlap_ratio`, `_invert_y` | `--maf`, `--position-offset`, `--pixel-size-um`, `--image-xy`, `--overlap-ratio`, `--invert-y` |
| `ashlar_joint_stitch_max_shift_frac`, `_filter_sigma`, `_rotation_threshold_mdeg`, `_rotate90` | same names |
| `ashlar_joint_mosaic_channel_mode`, `_output_prefix`, `_output_format`, `_slice_indices`, `_flat_field` | `mosaic-joint --channel-mode`, `--output-prefix`, `--output-format`, `--slices`, `--flat-field` |
| `ashlar_joint_mosaic_ref_input_config`, `_tile_transform_json` | `mosaic-joint --ref-config`, `--tile-transform-json` |
