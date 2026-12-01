# Joint ASHLAR stitching of the reference and IF rounds

Stitching steps 30–33 that I wrote for **Auto_starFinder**, the upstream pipeline of our lab's STATES
(STARmap-type in situ sequencing) data of glioblastoma tissue. They put the reference sequencing round and the
immunofluorescence (IF) round into one coordinate frame with a single ASHLAR solve, so the transcripts, the DAPI image
and the protein images line up pixel for pixel without a per-FOV registration step.

This repository holds only these steps. They were split out of my branch `stitching-clustermap` of Auto_starFinder
(commit `0219ba1`, 2026-10-28) and are unchanged from it. They are written as steps of that pipeline and need two of
its helper scripts to run (see [Requirements](#requirements)).

## Steps

| Step | Files | What it does |
|---|---|---|
| 30 | `30_ashlar_stitch_mst.sh`, `p30_ashlar_stitch_mst.py` | Single-round ASHLAR stitching with MST edge selection, a consistency check of the edge shifts, loop rescue and a global weighted least-squares solve (`MSTEdgeAligner`). Optional: for QC, or for single-round data such as TE. |
| 31 | `31_ashlar_stitch_joint.sh`, `p31_ashlar_stitch_joint.py` | Joint stitching of the ref round and the IF round, read in place from the raw rounds. Nominal positions come from the Leica MAF stage file. Writes `TileConfiguration.joint_ref.txt` and `TileConfiguration.joint_IF.txt` in one frame, the per-FOV IF→ref shifts and diagnostics. |
| 32 | `32_ashlar_stitch_mosaic_joint.sh`, `p32_ashlar_stitch_mosaic_joint.py` | Mosaics in the joint frame from the raw rounds: the ref DAPI with `joint_ref`, every IF channel with `joint_IF` plus the fitted IF tile transform, drawn on the ref DAPI canvas. Optional flat-field correction; blended pixels are rounded instead of truncated. |
| 33 | `p33_estimate_flat_field.py` | Per-channel flat-field profiles pooled over the FOVs of many samples, for `32 --flat_field DIR`. |

## How the joint solve works (31)

1. **Read**: the MIPs of the N ref FOVs and the N IF FOVs imaged in both rounds; nominal positions from the MAF.
2. **Coarse offset**: low-resolution mosaics of both rounds at their nominal positions (16× smaller) and an FFT
   cross-correlation give the global IF-vs-ref offset. It is only used to put each IF FOV over the ref FOVs it images,
   so that cross-round neighbours can be found.
3. **Joint solve**: all 2N tiles go to `MSTEdgeAligner` (from p30) with ref–ref, IF–IF and ref|IF edges. Edge shifts
   are checked per group (ref-H, ref-V, IF-H, IF-V, ref|IF), then loop rescue, an MST connectivity check and a global
   weighted LSQ that robustly drops non-bridge edges with residuals > 3 px.
4. **Rotation**: from the first pass, each round's own positions are solved from its own edges, and a similarity
   transform `z_ref = a·z_IF + b` is fitted robustly on the trusted cross-round edges.
5. **Rotation correction**: if |rotation| > `--rotation_threshold_mdeg` (10 mdeg by default), every IF FOV is resampled
   about its centre and the joint solve is repeated until the estimate changes by < 1 mdeg (at most 3 passes).
   Translation-only placement cannot represent a rotation: a small one is spread over every seam, and a large one
   (a remounted slide, > 1°) makes cross-round matching fail.

Outputs in the stitching workdir (`31_joint_ref_IF` by default):

| File | Content |
|---|---|
| `TileConfiguration.joint_ref.txt` | ref FOV positions; this defines the common frame |
| `TileConfiguration.joint_IF.txt` | IF FOV positions in the same frame |
| `joint_ref-IF_if_fov_shifts.csv` | per-FOV IF→ref shift and rotation; replaces the per-FOV registration |
| `joint_ref-IF_summary.json` | coarse offset, residuals per edge group, rotation/scale fit, the IF tile transform, canvas origins |
| `joint_ref-IF_edge_alignment.csv` | every edge: shift, group, trusted or not, LSQ residual |
| `joint_ref-IF_coordinates.csv` | final positions of all 2N FOVs |
| `TileConfiguration.initial.txt`, `tile_summary.csv` | nominal positions from the MAF |

Downstream read integration should use `TileConfiguration.joint_ref.txt`: transcripts are placed from the ref-round
tiles, on the same canvas as the ref DAPI and protein mosaics.

## Validation (GBM001–016 and GBM019–021, October 2026)

These are self-consistency measures, not ground truth.

- **Nominal coordinates**: the `TileConfiguration.initial.txt` generated from the MAF equals the old pipeline's (step
  12) for 14 samples. GBM019 / GBM021, whose two rounds imaged different FOVs, agree with the old ref path (GBM019 up to
  one global shift); in GBM007 / GBM008 the old pipeline had removed 8 / 4 FOVs by hand, the rest agree.
- **One mosaic**: all 16 samples connect into a single component. Median cross-round residuals 0.18–0.37 px;
  about 1 px for GBM006–009, where the IF round is offset by about 1.5 FOVs so every cross-round edge is a half overlap,
  and the two rounds differ by about 0.1% in geometry within the field of view (left uncorrected).
- **No drift**: cross-round residuals at the edges of the tissue equal those in the centre.
- **Rotation**: GBM001/002 have about −1.35° between the rounds and align only with the automatic rotation correction;
  GBM003–009 and GBM015 have 26–58 mdeg, and their seams return to 0.15–0.38 px after correction.
- **Seam brightness**: FOV edges are darker than their centres, so the overlaps came out 5–10% dark. With the flat
  field and rounded blending, the relative brightness of the 488 / 647 seams of GBM001 / GBM006 goes from 0.91–0.92
  to 0.98–1.00.
- **Raw data**: reading the uint16 ref round in place instead of uint8 copies moves positions by a median ≤ 0.014 px
  (max ≤ 0.14 px).

The full workflow, the config keys and these checks are described in Chinese in
[`docs/joint_stitching_workflow.zh.md`](docs/joint_stitching_workflow.zh.md).

## Requirements

- A Python environment with `ashlar`, `networkx`, `numpy`, `pandas`, `scipy` and `scikit-image`. The wrappers
  `source` the file given by `--conda_sh` and run `conda activate ashlar`.
- Two helper scripts of Auto_starFinder (`01_upstream_pipeline/02_FovIntegration/`), in the same directory as these
  scripts. They are not part of this repository:
  - `p21_prepare_noRef_layout.py`: raw-round file layout (used by 31 and 33);
  - `p12_leica2Stitching_configuration.py`: MAF → nominal TileConfiguration (run by 31).
- Leica (MAF) stage positions only.
- The `#SBATCH` headers are for our cluster's partitions; change them, or run the wrappers with `bash`.

The scripts match Auto_starFinder as of October 2026. Its `main` branch has since changed these files (for example
`p21_prepare_noRef_layout.py` was replaced by `p11b_prepare_layout.py`, and the joint stitching was extended to three
rounds), so use them with the helper scripts of that time.

## Usage

Put the files of `stitching/` next to the two helper scripts (for example in an Auto_starFinder checkout), then:

```bash
bash stitching/31_ashlar_stitch_joint.sh --help          # joint solve: ref + IF TileConfigurations
bash stitching/32_ashlar_stitch_mosaic_joint.sh --help   # mosaics on the ref DAPI canvas
python stitching/p33_estimate_flat_field.py --help       # optional pooled flat fields for 32
```

In the pipeline the generator calls them from `batch_config.upstream.ini`:

```ini
run_ashlar_joint_stitch = true
run_ashlar_joint_mosaic = true
ashlar_joint_stitch_stitching_workdir = 31_joint_ref_IF
ashlar_joint_stitch_if_round = IF
ashlar_joint_stitch_ref_channel_token = ch03
ashlar_joint_stitch_if_channel_token = ch03
ashlar_joint_stitch_rotation_threshold_mdeg = 10
ashlar_joint_mosaic_channel_mode = LeicaIF
ashlar_joint_mosaic_input_config = TileConfiguration.joint_IF.txt
ashlar_joint_mosaic_tile_transform_json = joint_ref-IF_summary.json
ashlar_joint_mosaic_ref_input_config = TileConfiguration.joint_ref.txt
ashlar_joint_mosaic_flat_field = auto      ; none | auto | directory of profiles
cellreads_registration_if_dirname = 31_joint_ref_IF
cellreads_registered_tile_config = TileConfiguration.joint_ref.txt
```

## Provenance

Written by Xuanzhi Chen, 2026-10-04 to 2026-10-28, on the branches `feature/joint-stitching` and
`stitching-clustermap` of Auto_starFinder. When the first version was merged into Auto_starFinder `main` (2026-10-26),
p30–p32 were reformatted with black, with no code change. The files here are those of commit `0219ba1`.

## License

MIT, like Auto_starFinder; see [LICENSE](LICENSE).
