# Algorithm

## Idea

**The reference round defines one coordinate frame, and the IF round is stitched into it in the same solve.**

In an in situ sequencing experiment (STARmap / STATES), the reference sequencing round and the immunofluorescence
(IF) round image the same tissue at the same nominal stage positions, but the slide is remounted between rounds, so
the IF tiles are shifted and slightly rotated relative to the reference tiles. The usual approach stitches each round
separately and then registers the IF round to the reference, tile by tile or as a whole mosaic. Here all reference
and IF tiles go into one ASHLAR problem:

- reference–reference edges (neighbouring tiles of the reference round),
- IF–IF edges (neighbouring tiles of the IF round),
- reference|IF edges (a reference tile and an IF tile that image the same place).

Solving all positions at once gives two TileConfigurations in one frame. The IF→reference offset of a tile is
the difference of its two positions, so no separate per-tile registration and no mosaic-to-mosaic transform are
needed, and reads (placed with the reference tiles), the reference DAPI and every protein channel line up pixel for
pixel.

| Usual path | Replaced by |
|---|---|
| per-tile IF→reference registration, then moved tile positions | the cross-round edges and the per-tile offset table |
| IF self-stitching + one transform of the whole IF mosaic | the coarse offset and the joint solve |
| independent IF stitching (display only) | the IF–IF edges |

## Edge registration and positions (`MSTEdgeAligner`)

ASHLAR's `EdgeAligner` registers every pair of neighbouring tiles and keeps edges below one global error threshold.
`MSTEdgeAligner` drops the threshold:

1. Every neighbour edge is registered (phase correlation after a LoG whitening filter, `filter_sigma`).
2. **Shift check.** An edge is suspect if its shift exceeds `max_shift` or deviates from the robust shift
   distribution of its group by more than `shift_outlier_sigma` robust sigmas. Groups are the edge direction
   (horizontal / vertical) and, in joint stitching, the round pair (`ref-H`, `ref-V`, `IF-H`, `IF-V`, `ref|IF`).
   Shifts are oriented along the main axis, so systematic stage errors share a sign.
3. **Loop rescue.** A suspect edge is accepted again if it closes its loops: a robust least-squares fit over all
   edges within `max_shift` keeps it and it is not a bridge. Real stage jumps are loop-consistent; failed
   registrations are not.
4. **Connectivity.** Kruskal's minimum spanning tree over the edge errors checks that all tiles are connected.
   A tile reachable only through suspect edges is connected by its lowest-error suspect edge, with the shift replaced
   by the typical shift of its direction (trust the stage).
5. **Global LSQ.** Final positions come from a weighted least-squares fit over all accepted edges (weight = the
   normalised cross-correlation `exp(-error)`; fallback edges get a tiny weight), dropping the worst non-bridge edge
   while its residual exceeds `lsq_max_residual_px` (3 px). Dropping only non-bridges never disconnects a tile.

## Joint stitching (`jointstitch joint`)

1. **Read.** The maximum projections of the N reference tiles and N IF tiles imaged in both rounds; positions present
   in only one round are reported and left out. Nominal positions come from the MAF (position *k* is stage point
   `position_offset + k`). Tiles are read once and cached for every pass.
2. **Coarse offset.** Both rounds are laid out at their nominal positions in mosaics 16 times smaller; an FFT
   cross-correlation gives the global offset D of the IF round. D only has to put each IF tile over the reference
   tiles it images, to within a few tens of pixels.
3. **Joint solve (pass 1).** All 2N tiles go to `MSTEdgeAligner` with the round of each tile as its group; the
   IF tiles start at nominal + D.
4. **Rotation estimate.** From the pass-1 edges, the positions of each round are solved from its own edges alone
   (P for the reference, Q for IF), and a similarity `z_ref = a·z_IF + b` (z = x + i·y) is fitted robustly to the
   trusted cross-round edges. P and Q come from the unrotated tiles of pass 1: joint positions are already pulled
   towards each other and would underestimate the rotation.
5. **Rotation correction.** If |arg a| exceeds `rotation_threshold_mdeg` (10 mdeg), every IF tile is resampled about
   its centre by `z → a·z` (linear interpolation; pixels without data are 0, which ASHLAR's blending treats as "keep
   the mosaic") and the joint solve is repeated, until the estimate changes by less than 1 mdeg (at most 3 passes).
   Tile translations alone cannot represent a rotation: a small one is spread over every seam, a large one (a
   remounted slide, more than 1°) makes the cross-round matching fail.

## Mosaics (`jointstitch mosaic`, `mosaic-joint`)

Mosaics are assembled at the solved positions without further registration:

- the reference DAPI with `TileConfiguration.joint_ref.txt`;
- every IF channel with `TileConfiguration.joint_IF.txt`, each tile resampled by the IF tile transform recorded in
  `joint_ref-IF_summary.json` (if the rotation was corrected), on the canvas of the reference positions: same origin
  and size as the reference DAPI mosaic, IF outside it cropped.

Drawing the IF configuration on its own canvas instead puts its origin at its own minimum; then
`ref canvas px = IF canvas px + if_canvas_to_ref_canvas_yx` (in the summary).

### Seams and flat field

Tile edges are darker than their centres (on the 488 / 647 channels a steep dark band along the top and left
edges, corners about 0.8 of the centre). The overlaps are exactly two tiles' edges, so stitched seams come out
5–10% dark. Two fixes:

- **Flat field.** Every tile is divided by a smooth illumination profile (mean 1) in raw sensor orientation, before
  the rotation and the tile transform, and converted back to its integer type. `auto` estimates the profile per
  channel from the tiles of the run (mean of the maximum projections, Gaussian σ = 64 px); `jointstitch flatfield`
  pools many samples, which averages out the tissue. The profile shape was the same across GBM001–022, and pooled
  profiles corrected as well as per-sample ones.
- **Rounded blending.** ASHLAR writes its float blend of overlapping tiles back into the integer mosaic by
  truncation, which darkens every blended pixel by half a count on average: about 3% in dim uint8 channels. The
  mosaic commands round instead.

With both, the relative brightness of the 488 / 647 seams of GBM001 / GBM006 went from 0.91–0.92 to 0.98–1.00.

## Limits

- Samples without a reference round cannot use the joint path.
- Nominal positions are read from Leica MAF files only.
- The robust LSQ removes only non-bridge edges and cannot disconnect tiles. If the model is wrong (for example a
  large rotation that was not corrected), it can remove the cross-round edges wholesale; check `lsq_removed` of
  `ref|IF` in the summary.
- All quality numbers are self-consistency measures (residuals of the solve), not ground truth.
