# Changelog

## 0.1.0 (2026-12-01)

First release as a Python package. The algorithms are those of steps 30–33 of Auto_starFinder (my branch
`stitching-clustermap`, commit `0219ba1`, 2026-10-28), moved into modules with their numerical code unchanged; on real
data the package writes the same files as those scripts (see [docs/validation.md](docs/validation.md)).

Changes against the pipeline scripts:

- One command line, `jointstitch` with `nominal`, `mst`, `joint`, `mosaic`, `mosaic-joint` and `flatfield`, instead of
  the scripts `p30`–`p33`, `p12` and the Slurm wrappers `30`–`32`. Options are spelled with dashes and take explicit
  paths instead of the pipeline's project / registration folder conventions.
- The nominal positions are computed in `jointstitch.maf`; step 31 no longer calls the step-12 script on placeholder
  files. Position *k* is still MAF point `position_offset + k`.
- The scripts loaded each other by file path (`importlib`); the package uses normal imports.
- `mosaic-joint` replaces the shell loop of step 32 (reference DAPI + every channel of a channel mode). A relative
  flat-field directory is taken relative to the working directory (step 32: relative to the stitching folder).
- The layout plots of the nominal positions are optional (`--plot-layout`) and written at 150 dpi.
- Errors raise exceptions instead of exiting; messages go through `logging`.
- Rounded blending is applied only while mosaics are written by `mosaic` / `mosaic-joint`, instead of patching ASHLAR
  for the whole process; `mst` mosaics keep ASHLAR's own blending, as step 30 did.
- Fix: `--flat-field auto` together with `--input-dir` and `--channel-from/--channel-to` estimates the profile from the
  replaced channel (step 32 used the channel named in the TileConfiguration).
- Removed the unused `--rotate_positions` option of step 30.
