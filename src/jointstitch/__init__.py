"""jointstitch: joint ASHLAR stitching of a reference round and an immunofluorescence round.

The reference sequencing round and the IF round of an in situ sequencing experiment are
stitched in one solve, so their tile positions share one coordinate frame. Modules:

- :mod:`jointstitch.maf`: nominal tile positions from a Leica MAF
- :mod:`jointstitch.mst`: MST edge selection + robust global least squares; one-round stitching
- :mod:`jointstitch.joint`: joint ref + IF stitching with rotation correction
- :mod:`jointstitch.mosaic`: mosaics at given positions (canvas, tile transform, flat field)
- :mod:`jointstitch.flatfield`: flat-field estimation and correction

The modules that use ashlar are imported on demand.
"""

__version__ = "0.1.0"
