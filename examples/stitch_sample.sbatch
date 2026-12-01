#!/bin/bash
#SBATCH -J jointstitch
#SBATCH -c 16
#SBATCH -t 24:00:00
#SBATCH -o jointstitch_%x_%j.out
# Joint stitching and all mosaics of one sample on a Slurm cluster.
#   sbatch stitch_sample.sbatch <data dir with round001/ and IF/> <MAF> <position offset> <output dir>
# Mosaics of large samples need much memory (the lab pipeline used 512 GB nodes for them); split the two steps
# into separate jobs with different resources if needed.
set -euo pipefail
DATA=$1 MAF=$2 OFFSET=$3 OUT=$4

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate jointstitch   # sets JAVA_HOME for ASHLAR's pyjnius

jointstitch joint --ref-round "$DATA/round001" --if-round "$DATA/IF" \
    --maf "$MAF" --position-offset "$OFFSET" --output-dir "$OUT"

jointstitch mosaic-joint --joint-dir "$OUT" --ref-round "$DATA/round001" --if-round "$DATA/IF" \
    --channel-mode LeicaIF --flat-field auto --output-format uint8 --slices 10,20,30
