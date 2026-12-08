#!/bin/bash
#SBATCH -p ice-cpu
#SBATCH -t 0:30:00
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -J epi-dry-mg
#SBATCH -o /path/to/epi/logs/dryrun-medgemma-%j.log
set -eu
source /path/to/epi/code/ice/env_medgemma.sh
export EXPECT_ROWS=445
cd "$EPI_ICE_DIR/code"
$PY -u ice/dryrun.py
