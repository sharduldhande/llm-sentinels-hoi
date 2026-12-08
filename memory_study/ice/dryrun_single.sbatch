#!/bin/bash
#SBATCH -p ice-cpu
#SBATCH -t 0:40:00
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -J epi-dry1
#SBATCH -o /path/to/epi/logs/dryrun-single-%j.log
# CPU dry run of the one-card jobs: two shards, gate on Mem0 at 4K, short then long conditions.
set -eu
source /path/to/epi/code/ice/env.sh
export N_SHARDS=2 GATE_CONFIG=$SINGLE_GATE_CONFIG MAIN_CONFIGS=$SHORT_CONFIGS,$LONG_CONFIGS
cd "$EPI_ICE_DIR/code"
$PY -u ice/dryrun.py
