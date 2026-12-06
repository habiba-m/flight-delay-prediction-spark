#!/bin/bash
#SBATCH --job-name=flight-scaling
#SBATCH --account=ds7200-apt4c
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=scaling_%j.log

# Usage: sbatch src/run_benchmarks.sbatch Data/processed/flights.parquet
# One node, 16 cores. "Cores" experiments use local[N] with N <= 16, so every run shares the same hardware.
module load pyspark/4.2.0-py3.14
DATA=${1:?path to flights.parquet}
OUT=results/scaling_${SLURM_JOB_ID}.csv
mkdir -p results
B="python src/benchmark.py $DATA --results $OUT --driver-memory 48g"

# 1. cores (everything else fixed)
for c in 1 2 4 8 16; do $B --cores $c --label cores; done
# 2. shuffle partitions (16 cores)
for s in 8 32 100 200 800; do $B --cores 16 --shuffle-partitions $s --label shuffle_partitions; done
# 3. repartitioning after read (16 cores)
for r in 0 4 16 64 256; do $B --cores 16 --repartition $r --label repartition; done
# 4. data size: stack the data K times (swap for real months once you have them)
for k in 1 2 4 8 12; do $B --cores 16 --replicate $k --label data_size; done
# 5. CSV vs Parquet (16 cores)
for f in parquet csv; do $B --cores 16 --format $f --label format; done
