#!/bin/bash
#SBATCH --job-name=flight-scaling-large
#SBATCH --account=ds7200-apt4c
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:30:00
#SBATCH --output=scaling_large_%j.log

# Cores experiment on a larger dataset: November stacked 24 times (about 13.9M rows).
# At 0.58M rows the job is too small for more than ~4 cores to help; here there is enough work to show it.
# Usage: sbatch src/run_benchmarks_large.sbatch data/processed/flights.parquet
module load pyspark/4.2.0-py3.14
DATA=${1:?path to flights.parquet}
OUT=results/scaling_large_${SLURM_JOB_ID}.csv
mkdir -p results

for c in 1 2 4 8 16; do
  python src/benchmark.py $DATA --results $OUT --driver-memory 48g --cores $c --replicate 24 --label cores_large
done
