#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 ]]; then
    echo "Usage: bash benchmark_spark_rf.sh WEATHER_MODEL PARQUET OUTPUT_DIR" >&2
    exit 2
fi

model_script=$1
dataset=$2
output_dir=$3
if [[ -n ${SLURM_CPUS_PER_TASK:-} ]] && (( SLURM_CPUS_PER_TASK < 8 )); then
    echo "This benchmark needs a Slurm allocation with at least 8 CPUs." >&2
    exit 2
fi
mkdir -p "$output_dir"
mkdir "$output_dir/per_run"

# Rotate the order so each configuration runs first once.
orders=("1 4 8" "4 8 1" "8 1 4")
for round in 1 2 3; do
    read -r -a cores_in_round <<< "${orders[round - 1]}"
    for cores in "${cores_in_round[@]}"; do
        printf 'Round %s, Spark local[%s]\n' "$round" "$cores"
        PYSPARK_SUBMIT_ARGS="--master local[$cores] --driver-memory 16g --conf spark.ui.enabled=false --conf spark.sql.adaptive.enabled=false --conf spark.default.parallelism=48 --conf spark.sql.shuffle.partitions=48 --conf spark.sql.files.minPartitionNum=12 pyspark-shell" \
            python -u -B "$model_script" "$dataset" --benchmark-rf \
            --metrics-out "$output_dir/per_run/round-${round}-cores-${cores}.csv"
    done
done

python -B - "$output_dir" <<'PY'
import csv
import math
from pathlib import Path
from statistics import median
import sys

output = Path(sys.argv[1])
rows = []
stages = ("load_seconds", "preprocessing_seconds", "training_seconds", "total_seconds")
invariants = (
    "shuffle_partitions", "input_partitions", "training_partitions", "input_rows",
    "training_rows", "num_trees", "max_depth", "feature_subset",
)
for round_number in (1, 2, 3):
    for cores in (1, 4, 8):
        path = output / "per_run" / f"round-{round_number}-cores-{cores}.csv"
        with path.open(newline="") as f:
            row, = list(csv.DictReader(f))
        if row["master"] != f"local[{cores}]" or row["shuffle_partitions"] != "48":
            raise ValueError(f"Unexpected Spark configuration in {path}: {row}")
        timing = {stage: float(row[stage]) for stage in stages}
        if not all(math.isfinite(value) and value > 0 for value in timing.values()):
            raise ValueError(f"Invalid timing in {path}: {timing}")
        if not math.isclose(sum(timing[s] for s in stages[:-1]), timing["total_seconds"]):
            raise ValueError(f"Stage times do not add up in {path}: {timing}")
        rows.append({"round": round_number, "cores": cores, **row})

if len({tuple(row[key] for key in invariants) for row in rows}) != 1:
    raise ValueError("The run counts, partition counts, or RF settings varied across configurations.")

with (output / "spark_rf_scaling_runs.csv").open("x", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

summary = []
for cores in (1, 4, 8):
    runs = [row for row in rows if row["cores"] == cores]
    totals = [float(row["total_seconds"]) for row in runs]
    summary.append({
        "cores": cores, "shuffle_partitions": 48, "repetitions": len(runs),
        **{f"median_{stage}": median(float(row[stage]) for row in runs) for stage in stages},
        "min_total_seconds": min(totals), "max_total_seconds": max(totals),
    })
for row in summary:
    row["speedup_vs_one_core"] = summary[0]["median_total_seconds"] / row["median_total_seconds"]
with (output / "spark_rf_scaling_summary.csv").open("x", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(summary[0]))
    writer.writeheader()
    writer.writerows(summary)
print(f"Completed {len(rows)} benchmark runs and saved all timing summaries.")
PY
