#!/usr/bin/env bash
# Base scenario: 10 seeds x 1M years, 2 at a time. One run peaks at
# about 550 MB and the shared server has about 1.5 GB free, so two
# runs side by side stay safely under the limit.
# Writes one log and one JSON manifest per seed. The manifest records
# machine specs only (no hostname or username) so it is safe to commit.
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate

# One thread per process: the server is shared, and the parallelism
# comes from running seeds side by side.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

mkdir -p outputs/logs outputs/runs
export SPECS="$(uname -s) $(uname -r), $(nproc) cores, Python $(python -c 'import platform; print(platform.python_version())')"
# Fingerprint of the simulator code, so each result ties to exact code.
export CODE_SHA="$(sha256sum src/simulate_losses.py | cut -c1-12)"

run_seed() {
    seed=$1
    tag="base_s${seed}"
    log="outputs/logs/${tag}.txt"
    started="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    python src/simulate_losses.py --years 1000000 --chunk 5000 \
        --seed "$seed" --tag "$tag" > "$log" 2>&1
    peak_mb="$(grep 'peak memory' "$log" | awk '{print $3}')"
    run_s="$(grep 'total run time' "$log" | awk '{print $4}' | tr -d 's')"
    printf '{"tag": "%s", "seed": %s, "years": 1000000, "started_utc": "%s", "machine": "%s", "code_sha256": "%s", "peak_memory_mb": %s, "run_seconds": %s}\n' \
        "$tag" "$seed" "$started" "$SPECS" "$CODE_SHA" "$peak_mb" "$run_s" \
        > "outputs/runs/${tag}.json"
    echo "done $tag  peak ${peak_mb} MB  ${run_s}s"
}
export -f run_seed

seq 2027 2036 | xargs -P 2 -I{} bash -c 'run_seed {}'
echo "all 10 seeds finished"