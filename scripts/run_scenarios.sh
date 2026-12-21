#!/usr/bin/env bash
# Scenario runs, 2 at a time (about 550 MB each on a ~1.5 GB server).
# Every scenario uses seed 2027, the same seed as base_s2027, so the
# differences come from the assumption and not from random noise
# (common random numbers). The uncapped case runs as 10 separate
# batches to show how unstable a tail with no cap is.
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p outputs/logs

run() {
    tag=$1; shift
    python src/simulate_losses.py --seed 2027 --chunk 5000 --tag "$tag" "$@" \
        > "outputs/logs/$tag.txt" 2>&1
    echo "done $tag"
}
export -f run

# tag, then arguments. A later --seed overrides the default 2027.
xargs -P 2 -L 1 bash -c 'run "$@"' _ <<'EOF'
cap_1m        --years 1000000 --cap 1e6
cap_5m        --years 1000000 --cap 5e6
cap_10m       --years 1000000 --cap 1e7
cap_50m       --years 1000000 --cap 5e7
xi_low        --years 1000000 --xi 0.69
xi_high       --years 1000000 --xi 0.95
infl_arima    --years 1000000 --sev-factor 1.025
infl_p95      --years 1000000 --sev-factor 1.068
infl_p99      --years 1000000 --sev-factor 1.0872
paid_only     --years 1000000 --freq-factor 0.733
uncapped_b01  --years 100000 --cap inf --seed 3001
uncapped_b02  --years 100000 --cap inf --seed 3002
uncapped_b03  --years 100000 --cap inf --seed 3003
uncapped_b04  --years 100000 --cap inf --seed 3004
uncapped_b05  --years 100000 --cap inf --seed 3005
uncapped_b06  --years 100000 --cap inf --seed 3006
uncapped_b07  --years 100000 --cap inf --seed 3007
uncapped_b08  --years 100000 --cap inf --seed 3008
uncapped_b09  --years 100000 --cap inf --seed 3009
uncapped_b10  --years 100000 --cap inf --seed 3010
EOF
echo "all scenarios finished"
