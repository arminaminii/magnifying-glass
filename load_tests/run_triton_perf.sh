#!/usr/bin/env bash
set -euo pipefail

TRITON_URL="${TRITON_URL:-localhost:8001}"
MODELS=("trufor" "doctamper_adcd" "safire" "universal_fake_detect" "ai_glyph_01")

for m in "${MODELS[@]}"; do
  echo "=== Benchmarking Triton model: ${m} ==="
  perf_analyzer -m "${m}" \
    -u "${TRITON_URL}" \
    -i grpc \
    --concurrency-range 1:8:2 \
    --measurement-interval 5000 \
    --percentile 95
done
