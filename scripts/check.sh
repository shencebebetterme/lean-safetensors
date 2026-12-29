#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if (( $# > 1 )) || [[ ${1:-} != "" && $1 != "--lean" && $1 != "--all" ]]; then
  printf 'Usage: %s [--lean|--all]\n' "$0" >&2
  exit 2
fi
export LEAN_NUM_THREADS="${LEAN_NUM_THREADS:-4}"
lake build
lake env lean -DwarningAsError=true tests/Layout.lean
lake env lean -DwarningAsError=true tests/AWQ.lean
lake env lean -DwarningAsError=true tests/BF16.lean
lake env lean -DwarningAsError=true tests/Axioms.lean
lake env leanchecker SafeTensors Main AwqCheck Bf16Check --verbose
if [[ ${1:-} != "--lean" ]]; then
  python3 tests/cli.py
  python3 tests/index.py
  python3 tests/hub.py
  python3 tests/certificates.py
  python3 -S tests/qwen_excerpt.py
  python3 -S tests/int8_excerpt.py
  python3 -S tests/ties.py
  python3 examples/demo.py
fi
if [[ ${1:-} == "--all" ]]; then
  python3 tests/differential.py
  python3 tests/rows.py
  python3 tests/shard_writer.py
  python3 tests/awq.py
  python3 tests/awq_group.py
  python3 tests/awq_matrix.py
  python3 tests/bf16.py
  python3 tests/int8.py
  python3 -S tests/int8_block.py
  python3 tests/qwen_layer.py
  python3 tests/reports.py
  python3 tests/greedy.py
  python3 tests/qwen_generation.py
  python3 tests/qwen_answers.py
  python3 tests/qwen_impact.py
  python3 tests/qwen_public.py
fi
