#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export LEAN_NUM_THREADS="${LEAN_NUM_THREADS:-4}"
lake build
lake env lean -DwarningAsError=true tests/Layout.lean
lake env lean -DwarningAsError=true tests/Axioms.lean
lake env leanchecker SafeTensors --verbose
