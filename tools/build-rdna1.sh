#!/usr/bin/env bash
# Build Pyroclast for RDNA 1 (gfx1010) with the Qwen4 kernel set.
# Usage:
#   export PYROCLAST_ROCM=/path/to/rocm-sdk-with-llvm-bin-clang++
#   ./tools/build-rdna1.sh
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -z "${PYROCLAST_ROCM:-}" ]; then
  echo "Set PYROCLAST_ROCM to a ROCm SDK with llvm/bin/clang++ and lib/libamdhip64.so" >&2
  exit 1
fi
export PYROCLAST_CHIPS=gfx1010
export PYROCLAST_KERNELS="probe,qwen4,qwen4k,qwen4k3,qwen4km,qwen4i,qwen4a,qwen4g,qwen4f"
cargo build --release
echo "Built target/release/pyroclast for gfx1010 (Qwen4 kernels)"
