#!/usr/bin/env bash
# ==============================================================================
# HetQ High-Core VPS Automated Setup, Verification & Full-Scale Benchmark Script
# Target OS: Ubuntu 22.04 / 24.04 LTS (x86_64 or ARM64, 16-192 vCPUs)
# ==============================================================================
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

VCPUS="$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 8)"
MEM_GB="$(free -g 2>/dev/null | awk '/^Mem:/{print $2}' || echo 32)"

echo "=============================================================================="
echo "HetQ VPS Automation Runner"
echo "Repository : $REPO_DIR"
echo "Host vCPUs : $VCPUS"
echo "Host RAM   : ${MEM_GB} GB"
echo "=============================================================================="

# 1. Create and activate virtual environment (install system packages only if needed)
if [ ! -d ".venv" ]; then
    if command -v apt-get >/dev/null 2>&1; then
        if [ "$(id -u)" -eq 0 ]; then
            apt-get update -y && apt-get install -y python3 python3-venv python3-pip git build-essential
        elif sudo -n true 2>/dev/null; then
            sudo apt-get update -y && sudo apt-get install -y python3 python3-venv python3-pip git build-essential
        fi
    fi
    python3 -m venv .venv
    # shellcheck disable=SC1091
    source .venv/bin/activate
    python -m pip install --upgrade pip wheel setuptools
    python -m pip install -e ".[dev]"
else
    # shellcheck disable=SC1091
    source .venv/bin/activate
fi

# 2. Run Dual-Mode Benchmarks, Unrolled Qiskit DAG Sweep & Macro-Multiplier Convergence Sweep
echo "------------------------------------------------------------------------------"
echo "[1/3] Running Full Parallel Dual-Mode Benchmarks across $VCPUS workers..."
echo "------------------------------------------------------------------------------"
python scripts/run_dual_mode_benchmarks.py --workers "$VCPUS" --full-macro-dag

# 3. Run full 61-test Pytest Verification Suite
echo "------------------------------------------------------------------------------"
echo "[2/3] Running Pytest Verification Suite..."
echo "------------------------------------------------------------------------------"
pytest -n 16 -v

# 4. Archive results for instant download
echo "------------------------------------------------------------------------------"
echo "[3/3] Packaging results/ into hetq_vps_benchmark_results.tar.gz..."
echo "------------------------------------------------------------------------------"
tar -czf hetq_vps_benchmark_results.tar.gz results/
echo "DONE! Archive ready at: $REPO_DIR/hetq_vps_benchmark_results.tar.gz"
