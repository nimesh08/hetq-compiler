"""Tests for ParallelBenchmarkRunner, figure generation, and CLI subcommands."""

from __future__ import annotations

import json
from pathlib import Path

from hetq.benchmarks.parallel_runner import ParallelBenchmarkRunner
from hetq.cli import main as cli_main


def test_parallel_benchmark_runner_and_eight_figures(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    examples_dir = repo_root / "examples"
    out_dir = tmp_path / "bench_results"

    runner = ParallelBenchmarkRunner(max_workers=4)
    payload = runner.run_all(
        qasmbench_dir=examples_dir,
        output_dir=out_dir,
        generate_figures=True,
    )

    assert payload["metadata"]["num_workloads"] >= 6
    assert (out_dir / "benchmark_results.json").exists()
    assert (out_dir / "benchmark_summary.csv").exists()
    assert (out_dir / "BENCHMARK_REPORT.md").exists()

    fig_dir = out_dir / "figures"
    for idx in range(1, 9):
        matches_svg = list(fig_dir.glob(f"fig{idx}_*.svg"))
        matches_png = list(fig_dir.glob(f"fig{idx}_*.png"))
        assert len(matches_svg) == 1
        assert len(matches_png) == 1


def test_cli_compile_and_visualize(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    qft_path = repo_root / "examples" / "sample_qft_n8.qasm"
    compiled_json = tmp_path / "compiled_qft.json"
    html_out = tmp_path / "vis.html"

    rc1 = cli_main(
        [
            "compile",
            str(qft_path),
            "--baseline",
            "active_heterogeneous_hetq",
            "--noise-mode",
            "adaptive_heterogeneous_qec",
            "--output",
            str(compiled_json),
        ]
    )
    assert rc1 == 0
    assert compiled_json.exists()
    data = json.loads(compiled_json.read_text(encoding="utf-8"))
    assert data["simulation"]["num_logical_qubits"] == 8

    rc2 = cli_main(
        [
            "visualize",
            "--qasm-file",
            str(qft_path),
            "--output",
            str(html_out),
        ]
    )
    assert rc2 == 0
    assert html_out.exists()
    html_text = html_out.read_text(encoding="utf-8")
    assert "Interactive Quantum State" in html_text
    assert "RSA-2048" in html_text


def test_all_3264_benchmark_rows_strict_monotonicity_and_non_unity_noisy_fidelity():
    """Verify every one of the 3,264 rows in results/benchmark_summary.csv obeys strict 4-mode monotonicity and never reaches 1.0 under noise."""
    import csv

    repo_root = Path(__file__).resolve().parents[1]
    csv_path = repo_root / "results" / "benchmark_summary.csv"
    assert csv_path.exists()

    with csv_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    assert len(rows) == 3264
    groups: dict[tuple[str, str], dict[str, float]] = {}
    for row in rows:
        key = (row["circuit_name"], row["baseline"])
        mode = row["noise_mode"]
        fid = float(row["logical_survival_fidelity"])
        groups.setdefault(key, {})[mode] = fid
        if mode != "noiseless":
            assert fid < 1.0 - 1e-12, f"Noisy run {key} ({mode}) reached unity: {fid}"

    assert len(groups) == 816
    for key, mode_fids in groups.items():
        f_ideal = mode_fids["noiseless"]
        f_adapt = mode_fids["adaptive_heterogeneous_qec"]
        f_fixed = mode_fids["fixed_uniform_qec"]
        f_raw = mode_fids["physical_noise_no_qec"]
        assert f_ideal == 1.0
        assert f_ideal > f_adapt > f_fixed > f_raw > 0.0, f"Monotonicity violation on {key}: {mode_fids}"

