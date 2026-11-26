"""Command-Line Interface for the Heterogeneous Quantum Compiler and Simulator (`hetq`).

Supports five primary subcommands:
1. `hetq compile <qasm_file> --baseline active_heterogeneous_hetq --noise-mode adaptive_heterogeneous_qec`
2. `hetq simulate <qasm_file> --baseline active_heterogeneous_hetq --noise-mode adaptive_heterogeneous_qec`
3. `hetq benchmark --qasmbench-dir benchmarks/qasmbench_data --workers auto --export-report --generate-figures`
4. `hetq visualize --output results/quantum_state_visualizer.html`
5. `hetq ui --port 8080` (Interactive Web UI with `.qasm` file upload and 6-chip hardware comparison)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import List, Optional

from hetq.benchmarks.parallel_runner import ParallelBenchmarkRunner
from hetq.compiler.pipeline import HeterogeneousQuantumCompiler
from hetq.config import (
    ArchitectureBaseline,
    HardwareArchitectureConfig,
    NoiseAndQECMode,
)
from hetq.simulator.resource_and_noise_simulator import ResourceAndNoiseSimulator
from hetq.studio.server import export_standalone_studio_html, serve_studio
from hetq.visualizer.state_and_dag_visualizer import (
    QuantumStateAndDAGVisualizer,
    generate_interactive_visualizer_html,
)


def _parse_workers(value: str) -> int:
    """Parse worker count from CLI ('auto' or positive integer)."""
    if str(value).strip().lower() == "auto":
        return os.cpu_count() or 4
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("--workers must be >= 1 or 'auto'")
    return parsed


def _add_single_circuit_args(subparser: argparse.ArgumentParser) -> None:
    subparser.add_argument(
        "qasm_file",
        type=str,
        help="Path to the input .qasm file",
    )
    subparser.add_argument(
        "--baseline",
        type=str,
        default=ArchitectureBaseline.ACTIVE_HETEROGENEOUS_PIM.value,
        choices=[b.value for b in ArchitectureBaseline],
        help="Target hardware architecture baseline",
    )
    subparser.add_argument(
        "--noise-mode",
        type=str,
        default=NoiseAndQECMode.ADAPTIVE_HETEROGENEOUS_QEC.value,
        choices=[m.value for m in NoiseAndQECMode],
        help="Noise and QEC simulation mode",
    )
    subparser.add_argument(
        "--target-error",
        type=float,
        default=0.01,
        help="Target total circuit logical failure budget (default: 0.01)",
    )
    subparser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional path to save compiled schedule and simulation metrics JSON",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hetq",
        description="Heterogeneous Quantum Compiler & Simulator (hetq)",
    )
    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    # Subcommand 1: compile
    compile_parser = subparsers.add_parser(
        "compile",
        help="Compile and simulate a single OpenQASM 2.0/3.0 circuit",
    )
    _add_single_circuit_args(compile_parser)

    # Subcommand 2: simulate
    sim_parser = subparsers.add_parser(
        "simulate",
        help="Simulate a single OpenQASM 2.0/3.0 circuit across 4 noise/QEC modes and baseline hardware",
    )
    _add_single_circuit_args(sim_parser)

    # Subcommand 3: benchmark
    bench_parser = subparsers.add_parser(
        "benchmark",
        help="Run parallel QASMBench + utility-scale FTQC benchmark suite",
    )
    bench_parser.add_argument(
        "--qasmbench-dir",
        type=str,
        default="benchmarks/qasmbench_data",
        help="Path to QASMBench root directory (or fallback examples directory)",
    )
    bench_parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Directory to write benchmark results, reports, and figures",
    )
    bench_parser.add_argument(
        "--workers",
        type=_parse_workers,
        default=os.cpu_count() or 4,
        help="Number of parallel worker processes (integer or 'auto', e.g. 192)",
    )
    bench_parser.add_argument(
        "--export-report",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Export JSON, CSV, and Markdown benchmark reports",
    )
    bench_parser.add_argument(
        "--generate-figures",
        action="store_true",
        default=False,
        help="Generate all 8 benchmark diagnostic figures (.svg and .png)",
    )

    # Subcommand 4: visualize
    vis_parser = subparsers.add_parser(
        "visualize",
        help="Generate interactive HTML quantum state, DAG schedule & 6-chip comparison visualizer",
    )
    vis_parser.add_argument(
        "--qasm-file",
        type=str,
        default=None,
        help="Optional input .qasm file to visualize",
    )
    vis_parser.add_argument(
        "--output",
        type=str,
        default="results/quantum_state_visualizer.html",
        help="Output HTML file path",
    )

    # Subcommand 5: ui
    ui_parser = subparsers.add_parser(
        "ui",
        help="Launch interactive HetQ Compiler Studio Web UI (or legacy visualizer with --legacy)",
    )
    ui_parser.add_argument(
        "--port",
        type=int,
        default=8080,
        help="Local HTTP port for the interactive UI (default: 8080)",
    )
    ui_parser.add_argument(
        "--html-path",
        type=str,
        default="results/quantum_state_visualizer.html",
        help="Path to the legacy visualizer HTML file (used when --legacy is set)",
    )
    ui_parser.add_argument(
        "--legacy",
        action="store_true",
        default=False,
        help="Serve the legacy single-page state visualizer instead of HetQ Compiler Studio",
    )
    ui_parser.add_argument(
        "--no-browser",
        action="store_true",
        default=False,
        help="Do not automatically open the web browser on launch",
    )

    # Subcommand 6: studio
    studio_parser = subparsers.add_parser(
        "studio",
        help="Launch HetQ Compiler Studio IDE Web UI (custom circuits, A/B diff, all 4 passes, 6 chips)",
    )
    studio_parser.add_argument(
        "--port",
        type=int,
        default=8080,
        help="Preferred local HTTP port (auto-increments if busy; default: 8080)",
    )
    studio_parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Bind host address (default: 127.0.0.1)",
    )
    studio_parser.add_argument(
        "--no-browser",
        action="store_true",
        default=False,
        help="Do not automatically open the web browser on launch",
    )
    studio_parser.add_argument(
        "--export-html",
        type=str,
        default=None,
        help="Export standalone offline Studio HTML snapshot to the given path and exit",
    )

    # Subcommand 7: doctor
    subparsers.add_parser(
        "doctor",
        help="Verify HetQ installation, dependencies, and compiler pipeline health",
    )

    return parser


def _serve_interactive_ui(html_path: Path, port: int, open_browser: bool = True) -> int:
    """Start local HTTP server serving the interactive HTML UI and `/api/compile` endpoint."""
    if not html_path.exists():
        generate_interactive_visualizer_html(output_path=html_path)

    config = HardwareArchitectureConfig()
    visualizer = QuantumStateAndDAGVisualizer(config=config)

    class HetQUIRequestHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path in ("/", "/index.html", "/quantum_state_visualizer.html"):
                content = html_path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self) -> None:  # noqa: N802
            if self.path == "/api/compile":
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    raw_body = self.rfile.read(length).decode("utf-8")
                    req = json.loads(raw_body)
                    qasm_text = req.get("qasm_text") or req.get("qasm") or ""
                    name = req.get("name", "Uploaded_Circuit")
                    with tempfile.NamedTemporaryFile(
                        mode="w", suffix=".qasm", delete=False, encoding="utf-8"
                    ) as tmp:
                        tmp.write(qasm_text)
                        tmp_path = Path(tmp.name)
                    try:
                        report = visualizer.compiler.compile_qasm_file(tmp_path, name=name)
                        payload = visualizer._serialize_report_for_ui(report)
                    finally:
                        tmp_path.unlink(missing_ok=True)
                    resp_bytes = json.dumps(payload).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Length", str(len(resp_bytes)))
                    self.end_headers()
                    self.wfile.write(resp_bytes)
                except Exception as exc:
                    err_bytes = json.dumps({"error": str(exc)}).encode("utf-8")
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Length", str(len(err_bytes)))
                    self.end_headers()
                    self.wfile.write(err_bytes)
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

    server = HTTPServer(("127.0.0.1", port), HetQUIRequestHandler)
    url = f"http://127.0.0.1:{port}"
    print(f"HetQ Interactive UI running at {url} (Press Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    effective_argv = list(sys.argv[1:] if argv is None else argv)
    if not effective_argv:
        effective_argv = ["studio"]
    parser = _build_parser()
    args = parser.parse_args(effective_argv)

    if args.subcommand in ("compile", "simulate"):
        config = HardwareArchitectureConfig(
            target_total_logical_error=args.target_error,
        )
        baseline_enum = ArchitectureBaseline(args.baseline)
        compiler = HeterogeneousQuantumCompiler(config=config)
        report = compiler.compile_qasm_file(
            args.qasm_file,
            baseline=baseline_enum,
        )
        simulator = ResourceAndNoiseSimulator(config=config)
        sim_result = simulator.simulate_baseline(
            parsed_dag=report.parsed_dag,
            baseline=baseline_enum,
            noise_mode=NoiseAndQECMode(args.noise_mode),
        )
        all_modes = simulator.simulate_all_four_modes(
            parsed_dag=report.parsed_dag,
            baseline=baseline_enum,
        )

        comp_summary = report.summary_dict()
        comp_summary["surface_code_distance"] = sim_result.code_distance
        comp_summary["total_physical_qubits"] = sim_result.total_physical_qubits
        comp_summary["total_wall_clock_time_us"] = round(float(sim_result.wall_clock_time_us), 3)
        comp_summary["total_wall_clock_seconds"] = round(float(sim_result.wall_clock_seconds), 6)
        comp_summary["wall_clock_days"] = round(float(sim_result.wall_clock_seconds) / 86400.0, 6)
        comp_summary["estimated_survival_fidelity"] = round(
            float(sim_result.logical_survival_fidelity), 6
        )
        payload = {
            "compilation": comp_summary,
            "simulation": sim_result.to_dict(),
            "four_mode_fidelities": {
                m.value: r.selected_fidelity for m, r in all_modes.items()
            },
        }
        if args.output:
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(json.dumps(payload, indent=2))
        return 0

    if args.subcommand == "benchmark":
        runner = ParallelBenchmarkRunner(max_workers=args.workers)
        payload = runner.run_all(
            qasmbench_dir=args.qasmbench_dir,
            output_dir=args.output_dir,
            export_report=args.export_report,
            generate_figures=args.generate_figures,
        )
        print(json.dumps(payload["metadata"], indent=2))
        return 0

    if args.subcommand == "visualize":
        html_path = generate_interactive_visualizer_html(
            output_path=args.output,
            qasm_file=args.qasm_file,
        )
        print(json.dumps({"status": "completed", "html_path": str(html_path)}, indent=2))
        return 0

    if args.subcommand == "ui":
        if getattr(args, "legacy", False):
            return _serve_interactive_ui(
                html_path=Path(args.html_path),
                port=args.port,
                open_browser=not args.no_browser,
            )
        return serve_studio(
            port=args.port,
            open_browser=not args.no_browser,
        )

    if args.subcommand == "studio":
        if args.export_html:
            out = export_standalone_studio_html(args.export_html)
            print(json.dumps({"status": "completed", "studio_html_path": str(out)}, indent=2))
            return 0
        return serve_studio(
            port=args.port,
            host=args.host,
            open_browser=not args.no_browser,
        )

    if args.subcommand == "doctor":
        import numpy
        import qiskit
        import rustworkx
        import scipy

        sample_qasm = 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[4];\nh q[0];\ncx q[0], q[1];\nt q[1];\n'
        comp = HeterogeneousQuantumCompiler()
        rep = comp.compile_qasm_string(sample_qasm, name="doctor_probe")
        print(
            json.dumps(
                {
                    "status": "healthy",
                    "hetq_version": "1.0.0",
                    "python": sys.version.split()[0],
                    "qiskit": getattr(qiskit, "__version__", "unknown"),
                    "rustworkx": getattr(rustworkx, "__version__", "unknown"),
                    "numpy": getattr(numpy, "__version__", "unknown"),
                    "scipy": getattr(scipy, "__version__", "unknown"),
                    "probe_physical_qubits": rep.qec_allocation.total_physical_qubits,
                },
                indent=2,
            )
        )
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())

