"""
HetQ Compiler Studio Backend (`hetq.studio.server`).

Provides a zero-external-framework multi-threaded HTTP server (`ThreadingHTTPServer`)
and `HetQStudioEngine` exposing all 4 compiler passes, all 6 hardware baselines,
all 4 noise/QEC modes, live component ablations (`A0`..`A4`), parametric circuit
generation, side-by-side A/B circuit & configuration diffing, multi-core/clock-ratio
sweeps, and full 136-circuit benchmark browsing.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import socket
import sys
import time
import urllib.parse
import webbrowser
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import qiskit
import qiskit.qasm2
from qiskit import QuantumCircuit

from hetq.benchmarks.qasmbench_suite import (
    CANONICAL_QASMBENCH_SPECIFICATIONS,
    UTILITY_WORKLOAD_NAMES,
    _synthesize_canonical_qiskit_circuit,
    discover_benchmark_workloads,
)
from hetq.compiler.pipeline import CompilationReport, HeterogeneousQuantumCompiler
from hetq.config import (
    ArchitectureBaseline,
    HardwareArchitectureConfig,
    InterconnectTopology,
    NoiseAndQECMode,
)
from hetq.parser.openqasm_loader import (
    ParsedCircuitDAG,
    build_utility_scale_circuit_dag,
    load_openqasm_string,
)
from hetq.simulator.resource_and_noise_simulator import ResourceAndNoiseSimulator

CHIP_LABELS: Dict[str, Dict[str, str]] = {
    ArchitectureBaseline.ACTIVE_HETEROGENEOUS_PIM.value: {
        "short": "HetQ Active 4-Tier",
        "full": "HetQ Active Multi-Modality (SC CPU + Adder + 1D Spin L1 + Active Gross qLDPC L2)",
        "modality": "Active Heterogeneous",
    },
    ArchitectureBaseline.PASSIVE_HIERARCHICAL_MEMORY.value: {
        "short": "Passive Multi-Modality",
        "full": "Passive Hierarchical Dual-Code (Surface ALU + 2D Spin + Passive Gross qLDPC)",
        "modality": "Passive Heterogeneous",
    },
    ArchitectureBaseline.MONOLITHIC_SURFACE.value: {
        "short": "Monolithic Surface",
        "full": "Monolithic Superconducting Rotated Surface Code (Uniform 2D Grid)",
        "modality": "Superconducting",
    },
    ArchitectureBaseline.HOMOGENEOUS_MULTI_CHIP_DQC.value: {
        "short": "Multi-Chip Optical DQC",
        "full": "Homogeneous Multi-Chip Surface Code (1550 nm Optical Crossbar Switch)",
        "modality": "Modular Superconducting",
    },
    ArchitectureBaseline.MONOLITHIC_TRAPPED_ION.value: {
        "short": "Trapped-Ion QCCD",
        "full": "Monolithic Trapped-Ion QCCD (171Yb+ Shuttling Zones)",
        "modality": "Trapped-Ion",
    },
    ArchitectureBaseline.MONOLITHIC_NEUTRAL_ATOM.value: {
        "short": "Neutral-Atom Array",
        "full": "Monolithic Neutral-Atom Zonated Tweezers (87Rb Array)",
        "modality": "Neutral-Atom",
    },
}

CHIP_ORDER: Tuple[ArchitectureBaseline, ...] = (
    ArchitectureBaseline.ACTIVE_HETEROGENEOUS_PIM,
    ArchitectureBaseline.PASSIVE_HIERARCHICAL_MEMORY,
    ArchitectureBaseline.MONOLITHIC_SURFACE,
    ArchitectureBaseline.HOMOGENEOUS_MULTI_CHIP_DQC,
    ArchitectureBaseline.MONOLITHIC_TRAPPED_ION,
    ArchitectureBaseline.MONOLITHIC_NEUTRAL_ATOM,
)

UTILITY_FILE_MAP: Dict[str, str] = {
    "RSA-2048": "rsa_2048.qasm",
    "FeMoco-152": "femoco_152.qasm",
    "Fermi-Hubbard-200": "fermi_hubbard_200.qasm",
    "AQFT-1000": "aqft_1000.qasm",
}


def _resolve_repo_root() -> Path:
    """Resolve repository or bundled data root (supports source, wheel, and PyInstaller _MEIPASS)."""
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        mp = Path(meipass)
        if (mp / "examples").exists() or (mp / "hetq").exists():
            return mp
    env_root = os.environ.get("HETQ_APP_ROOT")
    if env_root and Path(env_root).exists():
        return Path(env_root).resolve()
    return Path(__file__).resolve().parents[2]


def find_free_port(preferred_port: int = 8080, max_tries: int = 25) -> int:
    """Return `preferred_port` if available on 127.0.0.1, otherwise the next available port."""
    for offset in range(max_tries):
        candidate = preferred_port + offset
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("127.0.0.1", candidate))
                return candidate
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def synthesize_parametric_qasm(
    template: str,
    num_qubits: int = 8,
    depth: int = 4,
) -> Tuple[str, str]:
    """Generate clean OpenQASM 2.0 source code for interactive circuit experimentation."""
    n = max(2, min(256, int(num_qubits)))
    d = max(1, min(64, int(depth)))
    kind = template.strip().lower()
    qc = QuantumCircuit(n, name=f"{kind}_n{n}")

    if kind == "ghz":
        qc.h(0)
        for i in range(n - 1):
            qc.cx(i, i + 1)
        circuit_name = f"ghz_n{n}"
    elif kind == "qft":
        band = min(n, 10)
        for i in range(n):
            qc.h(i)
            for offset in range(1, min(band, n - i)):
                qc.cp(math.pi / float(2**offset), i + offset, i)
        for i in range(n // 2):
            qc.swap(i, n - 1 - i)
        circuit_name = f"qft_n{n}"
    elif kind == "grover":
        for i in range(n):
            qc.h(i)
        rounds = max(1, min(d, int(round(math.pi / 4.0 * math.sqrt(min(n, 16))))))
        for _ in range(rounds):
            # Phase oracle + ripple diffusion
            for i in range(0, n - 2, 2):
                qc.ccx(i, i + 1, (i + 2) % n)
            qc.z(n - 1)
            for i in range(0, n - 2, 2):
                qc.ccx(i, i + 1, (i + 2) % n)
            for i in range(n):
                qc.h(i)
                qc.x(i)
            if n >= 3:
                qc.ccx(0, 1, n - 1)
            else:
                qc.cz(0, n - 1)
            for i in range(n):
                qc.x(i)
                qc.h(i)
        circuit_name = f"grover_n{n}_r{rounds}"
    elif kind == "adder":
        # Ripple-carry MAJ / UMA adder chain
        triples = max(1, (n - 1) // 2)
        for step in range(triples):
            c_idx = (2 * step) % n
            b_idx = (2 * step + 1) % n
            a_idx = (2 * step + 2) % n
            if len({c_idx, b_idx, a_idx}) == 3:
                qc.cx(a_idx, b_idx)
                qc.cx(a_idx, c_idx)
                qc.ccx(c_idx, b_idx, a_idx)
        for step in reversed(range(triples)):
            c_idx = (2 * step) % n
            b_idx = (2 * step + 1) % n
            a_idx = (2 * step + 2) % n
            if len({c_idx, b_idx, a_idx}) == 3:
                qc.ccx(c_idx, b_idx, a_idx)
                qc.cx(a_idx, c_idx)
                qc.cx(c_idx, b_idx)
        circuit_name = f"cuccaro_adder_n{n}"
    elif kind == "ising":
        for layer in range(d):
            for i in range(n):
                qc.rx(0.35 * math.pi, i)
            for i in range(0, n - 1, 2):
                qc.cx(i, i + 1)
                qc.rz(0.22 * math.pi, i + 1)
                qc.cx(i, i + 1)
            for i in range(1, n - 1, 2):
                qc.cx(i, i + 1)
                qc.rz(0.22 * math.pi, i + 1)
                qc.cx(i, i + 1)
        circuit_name = f"trotter_ising_n{n}_d{d}"
    elif kind == "qaoa":
        for i in range(n):
            qc.h(i)
        for layer in range(d):
            gamma = 0.27 * (layer + 1)
            beta = 0.19 * (layer + 1)
            for i in range(n):
                j = (i + 1) % n
                if i != j:
                    qc.cx(i, j)
                    qc.rz(gamma, j)
                    qc.cx(i, j)
            for i in range(n):
                qc.rx(2.0 * beta, i)
        circuit_name = f"qaoa_ring_n{n}_p{d}"
    else:
        # Mixed active compute core + memory register Clifford+T benchmark
        active = max(2, min(8, n // 3 if n >= 6 else n))
        for layer in range(d):
            for q in range(active):
                qc.h(q)
                qc.t(q)
            for q in range(active - 1):
                qc.cx(q, q + 1)
            # Periodic memory-register CNOT fanout + lookup
            for m in range(active, n - 1, 2):
                qc.cx(m, m + 1)
            if n > active:
                target_mem = active + (layer % (n - active))
                qc.cx(layer % active, target_mem)
        circuit_name = f"het_register_n{n}_d{d}"

    qasm_str = qiskit.qasm2.dumps(qc)
    header = (
        f"// Generated by HetQ Compiler Studio ({circuit_name}: {n} logical qubits)\n"
    )
    return circuit_name, header + qasm_str


class HetQStudioEngine:
    """Stateful helper managing circuit discovery, compilation, comparison, and sweeps."""

    def __init__(self, repo_root: Optional[Path] = None) -> None:
        self.repo_root = (repo_root or _resolve_repo_root()).resolve()
        self.default_config = HardwareArchitectureConfig()
        self._circuit_index: Dict[str, Dict[str, Any]] = {}
        self._utility_hashes: Dict[str, str] = {}
        self._build_circuit_catalog()

    def _build_circuit_catalog(self) -> None:
        self._circuit_index.clear()
        examples_dir = self.repo_root / "examples"
        qasmbench_dir = self.repo_root / "benchmarks" / "qasmbench_data"

        # 1. Utility-scale FTQC flagship workloads
        for util_name in UTILITY_WORKLOAD_NAMES:
            cid = f"utility/{util_name}"
            qfile = examples_dir / UTILITY_FILE_MAP.get(util_name, "")
            if qfile.exists():
                raw_txt = qfile.read_text(encoding="utf-8", errors="replace")
                self._utility_hashes[util_name] = hashlib.sha256(
                    raw_txt.strip().encode("utf-8")
                ).hexdigest()
            self._circuit_index[cid] = {
                "id": cid,
                "name": util_name,
                "group": "utility",
                "category": "utility",
                "path": str(qfile) if qfile.exists() else None,
                "is_utility": True,
                "utility_name": util_name,
            }

        # 2. Bundled examples
        if examples_dir.exists():
            for qpath in sorted(examples_dir.rglob("*.qasm")):
                if qpath.name in UTILITY_FILE_MAP.values():
                    continue
                cid = f"examples/{qpath.stem}"
                self._circuit_index[cid] = {
                    "id": cid,
                    "name": qpath.stem,
                    "group": "examples",
                    "category": "example",
                    "path": str(qpath),
                    "is_utility": False,
                }

        # 3. QASMBench circuits (132 on disk, or 75 canonical fallback if standalone light bundle)
        specs = discover_benchmark_workloads(
            qasmbench_dir=qasmbench_dir if qasmbench_dir.exists() else None,
            include_utility_scale=False,
        )
        for spec in specs:
            cid = f"qasmbench/{spec.category}/{spec.name}"
            self._circuit_index[cid] = {
                "id": cid,
                "name": spec.name,
                "group": f"qasmbench_{spec.category}",
                "category": spec.category,
                "path": spec.qasm_path,
                "is_utility": False,
                "fallback_num_qubits": spec.fallback_num_qubits,
                "fallback_family": spec.fallback_family,
            }

    def list_circuits_payload(self) -> Dict[str, Any]:
        groups: Dict[str, List[Dict[str, Any]]] = {
            "utility": [],
            "examples": [],
            "qasmbench_small": [],
            "qasmbench_medium": [],
            "qasmbench_large": [],
        }
        for item in self._circuit_index.values():
            grp = item["group"]
            groups.setdefault(grp, []).append(
                {
                    "id": item["id"],
                    "name": item["name"],
                    "category": item["category"],
                    "is_utility": item.get("is_utility", False),
                }
            )
        return {
            "groups": groups,
            "total_count": len(self._circuit_index),
            "default_config": self.default_config.to_dict(),
            "baselines": [
                {
                    "id": b.value,
                    "short": CHIP_LABELS[b.value]["short"],
                    "full": CHIP_LABELS[b.value]["full"],
                }
                for b in CHIP_ORDER
            ],
            "noise_modes": [
                {"id": m.value, "label": m.value} for m in NoiseAndQECMode
            ],
            "topologies": [t.value for t in InterconnectTopology],
        }

    def get_circuit_source(self, circuit_id: str) -> Dict[str, Any]:
        entry = self._circuit_index.get(circuit_id)
        if entry is None:
            # Try matching by bare name
            for cand in self._circuit_index.values():
                if cand["name"].lower() == circuit_id.strip().lower():
                    entry = cand
                    break
        if entry is None:
            raise ValueError(f"Unknown circuit id: {circuit_id}")

        path_str = entry.get("path")
        if path_str and Path(path_str).exists():
            qasm_text = Path(path_str).read_text(encoding="utf-8", errors="replace")
        elif entry.get("is_utility"):
            dag = build_utility_scale_circuit_dag(entry["utility_name"])
            qasm_text = qiskit.qasm2.dumps(dag.quantum_circuit)
        else:
            qc = _synthesize_canonical_qiskit_circuit(
                entry["name"],
                int(entry.get("fallback_num_qubits", 8)),
                str(entry.get("fallback_family", "clifford")),
            )
            qasm_text = qiskit.qasm2.dumps(qc)

        return {
            "id": entry["id"],
            "name": entry["name"],
            "category": entry["category"],
            "is_utility": bool(entry.get("is_utility", False)),
            "utility_name": entry.get("utility_name"),
            "qasm_text": qasm_text,
        }

    def _build_config(self, overrides: Optional[Dict[str, Any]]) -> HardwareArchitectureConfig:
        if not overrides:
            return HardwareArchitectureConfig()
        base = self.default_config.to_dict()
        for k, v in overrides.items():
            if k in base and v is not None:
                expected_type = type(base[k])
                if expected_type is bool:
                    base[k] = bool(v)
                elif expected_type is int:
                    base[k] = int(round(float(v)))
                elif expected_type is float:
                    base[k] = float(v)
                elif isinstance(base[k], (tuple, list)) and isinstance(v, (tuple, list)):
                    base[k] = tuple(int(x) for x in v)
                else:
                    base[k] = v
        return HardwareArchitectureConfig.from_dict(base)

    def _parse_input_circuit(
        self,
        req: Dict[str, Any],
        config: HardwareArchitectureConfig,
    ) -> Tuple[ParsedCircuitDAG, str]:
        """
        Parse circuit from request. If `utility_name` matches one of the 4 flagship
        workloads AND either `use_utility_scale` is True (default when unmodified) or
        `qasm_text` is empty/unmodified, load the exact utility-scale `ParsedCircuitDAG`
        so literature-scale epochs (`RSA-2048` 4.38M epochs) are preserved. If the user
        edits the OpenQASM text, compile their exact custom OpenQASM string!
        """
        qasm_text = (req.get("qasm_text") or req.get("qasm") or "").strip()
        utility_name = req.get("utility_name")
        use_utility_scale = req.get("use_utility_scale", True)
        name = (req.get("name") or utility_name or "custom_circuit").strip()
        category = (req.get("category") or "custom").strip()

        if utility_name in UTILITY_WORKLOAD_NAMES and use_utility_scale:
            is_unmodified = True
            if qasm_text and utility_name in self._utility_hashes:
                submitted_hash = hashlib.sha256(qasm_text.encode("utf-8")).hexdigest()
                is_unmodified = submitted_hash == self._utility_hashes[utility_name]
            if is_unmodified:
                dag = build_utility_scale_circuit_dag(
                    workload_name=utility_name,
                    synthesis_epsilon=config.rotation_synthesis_epsilon,
                )
                return dag, "utility_full_scale"

        if not qasm_text:
            raise ValueError("OpenQASM source is empty. Paste or select a circuit to compile.")

        dag = load_openqasm_string(
            qasm_text=qasm_text,
            name=name,
            category=category,
            synthesis_epsilon=config.rotation_synthesis_epsilon,
        )
        return dag, "openqasm_direct"

    def compile_full_payload(self, req: Dict[str, Any]) -> Dict[str, Any]:
        """Run all 4 compiler passes, 6-chip comparison, 4-mode matrix, and live ablations."""
        t0 = time.perf_counter()
        config_overrides = req.get("config") or {}
        config = self._build_config(config_overrides)

        baseline_str = req.get("baseline") or ArchitectureBaseline.ACTIVE_HETEROGENEOUS_PIM.value
        noise_mode_str = req.get("noise_mode") or NoiseAndQECMode.ADAPTIVE_HETEROGENEOUS_QEC.value
        baseline_enum = ArchitectureBaseline(baseline_str)
        noise_enum = NoiseAndQECMode(noise_mode_str)

        parsed_dag, parse_mode = self._parse_input_circuit(req, config)
        compiler = HeterogeneousQuantumCompiler(config=config)
        simulator = ResourceAndNoiseSimulator(config=config)

        # Primary 4-pass compilation on selected baseline (plus HetQ reference if another baseline selected)
        report: CompilationReport = compiler.compile_dag(parsed_dag, baseline=baseline_enum)
        hetq_report: CompilationReport = (
            report
            if baseline_enum == ArchitectureBaseline.ACTIVE_HETEROGENEOUS_PIM
            else compiler.compile_dag(parsed_dag, baseline=ArchitectureBaseline.ACTIVE_HETEROGENEOUS_PIM)
        )

        # 6-Chip x 4-Mode evaluation
        four_mode_matrix: Dict[str, Dict[str, Any]] = {}
        chip_results_selected_mode: Dict[str, Any] = {}
        for b_enum in CHIP_ORDER:
            modes_map = simulator.simulate_all_four_modes(parsed_dag=parsed_dag, baseline=b_enum)
            chip_results_selected_mode[b_enum.value] = modes_map[noise_enum]
            four_mode_matrix[b_enum.value] = {
                m_key.value: {
                    "code_distance": m_val.code_distance,
                    "total_physical_qubits": m_val.total_physical_qubits,
                    "wall_clock_seconds": round(float(m_val.wall_clock_seconds), 6),
                    "wall_clock_time_us": round(float(m_val.wall_clock_time_us), 3),
                    "logical_survival_fidelity": round(float(m_val.logical_survival_fidelity), 6),
                    "error_budget_satisfied": bool(m_val.error_budget_satisfied),
                }
                for m_key, m_val in modes_map.items()
            }

        hetq_ref = chip_results_selected_mode[ArchitectureBaseline.ACTIVE_HETEROGENEOUS_PIM.value]
        mono_ref = chip_results_selected_mode[ArchitectureBaseline.MONOLITHIC_SURFACE.value]
        selected_sim = chip_results_selected_mode[baseline_enum.value]

        hetq_q = max(1, hetq_ref.total_physical_qubits)
        hetq_t_us = max(1e-9, hetq_ref.wall_clock_time_us)
        hetq_stv = max(1e-12, hetq_ref.space_time_volume_qubit_seconds)

        chip_comparisons: List[Dict[str, Any]] = []
        for b_enum in CHIP_ORDER:
            r = chip_results_selected_mode[b_enum.value]
            lbl = CHIP_LABELS[b_enum.value]
            chip_comparisons.append(
                {
                    "baseline_id": b_enum.value,
                    "short_name": lbl["short"],
                    "chip_name": lbl["full"],
                    "modality": lbl["modality"],
                    "code_distance": r.code_distance,
                    "total_physical_qubits": r.total_physical_qubits,
                    "cpu_physical_qubits": r.cpu_physical_qubits,
                    "adder_asic_physical_qubits": r.adder_asic_physical_qubits,
                    "magic_factory_physical_qubits": r.magic_factory_physical_qubits,
                    "l1_spin_cache_physical_qubits": r.l1_spin_cache_physical_qubits,
                    "gross_ram_physical_qubits": r.gross_ram_physical_qubits,
                    "adapter_physical_qubits": r.adapter_physical_qubits,
                    "cold_storage_physical_qubits": r.cold_storage_physical_qubits,
                    "wall_clock_time_us": round(float(r.wall_clock_time_us), 3),
                    "wall_clock_seconds": round(float(r.wall_clock_seconds), 6),
                    "space_time_volume_qubit_seconds": round(
                        float(r.space_time_volume_qubit_seconds), 4
                    ),
                    "logical_survival_fidelity": round(float(r.logical_survival_fidelity), 6),
                    "error_budget_satisfied": bool(r.error_budget_satisfied),
                    "qubit_ratio_vs_hetq": round(float(r.total_physical_qubits) / float(hetq_q), 2),
                    "time_ratio_vs_hetq": round(float(r.wall_clock_time_us) / float(hetq_t_us), 2),
                    "stv_ratio_vs_hetq": round(
                        float(r.space_time_volume_qubit_seconds) / float(hetq_stv), 2
                    ),
                }
            )

        # Live component ablations A0..A4 on the submitted circuit
        ablation_objs = simulator.run_ablation_study(parsed_dag)
        ablations = [
            {
                "ablation_id": a.ablation_id,
                "ablation_name": a.ablation_name,
                "total_physical_qubits": a.total_physical_qubits,
                "wall_clock_seconds": round(float(a.wall_clock_seconds), 6),
                "space_time_volume_qubit_seconds": round(
                    float(a.space_time_volume_qubit_seconds), 4
                ),
                "logical_survival_fidelity": round(float(a.logical_survival_fidelity), 6),
                "qubit_ratio": round(float(a.qubit_overhead_vs_full_hetq_ratio), 2),
                "time_ratio": round(float(a.runtime_slowdown_vs_full_hetq_ratio), 2),
                "stv_ratio": round(
                    float(a.space_time_volume_qubit_seconds)
                    / max(1e-12, float(ablation_objs[0].space_time_volume_qubit_seconds)),
                    2,
                ),
            }
            for a in ablation_objs
        ]

        # Exact Statevector Equivalence Verification for small circuits (n <= 10 auto, or <= 14 if requested)
        sv_fidelity: Optional[float] = None
        want_sv = bool(req.get("verify_statevector", parsed_dag.num_qubits <= 10))
        if want_sv and parsed_dag.num_qubits <= 14:
            sv_fidelity = round(
                float(simulator.verify_small_circuit_statevector(parsed_dag, hetq_report)), 8
            )

        # Pass 1 serialization (scheduled gate nodes + per-qubit residency)
        part = report.partition
        all_nodes = part.scheduled_nodes
        max_wire_nodes = int(req.get("max_wire_nodes", 220))
        wire_nodes = [
            {
                "node_index": sn.node_index,
                "op": sn.op_name.upper(),
                "qubits": list(sn.qubits),
                "layer": sn.layer_index,
                "tier": sn.assigned_tier.value,
                "is_pim": bool(sn.executed_in_memory_pim),
                "is_shift": bool(sn.is_pim_shift_gate),
                "is_adder": bool(sn.executed_on_adder_asic),
                "cat_packet": sn.cat_entangler_packet_id,
                "t_count": sn.t_count,
                "params": [round(float(p), 4) for p in sn.params[:3]],
            }
            for sn in all_nodes[:max_wire_nodes]
        ]

        max_residency_rows = 128
        residency_rows = []
        for q_idx in range(min(parsed_dag.num_qubits, max_residency_rows)):
            tl = parsed_dag.qubit_timelines.get(q_idx)
            tier_val = part.qubit_tier_assignment.get(q_idx)
            residency_rows.append(
                {
                    "qubit": q_idx,
                    "tier": tier_val.value if tier_val is not None else "superconducting_cpu",
                    "gross_module": part.qubit_gross_module.get(q_idx),
                    "active_gates": len(tl.active_layers) if tl else 0,
                    "max_idle_layers": tl.max_idle_layers if tl else 0,
                    "total_idle_layers": tl.total_idle_layers if tl else 0,
                }
            )

        pass1_dict = {
            "cpu_active_qubits": part.cpu_active_qubits,
            "adder_asic_qubits": part.adder_asic_qubits,
            "l1_spin_cache_qubits": part.l1_spin_cache_qubits,
            "gross_ram_qubits": part.gross_ram_qubits,
            "cold_storage_qubits": part.cold_storage_qubits,
            "cpu_core_gate_count": part.cpu_core_gate_count,
            "adder_asic_gate_count": part.adder_asic_gate_count,
            "adder_toffoli_gate_count": part.adder_toffoli_gate_count,
            "adder_clifford_gate_count": part.adder_clifford_gate_count,
            "in_memory_pim_gate_count": part.in_memory_pim_gate_count,
            "in_memory_shift_gate_count": part.in_memory_shift_gate_count,
            "in_memory_pivot_gate_count": part.in_memory_pivot_gate_count,
            "pim_offload_fraction": round(float(part.pim_offload_fraction), 4),
            "cat_entangler_packets": part.cat_entangler_packets,
            "epr_pairs_saved_by_cat_entangler": part.epr_pairs_saved_by_cat_entangler,
            "cross_tier_transfers_l1_to_cpu": part.cross_tier_transfers_l1_to_cpu,
            "cross_tier_transfers_ram_to_cpu": part.cross_tier_transfers_ram_to_cpu,
            "inter_window_migrations": part.inter_window_migrations,
            "total_scheduled_nodes": len(all_nodes),
            "wire_nodes": wire_nodes,
            "wire_nodes_truncated": len(all_nodes) > max_wire_nodes,
            "qubit_residency": residency_rows,
        }

        # Pass 2 serialization
        qa = report.qec_allocation
        pass2_dict = {
            "surface_code_distance": qa.surface_code_distance,
            "spin_cache_distance_x": qa.spin_cache_distance_x,
            "spin_cache_distance_z": qa.spin_cache_distance_z,
            "gross_ram_code_name": qa.gross_ram_code_name,
            "gross_ram_distance": qa.gross_ram_distance,
            "gross_ram_modules": qa.gross_ram_modules,
            "num_magic_state_factories": qa.num_magic_state_factories,
            "num_shadow_patches": qa.num_shadow_patches,
            "cpu_physical_qubits": selected_sim.cpu_physical_qubits,
            "adder_asic_physical_qubits": selected_sim.adder_asic_physical_qubits,
            "magic_factory_physical_qubits": selected_sim.magic_factory_physical_qubits,
            "l1_spin_cache_physical_qubits": selected_sim.l1_spin_cache_physical_qubits,
            "l1_spin_cache_qubits_saved": qa.l1_spin_cache_qubits_saved,
            "gross_ram_physical_qubits": selected_sim.gross_ram_physical_qubits,
            "shadow_adapter_physical_qubits": selected_sim.adapter_physical_qubits,
            "cold_storage_physical_qubits": selected_sim.cold_storage_physical_qubits,
            "total_physical_qubits": selected_sim.total_physical_qubits,
            "monolithic_code_distance": qa.monolithic_code_distance,
            "monolithic_surface_equivalent_qubits": mono_ref.total_physical_qubits,
            "equal_distance_monolithic_qubits": qa.equal_distance_monolithic_qubits,
            "overall_qubit_compression_ratio": round(
                float(mono_ref.total_physical_qubits) / float(max(1, selected_sim.total_physical_qubits)),
                2,
            ),
            "expected_tier_logical_errors": {
                k: float(f"{v:.4e}") for k, v in qa.expected_tier_logical_errors.items()
            },
            "total_expected_logical_error": float(f"{qa.total_expected_logical_error:.4e}"),
            "error_budget_satisfied": bool(selected_sim.error_budget_satisfied),
            "solver_rationale": qa.solver_rationale,
            "spin_contraction": asdict(qa.spin_contraction_details),
        }

        # Pass 3 serialization
        fs = report.flow_schedule
        pass3_dict = {
            "cpu_compute_time_us": round(float(fs.cpu_compute_time_us), 3),
            "adder_asic_time_us": round(float(fs.adder_asic_time_us), 3),
            "pim_compute_time_us": round(float(fs.pim_compute_time_us), 3),
            "l1_spin_transfer_time_us": round(float(fs.l1_spin_transfer_time_us), 3),
            "ram_cross_code_transfer_time_us": round(float(fs.ram_cross_code_transfer_time_us), 3),
            "bus1_cpu_adder_transfer_time_us": round(float(fs.bus1_cpu_adder_transfer_time_us), 3),
            "total_wall_clock_time_us": round(float(selected_sim.wall_clock_time_us), 3),
            "total_wall_clock_seconds": round(float(selected_sim.wall_clock_seconds), 6),
            "literature_single_alu_days": round(float(selected_sim.literature_single_alu_days), 6),
            "literature_multicore_days": round(float(selected_sim.literature_multicore_days), 6),
            "pim_schedule": asdict(fs.pim_schedule),
            "bell_prefetch_schedule": asdict(fs.bell_prefetch_schedule),
            "gantt_events": [asdict(ev) for ev in fs.bus_gantt_events[:64]],
        }

        # Pass 4 serialization
        pt = report.pauli_tracking
        all_qs = pt.per_qubit_states
        circuit_fid = max(1e-6, min(0.999999, float(selected_sim.logical_survival_fidelity)))
        neg_log_f = -float(math.log(circuit_fid))
        raw_weights = [
            max(1e-9, float(s.cumulative_logical_error_x + s.cumulative_logical_error_z))
            for s in all_qs
        ]
        sum_w = max(1e-12, sum(raw_weights))
        qubit_pauli_rows = []
        for s in all_qs[:96]:
            rw = max(1e-9, float(s.cumulative_logical_error_x + s.cumulative_logical_error_z))
            sc_err = neg_log_f * (rw / sum_w)
            qubit_pauli_rows.append(
                {
                    "qubit_index": s.qubit_index,
                    "assigned_tier": s.assigned_tier,
                    "qec_code_name": s.qec_code_name,
                    "patch_dimensions": s.patch_dimensions,
                    "physical_qubits_used": s.physical_qubits_used,
                    "pauli_x_frame_bit": s.pauli_x_frame_bit,
                    "pauli_z_frame_bit": s.pauli_z_frame_bit,
                    "logical_error_x": float(f"{sc_err * (float(s.cumulative_logical_error_x) / rw):.3e}"),
                    "logical_error_z": float(f"{sc_err * (float(s.cumulative_logical_error_z) / rw):.3e}"),
                    "survival_fidelity": min(0.999999, round(float(math.exp(-sc_err)), 6)),
                }
            )

        pass4_dict = {
            "total_frame_updates": pt.total_frame_updates,
            "non_clifford_synchronization_flushes": pt.non_clifford_synchronization_flushes,
            "active_s_fixups_triggered": pt.active_s_fixups_triggered,
            "non_clifford_fixups_scheduled": pt.non_clifford_fixups_scheduled,
            "readout_bitflip_corrections": pt.readout_bitflip_corrections,
            "estimated_circuit_survival_fidelity": round(
                float(selected_sim.logical_survival_fidelity), 6
            ),
            "qubit_states": qubit_pauli_rows,
        }

        summary = report.summary_dict()
        summary["baseline"] = baseline_enum.value
        summary["noise_mode"] = noise_enum.value
        summary["parse_mode"] = parse_mode
        summary["surface_code_distance"] = selected_sim.code_distance
        summary["total_physical_qubits"] = selected_sim.total_physical_qubits
        summary["total_wall_clock_time_us"] = round(float(selected_sim.wall_clock_time_us), 3)
        summary["total_wall_clock_seconds"] = round(float(selected_sim.wall_clock_seconds), 6)
        summary["space_time_volume_qubit_seconds"] = round(
            float(selected_sim.space_time_volume_qubit_seconds), 4
        )
        summary["estimated_survival_fidelity"] = round(
            float(selected_sim.logical_survival_fidelity), 6
        )
        summary["monolithic_surface_equivalent_qubits"] = mono_ref.total_physical_qubits
        summary["overall_qubit_compression_ratio"] = round(
            float(mono_ref.total_physical_qubits) / float(max(1, selected_sim.total_physical_qubits)),
            2,
        )
        summary["speedup_vs_passive"] = round(
            float(
                chip_results_selected_mode[
                    ArchitectureBaseline.PASSIVE_HIERARCHICAL_MEMORY.value
                ].wall_clock_time_us
            )
            / float(max(1e-9, selected_sim.wall_clock_time_us)),
            2,
        )
        summary["statevector_fidelity"] = sv_fidelity

        circuit_stats = {
            "name": parsed_dag.name,
            "category": parsed_dag.category,
            "num_logical_qubits": parsed_dag.num_qubits,
            "total_gates": parsed_dag.total_gates,
            "structural_dag_gates": parsed_dag.structural_dag_gate_count,
            "single_qubit_gates": parsed_dag.single_qubit_gates,
            "two_qubit_gates": parsed_dag.two_qubit_gates,
            "clifford_two_qubit_gates": parsed_dag.clifford_two_qubit_gates,
            "t_gate_count": parsed_dag.t_gate_count,
            "discrete_t_gates": parsed_dag.discrete_t_gate_count,
            "toffoli_adder_gates": parsed_dag.toffoli_adder_gates,
            "circuit_depth": parsed_dag.circuit_depth,
            "macro_multiplier": parsed_dag.macro_multiplier,
            "is_nisq_qec_subroutine": bool(parsed_dag.is_nisq_qec_subroutine),
        }

        qasm_arg = (
            f"examples/{UTILITY_FILE_MAP[parsed_dag.name]}"
            if parsed_dag.name in UTILITY_FILE_MAP
            else f"{parsed_dag.name}.qasm"
        )
        cli_cmd = (
            f"hetq compile {qasm_arg} "
            f"--baseline {baseline_enum.value} "
            f"--noise-mode {noise_enum.value} "
            f"--target-error {config.target_total_logical_error}"
        )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "compile_ms": elapsed_ms,
            "summary": summary,
            "circuit_stats": circuit_stats,
            "config": config.to_dict(),
            "pass1": pass1_dict,
            "pass2": pass2_dict,
            "pass3": pass3_dict,
            "pass4": pass4_dict,
            "chip_comparisons": chip_comparisons,
            "four_mode_matrix": four_mode_matrix,
            "ablations": ablations,
            "cli_command": cli_cmd,
        }

    def compare_ab(self, req: Dict[str, Any]) -> Dict[str, Any]:
        """Compile two circuit/config specs (`left` and `right`) and compute exact differences."""
        left_req = req.get("left") or {}
        right_req = req.get("right") or {}
        left_res = self.compile_full_payload(left_req)
        right_res = self.compile_full_payload(right_req)

        ls = left_res["summary"]
        rs = right_res["summary"]
        lc = left_res["circuit_stats"]
        rc = right_res["circuit_stats"]

        lq = max(1, int(ls["total_physical_qubits"]))
        rq = max(1, int(rs["total_physical_qubits"]))
        lt = max(1e-9, float(ls["total_wall_clock_seconds"]))
        rt = max(1e-9, float(rs["total_wall_clock_seconds"]))
        lstv = max(1e-12, float(ls["space_time_volume_qubit_seconds"]))
        rstv = max(1e-12, float(rs["space_time_volume_qubit_seconds"]))

        diff = {
            "left_label": f"{lc['name']} ({ls['baseline']})",
            "right_label": f"{rc['name']} ({rs['baseline']})",
            "delta_logical_qubits": int(rc["num_logical_qubits"]) - int(lc["num_logical_qubits"]),
            "delta_total_gates": int(rc["total_gates"]) - int(lc["total_gates"]),
            "delta_t_gates": int(rc["t_gate_count"]) - int(lc["t_gate_count"]),
            "delta_depth": int(rc["circuit_depth"]) - int(lc["circuit_depth"]),
            "delta_code_distance": int(rs["surface_code_distance"]) - int(ls["surface_code_distance"]),
            "delta_physical_qubits": rq - lq,
            "qubit_ratio_b_over_a": round(float(rq) / float(lq), 3),
            "qubit_reduction_a_over_b": round(float(lq) / float(rq), 3),
            "delta_wall_clock_seconds": round(rt - lt, 6),
            "time_ratio_b_over_a": round(rt / lt, 3),
            "speedup_a_over_b": round(lt / rt, 3),
            "delta_stv_qubit_seconds": round(rstv - lstv, 4),
            "stv_ratio_b_over_a": round(rstv / lstv, 3),
            "delta_fidelity": round(
                float(rs["estimated_survival_fidelity"])
                - float(ls["estimated_survival_fidelity"]),
                6,
            ),
            "tier_qubit_deltas": {
                tier_key: int(right_res["pass2"][tier_key]) - int(left_res["pass2"][tier_key])
                for tier_key in (
                    "cpu_physical_qubits",
                    "adder_asic_physical_qubits",
                    "magic_factory_physical_qubits",
                    "l1_spin_cache_physical_qubits",
                    "gross_ram_physical_qubits",
                    "shadow_adapter_physical_qubits",
                    "cold_storage_physical_qubits",
                )
            },
        }
        return {
            "left": left_res,
            "right": right_res,
            "diff": diff,
        }

    def compute_live_sweeps(self, req: Dict[str, Any]) -> Dict[str, Any]:
        """Run live multi-core (`1..16`) and memory clock ratio (`1..1000`) sweeps on a circuit."""
        t0 = time.perf_counter()
        config = self._build_config(req.get("config"))
        parsed_dag, _ = self._parse_input_circuit(req, config)

        base_active = HeterogeneousQuantumCompiler(config).pass1_partitioner.run(parsed_dag)
        base_passive = HeterogeneousQuantumCompiler(
            config.copy_with(
                enable_1d_spin_cache_compression=False,
                enable_in_memory_qldpc_compute=False,
                enable_async_bell_prefetch=False,
                enable_lookahead_flow_scheduler=False,
            )
        ).pass1_partitioner.run(parsed_dag)

        cores_points = []
        t1_active = None
        t1_passive = None
        for c in (1, 2, 4, 6, 8, 12, 16):
            comp_act = HeterogeneousQuantumCompiler(
                config.copy_with(num_cpu_cores=c, enable_in_memory_qldpc_compute=True)
            )
            qa_act = comp_act.pass2_qec_solver.run(parsed_dag, base_active)
            fs_act = comp_act.pass3_scheduler.run(parsed_dag, base_active, qa_act)

            comp_pas = HeterogeneousQuantumCompiler(
                config.copy_with(
                    num_cpu_cores=c,
                    enable_1d_spin_cache_compression=False,
                    enable_in_memory_qldpc_compute=False,
                    enable_async_bell_prefetch=False,
                    enable_lookahead_flow_scheduler=False,
                )
            )
            qa_pas = comp_pas.pass2_qec_solver.run(parsed_dag, base_passive)
            fs_pas = comp_pas.pass3_scheduler.run(parsed_dag, base_passive, qa_pas)

            act_s = max(1e-9, float(fs_act.total_wall_clock_seconds))
            pas_s = max(1e-9, float(fs_pas.total_wall_clock_seconds))
            if t1_active is None:
                t1_active = act_s
                t1_passive = pas_s
            cores_points.append(
                {
                    "cores": c,
                    "hetq_seconds": round(act_s, 6),
                    "passive_seconds": round(pas_s, 6),
                    "hetq_speedup": round(t1_active / act_s, 3),
                    "passive_speedup": round(t1_passive / pas_s, 3),
                }
            )

        ratio_points = []
        for ratio in (1, 5, 10, 25, 50, 100, 250, 500, 1000):
            t_ram = float(ratio) * config.cpu_cycle_time_us
            comp_async = HeterogeneousQuantumCompiler(
                config.copy_with(ram_cycle_time_us=t_ram, enable_async_bell_prefetch=True)
            )
            qa_a = comp_async.pass2_qec_solver.run(parsed_dag, base_active)
            fs_a = comp_async.pass3_scheduler.run(parsed_dag, base_active, qa_a)

            comp_sync = HeterogeneousQuantumCompiler(
                config.copy_with(ram_cycle_time_us=t_ram, enable_async_bell_prefetch=False)
            )
            qa_s = comp_sync.pass2_qec_solver.run(parsed_dag, base_active)
            fs_s = comp_sync.pass3_scheduler.run(parsed_dag, base_active, qa_s)

            ratio_points.append(
                {
                    "t_ram_over_t_cpu": ratio,
                    "t_ram_us": round(t_ram, 2),
                    "async_seconds": round(float(fs_a.total_wall_clock_seconds), 6),
                    "sync_seconds": round(float(fs_s.total_wall_clock_seconds), 6),
                    "prefetch_hit_rate": round(
                        float(fs_a.bell_prefetch_schedule.prefetch_hit_rate), 4
                    ),
                    "transfer_speedup": round(
                        float(fs_a.bell_prefetch_schedule.transfer_speedup_factor), 2
                    ),
                }
            )

        return {
            "circuit_name": parsed_dag.name,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "multicore_sweep": cores_points,
            "clock_ratio_sweep": ratio_points,
        }

    def load_benchmark_suite_summary(self) -> Dict[str, Any]:
        """Load pre-computed 136-circuit benchmark rows from `results/benchmark_summary.csv` if available."""
        csv_path = self.repo_root / "results" / "benchmark_summary.csv"
        rows_by_circuit: Dict[str, Dict[str, Any]] = {}
        if csv_path.exists():
            with csv_path.open("r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if row.get("noise_mode") != NoiseAndQECMode.ADAPTIVE_HETEROGENEOUS_QEC.value:
                        continue
                    cname = row.get("circuit_name", "")
                    bname = row.get("baseline", "")
                    entry = rows_by_circuit.setdefault(
                        cname,
                        {
                            "circuit_name": cname,
                            "category": row.get("category", ""),
                            "num_logical_qubits": int(float(row.get("num_logical_qubits", 0) or 0)),
                            "total_gates": int(float(row.get("total_gates", 0) or 0)),
                            "t_gate_count": int(float(row.get("t_gate_count", 0) or 0)),
                            "circuit_depth": int(float(row.get("circuit_depth", 0) or 0)),
                            "baselines": {},
                        },
                    )
                    entry["baselines"][bname] = {
                        "code_distance": int(float(row.get("code_distance", 1) or 1)),
                        "qubits": int(float(row.get("total_physical_qubits", 0) or 0)),
                        "seconds": float(row.get("wall_clock_seconds", 0.0) or 0.0),
                        "fidelity": float(row.get("logical_survival_fidelity", 1.0) or 1.0),
                    }
        items = list(rows_by_circuit.values())
        for it in items:
            hq = it["baselines"].get(ArchitectureBaseline.ACTIVE_HETEROGENEOUS_PIM.value, {})
            mo = it["baselines"].get(ArchitectureBaseline.MONOLITHIC_SURFACE.value, {})
            pa = it["baselines"].get(ArchitectureBaseline.PASSIVE_HIERARCHICAL_MEMORY.value, {})
            it["hetq_qubits"] = hq.get("qubits", 0)
            it["hetq_seconds"] = hq.get("seconds", 0.0)
            it["hetq_distance"] = hq.get("code_distance", 1)
            it["hetq_fidelity"] = hq.get("fidelity", 1.0)
            it["mono_qubits"] = mo.get("qubits", 0)
            it["mono_seconds"] = mo.get("seconds", 0.0)
            it["passive_qubits"] = pa.get("qubits", 0)
            it["passive_seconds"] = pa.get("seconds", 0.0)
            it["qubit_saving_vs_mono"] = round(
                float(it["mono_qubits"]) / float(max(1, it["hetq_qubits"])), 2
            ) if it["hetq_qubits"] else 1.0
            it["speedup_vs_passive"] = round(
                float(it["passive_seconds"]) / float(max(1e-9, it["hetq_seconds"])), 2
            ) if it["hetq_seconds"] else 1.0
        return {
            "has_precomputed_csv": csv_path.exists(),
            "count": len(items),
            "circuits": items,
        }


def _load_ide_html_template() -> str:
    html_file = Path(__file__).resolve().parent / "ide.html"
    return html_file.read_text(encoding="utf-8")


def export_standalone_studio_html(
    output_path: str | Path,
    repo_root: Optional[Path] = None,
) -> Path:
    """Export a standalone offline HTML snapshot of HetQ Compiler Studio with pre-compiled circuits."""
    engine = HetQStudioEngine(repo_root=repo_root)
    preloaded: Dict[str, Any] = {}
    for util_name in ("RSA-2048", "FeMoco-152", "Fermi-Hubbard-200", "AQFT-1000"):
        src = engine.get_circuit_source(f"utility/{util_name}")
        compiled = engine.compile_full_payload(
            {
                "name": util_name,
                "utility_name": util_name,
                "qasm_text": src["qasm_text"],
                "use_utility_scale": True,
            }
        )
        preloaded[f"utility/{util_name}"] = {
            "source": src,
            "compiled": compiled,
        }
    for demo_t, n_q in (("adder", 10), ("qft", 8), ("ghz", 8), ("grover", 6)):
        cname, qasm_txt = synthesize_parametric_qasm(demo_t, num_qubits=n_q, depth=3)
        cid = f"examples/{cname}"
        compiled = engine.compile_full_payload({"name": cname, "qasm_text": qasm_txt})
        preloaded[cid] = {
            "source": {
                "id": cid,
                "name": cname,
                "category": "example",
                "is_utility": False,
                "qasm_text": qasm_txt,
            },
            "compiled": compiled,
        }

    bootstrap_json = json.dumps(
        {
            "catalog": engine.list_circuits_payload(),
            "preloaded": preloaded,
            "benchmark_suite": engine.load_benchmark_suite_summary(),
        }
    )
    raw_html = _load_ide_html_template()
    injected = raw_html.replace(
        "window.__HETQ_OFFLINE_BOOTSTRAP__ = null;",
        f"window.__HETQ_OFFLINE_BOOTSTRAP__ = {bootstrap_json};",
    )
    out = Path(output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(injected, encoding="utf-8")
    return out


def make_studio_handler(engine: HetQStudioEngine) -> type:
    """Build the Studio request-handler class bound to `engine` (also used by the Vercel entry point)."""

    class StudioHandler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, data: Any) -> None:
            payload = json.dumps(data).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def _send_html(self, html_str: str) -> None:
            data = html_str.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            route = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)
            try:
                if route in ("/", "/index.html", "/studio"):
                    self._send_html(_load_ide_html_template())
                elif route == "/api/health":
                    self._send_json(
                        200,
                        {
                            "status": "ok",
                            "version": "1.0.0",
                            "python": platform.python_version(),
                            "qiskit": getattr(qiskit, "__version__", "unknown"),
                            "platform": f"{platform.system()} {platform.machine()}",
                            "cpu_count": os.cpu_count() or 1,
                            "repo_root": str(engine.repo_root),
                            "circuits_indexed": len(engine._circuit_index),
                        },
                    )
                elif route == "/api/circuits":
                    self._send_json(200, engine.list_circuits_payload())
                elif route == "/api/circuit-source":
                    cid = (qs.get("id") or [""])[0]
                    self._send_json(200, engine.get_circuit_source(cid))
                elif route == "/api/benchmark-suite":
                    self._send_json(200, engine.load_benchmark_suite_summary())
                else:
                    self._send_json(404, {"error": f"Route not found: {route}"})
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            route = parsed.path
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
                req = json.loads(raw_body) if raw_body.strip() else {}

                if route == "/api/compile":
                    self._send_json(200, engine.compile_full_payload(req))
                elif route == "/api/compare":
                    self._send_json(200, engine.compare_ab(req))
                elif route == "/api/sweeps":
                    self._send_json(200, engine.compute_live_sweeps(req))
                elif route == "/api/generate-circuit":
                    cname, qasm_str = synthesize_parametric_qasm(
                        template=str(req.get("template", "qft")),
                        num_qubits=int(req.get("num_qubits", 8)),
                        depth=int(req.get("depth", 4)),
                    )
                    self._send_json(
                        200,
                        {
                            "name": cname,
                            "category": "generated",
                            "qasm_text": qasm_str,
                        },
                    )
                else:
                    self._send_json(404, {"error": f"Route not found: {route}"})
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

    return StudioHandler


def create_studio_http_server(
    host: str = "127.0.0.1",
    port: int = 8080,
    repo_root: Optional[Path] = None,
) -> Tuple[ThreadingHTTPServer, HetQStudioEngine]:
    """Instantiate `ThreadingHTTPServer` bound to `(host, port)` without blocking."""
    engine = HetQStudioEngine(repo_root=repo_root)
    server = ThreadingHTTPServer((host, port), make_studio_handler(engine))
    return server, engine


def serve_studio(
    port: int = 8080,
    host: str = "127.0.0.1",
    open_browser: bool = True,
    auto_port: bool = True,
    repo_root: Optional[Path] = None,
) -> int:
    """Launch HetQ Compiler Studio local HTTP server and optionally open the browser."""
    actual_port = find_free_port(port) if auto_port else port
    server, engine = create_studio_http_server(host=host, port=actual_port, repo_root=repo_root)
    url = f"http://{host}:{actual_port}"
    print(f"HetQ Compiler Studio v1.0.0")
    print(f"  Workspace : {engine.repo_root}")
    print(f"  Circuits  : {len(engine._circuit_index)} indexed workloads")
    print(f"  Server    : {url}  (Press Ctrl+C to stop)")
    sys.stdout.flush()
    if open_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0
