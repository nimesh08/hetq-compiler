"""
Unified 4-Pass Heterogeneous Quantum Compiler (`HeterogeneousQuantumCompiler`).
Compiles any OpenQASM 2.0/3.0 file, OpenQASM string, `qiskit.QuantumCircuit`, or
`ParsedCircuitDAG` across the multi-tier heterogeneous quantum architecture.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict

from qiskit import QuantumCircuit

from hetq.compiler.adaptive_qec_solver import AdaptiveQECSolver, TierQECAllocation
from hetq.compiler.circuit_partitioner import CircuitPartitioner, PartitionedCircuitSchedule
from hetq.compiler.entanglement_scheduler import (
    EntanglementFlowSchedule,
    LookaheadEntanglementScheduler,
)
from hetq.compiler.pauli_frame_tracker import PauliFrameTracker, PauliFrameTrackingResult
from hetq.config import ArchitectureBaseline, HardwareArchitectureConfig
from hetq.parser.openqasm_loader import (
    ParsedCircuitDAG,
    build_utility_scale_circuit_dag,
    from_quantum_circuit,
    load_openqasm_file,
    load_openqasm_string,
)


@dataclass
class CompilationReport:
    """Complete output of the 4-pass `HeterogeneousQuantumCompiler`."""

    parsed_dag: ParsedCircuitDAG
    partition: PartitionedCircuitSchedule
    qec_allocation: TierQECAllocation
    flow_schedule: EntanglementFlowSchedule
    pauli_tracking: PauliFrameTrackingResult
    baseline: ArchitectureBaseline = ArchitectureBaseline.ACTIVE_HETEROGENEOUS_PIM

    @property
    def entanglement_schedule(self) -> EntanglementFlowSchedule:
        return self.flow_schedule

    def summary_dict(self) -> Dict[str, Any]:
        return {
            "circuit_name": self.parsed_dag.name,
            "category": self.parsed_dag.category,
            "baseline": self.baseline.value,
            "num_logical_qubits": self.parsed_dag.num_qubits,
            "total_gates": self.parsed_dag.total_gates,
            "two_qubit_gates": self.parsed_dag.two_qubit_gates,
            "clifford_two_qubit_gates": self.parsed_dag.clifford_two_qubit_gates,
            "t_gate_count": self.parsed_dag.t_gate_count,
            "toffoli_adder_gates": self.parsed_dag.toffoli_adder_gates,
            "circuit_depth": self.parsed_dag.circuit_depth,
            "surface_code_distance": self.qec_allocation.surface_code_distance,
            "spin_cache_dimensions": (
                f"{self.qec_allocation.spin_cache_distance_x}x{self.qec_allocation.spin_cache_distance_z}"
            ),
            "cpu_physical_qubits": self.qec_allocation.cpu_physical_qubits,
            "adder_asic_physical_qubits": self.qec_allocation.adder_asic_physical_qubits,
            "magic_factory_physical_qubits": self.qec_allocation.magic_factory_physical_qubits,
            "l1_spin_cache_physical_qubits": self.qec_allocation.l1_spin_cache_physical_qubits,
            "l1_spin_cache_qubits_saved": self.qec_allocation.l1_spin_cache_qubits_saved,
            "gross_ram_physical_qubits": self.qec_allocation.gross_ram_physical_qubits,
            "cold_storage_physical_qubits": self.qec_allocation.cold_storage_physical_qubits,
            "shadow_adapter_physical_qubits": self.qec_allocation.shadow_adapter_physical_qubits,
            "total_physical_qubits": self.qec_allocation.total_physical_qubits,
            "monolithic_surface_equivalent_qubits": (
                self.qec_allocation.monolithic_surface_equivalent_qubits
            ),
            "overall_qubit_compression_ratio": round(
                self.qec_allocation.overall_qubit_compression_ratio, 3
            ),
            "in_memory_pim_offloaded_gates": (
                self.flow_schedule.pim_schedule.offloaded_in_memory_gates
            ),
            "bus_traffic_reduction_fraction": round(
                self.flow_schedule.pim_schedule.bus_traffic_reduction_fraction, 4
            ),
            "async_bell_prefetch_hit_rate": round(
                self.flow_schedule.bell_prefetch_schedule.prefetch_hit_rate, 4
            ),
            "total_wall_clock_time_us": round(self.flow_schedule.total_wall_clock_time_us, 3),
            "total_wall_clock_seconds": round(self.flow_schedule.total_wall_clock_seconds, 6),
            "literature_toffoli_equivalent_gates": (
                self.flow_schedule.literature_toffoli_equivalent_gates
            ),
            "literature_single_alu_seconds": round(
                self.flow_schedule.literature_single_alu_seconds, 6
            ),
            "literature_single_alu_days": round(
                self.flow_schedule.literature_single_alu_days, 6
            ),
            "literature_multicore_seconds": round(
                self.flow_schedule.literature_multicore_seconds, 6
            ),
            "literature_multicore_days": round(
                self.flow_schedule.literature_multicore_days, 6
            ),
            "estimated_survival_fidelity": round(
                self.pauli_tracking.estimated_circuit_survival_fidelity, 6
            ),
        }


class HeterogeneousQuantumCompiler:
    """
    Main user-facing compiler orchestrating all 4 passes on top of Qiskit's `DAGCircuit`:
      - Pass 1: `CircuitPartitioner`
      - Pass 2: `AdaptiveQECSolver`
      - Pass 3: `LookaheadEntanglementScheduler`
      - Pass 4: `PauliFrameTracker`
    """

    def __init__(self, config: HardwareArchitectureConfig | None = None) -> None:
        self.config = config or HardwareArchitectureConfig()
        self.pass1_partitioner = CircuitPartitioner(self.config)
        self.pass2_qec_solver = AdaptiveQECSolver(self.config)
        self.pass3_scheduler = LookaheadEntanglementScheduler(self.config)
        self.pass4_pauli_tracker = PauliFrameTracker(self.config)

    def _compiler_for_baseline(
        self, baseline: ArchitectureBaseline
    ) -> "HeterogeneousQuantumCompiler":
        if baseline == ArchitectureBaseline.ACTIVE_HETEROGENEOUS_PIM:
            return self
        cfg_dict = self.config.to_dict()
        if baseline == ArchitectureBaseline.PASSIVE_HIERARCHICAL_MEMORY:
            cfg_dict["enable_1d_spin_cache_compression"] = False
            cfg_dict["enable_in_memory_qldpc_compute"] = False
            cfg_dict["enable_async_bell_prefetch"] = False
            cfg_dict["enable_lookahead_flow_scheduler"] = False
        elif baseline in (
            ArchitectureBaseline.MONOLITHIC_SURFACE,
            ArchitectureBaseline.MONOLITHIC_TRAPPED_ION,
            ArchitectureBaseline.MONOLITHIC_NEUTRAL_ATOM,
            ArchitectureBaseline.HOMOGENEOUS_MULTI_CHIP_DQC,
        ):
            cfg_dict["enable_1d_spin_cache_compression"] = False
            cfg_dict["enable_in_memory_qldpc_compute"] = False
            cfg_dict["enable_async_bell_prefetch"] = False
            cfg_dict["enable_lookahead_flow_scheduler"] = False
            cfg_dict["use_cultivated_magic_states"] = False
        return HeterogeneousQuantumCompiler(HardwareArchitectureConfig.from_dict(cfg_dict))

    def compile_dag(
        self,
        parsed_dag: ParsedCircuitDAG,
        baseline: ArchitectureBaseline = ArchitectureBaseline.ACTIVE_HETEROGENEOUS_PIM,
    ) -> CompilationReport:
        """Run all 4 compiler passes on an annotated `ParsedCircuitDAG`."""
        active_compiler = self._compiler_for_baseline(baseline)
        partition = active_compiler.pass1_partitioner.run(parsed_dag)
        qec_alloc = active_compiler.pass2_qec_solver.run(parsed_dag, partition)
        flow_sched = active_compiler.pass3_scheduler.run(parsed_dag, partition, qec_alloc)
        for _ in range(4):
            prev_ref_win = getattr(parsed_dag, "_reference_active_window_us", None)
            prev_ref_err = getattr(parsed_dag, "_reference_active_expected_error", None)
            qec_alloc_refined = active_compiler.pass2_qec_solver.run(
                parsed_dag,
                partition,
                scheduled_wall_clock_us=flow_sched.total_wall_clock_time_us,
            )
            d_next = max(qec_alloc.surface_code_distance, qec_alloc_refined.surface_code_distance)
            if qec_alloc_refined.surface_code_distance == d_next:
                qec_alloc = qec_alloc_refined
            else:
                if prev_ref_win is not None:
                    setattr(parsed_dag, "_reference_active_window_us", prev_ref_win)
                if prev_ref_err is not None:
                    setattr(parsed_dag, "_reference_active_expected_error", prev_ref_err)
            if d_next != flow_sched.surface_code_distance:
                flow_sched = active_compiler.pass3_scheduler.run(parsed_dag, partition, qec_alloc)
            else:
                break
        if flow_sched.surface_code_distance != qec_alloc.surface_code_distance:
            flow_sched = active_compiler.pass3_scheduler.run(parsed_dag, partition, qec_alloc)
        pauli_res = active_compiler.pass4_pauli_tracker.run(parsed_dag, partition, qec_alloc)
        return CompilationReport(
            parsed_dag=parsed_dag,
            partition=partition,
            qec_allocation=qec_alloc,
            flow_schedule=flow_sched,
            pauli_tracking=pauli_res,
            baseline=baseline,
        )

    def compile_qasm_file(
        self,
        filepath: str | Path,
        name: str | None = None,
        category: str | None = None,
        baseline: ArchitectureBaseline = ArchitectureBaseline.ACTIVE_HETEROGENEOUS_PIM,
    ) -> CompilationReport:
        """Load an OpenQASM 2.0/3.0 file via `qiskit.qasm2`/`qasm3` and compile it."""
        parsed_dag = load_openqasm_file(
            filepath=filepath,
            name=name,
            category=category,
            synthesis_epsilon=self.config.rotation_synthesis_epsilon,
        )
        return self.compile_dag(parsed_dag, baseline=baseline)

    def compile_qasm_string(
        self,
        qasm_text: str,
        name: str = "inline_qasm",
        category: str = "custom",
        baseline: ArchitectureBaseline = ArchitectureBaseline.ACTIVE_HETEROGENEOUS_PIM,
    ) -> CompilationReport:
        """Parse an OpenQASM 2.0/3.0 string and compile it."""
        parsed_dag = load_openqasm_string(
            qasm_text=qasm_text,
            name=name,
            category=category,
            synthesis_epsilon=self.config.rotation_synthesis_epsilon,
        )
        return self.compile_dag(parsed_dag, baseline=baseline)

    def compile_quantum_circuit(
        self,
        qc: QuantumCircuit,
        name: str | None = None,
        category: str = "custom",
        baseline: ArchitectureBaseline = ArchitectureBaseline.ACTIVE_HETEROGENEOUS_PIM,
    ) -> CompilationReport:
        """Compile a `qiskit.QuantumCircuit` directly."""
        parsed_dag = from_quantum_circuit(
            qc=qc,
            name=name,
            category=category,
            synthesis_epsilon=self.config.rotation_synthesis_epsilon,
        )
        return self.compile_dag(parsed_dag, baseline=baseline)

    def compile_utility_workload(
        self,
        workload_name: str,
        baseline: ArchitectureBaseline = ArchitectureBaseline.ACTIVE_HETEROGENEOUS_PIM,
    ) -> CompilationReport:
        """Compile one of the 4 Utility-Scale FTQC workloads (`AQFT-1000`, `FeMoco-152`, `Fermi-Hubbard-200`, `RSA-2048`)."""
        parsed_dag = build_utility_scale_circuit_dag(
            workload_name=workload_name,
            synthesis_epsilon=self.config.rotation_synthesis_epsilon,
        )
        return self.compile_dag(parsed_dag, baseline=baseline)


HetQCompiler = HeterogeneousQuantumCompiler

