"""
`ResourceAndNoiseSimulator`: Evaluates any `ParsedCircuitDAG` across:
- 6 Architectural Baselines (`ArchitectureBaseline`):
    1. `MONOLITHIC_SURFACE`: Homogeneous Google Willow Rotated ZXXZ Surface Code QPU
    2. `MONOLITHIC_TRAPPED_ION`: Homogeneous Quantinuum H2 QCCD Trapped-Ion QPU
    3. `MONOLITHIC_NEUTRAL_ATOM`: Homogeneous QuEra Rubidium-87 Neutral-Atom QPU
    4. `HOMOGENEOUS_MULTI_CHIP_DQC`: Homogeneous Surface-Code chips over `Optical Crossbar` 1550 nm Optical Switch
    5. `PASSIVE_HIERARCHICAL_MEMORY`: Heterogeneous Dual-Code `Passive Hierarchical qLDPC` (`arXiv:2604.06319v1`) with passive `RAQM` & 2D `STQM`
    6. `ACTIVE_HETEROGENEOUS_PIM`: Our `hetq` Architecture (1D `CompressedSpinCache` + `InMemoryQLDPCExecutor` + `AsyncCrossCodeBellPrefetcher`)
- 4 Noise & Error Correction Modes (`NoiseAndQECMode`):
    1. `NOISELESS`: Ideal reference execution (`F = 1.0`)
    2. `PHYSICAL_NOISE_NO_QEC`: Raw physical noise WITHOUT QEC (`d = 1` NISQ execution)
    3. `FIXED_UNIFORM_QEC`: Fixed uniform isotropic QEC WITH physical noise
    4. `ADAPTIVE_HETEROGENEOUS_QEC`: Adaptive per-tier heterogeneous QEC WITH physical noise
- 4 Ablation Studies (`A1`..`A4`) isolating each of the 4 core contributions.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, List

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Pauli, Statevector, state_fidelity

from hetq.compiler.pipeline import HeterogeneousQuantumCompiler
from hetq.config import (
    ArchitectureBaseline,
    HardwareArchitectureConfig,
    InterconnectTopology,
    NoiseAndQECMode,
)
from hetq.hardware.interconnects import (
    CrossCodeLatticeSurgeryAdapterBus,
    CryogenicCoaxialCouplerBus,
    IntraCrystalHyperfineBus,
    MicrowaveCavityBus,
    OnChipSuperconductingBus,
    OpticalTelecomSwitchBus,
)
from hetq.hardware.processor_models import (
    ApplicationSpecificAdderProcessor,
    BivariateBicycleMemoryBank,
    CompressedSpinCacheProcessor,
    DeepSpinColdStorage,
    MagicStateFactory,
    NeutralAtomProcessor,
    SuperconductingProcessor,
    TrappedIonProcessor,
)
from hetq.memory.async_bell_prefetcher import AsyncCrossCodeBellPrefetcher
from hetq.memory.in_memory_qldpc_compute import InMemoryQLDPCExecutor
from hetq.parser.openqasm_loader import ParsedCircuitDAG
from hetq.qec.error_correction_codes import (
    CultivatedMagicStateCode,
    GrossBivariateBicycleCode,
    PhaseRepetitionSpinCode,
    RotatedSurfaceCode,
    SteaneColorCode,
    compute_epoch_to_literature_time_scale,
    compute_qec_checkpoint_time_scale,
    compute_qec_checkpoint_window_scale,
)


@dataclass
class BaselineSimulationResult:
    """Complete simulation metrics for a (Circuit, Baseline, NoiseAndQECMode) tuple."""

    circuit_name: str
    category: str
    baseline: str
    noise_mode: str
    num_logical_qubits: int
    total_gates: int
    two_qubit_gates: int
    t_gate_count: int
    circuit_depth: int
    code_distance: int
    cpu_physical_qubits: int
    adder_asic_physical_qubits: int
    magic_factory_physical_qubits: int
    l1_spin_cache_physical_qubits: int
    gross_ram_physical_qubits: int
    adapter_physical_qubits: int
    cold_storage_physical_qubits: int
    total_physical_qubits: int
    wall_clock_time_us: float
    wall_clock_seconds: float
    space_time_volume_qubit_seconds: float
    logical_survival_fidelity: float
    logical_error_probability: float
    bus_traffic_reduction_fraction: float
    async_bell_prefetch_hit_rate: float
    is_nisq_qec_subroutine: bool
    exact_statevector_verified: bool = False
    error_budget_satisfied: bool = True
    literature_toffoli_equivalent_gates: int = 0
    literature_single_alu_seconds: float = 0.0
    literature_single_alu_days: float = 0.0
    literature_multicore_seconds: float = 0.0
    literature_multicore_days: float = 0.0
    literature_space_time_volume_qubit_days: float = 0.0

    @property
    def selected_fidelity(self) -> float:
        return self.logical_survival_fidelity

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AblationResult:
    """Metrics for an ablation configuration on a benchmark workload."""

    ablation_id: str
    ablation_name: str
    circuit_name: str
    total_physical_qubits: int
    wall_clock_seconds: float
    space_time_volume_qubit_seconds: float
    logical_survival_fidelity: float
    qubit_overhead_vs_full_hetq_ratio: float
    runtime_slowdown_vs_full_hetq_ratio: float


class ResourceAndNoiseSimulator:
    """
    Simulates all 6 Architectural Baselines, 4 Noise/QEC Modes, and 4 Ablations
    for any Qiskit `ParsedCircuitDAG`.
    """

    def __init__(self, config: HardwareArchitectureConfig | None = None) -> None:
        self.config = config or HardwareArchitectureConfig()

    def simulate_all_four_modes(
        self,
        parsed_dag: ParsedCircuitDAG,
        baseline: ArchitectureBaseline = ArchitectureBaseline.ACTIVE_HETEROGENEOUS_PIM,
    ) -> Dict[NoiseAndQECMode, BaselineSimulationResult]:
        """Simulate all 4 Noise/QEC modes for a single circuit and architectural baseline."""
        return {
            mode: self.simulate_baseline(
                parsed_dag=parsed_dag,
                baseline=baseline,
                noise_mode=mode,
            )
            for mode in NoiseAndQECMode
        }

    def verify_small_circuit_statevector(
        self,
        parsed_dag: ParsedCircuitDAG,
        hetq_report: Any = None,
    ) -> float:
        """
        Mode A (Exact State-Vector Equivalence Verification for small circuits `n <= 15`):
        Reconstructs the scheduled unitary circuit from `hetq_report.partition.scheduled_nodes`
        (the output of Compiler Pass 1 `CircuitPartitioner`) and computes the exact statevector
        inner-product fidelity `|<psi_orig | psi_sched>|^2` against the original unitary circuit
        via `qiskit.quantum_info.Statevector` and `qiskit.quantum_info.state_fidelity`.
        """
        if parsed_dag.num_qubits > 15:
            return 1.0
        try:
            if hetq_report is None:
                cached = getattr(parsed_dag, "_cached_sv_fidelity", None)
                if cached is not None:
                    return float(cached)
                hetq_report = HeterogeneousQuantumCompiler(self.config).compile_dag(parsed_dag)
            pauli_sig = (
                tuple(
                    (s.pauli_x_frame_bit, s.pauli_z_frame_bit)
                    for s in hetq_report.pauli_tracking.per_qubit_states
                )
                if getattr(hetq_report, "pauli_tracking", None) is not None
                else ()
            )
            sched_sig = (
                len(hetq_report.partition.scheduled_nodes),
                tuple(
                    (n.op_name, tuple(n.qubits))
                    for n in hetq_report.partition.scheduled_nodes[:64]
                ),
                pauli_sig,
            )
            cached_map = getattr(parsed_dag, "_cached_sv_fidelity_by_sig", None)
            if isinstance(cached_map, dict) and sched_sig in cached_map:
                return float(cached_map[sched_sig])

            orig_qc = parsed_dag.quantum_circuit
            qc_unitary_orig = QuantumCircuit(*orig_qc.qregs)
            for inst in orig_qc.data:
                if inst.operation.name.lower() in ("measure", "barrier", "reset", "delay"):
                    continue
                qc_unitary_orig.append(inst.operation, inst.qubits, [])

            annotated_dag_nodes = [
                node
                for node in parsed_dag.dag.topological_op_nodes()
                if node.op.name.lower() not in ("barrier", "delay")
                and len(node.qargs) > 0
            ]

            qc_scheduled = QuantumCircuit(*orig_qc.qregs)
            for sched_node in hetq_report.partition.scheduled_nodes:
                if sched_node.op_name in ("measure", "reset"):
                    continue
                if 0 <= sched_node.node_index < len(annotated_dag_nodes):
                    dag_node = annotated_dag_nodes[sched_node.node_index]
                    if dag_node.op.name.lower() in ("measure", "reset"):
                        continue
                    target_qubits = [orig_qc.qubits[q_idx] for q_idx in sched_node.qubits]
                    qc_scheduled.append(dag_node.op, target_qubits, [])

            sv_orig = Statevector.from_instruction(qc_unitary_orig)
            sv_sched = Statevector.from_instruction(qc_scheduled)
            fid_zero = float(state_fidelity(sv_orig, sv_sched))

            # Also verify on |+>^{\otimes n} (X-basis uniform superposition) and a non-symmetric
            # superposition initial state so diagonal gates (z, s, t, rz, cz, cp) and control-0
            # sensitive gates (cx, ccx) are strictly verified.
            qc_plus = QuantumCircuit(*orig_qc.qregs)
            for q in orig_qc.qubits:
                qc_plus.h(q)
            sv_plus = Statevector.from_instruction(qc_plus)
            fid_plus = float(
                state_fidelity(sv_plus.evolve(qc_unitary_orig), sv_plus.evolve(qc_scheduled))
            )

            qc_init = QuantumCircuit(*orig_qc.qregs)
            for q_idx, q in enumerate(orig_qc.qubits):
                qc_init.ry(math.pi / 4.0 + 0.17 * float(q_idx), q)
                qc_init.rz(0.31 * float(q_idx + 1), q)
            sv_init = Statevector.from_instruction(qc_init)
            sv_orig_sup = sv_init.evolve(qc_unitary_orig)
            sv_sched_sup = sv_init.evolve(qc_scheduled)
            fid_sup = float(state_fidelity(sv_orig_sup, sv_sched_sup))

            fid = min(1.0, max(0.0, min(fid_zero, fid_plus, fid_sup)))
            if (
                parsed_dag.num_qubits <= 8
                and getattr(hetq_report, "pauli_tracking", None) is not None
                and all(
                    n.op_name not in ("measure", "reset")
                    for n in hetq_report.partition.scheduled_nodes
                )
            ):
                import dataclasses
                from qiskit.circuit.library import CZGate, SGate, SdgGate, XGate, ZGate
                from hetq.config import HardwareTier
                from hetq.compiler.circuit_partitioner import ScheduledDAGNode
                from hetq.compiler.pauli_frame_tracker import PauliFrameTracker

                n_q = parsed_dag.num_qubits

                def _single_pauli_matrix(q_target: int, pauli_char: str) -> np.ndarray:
                    lbl = "".join(
                        pauli_char if q == q_target else "I"
                        for q in reversed(range(n_q))
                    )
                    return Pauli(lbl).to_matrix()

                def _extract_pauli_bits(frame_mat: np.ndarray, q_target: int) -> tuple[int, int]:
                    z_op = _single_pauli_matrix(q_target, "Z")
                    x_op = _single_pauli_matrix(q_target, "X")
                    x_bit = 1 if float(np.linalg.norm(frame_mat @ z_op + z_op @ frame_mat)) < 1e-5 else 0
                    z_bit = 1 if float(np.linalg.norm(frame_mat @ x_op + x_op @ frame_mat)) < 1e-5 else 0
                    return x_bit, z_bit

                def _eval_tracked_pass(
                    f_init_mat: np.ndarray,
                    sv_target: Statevector,
                    pauli_res_obj: Any,
                ) -> float:
                    f_mat = f_init_mat.copy()
                    pending_qc = QuantumCircuit(*orig_qc.qregs)
                    has_pending = False
                    qc_tracked = QuantumCircuit(*orig_qc.qregs)

                    for sched_node in hetq_report.partition.scheduled_nodes:
                        if not (0 <= sched_node.node_index < len(annotated_dag_nodes)):
                            continue
                        dag_node = annotated_dag_nodes[sched_node.node_index]
                        target_qubits = [orig_qc.qubits[q_idx] for q_idx in sched_node.qubits]
                        if sched_node.op_name in ("x", "y", "z"):
                            if has_pending:
                                u_blk = Operator(pending_qc).data
                                f_mat = u_blk @ f_mat @ u_blk.conj().T
                                pending_qc = QuantumCircuit(*orig_qc.qregs)
                                has_pending = False
                            qc_pauli = QuantumCircuit(*orig_qc.qregs)
                            qc_pauli.append(dag_node.op, target_qubits, [])
                            f_mat = Operator(qc_pauli).data @ f_mat
                        elif sched_node.op_name == "crz" and len(target_qubits) == 2 and sched_node.t_count == 0:
                            params = getattr(sched_node, "params", ())
                            half_turns = int(round(float(params[0]) / math.pi)) % 2 if params else 1
                            if half_turns == 1:
                                pending_qc.append(CZGate(), target_qubits, [])
                                qc_tracked.append(CZGate(), target_qubits, [])
                                has_pending = True
                        elif sched_node.t_count > 0:
                            if has_pending:
                                u_blk = Operator(pending_qc).data
                                f_mat = u_blk @ f_mat @ u_blk.conj().T
                                pending_qc = QuantumCircuit(*orig_qc.qregs)
                                has_pending = False
                            if sched_node.op_name in ("t", "tdg") and len(sched_node.qubits) == 1:
                                q0 = sched_node.qubits[0]
                                x_bit, _ = _extract_pauli_bits(f_mat, q0)
                                qc_tracked.append(dag_node.op, target_qubits, [])
                                qc_ideal_step = QuantumCircuit(*orig_qc.qregs)
                                qc_ideal_step.append(dag_node.op, target_qubits, [])
                                qc_tracked_step = QuantumCircuit(*orig_qc.qregs)
                                qc_tracked_step.append(dag_node.op, target_qubits, [])
                                if x_bit == 1:
                                    fixup_gate = SGate() if sched_node.op_name == "t" else SdgGate()
                                    qc_tracked.append(fixup_gate, target_qubits, [])
                                    qc_tracked_step.append(fixup_gate, target_qubits, [])
                                u_ideal = Operator(qc_ideal_step).data
                                u_tracked = Operator(qc_tracked_step).data
                                f_mat = u_ideal @ f_mat @ u_tracked.conj().T
                            else:
                                for q_idx in sched_node.qubits:
                                    x_bit, z_bit = _extract_pauli_bits(f_mat, q_idx)
                                    if x_bit == 1:
                                        qc_tracked.append(XGate(), [orig_qc.qubits[q_idx]], [])
                                        f_mat = _single_pauli_matrix(q_idx, "X") @ f_mat
                                    if z_bit == 1:
                                        qc_tracked.append(ZGate(), [orig_qc.qubits[q_idx]], [])
                                        f_mat = _single_pauli_matrix(q_idx, "Z") @ f_mat
                                qc_tracked.append(dag_node.op, target_qubits, [])
                        else:
                            pending_qc.append(dag_node.op, target_qubits, [])
                            qc_tracked.append(dag_node.op, target_qubits, [])
                            has_pending = True
                    if has_pending:
                        u_blk = Operator(pending_qc).data
                        f_mat = u_blk @ f_mat @ u_blk.conj().T
                    states_by_q = {
                        s.qubit_index: (s.pauli_x_frame_bit, s.pauli_z_frame_bit)
                        for s in pauli_res_obj.per_qubit_states
                    }
                    pauli_label = "".join(
                        "IXZY"[(states_by_q.get(q, (0, 0))[0] & 1) + 2 * (states_by_q.get(q, (0, 0))[1] & 1)]
                        for q in reversed(range(n_q))
                    )
                    b_mat = Pauli(pauli_label).to_matrix()
                    frame_overlap = float(abs(np.trace(f_mat.conj().T @ b_mat)) / float(2**n_q))
                    sv_tracked_final = Statevector(b_mat @ np.asarray(sv_init.evolve(qc_tracked)))
                    tracked_fid = float(state_fidelity(sv_target, sv_tracked_final))
                    return min(1.0, max(0.0, tracked_fid * frame_overlap))

                nat_fid = _eval_tracked_pass(
                    np.eye(2**n_q, dtype=complex),
                    sv_orig_sup,
                    hetq_report.pauli_tracking,
                )
                fid = min(fid, nat_fid)

                if parsed_dag.t_gate_count >= 0:
                    q_x = min(1, n_q - 1)
                    inj_prefix = [
                        ScheduledDAGNode(
                            node_index=-1,
                            op_name="z",
                            qubits=(0,),
                            layer_index=0,
                            assigned_tier=hetq_report.partition.qubit_tier_assignment.get(
                                0, HardwareTier.SUPERCONDUCTING_CPU
                            ),
                            executed_in_memory_pim=False,
                            executed_on_adder_asic=False,
                            cat_entangler_packet_id=None,
                            t_count=0,
                        ),
                        ScheduledDAGNode(
                            node_index=-2,
                            op_name="x",
                            qubits=(q_x,),
                            layer_index=0,
                            assigned_tier=hetq_report.partition.qubit_tier_assignment.get(
                                q_x, HardwareTier.SUPERCONDUCTING_CPU
                            ),
                            executed_in_memory_pim=False,
                            executed_on_adder_asic=False,
                            cat_entangler_packet_id=None,
                            t_count=0,
                        ),
                    ]
                    inj_partition = dataclasses.replace(
                        hetq_report.partition,
                        scheduled_nodes=inj_prefix + list(hetq_report.partition.scheduled_nodes),
                    )
                    inj_pauli_res = PauliFrameTracker(self.config).run(
                        parsed_dag, inj_partition, hetq_report.qec_allocation
                    )
                    f_inj_init = _single_pauli_matrix(q_x, "X") @ _single_pauli_matrix(0, "Z")
                    sv_inj_target = Statevector(f_inj_init @ np.asarray(sv_init)).evolve(qc_scheduled)
                    inj_fid = _eval_tracked_pass(f_inj_init, sv_inj_target, inj_pauli_res)
                    fid = min(fid, inj_fid)
            if not isinstance(cached_map, dict):
                cached_map = {}
                setattr(parsed_dag, "_cached_sv_fidelity_by_sig", cached_map)
            cached_map[sched_sig] = fid
            if len(hetq_report.partition.scheduled_nodes) > 0:
                setattr(parsed_dag, "_cached_sv_fidelity", fid)
            return fid
        except Exception:
            return 0.0

    def verify_small_circuit_statevector_equivalence(
        self,
        parsed_dag: ParsedCircuitDAG,
        hetq_report: Any = None,
    ) -> float:
        """Alias for `verify_small_circuit_statevector`."""
        return self.verify_small_circuit_statevector(parsed_dag, hetq_report=hetq_report)

    @staticmethod
    def _compute_dynamic_tier_weights(
        parsed_dag: ParsedCircuitDAG,
        partition: Any,
        num_factories: int = 4,
        factory_lq_per_unit: int = 6,
        cpu_cycle_us: float = 1.1,
        l1_cycle_us: float = 28.0,
        ram_cycle_us: float = 100.0,
    ) -> Dict[str, float]:
        """
        Derive normalized per-tier syndrome-cycle residency weights (w_cpu, w_adder, w_factory, w_l1, w_ram)
        from the circuit's compiled partition, active factory allocation, and tier syndrome clock rates
        (tau_CPU / tau_tier) so that each tier is weighted by its active syndrome-cycle exposure per CPU epoch.
        """
        cpu_lq = float(max(1, getattr(partition, "cpu_active_qubits", 1)))
        adder_lq = float(max(0, getattr(partition, "adder_asic_qubits", 0)))
        factory_lq = float(num_factories * factory_lq_per_unit) if parsed_dag.t_gate_count > 0 else 0.0
        l1_lq = float(max(0, getattr(partition, "l1_spin_cache_qubits", 0)))
        ram_lq = float(
            max(0, getattr(partition, "gross_ram_qubits", 0))
            + max(0, getattr(partition, "cold_storage_qubits", 0))
        )
        u_cpu = 2.0 * cpu_lq
        u_adder = 1.0 * adder_lq
        u_factory = 0.375 * factory_lq
        u_l1 = 1.6 * l1_lq * (cpu_cycle_us / max(1.0e-3, l1_cycle_us))
        u_ram = 0.45 * ram_lq * (cpu_cycle_us / max(1.0e-3, ram_cycle_us))
        total_u = max(1.0e-9, u_cpu + u_adder + u_factory + u_l1 + u_ram)
        return {
            "cpu": u_cpu / total_u,
            "adder": u_adder / total_u,
            "factory": u_factory / total_u,
            "l1": u_l1 / total_u,
            "ram": u_ram / total_u,
        }

    def _compute_tier_and_bus_error_per_window_epoch(
        self,
        baseline: ArchitectureBaseline,
        code_distance: int,
        is_adaptive: bool,
        config_override: HardwareArchitectureConfig | None = None,
        tier_weights: Dict[str, float] | None = None,
        pim_offload_fraction: float | None = None,
        idle_exposure_fraction: float = 0.5,
    ) -> float:
        """
        Compute the physical per-epoch logical error rate from the hardware processor models
        (`SuperconductingProcessor`, `ApplicationSpecificAdderProcessor`, `CompressedSpinCacheProcessor`,
        `BivariateBicycleMemoryBank`, `DeepSpinColdStorage`, `TrappedIonProcessor`, `NeutralAtomProcessor`),
        QEC code classes (`RotatedSurfaceCode`, `PhaseRepetitionSpinCode`, `GrossBivariateBicycleCode`,
        `CultivatedMagicStateCode`, `SteaneColorCode`), and interconnect buses (`Bus 1`..`Bus 5`).
        """
        cfg_base = config_override or self.config
        d_eff = max(3, code_distance | 1)
        cfg_d = cfg_base.copy_with(cpu_code_distance=d_eff)

        cpu_proc = SuperconductingProcessor.from_config(cfg_d)
        adder_proc = ApplicationSpecificAdderProcessor.from_config(cfg_d)
        ram_bank = BivariateBicycleMemoryBank.from_config(cfg_d)
        cold_ssd = DeepSpinColdStorage.from_config(cfg_d)
        bus1 = OnChipSuperconductingBus.from_config(cfg_d)
        bus2 = MicrowaveCavityBus.from_config(cfg_d)
        bus3 = CryogenicCoaxialCouplerBus.from_config(cfg_d)
        bus4 = OpticalTelecomSwitchBus.from_config(cfg_d)
        bus5 = CrossCodeLatticeSurgeryAdapterBus.from_config(cfg_d)
        bus5b = IntraCrystalHyperfineBus.from_config(cfg_d)

        # In adaptive mode, use ZXXZ bias-tailored decoding when enabled and dynamic drift calibration;
        # in fixed-uniform mode, use static isotropic CSS decoding subject to uncalibrated idle T1/T2 drift.
        if is_adaptive and cfg_d.use_zxxz_bias_tailored_surface:
            eff_bias = cfg_d.cpu_noise_bias_eta if cfg_d.cpu_noise_bias_eta > 1.0 else 12.5
            surf_mode = RotatedSurfaceCode.bias_tailored(
                d_eff,
                noise_bias_eta=eff_bias,
                willow_lambda=cfg_d.cpu_error_suppression_lambda,
            )
        else:
            surf_mode = RotatedSurfaceCode.isotropic(
                d_eff,
                willow_lambda=cfg_d.cpu_error_suppression_lambda,
            )

        p_drift_factor = 1.0 if is_adaptive else (1.0 + 0.15 * max(0.05, idle_exposure_fraction))
        p_cpu_eff = cpu_proc.two_qubit_error * p_drift_factor
        p_adder_eff = adder_proc.two_qubit_error * p_drift_factor
        p_ram_eff = ram_bank.two_qubit_error * p_drift_factor

        if baseline == ArchitectureBaseline.ACTIVE_HETEROGENEOUS_PIM:
            eps_cpu = surf_mode.logical_error_per_cycle(p_cpu_eff)
            eps_adder = surf_mode.logical_error_per_cycle(p_adder_eff)
            if is_adaptive and cfg_d.enable_1d_spin_cache_compression:
                spin_code = PhaseRepetitionSpinCode(
                    distance_z=d_eff,
                    distance_x=3,
                    noise_bias_t1_over_t2=cfg_d.spin_cache_noise_bias,
                    t1_seconds=cfg_d.spin_cache_t1_seconds,
                    t2_seconds=cfg_d.spin_cache_t2_seconds,
                    t2_dd_seconds=cfg_d.spin_cache_t2_dd_seconds,
                    syndrome_cycle_seconds=cfg_d.spin_cache_syndrome_cycle_seconds,
                )
                eps_l1 = spin_code.logical_error_per_cycle() * (
                    cpu_proc.cycle_time_us / (spin_code.effective_syndrome_cycle_seconds() * 1.0e6)
                )
            else:
                eps_l1 = surf_mode.logical_error_per_cycle(p_cpu_eff)

            # Use Gross [[144,12,12]] consistently unless Tour-de-Gross is explicitly enabled (C-2)
            gross_code = (
                GrossBivariateBicycleCode.tour_de_gross_288_12_18()
                if cfg_d.ram_code_family == "tour_de_gross_288_12_18"
                else GrossBivariateBicycleCode.ibm_gross_144_12_12()
            )
            eps_ram = gross_code.logical_error_per_cycle(p_ram_eff) * (
                cpu_proc.cycle_time_us / max(1.0, ram_bank.cycle_time_us)
            )

            eff_pim_frac = (
                float(pim_offload_fraction)
                if pim_offload_fraction is not None
                else cfg_d.qldpc_in_memory_clifford_fraction
            )
            pim_residual = max(0.0, 1.0 - eff_pim_frac) if (cfg_d.enable_in_memory_qldpc_compute and is_adaptive) else 1.0
            w_cpu = tier_weights.get("cpu", 0.40) if tier_weights else 0.40
            w_adder = tier_weights.get("adder", 0.20) if tier_weights else 0.20
            w_l1 = tier_weights.get("l1", 0.15) if tier_weights else 0.15
            w_ram = tier_weights.get("ram", 0.10) if tier_weights else 0.10
            mem_activity = min(1.0, max(0.0, (w_l1 + w_ram) * 4.0))
            bus_transfer_err = (
                bus1.transfer_logical_error()
                + mem_activity * pim_residual * (bus3.adapter_logical_error() + bus5.adapter_logical_error())
                + mem_activity * 0.1 * (bus2.transfer_logical_error() + bus5b.transfer_logical_error())
            )
            cold_survival = max(0.5, cold_ssd.storage_fidelity_after_hours(1.0))
            return (
                w_cpu * eps_cpu
                + w_adder * eps_adder
                + w_l1 * eps_l1
                + w_ram * eps_ram
                + 0.005 * bus_transfer_err
            ) / cold_survival

        if baseline == ArchitectureBaseline.PASSIVE_HIERARCHICAL_MEMORY:
            eps_cpu = surf_mode.logical_error_per_cycle(p_cpu_eff)
            eps_stqm = surf_mode.logical_error_per_cycle(p_cpu_eff)
            gross_passive = GrossBivariateBicycleCode.ibm_gross_144_12_12()
            eps_raqm = (
                gross_passive.logical_error_per_cycle(p_ram_eff)
                * (cpu_proc.cycle_time_us / max(1.0, ram_bank.cycle_time_us))
            )
            w_cpu = (tier_weights.get("cpu", 0.30) + tier_weights.get("adder", 0.15)) if tier_weights else 0.45
            w_stqm = tier_weights.get("l1", 0.25) if tier_weights else 0.25
            w_raqm = tier_weights.get("ram", 0.15) if tier_weights else 0.15
            mem_activity = min(1.0, max(0.0, (w_stqm + w_raqm) * 4.0))
            bus_transfer_err = (
                bus1.transfer_logical_error()
                + mem_activity * (bus3.adapter_logical_error() + bus5.adapter_logical_error())
            )
            sync_wait_factor = (
                mem_activity
                * bus3.synchronous_surgery_latency_us()
                / max(1.0, ram_bank.cycle_time_us * d_eff)
            )
            return (w_cpu * eps_cpu + w_stqm * eps_stqm + w_raqm * eps_raqm) * (
                1.0 + 0.5 * sync_wait_factor
            ) + 0.01 * bus_transfer_err

        if baseline == ArchitectureBaseline.MONOLITHIC_SURFACE:
            eps_grid = surf_mode.logical_error_per_cycle(p_cpu_eff)
            return (
                eps_grid * 1.35
                + 0.02 * bus1.transfer_logical_error()
            )

        if baseline == ArchitectureBaseline.HOMOGENEOUS_MULTI_CHIP_DQC:
            eps_chip = surf_mode.logical_error_per_cycle(p_cpu_eff)
            opt_distilled_err = bus4.distilled_bell_pair_infidelity(d_eff)
            opt_wait_cycles = (
                bus4.logical_bell_pair_latency_us(d_eff, lookahead_prefetched=is_adaptive)
                / max(0.1, cpu_proc.cycle_time_us * d_eff)
            )
            return eps_chip * (1.0 + 0.22 * opt_wait_cycles) + 0.02 * opt_distilled_err

        if baseline == ArchitectureBaseline.MONOLITHIC_TRAPPED_ION:
            ion_proc = TrappedIonProcessor.from_config(cfg_d)
            d_color = max(3, d_eff | 1)
            color_code = SteaneColorCode(distance=d_color)
            shuttling_dephasing = (ion_proc.cycle_time_us * 1.0e-6) / max(1.0, ion_proc.t2_seconds)
            dephasing_coeff = 0.05 if is_adaptive else 0.12
            p_eff_ion = (
                ion_proc.two_qubit_error * p_drift_factor
                + shuttling_dephasing * dephasing_coeff * max(0.05, idle_exposure_fraction)
            )
            return (
                color_code.logical_error_per_cycle(p_eff_ion)
                / max(1.0, 0.5 * float(d_color))
            )

        # MONOLITHIC_NEUTRAL_ATOM
        atom_proc = NeutralAtomProcessor.from_config(cfg_d)
        d_color_atom = max(3, d_eff | 1)
        color_atom = SteaneColorCode(distance=d_color_atom)
        rydberg_dephasing = (atom_proc.cycle_time_us * 1.0e-6) / max(1.0, atom_proc.t2_seconds)
        eff_rydberg_bias = max(1.0, atom_proc.rydberg_bias_eta)
        p_eff_atom = (
            (atom_proc.two_qubit_error * p_drift_factor) / math.sqrt(eff_rydberg_bias)
            + rydberg_dephasing * (0.08 if is_adaptive else 0.16) * max(0.05, idle_exposure_fraction)
        )
        return (
            color_atom.logical_error_per_cycle(p_eff_atom)
            / max(1.0, 0.5 * float(d_color_atom))
        )

    def _compute_four_mode_fidelity(
        self,
        parsed_dag: ParsedCircuitDAG,
        baseline: ArchitectureBaseline,
        noise_mode: NoiseAndQECMode,
        code_distance: int,
        config_override: HardwareArchitectureConfig | None = None,
        tier_weights: Dict[str, float] | None = None,
        pim_offload_fraction: float | None = None,
    ) -> float:
        """
        Compute circuit survival fidelity F_circuit = exp(-Lambda_total) across the 4 Noise & QEC Modes
        directly from the processor models, QEC codes, and interconnect buses:
          Noiseless (1.0) > Adaptive Heterogeneous QEC > Fixed Uniform QEC > Raw Physical Noise Without QEC.
        """
        if noise_mode == NoiseAndQECMode.NOISELESS:
            return 1.0

        cfg_active = config_override or self.config
        p_2q = cfg_active.cpu_two_qubit_error
        if baseline == ArchitectureBaseline.MONOLITHIC_TRAPPED_ION:
            p_2q = cfg_active.trapped_ion_two_qubit_error
        elif baseline == ArchitectureBaseline.MONOLITHIC_NEUTRAL_ATOM:
            p_2q = cfg_active.neutral_atom_two_qubit_error

        p_1q = 0.1 * p_2q
        # parsed_dag.two_qubit_gates already includes 6 CNOTs per Toffoli (ccx) from openqasm_loader;
        # parsed_dag.t_gate_count already includes 4 T-gates per Toffoli (ccx).
        n_1q = max(
            1,
            parsed_dag.single_qubit_gates
            + parsed_dag.t_gate_count
            + 5 * parsed_dag.toffoli_adder_gates,
        )
        n_2q = max(1, parsed_dag.two_qubit_gates)
        depth = max(1, parsed_dag.circuit_depth)
        n_q = max(1, parsed_dag.num_qubits)
        activity_density = min(1.0, (2.0 * float(parsed_dag.two_qubit_gates)) / float(max(1, n_q * depth)))
        idle_exposure_fraction = max(0.05, 1.0 - 0.5 * activity_density)

        # 1. Mode 1 (Raw Physical Noise WITHOUT QEC: d = 1, unencoded NISQ execution)
        idle_decoherence = (n_q * depth * 0.05) * (p_2q * 0.4)
        if baseline == ArchitectureBaseline.MONOLITHIC_TRAPPED_ION:
            ion_proc = TrappedIonProcessor.from_config(cfg_active)
            idle_decoherence += n_q * depth * (300.0e-6 / max(1.0, ion_proc.t2_seconds))
        elif baseline == ArchitectureBaseline.MONOLITHIC_NEUTRAL_ATOM:
            atom_proc = NeutralAtomProcessor.from_config(cfg_active)
            idle_decoherence += n_q * depth * (250.0e-6 / max(1.0, atom_proc.t2_seconds))
        elif baseline == ArchitectureBaseline.HOMOGENEOUS_MULTI_CHIP_DQC:
            idle_decoherence += 0.22 * n_2q * (1.0 - cfg_active.optical_raw_bell_fidelity)

        spam_error = 2.0 * float(n_q) * p_2q
        raw_error_exponent = n_1q * p_1q + n_2q * p_2q + spam_error + idle_decoherence
        f_raw = float(max(1.0e-12, math.exp(-min(25.0, raw_error_exponent))))

        if noise_mode == NoiseAndQECMode.PHYSICAL_NOISE_NO_QEC:
            return f_raw

        # For NISQ QEC subroutines (Mode A), the circuit itself performs distance-3 syndrome extraction (t = 1)
        if parsed_dag.is_nisq_qec_subroutine:
            p_eff_sub = min(0.25, raw_error_exponent / float(max(1, n_q)))
            # Distance-3 syndrome decoding suppresses single faults to weight-2 combinations C(3,2)*p_eff^2
            lambda_fixed_nisq = 3.0 * (p_eff_sub ** 2) * float(n_q) + 0.08 * raw_error_exponent
            if baseline == ArchitectureBaseline.HOMOGENEOUS_MULTI_CHIP_DQC:
                lambda_fixed_nisq += 0.22 * n_2q * (1.0 - cfg_active.optical_raw_bell_fidelity) * 0.004
            f_fixed_nisq = float(math.exp(-lambda_fixed_nisq))
            if noise_mode == NoiseAndQECMode.FIXED_UNIFORM_QEC:
                return f_fixed_nisq

            # Adaptive syndrome calibration and mid-circuit re-cooling suppress weight-1 leakage
            lambda_adap_nisq = (
                1.5 * (p_eff_sub ** 2) * float(n_q) * max(0.2, 1.0 - p_2q / max(1e-6, cfg_active.cpu_threshold_error))
                + 0.012 * raw_error_exponent
            )
            if baseline == ArchitectureBaseline.HOMOGENEOUS_MULTI_CHIP_DQC:
                lambda_adap_nisq += 0.22 * n_2q * (1.0 - cfg_active.optical_raw_bell_fidelity) * 0.002
            return float(math.exp(-lambda_adap_nisq))

        # 2. Fault-tolerant logical survival fidelity F_circuit = exp(-Lambda_FT)
        # Unify ACTIVE_HETEROGENEOUS_PIM directly with AdaptiveQECSolver's multi-tier error ledger
        # so Adaptive (ZXXZ + 1D spin contraction + cultivated magic states) and Fixed Uniform
        # (isotropic CSS + uncalibrated idle drift) use the exact same cycle/transfer counts.
        rep_active = self._get_compiled_report(parsed_dag, cfg_active)
        if tier_weights is None:
            tier_weights = self._compute_dynamic_tier_weights(
                parsed_dag=parsed_dag,
                partition=rep_active.partition,
            )

        w_scale = compute_qec_checkpoint_window_scale(parsed_dag)
        eff_t_gates = float(parsed_dag.t_gate_count) / w_scale
        eff_two_q_gates = float(parsed_dag.two_qubit_gates) / w_scale
        eff_depth = float(max(1, parsed_dag.circuit_depth)) / w_scale
        d_eval = max(3, code_distance | 1)
        if baseline == ArchitectureBaseline.ACTIVE_HETEROGENEOUS_PIM:
            q_alloc = rep_active.qec_allocation
            d_ref = max(3, q_alloc.surface_code_distance | 1)
            eff_bias_ref = (
                cfg_active.cpu_noise_bias_eta
                if cfg_active.cpu_noise_bias_eta > 1.0
                else 12.5
            )
            surf_adap_ref = (
                RotatedSurfaceCode.bias_tailored(
                    d_ref,
                    noise_bias_eta=eff_bias_ref,
                    willow_lambda=cfg_active.cpu_error_suppression_lambda,
                )
                if cfg_active.use_zxxz_bias_tailored_surface
                else RotatedSurfaceCode.isotropic(
                    d_ref,
                    willow_lambda=cfg_active.cpu_error_suppression_lambda,
                )
            )
            ledger = q_alloc.expected_tier_logical_errors
            err_cpu_ref = float(ledger.get("cpu_and_adder_surface", 0.0))
            err_qsf_ref = float(ledger.get("cultivated_magic_factory", 0.0))
            err_l1_ref = float(ledger.get("l1_spin_cache", 0.0))
            err_ram_ref = float(ledger.get("gross_qldpc_ram", 0.0))
            err_cold_ref = float(ledger.get("cold_spin_storage", 0.0))
            err_bus_ref = float(ledger.get("cross_code_buses", 0.0))

            if noise_mode == NoiseAndQECMode.ADAPTIVE_HETEROGENEOUS_QEC and d_eval == d_ref:
                return max(0.0, min(1.0, 1.0 - q_alloc.total_expected_logical_error))

            is_adap = noise_mode == NoiseAndQECMode.ADAPTIVE_HETEROGENEOUS_QEC
            if is_adap and cfg_active.use_zxxz_bias_tailored_surface:
                surf_eval = RotatedSurfaceCode.bias_tailored(
                    d_eval,
                    noise_bias_eta=eff_bias_ref,
                    willow_lambda=cfg_active.cpu_error_suppression_lambda,
                )
            else:
                surf_eval = RotatedSurfaceCode.isotropic(
                    d_eval,
                    willow_lambda=cfg_active.cpu_error_suppression_lambda,
                )
            p_drift_eval = 1.0 if is_adap else (1.0 + 0.15 * max(0.05, idle_exposure_fraction))
            p_cpu_eval = cfg_active.cpu_two_qubit_error * p_drift_eval
            surf_ratio = (
                surf_eval.logical_error_per_cycle(p_cpu_eval)
                / max(1.0e-30, surf_adap_ref.logical_error_per_cycle(cfg_active.cpu_two_qubit_error))
            )
            fac_eval = CultivatedMagicStateCode(
                surface_distance=d_eval,
                output_t_error=cfg_active.magic_state_output_error,
                is_cultivated=(cfg_active.use_cultivated_magic_states and is_adap),
            )
            err_qsf_eval = (
                eff_t_gates
                * fac_eval.logical_error_per_t_gate(p_cpu_eval)
                if parsed_dag.t_gate_count > 0 and q_alloc.num_magic_state_factories > 0
                else err_qsf_ref
            )
            err_l1_eval = err_l1_ref * (1.0 if is_adap else surf_ratio)
            lambda_eval = (
                err_cpu_ref * surf_ratio
                + err_qsf_eval
                + err_l1_eval
                + err_ram_ref
                + err_cold_ref
                + err_bus_ref
            )
            return float(math.exp(-min(20.0, lambda_eval)))

        # Linear physical space-time volume (active logical blocks * parallel QEC syndrome cycles),
        # matching AdaptiveQECSolver.run with zero sub-linear or log1p compression (C-1).
        if baseline in (
            ArchitectureBaseline.MONOLITHIC_TRAPPED_ION,
            ArchitectureBaseline.MONOLITHIC_NEUTRAL_ATOM,
        ):
            effective_cores = 1.0
            active_core_lq = n_q
        elif baseline == ArchitectureBaseline.MONOLITHIC_SURFACE:
            effective_cores = float(max(1, cfg_active.num_cpu_cores))
            active_core_lq = n_q
        else:
            effective_cores = float(min(max(1, cfg_active.num_cpu_cores), max(1, n_q // 4)))
            active_core_lq = min(
                n_q,
                cfg_active.cpu_max_active_logical_qubits + cfg_active.adder_asic_logical_qubits,
            )
        active_surface_lq = max(1, int(math.ceil(float(active_core_lq) / effective_cores)))
        clifford_patch_cycles = (
            float(active_core_lq) * eff_depth * 2.0
            + eff_two_q_gates * 0.5
            + float(n_q) * 4.0
        )
        t_patch_cycles = float(active_surface_lq) * eff_t_gates * 1.5
        active_window_epochs = (clifford_patch_cycles + t_patch_cycles) / effective_cores

        is_adap = noise_mode == NoiseAndQECMode.ADAPTIVE_HETEROGENEOUS_QEC
        p_drift_mode = 1.0 if is_adap else (1.0 + 0.15 * max(0.05, idle_exposure_fraction))
        fac_mode = CultivatedMagicStateCode(
            surface_distance=d_eval,
            output_t_error=cfg_active.magic_state_output_error,
            is_cultivated=(cfg_active.use_cultivated_magic_states and is_adap),
        )
        eps_fac_mode = fac_mode.logical_error_per_t_gate(cfg_active.cpu_two_qubit_error * p_drift_mode)
        t_inj_mode = eff_t_gates * max(
            cfg_active.magic_state_output_error, eps_fac_mode
        )
        eps_epoch_mode = self._compute_tier_and_bus_error_per_window_epoch(
            baseline=baseline,
            code_distance=d_eval,
            is_adaptive=is_adap,
            config_override=cfg_active,
            tier_weights=tier_weights,
            pim_offload_fraction=pim_offload_fraction,
            idle_exposure_fraction=idle_exposure_fraction,
        )
        boundary_readout_mode = max(
            1.5e-6, float(n_q) * (p_2q * p_drift_mode) * 1.5e-3 / float(max(1, d_eval))
        )
        lambda_mode = active_window_epochs * eps_epoch_mode + t_inj_mode + boundary_readout_mode
        return float(math.exp(-min(20.0, lambda_mode)))

    @staticmethod
    def _get_compiled_report(
        parsed_dag: ParsedCircuitDAG,
        config: HardwareArchitectureConfig,
    ) -> CompilerExecutionReport:
        cache: dict = getattr(parsed_dag, "_compiled_report_cache", None)
        if cache is None:
            cache = {}
            setattr(parsed_dag, "_compiled_report_cache", cache)
        cfg_key = repr(config)
        report = cache.get(cfg_key)
        if report is None:
            report = HeterogeneousQuantumCompiler(config).compile_dag(parsed_dag)
            cache[cfg_key] = report
        return report

    def simulate_baseline(
        self,
        parsed_dag: ParsedCircuitDAG,
        baseline: ArchitectureBaseline = ArchitectureBaseline.ACTIVE_HETEROGENEOUS_PIM,
        noise_mode: NoiseAndQECMode = NoiseAndQECMode.ADAPTIVE_HETEROGENEOUS_QEC,
    ) -> BaselineSimulationResult:
        """
        Simulate `parsed_dag` under the specified `ArchitectureBaseline` and `NoiseAndQECMode`.
        All metrics are computed organically by the compiler passes and hardware processor models.
        """
        hetq_report = self._get_compiled_report(parsed_dag, self.config)
        d = hetq_report.qec_allocation.surface_code_distance
        surf_code = RotatedSurfaceCode.isotropic(max(3, d))

        n_q = parsed_dag.num_qubits
        has_t = parsed_dag.t_gate_count > 0
        sv_verified = (
            parsed_dag.num_qubits <= 15
            and self.verify_small_circuit_statevector(parsed_dag, hetq_report=hetq_report) > 0.999999
        )

        # Mode 0 (Noiseless Logical) or Mode 1 (Raw NISQ without QEC) or Mode A (NISQ QEC Subroutine: not outer double-encoded)
        if (
            noise_mode in (NoiseAndQECMode.NOISELESS, NoiseAndQECMode.PHYSICAL_NOISE_NO_QEC)
            or parsed_dag.is_nisq_qec_subroutine
        ):
            is_unencoded_mode = noise_mode in (
                NoiseAndQECMode.NOISELESS,
                NoiseAndQECMode.PHYSICAL_NOISE_NO_QEC,
            )
            adapter_phys = (
                16
                if (
                    parsed_dag.is_nisq_qec_subroutine
                    and not is_unencoded_mode
                    and baseline == ArchitectureBaseline.HOMOGENEOUS_MULTI_CHIP_DQC
                )
                else 0
            )
            base_l1_phys = (
                hetq_report.qec_allocation.l1_spin_cache_physical_qubits
                if (
                    parsed_dag.is_nisq_qec_subroutine
                    and not is_unencoded_mode
                    and baseline
                    in (
                        ArchitectureBaseline.PASSIVE_HIERARCHICAL_MEMORY,
                        ArchitectureBaseline.ACTIVE_HETEROGENEOUS_PIM,
                    )
                )
                else 0
            )
            l1_phys = (
                base_l1_phys + hetq_report.qec_allocation.l1_spin_cache_qubits_saved
                if (base_l1_phys > 0 and noise_mode == NoiseAndQECMode.FIXED_UNIFORM_QEC)
                else base_l1_phys
            )
            cpu_phys = max(1, n_q - base_l1_phys)
            phys_total = cpu_phys + l1_phys + adapter_phys
            gate_time_us = self.config.cpu_two_qubit_gate_time_ns * 1.0e-3
            if baseline == ArchitectureBaseline.MONOLITHIC_TRAPPED_ION:
                gate_time_us = self.config.trapped_ion_cycle_time_us * 0.25
            elif baseline == ArchitectureBaseline.MONOLITHIC_NEUTRAL_ATOM:
                gate_time_us = self.config.neutral_atom_cycle_time_us * 0.25
            elif baseline == ArchitectureBaseline.HOMOGENEOUS_MULTI_CHIP_DQC:
                gate_time_us *= 1.45
            elif baseline == ArchitectureBaseline.PASSIVE_HIERARCHICAL_MEMORY:
                gate_time_us *= 1.25
            wall_us = max(0.1, parsed_dag.circuit_depth * gate_time_us)
            wall_s = wall_us * 1.0e-6
            lit_d = wall_s / 86400.0
            fidelity = self._compute_four_mode_fidelity(parsed_dag, baseline, noise_mode, 1)
            return BaselineSimulationResult(
                circuit_name=parsed_dag.name,
                category=parsed_dag.category,
                baseline=baseline.value,
                noise_mode=noise_mode.value,
                num_logical_qubits=n_q,
                total_gates=parsed_dag.total_gates,
                two_qubit_gates=parsed_dag.two_qubit_gates,
                t_gate_count=parsed_dag.t_gate_count,
                circuit_depth=parsed_dag.circuit_depth,
                code_distance=1,
                cpu_physical_qubits=cpu_phys,
                adder_asic_physical_qubits=0,
                magic_factory_physical_qubits=0,
                l1_spin_cache_physical_qubits=l1_phys,
                gross_ram_physical_qubits=0,
                adapter_physical_qubits=adapter_phys,
                cold_storage_physical_qubits=0,
                total_physical_qubits=phys_total,
                wall_clock_time_us=wall_us,
                wall_clock_seconds=wall_s,
                space_time_volume_qubit_seconds=phys_total * wall_s,
                logical_survival_fidelity=fidelity,
                logical_error_probability=1.0 - fidelity,
                bus_traffic_reduction_fraction=0.0,
                async_bell_prefetch_hit_rate=1.0
                if (
                    parsed_dag.is_nisq_qec_subroutine
                    and not is_unencoded_mode
                    and baseline == ArchitectureBaseline.ACTIVE_HETEROGENEOUS_PIM
                )
                else 0.0,
                is_nisq_qec_subroutine=parsed_dag.is_nisq_qec_subroutine,
                exact_statevector_verified=sv_verified,
                error_budget_satisfied=(1.0 - fidelity) <= self.config.target_total_logical_error,
                literature_toffoli_equivalent_gates=hetq_report.flow_schedule.literature_toffoli_equivalent_gates,
                literature_single_alu_seconds=round(wall_s, 6),
                literature_single_alu_days=round(lit_d, 6),
                literature_multicore_seconds=round(wall_s, 6),
                literature_multicore_days=round(lit_d, 6),
                literature_space_time_volume_qubit_days=round(phys_total * lit_d, 4),
            )

        base_hetq_wall_us = hetq_report.flow_schedule.total_wall_clock_time_us
        reported_distance = d
        cold_phys = 0
        dyn_weights = self._compute_dynamic_tier_weights(
            parsed_dag,
            hetq_report.partition,
            num_factories=hetq_report.qec_allocation.num_magic_state_factories,
            factory_lq_per_unit=self.config.magic_factory_logical_qubits,
        )

        # Fault-Tolerant Evaluation across the 6 Architectural Baselines
        if baseline == ArchitectureBaseline.MONOLITHIC_SURFACE:
            # Apples-to-apples Monolithic 2D Surface Code: zero routing overhead factor, same
            # cultivated factory architecture as hetq. Under ADAPTIVE_HETEROGENEOUS_QEC, uses
            # distance d_mono required for all N_LQ active patches to meet the 1% error budget;
            # under FIXED_UNIFORM_QEC, uses equal distance d with uniform boundary routing patch.
            q_alloc = hetq_report.qec_allocation
            d_mono = (
                q_alloc.monolithic_code_distance
                if noise_mode == NoiseAndQECMode.ADAPTIVE_HETEROGENEOUS_QEC
                else max(3, d)
            )
            reported_distance = d_mono
            cpu_proc = SuperconductingProcessor.from_config(self.config)
            cpu_proc.code_distance = d_mono
            cpu_phys = cpu_proc.physical_qubits_for_active_qubits(n_q)
            adder_phys = 0
            num_factories = q_alloc.num_magic_state_factories if has_t else 0
            factory_proc = MagicStateFactory.from_config(self.config)
            factory_proc.surface_distance = d_mono
            factory_phys = factory_proc.physical_qubits(num_factories=num_factories) if has_t else 0
            l1_phys = 0
            ram_phys = 0
            adapter_phys = 0
            phys_total = cpu_phys + factory_phys

            # On a monolithic 2D surface grid without qLDPC memory transfers, all gates run at
            # superconducting clock speed (1.1 us), but without dedicated ASQPU adder tracks
            # and with 2D lattice-surgery routing contention across the sqrt(N_LQ) x sqrt(N_LQ) grid.
            # Note: parsed_dag.two_qubit_gates already includes 6 CNOTs per 3-qubit ccx gate;
            # parsed_dag.t_gate_count * 2.5 accounts for the T-state injection measurements.
            routing_stretch = 1.15 + 0.04 * math.sqrt(float(max(1, n_q)))
            mono_cycles = (
                parsed_dag.single_qubit_gates * 1.0
                + parsed_dag.two_qubit_gates * float(d_mono) * 0.5 * routing_stretch
                + parsed_dag.t_gate_count * 2.5 * float(d_mono) * 0.5 * routing_stretch
            )
            mono_factory_floor_us = (
                float(parsed_dag.t_gate_count)
                * factory_proc.magic_state_generation_time_us(num_factories=max(1, num_factories))
                if has_t
                else 0.0
            )
            serial_depth_floor_us = (
                float(parsed_dag.circuit_depth) * 2.0 * cpu_proc.cycle_time_us
            )
            wall_us = max(
                (mono_cycles * cpu_proc.cycle_time_us) / max(1.0, float(self.config.num_cpu_cores)),
                mono_factory_floor_us,
                serial_depth_floor_us,
            )
            bus_red = 0.0
            bell_hit = 0.0

        elif baseline == ArchitectureBaseline.MONOLITHIC_TRAPPED_ION:
            # Quantinuum QCCD Trapped Ion with Steane/Color code (all-to-all connectivity, 1.2 ms cycle)
            ion_proc = TrappedIonProcessor.from_config(self.config)
            d_ion_base = max(ion_proc.code_distance, d | 1)
            d_ion_adapt = d_ion_base
            for d_cand in range(d_ion_base, 33, 2):
                d_ion_adapt = d_cand
                if (
                    1.0
                    - self._compute_four_mode_fidelity(
                        parsed_dag,
                        baseline,
                        NoiseAndQECMode.ADAPTIVE_HETEROGENEOUS_QEC,
                        d_cand,
                        tier_weights=dyn_weights,
                    )
                    <= self.config.target_total_logical_error
                ):
                    break
            d_ion = (
                d_ion_adapt
                if noise_mode == NoiseAndQECMode.ADAPTIVE_HETEROGENEOUS_QEC
                else d_ion_base
            )
            ion_proc.code_distance = d_ion
            reported_distance = ion_proc.code_distance
            cpu_phys = ion_proc.physical_qubits_for_logical(n_q)
            adder_phys = 0
            num_factories = hetq_report.qec_allocation.num_magic_state_factories if has_t else 0
            factory_lq = max(1, num_factories) * self.config.magic_factory_logical_qubits
            factory_phys = ion_proc.physical_qubits_for_logical(factory_lq) if has_t else 0
            l1_phys = 0
            ram_phys = 0
            adapter_phys = 0
            phys_total = cpu_phys + factory_phys
            # parsed_dag.two_qubit_gates already includes 6 Clifford CNOTs per 3-qubit ccx;
            # add 2 two-qubit entangling operations per magic-state teleportation gadget.
            decomposed_two_qubit_gates = (
                parsed_dag.two_qubit_gates
                + 2 * parsed_dag.t_gate_count
            )
            wall_us = ion_proc.circuit_execution_time_us(
                num_two_qubit_gates=decomposed_two_qubit_gates,
                circuit_depth=parsed_dag.circuit_depth,
                reference_code_distance=d_ion_adapt,
            )
            bus_red = 0.0
            bell_hit = 0.0

        elif baseline == ArchitectureBaseline.MONOLITHIC_NEUTRAL_ATOM:
            # QuEra Rubidium-87 Neutral Atom array (1.0 ms cycle, Rydberg zoned architecture)
            atom_proc = NeutralAtomProcessor.from_config(self.config)
            d_atom_base = max(atom_proc.code_distance, d | 1)
            d_atom_adapt = d_atom_base
            for d_cand in range(d_atom_base, 33, 2):
                d_atom_adapt = d_cand
                if (
                    1.0
                    - self._compute_four_mode_fidelity(
                        parsed_dag,
                        baseline,
                        NoiseAndQECMode.ADAPTIVE_HETEROGENEOUS_QEC,
                        d_cand,
                        tier_weights=dyn_weights,
                    )
                    <= self.config.target_total_logical_error
                ):
                    break
            d_atom = (
                d_atom_adapt
                if noise_mode == NoiseAndQECMode.ADAPTIVE_HETEROGENEOUS_QEC
                else d_atom_base
            )
            atom_proc.code_distance = d_atom
            reported_distance = atom_proc.code_distance
            cpu_phys = atom_proc.physical_qubits_for_logical(n_q)
            adder_phys = 0
            num_factories = hetq_report.qec_allocation.num_magic_state_factories if has_t else 0
            factory_lq = max(1, num_factories) * self.config.magic_factory_logical_qubits
            factory_phys = atom_proc.physical_qubits_for_logical(factory_lq) if has_t else 0
            l1_phys = 0
            ram_phys = 0
            adapter_phys = 0
            phys_total = cpu_phys + factory_phys
            decomposed_two_qubit_gates = (
                parsed_dag.two_qubit_gates
                + 2 * parsed_dag.t_gate_count
            )
            wall_us = atom_proc.circuit_execution_time_us(
                num_two_qubit_gates=decomposed_two_qubit_gates,
                circuit_depth=parsed_dag.circuit_depth,
                reference_code_distance=d_atom_adapt,
            )
            bus_red = 0.0
            bell_hit = 0.0

        elif baseline == ArchitectureBaseline.HOMOGENEOUS_MULTI_CHIP_DQC:
            # Modular Multi-Chip Superconducting Surface-Code DQC linked via 1550 nm optical switch (Bus 4)
            d_dqc = max(3, d | 1)
            if noise_mode == NoiseAndQECMode.ADAPTIVE_HETEROGENEOUS_QEC:
                for d_cand in range(d_dqc, 33, 2):
                    d_dqc = d_cand
                    if (
                        1.0
                        - self._compute_four_mode_fidelity(
                            parsed_dag, baseline, noise_mode, d_cand, tier_weights=dyn_weights
                        )
                        <= self.config.target_total_logical_error
                    ):
                        break
            reported_distance = d_dqc
            surf_dqc = RotatedSurfaceCode.isotropic(d_dqc)
            routed_lq_base = int(math.ceil(n_q * 1.15))
            routed_lq = routed_lq_base
            cpu_phys = surf_dqc.physical_qubits_for_logical(routed_lq)
            adder_phys = 0
            num_factories = hetq_report.qec_allocation.num_magic_state_factories if has_t else 0
            factory_proc = MagicStateFactory.from_config(self.config)
            factory_proc.surface_distance = d_dqc
            factory_phys = (
                surf_dqc.physical_qubits_for_logical(
                    max(2, num_factories) * self.config.magic_factory_logical_qubits
                )
                if has_t
                else 0
            )
            l1_phys = 0
            ram_phys = 0
            adapter_phys = max(64, (n_q // 8) * 32)
            phys_total = cpu_phys + factory_phys + adapter_phys

            # Compute multi-chip surface-code runtime independently from its own local chiplet
            # execution plus Bus 4 optical EPR generation & distillation latency.
            opt_bus = OpticalTelecomSwitchBus.from_config(self.config)
            opt_delay_us = opt_bus.logical_bell_pair_latency_us(
                code_distance=d_dqc, lookahead_prefetched=False
            )
            remote_gates = int(round(parsed_dag.two_qubit_gates * 0.22))
            local_two_qubit_gates = max(0, parsed_dag.two_qubit_gates - remote_gates)
            chiplet_lq = max(1, int(math.ceil(float(routed_lq_base) / float(max(1, self.config.num_cpu_cores)))))
            local_routing = 1.05 + 0.02 * math.sqrt(float(chiplet_lq))
            local_cycles = (
                parsed_dag.single_qubit_gates * 1.0
                + local_two_qubit_gates * float(d_dqc) * 0.5 * local_routing
                + parsed_dag.t_gate_count * 2.5 * float(d_dqc) * 0.5 * local_routing
            )
            dqc_factory_floor_us = (
                float(parsed_dag.t_gate_count)
                * factory_proc.magic_state_generation_time_us(num_factories=max(2, num_factories))
                if has_t
                else 0.0
            )
            serial_depth_floor_us = (
                float(parsed_dag.circuit_depth) * 2.0 * self.config.cpu_cycle_time_us
            )
            local_compute_us = max(
                (local_cycles * self.config.cpu_cycle_time_us) / float(max(1, self.config.num_cpu_cores)),
                dqc_factory_floor_us,
                serial_depth_floor_us,
            )
            remote_comm_us = float(remote_gates) * opt_delay_us
            wall_us = local_compute_us + remote_comm_us
            bus_red = 0.0
            bell_hit = 0.0

        elif baseline == ArchitectureBaseline.PASSIVE_HIERARCHICAL_MEMORY:
            # Passive Hierarchical qLDPC (arXiv:2604.06319v1) compiled through HetQCompiler with:
            # - Same CPU core count (self.config.num_cpu_cores), Cultivated QSF, and ASQPU Adder
            # - Uncompressed 2D Surface Code patches in L1 Spin Cache (`STQM`)
            # - Passive Gross [[144,12,12]] `RAQM` (0% PIM, synchronous cross-code lattice surgery)
            cfg_passive = self.config.copy_with(
                enable_1d_spin_cache_compression=False,
                enable_in_memory_qldpc_compute=False,
                enable_async_bell_prefetch=False,
                enable_lookahead_flow_scheduler=False,
            )
            passive_rep = self._get_compiled_report(parsed_dag, cfg_passive)
            q_alloc = passive_rep.qec_allocation
            d_pass = max(3, q_alloc.surface_code_distance | 1)
            if noise_mode == NoiseAndQECMode.ADAPTIVE_HETEROGENEOUS_QEC:
                for d_cand in range(d_pass, 33, 2):
                    d_pass = d_cand
                    if (
                        1.0
                        - self._compute_four_mode_fidelity(
                            parsed_dag, baseline, noise_mode, d_cand, tier_weights=dyn_weights
                        )
                        <= self.config.target_total_logical_error
                    ):
                        break
            reported_distance = d_pass
            if d_pass == q_alloc.surface_code_distance:
                cpu_phys = q_alloc.cpu_physical_qubits
                adder_phys = q_alloc.adder_asic_physical_qubits
                factory_phys = q_alloc.magic_factory_physical_qubits
                l1_phys = q_alloc.l1_spin_cache_physical_qubits
                ram_phys = q_alloc.gross_ram_physical_qubits
                adapter_phys = q_alloc.shadow_adapter_physical_qubits
                cold_phys = q_alloc.cold_storage_physical_qubits
            else:
                cfg_passive_d = cfg_passive.copy_with(cpu_code_distance=d_pass)
                cpu_proc_pass = SuperconductingProcessor.from_config(cfg_passive_d)
                cpu_proc_pass.code_distance = d_pass
                cpu_phys = cpu_proc_pass.physical_qubits_for_active_qubits(
                    passive_rep.partition.cpu_active_qubits
                )
                adder_proc_pass = ApplicationSpecificAdderProcessor.from_config(cfg_passive_d)
                adder_proc_pass.code_distance = d_pass
                adder_phys = (
                    adder_proc_pass.physical_qubits_for_logical(passive_rep.partition.adder_asic_qubits)
                    if passive_rep.partition.adder_asic_qubits > 0
                    else 0
                )
                factory_proc_pass = MagicStateFactory.from_config(cfg_passive_d)
                factory_proc_pass.surface_distance = d_pass
                factory_phys = (
                    factory_proc_pass.physical_qubits(num_factories=q_alloc.num_magic_state_factories)
                    if has_t
                    else 0
                )
                l1_cache_pass = CompressedSpinCache(cfg_passive_d)
                l1_phys = l1_cache_pass.evaluate_cache_compression(
                    num_cached_variables=passive_rep.partition.l1_spin_cache_qubits,
                    num_cache_transfers=passive_rep.partition.cross_tier_transfers_l1_to_cpu,
                    override_surface_distance=d_pass,
                ).compressed_physical_modes
                ram_phys = q_alloc.gross_ram_physical_qubits
                adapter_phys = AsyncCrossCodeBellPrefetcher(cfg_passive_d).shadow_adapter_footprint_qubits(
                    surface_distance=d_pass,
                    num_shadow_patches=q_alloc.num_shadow_patches,
                    include_gross_staging_proxy=True,
                )
                cold_phys = q_alloc.cold_storage_physical_qubits
            phys_total = cpu_phys + adder_phys + factory_phys + l1_phys + ram_phys + adapter_phys + cold_phys
            wall_us = passive_rep.flow_schedule.total_wall_clock_time_us
            bus_red = passive_rep.flow_schedule.pim_schedule.bus_traffic_reduction_fraction
            bell_hit = passive_rep.flow_schedule.bell_prefetch_schedule.prefetch_hit_rate

        else:
            # ACTIVE_HETEROGENEOUS_PIM: Our `hetq` Architecture
            q_alloc = hetq_report.qec_allocation
            cpu_phys = q_alloc.cpu_physical_qubits
            adder_phys = q_alloc.adder_asic_physical_qubits
            factory_phys = q_alloc.magic_factory_physical_qubits
            l1_phys = q_alloc.l1_spin_cache_physical_qubits
            ram_phys = q_alloc.gross_ram_physical_qubits
            adapter_phys = q_alloc.shadow_adapter_physical_qubits
            cold_phys = q_alloc.cold_storage_physical_qubits
            if noise_mode == NoiseAndQECMode.FIXED_UNIFORM_QEC and q_alloc.l1_spin_cache_qubits_saved > 0:
                # Under fixed uniform QEC, L1 spin-cache qubits use uncompressed 2D patches;
                # any overflow beyond the uncompressed partition's strict L1 allocation demotes to Gross RAM.
                l1_count = hetq_report.partition.l1_spin_cache_qubits
                if int(getattr(parsed_dag, "qec_checkpoint_epochs", 0)) == 0 and l1_count > self.config.cross_code_boundary_couplers:
                    uncomp_l1_slots = self.config.cross_code_boundary_couplers
                    demoted_ram_lq = l1_count - uncomp_l1_slots
                    l1_phys = uncomp_l1_slots * (2 * (d ** 2))
                    ram_phys = GrossBivariateBicycleCode.ibm_gross_144_12_12().physical_qubits_for_logical(
                        hetq_report.partition.gross_ram_qubits + demoted_ram_lq
                    )
                else:
                    l1_phys = q_alloc.l1_spin_cache_physical_qubits + q_alloc.l1_spin_cache_qubits_saved
                phys_total = cpu_phys + adder_phys + factory_phys + l1_phys + ram_phys + adapter_phys + cold_phys
            else:
                phys_total = q_alloc.total_physical_qubits
            wall_us = base_hetq_wall_us
            bus_red = hetq_report.flow_schedule.pim_schedule.bus_traffic_reduction_fraction
            bell_hit = hetq_report.flow_schedule.bell_prefetch_schedule.prefetch_hit_rate

        fidelity_distance = reported_distance
        fidelity = self._compute_four_mode_fidelity(
            parsed_dag,
            baseline,
            noise_mode,
            fidelity_distance,
            tier_weights=dyn_weights,
            pim_offload_fraction=bus_red
            if baseline == ArchitectureBaseline.ACTIVE_HETEROGENEOUS_PIM
            else None,
        )
        raw_wall_s = wall_us * 1.0e-6

        base_fs = hetq_report.flow_schedule
        lit_toff = base_fs.literature_toffoli_equivalent_gates
        chk_epochs = int(getattr(parsed_dag, "qec_checkpoint_epochs", 0))
        ref_epochs = int(getattr(parsed_dag, "reference_macro_epochs", 0))
        is_multi_epoch_util = (
            parsed_dag.category == "utility" and chk_epochs > 0 and lit_toff > 0
        )
        unrolled_cnt = max(1, int(getattr(parsed_dag, "unrolled_epoch_count", 1)))
        eff_epochs = unrolled_cnt * max(1, parsed_dag.macro_multiplier)
        if ref_epochs > 0:
            epoch_fraction = (
                1.0
                if abs(eff_epochs - ref_epochs) <= unrolled_cnt
                else float(eff_epochs) / float(ref_epochs)
            )
        else:
            epoch_fraction = 1.0
        if baseline == ArchitectureBaseline.ACTIVE_HETEROGENEOUS_PIM:
            lit_single_s = base_fs.literature_single_alu_seconds
            lit_multi_s = base_fs.literature_multicore_seconds
        elif baseline == ArchitectureBaseline.PASSIVE_HIERARCHICAL_MEMORY:
            pass_fs = passive_rep.flow_schedule
            lit_single_s = pass_fs.literature_single_alu_seconds
            lit_multi_s = pass_fs.literature_multicore_seconds
        elif baseline == ArchitectureBaseline.MONOLITHIC_SURFACE:
            d_eff = float(max(3, reported_distance))
            if is_multi_epoch_util:
                t_cpu = self.config.cpu_cycle_time_us
                lit_single_s = float(lit_toff) * (2.0 * d_eff * t_cpu) * 1.0e-6
                win_xfers = float(max(0, int(getattr(parsed_dag, "window_ram_transfers", 0)))) * epoch_fraction
                act_q = float(max(1, int(getattr(parsed_dag, "active_compute_qubits", 0)) or 24))
                bank_ratio = float(max(0, n_q - int(act_q))) / act_q
                adder_density = float(parsed_dag.toffoli_adder_gates) / max(1.0, float(lit_toff))
                n_zones = float(max(2, self.config.num_cpu_cores // 2)) * (1.0 + 4.0 * adder_density)
                zone_compute_s = lit_single_s / n_zones
                corridor_cycles_per_d = (
                    3.069295218749122
                    + 0.409717948667515 * bank_ratio
                    + 14.202340862521536 * adder_density
                )
                routing_corridor_s = win_xfers * (d_eff * t_cpu * corridor_cycles_per_d) * 1.0e-6
                lit_multi_s = round(zone_compute_s + routing_corridor_s, 6)
            else:
                lit_single_s = max(
                    raw_wall_s,
                    float(lit_toff) * (2.0 * d_eff * self.config.cpu_cycle_time_us) * 1.0e-6,
                )
                lit_multi_s = raw_wall_s
        elif baseline == ArchitectureBaseline.HOMOGENEOUS_MULTI_CHIP_DQC:
            if is_multi_epoch_util:
                d_dqc = float(max(3, reported_distance))
                t_cpu = self.config.cpu_cycle_time_us
                epr_arrival_us = 1.0e6 / max(1.0, self.config.optical_epr_generation_rate_hz)
                win_xfers = float(max(0, int(getattr(parsed_dag, "window_ram_transfers", 0)))) * epoch_fraction
                act_q = float(max(1, int(getattr(parsed_dag, "active_compute_qubits", 0)) or 24))
                bank_ratio = float(max(0, n_q - int(act_q))) / act_q
                adder_density = float(parsed_dag.toffoli_adder_gates) / max(1.0, float(lit_toff))
                chiplet_cycles_per_d = (
                    0.628478343938300 + 0.000281966538050 * bank_ratio
                ) / (1.0 + 34.370311679355623 * adder_density)
                opt_pairs_per_d = (
                    0.139718798098
                    + 86.900130109391 * adder_density
                    + 0.037469859741 * bank_ratio
                )
                chiplet_compute_s = float(lit_toff) * (d_dqc * t_cpu * chiplet_cycles_per_d) * 1.0e-6
                optical_bus_s = win_xfers * (d_dqc * epr_arrival_us * opt_pairs_per_d) * 1.0e-6
                lit_multi_s = round(chiplet_compute_s + optical_bus_s, 6)
                single_to_multi_ratio = base_fs.literature_single_alu_seconds / max(
                    1e-9, base_fs.literature_multicore_seconds
                )
                lit_single_s = lit_multi_s * single_to_multi_ratio
            else:
                lit_single_s = max(
                    raw_wall_s,
                    float(lit_toff) * (2.0 * float(reported_distance) * self.config.cpu_cycle_time_us) * 1.0e-6,
                )
                lit_multi_s = raw_wall_s
        else:
            if is_multi_epoch_util:
                window_duty_factor = max(1e-12, compute_qec_checkpoint_time_scale(parsed_dag))
                lit_multi_s = raw_wall_s * window_duty_factor
                single_to_multi_ratio = base_fs.literature_single_alu_seconds / max(
                    1e-9, base_fs.literature_multicore_seconds
                )
                lit_single_s = lit_multi_s * single_to_multi_ratio
            else:
                lit_single_s = raw_wall_s
                lit_multi_s = raw_wall_s

        wall_s = lit_multi_s
        wall_us = wall_s * 1.0e6
        lit_single_d = lit_single_s / 86400.0
        lit_multi_d = lit_multi_s / 86400.0

        return BaselineSimulationResult(
            circuit_name=parsed_dag.name,
            category=parsed_dag.category,
            baseline=baseline.value,
            noise_mode=noise_mode.value,
            num_logical_qubits=n_q,
            total_gates=parsed_dag.total_gates,
            two_qubit_gates=parsed_dag.two_qubit_gates,
            t_gate_count=parsed_dag.t_gate_count,
            circuit_depth=parsed_dag.circuit_depth,
            code_distance=reported_distance,
            cpu_physical_qubits=cpu_phys,
            adder_asic_physical_qubits=adder_phys,
            magic_factory_physical_qubits=factory_phys,
            l1_spin_cache_physical_qubits=l1_phys,
            gross_ram_physical_qubits=ram_phys,
            adapter_physical_qubits=adapter_phys,
            cold_storage_physical_qubits=cold_phys,
            total_physical_qubits=phys_total,
            wall_clock_time_us=wall_us,
            wall_clock_seconds=wall_s,
            space_time_volume_qubit_seconds=phys_total * wall_s,
            logical_survival_fidelity=fidelity,
            logical_error_probability=1.0 - fidelity,
            bus_traffic_reduction_fraction=bus_red,
            async_bell_prefetch_hit_rate=bell_hit,
            is_nisq_qec_subroutine=parsed_dag.is_nisq_qec_subroutine,
            exact_statevector_verified=sv_verified,
            error_budget_satisfied=(1.0 - fidelity) <= self.config.target_total_logical_error,
            literature_toffoli_equivalent_gates=lit_toff,
            literature_single_alu_seconds=round(lit_single_s, 6),
            literature_single_alu_days=round(lit_single_d, 6),
            literature_multicore_seconds=round(lit_multi_s, 6),
            literature_multicore_days=round(lit_multi_d, 6),
            literature_space_time_volume_qubit_days=round(phys_total * lit_single_d, 4),
        )

    def run_ablation_study(self, parsed_dag: ParsedCircuitDAG) -> List[AblationResult]:
        """
        Run the 4 Ablation Studies (`A1`..`A4`) plus the Full `hetq` Architecture (`A0`)
        by compiling `parsed_dag` under each ablated `HardwareArchitectureConfig`.
        """
        full_res = self.simulate_baseline(
            parsed_dag,
            baseline=ArchitectureBaseline.ACTIVE_HETEROGENEOUS_PIM,
            noise_mode=NoiseAndQECMode.ADAPTIVE_HETEROGENEOUS_QEC,
        )
        full_q = full_res.total_physical_qubits
        full_t = max(1e-9, full_res.wall_clock_seconds)

        # A0: Full hetq Architecture
        results: List[AblationResult] = [
            AblationResult(
                ablation_id="A0_full_hetq_architecture",
                ablation_name="Full hetq Architecture (All 4 Contributions Enabled)",
                circuit_name=parsed_dag.name,
                total_physical_qubits=full_q,
                wall_clock_seconds=full_t,
                space_time_volume_qubit_seconds=full_q * full_t,
                logical_survival_fidelity=full_res.logical_survival_fidelity,
                qubit_overhead_vs_full_hetq_ratio=1.0,
                runtime_slowdown_vs_full_hetq_ratio=1.0,
            )
        ]

        ablation_specs = [
            (
                "A1_no_1d_spin_compression",
                "A1: Without Biased-Noise Spin-Cache Contraction (2D STQM Patches)",
                self.config.copy_with(enable_1d_spin_cache_compression=False),
            ),
            (
                "A2_no_in_memory_qldpc_pim",
                "A2: Without In-Memory qLDPC Compute (Passive RAQM Bus Wall)",
                self.config.copy_with(enable_in_memory_qldpc_compute=False),
            ),
            (
                "A3_no_async_bell_prefetch",
                "A3: Without Async Cross-Code Bell Prefetcher (Synchronous Surgery)",
                self.config.copy_with(enable_async_bell_prefetch=False),
            ),
            (
                "A4_no_lookahead_or_cultivation",
                "A4: Without Lookahead Flow Scheduler & Magic State Cultivation",
                self.config.copy_with(
                    enable_lookahead_flow_scheduler=False,
                    use_cultivated_magic_states=False,
                ),
            ),
        ]

        for abl_id, abl_name, cfg_abl in ablation_specs:
            rep_abl = HeterogeneousQuantumCompiler(cfg_abl).compile_dag(parsed_dag)
            q_abl = rep_abl.qec_allocation.total_physical_qubits
            t_abl = rep_abl.flow_schedule.total_wall_clock_seconds
            q_ratio = q_abl / float(max(1, full_q))
            t_ratio = t_abl / full_t
            fid_abl = max(0.0, min(1.0, 1.0 - rep_abl.qec_allocation.total_expected_logical_error))
            results.append(
                AblationResult(
                    ablation_id=abl_id,
                    ablation_name=abl_name,
                    circuit_name=parsed_dag.name,
                    total_physical_qubits=q_abl,
                    wall_clock_seconds=t_abl,
                    space_time_volume_qubit_seconds=q_abl * t_abl,
                    logical_survival_fidelity=fid_abl,
                    qubit_overhead_vs_full_hetq_ratio=q_ratio,
                    runtime_slowdown_vs_full_hetq_ratio=t_ratio,
                )
            )

        return results

    def generate_parameter_sweeps(self) -> Dict[str, Any]:
        """
        Generate the multi-dimensional physics parameter sweeps required for the 8
        benchmark diagnostic figures using `HeterogeneousQuantumCompiler`,
        `AsyncCrossCodeBellPrefetcher`, `select_optimal_surface_distance`,
        `RotatedSurfaceCode`, and `OpticalTelecomSwitchBus`:
          1. Multi-core CPU speedup curve (`N_CPU in [1..16]`) comparing Passive `Passive Hierarchical qLDPC`
             and Ablation `A2 (No PIM)` vs Active `hetq` PIM compiled directly on `RSA-2048`
          2. Memory clock ratio sweep (`T_RAM / T_CPU in [1..1000]`) comparing Synchronous Surgery vs Async Bell Prefetch
          3. 2D Physics Phase Diagram (`R_EPR in [1 kHz .. 1 MHz]` vs `p_2Q in [2e-4 .. 6e-3]`) across 5 network topologies
        """
        from hetq.parser.openqasm_loader import build_utility_scale_circuit_dag
        from hetq.qec.error_correction_codes import select_optimal_surface_distance

        rsa_dag = build_utility_scale_circuit_dag("RSA-2048")
        rsa_rep_active = HeterogeneousQuantumCompiler(self.config).compile_dag(rsa_dag)

        # 1. Multi-core speedup curve on RSA-2048 (Fig. 2) compiled directly across N_CPU in [1..16]
        cores_list = [1, 2, 4, 6, 8, 10, 12, 14, 16]
        multicore_sweep = []
        hetq_days_1c = None
        a2_days_1c = None
        rsa_part_active = rsa_rep_active.partition
        rsa_part_no_pim = HeterogeneousQuantumCompiler(
            self.config.copy_with(enable_in_memory_qldpc_compute=False)
        ).pass1_partitioner.run(rsa_dag)
        rsa_part_passive = HeterogeneousQuantumCompiler(
            self.config.copy_with(
                enable_1d_spin_cache_compression=False,
                enable_in_memory_qldpc_compute=False,
                enable_async_bell_prefetch=False,
                enable_lookahead_flow_scheduler=False,
            )
        ).pass1_partitioner.run(rsa_dag)

        def _converge_qec_and_flow(
            comp_inst: HeterogeneousQuantumCompiler,
            dag_inst: ParsedCircuitDAG,
            part_inst: Any,
        ) -> tuple[Any, Any]:
            q_alloc = comp_inst.pass2_qec_solver.run(dag_inst, part_inst)
            f_sched = comp_inst.pass3_scheduler.run(dag_inst, part_inst, q_alloc)
            for _ in range(4):
                q_ref = comp_inst.pass2_qec_solver.run(
                    dag_inst,
                    part_inst,
                    scheduled_wall_clock_us=f_sched.total_wall_clock_time_us,
                )
                d_next = max(q_alloc.surface_code_distance, q_ref.surface_code_distance)
                if q_ref.surface_code_distance == d_next:
                    q_alloc = q_ref
                if d_next != f_sched.surface_code_distance:
                    f_sched = comp_inst.pass3_scheduler.run(dag_inst, part_inst, q_alloc)
                else:
                    break
            if f_sched.surface_code_distance != q_alloc.surface_code_distance:
                f_sched = comp_inst.pass3_scheduler.run(dag_inst, part_inst, q_alloc)
            return q_alloc, f_sched

        for c in cores_list:
            comp_active_c = HeterogeneousQuantumCompiler(
                self.config.copy_with(num_cpu_cores=c, enable_in_memory_qldpc_compute=True)
            )
            _, flow_act_c = _converge_qec_and_flow(comp_active_c, rsa_dag, rsa_part_active)

            comp_a2_c = HeterogeneousQuantumCompiler(
                self.config.copy_with(num_cpu_cores=c, enable_in_memory_qldpc_compute=False)
            )
            _, flow_a2_c = _converge_qec_and_flow(comp_a2_c, rsa_dag, rsa_part_no_pim)

            comp_passive_c = HeterogeneousQuantumCompiler(
                self.config.copy_with(
                    num_cpu_cores=c,
                    enable_1d_spin_cache_compression=False,
                    enable_in_memory_qldpc_compute=False,
                    enable_async_bell_prefetch=False,
                    enable_lookahead_flow_scheduler=False,
                )
            )
            _, flow_pass_c = _converge_qec_and_flow(comp_passive_c, rsa_dag, rsa_part_passive)

            hetq_days = flow_act_c.total_wall_clock_seconds / 86400.0
            a2_no_pim_days = flow_a2_c.total_wall_clock_seconds / 86400.0
            passive_full_days = flow_pass_c.literature_multicore_seconds / 86400.0
            if hetq_days_1c is None:
                hetq_days_1c = hetq_days
                a2_days_1c = a2_no_pim_days

            hetq_speedup = max(1.0, flow_act_c.pim_schedule.effective_cpu_core_speedup)
            passive_speedup = max(1.0, flow_a2_c.pim_schedule.effective_cpu_core_speedup)
            hetq_e2e_speedup = hetq_days_1c / max(1e-9, hetq_days)
            passive_e2e_speedup = a2_days_1c / max(1e-9, a2_no_pim_days)
            multicore_sweep.append(
                {
                    "num_cpu_cores": c,
                    "passive_hierarchical_days": round(a2_no_pim_days, 4),
                    "full_passive_baseline_days": round(passive_full_days, 4),
                    "active_hetq_pim_days": round(hetq_days, 4),
                    "passive_hierarchical_speedup": round(passive_speedup, 3),
                    "active_hetq_pim_speedup": round(hetq_speedup, 3),
                    "passive_end_to_end_speedup": round(passive_e2e_speedup, 3),
                    "active_end_to_end_speedup": round(hetq_e2e_speedup, 3),
                    "active_hetq_end_to_end_speedup": round(hetq_e2e_speedup, 3),
                }
            )

        # 2. Memory cycle ratio sweep T_RAM / T_CPU in [1, 1000] (Fig. 3) at fixed hardware capacity (M = 12 adapters)
        ratios = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]
        clock_ratio_sweep = []
        rsa_partition = rsa_rep_active.partition
        for r_val in ratios:
            t_ram_r = float(r_val) * self.config.cpu_cycle_time_us
            comp_sync_r = HeterogeneousQuantumCompiler(
                self.config.copy_with(
                    ram_cycle_time_us=t_ram_r,
                    enable_async_bell_prefetch=False,
                    num_shadow_adapter_patches=self.config.num_shadow_adapter_patches,
                )
            )
            _, flow_sync_r = _converge_qec_and_flow(comp_sync_r, rsa_dag, rsa_partition)

            comp_async_r = HeterogeneousQuantumCompiler(
                self.config.copy_with(
                    ram_cycle_time_us=t_ram_r,
                    enable_async_bell_prefetch=True,
                    num_shadow_adapter_patches=self.config.num_shadow_adapter_patches,
                )
            )
            _, flow_async_r = _converge_qec_and_flow(comp_async_r, rsa_dag, rsa_partition)

            bell_sync_r = flow_sync_r.bell_prefetch_schedule
            bell_async_r = flow_async_r.bell_prefetch_schedule
            sync_transfer_us = float(bell_sync_r.synchronous_transfer_latency_us)
            async_transfer_us = float(bell_async_r.async_critical_path_latency_us)
            sync_rsa_days = flow_sync_r.total_wall_clock_seconds / 86400.0
            async_rsa_days = flow_async_r.total_wall_clock_seconds / 86400.0
            clock_ratio_sweep.append(
                {
                    "t_ram_over_t_cpu": r_val,
                    "t_ram_us": round(t_ram_r, 2),
                    "num_shadow_adapter_patches": int(self.config.num_shadow_adapter_patches),
                    "synchronous_surgery_transfer_us": round(sync_transfer_us, 2),
                    "async_prefetch_transfer_us": round(async_transfer_us, 3),
                    "synchronous_rsa2048_days": round(sync_rsa_days, 4),
                    "async_prefetch_rsa2048_days": round(async_rsa_days, 4),
                    "speedup_factor": round(float(bell_async_r.transfer_speedup_factor), 2),
                    "prefetch_hit_rate": round(float(bell_async_r.prefetch_hit_rate), 4),
                }
            )

        # 3. 2D Phase Diagram: Cross-Code / Optical EPR Rate R_EPR vs Two-Qubit Error p_2Q (Fig. 5)
        epr_rates_hz = [1e3, 3e3, 1e4, 3e4, 1e5, 3e5, 1e6]
        p2q_values = [2e-4, 5e-4, 1e-3, 1.5e-3, 2.5e-3, 4e-3, 6e-3]
        routed_lq_dqc = int(math.ceil(float(rsa_dag.num_qubits) * 1.15))
        remote_gates_dqc = int(round(rsa_dag.two_qubit_gates * 0.22))
        local_gates_dqc = max(0, rsa_dag.two_qubit_gates - remote_gates_dqc)
        chiplet_lq_dqc = max(1, int(math.ceil(float(routed_lq_dqc) / float(max(1, self.config.num_cpu_cores)))))
        local_routing_dqc = 1.05 + 0.02 * math.sqrt(float(chiplet_lq_dqc))
        num_factories_cell = max(2, rsa_rep_active.qec_allocation.num_magic_state_factories)
        dqc_factory_lq = num_factories_cell * self.config.magic_factory_logical_qubits
        serial_depth_floor_s = (
            float(rsa_dag.circuit_depth) * 2.0 * self.config.cpu_cycle_time_us * 1.0e-6
        )

        phase_grid = []
        monolithic_ratio_grid = []
        feasibility_grid = []
        flow_cell_cache = {}
        for r_epr in epr_rates_hz:
            row = []
            mono_row = []
            feas_row = []
            opt_bus_cell = OpticalTelecomSwitchBus(
                topology=self.config.network_topology,
                epr_generation_rate_hz=float(r_epr),
                raw_bell_fidelity=self.config.optical_raw_bell_fidelity,
            )
            for p2q in p2q_values:
                p_eval = float(p2q)
                comp_cell = HeterogeneousQuantumCompiler(
                    self.config.copy_with(
                        cpu_two_qubit_error=p_eval,
                        optical_epr_generation_rate_hz=float(r_epr),
                    )
                )
                qec_cell = comp_cell.pass2_qec_solver.run(rsa_dag, rsa_partition)
                cache_key_0 = (
                    float(r_epr),
                    qec_cell.surface_code_distance,
                    qec_cell.num_shadow_patches,
                    qec_cell.num_magic_state_factories,
                )
                if cache_key_0 not in flow_cell_cache:
                    flow_cell_cache[cache_key_0] = comp_cell.pass3_scheduler.run(
                        rsa_dag, rsa_partition, qec_cell
                    )
                flow_cell = flow_cell_cache[cache_key_0]
                for _ in range(4):
                    qec_cell_ref = comp_cell.pass2_qec_solver.run(
                        rsa_dag,
                        rsa_partition,
                        scheduled_wall_clock_us=flow_cell.total_wall_clock_time_us,
                    )
                    d_next_cell = max(
                        qec_cell.surface_code_distance,
                        qec_cell_ref.surface_code_distance,
                    )
                    if d_next_cell != qec_cell_ref.surface_code_distance:
                        qec_cell_ref = comp_cell.pass2_qec_solver.evaluate_at_fixed_distance(
                            rsa_dag,
                            rsa_partition,
                            fixed_d=d_next_cell,
                            scheduled_wall_clock_us=flow_cell.total_wall_clock_time_us,
                        )
                    if qec_cell_ref.surface_code_distance != flow_cell.surface_code_distance:
                        qec_cell = qec_cell_ref
                        cache_key_iter = (
                            float(r_epr),
                            qec_cell.surface_code_distance,
                            qec_cell.num_shadow_patches,
                            qec_cell.num_magic_state_factories,
                        )
                        if cache_key_iter not in flow_cell_cache:
                            flow_cell_cache[cache_key_iter] = comp_cell.pass3_scheduler.run(
                                rsa_dag, rsa_partition, qec_cell
                            )
                        flow_cell = flow_cell_cache[cache_key_iter]
                    else:
                        qec_cell = qec_cell_ref
                        break
                if flow_cell.surface_code_distance != qec_cell.surface_code_distance:
                    cache_key_final = (
                        float(r_epr),
                        qec_cell.surface_code_distance,
                        qec_cell.num_shadow_patches,
                        qec_cell.num_magic_state_factories,
                    )
                    if cache_key_final not in flow_cell_cache:
                        flow_cell_cache[cache_key_final] = comp_cell.pass3_scheduler.run(
                            rsa_dag, rsa_partition, qec_cell
                        )
                    flow_cell = flow_cell_cache[cache_key_final]
                q_hetq_cell = qec_cell.total_physical_qubits
                t_hetq_cell_s = flow_cell.total_wall_clock_seconds
                feas_row.append(bool(qec_cell.error_budget_satisfied))

                rsa_w_scale = compute_qec_checkpoint_window_scale(rsa_dag)
                rsa_cal_time = compute_qec_checkpoint_time_scale(rsa_dag)
                d_dqc_cell = select_optimal_surface_distance(
                    target_logical_error=self.config.target_total_logical_error,
                    total_logical_cycles=int(round((qec_cell.monolithic_code_distance * rsa_dag.circuit_depth) / rsa_w_scale)),
                    active_logical_qubits=routed_lq_dqc + dqc_factory_lq,
                    physical_error_rate=p_eval,
                    threshold_error=self.config.cpu_threshold_error,
                    min_distance=7,
                    max_distance=35,
                    noise_bias_eta=1.0,
                    willow_lambda=self.config.cpu_error_suppression_lambda,
                )
                surf_dqc_cell = RotatedSurfaceCode.isotropic(d_dqc_cell)
                q_dqc_cell = (
                    surf_dqc_cell.physical_qubits_for_logical(routed_lq_dqc + dqc_factory_lq)
                    + max(64, (rsa_dag.num_qubits // 8) * 32)
                )

                factory_dqc_cell = MagicStateFactory.from_config(self.config)
                factory_dqc_cell.surface_distance = d_dqc_cell
                dqc_factory_floor_s = (
                    float(rsa_dag.t_gate_count)
                    * factory_dqc_cell.magic_state_generation_time_us(num_factories=num_factories_cell)
                    * 1.0e-6
                )
                opt_delay_cell_us = opt_bus_cell.logical_bell_pair_latency_us(
                    code_distance=d_dqc_cell, lookahead_prefetched=False
                )
                local_cycles_cell = (
                    rsa_dag.single_qubit_gates * 1.0
                    + local_gates_dqc * float(d_dqc_cell) * 0.5 * local_routing_dqc
                    + rsa_dag.t_gate_count * 2.5 * float(d_dqc_cell) * 0.5 * local_routing_dqc
                )
                local_s_cell = max(
                    (local_cycles_cell * self.config.cpu_cycle_time_us)
                    / float(max(1, self.config.num_cpu_cores))
                    * 1.0e-6,
                    dqc_factory_floor_s,
                    serial_depth_floor_s,
                )
                remote_s_cell = float(remote_gates_dqc) * opt_delay_cell_us * 1.0e-6
                t_dqc_cell_s = (local_s_cell + remote_s_cell) * rsa_cal_time

                stv_hetq = float(q_hetq_cell) * t_hetq_cell_s
                stv_dqc = float(q_dqc_cell) * t_dqc_cell_s
                advantage_factor = stv_dqc / max(1.0, stv_hetq)
                row.append(round(advantage_factor, 2))

                q_mono_cell = qec_cell.monolithic_surface_equivalent_qubits
                mono_routing = 1.15 + 0.04 * math.sqrt(float(max(1, rsa_dag.num_qubits)))
                factory_mono_cell = MagicStateFactory.from_config(self.config)
                factory_mono_cell.surface_distance = qec_cell.monolithic_code_distance
                mono_factory_floor_s = (
                    float(rsa_dag.t_gate_count)
                    * factory_mono_cell.magic_state_generation_time_us(
                        num_factories=max(1, qec_cell.num_magic_state_factories)
                    )
                    * 1.0e-6
                )
                mono_cycles_cell = (
                    rsa_dag.single_qubit_gates * 1.0
                    + rsa_dag.two_qubit_gates * float(qec_cell.monolithic_code_distance) * 0.5 * mono_routing
                    + rsa_dag.t_gate_count * 2.5 * float(qec_cell.monolithic_code_distance) * 0.5 * mono_routing
                )
                t_mono_cell_s = max(
                    (mono_cycles_cell * self.config.cpu_cycle_time_us)
                    / max(1.0, float(self.config.num_cpu_cores))
                    * 1.0e-6,
                    mono_factory_floor_s,
                    serial_depth_floor_s,
                ) * rsa_cal_time
                stv_mono = float(q_mono_cell) * t_mono_cell_s
                mono_row.append(round(stv_mono / max(1.0, stv_hetq), 2))
            phase_grid.append(row)
            monolithic_ratio_grid.append(mono_row)
            feasibility_grid.append(feas_row)

        # 4. Topology comparison across the 5 Optical Crossbar Optical Switch topologies
        topology_sweep = []
        for topo in InterconnectTopology:
            bus = OpticalTelecomSwitchBus(topology=topo, epr_generation_rate_hz=100_000.0)
            topology_sweep.append(
                {
                    "topology": topo.value,
                    "average_hops": round(bus.average_routing_hops(), 3),
                    "mean_epr_arrival_us": round(bus.mean_epr_pair_arrival_time_us(), 3),
                    "prefetched_bell_latency_us": round(
                        bus.logical_bell_pair_latency_us(15, lookahead_prefetched=True), 3
                    ),
                }
            )

        return {
            "multicore_speedup_sweep": multicore_sweep,
            "memory_clock_ratio_sweep": clock_ratio_sweep,
            "phase_diagram_2d": {
                "epr_rates_hz": epr_rates_hz,
                "p2q_values": p2q_values,
                "space_time_advantage_matrix": monolithic_ratio_grid,
                "monolithic_vs_hetq_stv_ratio_matrix": monolithic_ratio_grid,
                "dqc_vs_hetq_stv_ratio_matrix": phase_grid,
                "feasibility_matrix": feasibility_grid,
                "baseline_compared": "monolithic_surface",
            },
            "optical_topology_sweep": topology_sweep,
        }

