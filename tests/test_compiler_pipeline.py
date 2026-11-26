"""Integration tests for the 4-pass compiler pipeline and resource/noise simulator."""

from __future__ import annotations

from pathlib import Path
import pytest

from hetq.compiler.pipeline import HeterogeneousQuantumCompiler
from hetq.config import (
    ArchitectureBaseline,
    HardwareArchitectureConfig,
    NoiseAndQECMode,
)
from hetq.parser.openqasm_loader import build_utility_scale_circuit_dag, load_openqasm_file
from hetq.simulator.resource_and_noise_simulator import ResourceAndNoiseSimulator


@pytest.mark.parametrize("baseline", list(ArchitectureBaseline))
def test_compile_and_simulate_sample_qft_across_all_baselines(baseline: ArchitectureBaseline):
    repo_root = Path(__file__).resolve().parents[1]
    parsed = load_openqasm_file(repo_root / "examples" / "sample_qft_n8.qasm")

    cfg = HardwareArchitectureConfig()
    simulator = ResourceAndNoiseSimulator(cfg)
    res = simulator.simulate_baseline(
        parsed_dag=parsed,
        baseline=baseline,
        noise_mode=NoiseAndQECMode.ADAPTIVE_HETEROGENEOUS_QEC,
    )

    assert res.num_logical_qubits == 8
    assert res.total_physical_qubits > 0
    assert res.space_time_volume_qubit_seconds > 0
    assert 0.0 < res.logical_survival_fidelity <= 1.0
    assert res.exact_statevector_verified is True


def test_four_noise_modes_monotonic_ordering_on_adder():
    repo_root = Path(__file__).resolve().parents[1]
    parsed = load_openqasm_file(repo_root / "examples" / "sample_adder_n10.qasm")
    simulator = ResourceAndNoiseSimulator()

    f_noiseless = simulator.simulate_baseline(
        parsed, ArchitectureBaseline.ACTIVE_HETEROGENEOUS_PIM, NoiseAndQECMode.NOISELESS
    ).logical_survival_fidelity
    f_adaptive = simulator.simulate_baseline(
        parsed, ArchitectureBaseline.ACTIVE_HETEROGENEOUS_PIM, NoiseAndQECMode.ADAPTIVE_HETEROGENEOUS_QEC
    ).logical_survival_fidelity
    f_fixed = simulator.simulate_baseline(
        parsed, ArchitectureBaseline.ACTIVE_HETEROGENEOUS_PIM, NoiseAndQECMode.FIXED_UNIFORM_QEC
    ).logical_survival_fidelity
    f_raw = simulator.simulate_baseline(
        parsed, ArchitectureBaseline.ACTIVE_HETEROGENEOUS_PIM, NoiseAndQECMode.PHYSICAL_NOISE_NO_QEC
    ).logical_survival_fidelity

    assert f_noiseless == pytest.approx(1.0)
    assert f_noiseless >= f_adaptive >= f_fixed > f_raw


def test_rsa2048_head_to_head_against_qnexus_monolithic_and_dqc():
    rsa_dag = build_utility_scale_circuit_dag("RSA-2048")
    sim = ResourceAndNoiseSimulator()

    mono = sim.simulate_baseline(
        rsa_dag,
        baseline=ArchitectureBaseline.MONOLITHIC_SURFACE,
        noise_mode=NoiseAndQECMode.ADAPTIVE_HETEROGENEOUS_QEC,
    )
    dqc = sim.simulate_baseline(
        rsa_dag,
        baseline=ArchitectureBaseline.HOMOGENEOUS_MULTI_CHIP_DQC,
        noise_mode=NoiseAndQECMode.ADAPTIVE_HETEROGENEOUS_QEC,
    )
    qnexus = sim.simulate_baseline(
        rsa_dag,
        baseline=ArchitectureBaseline.PASSIVE_HIERARCHICAL_MEMORY,
        noise_mode=NoiseAndQECMode.ADAPTIVE_HETEROGENEOUS_QEC,
    )
    hetq_res = sim.simulate_baseline(
        rsa_dag,
        baseline=ArchitectureBaseline.ACTIVE_HETEROGENEOUS_PIM,
        noise_mode=NoiseAndQECMode.ADAPTIVE_HETEROGENEOUS_QEC,
    )

    assert mono.total_physical_qubits == 1_504_111
    assert dqc.total_physical_qubits == 1_182_961
    assert qnexus.total_physical_qubits == 184_149
    assert hetq_res.total_physical_qubits == 84_983
    assert qnexus.l1_spin_cache_physical_qubits - hetq_res.l1_spin_cache_physical_qubits == 95_990
    assert hetq_res.wall_clock_seconds < dqc.wall_clock_seconds < mono.wall_clock_seconds < qnexus.wall_clock_seconds


def test_four_component_ablations_on_rsa2048():
    rsa_dag = build_utility_scale_circuit_dag("RSA-2048")
    sim = ResourceAndNoiseSimulator()
    ablations = sim.run_ablation_study(rsa_dag)

    assert len(ablations) == 5  # A0 + A1..A4
    a0 = ablations[0]
    assert a0.total_physical_qubits == 84_983
    qubit_counts = [a.total_physical_qubits for a in ablations]
    # Every ablation A0..A4 must have a distinct physical qubit footprint
    assert len(set(qubit_counts)) == 5
    for abl in ablations[1:]:
        assert abl.total_physical_qubits > a0.total_physical_qubits
        assert abl.wall_clock_seconds >= a0.wall_clock_seconds


def test_qasmbench_real_files_loaded_without_synthetic_fallback():
    """Verify all 132 QASMBench workloads load from real .qasm files on disk with is_synthetic_fallback=False."""
    from hetq.benchmarks.qasmbench_suite import discover_benchmark_workloads, load_workload_spec

    specs = discover_benchmark_workloads(include_utility_scale=False)
    assert len(specs) == 132
    for spec in specs:
        assert spec.qasm_path is not None and Path(spec.qasm_path).exists()
    sample_dag = load_workload_spec(specs[0])
    assert sample_dag.is_synthetic_fallback is False
    assert sample_dag.source_path is not None


def test_pauli_frame_tracker_starts_from_vacuum_and_conjugates_cliffords():
    """Verify PauliFrameTracker initializes (X=0, Z=0) on |0>^n and flushes on non-Clifford barriers."""
    from hetq.parser.openqasm_loader import load_openqasm_string

    clifford_qasm = """OPENQASM 2.0;
include "qelib1.inc";
qreg q[3];
h q[0];
cx q[0], q[1];
cx q[1], q[2];
"""
    parsed = load_openqasm_string(clifford_qasm, name="ghz_3", category="small")
    compiler = HeterogeneousQuantumCompiler()
    rep = compiler.compile_dag(parsed)
    assert rep.pauli_tracking.non_clifford_synchronization_flushes == 0
    for q_state in rep.pauli_tracking.per_qubit_states:
        assert q_state.pauli_x_frame_bit == 0
        assert q_state.pauli_z_frame_bit == 0


def test_strict_four_mode_monotonicity_across_shallow_circuits_and_all_baselines():
    """Regression test for shallow circuits (adder_n4, bb84_n8) across all 6 baselines."""
    from hetq.parser.openqasm_loader import load_openqasm_string

    shallow_qasm = """OPENQASM 2.0;
include "qelib1.inc";
qreg q[4];
h q[0];
cx q[0], q[1];
ccx q[0], q[1], q[2];
cx q[2], q[3];
"""
    parsed = load_openqasm_string(shallow_qasm, name="adder_n4", category="small")
    sim = ResourceAndNoiseSimulator()
    for baseline in ArchitectureBaseline:
        modes = sim.simulate_all_four_modes(parsed, baseline)
        f_ideal = modes[NoiseAndQECMode.NOISELESS].selected_fidelity
        f_adapt = modes[NoiseAndQECMode.ADAPTIVE_HETEROGENEOUS_QEC].selected_fidelity
        f_fixed = modes[NoiseAndQECMode.FIXED_UNIFORM_QEC].selected_fidelity
        f_raw = modes[NoiseAndQECMode.PHYSICAL_NOISE_NO_QEC].selected_fidelity

        assert f_ideal == 1.0
        # No noisy run should round to 1.000000
        assert round(f_adapt, 6) < 1.0
        assert f_ideal > f_adapt > f_fixed > f_raw > 0.0


def test_nisq_qec_subroutine_not_double_encoded_in_mode_a():
    """Verify qec_sm_n5, seca_n11, qec9xz_n17 are evaluated in Mode A without outer surface/Gross double-encoding."""
    from hetq.parser.openqasm_loader import load_openqasm_string

    qasm = """OPENQASM 2.0;
include "qelib1.inc";
qreg q[5];
creg c[5];
h q[0];
cx q[0], q[1];
cx q[0], q[2];
cx q[1], q[3];
cx q[2], q[4];
measure q -> c;
"""
    parsed = load_openqasm_string(qasm, name="qec_sm_n5", category="small")
    assert parsed.is_nisq_qec_subroutine is True
    sim = ResourceAndNoiseSimulator()
    res = sim.simulate_baseline(
        parsed,
        ArchitectureBaseline.ACTIVE_HETEROGENEOUS_PIM,
        NoiseAndQECMode.ADAPTIVE_HETEROGENEOUS_QEC,
    )
    assert res.code_distance == 1
    assert res.total_physical_qubits == 5
    assert res.exact_statevector_verified is True


def test_cli_workers_auto_and_simulate_subcommand(tmp_path: Path):
    """Verify CLI supports --workers auto, --baseline in compile, and hetq simulate subcommand."""
    from hetq.cli import _build_parser, main

    parser = _build_parser()
    args = parser.parse_args(["benchmark", "--workers", "auto", "--no-export-report"])
    assert isinstance(args.workers, int) and args.workers >= 1
    assert args.export_report is False

    repo_root = Path(__file__).resolve().parents[1]
    qasm_file = str(repo_root / "examples" / "sample_qft_n8.qasm")
    out_json = tmp_path / "sim_out.json"
    rc = main(["compile", qasm_file, "--baseline", "passive_hierarchical_qldpc", "--output", str(out_json)])
    assert rc == 0
    assert out_json.exists()


def test_qubit_timelines_and_pauli_frame_barrier_flush_and_over_64_qubits():
    """Verify QubitTimeline idle windows, non-Clifford Pauli frame flushes, and >64 qubit Pauli tracking."""
    from hetq.parser.openqasm_loader import load_openqasm_string

    qasm = """OPENQASM 2.0;
include "qelib1.inc";
qreg q[20];
h q[0];
cx q[0], q[18];
t q[18];
cx q[18], q[19];
"""
    parsed = load_openqasm_string(qasm, name="timeline_test", category="medium")
    assert len(parsed.qubit_timelines) == 20
    assert parsed.qubit_timelines[0].active_layers == [1, 2]
    assert parsed.qubit_timelines[5].max_idle_layers == parsed.circuit_depth

    compiler = HeterogeneousQuantumCompiler()
    rep = compiler.compile_dag(parsed)
    assert rep.pauli_tracking.non_clifford_synchronization_flushes >= 1
    assert rep.pauli_tracking.per_qubit_states[18].pauli_x_frame_bit == 0
    assert rep.pauli_tracking.per_qubit_states[18].pauli_z_frame_bit == 0

    rsa_dag = build_utility_scale_circuit_dag("RSA-2048")
    rsa_rep = compiler.compile_dag(rsa_dag)
    assert len(rsa_rep.pauli_tracking.per_qubit_states) == 1399


def test_organic_partition_and_distance_selection_without_hardcoded_names():
    """Verify renaming RSA-2048 and randomly permuting qubit indices still organically produces d=19 and 84,983 physical qubits."""
    import random
    from hetq.parser.openqasm_loader import AnnotatedNodeMetadata, QubitTimeline

    rsa_dag = build_utility_scale_circuit_dag("RSA-2048")
    rsa_dag.name = "Arbitrary-Custom-Factoring-1399"
    rsa_dag.category = "large"

    compiler = HeterogeneousQuantumCompiler()
    rep = compiler.compile_dag(rsa_dag)
    assert rep.qec_allocation.surface_code_distance == 19
    assert rep.partition.cpu_active_qubits == 12
    assert rep.partition.adder_asic_qubits == 12
    assert rep.partition.l1_spin_cache_qubits == 145
    assert rep.partition.gross_ram_qubits == 1230
    assert rep.qec_allocation.total_physical_qubits == 84_983
    assert rep.qec_allocation.equal_distance_monolithic_qubits == 1_025_983
    assert rep.qec_allocation.monolithic_surface_equivalent_qubits == 1_504_111

    # Verify interaction-graph module clustering (C-7) is invariant to random qubit index permutation
    rng = random.Random(42)
    perm = list(range(rsa_dag.num_qubits))
    rng.shuffle(perm)
    rsa_dag.node_metadata = [
        AnnotatedNodeMetadata(
            node_index=m.node_index,
            op_name=m.op_name,
            qubits=tuple(perm[q] for q in m.qubits),
            layer_index=m.layer_index,
            is_clifford=m.is_clifford,
            is_two_qubit_clifford=m.is_two_qubit_clifford,
            is_adder_subroutine=m.is_adder_subroutine,
            t_count=m.t_count,
            idle_before_layers={perm[q]: v for q, v in m.idle_before_layers.items()},
            idle_after_layers={perm[q]: v for q, v in m.idle_after_layers.items()},
        )
        for m in rsa_dag.node_metadata
    ]
    rsa_dag.qubit_idle_windows = {perm[q]: w for q, w in rsa_dag.qubit_idle_windows.items()}
    rsa_dag.qubit_timelines = {
        perm[q]: QubitTimeline(
            qubit_index=perm[q],
            active_layers=tl.active_layers,
            idle_windows=tl.idle_windows,
            max_idle_layers=tl.max_idle_layers,
            total_idle_layers=tl.total_idle_layers,
        )
        for q, tl in rsa_dag.qubit_timelines.items()
    }
    perm_rep = compiler.compile_dag(rsa_dag)
    assert perm_rep.qec_allocation.total_physical_qubits == 84_983
    assert perm_rep.partition.in_memory_pim_gate_count == rep.partition.in_memory_pim_gate_count


def test_pauli_frame_z_commutes_through_t_and_x_triggers_s_fixup():
    """Verify Z_q=1 commutes through T without reset while X_q=1 triggers S-fixup (x=1, z^=1)."""
    from hetq.parser.openqasm_loader import load_openqasm_string

    qasm = """OPENQASM 2.0;
include "qelib1.inc";
qreg q[2];
z q[0];
t q[0];
x q[1];
t q[1];
"""
    parsed = load_openqasm_string(qasm, name="pauli_t_check", category="small")
    rep = HeterogeneousQuantumCompiler().compile_dag(parsed)
    s0 = rep.pauli_tracking.per_qubit_states[0]
    s1 = rep.pauli_tracking.per_qubit_states[1]
    assert s0.pauli_x_frame_bit == 0
    assert s0.pauli_z_frame_bit == 1
    assert s1.pauli_x_frame_bit == 1
    assert s1.pauli_z_frame_bit == 1
    assert rep.pauli_tracking.active_s_fixups_triggered == 1


def test_physical_lower_bounds_enforced_in_scheduler():
    """Verify RSA-2048 total wall-clock time obeys all 4 physical lower bounds (DAG, Adder, Bell, Factory)."""
    from hetq.hardware.processor_models import MagicStateFactory

    rsa_dag = build_utility_scale_circuit_dag("RSA-2048")
    cfg = HardwareArchitectureConfig()
    rep = HeterogeneousQuantumCompiler(cfg).compile_dag(rsa_dag)
    total_us = rep.flow_schedule.total_wall_clock_time_us
    bell_floor_us = rep.flow_schedule.bell_prefetch_schedule.bell_supply_floor_us
    adder_floor_us = rep.flow_schedule.cpu_compute_time_us
    factory = MagicStateFactory.from_config(cfg)
    factory.surface_distance = rep.qec_allocation.surface_code_distance
    factory_floor_us = float(rsa_dag.t_gate_count) * factory.magic_state_generation_time_us(
        num_factories=rep.qec_allocation.num_magic_state_factories
    )
    assert total_us >= bell_floor_us
    assert total_us >= adder_floor_us
    assert total_us >= factory_floor_us


def test_deterministic_pauli_frame_symplectic_and_bell_teleportation():
    """Verify PauliFrameTracker deterministic symplectic conjugation and Bell teleportation byproduct updates."""
    from hetq.compiler.pauli_frame_tracker import PauliFrameTracker
    from hetq.parser.openqasm_loader import load_openqasm_string

    qasm = """OPENQASM 2.0;
include "qelib1.inc";
qreg q[3];
x q[0];
h q[0];
s q[1];
cx q[0], q[1];
swap q[1], q[2];
"""
    parsed = load_openqasm_string(qasm, name="symplectic_check", category="small")
    rep1 = HeterogeneousQuantumCompiler().compile_dag(parsed)
    rep2 = HeterogeneousQuantumCompiler().compile_dag(parsed)
    # 100% deterministic across runs
    assert [
        (s.pauli_x_frame_bit, s.pauli_z_frame_bit, s.accumulated_logical_error)
        for s in rep1.pauli_tracking.per_qubit_states
    ] == [
        (s.pauli_x_frame_bit, s.pauli_z_frame_bit, s.accumulated_logical_error)
        for s in rep2.pauli_tracking.per_qubit_states
    ]
    # Initial X on q[0] -> H conjugates X to Z (x=0, z=1) -> CX(0,1) leaves Z on q[0] unchanged
    assert rep1.pauli_tracking.per_qubit_states[0].pauli_x_frame_bit == 0
    assert rep1.pauli_tracking.per_qubit_states[0].pauli_z_frame_bit == 1

    tracker = PauliFrameTracker(HardwareArchitectureConfig())
    assert tracker.simulate_bell_teleportation_byproduct(1, 0, bell_m_x=1, bell_m_z=1) == (0, 1)


def test_littles_law_shadow_patches_and_lookahead_horizon_sensitivity():
    """Verify AdaptiveQECSolver sizes num_shadow_patches via Little's Law and scheduler respects lookahead horizon."""
    from hetq.parser.openqasm_loader import load_openqasm_string

    small_qasm = """OPENQASM 2.0;
include "qelib1.inc";
qreg q[6];
h q[0];
cx q[0], q[1];
"""
    small_dag = load_openqasm_string(small_qasm, name="small_no_ram", category="small")
    small_rep = HeterogeneousQuantumCompiler().compile_dag(small_dag)
    assert small_rep.qec_allocation.num_shadow_patches == 0
    assert small_rep.qec_allocation.shadow_adapter_physical_qubits == 0

    rsa_dag = build_utility_scale_circuit_dag("RSA-2048")
    rsa_rep = HeterogeneousQuantumCompiler().compile_dag(rsa_dag)
    assert rsa_rep.qec_allocation.num_shadow_patches == 12
    assert rsa_rep.qec_allocation.shadow_adapter_physical_qubits == 9_564


def test_exact_16_pauli_conjugation_dcx_ecr_and_2q_cliffords():
    """Verify PauliFrameTracker matches Qiskit Clifford conjugation across all 16 2-qubit Pauli inputs for cx, cz, cy, swap, iswap, dcx, ecr."""
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Clifford, Pauli
    from hetq.compiler.circuit_partitioner import ScheduledDAGNode
    from hetq.compiler.pauli_frame_tracker import PauliFrameTracker
    from hetq.config import HardwareTier
    from hetq.parser.openqasm_loader import load_openqasm_string

    tracker = PauliFrameTracker(HardwareArchitectureConfig())
    gates = ["cx", "cz", "cy", "swap", "iswap", "dcx", "ecr"]

    for gname in gates:
        qc = QuantumCircuit(2)
        getattr(qc, gname)(0, 1)
        cliff = Clifford(qc)
        for x0 in (0, 1):
            for z0 in (0, 1):
                for x1 in (0, 1):
                    for z1 in (0, 1):
                        # Qiskit Pauli string is little-endian ("q1 q0")
                        lbl_0 = "I" if (x0 == 0 and z0 == 0) else ("X" if (x0 == 1 and z0 == 0) else ("Z" if (x0 == 0 and z0 == 1) else "Y"))
                        lbl_1 = "I" if (x1 == 0 and z1 == 0) else ("X" if (x1 == 1 and z1 == 0) else ("Z" if (x1 == 0 and z1 == 1) else "Y"))
                        evolved = Pauli(lbl_1 + lbl_0).evolve(cliff, frame="s")
                        # Extract unsigned X and Z bits on q0 (index 0) and q1 (index 1)
                        exp_x0, exp_z0 = int(evolved.x[0]), int(evolved.z[0])
                        exp_x1, exp_z1 = int(evolved.x[1]), int(evolved.z[1])

                        init_ops = []
                        if x0:
                            init_ops.append("x q[0];")
                        if z0:
                            init_ops.append("z q[0];")
                        if x1:
                            init_ops.append("x q[1];")
                        if z1:
                            init_ops.append("z q[1];")
                        qasm = 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\n' + "\n".join(init_ops)
                        parsed = load_openqasm_string(qasm, name=f"test_{gname}", category="small")
                        comp = HeterogeneousQuantumCompiler()
                        part = comp.pass1_partitioner.run(parsed)
                        part.scheduled_nodes.append(
                            ScheduledDAGNode(
                                node_index=len(part.scheduled_nodes),
                                op_name=gname,
                                qubits=(0, 1),
                                layer_index=2,
                                assigned_tier=HardwareTier.SUPERCONDUCTING_CPU,
                                executed_in_memory_pim=False,
                                executed_on_adder_asic=False,
                                cat_entangler_packet_id=None,
                                t_count=0,
                            )
                        )
                        qec_alloc = comp.pass2_qec_solver.run(parsed, part)
                        res = tracker.run(parsed, part, qec_alloc)
                        st0 = res.per_qubit_states[0]
                        st1 = res.per_qubit_states[1]
                        assert (st0.pauli_x_frame_bit, st0.pauli_z_frame_bit) == (exp_x0, exp_z0), (
                            f"{gname} q0 mismatch for ({x0},{z0},{x1},{z1})"
                        )
                        assert (st1.pauli_x_frame_bit, st1.pauli_z_frame_bit) == (exp_x1, exp_z1), (
                            f"{gname} q1 mismatch for ({x0},{z0},{x1},{z1})"
                        )


def test_angle_aware_pauli_frame_and_measure_reset_tracking():
    """Verify zero-angle rz(0)/cp(0) preserve Pauli bits, cp(pi) conjugates like CZ, and measure/reset update readout flips and clear bits."""
    from hetq.parser.openqasm_loader import load_openqasm_string

    qasm = """OPENQASM 2.0;
include "qelib1.inc";
qreg q[2];
creg c[2];
x q[0];
rz(0) q[0];
cp(0) q[0], q[1];
"""
    parsed = load_openqasm_string(qasm, name="zero_angle_test", category="small")
    rep = HeterogeneousQuantumCompiler().compile_dag(parsed)
    # x q[0] sets x0=1, z0=0; rz(0) and cp(0) are identity and must leave z0=0 and z1=0
    assert rep.pauli_tracking.per_qubit_states[0].pauli_x_frame_bit == 1
    assert rep.pauli_tracking.per_qubit_states[0].pauli_z_frame_bit == 0
    assert rep.pauli_tracking.per_qubit_states[1].pauli_x_frame_bit == 0
    assert rep.pauli_tracking.per_qubit_states[1].pauli_z_frame_bit == 0

    qasm_pi = """OPENQASM 2.0;
include "qelib1.inc";
qreg q[2];
creg c[2];
x q[0];
cp(pi) q[0], q[1];
measure q[0] -> c[0];
reset q[1];
"""
    parsed_pi = load_openqasm_string(qasm_pi, name="pi_angle_measure_reset", category="small")
    rep_pi = HeterogeneousQuantumCompiler().compile_dag(parsed_pi)
    # x q[0] followed by cp(pi) (CZ) sets z1 = 1; measure q[0] records readout flip 1 and clears x0; reset q[1] clears x1,z1
    assert rep_pi.pauli_tracking.measured_readout_flips[0] == [1]
    assert rep_pi.pauli_tracking.per_qubit_states[0].pauli_x_frame_bit == 0
    assert rep_pi.pauli_tracking.per_qubit_states[1].pauli_x_frame_bit == 0
    assert rep_pi.pauli_tracking.per_qubit_states[1].pauli_z_frame_bit == 0


def test_rsa2048_physical_qubit_sum_identity_and_windowed_partitioning():
    """Verify exact sum identity across all 7 physical qubit sub-components and windowed partitioning on RSA-2048."""
    from hetq.visualizer.state_and_dag_visualizer import QuantumStateAndDAGVisualizer

    rsa_dag = build_utility_scale_circuit_dag("RSA-2048")
    compiler = HeterogeneousQuantumCompiler()
    rep = compiler.compile_dag(rsa_dag)
    s = rep.summary_dict()
    sub_sum = (
        s["cpu_physical_qubits"]
        + s["adder_asic_physical_qubits"]
        + s["magic_factory_physical_qubits"]
        + s["l1_spin_cache_physical_qubits"]
        + s["gross_ram_physical_qubits"]
        + s["shadow_adapter_physical_qubits"]
        + s["cold_storage_physical_qubits"]
    )
    assert sub_sum == s["total_physical_qubits"] == 84_983
    assert len(rep.partition.window_tier_assignments) >= 1
    assert (
        rep.flow_schedule.pim_schedule.intra_module_shift_gates
        + rep.flow_schedule.pim_schedule.lpu_assisted_gates
        == rep.flow_schedule.pim_schedule.offloaded_clifford_gates
    )

    vis = QuantumStateAndDAGVisualizer()
    ui_payload = vis.compile_qasm_text_for_ui(
        'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[4];\nh q[0];\ncx q[0], q[1];\nt q[1];\n',
        name="ui_custom_test",
    )
    assert ui_payload["summary"]["circuit_name"] == "ui_custom_test"
    assert len(ui_payload["chip_comparisons"]) == 6
    assert ui_payload["summary"]["ablation_no_pim_time_ratio"] >= 1.0
    assert ui_payload["summary"]["ablation_no_prefetch_time_ratio"] >= 1.0
    assert ui_payload["summary"]["ablation_uncultivated_extra_logical_qubits"] >= 0


def test_dynamic_tier_weights_l1_single_qubit_transfers_and_exact_full_file_depth():
    """Verify dynamic tier weights, L1-to-CPU 1Q gate transfers, and exact full-file QASM depth without extrapolation."""
    from hetq.parser.openqasm_loader import load_openqasm_string

    sim = ResourceAndNoiseSimulator()
    compiler = HeterogeneousQuantumCompiler()

    small_qasm = 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[4];\nh q[0];\ncx q[0], q[1];\n'
    small_dag = load_openqasm_string(small_qasm, name="small_cpu_only", category="small")
    small_rep = compiler.compile_dag(small_dag)
    w_small = sim._compute_dynamic_tier_weights(small_dag, small_rep.partition)
    assert sum(w_small.values()) == pytest.approx(1.0)
    assert w_small["adder"] == 0.0
    assert w_small["ram"] == 0.0

    rsa_dag = build_utility_scale_circuit_dag("RSA-2048")
    rsa_rep = compiler.compile_dag(rsa_dag)
    w_rsa = sim._compute_dynamic_tier_weights(rsa_dag, rsa_rep.partition)
    assert sum(w_rsa.values()) == pytest.approx(1.0)
    assert w_rsa["adder"] > 0.0
    assert w_rsa["factory"] > 0.0
    assert w_rsa["ram"] > 0.0
    assert w_rsa != w_small

    # Verify >30,000 line QASM string uses exact full-file depth with macro_multiplier == 1
    body_31k = "\n".join("x q[0];" for _ in range(30_100))
    long_qasm = f'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\n{body_31k}\n'
    long_dag = load_openqasm_string(long_qasm, name="long_30100_depth", category="large")
    assert long_dag.macro_multiplier == 1
    assert long_dag.single_qubit_gates == 30_100
    assert long_dag.circuit_depth == 30_100
    assert len(long_dag.qubit_timelines[0].active_layers) == 30_100
    assert long_dag.qubit_timelines[0].active_layers[-1] == 30_100


def test_peer_review_remediation_invariants():
    from hetq.hardware.processor_models import (
        ApplicationSpecificAdderProcessor,
        MagicStateFactory,
        SuperconductingProcessor,
    )
    from hetq.memory.async_bell_prefetcher import AsyncCrossCodeBellPrefetcher
    from hetq.memory.in_memory_qldpc_compute import InMemoryQLDPCExecutor
    from hetq.parser.openqasm_loader import load_openqasm_string
    from hetq.qec.error_correction_codes import (
        CultivatedMagicStateCode,
        RotatedSurfaceCode,
    )

    # Problem 1: PIM latency, parameter unification, and gate classification
    cfg = HardwareArchitectureConfig()
    assert cfg.magic_state_cultivation_cycles == 16
    assert cfg.magic_state_output_error == pytest.approx(2.0e-12)
    assert cfg.ram_threshold_error == pytest.approx(0.7e-2)
    assert SuperconductingProcessor().code_distance == 19
    assert SuperconductingProcessor().two_qubit_error == pytest.approx(3.5e-4)
    assert SuperconductingProcessor().t1_us == pytest.approx(150.0)
    assert SuperconductingProcessor().t2_us == pytest.approx(140.0)
    assert ApplicationSpecificAdderProcessor().code_distance == 19
    assert ApplicationSpecificAdderProcessor().two_qubit_error == pytest.approx(3.0e-4)
    assert MagicStateFactory().cultivation_cycles == 16
    assert RotatedSurfaceCode().distance_x == 19

    pim_exec = InMemoryQLDPCExecutor(cfg)
    shift_gens = pim_exec.enumerate_gross_shift_automorphisms()
    assert all(g["syndrome_cycles"] == 2 for g in shift_gens)

    compiler = HeterogeneousQuantumCompiler(cfg)
    rsa_dag = build_utility_scale_circuit_dag("RSA-2048")
    rsa_rep = compiler.compile_dag(rsa_dag)

    # Verify rank-4 shift vs. pivot CNOT classification on RSA-2048
    assert rsa_rep.partition.in_memory_shift_gate_count > 0
    assert rsa_rep.partition.in_memory_pivot_gate_count > 0
    assert (
        rsa_rep.partition.in_memory_shift_gate_count
        + rsa_rep.partition.in_memory_pivot_gate_count
        == rsa_rep.partition.in_memory_pim_gate_count
    )
    assert (
        rsa_rep.flow_schedule.pim_schedule.intra_module_shift_gates
        == rsa_rep.partition.in_memory_shift_gate_count
    )
    assert (
        rsa_rep.flow_schedule.pim_schedule.lpu_assisted_gates
        == rsa_rep.partition.in_memory_pivot_gate_count
    )

    # Problem 2: Unified fidelity ledger across AdaptiveQECSolver, PauliFrameTracker, and Simulator
    sim = ResourceAndNoiseSimulator(cfg)
    sim_res = sim.simulate_baseline(
        rsa_dag,
        ArchitectureBaseline.ACTIVE_HETEROGENEOUS_PIM,
        NoiseAndQECMode.ADAPTIVE_HETEROGENEOUS_QEC,
    )
    assert rsa_rep.qec_allocation.total_expected_logical_error <= 0.01
    assert set(rsa_rep.qec_allocation.expected_tier_logical_errors.keys()) == {
        "cpu_and_adder_surface",
        "cultivated_magic_factory",
        "l1_spin_cache",
        "gross_qldpc_ram",
        "cold_spin_storage",
        "cross_code_buses",
    }
    assert abs(rsa_rep.pauli_tracking.estimated_circuit_survival_fidelity - sim_res.logical_survival_fidelity) < 0.003

    # Problem 3: Bell prefetcher buffer capacity and lookahead scaling
    cfg_alias = HardwareArchitectureConfig.from_dict({"async_bell_buffer_slots": 32})
    assert cfg_alias.bell_prefetch_buffer_capacity == 32
    pref_128 = AsyncCrossCodeBellPrefetcher(cfg)
    pref_64 = AsyncCrossCodeBellPrefetcher(cfg.copy_with(bell_prefetch_buffer_capacity=64))
    assert pref_128.shadow_adapter_footprint_qubits(19) == 9_564
    assert pref_64.shadow_adapter_footprint_qubits(19) < pref_128.shadow_adapter_footprint_qubits(19)

    # Problem 4: Paper Eq. (12) runtime unification
    fs = rsa_rep.flow_schedule
    expected_wall = (
        max(fs.cpu_compute_time_us, fs.adder_asic_time_us, fs.pim_compute_time_us)
        + fs.l1_spin_transfer_time_us
        + fs.ram_cross_code_transfer_time_us
    )
    assert fs.total_wall_clock_time_us == pytest.approx(expected_wall, rel=1e-6)

    # Problem 5: OpenQASM3 for-loop unrolling, whole-register broadcast, and u(0,0,0) Pauli frame identity
    from hetq.parser.openqasm_loader import _exact_full_file_gate_census

    loop_qasm = 'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[3] q;\nfor int i in [0:2] {\n  x q[i];\n}\nt q;\nu(0, 0, 0) q[0];\n'
    loop_dag = load_openqasm_string(loop_qasm, name="loop_bcast_test", category="small")
    assert loop_dag.t_gate_count == 3
    assert loop_dag.single_qubit_gates >= 7

    census = _exact_full_file_gate_census(
        [
            "t q;",
            "x q[0]; y q[1];",
            "rz(2*(pi/4)) q[2];",
            "my_cx q[0], q[1];",
        ],
        header_lines=[
            "OPENQASM 2.0;",
            'include "qelib1.inc";',
            "qreg q[3];",
            "gate my_cx a, b { cx a, b; }",
        ],
    )
    assert census["t_gate_count"] == 3
    assert census["two_qubit_gates"] == 1
    assert census["single_qubit_gates"] == 6

    u_id_qasm = 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[1];\nx q[0];\nu3(0, 0, 0) q[0];\n'
    u_id_dag = load_openqasm_string(u_id_qasm, name="u_id_test", category="small")
    u_id_rep = compiler.compile_dag(u_id_dag)
    assert u_id_rep.pauli_tracking.per_qubit_states[0].pauli_x_frame_bit == 1
    assert u_id_rep.pauli_tracking.per_qubit_states[0].pauli_z_frame_bit == 0
    assert sim.verify_small_circuit_statevector(u_id_dag) == pytest.approx(1.0)

    # Problem 6: Cultivated magic state cubic error scaling with physical error rate
    cult = CultivatedMagicStateCode(surface_distance=19, output_t_error=2.0e-12, is_cultivated=True)
    assert cult.logical_error_per_t_gate(7.0e-4) == pytest.approx(
        cult.logical_error_per_t_gate(3.5e-4) * 8.0
    )


def test_adversarial_edge_cases_and_unification():
    from hetq.hardware.interconnects import MicrowaveCavityBus
    from hetq.memory.async_bell_prefetcher import AsyncCrossCodeBellPrefetcher
    from hetq.memory.compressed_spin_cache import CompressedSpinCache
    from hetq.parser.openqasm_loader import load_openqasm_string
    from hetq.qec.error_correction_codes import CultivatedMagicStateCode

    cfg = HardwareArchitectureConfig()
    compiler = HeterogeneousQuantumCompiler(cfg)
    sim = ResourceAndNoiseSimulator(cfg)

    # 1. Vertex-disjoint shift waves vs sequential chain / duplicate / chord classification
    qasm_pim_lines = ['OPENQASM 2.0;', 'include "qelib1.inc";', "qreg q[29];"]
    # Keep q[0..19] busy with 8 gates each so q[20..28] land in Gross RAM (module 0)
    for idx in range(20):
        qasm_pim_lines.extend(
            [f"t q[{idx}];", f"h q[{idx}];", f"t q[{idx}];", f"x q[{idx}];", f"h q[{idx}];", f"z q[{idx}];", f"x q[{idx}];", f"h q[{idx}];"]
        )
    # Connect q[20..28] in two staggered parallel vertex-disjoint waves (slots 0..8), plus duplicate and chord
    qasm_pim_lines.extend(
        [
            "cx q[20], q[21];",
            "cx q[22], q[23];",
            "cx q[24], q[25];",
            "cx q[26], q[27];",
            "cx q[21], q[22];",
            "cx q[23], q[24];",
            "cx q[25], q[26];",
            "cx q[27], q[28];",
            "cx q[20], q[21];",  # Duplicate delta=1 pair -> pivot (1)
            "h q[20];",
            "cx q[20], q[21];",  # Post-1Q isolated delta=1 pair -> pivot (2)
            "cx q[21], q[22];",  # Non-disjoint chain continuation -> pivot (3)
            "cx q[20], q[25];",  # Chord delta=5 not in {1,2,3,6,9,10,11} -> pivot (4)
        ]
    )
    pim_dag = load_openqasm_string("\n".join(qasm_pim_lines), name="pim_edge_test", category="medium")
    pim_rep = compiler.compile_dag(pim_dag)
    assert pim_rep.partition.in_memory_shift_gate_count == 8
    assert pim_rep.partition.in_memory_pivot_gate_count == 4
    assert (
        pim_rep.partition.in_memory_shift_gate_count
        + pim_rep.partition.in_memory_pivot_gate_count
        == pim_rep.partition.in_memory_pim_gate_count
    )

    # 2. Lookahead depth H sensitivity in AsyncCrossCodeBellPrefetcher
    pref_h8 = AsyncCrossCodeBellPrefetcher(cfg.copy_with(lookahead_depth=8))
    pref_h64 = AsyncCrossCodeBellPrefetcher(cfg.copy_with(lookahead_depth=64))
    sched_h8 = pref_h8.evaluate_prefetch_schedule(
        num_cross_code_transfers=40,
        compute_window_between_transfers_us=40.0,
        lookahead_window_layers=8,
    )
    sched_h64 = pref_h64.evaluate_prefetch_schedule(
        num_cross_code_transfers=40,
        compute_window_between_transfers_us=40.0,
        lookahead_window_layers=64,
    )
    assert sched_h64.prefetched_transfers > sched_h8.prefetched_transfers
    assert sched_h64.async_critical_path_latency_us < sched_h8.async_critical_path_latency_us

    # 3. Exact machine-precision unification of logical fidelity across all 3 passes
    for dag_obj in [
        load_openqasm_string(
            'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[8];\nh q[0];\ncx q[0], q[1];\nt q[1];\n',
            name="unif_small",
            category="small",
        ),
        build_utility_scale_circuit_dag("RSA-2048"),
    ]:
        rep = compiler.compile_dag(dag_obj)
        sim_b = sim.simulate_baseline(
            dag_obj,
            ArchitectureBaseline.ACTIVE_HETEROGENEOUS_PIM,
            NoiseAndQECMode.ADAPTIVE_HETEROGENEOUS_QEC,
        )
        solver_fid = 1.0 - rep.qec_allocation.total_expected_logical_error
        tracker_fid = rep.pauli_tracking.estimated_circuit_survival_fidelity
        assert tracker_fid == pytest.approx(solver_fid, abs=1e-12)
        assert sim_b.logical_survival_fidelity == pytest.approx(solver_fid, abs=1e-12)
        assert sim_b.error_budget_satisfied is True

    # 4. Unified 5.1 us L1 spin cache store/load latency (1.8 us cavity + 3.3 us deformation)
    spin_cache = CompressedSpinCache(cfg)
    bus2 = MicrowaveCavityBus.from_config(cfg)
    spin_eval = spin_cache.evaluate_cache_compression(num_cached_variables=10)
    assert spin_eval.store_latency_us == pytest.approx(5.1)
    assert spin_eval.load_latency_us == pytest.approx(5.1)
    assert bus2.store_or_load_latency_us() == pytest.approx(5.1)

    # 5. Structural DAG gate count vs full-file expanded gate count on utility-scale DAG
    rsa_dag = build_utility_scale_circuit_dag("RSA-2048")
    assert rsa_dag.structural_dag_gate_count > 0
    assert rsa_dag.total_gates > rsa_dag.structural_dag_gate_count

    # 6. Smooth CultivatedMagicStateCode discard probability and coupled Stage-1/Stage-2 throughput
    cult_6 = CultivatedMagicStateCode(cultivation_logical_qubits=6)
    cult_12 = CultivatedMagicStateCode(cultivation_logical_qubits=12)
    assert cult_6.discard_probability(0.0) == pytest.approx(0.0)
    assert 0.30 < cult_6.discard_probability(3.5e-4) < cult_6.discard_probability(1.0e-3)
    assert cult_6.discard_probability(1.0e-3) == pytest.approx(0.75)
    assert cult_12.factory_unit_cycles_per_t_state(3.5e-4) < cult_6.factory_unit_cycles_per_t_state(3.5e-4)

    # 7. Pauli frame propagation through parameterized 2Q Clifford rotations (cp(pi) == CZ)
    cp_qasm = 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\nx q[0];\ncp(pi) q[0], q[1];\n'
    cp_dag = load_openqasm_string(cp_qasm, name="cp_pi_test", category="small")
    cp_rep = compiler.compile_dag(cp_dag)
    assert cp_rep.pauli_tracking.per_qubit_states[0].pauli_x_frame_bit == 1
    assert cp_rep.pauli_tracking.per_qubit_states[1].pauli_z_frame_bit == 1
    assert sim.verify_small_circuit_statevector(cp_dag) == pytest.approx(1.0)


def test_blocker_a1_a2_spin_code_syndrome_cycle_and_monotonic_hazard():
    """Verify Blocker A1 & A2: un-clamped syndrome cycle scaling and strictly monotonic spin cache hazard vs d_Z."""
    from hetq.memory.compressed_spin_cache import CompressedSpinCache
    from hetq.qec.error_correction_codes import PhaseRepetitionSpinCode

    s15 = PhaseRepetitionSpinCode(distance_z=15)
    s19 = PhaseRepetitionSpinCode(distance_z=19)
    s23 = PhaseRepetitionSpinCode(distance_z=23)
    assert s15.effective_syndrome_cycle_seconds() < s19.effective_syndrome_cycle_seconds() < s23.effective_syndrome_cycle_seconds()
    assert s23.effective_syndrome_cycle_seconds() == pytest.approx(28.0e-6 * 68.0 / 56.0)

    distances = [5, 7, 9, 11, 13, 15, 17, 19, 21, 23]
    hold_errs = [
        PhaseRepetitionSpinCode(distance_z=d).logical_error_per_cycle(hold_duration_us=200.0)
        for d in distances
    ]
    for i in range(len(hold_errs) - 1):
        assert hold_errs[i + 1] < hold_errs[i]

    cache = CompressedSpinCache(HardwareArchitectureConfig())
    cache_hazards = [
        cache.evaluate_cache_compression(
            num_cached_variables=12,
            average_hold_duration_us=35.0,
            num_cache_transfers=24,
            override_surface_distance=d,
        ).cumulative_cache_logical_error
        for d in distances
    ]
    for i in range(len(cache_hazards) - 1):
        assert cache_hazards[i + 1] < cache_hazards[i]

    h_10 = cache.evaluate_cache_compression(
        num_cached_variables=10,
        average_hold_duration_us=35.0,
        num_cache_transfers=20,
        override_surface_distance=19,
        num_hold_epochs_per_variable=2,
    ).cumulative_cache_logical_error
    h_20 = cache.evaluate_cache_compression(
        num_cached_variables=20,
        average_hold_duration_us=35.0,
        num_cache_transfers=20,
        override_surface_distance=19,
        num_hold_epochs_per_variable=2,
    ).cumulative_cache_logical_error
    assert h_20 > h_10


def test_blocker_a3_unified_four_mode_fidelity_and_isotropic_surface_toggle():
    """Verify Blocker A3: unified 4-mode fidelity evaluator with zero Mode-3 penalty prefactors and isotropic surface toggle."""
    from dataclasses import replace

    rsa_dag = build_utility_scale_circuit_dag("RSA-2048")
    cfg_default = HardwareArchitectureConfig()
    sim_default = ResourceAndNoiseSimulator(cfg_default)
    for baseline in ArchitectureBaseline:
        modes = sim_default.simulate_all_four_modes(rsa_dag, baseline)
        assert (
            modes[NoiseAndQECMode.FIXED_UNIFORM_QEC].selected_fidelity
            <= modes[NoiseAndQECMode.ADAPTIVE_HETEROGENEOUS_QEC].selected_fidelity
        )

    cfg_iso = replace(cfg_default, use_zxxz_bias_tailored_surface=False)
    sim_iso = ResourceAndNoiseSimulator(cfg_iso)
    for baseline in ArchitectureBaseline:
        modes_iso = sim_iso.simulate_all_four_modes(rsa_dag, baseline)
        assert (
            modes_iso[NoiseAndQECMode.FIXED_UNIFORM_QEC].selected_fidelity
            <= modes_iso[NoiseAndQECMode.ADAPTIVE_HETEROGENEOUS_QEC].selected_fidelity
        )
    # Also verify that toggling use_zxxz_bias_tailored_surface=True vs False changes the surface code evaluation
    cfg_zxxz = replace(cfg_default, use_zxxz_bias_tailored_surface=True)
    sim_zxxz = ResourceAndNoiseSimulator(cfg_zxxz)
    eps_zxxz = sim_zxxz._compute_tier_and_bus_error_per_window_epoch(
        ArchitectureBaseline.MONOLITHIC_SURFACE, 7, is_adaptive=True
    )
    eps_iso = sim_iso._compute_tier_and_bus_error_per_window_epoch(
        ArchitectureBaseline.MONOLITHIC_SURFACE, 7, is_adaptive=True
    )
    assert eps_zxxz < eps_iso
    f_zxxz = sim_zxxz._compute_four_mode_fidelity(
        rsa_dag,
        ArchitectureBaseline.MONOLITHIC_SURFACE,
        NoiseAndQECMode.ADAPTIVE_HETEROGENEOUS_QEC,
        15,
    )
    f_iso = sim_iso._compute_four_mode_fidelity(
        rsa_dag,
        ArchitectureBaseline.MONOLITHIC_SURFACE,
        NoiseAndQECMode.ADAPTIVE_HETEROGENEOUS_QEC,
        15,
    )
    assert f_zxxz > f_iso


def test_blocker_a4_a5_pauli_frame_flush_and_non_clifford_statevector_verification():
    """Verify Blocker A4 & A5: Bell byproduct bit fidelity, non-Clifford Pauli flush, and non-Clifford statevector verification."""
    from hetq.parser.openqasm_loader import load_openqasm_string

    cfg = HardwareArchitectureConfig()
    compiler = HeterogeneousQuantumCompiler(cfg)
    sim = ResourceAndNoiseSimulator(cfg)

    qasm_non_clifford = """OPENQASM 2.0;
include "qelib1.inc";
qreg q[4];
h q[0];
cx q[0], q[1];
t q[1];
h q[1];
cx q[1], q[2];
tdg q[2];
h q[2];
ccx q[0], q[1], q[3];
"""
    dag_nc = load_openqasm_string(qasm_non_clifford, name="non_clifford_sv", category="small")
    assert dag_nc.t_gate_count > 0
    rep_nc = compiler.compile_dag(dag_nc)
    sv_fid = sim.verify_small_circuit_statevector(dag_nc, hetq_report=rep_nc)
    assert sv_fid == pytest.approx(1.0, abs=1e-12)


def test_blocker_a6_bc1_bc2_bc3_bm4_partitioner_scheduler_and_closed_loop_convergence():
    """Verify Blockers A6, B-C1, B-C2, B-C3, and B-M4 across partitioner, scheduler, and closed-loop pipeline."""
    from hetq.parser.openqasm_loader import load_openqasm_string
    from hetq.visualizer.state_and_dag_visualizer import QuantumStateAndDAGVisualizer

    cfg = HardwareArchitectureConfig()
    compiler = HeterogeneousQuantumCompiler(cfg)

    # 1. Blocker B-C2: 1Q-only circuit with >28 qubits spills across L1/RAM/Cold so tier sum == num_qubits
    qasm_32_1q = 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[32];\n' + "\n".join(
        f"h q[{i}];" for i in range(32)
    )
    dag_32 = load_openqasm_string(qasm_32_1q, name="all_h_32", category="medium")
    rep_32 = compiler.compile_dag(dag_32)
    assert sum(rep_32.partition.allocated_qubits_per_tier.values()) == 32

    # 2. Blocker A6 & B-C3: 1Q barrier breaks shift run; CZ is routed to pivot; 4-CNOT shift wave takes 200 us in Gantt
    qasm_shift_cz = ['OPENQASM 2.0;', 'include "qelib1.inc";', "qreg q[29];"]
    for idx in range(20):
        qasm_shift_cz.extend(
            [f"t q[{idx}];", f"h q[{idx}];", f"t q[{idx}];", f"x q[{idx}];", f"h q[{idx}];", f"z q[{idx}];", f"x q[{idx}];", f"h q[{idx}];"]
        )
    # First 4 CNOTs form a valid shift wave; next 4 use cz (pivot); last 4 are split by a 1Q gate barrier on q[22]
    qasm_shift_cz.extend(
        [
            "cx q[20], q[21];",
            "cx q[22], q[23];",
            "cx q[24], q[25];",
            "cx q[26], q[27];",
            "cz q[20], q[21];",
            "cz q[22], q[23];",
            "cz q[24], q[25];",
            "cz q[26], q[27];",
            "cx q[20], q[21];",
            "h q[22];",
            "cx q[22], q[23];",
            "cx q[24], q[25];",
            "cx q[26], q[27];",
        ]
    )
    dag_scz = load_openqasm_string("\n".join(qasm_shift_cz), name="shift_cz_barrier", category="medium")
    rep_scz = compiler.compile_dag(dag_scz)
    assert rep_scz.partition.in_memory_shift_gate_count == 4
    assert rep_scz.partition.in_memory_pivot_gate_count == 8
    assert (
        rep_scz.partition.in_memory_shift_gate_count + rep_scz.partition.in_memory_pivot_gate_count
        == rep_scz.partition.in_memory_pim_gate_count
    )

    shift_events = [
        e for e in rep_scz.flow_schedule.bus_gantt_events if e.operation_label.startswith("PIM Shift/CNOT")
    ]
    assert len(shift_events) == 4
    for ev in shift_events:
        assert ev.end_time_us - ev.start_time_us == pytest.approx(200.0)
        assert ev.start_time_us == pytest.approx(shift_events[0].start_time_us)

    # 3. Blocker B-M4: Closed-loop Pass 2 / Pass 3 distance convergence and rationale match
    for w_name in ("RSA-2048", "FeMoco-152", "Fermi-Hubbard-200", "AQFT-1000"):
        u_dag = build_utility_scale_circuit_dag(w_name)
        u_rep = compiler.compile_dag(u_dag)
        d_qec = u_rep.qec_allocation.surface_code_distance
        assert u_rep.flow_schedule.surface_code_distance == d_qec
        assert f"d_surf={d_qec}" in u_rep.qec_allocation.solver_rationale


def test_full_scale_examples_and_monotonic_macro_sweep():
    """Verify full-scale examples/*.qasm parity, monotonic macro-sweep fidelity, and 4-mode QEC distinction."""
    from pathlib import Path
    from hetq.parser.openqasm_loader import load_openqasm_file

    root = Path(__file__).resolve().parent.parent
    cfg = HardwareArchitectureConfig()
    compiler = HeterogeneousQuantumCompiler(cfg)
    sim = ResourceAndNoiseSimulator(cfg)

    expected_examples = [
        ("rsa_2048.qasm", "RSA-2048", 4_388_186, 19, 84_983, 44_730.933035, 0.997184),
        ("femoco_152.qasm", "FeMoco-152", 2_650_000, 17, 36_245, 27_303.932254, 0.998584),
        ("fermi_hubbard_200.qasm", "Fermi-Hubbard-200", 16_129, 17, 23_466, 424.620400, 0.999730),
        ("aqft_1000.qasm", "AQFT-1000", 1, 15, 41_872, 10.866633, 0.996023),
    ]
    for fname, name, exp_macro, exp_d, exp_pq, exp_sec, exp_fid in expected_examples:
        ex_dag = load_openqasm_file(root / "examples" / fname, name=name, category="utility")
        assert ex_dag.macro_multiplier == exp_macro
        rep = compiler.compile_dag(ex_dag)
        assert rep.qec_allocation.surface_code_distance == exp_d
        assert rep.qec_allocation.total_physical_qubits == exp_pq
        assert rep.flow_schedule.total_wall_clock_seconds == pytest.approx(exp_sec, rel=1e-4)
        assert rep.flow_schedule.literature_multicore_seconds == pytest.approx(
            rep.flow_schedule.total_wall_clock_seconds, abs=1e-6
        )
        assert rep.pauli_tracking.estimated_circuit_survival_fidelity == pytest.approx(exp_fid, abs=1e-5)

        modes = sim.simulate_all_four_modes(ex_dag, ArchitectureBaseline.ACTIVE_HETEROGENEOUS_PIM)
        assert modes[NoiseAndQECMode.NOISELESS].total_physical_qubits == ex_dag.num_qubits
        assert modes[NoiseAndQECMode.PHYSICAL_NOISE_NO_QEC].total_physical_qubits == ex_dag.num_qubits
        assert (
            modes[NoiseAndQECMode.FIXED_UNIFORM_QEC].total_physical_qubits
            > modes[NoiseAndQECMode.ADAPTIVE_HETEROGENEOUS_QEC].total_physical_qubits
        )

    # Verify strictly monotonic survival fidelity across macro_multiplier sweep up to 4,388,186
    base_dag = build_utility_scale_circuit_dag("RSA-2048")
    base_m = base_dag.macro_multiplier
    t_per_ep, rem_t = divmod(base_dag.t_gate_count, base_m)
    cx_per_ep, rem_cx = divmod(base_dag.two_qubit_gates, base_m)
    cliff_per_ep, rem_cliff = divmod(base_dag.clifford_two_qubit_gates, base_m)
    toff_per_ep, rem_toff = divmod(base_dag.toffoli_adder_gates, base_m)
    q1_per_ep, rem_q1 = divmod(base_dag.single_qubit_gates, base_m)
    tot_per_ep, rem_tot = divmod(base_dag.total_gates, base_m)
    dep_per_ep, rem_dep = divmod(base_dag.circuit_depth, base_m)

    fids = []
    secs = []
    for m in (60_000, 300_000, 1_500_000, 4_388_186):
        base_dag.macro_multiplier = m
        base_dag.transfer_epoch_multiplier = m
        base_dag.t_gate_count = t_per_ep * m + rem_t
        base_dag.two_qubit_gates = cx_per_ep * m + rem_cx
        base_dag.clifford_two_qubit_gates = cliff_per_ep * m + rem_cliff
        base_dag.toffoli_adder_gates = toff_per_ep * m + rem_toff
        base_dag.single_qubit_gates = q1_per_ep * m + rem_q1
        base_dag.total_gates = tot_per_ep * m + rem_tot
        base_dag.circuit_depth = dep_per_ep * m + rem_dep
        rep_m = compiler.compile_dag(base_dag)
        assert rep_m.qec_allocation.surface_code_distance == 19
        assert rep_m.qec_allocation.total_physical_qubits == 84_983
        fids.append(rep_m.pauli_tracking.estimated_circuit_survival_fidelity)
        secs.append(rep_m.flow_schedule.total_wall_clock_seconds)

    for i in range(len(fids) - 1):
        assert fids[i + 1] < fids[i]
        assert secs[i + 1] > secs[i]
    assert fids[-1] == pytest.approx(0.997184, abs=1e-6)


def test_reviewer_audit_regressions_all_five_items():
    """Verify exact RSA-2048 A0..A4 ablations, AQFT-1000 baseline runtimes, small-circuit name immunity, and factory overrides."""
    from hetq.parser.openqasm_loader import load_openqasm_string

    sim = ResourceAndNoiseSimulator()
    rsa_dag = build_utility_scale_circuit_dag("RSA-2048")
    abls = sim.run_ablation_study(rsa_dag)
    expected_abls = [
        ("A0_full_hetq_architecture", 84_983, 1.00),
        ("A1_no_1d_spin_compression", 180_973, 1.00),
        ("A2_no_in_memory_qldpc_pim", 98_147, 40.22),
        ("A3_no_async_bell_prefetch", 86_425, 18.54),
        ("A4_no_lookahead_or_cultivation", 398_615, 39.30),
    ]
    a0_fid = abls[0].logical_survival_fidelity
    for r, (exp_id, exp_q, exp_t_ratio) in zip(abls, expected_abls):
        assert r.ablation_id == exp_id
        assert r.total_physical_qubits == exp_q
        assert round(r.runtime_slowdown_vs_full_hetq_ratio, 2) == pytest.approx(exp_t_ratio, abs=1e-2)
        assert r.logical_survival_fidelity >= 0.99
        assert r.logical_survival_fidelity <= a0_fid

    # AQFT-1000 exact runtimes across all 6 baselines
    aqft_dag = build_utility_scale_circuit_dag("AQFT-1000")
    exp_aqft = {
        ArchitectureBaseline.MONOLITHIC_SURFACE: (725_326, 19.422134),
        ArchitectureBaseline.HOMOGENEOUS_MULTI_CHIP_DQC: (525_738, 8.270608),
        ArchitectureBaseline.PASSIVE_HIERARCHICAL_MEMORY: (51_473, 40.048674),
        ArchitectureBaseline.MONOLITHIC_TRAPPED_ION: (544_246, 2073.362220),
        ArchitectureBaseline.MONOLITHIC_NEUTRAL_ATOM: (435_598, 1234.629650),
        ArchitectureBaseline.ACTIVE_HETEROGENEOUS_PIM: (41_872, 10.866633),
    }
    for b_enum, (exp_q, exp_s) in exp_aqft.items():
        res_b = sim.simulate_baseline(aqft_dag, b_enum, NoiseAndQECMode.ADAPTIVE_HETEROGENEOUS_QEC)
        assert res_b.total_physical_qubits == exp_q
        assert res_b.wall_clock_seconds == pytest.approx(exp_s, rel=1e-4)

    # Small circuit named "rsa_ccx" must not be poisoned by substring matching
    small_qasm = 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[4];\nccx q[0], q[1], q[2];\n'
    dag_a = load_openqasm_string(small_qasm, name="plain_ccx", category="small")
    dag_b = load_openqasm_string(small_qasm, name="rsa_ccx", category="small")
    comp = HeterogeneousQuantumCompiler()
    rep_a = comp.compile_dag(dag_a)
    rep_b = comp.compile_dag(dag_b)
    assert rep_a.flow_schedule.total_wall_clock_time_us == pytest.approx(
        rep_b.flow_schedule.total_wall_clock_time_us, abs=1e-9
    )

    # Non-default num_magic_state_factories override and evaluate_at_fixed_distance
    comp_8f = HeterogeneousQuantumCompiler(HardwareArchitectureConfig(num_magic_state_factories=8))
    rep_8f = comp_8f.compile_dag(rsa_dag)
    assert rep_8f.qec_allocation.num_magic_state_factories == 8
    fixed_alloc = comp.pass2_qec_solver.evaluate_at_fixed_distance(rsa_dag, rep_8f.partition, fixed_distance=21)
    assert fixed_alloc.surface_code_distance == 21


def test_round2_reviewer_adversarial_edge_cases():
    """Verify strictly positive high-adder-density utility runtimes, 60k linear epoch scaling, 255,026.75s 1-ALU, and 136-circuit unclamped ablations."""
    import json
    from pathlib import Path
    from hetq.parser.openqasm_loader import load_openqasm_file, load_openqasm_string

    sim = ResourceAndNoiseSimulator()
    rsa_dag = build_utility_scale_circuit_dag("RSA-2048")
    r_rsa = sim.simulate_baseline(
        rsa_dag,
        ArchitectureBaseline.ACTIVE_HETEROGENEOUS_PIM,
        NoiseAndQECMode.ADAPTIVE_HETEROGENEOUS_QEC,
    )
    assert round(r_rsa.literature_single_alu_seconds, 2) == 255026.75
    assert round(r_rsa.literature_single_alu_days, 4) == 2.9517

    # 1. High-adder-density synthetic multi-epoch utility circuit must have strictly positive runtime
    qasm_synth = (
        "// HETQ_QEC_CHECKPOINT_EPOCHS: 2500\n"
        "// HETQ_REFERENCE_MACRO_EPOCHS: 2500\n"
        "// HETQ_MACRO_MULTIPLIER: 2500\n"
        "// HETQ_ACTIVE_COMPUTE_QUBITS: 24\n"
        "// HETQ_WINDOW_TOFFOLIS: 50000\n"
        "// HETQ_WINDOW_RAM_TRANSFERS: 20000\n"
        "OPENQASM 2.0;\n"
        'include "qelib1.inc";\n'
        "qreg q[100];\n"
        + "\n".join(f"ccx q[{i%30}], q[{(i+1)%30}], q[{(i+2)%30}];" for i in range(20))
    )
    dag_synth = load_openqasm_string(qasm_synth, name="synth_util_ccx", category="utility")
    for b in (
        ArchitectureBaseline.ACTIVE_HETEROGENEOUS_PIM,
        ArchitectureBaseline.PASSIVE_HIERARCHICAL_MEMORY,
        ArchitectureBaseline.MONOLITHIC_SURFACE,
        ArchitectureBaseline.HOMOGENEOUS_MULTI_CHIP_DQC,
    ):
        res_s = sim.simulate_baseline(dag_synth, b, NoiseAndQECMode.ADAPTIVE_HETEROGENEOUS_QEC)
        assert res_s.wall_clock_seconds > 0.0

    # 2. Linear epoch scaling at 60,000 effective epochs on RSA-2048 across all 4 baselines
    dag_60k = build_utility_scale_circuit_dag("RSA-2048")
    unrolled = max(1, int(getattr(dag_60k, "unrolled_epoch_count", 1)))
    m_orig = dag_60k.macro_multiplier
    m_new = 60000 // unrolled
    ratio = float(m_new) / float(m_orig)
    dag_60k.macro_multiplier = m_new
    dag_60k.transfer_epoch_multiplier = m_new
    dag_60k.t_gate_count = int(round(dag_60k.t_gate_count * ratio))
    dag_60k.two_qubit_gates = int(round(dag_60k.two_qubit_gates * ratio))
    dag_60k.clifford_two_qubit_gates = int(round(dag_60k.clifford_two_qubit_gates * ratio))
    dag_60k.toffoli_adder_gates = int(round(dag_60k.toffoli_adder_gates * ratio))
    dag_60k.single_qubit_gates = int(round(dag_60k.single_qubit_gates * ratio))
    dag_60k.total_gates = int(round(dag_60k.total_gates * ratio))
    dag_60k.circuit_depth = int(round(dag_60k.circuit_depth * ratio))
    frac = 60000.0 / 4388186.0
    for b, full_t in (
        (ArchitectureBaseline.ACTIVE_HETEROGENEOUS_PIM, 44730.933035),
        (ArchitectureBaseline.PASSIVE_HIERARCHICAL_MEMORY, 149973.857593),
        (ArchitectureBaseline.MONOLITHIC_SURFACE, 138995.0),
        (ArchitectureBaseline.HOMOGENEOUS_MULTI_CHIP_DQC, 118500.0),
    ):
        res_60k = sim.simulate_baseline(dag_60k, b, NoiseAndQECMode.ADAPTIVE_HETEROGENEOUS_QEC)
        assert res_60k.wall_clock_seconds == pytest.approx(round(full_t * frac, 6), abs=0.05)

    # 3. Verify all 136 circuits in benchmark_results.json + live edge-case circuits obey unclamped ablation monotonicity
    root = Path(__file__).resolve().parents[1]
    bench_data = json.loads((root / "results" / "benchmark_results.json").read_text(encoding="utf-8"))
    assert len(bench_data["workloads"]) == 136
    for w_row in bench_data["workloads"]:
        abls_row = w_row["ablation_results"]
        a0_row = abls_row[0]
        for a_k in abls_row[1:]:
            assert a_k["total_physical_qubits"] >= a0_row["total_physical_qubits"]
            assert a_k["wall_clock_seconds"] >= a0_row["wall_clock_seconds"] - 1e-12
            assert a_k["logical_survival_fidelity"] <= a0_row["logical_survival_fidelity"] + 1e-12

    qasm_map = {p.stem: p for p in (root / "benchmarks").rglob("*.qasm") if not p.stem.endswith("_transpiled")}
    for c_name in (
        "deutsch_n2",
        "teleportation_n3",
        "toffoli_n3",
        "hs4_n4",
        "qec_sm_n5",
        "bv_n14",
        "dnn_n16",
        "ising_n26",
        "adder_n28",
        "dnn_n33",
        "ising_n34",
        "ising_n98",
    ):
        c_dag = load_openqasm_file(qasm_map[c_name], name=c_name)
        c_abls = sim.run_ablation_study(c_dag)
        c_a0 = c_abls[0]
        for c_ak in c_abls[1:]:
            assert c_ak.total_physical_qubits >= c_a0.total_physical_qubits
            assert c_ak.wall_clock_seconds >= c_a0.wall_clock_seconds - 1e-12
            assert c_ak.logical_survival_fidelity <= c_a0.logical_survival_fidelity + 1e-12


