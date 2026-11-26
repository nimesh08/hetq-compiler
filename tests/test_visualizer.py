"""Tests for interactive HTML quantum state and DAG schedule visualizer."""

from __future__ import annotations

from pathlib import Path

from hetq.compiler.pipeline import HetQCompiler
from hetq.config import HardwareArchitectureConfig, HardwareTier, HetQCompilerConfig
from hetq.memory.compressed_spin_cache import CompressedSpinCache
from hetq.simulator.resource_and_noise_simulator import ResourceAndNoiseSimulator
from hetq.visualizer.state_and_dag_visualizer import (
    QuantumStateAndDAGVisualizer,
    generate_interactive_visualizer_html,
)


def test_generate_interactive_visualizer_html(tmp_path: Path):
    out_file = tmp_path / "quantum_state_visualizer.html"
    generated = generate_interactive_visualizer_html(output_path=out_file)

    assert generated.exists()
    content = generated.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in content
    assert "RSA-2048" in content
    assert "Gross [[144, 12, 12]]" in content
    assert "84,983" in content or "84983" in content
    # Visualizer species and bus lane checks
    assert "151Eu3+:Y2SiO5 (ZEFOZ)" in content
    assert "59 Spin Modes = (3,19) modes/LQ" in content
    assert "T1=54ms, T2=1000.0us" in content
    expected_lanes = {
        "Superconducting_CPU",
        "Adder_ASIC_Core",
        "Bus1_OnChipPlanarSuperconducting",
        "Bus2_6p42GHzMicrowaveCavityResonator",
        "Bus3_CryogenicCoaxialCrossCodeBus",
        "Gross_qLDPC_RAM_PIM",
    }
    for lane in expected_lanes:
        assert lane in content

    import json
    import re

    m = re.search(r"const DATASETS = (\{.*?\});\n", content)
    assert m is not None
    datasets = json.loads(m.group(1))
    assert len(datasets) >= 12
    rsa_lanes = {ev["bus_or_tier"] for ev in datasets["RSA-2048"]["gantt_events"]}
    assert expected_lanes.issubset(rsa_lanes)
    for circuit_name, payload in datasets.items():
        lanes_in_circuit = {ev["bus_or_tier"] for ev in payload["gantt_events"]}
        assert len(lanes_in_circuit) >= 1 and lanes_in_circuit.issubset(expected_lanes)
        assert all("Standby" not in ev["operation_label"] for ev in payload["gantt_events"])


def test_visualizer_all_six_gantt_lanes_and_noisy_qubit_fidelities():
    compiler = HetQCompiler()
    rsa_rep = compiler.compile_utility_workload("RSA-2048")

    gantt_lanes = {ev.bus_or_tier for ev in rsa_rep.flow_schedule.bus_gantt_events}
    expected_lanes = {
        "Superconducting_CPU",
        "Adder_ASIC_Core",
        "Bus1_OnChipPlanarSuperconducting",
        "Bus2_6p42GHzMicrowaveCavityResonator",
        "Bus3_CryogenicCoaxialCrossCodeBus",
        "Gross_qLDPC_RAM_PIM",
    }
    assert expected_lanes.issubset(gantt_lanes)

    vis = QuantumStateAndDAGVisualizer()
    serialized = vis._serialize_report_for_ui(rsa_rep)
    mode_qubits = serialized["qubit_states"]
    assert len(mode_qubits) > 0
    assert all(q["survival_fidelity"] < 1.0 for q in mode_qubits)


def test_config_aliases_and_pauli_frame_tier_code_map():
    cfg = HetQCompilerConfig(
        cpu_code_distance=19,
        spin_cache_t1_seconds=0.054,
        spin_cache_t2_seconds=0.0009818,
        qldpc_code_block=(144, 12, 12),
        lookahead_depth=128,
        physical_gate_error_cpu=5e-4,
    )
    assert cfg.bell_prefetch_lookahead_depth == 128
    assert cfg.cpu_two_qubit_error == 5e-4
    assert HardwareTier.SUPERCONDUCTING_COMPUTE == HardwareTier.SUPERCONDUCTING_CPU
    assert HardwareTier.MODULAR_ADDER_ASIC == HardwareTier.ADDER_ASIC
    assert HardwareTier.COMPRESSED_SPIN_CACHE == HardwareTier.COMPRESSED_SPIN_L1_CACHE
    assert HardwareTier.COLD_OPTICAL_SPIN_BANK == HardwareTier.DEEP_SPIN_COLD_STORAGE

    cache = CompressedSpinCache(HardwareArchitectureConfig())
    assert cache.compute_optimal_x_distance(max_hold_ms=0.005, override_surface_distance=19, num_hold_epochs_per_variable=1) == 3
    assert cache.compute_optimal_x_distance(max_hold_ms=10.0, override_surface_distance=19) == 3
    assert cache.compute_optimal_x_distance(max_hold_ms=100000.0, override_surface_distance=7) == 7

    sim = ResourceAndNoiseSimulator()
    sweeps = sim.generate_parameter_sweeps()
    pt_8core = next(p for p in sweeps["multicore_speedup_sweep"] if p["num_cpu_cores"] == 8)
    assert abs(pt_8core["active_hetq_pim_days"] - 0.5177) < 0.02
    pt_r100 = next(p for p in sweeps["memory_clock_ratio_sweep"] if p["t_ram_over_t_cpu"] == 100)
    assert abs(pt_r100["async_prefetch_rsa2048_days"] - 0.5533) < 0.04
    assert abs(pt_r100["synchronous_rsa2048_days"] - 10.5231) < 0.25


