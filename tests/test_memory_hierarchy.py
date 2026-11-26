"""Unit tests for the 3-Tier Quantum Memory Hierarchy (CompressedSpinCache, InMemoryQLDPCExecutor, AsyncCrossCodeBellPrefetcher)."""

from __future__ import annotations

import pytest

from hetq.config import HardwareArchitectureConfig
from hetq.memory.async_bell_prefetcher import AsyncCrossCodeBellPrefetcher
from hetq.memory.compressed_spin_cache import CompressedSpinCache
from hetq.memory.in_memory_qldpc_compute import InMemoryQLDPCExecutor


def test_compressed_spin_cache_rsa2048_95990_qubit_saving():
    cfg = HardwareArchitectureConfig(cpu_code_distance=19, enable_1d_spin_cache_compression=True)
    cache = CompressedSpinCache(cfg)

    # RSA-2048 has 145 active lookup-window variables in L1 Spin Cache at d_Z=19, d_X=3 (59 modes/LQ)
    res = cache.evaluate_cache_compression(
        num_cached_variables=145,
        average_hold_duration_us=35.0,
        override_surface_distance=19,
        num_hold_epochs_per_variable=32,
    )
    assert res.uncompressed_physical_qubits == 104_545
    assert res.compressed_physical_modes == 8_555
    assert res.physical_qubits_saved == 95_990
    assert res.selected_distance_x == 3
    assert res.total_mode_compression_ratio == pytest.approx(104_545 / 8_555)


def test_compressed_spin_cache_disabled_ablation():
    cfg = HardwareArchitectureConfig(cpu_code_distance=19, enable_1d_spin_cache_compression=False)
    cache = CompressedSpinCache(cfg)
    res = cache.evaluate_cache_compression(num_cached_variables=145, override_surface_distance=19)

    assert res.physical_qubits_saved == 0
    assert res.compressed_physical_modes == 104_545


def test_in_memory_qldpc_executor_shift_automorphism_ranks_and_bus_reduction():
    cfg = HardwareArchitectureConfig(enable_in_memory_qldpc_compute=True, num_cpu_cores=8)
    executor = InMemoryQLDPCExecutor(cfg)

    shifts = executor.enumerate_gross_shift_automorphisms()
    assert len(shifts) == 72

    rank_check = executor.verify_shift_automorphism_ranks()
    assert rank_check["all_shifts_commute_with_hx_hz"] is True
    assert rank_check["hx_f2_rank"] == 66
    assert rank_check["hz_f2_rank"] == 66
    assert rank_check["css_orthogonality_satisfied"] is True
    assert rank_check["k_logical_verified"] == 12
    assert rank_check["usable_logical_with_pivot"] == 11
    assert rank_check["reserved_pivot_logical_ancillas"] == 1
    assert rank_check["shift_action_rank_spectrum"] == [0, 4, 8, 12]
    assert rank_check["single_cnot_by_pure_shift_possible"] is False
    assert rank_check["pure_shift_syndrome_cycles"] == 2
    assert rank_check["pivot_assisted_cnot_syndrome_cycles"] == 12
    assert rank_check["external_surgery_roundtrip_cycles"] == 38
    assert rank_check["independent_logical_x_shifts"] == 12
    assert rank_check["independent_logical_z_shifts"] == 12

    sched = executor.evaluate_pim_offload(
        num_ram_qubits=1200,
        clifford_two_qubit_gates=10_000,
        non_clifford_t_gates=1_500,
        num_cpu_cores=8,
    )
    assert sched.bus_traffic_reduction_fraction == pytest.approx(0.846, abs=0.01)
    assert sched.effective_cpu_core_speedup > 5.0

    # Verify explicit partitioned_in_memory_gates=0 is honored (not treated as falsy)
    zero_sched = executor.evaluate_pim_offload(
        num_ram_qubits=1200,
        clifford_two_qubit_gates=10_000,
        non_clifford_t_gates=1_500,
        num_cpu_cores=8,
        partitioned_in_memory_gates=0,
    )
    assert zero_sched.offloaded_clifford_gates == 0
    assert zero_sched.pim_batches == 0
    assert zero_sched.bus_traffic_reduction_fraction == 0.0

    # When disabled (Passive Hierarchical qLDPC passive memory), bus saturates near ~1.8x at 8 cores
    cfg_passive = cfg.copy_with(enable_in_memory_qldpc_compute=False)
    passive_sched = InMemoryQLDPCExecutor(cfg_passive).evaluate_pim_offload(
        num_ram_qubits=1200,
        clifford_two_qubit_gates=10_000,
        non_clifford_t_gates=1_500,
        num_cpu_cores=8,
    )
    assert passive_sched.bus_traffic_reduction_fraction == 0.0
    assert passive_sched.effective_cpu_core_speedup < 2.2

    # Verify physical bus-bandwidth saturation depends on ram_cycle_time_us and bus latencies
    cfg_slow_ram = cfg.copy_with(ram_cycle_time_us=500.0)
    slow_sched = InMemoryQLDPCExecutor(cfg_slow_ram).evaluate_pim_offload(
        num_ram_qubits=1200,
        clifford_two_qubit_gates=10_000,
        non_clifford_t_gates=1_500,
        num_cpu_cores=8,
    )
    assert slow_sched.effective_cpu_core_speedup < sched.effective_cpu_core_speedup


def test_async_cross_code_bell_prefetcher():
    cfg = HardwareArchitectureConfig(enable_async_bell_prefetch=True, cpu_cycle_time_us=1.1, ram_cycle_time_us=100.0)
    prefetcher = AsyncCrossCodeBellPrefetcher(cfg)

    assert prefetcher.single_transfer_async_hit_us() == pytest.approx(2.2)
    assert prefetcher.single_transfer_synchronous_us() >= 3000.0
    assert prefetcher.shadow_adapter_physical_qubits() == 9_564

    # Zero transfers must report 0.0 hit rate (never 1.0)
    zero_xfer = prefetcher.evaluate_prefetch_schedule(num_cross_code_transfers=0)
    assert zero_xfer.prefetch_hit_rate == 0.0
    assert zero_xfer.bell_supply_floor_us == 0.0

    sched = prefetcher.evaluate_prefetch_schedule(
        num_cross_code_transfers=500,
        compute_window_between_transfers_us=1500.0,
    )
    assert sched.prefetch_hit_rate > 0.90
    assert sched.transfer_speedup_factor > 10.0
    tau_bell = 19.0 * (100.0 + cfg.bus3_cryo_coax_dma_latency_us + cfg.bus5_cross_code_adapter_latency_us)
    expected_floor = max(0.0, float(500 - 12)) * (tau_bell / 12.0)
    assert sched.bell_supply_floor_us == pytest.approx(expected_floor)

    # Verify single-counting when disabled: total_synchronous_stall_time_us == N * sync_single_us and bell_supply_floor_us == 0.0
    cfg_sync = cfg.copy_with(enable_async_bell_prefetch=False)
    sync_prefetcher = AsyncCrossCodeBellPrefetcher(cfg_sync)
    sync_sched = sync_prefetcher.evaluate_prefetch_schedule(num_cross_code_transfers=500)
    assert sync_sched.bell_supply_floor_us == 0.0
    assert sync_sched.total_synchronous_stall_time_us == pytest.approx(
        500.0 * sync_prefetcher.single_transfer_synchronous_us()
    )

    # Token-bucket saturation regime: slow RAM cycle (2000 us) and short compute window (50 us)
    cfg_sat = cfg.copy_with(ram_cycle_time_us=2000.0, async_bell_buffer_slots=12)
    sat_prefetcher = AsyncCrossCodeBellPrefetcher(cfg_sat)
    sat_sched = sat_prefetcher.evaluate_prefetch_schedule(
        num_cross_code_transfers=500,
        compute_window_between_transfers_us=50.0,
    )
    assert sat_sched.prefetch_hit_rate < 0.25
    assert sat_sched.cache_misses > sat_sched.cache_hits
