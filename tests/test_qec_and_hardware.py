"""Unit tests for QEC codes and 8-tier hardware & interconnect models."""

from __future__ import annotations

import pytest

from hetq.config import HardwareArchitectureConfig, InterconnectTopology
from hetq.hardware.interconnects import (
    CryogenicCoaxialCouplerBus,
    IntraCrystalHyperfineBus,
    MicrowaveCavityBus,
    OnChipSuperconductingBus,
    OpticalTelecomSwitchBus,
)
from hetq.hardware.processor_models import (
    ApplicationSpecificAdderProcessor,
    BivariateBicycleMemoryBank,
    DeepSpinColdStorage,
    MagicStateFactory,
    NeutralAtomProcessor,
    RareEarthSpinCache,
    SuperconductingProcessor,
    TrappedIonProcessor,
)
from hetq.qec.error_correction_codes import (
    BivariateBicycleGrossCode,
    CultivatedMagicStateCode,
    PhaseRepetitionSpinCode,
    RepetitionCatCode,
    RotatedSurfaceCode,
    SteaneColorCode,
)


def test_bivariate_bicycle_gross_code_density():
    gross_raw = BivariateBicycleGrossCode.gross_144_12_12(
        include_pivot=False, reserve_pivot_logical=False
    )
    gross_piv = BivariateBicycleGrossCode.gross_144_12_12(
        include_pivot=False, reserve_pivot_logical=True
    )
    tour = BivariateBicycleGrossCode.tour_de_gross_288_12_18(include_pivot=False)
    surf_d15 = RotatedSurfaceCode.isotropic(15)

    assert gross_raw.n_data == 144
    assert gross_raw.k_logical == 12
    assert gross_raw.usable_logical_per_module == 12
    assert gross_piv.usable_logical_per_module == 11
    assert gross_raw.distance == 12
    # 120 logical qubits without pivot reservation uses 10 modules * 288 = 2880 physical qubits
    assert gross_raw.physical_qubits_for_logical(120) == 2880
    # 1230 logical qubits with 1 surgery pivot reserved per module uses ceil(1230/11)=112 modules = 32,256 physical qubits
    assert gross_piv.modules_required(1230) == 112
    assert gross_piv.physical_qubits_for_logical(1230) == 32_256
    # 120 logical qubits in Surface Code d=15 uses 120 * 449 = 53,880 physical qubits
    assert surf_d15.physical_qubits_for_logical(120) == 120 * 449
    assert surf_d15.physical_qubits_for_logical(120) / gross_raw.physical_qubits_for_logical(120) > 15.0
    assert tour.distance == 18


def test_phase_repetition_spin_code_contraction():
    spin_1d = PhaseRepetitionSpinCode(
        distance_z=19, distance_x=1, syndrome_ancilla_modes=0, noise_bias_t1_over_t2=55.0
    )
    spin_3x19 = PhaseRepetitionSpinCode(
        distance_z=19, distance_x=3, syndrome_ancilla_modes=2, noise_bias_t1_over_t2=55.0
    )
    surf_d19 = RotatedSurfaceCode.isotropic(19)

    assert spin_1d.data_modes_per_logical == 19
    assert spin_3x19.data_modes_per_logical == 57
    assert spin_3x19.total_spin_modes_per_logical == 59
    assert spin_3x19.physical_qubits_for_logical(1) == 59
    assert spin_3x19.physical_qubits_for_logical(145) == 8_555
    assert surf_d19.physical_qubits_for_logical(1) == 721
    assert surf_d19.physical_qubits_for_logical(145) == 104_545
    assert surf_d19.physical_qubits_for_logical(1) / spin_3x19.physical_qubits_for_logical(1) == pytest.approx(
        721.0 / 59.0
    )
    # Verify d_x=3 suppresses residual bit-flip errors quadratically relative to d_x=1
    assert spin_3x19.logical_error_per_cycle(0.001, hold_duration_us=10.0) < spin_1d.logical_error_per_cycle(
        0.001, hold_duration_us=10.0
    )


def test_cultivated_magic_state_factory_footprint():
    cfg = HardwareArchitectureConfig()
    fac_cult = MagicStateFactory.from_config(cfg)
    cfg_uncult = cfg.copy_with(use_cultivated_magic_states=False)
    fac_uncult = MagicStateFactory.from_config(cfg_uncult)

    assert fac_cult.physical_qubits() < fac_uncult.physical_qubits()
    assert fac_cult.logical_qubits_required() == 24
    assert fac_cult.physical_qubits() == 24 * 721
    assert fac_uncult.physical_qubits() / fac_cult.physical_qubits() == pytest.approx(300.0 / 24.0)

    cult_code = CultivatedMagicStateCode()
    assert cult_code.output_t_error == pytest.approx(2.0e-12)
    assert cult_code.discard_probability(0.001) == pytest.approx(0.75)
    assert cult_code.discard_probability(0.0005) < cult_code.discard_probability(0.001)
    assert cult_code.effective_cultivation_cycles(0.001) == pytest.approx(64.0)
    assert cult_code.effective_pipelined_cycles(0.00035) == pytest.approx(4.0)
    assert fac_cult.t_gates_per_second() == pytest.approx(1.0e6 / 1.1, rel=1e-3)

    # Verify sensitivity to cultivation_logical_qubits and raw_cultivation_cycles
    cult_small = CultivatedMagicStateCode(cultivation_logical_qubits=3, raw_cultivation_cycles=24)
    assert cult_small.effective_pipelined_cycles(0.001) > cult_code.effective_pipelined_cycles(0.001)


def test_zxxz_surface_code_noise_bias_and_willow_lambda_sensitivity():
    surf_iso = RotatedSurfaceCode(distance_x=19, distance_z=19, noise_bias_eta=1.0, willow_lambda=2.14)
    surf_biased = RotatedSurfaceCode(distance_x=19, distance_z=19, noise_bias_eta=12.5, willow_lambda=2.14)
    surf_high_lambda = RotatedSurfaceCode(distance_x=19, distance_z=19, noise_bias_eta=12.5, willow_lambda=2.80)
    assert surf_biased.logical_error_per_cycle(0.001) < surf_iso.logical_error_per_cycle(0.001)
    assert surf_high_lambda.logical_error_per_cycle(0.001) < surf_biased.logical_error_per_cycle(0.001)

    # Verify rectangular CSS surface code (use_zxxz_bias=False) scales with both distance_x and distance_z
    css_rect_small = RotatedSurfaceCode(distance_x=5, distance_z=19, use_zxxz_bias=False)
    css_rect_large = RotatedSurfaceCode(distance_x=11, distance_z=19, use_zxxz_bias=False)
    assert css_rect_large.logical_error_per_cycle(0.001) < css_rect_small.logical_error_per_cycle(0.001)

    # Verify calibrated (3, 19) rare-earth spin cache per-cycle logical error matches full-round Eq. (2) (3.920e-6 at 28 us cycle)
    spin_cal = PhaseRepetitionSpinCode(distance_z=19, distance_x=3)
    assert spin_cal.logical_error_per_cycle() == pytest.approx(3.920135e-6, rel=0.02)


def test_all_eight_hardware_processor_and_memory_tiers():
    cfg = HardwareArchitectureConfig()
    t1 = SuperconductingProcessor.from_config(cfg)
    t2 = ApplicationSpecificAdderProcessor.from_config(cfg)
    t3 = MagicStateFactory.from_config(cfg)
    t4 = RareEarthSpinCache.from_config(cfg)
    t5 = BivariateBicycleMemoryBank.from_config(cfg)
    t6 = DeepSpinColdStorage.from_config(cfg)
    t7 = TrappedIonProcessor.from_config(cfg)
    t8 = NeutralAtomProcessor.from_config(cfg)

    assert t1.physical_qubits_for_active_qubits(12) == 8_652
    assert t2.physical_qubits() == 8_652
    assert t3.physical_qubits() == 17_304
    assert t4.physical_modes_for_cached_variables(145) == 8_555
    assert t4.t1_seconds == pytest.approx(0.054)
    assert t4.t2_seconds == pytest.approx(0.0010)
    assert t5.physical_qubits_for_stored_variables(1230) == 32_256
    assert t6.storage_fidelity_after_hours(1.0) > 0.9999
    assert t6.physical_qubits_for_logical(10) > 0
    assert t7.physical_qubits_for_logical(50) > 0
    assert t8.physical_qubits_for_logical(50) > 0


def test_all_five_interconnect_buses():
    cfg = HardwareArchitectureConfig()
    b1 = OnChipSuperconductingBus(code_distance=cfg.cpu_code_distance)
    b2 = MicrowaveCavityBus.from_config(cfg)
    b3 = CryogenicCoaxialCouplerBus.from_config(cfg)
    b4 = OpticalTelecomSwitchBus.from_config(cfg)
    b5 = IntraCrystalHyperfineBus.from_config(cfg)

    assert b1.transfer_latency_us(prefetched_bell_pair=True) == pytest.approx(0.25)
    assert b2.modes_transferred_per_logical() == 3 * cfg.cpu_code_distance
    assert "6p42GHz" in b2.bus_name
    assert b3.critical_path_transfer_latency_us(cache_hit_prefetched_bell=True) == pytest.approx(2.0)
    assert b3.synchronous_surgery_latency_us() > 1000.0
    assert b4.logical_bell_pair_latency_us(15, lookahead_prefetched=True) < b4.logical_bell_pair_latency_us(
        15, lookahead_prefetched=False
    )
    assert b5.transfer_time_ms > 0

    for topo in InterconnectTopology:
        opt = OpticalTelecomSwitchBus(topology=topo)
        assert opt.average_routing_hops() >= 1.0


def test_above_threshold_qec_does_not_decrease_with_distance():
    """Verify physical correctness: when p_phys > p_th, increasing code distance d does NOT decrease logical error."""
    surf_d5 = RotatedSurfaceCode.isotropic(5)
    surf_d15 = RotatedSurfaceCode.isotropic(15)
    # Below threshold (p = 0.001 < 0.01): d=15 has strictly lower logical error than d=5
    assert surf_d15.logical_error_per_cycle(0.001) < surf_d5.logical_error_per_cycle(0.001)
    # Above threshold (p = 0.02 > 0.01): d=15 must have >= logical error than d=5
    assert surf_d15.logical_error_per_cycle(0.02) >= surf_d5.logical_error_per_cycle(0.02)

    gross = BivariateBicycleGrossCode.gross_144_12_12()
    tour = BivariateBicycleGrossCode.tour_de_gross_288_12_18()
    assert tour.logical_error_per_cycle(0.001) < gross.logical_error_per_cycle(0.001)
    assert tour.logical_error_per_cycle(0.02) >= gross.logical_error_per_cycle(0.02)

    spin_d5 = PhaseRepetitionSpinCode(distance_z=5, noise_bias_t1_over_t2=55.0)
    spin_d15 = PhaseRepetitionSpinCode(distance_z=15, noise_bias_t1_over_t2=55.0)
    assert spin_d15.logical_error_per_cycle(0.20) >= spin_d5.logical_error_per_cycle(0.20)
    assert spin_d15.total_spin_modes_per_logical == 47

    steane_d3 = SteaneColorCode(distance=3)
    steane_d7 = SteaneColorCode(distance=7)
    assert steane_d7.logical_error_per_cycle(0.02) >= steane_d3.logical_error_per_cycle(0.02)

    cat_d5 = RepetitionCatCode(distance_z=5)
    cat_d15 = RepetitionCatCode(distance_z=15)
    assert cat_d15.logical_error_per_cycle(0.10) >= cat_d5.logical_error_per_cycle(0.10)
