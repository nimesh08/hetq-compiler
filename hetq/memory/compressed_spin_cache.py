"""
`CompressedSpinCache`: Anisotropic Rectangular Lattice Contraction (`d x d -> d_X x d_Z`) for
Bias-Dominated Rare-Earth-Ion Spin L1 Cache (`171Yb3+:YVO4` at 15 mK coupled to a 675 MHz
hyperfine clock cavity / 6.42 GHz microwave resonator).

Mathematical & Physical Basis:
In passive hierarchical architectures (e.g., Passive Hierarchical qLDPC, arXiv:2604.06319v1),
storing a distance-`d` Rotated Surface Code logical variable in Short-Term Quantum
Memory (`STQM`) maps the full 2D `d x d` surface patch (`d^2 = 361` data qubits and
`2*d^2 - 1 = 721` total physical modes at `d = 19`) into the memory tier, consuming
`145 * 721 = 104,545` physical modes for the 145 active lookup-window variables in RSA-2048.

Near the 675 MHz hyperfine zero-first-order-Zeeman (ZEFOZ) clock transition of `171Yb3+:YVO4`
at 15 mK (Kindem et al., Nature 580, 201-204 (2020); whilst hyperfine ZEFOZ `151Eu3+:Y2SiO5`
with T1 = 23 days, T2 = 10 hours is reserved for the L3 Deep Spin SSD):
    T1 = 54 ms (0.054 s),   T2 = 1.0 ms (0.0010 s),   eta_spin = T1 / T2 = 54.0.
Under active syndrome extraction at cycle interval `tau_synd = 28.0 us` (28 sequential 1.0 us
frequency-comb cavity QND measurement steps across 2 shared cavity ancilla modes), the
per-cycle dephasing probability is `p_Z = tau_synd / (2 * T2) = 1.40e-2` and the per-cycle
bit-flip probability is `p_X = tau_synd / (2 * T1) = 2.593e-4` (`eta_spin = 54.0`). Because an
unprotected `d_X = 1` strip suffers linear bit-flip accumulation `d_Z * T_hold / (2 * T1)`,
`CompressedSpinCache` selects a thin rectangular `(d_X = 3, d_Z = 19)` strip that suppresses
both bit-flips and phase-flips while retaining full phase distance `d_Z = 19`.

Each `(d_X = 3, d_Z = 19)` logical variable requires `d_X * d_Z = 57` data spin modes plus
`2` shared cavity syndrome ancilla modes = `59` physical spin modes (`12.22x` total-mode
compression vs `721` modes in a 2D surface patch). Across 145 cached variables at `d = 19`,
storing `59` physical spin modes per variable (`8,555` modes) vs `721` uncompressed 2D
surface-code modes (`104,545` modes) saves `95,990` physical modes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List

from hetq.config import HardwareArchitectureConfig
from hetq.qec.error_correction_codes import PhaseRepetitionSpinCode, RotatedSurfaceCode


@dataclass
class SpinCacheContractionResult:
    """Resource and fidelity metrics for 1D anisotropic spin-cache compression."""

    num_cached_variables: int
    surface_distance: int
    compressed_distance_x: int
    compressed_distance_z: int
    uncompressed_physical_qubits: int
    compressed_physical_modes: int
    physical_qubits_saved: int
    total_mode_compression_ratio: float
    data_mode_compression_ratio: float
    store_latency_us: float
    load_latency_us: float
    cumulative_cache_logical_error: float
    compressed_total_modes_with_ancillas: int = 0
    total_mode_with_ancillas_compression_ratio: float = 1.0

    @property
    def selected_distance_x(self) -> int:
        return self.compressed_distance_x


class CompressedSpinCache:
    """
    Manages anisotropic contraction (`d x d -> d_x x d_z`) and expansion (`d_x x d_z -> d x d`)
    between the Superconducting Surface-Code CPU and the Rare-Earth-Ion Spin L1 Cache
    (`171Yb3+:YVO4` at 15 mK, T1 = 54 ms, T2 = 1.0 ms, eta = 54.0).
    """

    def __init__(self, config: HardwareArchitectureConfig) -> None:
        self.config = config
        self.surface_distance = config.cpu_code_distance
        self.enable_compression = config.enable_1d_spin_cache_compression
        self.t1_seconds = config.spin_cache_t1_seconds
        self.t2_seconds = config.spin_cache_t2_seconds
        self.t2_dd_seconds = getattr(config, "spin_cache_t2_dd_seconds", 0.045)
        self.syndrome_cycle_seconds = getattr(config, "spin_cache_syndrome_cycle_seconds", 28.0e-6)
        self.noise_bias = config.spin_cache_noise_bias
        self.cavity_transfer_us = config.spin_cache_transfer_time_us
        self.cpu_cycle_time_us = getattr(config, "cpu_cycle_time_us", 1.1)
        self.target_error_budget = getattr(config, "spin_cache_target_error_budget", 2.0e-3)

    def compute_optimal_x_distance(
        self,
        max_hold_ms: float | None = None,
        override_surface_distance: int | None = None,
        avg_hold_duration_us: float | None = None,
        num_cache_transfers: int = 1,
        target_error_budget: float | None = None,
        num_hold_epochs_per_variable: int = 1,
        ignore_enable_flag: bool = False,
    ) -> int:
        """
        Determine the minimum odd X-distance `d_X in {1, 3, 5, 7, ..., d_Z}` needed in the
        spin L1 cache so that the cumulative logical error across `num_cache_transfers` holds
        of duration `avg_hold_duration_us` (in microseconds) stays within `target_error_budget`
        (default 0.2% = 2.0e-3).
        """
        d_target = override_surface_distance if override_surface_distance is not None else self.surface_distance
        if not self.enable_compression and not ignore_enable_flag:
            return d_target

        if avg_hold_duration_us is not None:
            hold_seconds = max(0.0, float(avg_hold_duration_us) * 1.0e-6)
        elif max_hold_ms is not None:
            hold_seconds = max(0.0, float(max_hold_ms) * 1.0e-3)
        else:
            hold_seconds = 25.0e-6

        budget = float(target_error_budget) if target_error_budget is not None else float(self.target_error_budget)
        transfers = max(1, int(num_cache_transfers)) * max(1, int(num_hold_epochs_per_variable))

        for candidate_dx in range(3, max(3, d_target) + 1, 2):
            spin_code = PhaseRepetitionSpinCode(
                distance_z=d_target,
                distance_x=candidate_dx,
                noise_bias_t1_over_t2=self.noise_bias,
                t1_seconds=self.t1_seconds,
                t2_seconds=self.t2_seconds,
                t2_dd_seconds=self.t2_dd_seconds,
                syndrome_cycle_seconds=self.syndrome_cycle_seconds,
            )
            per_hold_err = spin_code.logical_error_for_hold_duration(hold_seconds)
            if per_hold_err * transfers < 1.0e-4:
                cumulative_err = per_hold_err * transfers
            else:
                cumulative_err = 1.0 - ((1.0 - min(0.5, per_hold_err)) ** transfers)
            if cumulative_err <= budget:
                return candidate_dx
        return max(3, d_target)

    def evaluate_cache_compression(
        self,
        num_cached_variables: int,
        average_hold_duration_us: float = 25.0,
        num_cache_transfers: int = 1,
        override_surface_distance: int | None = None,
        num_hold_epochs_per_variable: int | None = None,
    ) -> SpinCacheContractionResult:
        """
        Evaluate physical qubit footprint, saved qubits, transfer latency, and logical error
        for `num_cached_variables` stored in the L1 Spin Cache.
        """
        d = override_surface_distance or self.surface_distance
        surf = RotatedSurfaceCode.isotropic(d)
        uncompressed_qubits = surf.physical_qubits_for_logical(num_cached_variables)

        if num_cached_variables <= 0:
            return SpinCacheContractionResult(
                num_cached_variables=0,
                surface_distance=d,
                compressed_distance_x=3 if self.enable_compression else d,
                compressed_distance_z=d,
                uncompressed_physical_qubits=0,
                compressed_physical_modes=0,
                physical_qubits_saved=0,
                total_mode_compression_ratio=1.0,
                data_mode_compression_ratio=1.0,
                store_latency_us=0.0,
                load_latency_us=0.0,
                cumulative_cache_logical_error=0.0,
                compressed_total_modes_with_ancillas=0,
                total_mode_with_ancillas_compression_ratio=1.0,
            )

        # Derive per-variable hold epochs from actual cross-tier L1-to-CPU transfers (A-M1)
        if num_hold_epochs_per_variable is not None:
            epochs_per_var = max(1, int(num_hold_epochs_per_variable))
        elif num_cache_transfers > 0:
            epochs_per_var = min(
                8,
                max(
                    1,
                    int(math.ceil(float(num_cache_transfers) / float(max(1, num_cached_variables)))),
                ),
            )
        else:
            epochs_per_var = 1
        total_cache_holds = epochs_per_var
        raw_dx = self.compute_optimal_x_distance(
            avg_hold_duration_us=average_hold_duration_us,
            num_cache_transfers=1,
            override_surface_distance=d,
            num_hold_epochs_per_variable=epochs_per_var,
            ignore_enable_flag=True,
        )
        d_x = max(3, raw_dx) if self.enable_compression else d
        p_cpu = getattr(self.config, "cpu_two_qubit_error", 3.5e-4)
        if self.enable_compression:
            spin_code = PhaseRepetitionSpinCode(
                distance_z=d,
                distance_x=d_x,
                noise_bias_t1_over_t2=self.noise_bias,
                t1_seconds=self.t1_seconds,
                t2_seconds=self.t2_seconds,
                t2_dd_seconds=self.t2_dd_seconds,
                syndrome_cycle_seconds=self.syndrome_cycle_seconds,
            )
            compressed_modes = spin_code.physical_qubits_for_logical(num_cached_variables)
            total_modes_with_anc = num_cached_variables * spin_code.total_spin_modes_per_logical
            total_with_anc_ratio = spin_code.total_mode_compression_ratio_vs_2d_surface()
            hold_err = spin_code.logical_error_for_hold_duration(average_hold_duration_us * 1.0e-6)
            data_ratio = spin_code.data_mode_compression_ratio_vs_2d_surface()
            cavity_us = self.cavity_transfer_us if d_x == 1 else self.cavity_transfer_us * 1.2
            store_lat = round(cavity_us + 3.0 * self.cpu_cycle_time_us, 4)
            load_lat = round(cavity_us + 3.0 * self.cpu_cycle_time_us, 4)
            deform_cycles = max(1.0, (cavity_us + 3.0 * self.cpu_cycle_time_us) / max(1e-9, self.cpu_cycle_time_us))
            deform_err_per_tx = (
                surf.logical_error_per_cycle(p_cpu) * deform_cycles * float(d_x)
                + 1.0e-5 * spin_code.logical_error_for_hold_duration(cavity_us * 1.0e-6)
            )
        else:
            ref_spin_code = PhaseRepetitionSpinCode(
                distance_z=d,
                distance_x=max(3, raw_dx),
                noise_bias_t1_over_t2=self.noise_bias,
                t1_seconds=self.t1_seconds,
                t2_seconds=self.t2_seconds,
                t2_dd_seconds=self.t2_dd_seconds,
                syndrome_cycle_seconds=self.syndrome_cycle_seconds,
            )
            compressed_modes = uncompressed_qubits
            total_modes_with_anc = uncompressed_qubits
            total_with_anc_ratio = 1.0
            mux_overhead = 1.15
            hold_err = ref_spin_code.logical_error_for_hold_duration(average_hold_duration_us * 1.0e-6) * mux_overhead
            data_ratio = 1.0
            cavity_us = self.cavity_transfer_us * 3.5
            store_lat = round(cavity_us, 4)
            load_lat = round(cavity_us, 4)
            deform_cycles = max(1.0, cavity_us / max(1e-9, self.cpu_cycle_time_us))
            deform_err_per_tx = (
                surf.logical_error_per_cycle(p_cpu) * deform_cycles * float(max(3, raw_dx))
                + 1.0e-5 * ref_spin_code.logical_error_for_hold_duration(cavity_us * 1.0e-6)
            ) * mux_overhead

        saved = max(0, uncompressed_qubits - compressed_modes)
        total_ratio = uncompressed_qubits / float(max(1, compressed_modes))
        transfers = max(1, int(epochs_per_var))
        total_cache_err = (
            float(max(1, int(num_cached_variables))) * float(transfers) * hold_err
            + float(max(1, int(num_cache_transfers))) * deform_err_per_tx
        )
        if total_cache_err < 1.0e-4:
            total_err = min(1.0, total_cache_err)
        else:
            total_err = min(1.0, 1.0 - math.exp(-total_cache_err))

        return SpinCacheContractionResult(
            num_cached_variables=num_cached_variables,
            surface_distance=d,
            compressed_distance_x=d_x,
            compressed_distance_z=d,
            uncompressed_physical_qubits=uncompressed_qubits,
            compressed_physical_modes=compressed_modes,
            physical_qubits_saved=saved,
            total_mode_compression_ratio=total_ratio,
            data_mode_compression_ratio=data_ratio,
            store_latency_us=store_lat,
            load_latency_us=load_lat,
            cumulative_cache_logical_error=total_err,
            compressed_total_modes_with_ancillas=total_modes_with_anc,
            total_mode_with_ancillas_compression_ratio=total_with_anc_ratio,
        )

    def generate_pauli_frame_contraction_map(self, distance: int | None = None) -> List[Dict[str, int]]:
        """
        Return the geometric `(row, col) -> strip_index` projection map used by the
        interactive visualizer to illustrate `d x d -> 1 x d` lattice contraction.
        """
        d = distance or self.surface_distance
        mapping: List[Dict[str, int]] = []
        for row in range(d):
            for col in range(d):
                mapping.append(
                    {
                        "row": row,
                        "col": col,
                        "target_strip_index": col,
                        "measured_in_x_basis": 0 if row == 0 else 1,
                    }
                )
        return mapping
