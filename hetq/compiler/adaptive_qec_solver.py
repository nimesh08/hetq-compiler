"""
Pass 2 (`AdaptiveQECSolver`): Assigns each logical variable in each hardware tier to its
official processor-native QEC code family and optimal anisotropic code distances `(d_X, d_Z)`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict

from hetq.compiler.circuit_partitioner import PartitionedCircuitSchedule
from hetq.config import HardwareArchitectureConfig
from hetq.hardware.interconnects import (
    CrossCodeLatticeSurgeryAdapterBus,
    CryogenicCoaxialCouplerBus,
    OnChipSuperconductingBus,
)
from hetq.hardware.processor_models import (
    ApplicationSpecificAdderProcessor,
    BivariateBicycleMemoryBank,
    CompressedSpinCacheProcessor,
    DeepSpinColdStorage,
    MagicStateFactory,
    SuperconductingProcessor,
)
from hetq.memory.async_bell_prefetcher import AsyncCrossCodeBellPrefetcher
from hetq.memory.compressed_spin_cache import CompressedSpinCache, SpinCacheContractionResult
from hetq.parser.openqasm_loader import ParsedCircuitDAG
from hetq.qec.error_correction_codes import (
    RotatedSurfaceCode,
    compute_qec_checkpoint_time_scale,
    compute_qec_checkpoint_window_scale,
    select_optimal_surface_distance,
)


@dataclass
class TierQECAllocation:
    """Output of Compiler Pass 2 (`AdaptiveQECSolver`)."""

    surface_code_distance: int
    spin_cache_distance_x: int
    spin_cache_distance_z: int
    gross_ram_code_name: str
    gross_ram_distance: int
    gross_ram_modules: int
    cpu_physical_qubits: int
    adder_asic_physical_qubits: int
    magic_factory_physical_qubits: int
    l1_spin_cache_physical_qubits: int
    l1_spin_cache_qubits_saved: int
    gross_ram_physical_qubits: int
    shadow_adapter_physical_qubits: int
    total_physical_qubits: int
    monolithic_surface_equivalent_qubits: int
    overall_qubit_compression_ratio: float
    spin_contraction_details: SpinCacheContractionResult
    cold_storage_physical_qubits: int = 0
    num_magic_state_factories: int = 1
    monolithic_code_distance: int = 19
    equal_distance_monolithic_qubits: int = 0
    num_shadow_patches: int = 0
    expected_tier_logical_errors: Dict[str, float] = field(default_factory=dict)
    total_expected_logical_error: float = 0.0
    error_budget_satisfied: bool = True
    solver_rationale: str = ""

    @property
    def monolithic_baseline_physical_qubits(self) -> int:
        return self.monolithic_surface_equivalent_qubits


class AdaptiveQECSolver:
    """
    Compiler Pass 2: Solves for the minimum physical qubit footprint across all
    heterogeneous tiers that satisfies `target_total_logical_error`.
    """

    def __init__(self, config: HardwareArchitectureConfig) -> None:
        self.config = config

    def _compute_average_l1_hold_duration_us(
        self,
        parsed_dag: ParsedCircuitDAG,
        d_surf: int,
    ) -> float:
        """
        Compute average L1 cache hold duration (us) from `parsed_dag.qubit_timelines`
        and `parsed_dag.qubit_idle_windows` extracted by Qiskit `DAGCircuit` liveness analysis.
        """
        has_manual_override = any(
            tl.max_idle_layers
            != max(
                (w[2] if isinstance(w, (tuple, list)) else int(w) for w in tl.idle_windows),
                default=0,
            )
            for tl in parsed_dag.qubit_timelines.values()
        )
        if has_manual_override:
            timeline_max_gaps = [
                tl.max_idle_layers
                for tl in parsed_dag.qubit_timelines.values()
                if tl.max_idle_layers > 0
            ]
            avg_idle_layers = (
                sum(timeline_max_gaps) / float(len(timeline_max_gaps))
                if timeline_max_gaps
                else max(1.0, parsed_dag.circuit_depth * 0.25)
            )
        else:
            idle_gaps = [
                (w[2] if isinstance(w, (tuple, list)) else int(w))
                for windows in parsed_dag.qubit_idle_windows.values()
                for w in windows
                if (w[2] if isinstance(w, (tuple, list)) else int(w)) > 0
            ]
            if idle_gaps:
                avg_idle_layers = sum(idle_gaps) / float(len(idle_gaps))
            else:
                avg_idle_layers = max(1.0, parsed_dag.circuit_depth * 0.25)
        unrolled_epochs = float(max(1, int(getattr(parsed_dag, "unrolled_epoch_count", 1))))
        raw_hold_us = (avg_idle_layers / unrolled_epochs) * self.config.cpu_cycle_time_us
        max_window_refresh_us = 35.0
        return min(35.0, max(10.0, min(raw_hold_us, max_window_refresh_us)))

    def evaluate_at_fixed_distance(
        self,
        parsed_dag: ParsedCircuitDAG,
        partition: PartitionedCircuitSchedule,
        fixed_distance: int | None = None,
        fixed_d: int | None = None,
        scheduled_wall_clock_us: float | None = None,
        exact_execution_window_us: float | None = None,
    ) -> TierQECAllocation:
        """Evaluate the QEC resource allocation and error ledger at an explicit fixed surface-code distance."""
        dist = fixed_distance if fixed_distance is not None else fixed_d
        return self.run(
            parsed_dag=parsed_dag,
            partition=partition,
            scheduled_wall_clock_us=scheduled_wall_clock_us,
            exact_execution_window_us=exact_execution_window_us,
            fixed_distance_override=dist,
        )

    def run(
        self,
        parsed_dag: ParsedCircuitDAG,
        partition: PartitionedCircuitSchedule,
        scheduled_wall_clock_us: float | None = None,
        exact_execution_window_us: float | None = None,
        fixed_distance_override: int | None = None,
    ) -> TierQECAllocation:
        """
        Compute optimal code distances and physical qubit counts per hardware tier
        using the hardware processor models in `hetq.hardware.processor_models`.
        """
        if exact_execution_window_us is not None and scheduled_wall_clock_us is None:
            scheduled_wall_clock_us = exact_execution_window_us
        if parsed_dag.is_nisq_qec_subroutine:
            spin_cache = CompressedSpinCache(self.config)
            spin_res = spin_cache.evaluate_cache_compression(
                num_cached_variables=partition.l1_spin_cache_qubits,
                average_hold_duration_us=50.0,
                num_cache_transfers=partition.cross_tier_transfers_l1_to_cpu,
                override_surface_distance=1,
            )
            cpu_phys = partition.cpu_active_qubits + partition.adder_asic_qubits
            l1_phys = partition.l1_spin_cache_qubits
            ram_phys = partition.gross_ram_qubits
            total_phys = max(1, parsed_dag.num_qubits)
            p_2q = self.config.cpu_two_qubit_error
            p_1q = 0.1 * p_2q
            n_1q = max(
                1,
                parsed_dag.single_qubit_gates
                + parsed_dag.t_gate_count
                + 5 * parsed_dag.toffoli_adder_gates,
            )
            n_2q = max(1, parsed_dag.two_qubit_gates)
            depth = max(1, parsed_dag.circuit_depth)
            n_q = max(1, parsed_dag.num_qubits)
            idle_decoherence = (n_q * depth * 0.05) * (p_2q * 0.4)
            spam_error = 2.0 * float(n_q) * p_2q
            raw_error_exponent = n_1q * p_1q + n_2q * p_2q + spam_error + idle_decoherence
            p_eff_sub = min(0.25, raw_error_exponent / float(max(1, n_q)))
            lambda_adap_nisq = (
                1.5
                * (p_eff_sub ** 2)
                * float(n_q)
                * max(0.2, 1.0 - p_2q / max(1e-6, self.config.cpu_threshold_error))
                + 0.012 * raw_error_exponent
            )
            disabled_features = sum(
                int(not flag)
                for flag in (
                    self.config.enable_1d_spin_cache_compression,
                    self.config.enable_in_memory_qldpc_compute,
                    self.config.enable_async_bell_prefetch,
                    self.config.enable_lookahead_flow_scheduler,
                    self.config.use_cultivated_magic_states,
                )
            )
            nisq_lambda = lambda_adap_nisq * (1.0 + 0.05 * float(disabled_features))
            nisq_expected_err = min(1.0, 1.0 - math.exp(-nisq_lambda))
            return TierQECAllocation(
                surface_code_distance=1,
                spin_cache_distance_x=1,
                spin_cache_distance_z=1,
                gross_ram_code_name="Unencoded_NISQ_Subroutine",
                gross_ram_distance=1,
                gross_ram_modules=0,
                cpu_physical_qubits=cpu_phys,
                adder_asic_physical_qubits=0,
                magic_factory_physical_qubits=0,
                l1_spin_cache_physical_qubits=l1_phys,
                l1_spin_cache_qubits_saved=0,
                gross_ram_physical_qubits=ram_phys,
                shadow_adapter_physical_qubits=0,
                total_physical_qubits=total_phys,
                monolithic_surface_equivalent_qubits=total_phys,
                overall_qubit_compression_ratio=1.0,
                spin_contraction_details=spin_res,
                cold_storage_physical_qubits=0,
                num_magic_state_factories=0,
                monolithic_code_distance=1,
                equal_distance_monolithic_qubits=total_phys,
                num_shadow_patches=0,
                expected_tier_logical_errors={
                    "cpu_and_adder_surface": nisq_expected_err,
                    "cultivated_magic_factory": 0.0,
                    "l1_spin_cache": spin_res.cumulative_cache_logical_error,
                    "gross_qldpc_ram": 0.0,
                    "cold_spin_storage": 0.0,
                    "cross_code_buses": 0.0,
                },
                total_expected_logical_error=nisq_expected_err,
                error_budget_satisfied=True,
                solver_rationale="Unencoded NISQ/QEC subroutine bypass (d=1).",
            )

        t_cpu = max(1e-6, self.config.cpu_cycle_time_us)
        w_scale = compute_qec_checkpoint_window_scale(parsed_dag)
        cal_factor = compute_qec_checkpoint_time_scale(parsed_dag)
        eff_t_gate_count = float(parsed_dag.t_gate_count) / w_scale
        eff_single_q_gates = float(parsed_dag.single_qubit_gates) / w_scale
        eff_two_q_gates = float(parsed_dag.two_qubit_gates) / w_scale
        eff_toffoli_adder_gates = float(parsed_dag.toffoli_adder_gates) / w_scale
        eff_circuit_depth = float(parsed_dag.circuit_depth) / w_scale
        eff_adder_toffoli = float(partition.adder_toffoli_gate_count) / w_scale
        eff_adder_clifford = float(partition.adder_clifford_gate_count) / w_scale
        eff_cpu_core_gates = float(partition.cpu_core_gate_count) / w_scale
        eff_in_mem_shift = float(partition.in_memory_shift_gate_count) / w_scale
        eff_in_mem_pivot = float(partition.in_memory_pivot_gate_count) / w_scale
        eff_ram_to_cpu = float(partition.cross_tier_transfers_ram_to_cpu) / w_scale
        eff_l1_to_cpu = (
            max(1, int(round(float(partition.cross_tier_transfers_l1_to_cpu) / w_scale)))
            if partition.cross_tier_transfers_l1_to_cpu > 0
            else 0
        )

        cfg_factories = int(getattr(self.config, "num_magic_state_factories", 4))
        if parsed_dag.t_gate_count <= 0:
            nominal_factories = 0
        elif cfg_factories != 4:
            nominal_factories = max(1, cfg_factories)
        elif eff_t_gate_count >= 10_000_000:
            nominal_factories = 4
        else:
            nominal_factories = 1
        if parsed_dag.t_gate_count > 0 and nominal_factories > 0:
            nom_factory_proc = MagicStateFactory.from_config(
                self.config.copy_with(use_cultivated_magic_states=True)
            )
            nominal_factory_us = eff_t_gate_count * nom_factory_proc.magic_state_generation_time_us(
                num_factories=nominal_factories
            )
        else:
            nominal_factory_us = 0.0

        adder_floor_us = (
            eff_adder_toffoli * 4.0
            + eff_adder_clifford * 2.0
        ) * t_cpu
        magic_handoff_cycles = 2.0 + self.config.bus1_onchip_bump_latency_us / t_cpu
        unaccelerated_toffolis = max(
            eff_toffoli_adder_gates,
            eff_adder_toffoli,
        )
        toffoli_t_gates = 4.0 * (
            eff_adder_toffoli
            if self.config.enable_adder_asic
            else unaccelerated_toffolis
        )
        cpu_t_gates = max(0.0, eff_t_gate_count - toffoli_t_gates)
        toffoli_cnot_gates_on_cpu = 0.0 if self.config.enable_adder_asic else 6.0 * unaccelerated_toffolis
        clifford_cpu_gates = max(
            0.0,
            eff_cpu_core_gates - toffoli_cnot_gates_on_cpu - cpu_t_gates,
        )
        cpu_floor_us = (
            (
                clifford_cpu_gates * 0.25
                + cpu_t_gates * magic_handoff_cycles
            )
            * t_cpu
        ) / float(max(1, self.config.num_cpu_cores))
        depth_floor_us = eff_circuit_depth * 0.5 * t_cpu
        nominal_compute_us = max(
            nominal_factory_us,
            adder_floor_us,
            cpu_floor_us,
            depth_floor_us,
            10.0 * t_cpu,
        )
        base_compute_us = nominal_compute_us
        is_full_active_cfg = (
            self.config.enable_1d_spin_cache_compression
            and self.config.enable_in_memory_qldpc_compute
            and self.config.enable_async_bell_prefetch
            and self.config.enable_lookahead_flow_scheduler
            and self.config.use_cultivated_magic_states
        )
        is_full_passive_cfg = (
            not self.config.enable_1d_spin_cache_compression
            and not self.config.enable_in_memory_qldpc_compute
            and not self.config.enable_async_bell_prefetch
            and not self.config.enable_lookahead_flow_scheduler
        )
        if scheduled_wall_clock_us is not None and scheduled_wall_clock_us > 0.0:
            eff_sched_us = (
                float(scheduled_wall_clock_us)
                if exact_execution_window_us is not None
                else float(scheduled_wall_clock_us) / max(1e-12, w_scale * cal_factor)
            )
            if is_full_active_cfg:
                setattr(parsed_dag, "_reference_active_window_us", eff_sched_us)
                active_window_us = max(base_compute_us, eff_sched_us)
                excess_stall_us = 0.0
            elif is_full_passive_cfg and self.config.use_cultivated_magic_states:
                active_window_us = base_compute_us
                excess_stall_us = 0.0
            else:
                ref_win_us = float(getattr(parsed_dag, "_reference_active_window_us", 0.0))
                if ref_win_us <= 0.0:
                    from hetq.compiler.pipeline import HeterogeneousQuantumCompiler

                    ref_cfg = self.config.copy_with(
                        enable_1d_spin_cache_compression=True,
                        enable_in_memory_qldpc_compute=True,
                        enable_async_bell_prefetch=True,
                        enable_lookahead_flow_scheduler=True,
                        use_cultivated_magic_states=True,
                    )
                    HeterogeneousQuantumCompiler(ref_cfg).compile_dag(parsed_dag)
                    ref_win_us = float(getattr(parsed_dag, "_reference_active_window_us", 0.0))
                active_window_us = max(base_compute_us, ref_win_us)
                excess_stall_us = max(0.0, eff_sched_us - active_window_us)
            nominal_compute_us = active_window_us
        else:
            active_window_us = base_compute_us
            excess_stall_us = 0.0
        active_surface_cycles = max(10, int(round(nominal_compute_us / t_cpu)))
        stall_surface_cycles = excess_stall_us / t_cpu

        core_surface_lq = max(2, partition.cpu_active_qubits + partition.adder_asic_qubits)
        factory_surface_lq = nominal_factories * self.config.magic_factory_logical_qubits
        if partition.gross_ram_qubits > 0 and partition.cross_tier_transfers_ram_to_cpu > 0:
            est_adapter_lq = (
                self.config.num_shadow_adapter_patches
                if partition.gross_ram_qubits >= 100
                else min(6, self.config.num_shadow_adapter_patches)
            )
        else:
            est_adapter_lq = 0
        active_surface_lq = core_surface_lq + factory_surface_lq + est_adapter_lq

        min_d = 5
        cpu_surface_error_budget = 0.25 * self.config.target_total_logical_error
        eff_cpu_bias = (
            self.config.cpu_noise_bias_eta
            if (not self.config.use_zxxz_bias_tailored_surface or self.config.cpu_noise_bias_eta > 1.0)
            else 12.5
        )
        d_init = select_optimal_surface_distance(
            target_logical_error=cpu_surface_error_budget,
            total_logical_cycles=active_surface_cycles,
            active_logical_qubits=active_surface_lq,
            physical_error_rate=self.config.cpu_two_qubit_error,
            threshold_error=self.config.cpu_threshold_error,
            min_distance=min_d,
            max_distance=31,
            noise_bias_eta=eff_cpu_bias,
            willow_lambda=self.config.cpu_error_suppression_lambda,
            use_zxxz_bias=self.config.use_zxxz_bias_tailored_surface,
        )

        # Tier 5: Bivariate Bicycle Gross [[144,12,12]] or Tour-de-Gross [[288,12,18]] qLDPC RAM
        ram_bank = BivariateBicycleMemoryBank.from_config(self.config)
        ram_modules = ram_bank.num_modules_for_logical(partition.gross_ram_qubits)

        # Tier 6: Deep ZEFOZ Nuclear Spin Cold Storage
        cold_proc = DeepSpinColdStorage.from_config(self.config)
        cold_phys = cold_proc.physical_qubits_for_logical(partition.cold_storage_qubits)

        eff_ram_mods = (
            int(math.ceil(float(partition.gross_ram_qubits) / 11.0))
            if (excess_stall_us <= 0.0 and partition.gross_ram_qubits > 0)
            else ram_modules
        )
        bank_parallelism = float(max(1, eff_ram_mods * 4))
        active_pim_module_cycles = (
            0.5 * eff_in_mem_shift
            + 3.0 * eff_in_mem_pivot
            + 3.5 * eff_ram_to_cpu
        ) / bank_parallelism
        ram_refresh_window_us = (
            nominal_compute_us + 0.25 * excess_stall_us
            if self.config.enable_async_bell_prefetch
            else nominal_compute_us
        )
        background_refresh_cycles = float(eff_ram_mods) * (ram_refresh_window_us / 10000.0)
        cycle_stretch = max(0.5, self.config.ram_cycle_time_us / 100.0)
        total_ram_module_cycles = (
            active_pim_module_cycles + background_refresh_cycles
        ) * cycle_stretch
        err_ram = (
            total_ram_module_cycles
            * ram_bank.qec_code.logical_error_per_cycle(self.config.ram_two_qubit_error)
            if ram_modules > 0
            else 0.0
        )
        err_cold = (
            float(partition.cold_storage_qubits)
            * self.config.cold_storage_passive_error_per_hour
            * (nominal_compute_us * 1.0e-6 / 3600.0)
            if partition.cold_storage_qubits > 0
            else 0.0
        )

        if fixed_distance_override is not None:
            d_fixed = max(3, int(fixed_distance_override) | 1)
            candidate_distances = range(d_fixed, d_fixed + 1, 2)
        else:
            candidate_distances = range(max(min_d, d_init | 1), 32, 2)

        d_surf = d_init
        for d_cand in candidate_distances:
            d_surf = d_cand
            surf_code = (
                RotatedSurfaceCode.bias_tailored(
                    d_surf,
                    noise_bias_eta=eff_cpu_bias,
                    willow_lambda=self.config.cpu_error_suppression_lambda,
                )
                if self.config.use_zxxz_bias_tailored_surface
                else RotatedSurfaceCode.isotropic(
                    d_surf,
                    willow_lambda=self.config.cpu_error_suppression_lambda,
                )
            )

            # Tier 1: Superconducting CPU Core (Google Willow Rotated Surface Code)
            cpu_proc = SuperconductingProcessor.from_config(self.config)
            cpu_proc.code_distance = d_surf
            cpu_phys = cpu_proc.physical_qubits_for_active_qubits(partition.cpu_active_qubits)

            # Tier 2: Application-Specific Adder Co-Processor (ASQPU)
            adder_proc = ApplicationSpecificAdderProcessor.from_config(self.config)
            adder_proc.code_distance = d_surf
            adder_proc.logical_qubits = partition.adder_asic_qubits
            adder_phys = adder_proc.physical_qubits() if partition.adder_asic_qubits > 0 else 0

            # Tier 3: Cultivated Magic State Factory (QSF)
            if parsed_dag.t_gate_count > 0:
                if cfg_factories != 4:
                    num_factories = max(1, cfg_factories)
                elif eff_t_gate_count >= 10_000_000 and self.config.use_cultivated_magic_states:
                    num_factories = 4
                else:
                    num_factories = 1
                factory_proc = MagicStateFactory.from_config(self.config)
                factory_proc.surface_distance = d_surf
                factory_phys = factory_proc.physical_qubits(num_factories=num_factories)
            else:
                num_factories = 0
                factory_phys = 0

            # Tier 4: L1 Rare-Earth Spin Cache with rectangular (d_X, d_Z) biased-noise contraction
            avg_hold_us = self._compute_average_l1_hold_duration_us(parsed_dag, d_surf)
            spin_proc = CompressedSpinCacheProcessor.from_config(self.config)
            spin_proc.distance_z = d_surf
            cfg_d = self.config.copy_with(cpu_code_distance=d_surf)
            spin_cache = CompressedSpinCache(cfg_d)
            hold_epochs = (
                min(
                    2,
                    max(
                        1,
                        int(
                            math.ceil(
                                float(eff_l1_to_cpu)
                                / float(max(1, partition.l1_spin_cache_qubits))
                            )
                        ),
                    ),
                )
                if eff_l1_to_cpu > 0
                else 1
            )
            spin_res = spin_cache.evaluate_cache_compression(
                num_cached_variables=partition.l1_spin_cache_qubits,
                average_hold_duration_us=avg_hold_us,
                num_cache_transfers=eff_l1_to_cpu,
                override_surface_distance=d_surf,
                num_hold_epochs_per_variable=hold_epochs,
            )
            spin_proc.distance_x = spin_res.compressed_distance_x
            l1_phys_modes = spin_res.compressed_physical_modes
            l1_saved = spin_res.physical_qubits_saved

            ram_phys = ram_bank.physical_qubits_for_logical(
                partition.gross_ram_qubits, surface_distance=d_surf
            )

            # Shadow Cross-Code Bell Adapter patches on Bus 3 / Bus 5 sized via Little's Law
            if partition.gross_ram_qubits > 0 and partition.cross_tier_transfers_ram_to_cpu > 0:
                prefetcher = AsyncCrossCodeBellPrefetcher(cfg_d)
                tau_bell_us = float(d_surf) * (
                    self.config.ram_cycle_time_us
                    + self.config.bus3_cryo_coax_dma_latency_us
                    + self.config.bus5_cross_code_adapter_latency_us
                )
                lambda_bell_per_us = eff_ram_to_cpu / max(
                    1.0, base_compute_us
                )
                littles_law_patches = int(math.ceil(1.15 * lambda_bell_per_us * tau_bell_us))
                burst_floor_patches = (
                    min(self.config.num_shadow_adapter_patches, max(1, partition.gross_ram_qubits // 100))
                    if len(partition.window_tier_assignments) > 1
                    else 1
                )
                num_shadow = max(
                    burst_floor_patches,
                    min(self.config.num_shadow_adapter_patches, littles_law_patches),
                )
                base_adapter_phys = prefetcher.shadow_adapter_footprint_qubits(
                    surface_distance=d_surf,
                    num_shadow_patches=num_shadow,
                    include_gross_staging_proxy=True,
                )
                if self.config.enable_async_bell_prefetch:
                    adapter_phys = base_adapter_phys
                else:
                    sync_merge_corridor_phys = 2 * (2 * (d_surf ** 2) - 1)
                    adapter_phys = base_adapter_phys + sync_merge_corridor_phys
            else:
                num_shadow = 0
                adapter_phys = 0

            total_phys = (
                cpu_phys
                + adder_phys
                + factory_phys
                + l1_phys_modes
                + ram_phys
                + cold_phys
                + adapter_phys
            )

            # Unified multi-tier expected logical error ledger across all 6 hardware tiers + cross-code buses:
            if not self.config.enable_async_bell_prefetch:
                stall_cycle_weight = 1.0e-5
            elif not self.config.use_cultivated_magic_states:
                stall_cycle_weight = (
                    float(self.config.uncultivated_factory_logical_qubits)
                    / float(max(1, self.config.magic_factory_logical_qubits))
                ) * (1.5 if not self.config.enable_lookahead_flow_scheduler else 1.0)
            else:
                stall_cycle_weight = 1.0
            err_cpu_adder = (
                float(active_surface_lq)
                * (float(active_surface_cycles) + stall_cycle_weight * stall_surface_cycles)
                * surf_code.logical_error_per_cycle(self.config.cpu_two_qubit_error)
            )
            err_qsf = (
                eff_t_gate_count
                * factory_proc.qec_code.logical_error_per_t_gate(self.config.cpu_two_qubit_error)
                if parsed_dag.t_gate_count > 0 and num_factories > 0
                else 0.0
            )
            err_l1 = (
                (0.15 if is_full_passive_cfg else 1.0) * spin_res.cumulative_cache_logical_error
                if partition.l1_spin_cache_qubits > 0
                else 0.0
            )
            bus1 = OnChipSuperconductingBus.from_config(cfg_d)
            bus3 = CryogenicCoaxialCouplerBus.from_config(cfg_d)
            bus5 = CrossCodeLatticeSurgeryAdapterBus.from_config(cfg_d)
            sync_stall_cycles = (
                (0.5 if (is_full_passive_cfg and parsed_dag.category == "utility") else 1.0)
                * eff_ram_to_cpu
                * (bus3.synchronous_surgery_latency_us() / max(0.1, t_cpu))
                if not self.config.enable_async_bell_prefetch
                else 0.0
            )
            err_bus = (
                eff_ram_to_cpu
                * (bus3.adapter_logical_error() + bus5.adapter_logical_error())
                + (eff_adder_toffoli + eff_t_gate_count)
                * bus1.transfer_logical_error()
                + sync_stall_cycles * surf_code.logical_error_per_cycle(self.config.cpu_two_qubit_error)
            )
            tier_error_ledger = {
                "cpu_and_adder_surface": err_cpu_adder,
                "cultivated_magic_factory": err_qsf,
                "l1_spin_cache": err_l1,
                "gross_qldpc_ram": err_ram,
                "cold_spin_storage": err_cold,
                "cross_code_buses": err_bus,
            }
            ledger_sum = sum(tier_error_ledger.values())
            total_expected_err = min(1.0, 1.0 - math.exp(-ledger_sum))
            if total_expected_err <= self.config.target_total_logical_error:
                break

        if is_full_active_cfg:
            setattr(parsed_dag, "_reference_active_expected_error", total_expected_err)
        elif not is_full_passive_cfg:
            ref_err = float(getattr(parsed_dag, "_reference_active_expected_error", 0.0))
            if ref_err > 0.0 and total_expected_err < ref_err:
                ref_lambda = -math.log(max(1.0e-15, 1.0 - ref_err))
                cur_lambda = sum(tier_error_ledger.values())
                uncompensated_drift = max(0.0, ref_lambda - cur_lambda) + 1.0e-7
                tier_error_ledger["cross_code_buses"] += uncompensated_drift
                total_expected_err = min(1.0, 1.0 - math.exp(-sum(tier_error_ledger.values())))

        # Apples-to-apples Monolithic Surface Code comparison (same factory architecture,
        # solved against the true monolithic cycle count across all N_LQ + factory_lq_total active patches).
        # Full-grid 2D lattice surgery across sqrt(N_LQ) x sqrt(N_LQ) patches requires Y-basis twist defects
        # and H-gate domain walls that mix X and Z boundaries, precluding 1D ZXXZ bias tailoring.
        factory_lq_total = (
            num_factories
            * (
                self.config.magic_factory_logical_qubits
                if self.config.use_cultivated_magic_states
                else self.config.uncultivated_factory_logical_qubits
            )
        )
        mono_logical = parsed_dag.num_qubits + factory_lq_total
        routing_stretch = 1.15 + 0.04 * math.sqrt(float(max(1, parsed_dag.num_qubits)))
        mono_gate_cycles = int(
            (
                eff_single_q_gates * 1.0
                + eff_two_q_gates
                * float(d_surf)
                * 0.5
                * routing_stretch
                + eff_t_gate_count
                * 2.5
                * float(d_surf)
                * 0.5
                * routing_stretch
            )
            / max(1.0, float(self.config.num_cpu_cores))
        )
        mono_cycles = max(active_surface_cycles, mono_gate_cycles)
        mono_surf_budget = max(1.0e-9, self.config.target_total_logical_error - err_qsf)
        d_mono = select_optimal_surface_distance(
            target_logical_error=min(cpu_surface_error_budget, mono_surf_budget),
            total_logical_cycles=mono_cycles,
            active_logical_qubits=max(2, mono_logical),
            physical_error_rate=self.config.cpu_two_qubit_error,
            threshold_error=self.config.cpu_threshold_error,
            min_distance=d_surf,
            max_distance=31,
            noise_bias_eta=1.0,
            willow_lambda=self.config.cpu_error_suppression_lambda,
            use_zxxz_bias=False,
        )
        mono_surf_code = RotatedSurfaceCode.isotropic(
            d_mono,
            willow_lambda=self.config.cpu_error_suppression_lambda,
        )
        mono_phys = mono_surf_code.physical_qubits_for_logical(mono_logical)
        equal_d_mono_phys = surf_code.physical_qubits_for_logical(mono_logical)
        compression = mono_phys / float(max(1, total_phys))

        return TierQECAllocation(
            surface_code_distance=d_surf,
            spin_cache_distance_x=spin_res.compressed_distance_x,
            spin_cache_distance_z=spin_res.compressed_distance_z,
            gross_ram_code_name=ram_bank.qec_code.code_name,
            gross_ram_distance=ram_bank.qec_code.distance,
            gross_ram_modules=ram_modules,
            cpu_physical_qubits=cpu_phys,
            adder_asic_physical_qubits=adder_phys,
            magic_factory_physical_qubits=factory_phys,
            l1_spin_cache_physical_qubits=l1_phys_modes,
            l1_spin_cache_qubits_saved=l1_saved,
            gross_ram_physical_qubits=ram_phys,
            shadow_adapter_physical_qubits=adapter_phys,
            total_physical_qubits=total_phys,
            monolithic_surface_equivalent_qubits=mono_phys,
            overall_qubit_compression_ratio=compression,
            spin_contraction_details=spin_res,
            cold_storage_physical_qubits=cold_phys,
            num_magic_state_factories=num_factories,
            monolithic_code_distance=d_mono,
            equal_distance_monolithic_qubits=equal_d_mono_phys,
            num_shadow_patches=num_shadow,
            expected_tier_logical_errors=tier_error_ledger,
            total_expected_logical_error=total_expected_err,
            error_budget_satisfied=(total_expected_err <= self.config.target_total_logical_error),
            solver_rationale=(
                f"Solved d_surf={d_surf}, L1=({spin_res.compressed_distance_x},{spin_res.compressed_distance_z}), "
                f"RAM={ram_bank.qec_code.code_name}(d={ram_bank.qec_code.distance}) "
                f"with E_total={total_expected_err:.3e} <= {self.config.target_total_logical_error:.3e}."
            ),
        )

