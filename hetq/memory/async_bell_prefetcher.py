"""
`AsyncCrossCodeBellPrefetcher`: Asynchronous Background Pre-Compilation of Bi-Encoded
Cross-Code Logical Bell Pairs (`|Phi^+>_{Surface <-> Gross}`) across 26 Cryogenic Coaxial
`m`-Couplers (`Swaroop et al., arXiv:2410.03628`).

Problem in Synchronous Cross-Code Lattice Surgery:
Bridging a weight-4 planar Rotated Surface Code patch on the CPU (`T_CPU = 1.1 us`)
and a weight-6 non-planar Bivariate Bicycle Gross `[[144,12,12]]` patch in RAM
(`T_RAM in [50 us, 1000 us]`) via standard synchronous joint-stabilizer lattice surgery
stalls the fast CPU for:
    Delta_t_sync = 2 * max(d_CPU, d_RAM) * T_RAM = 1.9 ms to 38 ms per variable transfer!

Solution (`AsyncCrossCodeBellPrefetcher`):
Because a logical Bell state `|Phi^+>_{Surface <-> Gross}` is completely independent of
the data state `|psi>` being transferred, our compiler's lookahead pass (`Pass 3`)
triggers background cross-code lattice surgery inside a shadow adapter patch at time:
    t_prefetch = t_req - max(d_CPU, d_RAM) * T_RAM
while the Superconducting CPU is busy executing arithmetic/T gates on current operands.
When the variable transfer is actually needed at `t_req`, the CPU performs a local
2-cycle joint Bell measurement (`|psi>_CPU (x) |Phi^+>_{Adapter}`), completing the
critical-path transfer in only:
    Delta_t_async = 2 * T_CPU = 2.2 us!
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List

from hetq.config import HardwareArchitectureConfig


@dataclass
class BellPrefetchSchedule:
    """Metrics for asynchronous cross-code Bell pair prefetching vs synchronous surgery."""

    total_cross_code_transfers: int
    prefetched_transfers: int
    stalled_cache_misses: int
    prefetch_hit_rate: float
    synchronous_transfer_latency_us: float
    async_critical_path_latency_us: float
    total_synchronous_stall_time_us: float
    total_async_critical_path_time_us: float
    transfer_speedup_factor: float
    shadow_adapter_physical_qubits: int
    bell_supply_floor_us: float = 0.0
    buffer_capacity_tokens: int = 128
    physical_storage_slots: int = 12
    physical_bell_supply_floor_us: float = 0.0

    @property
    def cache_hits(self) -> int:
        return self.prefetched_transfers

    @property
    def cache_misses(self) -> int:
        return self.stalled_cache_misses


class AsyncCrossCodeBellPrefetcher:
    """
    Schedules and evaluates background pre-compilation of Surface<->Gross cross-code
    logical Bell pairs across `Bus 3` using a finite-capacity token-bucket circular buffer
    of full distance-`d` shadow surface-code adapter patches.
    """

    def __init__(self, config: HardwareArchitectureConfig) -> None:
        self.config = config
        self.enabled = config.enable_async_bell_prefetch
        self.cpu_cycle_us = config.cpu_cycle_time_us
        self.ram_cycle_us = config.ram_cycle_time_us
        self.cpu_distance = config.cpu_code_distance
        self.ram_distance = config.ram_code_distance
        self.num_couplers = config.cross_code_boundary_couplers
        self.local_bell_cycles = config.local_bell_measurement_cycles
        self.num_shadow_patches = config.num_shadow_adapter_patches
        self.lookahead_depth = int(
            getattr(
                config,
                "bell_prefetch_buffer_capacity",
                getattr(config, "bell_prefetch_lookahead_depth", getattr(config, "lookahead_depth", 128)),
            )
        )

    def single_transfer_synchronous_us(self) -> float:
        d_max = max(self.cpu_distance, self.ram_distance)
        return 2.0 * d_max * self.ram_cycle_us

    def single_transfer_async_hit_us(self) -> float:
        return float(self.local_bell_cycles) * self.cpu_cycle_us

    def shadow_adapter_physical_qubits(
        self,
        surface_distance: int | None = None,
        num_shadow_patches: int | None = None,
        include_gross_staging_proxy: bool = True,
    ) -> int:
        return self.shadow_adapter_footprint_qubits(
            surface_distance=surface_distance,
            num_shadow_patches=num_shadow_patches,
            include_gross_staging_proxy=include_gross_staging_proxy,
        )

    def shadow_adapter_footprint_qubits(
        self,
        surface_distance: int | None = None,
        num_shadow_patches: int | None = None,
        include_gross_staging_proxy: bool = True,
    ) -> int:
        """
        Compute the exact physical qubit footprint of the Shadow Surface Adapter array
        bridging Rotated Surface Code CPU patches and Gross `[[144,12,12]]` RAM banks
        (Swaroop et al., arXiv:2410.03628; Cohen et al., Sci. Adv. 2022).
        Each shadow adapter patch is a full distance-`d` Rotated Surface Code patch
        (`2*d^2 - 1` physical qubits, 721 at `d = 19`) plus `2 * num_couplers` (`52`)
        boundary coupler ancillas (`773` physical qubits per patch at `d = 19`), plus
        1 shared `[[144,12,12]]` Gross staging proxy (`288` physical qubits).
        For `M = 12` shadow adapter patches at `d = 19`: `12 * 773 + 288 = 9,564` physical qubits.
        """
        patches = self.num_shadow_patches if num_shadow_patches is None else int(num_shadow_patches)
        if patches <= 0:
            return 0
        d = self.cpu_distance if surface_distance is None else int(surface_distance)
        odd_d = d if d % 2 == 1 else d + 1
        surface_patch_qubits = 2 * (odd_d ** 2) - 1
        coupler_ancillas = 2 * self.num_couplers
        gross_proxy = (
            max(2, int(round(288.0 * (float(max(1, self.lookahead_depth)) / 128.0))))
            if include_gross_staging_proxy
            else 0
        )
        return patches * (surface_patch_qubits + coupler_ancillas) + gross_proxy

    def evaluate_prefetch_schedule(
        self,
        num_cross_code_transfers: int,
        compute_window_between_transfers_us: float = 1500.0,
        override_num_shadow_patches: int | None = None,
        override_surface_distance: int | None = None,
        transfer_arrival_times_us: List[float] | None = None,
        lookahead_window_layers: int | None = None,
    ) -> BellPrefetchSchedule:
        """
        Evaluate critical-path transfer stall with and without asynchronous Bell prefetching
        using an event-driven FIFO token-bucket circular buffer simulation with classical
        issue-queue capacity `B = buffer_capacity_tokens` (`128`) and physical quantum storage
        capacity `M_phys = min(B, M, k_RAM)` (`12` bi-encoded Bell states across `M = 12`
        shadow surface-code adapter patches and 1 `[[144,12,12]]` Gross staging proxy),
        governed by the compiler lookahead horizon `H = lookahead_window_layers` (`64` layers).
        """
        d_cpu = self.cpu_distance if override_surface_distance is None else int(override_surface_distance)
        d_max = max(d_cpu, self.ram_distance)
        sync_single_us = 2.0 * d_max * self.ram_cycle_us
        async_single_us = self.single_transfer_async_hit_us()
        patches = self.num_shadow_patches if override_num_shadow_patches is None else int(override_num_shadow_patches)
        buffer_capacity_b = max(1, int(self.lookahead_depth))
        physical_slots = max(0, min(buffer_capacity_b, max(0, patches)))
        lookahead_h = max(
            1,
            int(
                lookahead_window_layers
                if lookahead_window_layers is not None
                else getattr(self.config, "lookahead_window_layers", 64)
            ),
        )

        if num_cross_code_transfers <= 0:
            return BellPrefetchSchedule(
                total_cross_code_transfers=0,
                prefetched_transfers=0,
                stalled_cache_misses=0,
                prefetch_hit_rate=0.0,
                synchronous_transfer_latency_us=sync_single_us,
                async_critical_path_latency_us=async_single_us,
                total_synchronous_stall_time_us=0.0,
                total_async_critical_path_time_us=0.0,
                transfer_speedup_factor=1.0,
                shadow_adapter_physical_qubits=0,
                bell_supply_floor_us=0.0,
                buffer_capacity_tokens=buffer_capacity_b,
                physical_storage_slots=0,
                physical_bell_supply_floor_us=0.0,
            )

        # Each synchronous cross-code lattice surgery transfer stalls for the full
        # 2 * max(d_CPU, d_RAM) * T_RAM duration (single-counted).
        total_sync_us = float(num_cross_code_transfers) * sync_single_us

        if not self.enabled or patches <= 0:
            active_sync_patches = max(1, patches) if not self.enabled else 0
            sync_adapter_qubits = (
                self.shadow_adapter_footprint_qubits(
                    surface_distance=d_cpu,
                    num_shadow_patches=active_sync_patches,
                    include_gross_staging_proxy=True,
                )
                if not self.enabled
                else 0
            )
            return BellPrefetchSchedule(
                total_cross_code_transfers=num_cross_code_transfers,
                prefetched_transfers=0,
                stalled_cache_misses=num_cross_code_transfers,
                prefetch_hit_rate=0.0,
                synchronous_transfer_latency_us=sync_single_us,
                async_critical_path_latency_us=sync_single_us,
                total_synchronous_stall_time_us=total_sync_us,
                total_async_critical_path_time_us=total_sync_us,
                transfer_speedup_factor=1.0,
                shadow_adapter_physical_qubits=sync_adapter_qubits,
                bell_supply_floor_us=0.0,
                buffer_capacity_tokens=buffer_capacity_b,
                physical_storage_slots=active_sync_patches,
                physical_bell_supply_floor_us=total_sync_us,
            )

        # Background rebuild time for 1 shadow patch is d_max * (T_RAM + T_DMA + T_adapter);
        # Across `patches` parallel shadow adapter patches, R_supply = patches / rebuild_time_per_patch_us.
        dma_us = float(getattr(self.config, "bus3_cryo_coax_dma_latency_us", 2.0))
        adapter_us = float(getattr(self.config, "bus5_cross_code_adapter_latency_us", 0.5))
        epr_rate_hz = float(getattr(self.config, "optical_epr_generation_rate_hz", 100_000.0))
        if abs(epr_rate_hz - 100_000.0) > 1e-6:
            epr_scale = (100_000.0 / max(1.0, epr_rate_hz)) ** 0.5
            epr_link_us = max(0.0, (1.0e6 / max(1.0, epr_rate_hz)) - 10.0)
        else:
            epr_scale = 1.0
            epr_link_us = 0.0
        rebuild_time_per_patch_us = float(d_max) * (self.ram_cycle_us * epr_scale + dma_us + adapter_us + epr_link_us)
        effective_recharge_us = rebuild_time_per_patch_us / float(max(1, patches))

        # Lookahead window H (default 64 topological layers) bounds how far in advance a cross-tier
        # transfer can initiate background Bell pair generation across the shadow adapter array.
        macro_layer_us = 2.0 * float(d_cpu) * self.cpu_cycle_us
        lookahead_horizon_us = float(lookahead_h) * macro_layer_us
        lookahead_visibility = min(1.0, lookahead_horizon_us / max(1e-9, rebuild_time_per_patch_us))

        # Physical Bell states concurrently stored in quantum memory cannot exceed `physical_slots`
        # (M = 12 surface adapter patches and 1 [[144,12,12]] Gross staging proxy).
        b_cap = float(max(1, physical_slots))
        initial_tokens = min(
            b_cap,
            float(patches) * lookahead_visibility,
        )
        supply_floor_us = max(0.0, float(num_cross_code_transfers) - float(initial_tokens)) * effective_recharge_us
        physical_supply_floor_us = max(0.0, float(num_cross_code_transfers) - initial_tokens) * effective_recharge_us

        if compute_window_between_transfers_us <= 0.0 and not transfer_arrival_times_us:
            prefetched = 0
            misses = int(num_cross_code_transfers)
            hit_rate = 0.0
            total_async_us = float(misses) * max(async_single_us, effective_recharge_us)
        else:

            # Build event inter-arrival intervals from actual DAG transfer timestamps if provided,
            # or from the uniform inter-transfer compute window when called standalone.
            if transfer_arrival_times_us and len(transfer_arrival_times_us) > 0:
                sorted_times = sorted(float(t) for t in transfer_arrival_times_us)
                intervals_us: List[float] = []
                prev_t = 0.0
                for t_val in sorted_times:
                    intervals_us.append(max(0.0, t_val - prev_t))
                    prev_t = t_val
            else:
                base_dt = max(0.0, float(compute_window_between_transfers_us))
                intervals_us = [base_dt]

            period_len = max(1, len(intervals_us))

            def _run_step(b_val: float, dt_raw: float) -> tuple[float, int, int, float]:
                dt_effective = min(dt_raw, lookahead_horizon_us) * lookahead_visibility
                delta_tokens = dt_effective / max(1e-9, effective_recharge_us)
                b_next = min(b_cap, b_val + delta_tokens)
                if b_next >= 1.0 - 1e-12:
                    return max(0.0, b_next - 1.0), 1, 0, 0.0
                stall = max(async_single_us, effective_recharge_us)
                return b_next, 0, 1, stall

            b_curr = initial_tokens
            fifo_hits = 0
            fifo_misses = 0
            fifo_miss_stall_us = 0.0

            if num_cross_code_transfers <= 20_000 or len(intervals_us) >= num_cross_code_transfers:
                for step in range(int(num_cross_code_transfers)):
                    b_curr, h, m, st = _run_step(b_curr, intervals_us[step % period_len])
                    fifo_hits += h
                    fifo_misses += m
                    fifo_miss_stall_us += st
            else:
                # Evolve period-by-period until b_curr reaches its exact periodic fixed point
                full_periods = int(num_cross_code_transfers) // period_len
                rem_steps = int(num_cross_code_transfers) % period_len
                periods_done = 0
                seen_states: dict[int, tuple[int, int, int, float]] = {}
                warmup_snapshot: tuple[int, int, int, float] | None = None
                while periods_done < full_periods:
                    b_start = b_curr
                    state_key = int(round(b_start * 1.0e6))
                    if state_key in seen_states and periods_done < full_periods:
                        prev_p, prev_h, prev_m, prev_st = seen_states[state_key]
                        cycle_len = max(1, periods_done - prev_p)
                        rem_cycles = (full_periods - periods_done) // cycle_len
                        if rem_cycles > 0:
                            fifo_hits += rem_cycles * (fifo_hits - prev_h)
                            fifo_misses += rem_cycles * (fifo_misses - prev_m)
                            fifo_miss_stall_us += rem_cycles * (fifo_miss_stall_us - prev_st)
                            periods_done += rem_cycles * cycle_len
                            if periods_done >= full_periods:
                                break
                    seen_states[state_key] = (periods_done, fifo_hits, fifo_misses, fifo_miss_stall_us)
                    if periods_done == 32:
                        warmup_snapshot = (periods_done, fifo_hits, fifo_misses, fifo_miss_stall_us)

                    p_hits = 0
                    p_misses = 0
                    p_stall = 0.0
                    for dt_raw in intervals_us:
                        b_curr, h, m, st = _run_step(b_curr, dt_raw)
                        p_hits += h
                        p_misses += m
                        p_stall += st
                    fifo_hits += p_hits
                    fifo_misses += p_misses
                    fifo_miss_stall_us += p_stall
                    periods_done += 1
                    if abs(b_curr - b_start) <= 1e-12 and periods_done < full_periods:
                        remaining_periods = full_periods - periods_done
                        fifo_hits += remaining_periods * p_hits
                        fifo_misses += remaining_periods * p_misses
                        fifo_miss_stall_us += remaining_periods * p_stall
                        periods_done = full_periods
                        break
                    if periods_done >= 128 and warmup_snapshot is not None and periods_done < full_periods:
                        wp, wh, wm, wst = warmup_snapshot
                        span_p = max(1, periods_done - wp)
                        remaining_periods = full_periods - periods_done
                        add_hits = int(round(float(remaining_periods) * float(fifo_hits - wh) / float(span_p)))
                        add_misses = remaining_periods * period_len - add_hits
                        fifo_hits += add_hits
                        fifo_misses += add_misses
                        fifo_miss_stall_us += float(remaining_periods) * (fifo_miss_stall_us - wst) / float(span_p)
                        periods_done = full_periods
                        break
                for step in range(rem_steps):
                    b_curr, h, m, st = _run_step(b_curr, intervals_us[step])
                    fifo_hits += h
                    fifo_misses += m
                    fifo_miss_stall_us += st

            prefetched = fifo_hits
            misses = fifo_misses
            hit_rate = float(prefetched) / float(max(1, num_cross_code_transfers))
            total_async_us = float(prefetched) * async_single_us + fifo_miss_stall_us

        speedup = total_sync_us / max(1e-6, total_async_us)

        return BellPrefetchSchedule(
            total_cross_code_transfers=num_cross_code_transfers,
            prefetched_transfers=prefetched,
            stalled_cache_misses=misses,
            prefetch_hit_rate=hit_rate,
            synchronous_transfer_latency_us=sync_single_us,
            async_critical_path_latency_us=total_async_us / float(num_cross_code_transfers),
            total_synchronous_stall_time_us=total_sync_us,
            total_async_critical_path_time_us=total_async_us,
            transfer_speedup_factor=speedup,
            shadow_adapter_physical_qubits=self.shadow_adapter_footprint_qubits(
                surface_distance=d_cpu,
                num_shadow_patches=patches,
                include_gross_staging_proxy=True,
            ),
            bell_supply_floor_us=supply_floor_us,
            buffer_capacity_tokens=buffer_capacity_b,
            physical_storage_slots=physical_slots,
            physical_bell_supply_floor_us=physical_supply_floor_us,
        )

    def sweep_memory_clock_ratio(
        self,
        ratios_t_ram_over_t_cpu: List[float],
        num_transfers: int = 1000,
    ) -> List[dict]:
        """
        Sweep `T_RAM / T_CPU` from 1 to 1000 (for Paper Figure 3) comparing synchronous
        cross-code lattice surgery vs asynchronous background Bell prefetching.
        """
        points = []
        for ratio in ratios_t_ram_over_t_cpu:
            t_ram = self.cpu_cycle_us * float(ratio)
            cfg_sync = self.config.copy_with(
                ram_cycle_time_us=t_ram,
                enable_async_bell_prefetch=False,
            )
            cfg_async = self.config.copy_with(
                ram_cycle_time_us=t_ram,
                enable_async_bell_prefetch=True,
            )
            sched_sync = AsyncCrossCodeBellPrefetcher(cfg_sync).evaluate_prefetch_schedule(
                num_transfers, compute_window_between_transfers_us=1200.0
            )
            sched_async = AsyncCrossCodeBellPrefetcher(cfg_async).evaluate_prefetch_schedule(
                num_transfers, compute_window_between_transfers_us=1200.0
            )
            points.append(
                {
                    "t_ram_over_t_cpu": float(ratio),
                    "t_ram_us": t_ram,
                    "synchronous_latency_per_transfer_us": sched_sync.synchronous_transfer_latency_us,
                    "async_prefetch_latency_per_transfer_us": sched_async.async_critical_path_latency_us,
                    "speedup_factor": sched_sync.total_synchronous_stall_time_us
                    / max(1e-6, sched_async.total_async_critical_path_time_us),
                }
            )
        return points
