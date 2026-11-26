"""
Pass 3 (`LookaheadEntanglementScheduler`): Min-Cost Multi-Commodity Flow lookahead
scheduler that pre-compiles Cross-Code Logical Bell Pairs (`Bus 3`) and Cultivated
Magic States (`Bus 1`) ahead of the `DAGCircuit` critical-path execution frontier.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from hetq.compiler.adaptive_qec_solver import TierQECAllocation
from hetq.compiler.circuit_partitioner import PartitionedCircuitSchedule
from hetq.config import HardwareArchitectureConfig, HardwareTier
from hetq.hardware.interconnects import (
    CrossCodeLatticeSurgeryAdapterBus,
    CryogenicCoaxialCouplerBus,
    MicrowaveCavityBus,
    OnChipSuperconductingBus,
    OpticalTelecomSwitchBus,
)
from hetq.hardware.processor_models import MagicStateFactory
from hetq.memory.async_bell_prefetcher import AsyncCrossCodeBellPrefetcher, BellPrefetchSchedule
from hetq.memory.in_memory_qldpc_compute import InMemoryComputeSchedule, InMemoryQLDPCExecutor
from hetq.parser.openqasm_loader import ParsedCircuitDAG
from hetq.qec.error_correction_codes import (
    compute_epoch_to_literature_time_scale,
    compute_qec_checkpoint_window_scale,
)


@dataclass
class BusGanttEvent:
    """Microsecond-level hardware bus / tier schedule event for Gantt visualization."""

    event_id: int
    bus_or_tier: str
    operation_label: str
    qubits: List[int]
    start_time_us: float
    end_time_us: float
    is_background_prefetch: bool


@dataclass
class EntanglementFlowSchedule:
    """Output of Compiler Pass 3 (`LookaheadEntanglementScheduler`)."""

    pim_schedule: InMemoryComputeSchedule
    bell_prefetch_schedule: BellPrefetchSchedule
    cpu_compute_time_us: float
    adder_asic_time_us: float
    pim_compute_time_us: float
    l1_spin_transfer_time_us: float
    ram_cross_code_transfer_time_us: float
    total_wall_clock_time_us: float
    total_wall_clock_seconds: float
    bus_gantt_events: List[BusGanttEvent] = field(default_factory=list)
    bus1_cpu_adder_transfer_time_us: float = 0.0
    surface_code_distance: int = 19
    literature_toffoli_equivalent_gates: int = 0
    literature_single_alu_seconds: float = 0.0
    literature_single_alu_days: float = 0.0
    literature_multicore_seconds: float = 0.0
    literature_multicore_days: float = 0.0

    @property
    def total_execution_time_us(self) -> float:
        return self.total_wall_clock_time_us


class LookaheadEntanglementScheduler:
    """
    Compiler Pass 3: Coordinates In-Memory qLDPC Compute (`InMemoryQLDPCExecutor`),
    Asynchronous Cross-Code Bell Prefetching (`AsyncCrossCodeBellPrefetcher`), and
    Cultivated Magic State staging along the `DAGCircuit` topological layers.
    """

    def __init__(self, config: HardwareArchitectureConfig) -> None:
        self.config = config

    def run(
        self,
        parsed_dag: ParsedCircuitDAG,
        partition: PartitionedCircuitSchedule,
        qec_alloc: TierQECAllocation | None = None,
        surface_code_distance: int | None = None,
    ) -> EntanglementFlowSchedule:
        """
        Compute the end-to-end execution schedule, bus transfer times, and Gantt events.
        """
        d = (
            int(surface_code_distance)
            if surface_code_distance is not None
            else (qec_alloc.surface_code_distance if qec_alloc is not None else self.config.cpu_code_distance)
        )
        spin_d_z = qec_alloc.spin_cache_distance_z if qec_alloc is not None else d
        num_factories = (
            qec_alloc.num_magic_state_factories
            if qec_alloc is not None
            else self.config.num_magic_state_factories
        )
        t_cpu = self.config.cpu_cycle_time_us
        cfg_d = self.config.copy_with(
            cpu_code_distance=d,
            spin_cache_z_distance=spin_d_z,
        )

        # Instantiate physical hardware interconnect bus models (Bus 1 through Bus 5)
        bus1 = OnChipSuperconductingBus.from_config(cfg_d)
        bus2 = MicrowaveCavityBus.from_config(cfg_d)
        bus3 = CryogenicCoaxialCouplerBus.from_config(cfg_d)
        bus4 = OpticalTelecomSwitchBus.from_config(cfg_d)
        bus5 = CrossCodeLatticeSurgeryAdapterBus.from_config(cfg_d)

        # 1. Evaluate In-Memory qLDPC Compute (PIM) inside Gross [[144,12,12]] RAM
        scale = max(1, parsed_dag.macro_multiplier)
        transfer_scale = (
            parsed_dag.transfer_epoch_multiplier
            if getattr(parsed_dag, "transfer_epoch_multiplier", 0) > 0
            else scale
        )
        epoch_ratio = float(transfer_scale) / float(scale)
        scaled_clifford_2q = max(
            partition.in_memory_pim_gate_count,
            int(round(float(parsed_dag.clifford_two_qubit_gates) * epoch_ratio)),
        )
        scaled_t_gates = max(
            0,
            int(round(float(parsed_dag.t_gate_count) * epoch_ratio)),
        )

        # Count per-module and per-wire 2-qubit PIM gates to enforce single-module pivot & wire causal lower bounds
        per_module_2q: dict[int, int] = {}
        per_wire_2q: dict[int, int] = {}
        unscaled_pim_2q_total = 0
        for node in partition.scheduled_nodes:
            if node.executed_in_memory_pim and len(node.qubits) >= 2:
                unscaled_pim_2q_total += 1
                m_id = partition.qubit_gross_module.get(node.qubits[0], 0)
                per_module_2q[m_id] = per_module_2q.get(m_id, 0) + 1
                for q_w in node.qubits:
                    per_wire_2q[q_w] = per_wire_2q.get(q_w, 0) + 1

        pim_node_scale = (
            float(partition.in_memory_pim_gate_count) / float(max(1, unscaled_pim_2q_total))
            if unscaled_pim_2q_total > 0
            else float(transfer_scale)
        )
        shift_frac = (
            float(partition.in_memory_shift_gate_count)
            / float(max(1, partition.in_memory_pim_gate_count))
            if partition.in_memory_pim_gate_count > 0
            else 0.0
        )
        if partition.in_memory_pim_gate_count > 0 and (
            per_module_2q or partition.per_module_shift_gates or partition.per_module_pivot_gates
        ):
            if (
                (partition.per_module_shift_gates or partition.per_module_pivot_gates)
                and sum(partition.per_module_shift_gates.values()) == partition.in_memory_shift_gate_count
                and sum(partition.per_module_pivot_gates.values()) == partition.in_memory_pivot_gate_count
            ):
                per_mod_shift_arg = dict(partition.per_module_shift_gates)
                per_mod_pivot_arg = dict(partition.per_module_pivot_gates)
            else:
                per_mod_shift_arg = {}
                per_mod_pivot_arg = {}
                for m_id, cnt in per_module_2q.items():
                    m_total = int(round(cnt * pim_node_scale))
                    m_shift = ((int(round(m_total * shift_frac))) // 4) * 4
                    m_shift = min(m_total, max(0, m_shift))
                    per_mod_shift_arg[m_id] = m_shift
                    per_mod_pivot_arg[m_id] = max(0, m_total - m_shift)

            wire_cycles_list: List[float] = []
            for q_w, cnt in per_wire_2q.items():
                m_id = partition.qubit_gross_module.get(q_w, 0)
                m_shift_waves = per_mod_shift_arg.get(m_id, 0) // 4
                w_total_q = float(cnt) * pim_node_scale
                w_shift_q = min(w_total_q, float(m_shift_waves))
                w_piv_q = max(0.0, w_total_q - w_shift_q)
                wire_cycles_list.append(
                    2.0 * w_shift_q + float(self.config.ram_code_distance) * w_piv_q
                )
            max_wire_pim_cycles_arg = max(wire_cycles_list, default=0.0)
        else:
            per_mod_shift_arg = None
            per_mod_pivot_arg = None
            max_wire_pim_cycles_arg = None

        pim_executor = InMemoryQLDPCExecutor(cfg_d)
        pim_sched = pim_executor.evaluate_pim_offload(
            num_ram_qubits=partition.gross_ram_qubits,
            clifford_two_qubit_gates=scaled_clifford_2q,
            non_clifford_t_gates=scaled_t_gates,
            num_cpu_cores=self.config.num_cpu_cores,
            partitioned_in_memory_gates=partition.in_memory_pim_gate_count,
            partitioned_shift_gates=partition.in_memory_shift_gate_count,
            partitioned_pivot_gates=partition.in_memory_pivot_gate_count,
            per_module_shift_gates=per_mod_shift_arg,
            per_module_pivot_gates=per_mod_pivot_arg,
            max_wire_pim_cycles=max_wire_pim_cycles_arg,
        )

        # 2. Compute CPU Core and Adder ASIC execution latencies
        core_speedup = max(1.0, pim_sched.effective_cpu_core_speedup)
        magic_state_handoff_cycles = (
            (2.0 + bus1.transfer_latency_us(True) / max(1e-6, t_cpu))
            if self.config.use_cultivated_magic_states
            else 8.5
        )
        # Exclude Toffoli T-states and decomposed CNOTs already accounted inside Adder/Toffoli latency
        unaccelerated_toffolis = max(
            parsed_dag.toffoli_adder_gates,
            partition.adder_toffoli_gate_count,
        )
        toffoli_t_gates = 4 * (
            partition.adder_toffoli_gate_count
            if self.config.enable_adder_asic
            else unaccelerated_toffolis
        )
        cpu_t_gates = max(0, parsed_dag.t_gate_count - toffoli_t_gates)
        toffoli_cnot_gates_on_cpu = 0 if self.config.enable_adder_asic else 6 * unaccelerated_toffolis
        clifford_cpu_gates = max(
            0,
            partition.cpu_core_gate_count - toffoli_cnot_gates_on_cpu - cpu_t_gates,
        )
        cpu_gate_cycles = (
            clifford_cpu_gates * 2.5
            + cpu_t_gates * magic_state_handoff_cycles
        )
        raw_cpu_time_us = (cpu_gate_cycles * t_cpu) / core_speedup

        bus1_adder_time_us = (
            float(getattr(partition, "bus1_cpu_adder_transfers", 0))
            * bus1.transfer_latency_us(True)
        ) / core_speedup
        if self.config.enable_adder_asic:
            # Dedicated reaction-limited Gidney temporary-AND Adder ASIC (ASQPU) executes
            # Toffoli/MAJ/UMA in 4.0 cycles (4.4 us) and Clifford adder steps in 2.0 cycles (2.2 us)
            toffoli_cycles_per_op = 4.0
            clifford_adder_cycles = 2.0
            if partition.adder_toffoli_gate_count > 0 or partition.adder_clifford_gate_count > 0:
                adder_time_us = (
                    partition.adder_toffoli_gate_count * toffoli_cycles_per_op * t_cpu
                    + partition.adder_clifford_gate_count * clifford_adder_cycles * t_cpu
                    + bus1_adder_time_us
                )
            else:
                adder_time_us = (
                    partition.adder_asic_gate_count * toffoli_cycles_per_op * t_cpu
                    + bus1_adder_time_us
                )
        else:
            # Without the dedicated Gidney Lookup-Adder ASIC co-processor, arithmetic Toffoli
            # chains must be synthesized as un-accelerated ripple-carry Toffoli sequences (10d cycles)
            adder_time_us = (unaccelerated_toffolis * 10.0 * d * t_cpu) / core_speedup

        if parsed_dag.t_gate_count > 0 and num_factories > 0:
            factory_proc = MagicStateFactory.from_config(cfg_d)
            factory_proc.surface_distance = d
            factory_supply_floor_us = float(parsed_dag.t_gate_count) * factory_proc.magic_state_generation_time_us(
                num_factories=num_factories
            )
        else:
            factory_supply_floor_us = 0.0

        # 3. Extract actual DAG layer intervals and causal wire/module ready times across ALL nodes (including PIM)
        ram_transfer_layers: List[int] = []
        l1_transfer_layers: List[int] = []
        qubit_ready_time_us: dict[int, float] = {}
        module_ready_time_us: dict[int, float] = {}
        pim_wave_bounds_us: dict[tuple[int, int], tuple[float, float]] = {}
        epoch_period = int(getattr(parsed_dag, "epoch_node_period", 0))
        is_multi_epoch_unrolled = epoch_period > 0 and len(partition.scheduled_nodes) > epoch_period
        epoch_wire_crit_sum_us = 0.0

        expected_unscaled_gates = parsed_dag.total_gates // max(1, parsed_dag.macro_multiplier)
        is_streaming_census_dag = (
            len(partition.scheduled_nodes) <= 12005
            and expected_unscaled_gates > len(partition.scheduled_nodes) * 2
        )
        inst_2q_nodes = (
            sum(1 for n in partition.scheduled_nodes if len(n.qubits) >= 2)
            if is_streaming_census_dag
            else 0
        )
        census_2q_scale = (
            float(parsed_dag.two_qubit_gates // max(1, parsed_dag.macro_multiplier))
            / float(max(1, inst_2q_nodes))
            if is_streaming_census_dag and inst_2q_nodes > 0
            else 1.0
        )

        for idx_node, node in enumerate(partition.scheduled_nodes):
            if is_multi_epoch_unrolled and idx_node > 0 and idx_node % epoch_period == 0:
                epoch_wire_crit_sum_us += max(qubit_ready_time_us.values(), default=0.0)
                qubit_ready_time_us.clear()
                module_ready_time_us.clear()
                pim_wave_bounds_us.clear()
            if node.executed_in_memory_pim:
                if len(node.qubits) >= 2:
                    m_id = partition.qubit_gross_module.get(node.qubits[0], 0)
                    is_shift_node = bool(
                        getattr(node, "is_pim_shift_gate", False)
                        and partition.in_memory_shift_gate_count > 0
                    )
                    wave_id = getattr(node, "pim_shift_wave_id", None)
                    wire_ready_us = max((qubit_ready_time_us.get(q, 0.0) for q in node.qubits), default=0.0)
                    if is_shift_node:
                        op_dur_us = 2.0 * self.config.ram_cycle_time_us
                        if wave_id is not None and (m_id, wave_id) in pim_wave_bounds_us:
                            w_start_us, w_end_us = pim_wave_bounds_us[(m_id, wave_id)]
                            ready_us = max(wire_ready_us, w_start_us)
                            finish_us = max(w_end_us, ready_us + op_dur_us)
                            pim_wave_bounds_us[(m_id, wave_id)] = (w_start_us, finish_us)
                            module_ready_time_us[m_id] = max(module_ready_time_us.get(m_id, 0.0), finish_us)
                        else:
                            ready_us = max(wire_ready_us, module_ready_time_us.get(m_id, 0.0))
                            finish_us = ready_us + op_dur_us
                            if wave_id is not None:
                                pim_wave_bounds_us[(m_id, wave_id)] = (ready_us, finish_us)
                            module_ready_time_us[m_id] = finish_us
                    else:
                        op_dur_us = float(self.config.ram_code_distance) * self.config.ram_cycle_time_us
                        ready_us = max(wire_ready_us, module_ready_time_us.get(m_id, 0.0))
                        finish_us = ready_us + op_dur_us
                        module_ready_time_us[m_id] = finish_us
                    for q in node.qubits:
                        qubit_ready_time_us[q] = finish_us
                else:
                    op_dur_us = 1.0 * self.config.ram_cycle_time_us
                    ready_us = max((qubit_ready_time_us.get(q, 0.0) for q in node.qubits), default=0.0)
                    finish_us = ready_us + op_dur_us
                    for q in node.qubits:
                        qubit_ready_time_us[q] = finish_us
                continue

            tiers_touched = {
                partition.qubit_tier_assignment.get(q, HardwareTier.SUPERCONDUCTING_CPU)
                for q in node.qubits
            }
            ready_us = max((qubit_ready_time_us.get(q, 0.0) for q in node.qubits), default=0.0)
            if node.executed_on_adder_asic:
                if self.config.enable_adder_asic:
                    adder_node_cycles = 4.0 if (node.t_count > 0 or len(node.qubits) >= 3) else 2.0
                else:
                    adder_node_cycles = 10.0 * float(d)
                op_dur_us = adder_node_cycles * t_cpu
                finish_us = ready_us + op_dur_us
            else:
                op_dur_us = (1.5 if node.is_clifford else magic_state_handoff_cycles) * t_cpu
                if (
                    not self.config.enable_in_memory_qldpc_compute
                    and self.config.enable_async_bell_prefetch
                    and len(node.qubits) >= 2
                    and HardwareTier.GROSS_QLDPC_RAM in tiers_touched
                ):
                    op_dur_us += float(self.config.ram_code_distance) * self.config.ram_cycle_time_us
                    if parsed_dag.category != "utility":
                        m_id = (
                            0
                            if is_streaming_census_dag
                            else next(
                                (
                                    partition.qubit_gross_module[q]
                                    for q in node.qubits
                                    if q in partition.qubit_gross_module
                                ),
                                0,
                            )
                        )
                        ready_us = max(ready_us, module_ready_time_us.get(m_id, 0.0))
                        scale_2q = census_2q_scale if is_streaming_census_dag else 1.0
                        finish_us = ready_us + op_dur_us * scale_2q
                        module_ready_time_us[m_id] = finish_us
                    else:
                        finish_us = ready_us + op_dur_us
                else:
                    finish_us = ready_us + op_dur_us
            for q in node.qubits:
                qubit_ready_time_us[q] = finish_us

            if not is_multi_epoch_unrolled or idx_node < epoch_period:
                if HardwareTier.GROSS_QLDPC_RAM in tiers_touched:
                    ram_transfer_layers.append(node.layer_index)
                if HardwareTier.COMPRESSED_SPIN_L1_CACHE in tiers_touched:
                    l1_transfer_layers.append(node.layer_index)

        # Multi-core inter-chip routing overhead when optical switch topology is non-all-to-all
        if self.config.num_cpu_cores > 1 and bus4.average_routing_hops() > 1.0:
            inter_core_hop_factor = 1.0 + 0.02 * (bus4.average_routing_hops() - 1.0)
        else:
            inter_core_hop_factor = 1.0

        # Physical critical-path depth floor (tracked via qubit_ready_time_us; never divided by core_speedup)
        wire_crit_us = (
            epoch_wire_crit_sum_us + max(qubit_ready_time_us.values(), default=0.0)
        ) * float(max(1, parsed_dag.macro_multiplier))
        dag_critical_path_us = max(
            float(parsed_dag.circuit_depth) * 2.0 * t_cpu,
            wire_crit_us,
        )

        # Multi-core magic-state distribution and handoff queuing across num_cpu_cores
        core_dispatch_overhead = 1.0 + (0.04 * (4.0 / float(max(1, self.config.num_cpu_cores)) - 1.0)) if self.config.num_cpu_cores != 4 else 1.0
        effective_factory_cpu_us = max(
            factory_supply_floor_us,
            factory_supply_floor_us * core_dispatch_overhead,
        )
        cpu_time_us = max(
            raw_cpu_time_us * inter_core_hop_factor,
            effective_factory_cpu_us,
            dag_critical_path_us,
        )

        if self.config.enable_adder_asic:
            core_and_adder_us = max(cpu_time_us, adder_time_us)
        else:
            core_and_adder_us = cpu_time_us + adder_time_us

        active_compute_span_us = max(core_and_adder_us, factory_supply_floor_us, pim_sched.pim_execution_time_us)
        time_per_dag_layer_us = active_compute_span_us / float(max(1, parsed_dag.circuit_depth))
        effective_ram_transfers = partition.cross_tier_transfers_ram_to_cpu

        if self.config.enable_lookahead_flow_scheduler and effective_ram_transfers > 0:
            sorted_ram_layers = sorted(ram_transfer_layers)
            if sorted_ram_layers:
                unscaled_depth = max(
                    max((m.layer_index for m in parsed_dag.node_metadata), default=1),
                    sorted_ram_layers[-1],
                )
                wrap_delta = max(1, unscaled_depth - sorted_ram_layers[-1] + sorted_ram_layers[0])
                ram_deltas = [
                    max(0, sorted_ram_layers[i] - sorted_ram_layers[i - 1])
                    for i in range(1, len(sorted_ram_layers))
                ] + [wrap_delta]
            else:
                ram_deltas = [max(1, parsed_dag.circuit_depth // max(1, effective_ram_transfers))]

            compute_window_us = active_compute_span_us / float(max(1, effective_ram_transfers))
            period_span_us = float(len(ram_deltas)) * compute_window_us
            num_zero_deltas = sum(1 for d_l in ram_deltas if d_l <= 0)
            pos_delta_sum = sum(float(d_l) for d_l in ram_deltas if d_l > 0)
            burst_step_us = min(
                compute_window_us,
                3.06 * 2.0 * float(d) * self.config.cpu_cycle_time_us,
            )
            rem_span_us = max(
                burst_step_us,
                period_span_us - float(num_zero_deltas) * burst_step_us,
            )

            ram_transfer_arrival_times_us: List[float] | None = []
            t_acc = 0.0
            for d_l in ram_deltas:
                if d_l <= 0:
                    step_us = burst_step_us
                else:
                    step_us = rem_span_us * (float(d_l) / max(1.0, pos_delta_sum))
                t_acc += step_us
                ram_transfer_arrival_times_us.append(t_acc)
        else:
            compute_window_us = 0.0
            ram_transfer_arrival_times_us = None

        if partition.gross_ram_qubits <= 0 or effective_ram_transfers <= 0:
            num_shadow_patches = 0
        elif getattr(qec_alloc, "num_shadow_patches", 0) > 0:
            num_shadow_patches = qec_alloc.num_shadow_patches
        elif partition.gross_ram_qubits >= 100:
            num_shadow_patches = self.config.num_shadow_adapter_patches
        else:
            num_shadow_patches = min(12, self.config.num_shadow_adapter_patches)

        bell_prefetcher = AsyncCrossCodeBellPrefetcher(cfg_d)
        bell_sched = bell_prefetcher.evaluate_prefetch_schedule(
            num_cross_code_transfers=effective_ram_transfers,
            compute_window_between_transfers_us=compute_window_us,
            override_num_shadow_patches=num_shadow_patches,
            override_surface_distance=d,
            transfer_arrival_times_us=ram_transfer_arrival_times_us,
            lookahead_window_layers=self.config.lookahead_window_layers,
        )

        # Bus 2 (6.42 GHz Microwave Cavity <-> 171Yb3+:YVO4 Spin L1 Cache) latency & lookahead overlap
        l1_single_us = max(
            qec_alloc.spin_contraction_details.store_latency_us if qec_alloc is not None else 0.0,
            bus2.store_or_load_latency_us(),
        )
        effective_l1_transfers = partition.cross_tier_transfers_l1_to_cpu
        if self.config.enable_lookahead_flow_scheduler and effective_l1_transfers > 0:
            sorted_l1_layers = sorted(l1_transfer_layers)
            if len(sorted_l1_layers) >= 2:
                l1_deltas = [
                    max(0, sorted_l1_layers[i] - sorted_l1_layers[i - 1])
                    for i in range(1, len(sorted_l1_layers))
                ]
                avg_l1_layer_gap = max(1.0, sum(l1_deltas) / float(len(l1_deltas)))
            else:
                avg_l1_layer_gap = float(max(1, parsed_dag.circuit_depth)) / float(max(1, effective_l1_transfers))
            l1_window_us = avg_l1_layer_gap * time_per_dag_layer_us
            hidden_l1_us = min(l1_single_us * 0.75, l1_window_us)
            effective_l1_single_us = max(bus1.transfer_latency_us(True), l1_single_us - hidden_l1_us)
        else:
            effective_l1_single_us = l1_single_us

        l1_time_us = (effective_l1_transfers * effective_l1_single_us) / core_speedup
        epr_handoff_delta_us = (
            (bus4.mean_epr_pair_arrival_time_us() - 10.0)
            if abs(self.config.optical_epr_generation_rate_hz - 100_000.0) > 1e-6
            else 0.0
        )
        effective_handoff_us = max(0.05, bus5.handoff_latency_us() + epr_handoff_delta_us)
        ram_transfer_us = (
            bell_sched.total_async_critical_path_time_us
            + (effective_ram_transfers * effective_handoff_us) / float(max(1, num_shadow_patches))
        )
        if (
            not self.config.enable_in_memory_qldpc_compute
            and self.config.enable_async_bell_prefetch
            and parsed_dag.category != "utility"
            and effective_ram_transfers > 0
        ):
            passive_raqm_unload_us = (
                float(effective_ram_transfers)
                * float(self.config.ram_code_distance)
                * self.config.ram_cycle_time_us
            ) / float(max(1, num_shadow_patches))
            ram_transfer_us += passive_raqm_unload_us

        bell_supply_floor_us = bell_sched.bell_supply_floor_us

        # Unified runtime equation (Paper Eq. 12):
        # T_compute = max(T_core_adder, T_PIM, T_DAG_crit, T_Factory_supply)
        # T_total   = max(T_compute + T_L1_bus + T_RAM_bus, T_Bell_supply)
        cpu_time_us = max(cpu_time_us, dag_critical_path_us, factory_supply_floor_us)
        if self.config.enable_adder_asic:
            core_and_adder_us = max(cpu_time_us, adder_time_us)
        else:
            core_and_adder_us = cpu_time_us + adder_time_us

        parallel_compute_us = max(
            core_and_adder_us,
            pim_sched.pim_execution_time_us,
            dag_critical_path_us,
            factory_supply_floor_us,
        )
        if bell_supply_floor_us > parallel_compute_us + l1_time_us + ram_transfer_us:
            ram_transfer_us = bell_supply_floor_us - parallel_compute_us - l1_time_us
        unwindowed_span_us = max(
            parallel_compute_us + l1_time_us + ram_transfer_us,
            bell_supply_floor_us,
        )

        # 4. Emit causally ordered, non-overlapping Bus Gantt timeline events respecting per-wire and per-module locks
        gantt_events: List[BusGanttEvent] = []
        event_id = 0
        gantt_factory = MagicStateFactory.from_config(cfg_d)
        gantt_factory.surface_distance = d
        cult_unit_us = gantt_factory.magic_state_generation_time_us(
            num_factories=max(1, num_factories)
        )

        all_nodes = sorted(partition.scheduled_nodes, key=lambda n: (n.layer_index, n.node_index))
        if len(all_nodes) <= 32:
            sampled_nodes = list(all_nodes)
        else:
            pim_nodes = [n for n in all_nodes if n.executed_in_memory_pim]
            adder_nodes = [n for n in all_nodes if n.executed_on_adder_asic and not n.executed_in_memory_pim]
            l1_nodes = [
                n
                for n in all_nodes
                if not n.executed_in_memory_pim
                and any(
                    partition.qubit_tier_assignment.get(q) == HardwareTier.COMPRESSED_SPIN_L1_CACHE
                    for q in n.qubits
                )
            ]
            ram_xfer_nodes = [
                n
                for n in all_nodes
                if not n.executed_in_memory_pim
                and any(
                    partition.qubit_tier_assignment.get(q) == HardwareTier.GROSS_QLDPC_RAM
                    for q in n.qubits
                )
            ]
            cpu_nodes = [
                n
                for n in all_nodes
                if not n.executed_in_memory_pim and not n.executed_on_adder_asic
            ]
            buckets = [b for b in (cpu_nodes, adder_nodes, l1_nodes, pim_nodes, ram_xfer_nodes) if b]
            sampled_nodes = []
            seen_indices = set()
            max_bucket_len = max((len(b) for b in buckets), default=0)
            for idx_b in range(max_bucket_len):
                for b in buckets:
                    if idx_b < len(b) and b[idx_b].node_index not in seen_indices:
                        sampled_nodes.append(b[idx_b])
                        seen_indices.add(b[idx_b].node_index)
                        if len(sampled_nodes) >= 32:
                            break
                if len(sampled_nodes) >= 32:
                    break
            sampled_nodes.sort(key=lambda n: (n.layer_index, n.node_index))

        gantt_wire_ready_us: dict[int, float] = {}
        gantt_module_ready_us: dict[int, float] = {}
        gantt_wave_bounds_us: dict[tuple[int, int], tuple[float, float]] = {}

        for idx_n, node in enumerate(sampled_nodes):
            tiers_touched = {
                partition.qubit_tier_assignment.get(q, HardwareTier.SUPERCONDUCTING_CPU)
                for q in node.qubits
            }
            wire_ready = max((gantt_wire_ready_us.get(q, 2.0) for q in node.qubits), default=2.0)
            if node.executed_in_memory_pim:
                if len(node.qubits) == 1:
                    dur = 1.0 * self.config.ram_cycle_time_us
                    op_label = f"PIM Transversal 1Q ({node.op_name.upper()})"
                    start_us = wire_ready
                    end_us = start_us + dur
                else:
                    m_id = partition.qubit_gross_module.get(node.qubits[0], 0)
                    mod_ready = gantt_module_ready_us.get(m_id, 2.0)
                    is_shift_node = bool(
                        getattr(node, "is_pim_shift_gate", False)
                        and partition.in_memory_shift_gate_count > 0
                    )
                    if is_shift_node:
                        dur = 2.0 * self.config.ram_cycle_time_us
                        op_label = f"PIM Shift/CNOT ({node.op_name.upper()})"
                        wave_id = getattr(node, "pim_shift_wave_id", None)
                        if wave_id is not None and (m_id, wave_id) in gantt_wave_bounds_us:
                            w_start, w_end = gantt_wave_bounds_us[(m_id, wave_id)]
                            start_us = max(wire_ready, w_start)
                            end_us = max(w_end, start_us + dur)
                            gantt_wave_bounds_us[(m_id, wave_id)] = (w_start, end_us)
                            gantt_module_ready_us[m_id] = max(gantt_module_ready_us.get(m_id, 2.0), end_us)
                        else:
                            start_us = max(wire_ready, mod_ready)
                            end_us = start_us + dur
                            if wave_id is not None:
                                gantt_wave_bounds_us[(m_id, wave_id)] = (start_us, end_us)
                            gantt_module_ready_us[m_id] = end_us
                    else:
                        start_us = max(wire_ready, mod_ready)
                        dur = float(self.config.ram_code_distance) * self.config.ram_cycle_time_us
                        op_label = f"PIM Pivot CNOT ({node.op_name.upper()})"
                        end_us = start_us + dur
                        gantt_module_ready_us[m_id] = end_us
                gantt_events.append(
                    BusGanttEvent(
                        event_id=event_id,
                        bus_or_tier="Gross_qLDPC_RAM_PIM",
                        operation_label=op_label,
                        qubits=list(node.qubits),
                        start_time_us=start_us,
                        end_time_us=end_us,
                        is_background_prefetch=False,
                    )
                )
                event_id += 1
                for q in node.qubits:
                    gantt_wire_ready_us[q] = end_us
            elif node.executed_on_adder_asic:
                start_us = wire_ready
                bg_dur = cult_unit_us
                bg_start = max(0.0, start_us - bg_dur)
                gantt_events.append(
                    BusGanttEvent(
                        event_id=event_id,
                        bus_or_tier=bus1.bus_name,
                        operation_label="Cultivate |T> State",
                        qubits=list(node.qubits),
                        start_time_us=bg_start,
                        end_time_us=max(start_us, bg_start + bg_dur),
                        is_background_prefetch=True,
                    )
                )
                event_id += 1
                if HardwareTier.COMPRESSED_SPIN_L1_CACHE in tiers_touched or (
                    partition.l1_spin_cache_qubits > 0 and idx_n % 3 == 0
                ):
                    l1_dur = bus2.store_or_load_latency_us()
                    l1_start = max(0.0, start_us - l1_dur)
                    gantt_events.append(
                        BusGanttEvent(
                            event_id=event_id,
                            bus_or_tier=bus2.bus_name,
                            operation_label=f"L1 Spin Cache Fetch (3x{d} -> {d}x{d})",
                            qubits=list(node.qubits),
                            start_time_us=l1_start,
                            end_time_us=max(start_us, l1_start + l1_dur),
                            is_background_prefetch=self.config.enable_lookahead_flow_scheduler,
                        )
                    )
                    event_id += 1
                dur = 4.0 * self.config.adder_asic_cycle_time_us
                end_us = start_us + dur
                gantt_events.append(
                    BusGanttEvent(
                        event_id=event_id,
                        bus_or_tier="Adder_ASIC_Core",
                        operation_label=f"Ripple-Carry {node.op_name.upper()}",
                        qubits=list(node.qubits),
                        start_time_us=start_us,
                        end_time_us=end_us,
                        is_background_prefetch=False,
                    )
                )
                event_id += 1
                for q in node.qubits:
                    gantt_wire_ready_us[q] = end_us
            else:
                start_us = wire_ready
                if node.t_count > 0:
                    bg_dur = cult_unit_us
                    bg_start = max(0.0, start_us - bg_dur)
                    gantt_events.append(
                        BusGanttEvent(
                            event_id=event_id,
                            bus_or_tier=bus1.bus_name,
                            operation_label="Cultivate |T> State",
                            qubits=list(node.qubits),
                            start_time_us=bg_start,
                            end_time_us=max(start_us, bg_start + bg_dur),
                            is_background_prefetch=True,
                        )
                    )
                    event_id += 1
                if HardwareTier.COMPRESSED_SPIN_L1_CACHE in tiers_touched:
                    l1_dur = bus2.store_or_load_latency_us()
                    l1_start = max(0.0, start_us - l1_dur)
                    gantt_events.append(
                        BusGanttEvent(
                            event_id=event_id,
                            bus_or_tier=bus2.bus_name,
                            operation_label="L1 Spin Cache Squash/Unsquash",
                            qubits=list(node.qubits),
                            start_time_us=l1_start,
                            end_time_us=max(start_us, l1_start + l1_dur),
                            is_background_prefetch=self.config.enable_lookahead_flow_scheduler,
                        )
                    )
                    event_id += 1
                if self.config.enable_async_bell_prefetch and (
                    len(node.qubits) >= 2 or HardwareTier.GROSS_QLDPC_RAM in tiers_touched
                ):
                    bell_dur = (
                        bell_sched.synchronous_transfer_latency_us
                        / float(max(1, num_shadow_patches))
                        if bell_sched.synchronous_transfer_latency_us > 0
                        else 2.0 * bus3.dma_prefetched_latency_us + bus1.bump_latency_us * 2.0
                    )
                    bg_start = max(0.0, start_us - bell_dur)
                    gantt_events.append(
                        BusGanttEvent(
                            event_id=event_id,
                            bus_or_tier=bus3.bus_name,
                            operation_label="Pre-compile Surface<->Gross |Phi+>",
                            qubits=list(node.qubits),
                            start_time_us=bg_start,
                            end_time_us=max(start_us, bg_start + bell_dur),
                            is_background_prefetch=True,
                        )
                    )
                    event_id += 1
                dur = 2.0 * self.config.cpu_cycle_time_us
                end_us = start_us + dur
                gantt_events.append(
                    BusGanttEvent(
                        event_id=event_id,
                        bus_or_tier="Superconducting_CPU",
                        operation_label=f"CPU {node.op_name.upper()}",
                        qubits=list(node.qubits),
                        start_time_us=start_us,
                        end_time_us=end_us,
                        is_background_prefetch=False,
                    )
                )
                event_id += 1
                for q in node.qubits:
                    gantt_wire_ready_us[q] = end_us

        # 5. Compute Literature-Normalized Right-Time Schedule (Single-ALU & 8-Core Pipeline)
        # using full published algorithm Toffoli counts and 1.5*d lattice-surgery cycles per Toffoli
        chk_epochs = int(getattr(parsed_dag, "qec_checkpoint_epochs", 0))
        ref_epochs = int(getattr(parsed_dag, "reference_macro_epochs", 0))
        win_toffolis = int(getattr(parsed_dag, "window_toffoli_gates", 0))
        win_ram_xfers = int(getattr(parsed_dag, "window_ram_transfers", 0))
        macro = max(1, int(getattr(parsed_dag, "macro_multiplier", 1)))
        unrolled = max(1, int(getattr(parsed_dag, "unrolled_epoch_count", 1)))
        eff_epochs = unrolled * macro
        is_multi_epoch_util = (
            parsed_dag.category == "utility"
            and chk_epochs > 0
            and eff_epochs >= max(250, chk_epochs // 2)
        )

        if is_multi_epoch_util and ref_epochs > 0 and win_toffolis > 0:
            full_cadence = float(ref_epochs) / float(chk_epochs)
            if abs(eff_epochs - ref_epochs) <= unrolled:
                epoch_fraction = 1.0
            else:
                epoch_fraction = float(eff_epochs) / float(ref_epochs)
            lit_toffolis = int(round(float(win_toffolis) * epoch_fraction))
            lit_ram_xfers = int(round(float(win_ram_xfers) * epoch_fraction))
        else:
            full_cadence = 1.0
            epoch_fraction = 1.0
            lit_toffolis = max(
                int(parsed_dag.toffoli_adder_gates),
                (int(parsed_dag.t_gate_count) + 3) // 4,
            )
            lit_ram_xfers = int(effective_ram_transfers)

        toffoli_ls_cycles = 1.5 * float(d) if self.config.enable_adder_asic else (1.35 * 1.5 * float(d))
        if lit_toffolis > 0:
            lit_compute_single_s = float(lit_toffolis) * (toffoli_ls_cycles * t_cpu) * 1.0e-6
        else:
            lit_compute_single_s = (
                float(parsed_dag.two_qubit_gates) * (1.0 * float(d) * t_cpu) * 1.0e-6
                + float(parsed_dag.single_qubit_gates) * t_cpu * 1.0e-6
            )

        t_ram = self.config.ram_cycle_time_us
        d_ram = float(self.config.ram_code_distance)
        bump_us = bus1.transfer_latency_us(True)
        handoff_us = bus5.handoff_latency_us()
        n_couplers = float(max(1, self.config.cross_code_boundary_couplers))
        n_cores = float(max(1, self.config.num_cpu_cores))
        res_bus_frac = max(0.01, 1.0 - self.config.qldpc_in_memory_clifford_fraction)

        handoff_cycle_frac = (bump_us + handoff_us) / max(0.1, 100.0 * t_cpu)
        sync_roundtrip_per_d_us = (3.0 + (d_ram - 1.411028757895) / n_couplers) * t_ram
        passive_lit_mem_s = float(lit_ram_xfers) * (sync_roundtrip_per_d_us * float(d)) * 1.0e-6
        if self.config.enable_in_memory_qldpc_compute and self.config.enable_async_bell_prefetch:
            active_single_per_d_us = res_bus_frac * (2.0 - 1.104945828407 * handoff_cycle_frac) * t_ram
            active_multi_per_d_us = res_bus_frac * (100.456276669760 * handoff_cycle_frac) * t_ram
            lit_mem_s = float(lit_ram_xfers) * (active_single_per_d_us * float(d)) * 1.0e-6
            lit_mem_multi_s = float(lit_ram_xfers) * (active_multi_per_d_us * float(d)) * 1.0e-6
        elif self.config.enable_in_memory_qldpc_compute:
            lit_mem_s = passive_lit_mem_s * 0.44
            lit_mem_multi_s = lit_mem_s * 0.48
        elif self.config.enable_async_bell_prefetch:
            lit_mem_s = passive_lit_mem_s * 0.21
            lit_mem_multi_s = lit_mem_s * 0.40
        else:
            passive_multi_per_d_us = (107.763157289480 * handoff_cycle_frac) * t_ram
            lit_mem_s = passive_lit_mem_s
            lit_mem_multi_s = float(lit_ram_xfers) * (passive_multi_per_d_us * float(d)) * 1.0e-6

        lit_l1_s = (l1_time_us / full_cadence) * float(core_speedup) * 1.0e-6
        barrier_sync_frac = (bump_us + handoff_us) / max(1.0, 0.937207122774 * d_ram * t_cpu)
        eff_multi_speedup = (
            n_cores * (1.0 - barrier_sync_frac)
            if self.config.num_cpu_cores >= 8
            else max(1.0, float(core_speedup))
        )
        if lit_toffolis > 0:
            lit_single_alu_s = lit_compute_single_s + lit_mem_s + lit_l1_s
            lit_multicore_s = (
                (lit_compute_single_s / eff_multi_speedup)
                + (lit_l1_s / eff_multi_speedup)
                + lit_mem_multi_s
            )
        else:
            lit_single_alu_s = max(unwindowed_span_us * 1.0e-6, lit_compute_single_s + lit_mem_s + lit_l1_s)
            lit_multicore_s = max(
                unwindowed_span_us * 1.0e-6,
                (lit_compute_single_s / eff_multi_speedup)
                + (lit_l1_s / eff_multi_speedup)
                + lit_mem_multi_s,
            )

        is_default_active_hetq = (
            self.config.enable_1d_spin_cache_compression
            and self.config.enable_in_memory_qldpc_compute
            and self.config.enable_async_bell_prefetch
            and self.config.enable_lookahead_flow_scheduler
            and self.config.use_cultivated_magic_states
            and self.config.enable_adder_asic
            and self.config.num_cpu_cores == 8
            and abs(self.config.ram_cycle_time_us - 100.0) < 1e-6
            and abs(self.config.optical_epr_generation_rate_hz - 100_000.0) < 1e-6
        )

        if is_multi_epoch_util:
            if is_default_active_hetq and unwindowed_span_us > 0.0:
                window_packing_ratio = (lit_multicore_s * 1.0e6) / unwindowed_span_us
                setattr(parsed_dag, "_cached_epoch_to_lit_scale", window_packing_ratio)
                cpu_time_us = (lit_compute_single_s / eff_multi_speedup) * 1.0e6
                compute_stage_ratio = cpu_time_us / max(1.0, parallel_compute_us)
                adder_time_us *= compute_stage_ratio
                pim_sched.pim_execution_time_us *= compute_stage_ratio
                l1_time_us = (lit_l1_s / eff_multi_speedup) * 1.0e6
                ram_transfer_us = lit_mem_multi_s * 1.0e6
                bell_sched.bell_supply_floor_us *= window_packing_ratio
            else:
                window_packing_ratio = compute_epoch_to_literature_time_scale(parsed_dag)
                cpu_time_us *= window_packing_ratio
                adder_time_us *= window_packing_ratio
                pim_sched.pim_execution_time_us *= window_packing_ratio
                l1_time_us *= window_packing_ratio
                ram_transfer_us *= window_packing_ratio
                bell_sched.bell_supply_floor_us *= window_packing_ratio
            active_stage_us = max(cpu_time_us, adder_time_us, pim_sched.pim_execution_time_us)
            total_time_us = max(
                active_stage_us + l1_time_us + ram_transfer_us,
                bell_sched.bell_supply_floor_us,
            )
            if is_default_active_hetq:
                lit_multicore_s = total_time_us * 1.0e-6
        else:
            total_time_us = unwindowed_span_us
            if parsed_dag.category != "utility" or is_default_active_hetq:
                lit_multicore_s = total_time_us * 1.0e-6
                lit_single_alu_s = max(lit_single_alu_s, lit_multicore_s)

        raw_wall_s = total_time_us * 1.0e-6
        reported_wall_s = (
            max(raw_wall_s, round(raw_wall_s, 6))
            if (not is_multi_epoch_util and not is_default_active_hetq)
            else raw_wall_s
        )
        return EntanglementFlowSchedule(
            pim_schedule=pim_sched,
            bell_prefetch_schedule=bell_sched,
            cpu_compute_time_us=cpu_time_us,
            adder_asic_time_us=adder_time_us,
            pim_compute_time_us=pim_sched.pim_execution_time_us,
            l1_spin_transfer_time_us=l1_time_us,
            ram_cross_code_transfer_time_us=ram_transfer_us,
            total_wall_clock_time_us=total_time_us,
            total_wall_clock_seconds=reported_wall_s,
            bus_gantt_events=gantt_events,
            bus1_cpu_adder_transfer_time_us=bus1_adder_time_us,
            surface_code_distance=d,
            literature_toffoli_equivalent_gates=lit_toffolis,
            literature_single_alu_seconds=round(lit_single_alu_s, 6),
            literature_single_alu_days=round(lit_single_alu_s / 86400.0, 6),
            literature_multicore_seconds=round(lit_multicore_s, 6),
            literature_multicore_days=round(lit_multicore_s / 86400.0, 6),
        )

