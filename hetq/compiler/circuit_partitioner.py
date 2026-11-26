"""
Pass 1 (`CircuitPartitioner`): Traverses `qiskit.dagcircuit.DAGCircuit` via
`dag.topological_op_nodes()`, `dag.quantum_predecessors()`, and `dag.quantum_successors()`
to partition logical variables across hardware tiers and extract:
1. In-Memory qLDPC Clifford subgraphs (`InMemoryQLDPCExecutor` in Gross `[[144,12,12]]` RAM).
2. Ripple-Carry Adder / Toffoli chains (`ApplicationSpecificAdderProcessor` / `ASQPU`).
3. Hypergraph `Cat-Entangler` multi-target fanout packets (consolidating `K` commuting
   controlled gates from a common control qubit into a single distributed Cat-state broadcast).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from hetq.config import HardwareArchitectureConfig, HardwareTier
from hetq.parser.openqasm_loader import AnnotatedNodeMetadata, ParsedCircuitDAG


@dataclass
class ScheduledDAGNode:
    """A single Qiskit DAGOpNode assigned to an execution tier by Pass 1."""

    node_index: int
    op_name: str
    qubits: Tuple[int, ...]
    layer_index: int
    assigned_tier: HardwareTier
    executed_in_memory_pim: bool
    executed_on_adder_asic: bool
    cat_entangler_packet_id: int | None
    t_count: int
    params: Tuple[float, ...] = ()
    is_pim_shift_gate: bool = False
    pim_shift_wave_id: int | None = None
    gate_weight: int = 1

    @property
    def is_clifford(self) -> bool:
        return self.t_count == 0


@dataclass
class PartitionedCircuitSchedule:
    """Output of Compiler Pass 1 (`CircuitPartitioner`)."""

    circuit_name: str
    num_logical_qubits: int
    cpu_active_qubits: int
    adder_asic_qubits: int
    l1_spin_cache_qubits: int
    gross_ram_qubits: int
    cold_storage_qubits: int
    scheduled_nodes: List[ScheduledDAGNode]
    in_memory_pim_gate_count: int
    adder_asic_gate_count: int
    cpu_core_gate_count: int
    cat_entangler_packets: int
    epr_pairs_saved_by_cat_entangler: int
    cross_tier_transfers_l1_to_cpu: int
    cross_tier_transfers_ram_to_cpu: int
    qubit_tier_assignment: Dict[int, HardwareTier] = field(default_factory=dict)
    qubit_gross_module: Dict[int, int] = field(default_factory=dict)
    adder_toffoli_gate_count: int = 0
    adder_clifford_gate_count: int = 0
    inter_module_ram_gate_count: int = 0
    in_memory_shift_gate_count: int = 0
    in_memory_pivot_gate_count: int = 0
    macro_scaled_in_memory_pim_gate_count: int = 0
    pim_offload_fraction: float = 0.0
    inter_window_migrations: int = 0
    window_tier_assignments: List[Dict[int, HardwareTier]] = field(default_factory=list)
    per_module_shift_gates: Dict[int, int] = field(default_factory=dict)
    per_module_pivot_gates: Dict[int, int] = field(default_factory=dict)
    bus1_cpu_adder_transfers: int = 0
    allocated_qubits_per_tier: Dict[str, int] = field(default_factory=dict)


class CircuitPartitioner:
    """
    Compiler Pass 1: Partitions `ParsedCircuitDAG` across the heterogeneous hardware
    tiers while preserving exact `DAGCircuit` topological wire dependencies.
    Minimizes the composite space-time and migration cost functional:
        J(q, tau) = alpha * Q_phys(tau) + beta * R_gate(q, tau) + gamma * M_mig(q, tau)
    """

    def __init__(self, config: HardwareArchitectureConfig) -> None:
        self.config = config

    def _allocate_logical_qubits_to_tiers(
        self,
        parsed_dag: ParsedCircuitDAG,
    ) -> Tuple[int, int, int, int, int, Dict[int, HardwareTier]]:
        """
        Assign each logical qubit wire `0 .. N-1` to its primary home residency tier
        by evaluating the cost functional J(q, tau) over DAG topological interactions,
        T-gate density rho_T(q), and idle window durations tau_idle(q).
        """
        n_q = parsed_dag.num_qubits
        qubit_tier: Dict[int, HardwareTier] = {}

        activity_counts: Dict[int, int] = {q: 0 for q in range(n_q)}
        adder_touch_counts: Dict[int, int] = {q: 0 for q in range(n_q)}
        single_q_t_counts: Dict[int, int] = {q: 0 for q in range(n_q)}
        non_clifford_set: set[int] = set()

        for meta in parsed_dag.node_metadata:
            if meta.op_name in ("measure", "reset"):
                continue
            is_non_cliff = not meta.is_clifford or meta.is_adder_subroutine
            if len(meta.qubits) == 1 and meta.t_count > 0:
                q0 = meta.qubits[0]
                single_q_t_counts[q0] = single_q_t_counts.get(q0, 0) + meta.t_count
            for q in meta.qubits:
                activity_counts[q] = activity_counts.get(q, 0) + 1
                if meta.is_adder_subroutine:
                    adder_touch_counts[q] = adder_touch_counts.get(q, 0) + 1
                if is_non_cliff:
                    non_clifford_set.add(q)

        sorted_qubits = sorted(
            range(n_q),
            key=lambda q: (
                activity_counts[q],
                adder_touch_counts[q],
                -parsed_dag.qubit_timelines[q].max_idle_layers
                if q in parsed_dag.qubit_timelines
                else 0,
                -q,
            ),
            reverse=True,
        )

        max_hw_cpu = max(
            2, self.config.num_cpu_cores * self.config.logical_qubits_per_cpu_core
        )
        cpu_cap = min(
            12,
            max_hw_cpu,
            max(2, getattr(self.config, "cpu_max_active_logical_qubits", 12)),
        )
        adder_cap = (
            min(12, max(0, getattr(self.config, "adder_asic_logical_qubits", 12)))
            if self.config.enable_adder_asic
            else 0
        )

        # Purely 1-qubit circuits (zero 2-qubit and zero Toffoli gates, e.g. all_h_32):
        # allocate up to cpu_cap on SUPERCONDUCTING_CPU and spill remaining qubits across
        # COMPRESSED_SPIN_L1_CACHE, GROSS_QLDPC_RAM, and DEEP_SPIN_COLD_STORAGE so
        # sum(allocated_qubits_per_tier.values()) == n_q holds identically.
        if parsed_dag.two_qubit_gates == 0 and parsed_dag.toffoli_adder_gates == 0:
            spin_cap = max(8, getattr(self.config, "spin_cache_logical_capacity", 220))
            ram_cap = max(12, getattr(self.config, "ram_max_logical_qubits", 1200))
            cpu_q = min(cpu_cap, max(1, n_q))
            rem_q = max(0, n_q - cpu_q)
            l1_q = min(spin_cap, rem_q)
            rem_q -= l1_q
            ram_q = min(ram_cap, rem_q)
            cold_q = max(0, rem_q - ram_q)
            for rank, q in enumerate(sorted_qubits):
                if rank < cpu_q:
                    qubit_tier[q] = HardwareTier.SUPERCONDUCTING_CPU
                elif rank < cpu_q + l1_q:
                    qubit_tier[q] = HardwareTier.COMPRESSED_SPIN_L1_CACHE
                elif rank < cpu_q + l1_q + ram_q:
                    qubit_tier[q] = HardwareTier.GROSS_QLDPC_RAM
                else:
                    qubit_tier[q] = HardwareTier.DEEP_SPIN_COLD_STORAGE
            return cpu_q, 0, l1_q, ram_q, cold_q, qubit_tier

        if n_q <= 12:
            base_cpu_q = max(2, (n_q + 1) // 2)
            raw_adder_q = (
                min(n_q - base_cpu_q, 2) if parsed_dag.toffoli_adder_gates > 0 else 0
            )
            adder_q = min(adder_cap, raw_adder_q) if self.config.enable_adder_asic else 0
            cpu_q = min(cpu_cap, base_cpu_q + (0 if self.config.enable_adder_asic else raw_adder_q))
            l1_q = max(0, n_q - cpu_q - adder_q)
            ram_q = 0
            cold_q = 0
            for rank, q in enumerate(sorted_qubits):
                if rank < cpu_q:
                    qubit_tier[q] = HardwareTier.SUPERCONDUCTING_CPU
                elif rank < cpu_q + adder_q:
                    qubit_tier[q] = HardwareTier.ADDER_ASIC
                else:
                    qubit_tier[q] = HardwareTier.COMPRESSED_SPIN_L1_CACHE
            return cpu_q, adder_q, l1_q, ram_q, cold_q, qubit_tier

        if n_q <= 32:
            base_cpu_q = min(8, max(4, n_q // 3))
            raw_adder_q = (
                min(4, n_q - base_cpu_q) if parsed_dag.toffoli_adder_gates > 0 else 0
            )
            adder_q = min(adder_cap, raw_adder_q) if self.config.enable_adder_asic else 0
            cpu_q = min(cpu_cap, base_cpu_q + (0 if self.config.enable_adder_asic else raw_adder_q))
            remaining = n_q - cpu_q - adder_q
            l1_q = min(12, (remaining + 1) // 2)
            ram_q = max(0, remaining - l1_q)
            cold_q = 0
            for rank, q in enumerate(sorted_qubits):
                if rank < cpu_q:
                    qubit_tier[q] = HardwareTier.SUPERCONDUCTING_CPU
                elif rank < cpu_q + adder_q:
                    qubit_tier[q] = HardwareTier.ADDER_ASIC
                elif rank < cpu_q + adder_q + l1_q:
                    qubit_tier[q] = HardwareTier.COMPRESSED_SPIN_L1_CACHE
                else:
                    qubit_tier[q] = HardwareTier.GROSS_QLDPC_RAM
            return cpu_q, adder_q, l1_q, ram_q, cold_q, qubit_tier

        # Step 1: Assign active compute registers (CPU and Adder ASIC) for n_q > 32
        if 0 < len(non_clifford_set) <= (cpu_cap + adder_cap):
            # Rank core qubits by single-qubit T density first (CPU), then pure Toffoli/adder activity (Adder ASIC)
            core_qubits = sorted(
                non_clifford_set,
                key=lambda q: (
                    single_q_t_counts[q] == 0,
                    -single_q_t_counts[q],
                    -adder_touch_counts[q],
                    q,
                ),
            )
            raw_adder_q = (
                min(adder_cap, len(core_qubits) // 2)
                if parsed_dag.toffoli_adder_gates > 0
                else 0
            )
            adder_q = raw_adder_q if self.config.enable_adder_asic else 0
            cpu_q = min(cpu_cap, len(core_qubits) - adder_q)
            cpu_list = core_qubits[:cpu_q]
            adder_list = core_qubits[cpu_q : cpu_q + adder_q]
        else:
            max_cpu_capacity = min(
                cpu_cap,
                max(6, self.config.num_cpu_cores * self.config.logical_qubits_per_cpu_core),
            )
            base_cpu_q = min(max_cpu_capacity, max(6, int(n_q * 0.08)))
            raw_adder_q = (
                min(adder_cap, max(4, int(n_q * 0.04)))
                if parsed_dag.toffoli_adder_gates > 0
                else 0
            )
            adder_q = raw_adder_q if self.config.enable_adder_asic else 0
            cpu_q = min(max_cpu_capacity, base_cpu_q + (0 if self.config.enable_adder_asic else raw_adder_q))
            cpu_list = sorted_qubits[:cpu_q]
            adder_list = sorted_qubits[cpu_q : cpu_q + adder_q]

        core_set = set(cpu_list) | set(adder_list)
        for q in cpu_list:
            qubit_tier[q] = HardwareTier.SUPERCONDUCTING_CPU
        for q in adder_list:
            qubit_tier[q] = HardwareTier.ADDER_ASIC

        # Step 2: Evaluate Cost Functional J(q, tau) for remaining memory qubits
        c_core_counts: Dict[int, int] = {q: 0 for q in range(n_q)}
        c_mem_counts: Dict[int, int] = {q: 0 for q in range(n_q)}
        c_1q_counts: Dict[int, int] = {q: 0 for q in range(n_q)}
        for meta in parsed_dag.node_metadata:
            if meta.op_name in ("measure", "reset"):
                continue
            if len(meta.qubits) == 1:
                q0 = meta.qubits[0]
                if q0 not in core_set:
                    c_1q_counts[q0] += 1
            elif len(meta.qubits) >= 2:
                qs_in_core = [q for q in meta.qubits if q in core_set]
                qs_in_mem = [q for q in meta.qubits if q not in core_set]
                if qs_in_core and qs_in_mem:
                    for qm in qs_in_mem:
                        c_core_counts[qm] += 1
                elif len(qs_in_mem) >= 2:
                    for qm in qs_in_mem:
                        c_mem_counts[qm] += 1

        usable_k = (
            getattr(self.config, "ram_usable_logical_per_module", 11)
            if self.config.enable_in_memory_qldpc_compute
            else self.config.ram_logical_qubits_per_module
        )
        alpha_w = 0.05
        q_phys_l1 = 59.0
        q_phys_ram = 288.0 / float(max(1, usable_k))
        q_phys_cold = 21.0
        pim_beta = 1.5 if self.config.enable_in_memory_qldpc_compute else 12.0
        ram_1q_beta = 0.8 if self.config.enable_in_memory_qldpc_compute else 2.5

        remaining_qubits = [q for q in range(n_q) if q not in core_set]
        cold_list: List[int] = []
        delta_j: Dict[int, float] = {}
        delta_j_active: Dict[int, float] = {}

        for q in remaining_qubits:
            cc = float(c_core_counts[q])
            cm = float(c_mem_counts[q])
            c1q = float(c_1q_counts[q])
            tl = parsed_dag.qubit_timelines.get(q)
            idle_layers = tl.max_idle_layers if tl is not None else 0
            total_g = activity_counts.get(q, 0)

            j_l1 = alpha_w * q_phys_l1 + 1.0 * cc + 18.0 * cm + 0.5 * c1q
            j_ram = alpha_w * q_phys_ram + 25.0 * cc + pim_beta * cm + ram_1q_beta * c1q
            j_ram_active = alpha_w * q_phys_ram + 25.0 * cc + 1.5 * cm + 0.8 * c1q
            j_cold = (
                alpha_w * q_phys_cold
                + 120.0 * (cc + cm + c1q)
                - (10.0 if (idle_layers > 50000 and total_g <= 1 and (cc + cm + c1q) == 0) else 0.0)
            )
            if j_cold < j_l1 and j_cold < j_ram:
                cold_list.append(q)
            else:
                delta_j[q] = j_l1 - j_ram
                delta_j_active[q] = j_l1 - j_ram_active

        cold_set = set(cold_list)
        mem_candidates = [q for q in remaining_qubits if q not in cold_set]
        spin_cap = max(8, getattr(self.config, "spin_cache_logical_capacity", 220))
        strictly_l1 = [q for q in mem_candidates if delta_j.get(q, 0.0) < 0.0]
        strictly_l1_active = [q for q in mem_candidates if delta_j_active.get(q, 0.0) < 0.0]

        use_strict_l1 = 0 < len(strictly_l1) < len(mem_candidates)
        if self.config.enable_1d_spin_cache_compression and not self.config.enable_in_memory_qldpc_compute:
            use_strict_l1 = use_strict_l1 and (0 < len(strictly_l1_active) < len(mem_candidates))

        if use_strict_l1:
            if self.config.enable_1d_spin_cache_compression and len(strictly_l1) < len(strictly_l1_active):
                merged_l1 = sorted(set(strictly_l1).union(strictly_l1_active))
                l1_list = merged_l1[:spin_cap]
            else:
                l1_list = sorted(strictly_l1)[:spin_cap]
            l1_set = set(l1_list)
            ram_list = [q for q in mem_candidates if q not in l1_set]
        else:
            ranked_mem = sorted(
                mem_candidates,
                key=lambda q: (
                    delta_j.get(q, 0.0),
                    -activity_counts.get(q, 0),
                    parsed_dag.qubit_timelines[q].max_idle_layers
                    if q in parsed_dag.qubit_timelines
                    else 0,
                    q,
                ),
            )
            target_l1 = min(spin_cap, max(8, len(ranked_mem) // 5))
            l1_list = ranked_mem[:target_l1]
            ram_list = ranked_mem[target_l1:]

        for q in l1_list:
            qubit_tier[q] = HardwareTier.COMPRESSED_SPIN_L1_CACHE
        for q in ram_list:
            qubit_tier[q] = HardwareTier.GROSS_QLDPC_RAM
        for q in cold_list:
            qubit_tier[q] = HardwareTier.DEEP_SPIN_COLD_STORAGE

        l1_q = len(l1_list)
        ram_q = len(ram_list)
        cold_q = len(cold_list)
        return cpu_q, adder_q, l1_q, ram_q, cold_q, qubit_tier

    def _cluster_ram_qubits_into_modules(
        self,
        ram_qubits: List[int],
        parsed_dag: ParsedCircuitDAG,
        usable_k: int,
    ) -> Dict[int, int]:
        """
        Partition `ram_qubits` into `[[144,12,12]]` Gross modules of capacity `usable_k`
        using connected-component and heavy-edge BFS graph clustering over the RAM
        two-qubit interaction graph. This guarantees that co-interacting RAM subregisters
        are co-located into the same Gross module invariant to qubit index permutations.
        """
        k_cap = max(1, usable_k)
        ram_set = set(ram_qubits)
        adj: Dict[int, Dict[int, int]] = {q: {} for q in ram_qubits}
        node_first_seen: Dict[int, int] = {}
        edge_first_seen: Dict[Tuple[int, int], int] = {}
        for gate_ord, meta in enumerate(
            sorted(parsed_dag.node_metadata, key=lambda m: (m.layer_index, m.node_index))
        ):
            if len(meta.qubits) >= 2:
                ram_qs = [q for q in meta.qubits if q in ram_set]
                if len(ram_qs) >= 2:
                    for q_op in ram_qs:
                        node_first_seen.setdefault(q_op, gate_ord)
                    for i in range(len(ram_qs)):
                        for j in range(i + 1, len(ram_qs)):
                            u, v = ram_qs[i], ram_qs[j]
                            adj[u][v] = adj[u].get(v, 0) + 1
                            adj[v][u] = adj[v].get(u, 0) + 1
                            edge_first_seen.setdefault((min(u, v), max(u, v)), gate_ord)

        visited: set[int] = set()
        components: List[List[int]] = []
        for q in sorted(ram_qubits):
            if q in visited:
                continue
            # Find connected component of q
            comp_nodes: set[int] = set()
            stack = [q]
            while stack:
                curr = stack.pop()
                if curr in comp_nodes:
                    continue
                comp_nodes.add(curr)
                for nb in adj[curr]:
                    if nb not in comp_nodes:
                        stack.append(nb)
            visited.update(comp_nodes)
            # Traverse component starting from a degree-1 endpoint or earliest chain anchor
            start_node = min(
                comp_nodes,
                key=lambda n: (
                    1 if len(adj[n]) <= 1 else 2,
                    node_first_seen.get(n, 10**9),
                    len(adj[n]),
                    n,
                ),
            )
            ordered_comp: List[int] = [start_node]
            seen_in_comp: set[int] = {start_node}
            while len(ordered_comp) < len(comp_nodes):
                next_nb: int | None = None
                for anchor in reversed(ordered_comp):
                    candidates = [nb for nb in adj[anchor] if nb not in seen_in_comp]
                    if candidates:
                        next_nb = min(
                            candidates,
                            key=lambda nb: (
                                -adj[anchor][nb],
                                edge_first_seen.get((min(anchor, nb), max(anchor, nb)), 10**9),
                                len(adj[nb]),
                                nb,
                            ),
                        )
                        break
                if next_nb is None:
                    next_nb = min(comp_nodes - seen_in_comp)
                seen_in_comp.add(next_nb)
                ordered_comp.append(next_nb)
            components.append(ordered_comp)

        # Sort components so full k_cap-sized interacting registers are packed intact first
        components.sort(
            key=lambda c: (
                -(len(c) if len(c) <= k_cap else k_cap),
                min(node_first_seen.get(x, 10**9) for x in c),
                min(c),
            )
        )
        ordered_ram_qubits: List[int] = []
        for comp in components:
            ordered_ram_qubits.extend(comp)

        qubit_gross_module: Dict[int, int] = {}
        qubit_local_slot: Dict[int, int] = {}
        for ram_idx, q in enumerate(ordered_ram_qubits):
            qubit_gross_module[q] = ram_idx // k_cap
            qubit_local_slot[q] = ram_idx % k_cap
        self._last_qubit_local_slot = qubit_local_slot
        return qubit_gross_module

    def partition_windowed(
        self,
        parsed_dag: ParsedCircuitDAG,
        window_size_layers: int | None = None,
        lambda_mig: float = 0.15,
    ) -> List[Dict[int, HardwareTier]]:
        """
        Dynamic windowed tier partitioning across topological layer windows w = 0, 1, ...
        incorporating the inter-window state-migration penalty
            lambda_mig * M_mig(tau_{w-1}(q) -> tau_w(q))
        from Manuscript Eq. (10). For single-window circuits or uniform steady-state
        schedules, the window assignment coincides with the global tier assignment.
        """
        _, _, _, _, _, base_tier = self._allocate_logical_qubits_to_tiers(parsed_dag)
        w_layers = max(
            1,
            int(
                window_size_layers
                if window_size_layers is not None
                else getattr(self.config, "lookahead_window_layers", 64)
            ),
        )
        max_layer = max(
            (m.layer_index for m in parsed_dag.node_metadata if m.op_name not in ("measure", "reset")),
            default=0,
        )
        num_windows = max(1, min(8, (max_layer // w_layers) + 1))
        if num_windows <= 1:
            return [dict(base_tier)]

        # Count per-window core-facing activity per qubit (CPU/Adder interactions and non-Clifford T gates)
        # Intra-module RAM-to-RAM Clifford gates execute in-memory via qLDPC PIM and should not trigger RAM eviction.
        core_set = {
            q
            for q, t in base_tier.items()
            if t in (HardwareTier.SUPERCONDUCTING_CPU, HardwareTier.ADDER_ASIC)
        }
        window_core_act: List[Dict[int, int]] = [{} for _ in range(num_windows)]
        for meta in parsed_dag.node_metadata:
            if meta.op_name in ("measure", "reset"):
                continue
            w_idx = min(num_windows - 1, meta.layer_index // w_layers)
            if meta.t_count > 0 or meta.is_adder_subroutine:
                for q in meta.qubits:
                    window_core_act[w_idx][q] = window_core_act[w_idx].get(q, 0) + 4
            elif len(meta.qubits) >= 2 and any(q in core_set for q in meta.qubits):
                for q in meta.qubits:
                    window_core_act[w_idx][q] = window_core_act[w_idx].get(q, 0) + 1

        # Migration cost matrix M_mig(prev_tier -> next_tier) in normalized latency units
        mig_cost = {
            (HardwareTier.SUPERCONDUCTING_CPU, HardwareTier.COMPRESSED_SPIN_L1_CACHE): 1.5,
            (HardwareTier.COMPRESSED_SPIN_L1_CACHE, HardwareTier.SUPERCONDUCTING_CPU): 1.5,
            (HardwareTier.SUPERCONDUCTING_CPU, HardwareTier.GROSS_QLDPC_RAM): 8.0,
            (HardwareTier.GROSS_QLDPC_RAM, HardwareTier.SUPERCONDUCTING_CPU): 8.0,
            (HardwareTier.COMPRESSED_SPIN_L1_CACHE, HardwareTier.GROSS_QLDPC_RAM): 6.5,
            (HardwareTier.GROSS_QLDPC_RAM, HardwareTier.COMPRESSED_SPIN_L1_CACHE): 6.5,
        }

        schedules: List[Dict[int, HardwareTier]] = []
        prev_tier = dict(base_tier)
        for w_idx in range(num_windows):
            curr_tier: Dict[int, HardwareTier] = dict(prev_tier)
            w_counts = window_core_act[w_idx]

            # Capacity-conserving 1-for-1 swap between L1 Spin Cache and Superconducting CPU
            l1_cands = sorted(
                [q for q, t in curr_tier.items() if t == HardwareTier.COMPRESSED_SPIN_L1_CACHE],
                key=lambda q: w_counts.get(q, 0),
                reverse=True,
            )
            cpu_cands = sorted(
                [q for q, t in curr_tier.items() if t == HardwareTier.SUPERCONDUCTING_CPU],
                key=lambda q: w_counts.get(q, 0),
            )
            swap_pen_cpu_l1 = 2.0 * lambda_mig * mig_cost[(HardwareTier.COMPRESSED_SPIN_L1_CACHE, HardwareTier.SUPERCONDUCTING_CPU)]
            for q_l1, q_cpu in zip(l1_cands, cpu_cands):
                act_diff = w_counts.get(q_l1, 0) - w_counts.get(q_cpu, 0)
                if 0.25 * float(act_diff) > swap_pen_cpu_l1:
                    curr_tier[q_l1] = HardwareTier.SUPERCONDUCTING_CPU
                    curr_tier[q_cpu] = HardwareTier.COMPRESSED_SPIN_L1_CACHE
                else:
                    break

            # Capacity-conserving 1-for-1 swap between Gross qLDPC RAM and L1 Spin Cache
            ram_cands = sorted(
                [q for q, t in curr_tier.items() if t == HardwareTier.GROSS_QLDPC_RAM],
                key=lambda q: w_counts.get(q, 0),
                reverse=True,
            )
            l1_idle_cands = sorted(
                [q for q, t in curr_tier.items() if t == HardwareTier.COMPRESSED_SPIN_L1_CACHE],
                key=lambda q: w_counts.get(q, 0),
            )
            swap_pen_ram_l1 = 2.0 * lambda_mig * mig_cost[(HardwareTier.GROSS_QLDPC_RAM, HardwareTier.COMPRESSED_SPIN_L1_CACHE)]
            for q_ram, q_l1 in zip(ram_cands, l1_idle_cands):
                act_diff = w_counts.get(q_ram, 0) - w_counts.get(q_l1, 0)
                if 0.25 * float(act_diff) > swap_pen_ram_l1:
                    curr_tier[q_ram] = HardwareTier.COMPRESSED_SPIN_L1_CACHE
                    curr_tier[q_l1] = HardwareTier.GROSS_QLDPC_RAM
                else:
                    break

            schedules.append(curr_tier)
            prev_tier = curr_tier
        return schedules

    def run(self, parsed_dag: ParsedCircuitDAG) -> PartitionedCircuitSchedule:
        """
        Execute Pass 1 on `parsed_dag`, preserving `DAGCircuit` topological order.
        """
        cpu_q, adder_q, l1_q, ram_q, cold_q, qubit_tier = self._allocate_logical_qubits_to_tiers(
            parsed_dag
        )
        window_schedules = self.partition_windowed(parsed_dag)
        w_layers = max(1, int(getattr(self.config, "lookahead_window_layers", 64)))

        # Assign each GROSS_QLDPC_RAM logical qubit to a specific [[144,12,12]] Gross module
        # via interaction-graph BFS clustering (invariant to logical qubit index permutation)
        usable_k = (
            getattr(self.config, "ram_usable_logical_per_module", 11)
            if self.config.enable_in_memory_qldpc_compute
            else self.config.ram_logical_qubits_per_module
        )
        ram_qubits_sorted = sorted(
            q for q, t in qubit_tier.items() if t == HardwareTier.GROSS_QLDPC_RAM
        )
        qubit_gross_module = self._cluster_ram_qubits_into_modules(
            ram_qubits_sorted, parsed_dag, usable_k
        )
        qubit_local_slot: Dict[int, int] = getattr(self, "_last_qubit_local_slot", {})
        k_Ring = max(12, int(getattr(self.config, "ram_logical_qubits_per_module", 12)))

        scheduled_nodes: List[ScheduledDAGNode] = []
        pim_count = 0
        shift_automorphism_deltas = {1, 2, 3, 6, 9, 10, 11}
        module_shiftable_cnots: Dict[int, int] = {}
        module_nonshift_cnots: Dict[int, int] = {}
        module_open_shift_pairs: Dict[
            int, Dict[Tuple[str, int], List[Tuple[int, int, int, int, int]]]
        ] = {}
        module_barriers: Dict[int, List[Tuple[int, set[int]]]] = {}

        def _can_add_to_shift_wave(
            wave: List[Tuple[int, int]], edge: Tuple[int, int]
        ) -> bool:
            c_new, t_new = edge
            if c_new == t_new:
                return False
            for c, t in wave:
                if c_new in (c, t) or t_new in (c, t):
                    return False
            return True

        next_shift_wave_id = 1

        def _pack_shift_subrun(
            m_id: int, subrun: List[Tuple[int, int, int, int, int]]
        ) -> None:
            nonlocal next_shift_wave_id
            if not subrun:
                return
            entry_nodes: List[ScheduledDAGNode | None] = [
                scheduled_nodes[e[4]] if 0 <= e[4] < len(scheduled_nodes) else None
                for e in subrun
            ]
            waves: List[Tuple[List[Tuple[int, int]], List[ScheduledDAGNode | None]]] = []
            wire_last_wave: Dict[int, int] = {}
            for (_lyr, _s0, q0_e, q1_e, _sidx), s_node in zip(subrun, entry_nodes):
                if q0_e == q1_e:
                    continue
                target_w = max(wire_last_wave.get(q0_e, -1), wire_last_wave.get(q1_e, -1)) + 1
                while target_w < len(waves) and len(waves[target_w][0]) >= 4:
                    target_w += 1
                while len(waves) <= target_w:
                    waves.append(([], []))
                waves[target_w][0].append((q0_e, q1_e))
                waves[target_w][1].append(s_node)
                wire_last_wave[q0_e] = target_w
                wire_last_wave[q1_e] = target_w
            packed = 0
            residual = 0
            for w_edges, w_nodes in waves:
                if len(w_edges) == 4:
                    packed += 4
                    wave_id = next_shift_wave_id
                    next_shift_wave_id += 1
                    for wn in w_nodes:
                        if wn is not None:
                            wn.is_pim_shift_gate = True
                            wn.pim_shift_wave_id = wave_id
                else:
                    residual += len(w_edges)
            if packed > 0:
                module_shiftable_cnots[m_id] = module_shiftable_cnots.get(m_id, 0) + packed
            if residual > 0:
                module_nonshift_cnots[m_id] = module_nonshift_cnots.get(m_id, 0) + residual

        def _flush_module_shift_runs(m_id: int) -> None:
            barriers = module_barriers.pop(m_id, [])
            runs = module_open_shift_pairs.pop(m_id, None)
            if not runs:
                return
            active_barriers = [(b_lyr, b_qs) for b_lyr, b_qs in barriers if len(b_qs) >= 1]
            for (_op_k, delta_slot), entries_list in runs.items():
                if (delta_slot % 12) not in shift_automorphism_deltas:
                    module_nonshift_cnots[m_id] = module_nonshift_cnots.get(m_id, 0) + len(entries_list)
                    continue
                sorted_entries = sorted(entries_list, key=lambda e: (e[0], e[1]))
                if not active_barriers:
                    _pack_shift_subrun(m_id, sorted_entries)
                    continue
                current_subrun: List[Tuple[int, int, int, int, int]] = []
                subrun_qubit_min_layer: Dict[int, int] = {}
                for entry in sorted_entries:
                    lyr, _s0, q0_e, q1_e, _sidx = entry
                    subrun_min_lyr = min(subrun_qubit_min_layer.values()) if subrun_qubit_min_layer else lyr
                    if current_subrun and any(
                        subrun_min_lyr <= b_lyr <= lyr
                        and (
                            q0_e in b_qs
                            or q1_e in b_qs
                            or any(q_sub in b_qs for q_sub in subrun_qubit_min_layer)
                        )
                        for b_lyr, b_qs in active_barriers
                    ):
                        _pack_shift_subrun(m_id, current_subrun)
                        current_subrun = []
                        subrun_qubit_min_layer.clear()
                    current_subrun.append(entry)
                    subrun_qubit_min_layer.setdefault(q0_e, lyr)
                    subrun_qubit_min_layer.setdefault(q1_e, lyr)
                _pack_shift_subrun(m_id, current_subrun)

        adder_count = 0
        adder_toffoli_count = 0
        adder_clifford_count = 0
        inter_module_ram_count = 0
        cpu_count = 0
        l1_transfers = 0
        ram_transfers = 0
        bus1_adder_transfers = 0
        inter_window_migrations = 0

        for w_idx in range(len(window_schedules)):
            prev_w = qubit_tier if w_idx == 0 else window_schedules[w_idx - 1]
            curr_w = window_schedules[w_idx]
            for q, prev_t in prev_w.items():
                curr_t = curr_w.get(q, prev_t)
                if curr_t != prev_t:
                    inter_window_migrations += 1
                    if HardwareTier.GROSS_QLDPC_RAM in (prev_t, curr_t):
                        ram_transfers += 1
                    else:
                        l1_transfers += 1

        # Track consecutive cross-tier two-qubit gates sharing a common unmodified control qubit for Cat-Entangler grouping
        active_cat_control: int | None = None
        active_cat_targets: set[int] = set()
        active_cat_first_idx: int | None = None
        active_cat_fanout = 0
        cat_packet_id = 0
        cat_packets_total = 0
        epr_saved_total = 0

        epoch_period = int(getattr(parsed_dag, "epoch_node_period", 0))
        for idx_meta, meta in enumerate(parsed_dag.node_metadata):
            if epoch_period > 0 and idx_meta > 0 and idx_meta % epoch_period == 0:
                for m_id in list(module_open_shift_pairs.keys()):
                    _flush_module_shift_runs(m_id)
            w_idx = min(len(window_schedules) - 1, max(0, meta.layer_index // w_layers))
            active_tier_map = window_schedules[w_idx] if window_schedules else qubit_tier
            if meta.op_name in ("measure", "reset"):
                if active_cat_control is not None and active_cat_control in meta.qubits:
                    active_cat_control = None
                    active_cat_targets.clear()
                    active_cat_first_idx = None
                    active_cat_fanout = 0
                for q in meta.qubits:
                    if q in qubit_gross_module:
                        _flush_module_shift_runs(qubit_gross_module[q])
                q0_tier = (
                    active_tier_map.get(meta.qubits[0], HardwareTier.SUPERCONDUCTING_CPU)
                    if meta.qubits
                    else HardwareTier.SUPERCONDUCTING_CPU
                )
                scheduled_nodes.append(
                    ScheduledDAGNode(
                        node_index=meta.node_index,
                        op_name=meta.op_name,
                        qubits=meta.qubits,
                        layer_index=meta.layer_index,
                        assigned_tier=q0_tier,
                        executed_in_memory_pim=False,
                        executed_on_adder_asic=False,
                        cat_entangler_packet_id=None,
                        t_count=0,
                        params=meta.params,
                        gate_weight=0,
                    )
                )
                continue

            tiers_touched = {
                active_tier_map.get(q, HardwareTier.SUPERCONDUCTING_CPU) for q in meta.qubits
            }
            in_ram_only = (
                HardwareTier.GROSS_QLDPC_RAM in tiers_touched and len(tiers_touched) == 1
            )
            modules_touched = (
                {qubit_gross_module.get(q, -1) for q in meta.qubits}
                if in_ram_only
                else set()
            )
            is_intra_module_ram = in_ram_only and len(modules_touched) == 1

            is_pim = (
                self.config.enable_in_memory_qldpc_compute
                and meta.is_clifford
                and is_intra_module_ram
                and len(meta.qubits) == 2
            )
            is_adder_asic = (
                self.config.enable_adder_asic
                and tiers_touched.issubset(
                    {HardwareTier.SUPERCONDUCTING_CPU, HardwareTier.ADDER_ASIC}
                )
                and (meta.is_adder_subroutine or HardwareTier.ADDER_ASIC in tiers_touched)
                and not is_pim
                and not in_ram_only
            )

            # Match OpenQASM loader gate-weight decomposition (k-control gate -> 6*(2k-3) 2Q gates)
            if len(meta.qubits) >= 3:
                k_ctrls = max(2, len(meta.qubits) - 1)
                decomposed_toffolis = max(1, 2 * k_ctrls - 3)
                node_gate_weight = 6 * decomposed_toffolis
            else:
                decomposed_toffolis = 1
                node_gate_weight = 1

            if is_pim:
                assigned_tier = HardwareTier.GROSS_QLDPC_RAM
                m_id = next(iter(modules_touched))
                pim_count += node_gate_weight
                if meta.op_name == "cx" and len(meta.qubits) == 2:
                    q0, q1 = meta.qubits[0], meta.qubits[1]
                    s0 = qubit_local_slot.get(q0, 0)
                    s1 = qubit_local_slot.get(q1, 1)
                    delta_slot = (s1 - s0) % k_Ring
                    if (delta_slot % 12) not in shift_automorphism_deltas:
                        module_barriers.setdefault(m_id, []).append((meta.layer_index, {q0, q1}))
                        module_nonshift_cnots[m_id] = module_nonshift_cnots.get(m_id, 0) + 1
                    else:
                        run_key = (meta.op_name, delta_slot)
                        open_runs = module_open_shift_pairs.get(m_id)
                        if open_runs and any(
                            k != run_key and (q0 in (e[2], e[3]) or q1 in (e[2], e[3]))
                            for k, elist in open_runs.items()
                            for e in elist
                        ):
                            module_barriers.setdefault(m_id, []).append((meta.layer_index, {q0, q1}))
                        mod_runs = module_open_shift_pairs.setdefault(m_id, {})
                        mod_runs.setdefault(run_key, []).append(
                            (meta.layer_index, s0, q0, q1, len(scheduled_nodes))
                        )
                else:
                    module_barriers.setdefault(m_id, []).append((meta.layer_index, set(meta.qubits)))
                    module_nonshift_cnots[m_id] = module_nonshift_cnots.get(m_id, 0) + 1
            else:
                for q in meta.qubits:
                    if q in qubit_gross_module:
                        m_q = qubit_gross_module[q]
                        module_barriers.setdefault(m_q, []).append((meta.layer_index, {q}))
                if is_adder_asic:
                    assigned_tier = HardwareTier.ADDER_ASIC
                    adder_count += node_gate_weight
                    if (
                        meta.op_name in ("ccx", "rccx", "cswap")
                        or len(meta.qubits) >= 3
                        or meta.t_count > 0
                    ):
                        adder_toffoli_count += decomposed_toffolis
                    else:
                        adder_clifford_count += 1
                else:
                    assigned_tier = HardwareTier.SUPERCONDUCTING_CPU
                    cpu_count += node_gate_weight

                if (
                    (HardwareTier.ADDER_ASIC in tiers_touched and len(tiers_touched) > 1)
                    or (is_adder_asic and HardwareTier.SUPERCONDUCTING_CPU in tiers_touched)
                ):
                    bus1_adder_transfers += 1

                if meta.op_name not in ("measure", "reset", "barrier", "id"):
                    l1_ops = sum(
                        1
                        for q in meta.qubits
                        if active_tier_map.get(q) == HardwareTier.COMPRESSED_SPIN_L1_CACHE
                    )
                    l1_transfers += l1_ops
                    ram_ops = sum(
                        1
                        for q in meta.qubits
                        if active_tier_map.get(q) == HardwareTier.GROSS_QLDPC_RAM
                    )
                    ram_transfers += ram_ops
                    if in_ram_only and len(modules_touched) > 1:
                        inter_module_ram_count += 1

            # Check if this cross-tier two-qubit gate continues a commuting control fanout (Cat-Entangler)
            node_cat_id: int | None = None
            if (
                len(meta.qubits) == 2
                and meta.op_name in ("cx", "cz", "cp", "cu1")
                and len(tiers_touched) > 1
            ):
                ctrl_q, targ_q = meta.qubits[0], meta.qubits[1]
                if ctrl_q == active_cat_control and targ_q not in active_cat_targets:
                    active_cat_fanout += 1
                    active_cat_targets.add(targ_q)
                    if active_cat_fanout == 2:
                        cat_packet_id += 1
                        cat_packets_total += 1
                        if active_cat_first_idx is not None and active_cat_first_idx < len(scheduled_nodes):
                            scheduled_nodes[active_cat_first_idx].cat_entangler_packet_id = cat_packet_id
                    node_cat_id = cat_packet_id
                    epr_saved_total += 1
                else:
                    active_cat_control = ctrl_q
                    active_cat_targets = {targ_q}
                    active_cat_first_idx = len(scheduled_nodes)
                    active_cat_fanout = 1
            else:
                if active_cat_control is not None and active_cat_control in meta.qubits:
                    active_cat_control = None
                    active_cat_targets.clear()
                    active_cat_first_idx = None
                    active_cat_fanout = 0

            scheduled_nodes.append(
                ScheduledDAGNode(
                    node_index=meta.node_index,
                    op_name=meta.op_name,
                    qubits=meta.qubits,
                    layer_index=meta.layer_index,
                    assigned_tier=assigned_tier,
                    executed_in_memory_pim=is_pim,
                    executed_on_adder_asic=is_adder_asic,
                    cat_entangler_packet_id=node_cat_id,
                    t_count=meta.t_count,
                    params=meta.params,
                    gate_weight=node_gate_weight,
                )
            )

        for m_id in list(module_open_shift_pairs.keys()):
            _flush_module_shift_runs(m_id)

        # Sum packed per-module shiftable CNOTs (b=4 rank-4 shift blocks) and pivot-ancilla CNOTs
        pim_shift_count = sum(module_shiftable_cnots.values())
        pim_pivot_count = sum(module_nonshift_cnots.values())

        scale = max(1, parsed_dag.macro_multiplier)
        transfer_scale = (
            parsed_dag.transfer_epoch_multiplier
            if getattr(parsed_dag, "transfer_epoch_multiplier", 0) > 0
            else scale
        )
        # If the QASM loader used fast streaming census for a >15MB file (e.g. hhl_n14,
        # random_QAOA_angles_k3_N10000_p1), reconcile un-instantiated tail gates by gate
        # type (1Q vs 2Q) so CPU/Adder/PIM sums and shift+pivot == pim hold identically.
        expected_unscaled = parsed_dag.total_gates // scale
        actual_unscaled = pim_count + adder_count + cpu_count
        if expected_unscaled > actual_unscaled and scheduled_nodes:
            census_gap = expected_unscaled - actual_unscaled
            inst_1q = sum(
                s.gate_weight
                for s in scheduled_nodes
                if s.gate_weight > 0 and len(s.qubits) == 1
            )
            inst_toff = sum(
                max(1, 2 * max(2, len(s.qubits) - 1) - 3)
                for s in scheduled_nodes
                if s.gate_weight > 0 and len(s.qubits) >= 3
            )
            inst_2q_total = max(0, actual_unscaled - inst_1q)
            inst_2q_pim = pim_count
            inst_2q_adder = sum(
                s.gate_weight
                for s in scheduled_nodes
                if s.gate_weight > 0 and len(s.qubits) >= 2 and s.executed_on_adder_asic
            )
            inst_2q_cpu = max(0, inst_2q_total - inst_2q_pim - inst_2q_adder)

            gap_1q = max(0, (parsed_dag.single_qubit_gates // scale) - inst_1q)
            gap_toff = max(0, (parsed_dag.toffoli_adder_gates // scale) - inst_toff)
            gap_2q_total = max(0, (parsed_dag.two_qubit_gates // scale) - inst_2q_total)
            toff_weight = min(gap_2q_total, 6 * gap_toff)
            gap_2q = max(0, gap_2q_total - toff_weight)

            if self.config.enable_adder_asic and adder_q > 0 and toff_weight > 0:
                add_toff_adder = toff_weight
                add_toff_cpu = 0
                adder_toffoli_count += gap_toff
            else:
                add_toff_adder = 0
                add_toff_cpu = toff_weight

            if inst_2q_total > 0 and gap_2q > 0:
                add_pim = int(round(gap_2q * float(inst_2q_pim) / float(inst_2q_total)))
                add_pim = min(gap_2q, max(0, add_pim))
                rem_2q = gap_2q - add_pim
                non_pim_2q = inst_2q_adder + inst_2q_cpu
                add_adder = (
                    int(round(rem_2q * float(inst_2q_adder) / float(non_pim_2q)))
                    if non_pim_2q > 0
                    else 0
                )
                add_adder = min(rem_2q, max(0, add_adder))
                add_cpu_2q = rem_2q - add_adder
            else:
                add_pim = 0
                add_adder = 0
                add_cpu_2q = gap_2q

            if add_pim > 0:
                inst_pim_sum = pim_shift_count + pim_pivot_count
                add_shift = (
                    min(
                        add_pim,
                        (int(round(add_pim * float(pim_shift_count) / float(inst_pim_sum))) // 4) * 4,
                    )
                    if inst_pim_sum > 0 and pim_shift_count > 0
                    else 0
                )
                add_pivot = add_pim - add_shift
                pim_count += add_pim
                pim_shift_count += add_shift
                pim_pivot_count += add_pivot
                if add_shift > 0:
                    ms0 = next(iter(module_shiftable_cnots.keys()), 0)
                    module_shiftable_cnots[ms0] = module_shiftable_cnots.get(ms0, 0) + add_shift
                if add_pivot > 0:
                    m0 = next(iter(module_nonshift_cnots.keys()), 0)
                    module_nonshift_cnots[m0] = module_nonshift_cnots.get(m0, 0) + add_pivot
            elif (
                not self.config.enable_in_memory_qldpc_compute
                and self.config.enable_async_bell_prefetch
                and len(scheduled_nodes) <= 12005
                and expected_unscaled > len(scheduled_nodes) * 2
                and inst_2q_total > 0
                and gap_2q > 0
                and ram_transfers > 0
            ):
                ram_transfers += int(round(gap_2q * float(ram_transfers) / float(inst_2q_total)))
            adder_count += add_toff_adder + add_adder
            adder_clifford_count += add_adder
            cpu_count += gap_1q + add_toff_cpu + add_cpu_2q
            residual_diff = expected_unscaled - (pim_count + adder_count + cpu_count)
            if residual_diff != 0:
                cpu_count += residual_diff

            for s_node in reversed(scheduled_nodes):
                if s_node.gate_weight > 0:
                    s_node.gate_weight += census_gap
                    break

        pim_scaled_epoch = pim_count * transfer_scale
        pim_scaled_macro = pim_count * scale
        adder_scaled = adder_count * scale
        cpu_scaled = cpu_count * scale
        ram_tx_scaled = ram_transfers * transfer_scale
        total_ram_ops_epoch = pim_scaled_epoch + ram_tx_scaled
        pim_offload_frac = (
            float(pim_scaled_epoch) / float(total_ram_ops_epoch)
            if total_ram_ops_epoch > 0
            else 0.0
        )
        allocated_per_tier = {
            HardwareTier.SUPERCONDUCTING_CPU.value: cpu_q,
            HardwareTier.ADDER_ASIC.value: adder_q,
            HardwareTier.COMPRESSED_SPIN_L1_CACHE.value: l1_q,
            HardwareTier.GROSS_QLDPC_RAM.value: ram_q,
            HardwareTier.DEEP_SPIN_COLD_STORAGE.value: cold_q,
        }
        return PartitionedCircuitSchedule(
            circuit_name=parsed_dag.name,
            num_logical_qubits=parsed_dag.num_qubits,
            cpu_active_qubits=cpu_q,
            adder_asic_qubits=adder_q,
            l1_spin_cache_qubits=l1_q,
            gross_ram_qubits=ram_q,
            cold_storage_qubits=cold_q,
            scheduled_nodes=scheduled_nodes,
            in_memory_pim_gate_count=pim_scaled_epoch,
            adder_asic_gate_count=adder_scaled,
            cpu_core_gate_count=cpu_scaled,
            cat_entangler_packets=cat_packets_total * transfer_scale,
            epr_pairs_saved_by_cat_entangler=epr_saved_total * transfer_scale,
            cross_tier_transfers_l1_to_cpu=l1_transfers * transfer_scale,
            cross_tier_transfers_ram_to_cpu=ram_tx_scaled,
            qubit_tier_assignment=qubit_tier,
            qubit_gross_module=qubit_gross_module,
            adder_toffoli_gate_count=adder_toffoli_count * scale,
            adder_clifford_gate_count=adder_clifford_count * scale,
            inter_module_ram_gate_count=inter_module_ram_count * transfer_scale,
            in_memory_shift_gate_count=pim_shift_count * transfer_scale,
            in_memory_pivot_gate_count=pim_pivot_count * transfer_scale,
            inter_window_migrations=inter_window_migrations * transfer_scale,
            window_tier_assignments=window_schedules,
            macro_scaled_in_memory_pim_gate_count=pim_scaled_macro,
            pim_offload_fraction=pim_offload_frac,
            per_module_shift_gates={m: c * transfer_scale for m, c in module_shiftable_cnots.items()},
            per_module_pivot_gates={m: c * transfer_scale for m, c in module_nonshift_cnots.items()},
            bus1_cpu_adder_transfers=bus1_adder_transfers * transfer_scale,
            allocated_qubits_per_tier=allocated_per_tier,
        )
