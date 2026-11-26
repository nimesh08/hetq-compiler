"""
Hardware configuration, QEC noise modes, and architectural baseline definitions.

Default parameters are calibrated from experimental quantum hardware specifications:
- Superconducting Rotated ZXXZ Surface Code (Lambda = 2.14, T_cycle = 1.1 us)
- Bivariate Bicycle Gross Code [[144,12,12]] (288 physical qubits per 12-logical-qubit block)
- In-Memory qLDPC Cyclic Shift Automorphisms
- Universal Surface-to-qLDPC Cross-Code Lattice-Surgery Adapter
- Rare-Earth-Ion Spin Ensembles (171Yb3+:YVO4 and 151Eu3+:Y2SiO5)
- Trapped-Ion QCCD (171Yb+ shuttling zones)
- Neutral-Atom Zonated Arrays (87Rb optical tweezers)
- Bosonic Repetition-Cat Qubits and Cultivated Magic State Factories
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict


class NoiseAndQECMode(str, Enum):
    """Four benchmark evaluation modes across noise and error correction."""

    NOISELESS = "noiseless"
    PHYSICAL_NOISE_NO_QEC = "physical_noise_no_qec"
    FIXED_UNIFORM_QEC = "fixed_uniform_qec"
    ADAPTIVE_HETEROGENEOUS_QEC = "adaptive_heterogeneous_qec"


class ArchitectureBaseline(str, Enum):
    """Six hardware architecture baselines compared across all circuits."""

    MONOLITHIC_SURFACE = "monolithic_surface"
    MONOLITHIC_TRAPPED_ION = "monolithic_trapped_ion"
    MONOLITHIC_NEUTRAL_ATOM = "monolithic_neutral_atom"
    HOMOGENEOUS_MULTI_CHIP_DQC = "homogeneous_multi_chip_dqc"
    PASSIVE_HIERARCHICAL_MEMORY = "passive_hierarchical_qldpc"
    ACTIVE_HETEROGENEOUS_PIM = "active_heterogeneous_hetq"


class HardwareTier(str, Enum):
    """Hardware tiers in the heterogeneous quantum computer."""

    SUPERCONDUCTING_CPU = "superconducting_cpu"
    SUPERCONDUCTING_COMPUTE = "superconducting_cpu"
    ADDER_ASIC = "adder_asic"
    MODULAR_ADDER_ASIC = "adder_asic"
    MAGIC_STATE_FACTORY = "magic_state_factory"
    COMPRESSED_SPIN_L1_CACHE = "compressed_spin_l1_cache"
    COMPRESSED_SPIN_CACHE = "compressed_spin_l1_cache"
    GROSS_QLDPC_RAM = "gross_qldpc_ram"
    DEEP_SPIN_COLD_STORAGE = "deep_spin_cold_storage"
    COLD_OPTICAL_SPIN_BANK = "deep_spin_cold_storage"
    TRAPPED_ION_CLUSTER = "trapped_ion_cluster"
    NEUTRAL_ATOM_CLUSTER = "neutral_atom_cluster"


class InterconnectTopology(str, Enum):
    """Optical/Network switch topologies for multi-module communication."""

    CHAIN = "chain"
    RING = "ring"
    STAR_HUB = "star_hub"
    GRID_2D = "grid_2d"
    ALL_TO_ALL = "all_to_all"


@dataclass
class HardwareArchitectureConfig:
    """Complete physical parameterization of the heterogeneous quantum architecture."""

    # 1. Superconducting CPU Core (Rotated Surface Code on Isotropic Transmons)
    cpu_code_distance: int = 19
    cpu_cycle_time_us: float = 1.1
    cpu_two_qubit_gate_time_ns: float = 35.0
    cpu_two_qubit_error: float = 3.5e-4
    cpu_single_qubit_error: float = 3.5e-5
    cpu_measurement_error: float = 3.5e-4
    cpu_t1_us: float = 150.0
    cpu_t2_us: float = 140.0
    cpu_error_suppression_lambda: float = 2.14
    willow_lambda: float | None = None
    cpu_threshold_error: float = 1.0e-2
    cpu_noise_bias_eta: float = 1.0
    use_zxxz_bias_tailored_surface: bool = False
    num_cpu_cores: int = 8
    logical_qubits_per_cpu_core: int = 3
    cpu_max_active_logical_qubits: int = 12

    # 2. Application-Specific Adder Co-Processor (ASQPU) & Magic State Factory (QSF)
    enable_adder_asic: bool = True
    adder_asic_cycle_time_us: float = 1.1
    adder_asic_two_qubit_error: float = 3.0e-4
    adder_asic_logical_qubits: int = 12
    magic_factory_logical_qubits: int = 6   # Cultivated 6-LQ magic state factory unit (Gidney & Ekerå / Gidney et al. 2024)
    num_magic_state_factories: int = 4      # 4 parallel 6-LQ cultivated factory units (24 LQ = 17,304 phys qubits)
    uncultivated_factory_logical_qubits: int = 300  # Standard 15-to-1 factory reference
    use_cultivated_magic_states: bool = True
    magic_state_cultivation_cycles: int = 16
    magic_state_output_error: float = 2.0e-12
    cat_qubit_bias_ratio: float = 1.0e4

    # 3. Compressed Rare-Earth Spin L1 Cache (171Yb3+:YVO4 at 15 mK, Kindem et al. 2020 & Ruskuc et al. 2022)
    enable_1d_spin_cache_compression: bool = True
    spin_cache_z_distance: int = 19
    spin_cache_x_distance: int = 3
    spin_cache_cavity_coupling_fidelity: float = 0.999
    yb_yvo4_zero_field_splitting_ghz: float = 0.675  # 675 MHz hyperfine ZEFOZ clock transition (Kindem et al. 2020)
    yb_yvo4_hyperfine_clock_mhz: float = 675.0
    spin_cache_cavity_frequency_ghz: float = 6.42    # On-package superconducting cQED resonator mode
    yb_yvo4_t1_ms: float = 54.0                      # 54 ms spin-lattice relaxation at ZEFOZ point
    yb_yvo4_t2_hahn_us: float = 43.5                 # 43.5 us Hahn-echo coherence
    yb_yvo4_t2_cpmg_ms: float = 30.0                 # >30 ms CPMG dynamically decoupled passive coherence
    yb_yvo4_t2_us: float = 1000.0                    # 1.0 ms effective dephasing time under active QND extraction (eta = 54.0)
    spin_cache_t1_seconds: float = 0.054             # 54 ms relaxation
    spin_cache_t2_seconds: float = 0.0010            # 1.0 ms effective active-extraction dephasing (eta = T1/T2 = 54.0)
    spin_cache_t2_dd_seconds: float = 0.045          # 45.0 ms dynamical-decoupling coherence during passive comb steps
    spin_cache_syndrome_cycle_seconds: float = 28.0e-6  # 28.0 us sequential 28-step frequency-comb cavity syndrome cycle
    spin_cache_noise_bias: float = 54.0              # Exact T1 / T2_eff relaxation-to-dephasing bias
    spin_cache_transfer_time_us: float = 1.5         # Bus 2: On-package microwave cavity (1.5 us)
    spin_cache_max_hold_ms: float = 100.0
    spin_cache_target_error_budget: float = 2.0e-3   # Cumulative L1 cache error budget (< 0.2%)

    # 4. Bivariate Bicycle Gross [[144, 12, 12]] qLDPC DRAM + In-Memory Compute (PIM)
    ram_code_family: str = "gross_144_12_12"         # or "tour_de_gross_288_12_18"
    ram_physical_qubits_per_module: int = 288        # 144 data + 144 syndrome check qubits
    ram_logical_qubits_per_module: int = 12          # 11 usable data LQ + 1 intra-module pivot ancilla LQ
    ram_usable_logical_per_module: int = 11          # 1 logical slot reserved as intra-module synthesis ancilla
    ram_code_distance: int = 12
    ram_cycle_time_us: float = 100.0                 # T_QM in [50 us, 1000 us]
    ram_two_qubit_error: float = 2.0e-4              # High-coherence planar fixed-frequency qLDPC memory error rate
    ram_threshold_error: float = 0.7e-2              # Circuit-level BP-OSD threshold (Bravyi et al., Nature 627, 778, 2024)
    enable_in_memory_qldpc_compute: bool = True      # Shift automorphisms + pivot-assisted intra-module Cliffords
    in_memory_pivot_qubits_per_module: int = 0       # 0 external physical patches (1 internal logical slot reserved)

    # 5. Bus 1-5 Cryogenic & Optical Interconnect Latencies & Async Bell Prefetcher (DMA)
    bus1_onchip_bump_latency_us: float = 0.25        # Bus 1: 3D bump-bond coupler at 15 mK (250 ns)
    bus2_microwave_cavity_latency_us: float = 1.5    # Bus 2: Microwave cavity at 15 mK (1.5 us)
    bus3_cryo_coax_dma_latency_us: float = 2.0       # Bus 3: Cryogenic NbTi coax DMA at 15 mK (2.0 us)
    bus5_cross_code_adapter_latency_us: float = 0.5  # Bus 5: Cross-code lattice surgery adapter (500 ns)
    enable_async_bell_prefetch: bool = True
    cross_code_boundary_couplers: int = 26           # Cross-code lattice-surgery boundary couplers
    local_bell_measurement_cycles: int = 2           # 2 * T_CPU = 2.2 us critical-path Bell teleportation
    num_shadow_adapter_patches: int = 12             # 12 physical shadow adapter patches (Little's Law sizing)
    lookahead_window_layers: int = 64                # DAG lookahead window depth H=64 in topological layers
    bell_prefetch_buffer_capacity: int = 128         # Logical FIFO Bell-pair prefetch buffer capacity B=128

    # 6. Deep ZEFOZ Nuclear Spin Cold Storage (151Eu3+:Y2SiO5 SSD Equivalent, Wang et al. PRX Quantum 2025)
    cold_storage_t1_seconds: float = 23.0 * 86400.0  # 23 days longitudinal spin relaxation
    cold_storage_t2_seconds: float = 10.0 * 3600.0   # 10 hours hyperfine ZEFOZ coherence
    cold_storage_transfer_time_ms: float = 2.0
    cold_storage_passive_error_per_hour: float = 1.0e-6

    # 7. Trapped-Ion & Neutral-Atom Parameters
    trapped_ion_cycle_time_us: float = 1200.0        # 1.2 ms cycle
    trapped_ion_two_qubit_error: float = 6.0e-4
    trapped_ion_t2_seconds: float = 20.0
    trapped_ion_phys_per_logical: int = 16           # Steane/Carbon/Tesseract baseline reference

    neutral_atom_cycle_time_us: float = 1000.0       # 1.0 ms cycle
    neutral_atom_two_qubit_error: float = 1.5e-3
    neutral_atom_t2_seconds: float = 12.0
    neutral_atom_phys_per_logical: int = 24          # Neutral-atom BB / Color code reference

    # 8. Bus 4 Optical Telecom Switch (1550 nm C-Band Crossbar)
    network_topology: InterconnectTopology = InterconnectTopology.ALL_TO_ALL
    optical_epr_generation_rate_hz: float = 100_000.0  # Swept 1 kHz to 1 MHz
    optical_raw_bell_fidelity: float = 0.99
    optical_fiber_loss_db_per_km: float = 0.2
    enable_lookahead_flow_scheduler: bool = True
    lookahead_depth: int = 64
    qldpc_code_block: tuple[int, int, int] = (144, 12, 12)
    physical_gate_error_cpu: float | None = None

    # 9. Compiler Synthesis & Target Error Budget
    target_total_logical_error: float = 1.0e-2
    rotation_synthesis_epsilon: float = 1.0e-6

    def __post_init__(self) -> None:
        if self.willow_lambda is not None:
            self.cpu_error_suppression_lambda = float(self.willow_lambda)
        else:
            self.willow_lambda = float(self.cpu_error_suppression_lambda)

        if self.physical_gate_error_cpu is not None:
            self.cpu_two_qubit_error = float(self.physical_gate_error_cpu)
        else:
            self.physical_gate_error_cpu = float(self.cpu_two_qubit_error)

        if abs(self.yb_yvo4_t1_ms - 54.0) > 1e-9 and abs(self.spin_cache_t1_seconds - 0.054) < 1e-9:
            self.spin_cache_t1_seconds = self.yb_yvo4_t1_ms * 1.0e-3
        else:
            self.yb_yvo4_t1_ms = self.spin_cache_t1_seconds * 1.0e3

        if abs(self.yb_yvo4_t2_us - 1000.0) > 1e-6 and abs(self.spin_cache_t2_seconds - 0.0010) < 1e-9:
            self.spin_cache_t2_seconds = self.yb_yvo4_t2_us * 1.0e-6
        else:
            self.yb_yvo4_t2_us = self.spin_cache_t2_seconds * 1.0e6

        if abs(self.spin_cache_noise_bias - 54.0) < 1e-6:
            self.spin_cache_noise_bias = round(
                self.spin_cache_t1_seconds / max(1.0e-12, self.spin_cache_t2_seconds), 4
            )

        if self.lookahead_depth != 64 and self.bell_prefetch_buffer_capacity == 128:
            self.bell_prefetch_buffer_capacity = int(self.lookahead_depth)
            self.lookahead_window_layers = int(self.lookahead_depth)
        elif self.bell_prefetch_buffer_capacity != 128 and self.lookahead_depth == 64:
            self.lookahead_depth = int(self.bell_prefetch_buffer_capacity)
            self.lookahead_window_layers = int(self.bell_prefetch_buffer_capacity)

        if isinstance(self.qldpc_code_block, list):
            self.qldpc_code_block = tuple(self.qldpc_code_block)  # type: ignore[assignment]

    @property
    def qldpc_in_memory_clifford_fraction(self) -> float:
        if not self.enable_in_memory_qldpc_compute:
            return 0.0
        _, k_log, _ = self.qldpc_code_block
        usable_k = min(k_log, max(1, self.ram_usable_logical_per_module))
        return round(float(usable_k) / float(max(1, k_log + 1)), 4)

    @property
    def bell_prefetch_lookahead_depth(self) -> int:
        return self.bell_prefetch_buffer_capacity

    @property
    def enable_spin_cache_1d_contraction(self) -> bool:
        return self.enable_1d_spin_cache_compression

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data.pop("physical_gate_error_cpu", None)
        data.pop("willow_lambda", None)
        data["network_topology"] = self.network_topology.value
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "HardwareArchitectureConfig":
        copied = dict(data)
        if "enable_spin_cache_1d_contraction" in copied:
            copied["enable_1d_spin_cache_compression"] = bool(
                copied.pop("enable_spin_cache_1d_contraction")
            )
        if "async_bell_buffer_slots" in copied:
            slots = int(copied.pop("async_bell_buffer_slots"))
            copied["num_shadow_adapter_patches"] = slots
            if "bell_prefetch_buffer_capacity" not in copied:
                copied["bell_prefetch_buffer_capacity"] = slots
        if "network_topology" in copied and isinstance(copied["network_topology"], str):
            copied["network_topology"] = InterconnectTopology(copied["network_topology"])
        return cls(**copied)

    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path: str | Path) -> "HardwareArchitectureConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def copy_with(self, **overrides: Any) -> "HardwareArchitectureConfig":
        data = self.to_dict()
        data.update(overrides)
        return self.from_dict(data)


HetQCompilerConfig = HardwareArchitectureConfig


