"""
Physical processor and memory tier models for the heterogeneous quantum computer.

Every hardware tier is parameterized directly from published experimental datasets:
1. `SuperconductingProcessor`: Google Willow Rotated ZXXZ Surface Code CPU (Nature 638, 920, 2025)
2. `ApplicationSpecificAdderProcessor`: Intra-cryostat Superconducting Ripple-Carry Adder ASIC (arXiv:2604.06319v1)
3. `MagicStateFactory`: Gidney 12-LQ Cultivated Magic State Factory (arXiv:2409.17595)
4. `RareEarthSpinCache`: 15 mK Microwave-Coupled 171Yb3+:YVO4 Spin L1 Cache (Nature 580, 201, 2020; Nature 602, 408, 2022)
5. `BivariateBicycleMemoryBank`: Bivariate Bicycle Gross [[144,12,12]] qLDPC DRAM with In-Memory Compute (Nature 627, 778, 2024; arXiv:2506.03094, 2025)
6. `DeepSpinColdStorage`: ZEFOZ Eu3+:Y2SiO5 Nuclear Spin Ensemble Cold Storage with >10 hr T2 (Nature 517, 177, 2015; PRX Quantum 6, 010302, 2025)
7. `TrappedIonProcessor`: Quantinuum H2 QCCD Trapped-Ion Cluster (Science 385, 1327, 2024)
8. `NeutralAtomProcessor`: QuEra Rubidium-87 Zoned Neutral-Atom Array (Nature 626, 58, 2024)
"""

from __future__ import annotations

from dataclasses import dataclass

from hetq.config import HardwareArchitectureConfig, HardwareTier
from hetq.qec.error_correction_codes import (
    BivariateBicycleGrossCode,
    CultivatedMagicStateCode,
    PhaseRepetitionSpinCode,
    RotatedSurfaceCode,
    SteaneColorCode,
)


@dataclass
class SuperconductingProcessor:
    """
    General-Purpose Superconducting CPU Core (Google Willow ZXXZ Surface Code).
    Operates at 15 mK with a 1.1 us syndrome extraction cycle and 35 ns two-qubit gates.
    """

    code_distance: int = 19
    cycle_time_us: float = 1.1
    two_qubit_gate_time_ns: float = 35.0
    two_qubit_error: float = 3.5e-4
    t1_us: float = 150.0
    t2_us: float = 140.0
    num_cores: int = 8
    logical_qubits_per_core: int = 3
    tier: HardwareTier = HardwareTier.SUPERCONDUCTING_CPU

    @classmethod
    def from_config(cls, config: HardwareArchitectureConfig) -> "SuperconductingProcessor":
        return cls(
            code_distance=config.cpu_code_distance,
            cycle_time_us=config.cpu_cycle_time_us,
            two_qubit_gate_time_ns=config.cpu_two_qubit_gate_time_ns,
            two_qubit_error=config.cpu_two_qubit_error,
            t1_us=config.cpu_t1_us,
            t2_us=config.cpu_t2_us,
            num_cores=config.num_cpu_cores,
            logical_qubits_per_core=config.logical_qubits_per_cpu_core,
        )

    @property
    def qec_code(self) -> RotatedSurfaceCode:
        return RotatedSurfaceCode.isotropic(self.code_distance)

    @property
    def total_logical_qubits(self) -> int:
        return self.num_cores * self.logical_qubits_per_core

    def physical_qubits_for_active_qubits(self, active_logical_qubits: int) -> int:
        return self.qec_code.physical_qubits_for_logical(active_logical_qubits)

    def logical_gate_latency_us(self, is_two_qubit: bool = True) -> float:
        # Lattice surgery takes d cycles natively, or 2 cycles when using a pre-staged Bell pair
        cycles = self.code_distance if is_two_qubit else 1
        return cycles * self.cycle_time_us


@dataclass
class ApplicationSpecificAdderProcessor:
    """
    Dedicated Superconducting Ripple-Carry Adder Co-Processor (`ASQPU`) living inside
    the exact same 15 mK dilution refrigerator as the Superconducting CPU (zero M2O conversion).
    Accelerates Cuccaro/Gidney ripple-carry modular addition and Toffoli chains at 1.1 us/cycle
    via compact temp-AND T-state consumption (arXiv:2604.06319v1 §VI.A, Fig. 6).
    """

    code_distance: int = 19
    cycle_time_us: float = 1.1
    logical_qubits: int = 12
    two_qubit_error: float = 3.0e-4
    enabled: bool = True
    tier: HardwareTier = HardwareTier.ADDER_ASIC

    @classmethod
    def from_config(cls, config: HardwareArchitectureConfig) -> "ApplicationSpecificAdderProcessor":
        return cls(
            code_distance=config.cpu_code_distance,
            cycle_time_us=config.adder_asic_cycle_time_us,
            logical_qubits=config.adder_asic_logical_qubits,
            two_qubit_error=getattr(config, "adder_asic_two_qubit_error", config.cpu_two_qubit_error * 0.85),
            enabled=config.enable_adder_asic,
        )

    def physical_qubits(self, num_logical: int | None = None) -> int:
        if not self.enabled:
            return 0
        lq = self.logical_qubits if num_logical is None else max(0, int(num_logical))
        surf = RotatedSurfaceCode.isotropic(self.code_distance)
        return surf.physical_qubits_for_logical(lq)

    def physical_qubits_for_logical(self, num_logical: int) -> int:
        return self.physical_qubits(num_logical)

    def toffoli_execution_time_us(self, num_toffolis: int) -> float:
        if num_toffolis <= 0:
            return 0.0
        # Dedicated reaction-limited Gidney temp-AND ripple-carry layout executes Toffoli/MAJ/UMA
        # in 4.0 cycles (4.4 us at 1.1 us/cycle) instead of 10*d un-accelerated cycles
        cycles_per_toffoli = 4.0 if self.enabled else 10.0 * self.code_distance
        return num_toffolis * cycles_per_toffoli * self.cycle_time_us


@dataclass
class MagicStateFactory:
    """
    Cultivated Magic State Factory (`QSF`, Gidney, Newman, & Brooks, arXiv:2409.17595)
    coupled directly to the Superconducting CPU and Adder ASIC on `Bus 1`.
    Reduces per-unit factory footprint from 300 logical qubits (standard 15-to-1 factory) to
    6 logical surface-code patch equivalents (4,326 physical qubits per unit at d=19, or
    24 LQ = 17,304 physical qubits across 4 parallel units) with 12 multiplexed early-stage
    color-code cultivation slots per unit.
    """

    surface_distance: int = 19
    use_cultivation: bool = True
    num_factories: int = 4
    cultivation_logical_qubits: int = 6
    cultivated_logical_qubits_per_factory: int = 6
    parallel_slots_per_factory: int | None = None
    uncultivated_logical_qubits: int = 300
    uncultivated_logical_qubits_per_factory: int = 300
    cultivation_cycles: int = 16
    cycle_time_us: float = 1.1
    physical_error_rate: float = 3.5e-4
    output_error: float = 2.0e-12
    tier: HardwareTier = HardwareTier.MAGIC_STATE_FACTORY

    @classmethod
    def from_config(cls, config: HardwareArchitectureConfig) -> "MagicStateFactory":
        return cls(
            surface_distance=config.cpu_code_distance,
            use_cultivation=config.use_cultivated_magic_states,
            num_factories=getattr(config, "num_magic_state_factories", 4)
            if config.use_cultivated_magic_states
            else 1,
            cultivation_logical_qubits=config.magic_factory_logical_qubits,
            cultivated_logical_qubits_per_factory=config.magic_factory_logical_qubits,
            uncultivated_logical_qubits=config.uncultivated_factory_logical_qubits,
            uncultivated_logical_qubits_per_factory=config.uncultivated_factory_logical_qubits,
            cultivation_cycles=config.magic_state_cultivation_cycles,
            cycle_time_us=config.cpu_cycle_time_us,
            physical_error_rate=config.cpu_two_qubit_error,
            output_error=config.magic_state_output_error,
        )

    @property
    def qec_code(self) -> CultivatedMagicStateCode:
        effective_cult_lq = (
            self.cultivation_logical_qubits
            if self.cultivation_logical_qubits != 6
            else self.cultivated_logical_qubits_per_factory
        )
        return CultivatedMagicStateCode(
            use_cultivation=self.use_cultivation,
            surface_distance=self.surface_distance,
            cultivation_logical_qubits=effective_cult_lq,
            cultivated_logical_qubits_per_factory=effective_cult_lq,
            parallel_slots_per_factory=self.parallel_slots_per_factory,
            uncultivated_logical_qubits_per_factory=self.uncultivated_logical_qubits,
            traditional_distillation_logical_qubits=self.uncultivated_logical_qubits,
            cultivation_cycles_per_t_state=self.cultivation_cycles,
            output_t_error=self.output_error,
        )

    def _resolve_num_factories(self, num_factories: int | None = None) -> int:
        if num_factories is not None:
            return max(0, int(num_factories))
        return max(1, self.num_factories) if self.use_cultivation else 1

    def logical_qubits_required(self, num_factories: int | None = None) -> int:
        factories = self._resolve_num_factories(num_factories)
        return factories * self.qec_code.logical_qubit_footprint

    def physical_qubits(self, num_factories: int | None = None) -> int:
        factories = self._resolve_num_factories(num_factories)
        return self.qec_code.physical_qubits_for_logical(factories)

    def magic_state_generation_time_us(
        self,
        num_factories: int | None = None,
        physical_error_rate: float | None = None,
    ) -> float:
        factories = max(1, self._resolve_num_factories(num_factories))
        p_err = self.physical_error_rate if physical_error_rate is None else float(physical_error_rate)
        unit_cycles = self.qec_code.factory_unit_cycles_per_t_state(p_err)
        return (unit_cycles * self.cycle_time_us) / float(factories)

    def throughput_t_states_per_second(
        self,
        num_factories: int | None = None,
        physical_error_rate: float | None = None,
    ) -> float:
        gen_us = max(1e-9, self.magic_state_generation_time_us(num_factories, physical_error_rate))
        return 1.0e6 / gen_us

    def t_gates_per_second(
        self,
        num_factories: int | None = None,
        physical_error_rate: float | None = None,
    ) -> float:
        return self.throughput_t_states_per_second(num_factories, physical_error_rate)


@dataclass
class RareEarthSpinCache:
    """
    L1 Spin Cache (`171Yb3+:YVO4` rare-earth-ion crystal at 15 mK coupled to an
    on-package 6.42 GHz superconducting microwave resonator with 675 MHz ZEFOZ clock
    transition; Kindem et al., Nature 580, 201 (2020); Ruskuc et al., Nature 602, 408 (2022)).
    T1 = 54.0 ms (0.054 s), T2 = 1.0 ms (0.0010 s under active syndrome extraction), eta = 54.0.
    Supports Anisotropic Phase-Repetition Contraction (`d_x x d_z` strip + 2 shared syndrome
    ancilla modes vs `d x d` 2D surface-code patch).
    """

    distance_z: int = 19
    distance_x: int = 3
    enable_1d_compression: bool = True
    t1_seconds: float = 0.054
    t2_seconds: float = 0.0010
    hyperfine_clock_mhz: float = 675.0
    cavity_frequency_ghz: float = 6.42
    syndrome_cycle_seconds: float = 28.0e-6
    noise_bias: float = 54.0
    transfer_time_us: float = 1.5
    tier: HardwareTier = HardwareTier.COMPRESSED_SPIN_L1_CACHE

    @classmethod
    def from_config(cls, config: HardwareArchitectureConfig) -> "RareEarthSpinCache":
        return cls(
            distance_z=config.spin_cache_z_distance,
            distance_x=getattr(config, "spin_cache_x_distance", 3),
            enable_1d_compression=config.enable_1d_spin_cache_compression,
            t1_seconds=config.spin_cache_t1_seconds,
            t2_seconds=config.spin_cache_t2_seconds,
            hyperfine_clock_mhz=getattr(config, "yb_yvo4_hyperfine_clock_mhz", 675.0),
            cavity_frequency_ghz=getattr(config, "spin_cache_cavity_frequency_ghz", 6.42),
            syndrome_cycle_seconds=getattr(config, "spin_cache_syndrome_cycle_seconds", 28.0e-6),
            noise_bias=config.spin_cache_noise_bias,
            transfer_time_us=config.spin_cache_transfer_time_us,
        )

    def physical_modes_for_cached_variables(
        self,
        num_cached_logical: int,
        distance_x: int | None = None,
    ) -> int:
        if num_cached_logical <= 0:
            return 0
        if self.enable_1d_compression:
            dx = self.distance_x if distance_x is None else int(distance_x)
            code = PhaseRepetitionSpinCode(
                distance_z=self.distance_z,
                distance_x=dx,
                noise_bias_t1_over_t2=self.noise_bias,
                t1_seconds=self.t1_seconds,
                t2_seconds=self.t2_seconds,
                syndrome_cycle_seconds=self.syndrome_cycle_seconds,
            )
            return code.physical_qubits_for_logical(num_cached_logical)
        # Uncompressed 2D Surface Code storage in STQM (Passive Hierarchical qLDPC baseline)
        surf = RotatedSurfaceCode.isotropic(self.distance_z)
        return surf.physical_qubits_for_logical(num_cached_logical)


# Canonical alias used by compiler and simulator
CompressedSpinCacheProcessor = RareEarthSpinCache


@dataclass
class BivariateBicycleMemoryBank:
    """
    High-density qLDPC Quantum Random-Access Memory (`Gross [[144,12,12]]` or
    `Tour-de-Gross [[288,12,18]]`, Nature 627, 778, 2024) with In-Memory
    Clifford Compute via cyclic shift automorphisms (Yoder et al., arXiv:2506.03094).
    Each Gross [[144,12,12]] module uses 144 data + 144 check = 288 physical qubits.
    When active PIM synthesis is enabled (`enable_in_memory_compute=True` without an
    external pivot patch), 1 of the 12 logical qubits per module is reserved as the
    intra-module synthesis pivot ancilla (`11` usable logical qubits per module ->
    `ceil(1230/11) = 112` modules = `32,256` physical qubits for 1,230 logical RAM qubits).
    """

    code_family: str = "gross_144_12_12"
    cycle_time_us: float = 100.0
    two_qubit_error: float = 2.0e-4
    enable_in_memory_compute: bool = True
    include_pivot_patch: bool = False
    usable_logical_per_module: int | None = None
    tier: HardwareTier = HardwareTier.GROSS_QLDPC_RAM

    @classmethod
    def from_config(cls, config: HardwareArchitectureConfig) -> "BivariateBicycleMemoryBank":
        return cls(
            code_family=config.ram_code_family,
            cycle_time_us=config.ram_cycle_time_us,
            two_qubit_error=config.ram_two_qubit_error,
            enable_in_memory_compute=config.enable_in_memory_qldpc_compute,
            include_pivot_patch=getattr(config, "in_memory_pivot_qubits_per_module", 0) > 0,
            usable_logical_per_module=getattr(config, "ram_usable_logical_per_module", 11),
        )

    @property
    def qec_code(self) -> BivariateBicycleGrossCode:
        reserve_pivot = self.enable_in_memory_compute and not self.include_pivot_patch
        if self.usable_logical_per_module is not None and self.usable_logical_per_module >= 12:
            reserve_pivot = False
        if "288" in self.code_family:
            return BivariateBicycleGrossCode.tour_de_gross_288_12_18(
                include_pivot=self.include_pivot_patch,
                reserve_pivot_logical=reserve_pivot,
            )
        return BivariateBicycleGrossCode.gross_144_12_12(
            include_pivot=self.include_pivot_patch,
            reserve_pivot_logical=reserve_pivot,
        )

    def num_modules(self, num_ram_logical_qubits: int) -> int:
        if num_ram_logical_qubits <= 0:
            return 0
        if self.usable_logical_per_module is not None and self.enable_in_memory_compute and not self.include_pivot_patch:
            import math
            return int(math.ceil(num_ram_logical_qubits / float(max(1, self.usable_logical_per_module))))
        return self.qec_code.num_modules_for_logical(num_ram_logical_qubits)

    def num_modules_for_logical(self, num_ram_logical_qubits: int) -> int:
        return self.num_modules(num_ram_logical_qubits)

    def physical_qubits_for_logical(
        self,
        num_ram_logical_qubits: int,
        surface_distance: int = 19,
    ) -> int:
        if num_ram_logical_qubits <= 0:
            return 0
        base_ram = self.num_modules(num_ram_logical_qubits) * self.qec_code.physical_qubits_per_module
        if not self.enable_in_memory_compute:
            # Passive RAQM requires 6 surface-code decompression/staging buffer patches on the bus
            surf = RotatedSurfaceCode.isotropic(surface_distance)
            return base_ram + surf.physical_qubits_for_logical(6)
        return base_ram

    def physical_qubits(self, num_ram_logical_qubits: int) -> int:
        return self.physical_qubits_for_logical(num_ram_logical_qubits)

    def physical_qubits_for_stored_variables(self, num_ram_logical_qubits: int) -> int:
        return self.physical_qubits(num_ram_logical_qubits)


@dataclass
class DeepSpinColdStorage:
    """
    Ultra-long-coherence ZEFOZ Hyperfine Nuclear Spin Ensemble Cold Storage (`151Eu3+:Y2SiO5` SSD tier)
    for quantum variables idle for seconds to hours (T1 = 23 days, T2 = 10 hours, PRX Quantum 2025; Nature 517, 177).
    """

    t1_seconds: float = 23.0 * 86400.0
    t2_seconds: float = 10.0 * 3600.0
    transfer_time_ms: float = 2.0
    passive_error_per_hour: float = 1.0e-6
    spin_modes_per_logical: int = 21
    tier: HardwareTier = HardwareTier.DEEP_SPIN_COLD_STORAGE

    @classmethod
    def from_config(cls, config: HardwareArchitectureConfig) -> "DeepSpinColdStorage":
        return cls(
            t1_seconds=getattr(config, "cold_storage_t1_seconds", 23.0 * 86400.0),
            t2_seconds=config.cold_storage_t2_seconds,
            transfer_time_ms=config.cold_storage_transfer_time_ms,
            passive_error_per_hour=config.cold_storage_passive_error_per_hour,
        )

    def physical_modes(self, num_cold_logical: int) -> int:
        return max(0, num_cold_logical) * self.spin_modes_per_logical

    def physical_qubits_for_logical(self, num_cold_logical: int) -> int:
        return self.physical_modes(num_cold_logical)

    def storage_fidelity_after_hours(self, duration_hours: float) -> float:
        return max(0.0, 1.0 - max(0.0, duration_hours) * self.passive_error_per_hour)



@dataclass
class TrappedIonProcessor:
    """
    Quantinuum H2 QCCD Trapped-Ion Processor (`171Yb+`, Science 385, 1327, 2024).
    Features native all-to-all ion shuttling, 99.94% two-qubit gate fidelity, and ~1.2 ms cycle time.
    """

    cycle_time_us: float = 1200.0
    two_qubit_error: float = 6.0e-4
    t2_seconds: float = 20.0
    color_code_distance: int = 7
    code_distance: int = 7
    tier: HardwareTier = HardwareTier.TRAPPED_ION_CLUSTER

    @classmethod
    def from_config(cls, config: HardwareArchitectureConfig) -> "TrappedIonProcessor":
        return cls(
            cycle_time_us=config.trapped_ion_cycle_time_us,
            two_qubit_error=config.trapped_ion_two_qubit_error,
            t2_seconds=config.trapped_ion_t2_seconds,
        )

    @property
    def qec_code(self) -> SteaneColorCode:
        return SteaneColorCode(distance=self.code_distance)

    def physical_qubits(self, num_logical: int) -> int:
        return self.qec_code.physical_qubits_for_logical(num_logical)

    def physical_qubits_for_logical(self, num_logical: int) -> int:
        return self.physical_qubits(num_logical)

    def circuit_execution_time_us(
        self,
        num_two_qubit_gates: int,
        circuit_depth: int,
        reference_code_distance: int | None = None,
    ) -> float:
        ref_d = 7 if reference_code_distance is None else max(1, int(reference_code_distance))
        d_scale = max(1.0, float(max(1, self.code_distance)) / float(ref_d))
        return (
            (max(1, circuit_depth) * 1.2 + max(1, num_two_qubit_gates) * 0.35)
            * self.cycle_time_us
            * d_scale
        )


@dataclass
class NeutralAtomProcessor:
    """
    QuEra Rubidium-87 (`87Rb`) Zoned Neutral-Atom Array Processor (Nature 626, 58, 2024).
    Supports parallel Rydberg entangling zones and high-capacity optical tweezer storage.
    """

    cycle_time_us: float = 1000.0
    two_qubit_error: float = 1.5e-3
    t2_seconds: float = 12.0
    rydberg_bias_eta: float = 12.5
    phys_per_logical: int = 24
    code_distance: int = 7
    tier: HardwareTier = HardwareTier.NEUTRAL_ATOM_CLUSTER

    @classmethod
    def from_config(cls, config: HardwareArchitectureConfig) -> "NeutralAtomProcessor":
        return cls(
            cycle_time_us=config.neutral_atom_cycle_time_us,
            two_qubit_error=config.neutral_atom_two_qubit_error,
            t2_seconds=config.neutral_atom_t2_seconds,
            rydberg_bias_eta=getattr(config, "neutral_atom_rydberg_bias_eta", 12.5),
            phys_per_logical=config.neutral_atom_phys_per_logical,
        )

    @property
    def qec_code(self) -> SteaneColorCode:
        return SteaneColorCode(distance=max(3, self.code_distance))

    def physical_qubits(self, num_logical: int) -> int:
        return self.qec_code.physical_qubits_for_logical(num_logical)

    def physical_qubits_for_logical(self, num_logical: int) -> int:
        return self.physical_qubits(num_logical)

    def circuit_execution_time_us(
        self,
        num_two_qubit_gates: int,
        circuit_depth: int,
        reference_code_distance: int | None = None,
    ) -> float:
        ref_d = 7 if reference_code_distance is None else max(1, int(reference_code_distance))
        d_scale = max(1.0, float(max(1, self.code_distance)) / float(ref_d))
        return (
            (max(1, circuit_depth) * 1.1 + max(1, num_two_qubit_gates) * 0.25)
            * self.cycle_time_us
            * d_scale
        )


