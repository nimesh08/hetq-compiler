"""
Physical interconnect bus models (`Bus 1` through `Bus 5`) connecting the heterogeneous
quantum motherboard tiers.

Interconnect Architecture:
- `Bus 1` (`OnChipSuperconductingBus`): Direct planar superconducting bump-bond inter-chip couplers
  inside the 15 mK dilution fridge (CPU <-> Adder ASIC & Magic State Factory, `0.25 us` = `250 ns`).
- `Bus 2` (`MicrowaveCavityBus`): On-chip 6.42 GHz superconducting coplanar waveguide microwave
  resonator coupling CPU transmons to 171Yb3+:YVO4 spin modes at 15 mK (`1.5 us` transversal transfer).
- `Bus 3` (`CryogenicCoaxialCouplerBus`): 26 long-range cryogenic coaxial/flip-chip `m`-couplers
  connecting Surface Code CPU patches to Bivariate Bicycle Gross [[144,12,12]] RAM via the
  Universal Cross-Code Adapter (`2.0 us` DMA prefetched vs `3.0 ms` un-prefetched).
- `Bus 4` (`OpticalTelecomSwitchBus`): Multi-cryostat / cross-modality 1550 nm C-band telecom
  optical switch supporting 5 network topologies and swept heralded EPR rates (1 kHz to 1 MHz).
- `Bus 5` (`CrossCodeLatticeSurgeryAdapterBus` & `IntraCrystalHyperfineBus`):
  (a) Cross-Code Lattice Surgery Adapter (`0.5 us` = `500 ns`) bridging Rotated Surface Code CPU,
      Gross BB Code RAM, and Cultivated Magic State Factory boundaries.
  (b) Intra-crystal RF/optical Hartmann-Hahn hyperfine spin transfer between electron spin L1 cache
      and deep ZEFOZ nuclear spin SSD ($T_1 = 23\text{ days}$, $T_2 = 10\text{ h}$).
"""

from __future__ import annotations

from dataclasses import dataclass

from hetq.config import HardwareArchitectureConfig, InterconnectTopology


@dataclass
class OnChipSuperconductingBus:
    """
    Bus 1: Direct on-chip planar superconducting bump-bond couplers (CPU <-> Adder ASIC & QSF).
    Operates entirely at 15 mK in the 5 GHz microwave domain.
    Latency: 250 ns (0.25 us) when using pre-shared/bump-bonded coupler bridge.
    """

    bump_latency_us: float = 0.25
    cycle_time_us: float = 1.1
    coupler_fidelity: float = 0.9985
    code_distance: int = 15
    requires_m2o_transduction: bool = False
    bus_name: str = "Bus1_OnChipPlanarSuperconducting"

    @classmethod
    def from_config(cls, config: HardwareArchitectureConfig) -> "OnChipSuperconductingBus":
        return cls(
            bump_latency_us=config.bus1_onchip_bump_latency_us,
            cycle_time_us=config.cpu_cycle_time_us,
            coupler_fidelity=1.0 - config.cpu_two_qubit_error,
            code_distance=config.cpu_code_distance,
        )

    def transfer_latency_us(self, prefetched_bell_pair: bool = True) -> float:
        if prefetched_bell_pair:
            return self.bump_latency_us
        return 2.0 * self.code_distance * self.cycle_time_us

    def transfer_logical_error(self) -> float:
        p_phys = 1.0 - self.coupler_fidelity
        return 0.03 * ((p_phys / 0.01) ** ((self.code_distance + 1) / 2.0))


@dataclass
class MicrowaveCavityBus:
    """
    Bus 2: On-chip 6.42 GHz superconducting coplanar waveguide microwave resonator
    coupling CPU transmons to the Rare-Earth-Ion Spin L1 Cache (171Yb3+:YVO4) at 15 mK.
    Latency: 1.5 us transversal microwave cavity transfer.
    """

    transfer_time_us: float = 1.5
    cpu_cycle_time_us: float = 1.1
    compressed_distance_x: int = 3
    cavity_coupling_fidelity: float = 0.999
    enable_1d_contraction: bool = True
    code_distance: int = 19
    requires_m2o_transduction: bool = False
    bus_name: str = "Bus2_6p42GHzMicrowaveCavityResonator"

    @classmethod
    def from_config(cls, config: HardwareArchitectureConfig) -> "MicrowaveCavityBus":
        return cls(
            transfer_time_us=config.bus2_microwave_cavity_latency_us,
            cpu_cycle_time_us=config.cpu_cycle_time_us,
            compressed_distance_x=getattr(config, "spin_cache_x_distance", 3),
            cavity_coupling_fidelity=config.spin_cache_cavity_coupling_fidelity,
            enable_1d_contraction=config.enable_spin_cache_1d_contraction,
            code_distance=config.cpu_code_distance,
        )

    def modes_transferred_per_logical(self) -> int:
        return (3 * self.code_distance) if self.enable_1d_contraction else (self.code_distance ** 2)

    def store_or_load_latency_us(self) -> float:
        # 1.8 us cavity transfer (1.5 us * 1.2 for d_x=3, or 1.5 us for d_x=1) + 3.3 us (3 CPU cycles)
        # boundary Hadamard gauge deformation when 1D/rectangular contraction is enabled;
        # without contraction, multiplexed cavity transfer across d^2 modes takes 3.5 * transfer_time_us (5.25 us).
        if self.enable_1d_contraction:
            cavity_us = self.transfer_time_us if self.compressed_distance_x == 1 else self.transfer_time_us * 1.2
            return round(cavity_us + 3.0 * self.cpu_cycle_time_us, 4)
        return round(self.transfer_time_us * 3.5, 4)

    def transfer_logical_error(self) -> float:
        from hetq.qec.error_correction_codes import PhaseRepetitionSpinCode

        p_mode = (1.0 - self.cavity_coupling_fidelity) * (1.0 if self.enable_1d_contraction else 2.2)
        spin_code = PhaseRepetitionSpinCode(
            distance_z=max(3, self.code_distance | 1),
            distance_x=3,
        )
        return spin_code.logical_error_per_cycle(
            p_mode,
            hold_duration_us=self.store_or_load_latency_us(),
        )


@dataclass
class CryogenicCoaxialCouplerBus:
    """
    Bus 3: 26 long-range cryogenic coaxial/flip-chip `m`-couplers connecting the
    Rotated Surface Code CPU to the Bivariate Bicycle Gross [[144,12,12]] qLDPC DRAM
    via a Universal Cross-Code Adapter.

    - Without `AsyncCrossCodeBellPrefetcher` (Synchronous Surgery):
      Every variable load/store stalls the CPU for `2 * max(d_CPU, d_RAM) * T_RAM`
      (1.9 ms to 3.8 ms per transfer!).
    - With `AsyncCrossCodeBellPrefetcher`:
      Cross-code Bell states are pre-compiled in background shadow adapter patches;
      critical-path DMA transfer takes only `2.0 us`!
    """

    cpu_cycle_time_us: float = 1.1
    ram_cycle_time_us: float = 100.0
    dma_prefetched_latency_us: float = 2.0
    cpu_distance: int = 19
    ram_distance: int = 12
    num_boundary_couplers: int = 26
    enable_async_bell_prefetch: bool = True
    coupler_error_rate: float = 3.5e-4
    requires_m2o_transduction: bool = False
    bus_name: str = "Bus3_CryogenicCoaxialCrossCodeBus"

    @classmethod
    def from_config(cls, config: HardwareArchitectureConfig) -> "CryogenicCoaxialCouplerBus":
        return cls(
            cpu_cycle_time_us=config.cpu_cycle_time_us,
            ram_cycle_time_us=config.ram_cycle_time_us,
            dma_prefetched_latency_us=config.bus3_cryo_coax_dma_latency_us,
            cpu_distance=config.cpu_code_distance,
            ram_distance=config.ram_code_distance,
            num_boundary_couplers=config.cross_code_boundary_couplers,
            enable_async_bell_prefetch=config.enable_async_bell_prefetch,
            coupler_error_rate=config.cpu_two_qubit_error,
        )

    def synchronous_surgery_latency_us(self) -> float:
        d_max = max(self.cpu_distance, self.ram_distance)
        return 2.0 * d_max * self.ram_cycle_time_us

    def critical_path_transfer_latency_us(self, cache_hit_prefetched_bell: bool = True) -> float:
        if self.enable_async_bell_prefetch and cache_hit_prefetched_bell:
            return self.dma_prefetched_latency_us
        return self.synchronous_surgery_latency_us()

    def background_bell_rebuild_time_us(self) -> float:
        return float(max(self.cpu_distance, self.ram_distance)) * self.ram_cycle_time_us

    def adapter_logical_error(self) -> float:
        d_eff = max(3, self.cpu_distance | 1)
        return 0.03 * ((self.coupler_error_rate / 0.008) ** ((d_eff + 1) / 2.0))


@dataclass
class OpticalTelecomSwitchBus:
    """
    Bus 4: Multi-Cryostat / Cross-Modality 1550 nm Telecom C-Band Optical Crossbar Switch.
    Supports 5 network topologies (`CHAIN`, `RING`, `STAR_HUB`, `GRID_2D`, `ALL_TO_ALL`),
    swept Poisson EPR generation rate `R_EPR` in [1 kHz, 1 MHz], and Cat-Entangler
    multi-target fanout.
    """

    topology: InterconnectTopology = InterconnectTopology.ALL_TO_ALL
    epr_generation_rate_hz: float = 100_000.0
    raw_bell_fidelity: float = 0.99
    distilled_bell_fidelity: float = 0.9999
    distillation_bell_pairs_consumed: int = 2
    fiber_loss_db_per_km: float = 0.2
    fiber_length_km: float = 0.05
    num_modules: int = 8
    wdm_multiplexing_channels: int = 8
    requires_m2o_transduction: bool = True
    bus_name: str = "Bus4_1550nmTelecomOpticalSwitch"

    @classmethod
    def from_config(cls, config: HardwareArchitectureConfig) -> "OpticalTelecomSwitchBus":
        return cls(
            topology=config.network_topology,
            epr_generation_rate_hz=config.optical_epr_generation_rate_hz,
            raw_bell_fidelity=config.optical_raw_bell_fidelity,
            distilled_bell_fidelity=getattr(config, "optical_distilled_bell_fidelity", 0.9999),
            fiber_loss_db_per_km=config.optical_fiber_loss_db_per_km,
            num_modules=max(2, config.num_cpu_cores),
        )

    def average_routing_hops(self) -> float:
        m = max(2, self.num_modules)
        if self.topology == InterconnectTopology.ALL_TO_ALL:
            return 1.0
        if self.topology == InterconnectTopology.STAR_HUB:
            return 2.0 * (1.0 - 1.0 / m)
        if self.topology == InterconnectTopology.GRID_2D:
            return 0.67 * (m ** 0.5)
        if self.topology == InterconnectTopology.RING:
            return m / 4.0
        # CHAIN topology
        return (m + 1.0) / 3.0

    def fiber_transmissivity(self) -> float:
        return 10.0 ** (-(self.fiber_loss_db_per_km * self.fiber_length_km) / 10.0)

    def mean_epr_pair_arrival_time_us(self) -> float:
        effective_rate = max(1.0, self.epr_generation_rate_hz * self.fiber_transmissivity())
        return (1.0e6 / effective_rate) * self.average_routing_hops()

    def distilled_bell_pair_infidelity(self, code_distance: int = 15) -> float:
        base_infid = max(1e-7, 1.0 - self.distilled_bell_fidelity)
        d_eff = max(3, code_distance | 1)
        return 0.03 * ((base_infid / 0.0025) ** ((d_eff + 1) / 2.0))

    def logical_bell_pair_latency_us(self, code_distance: int = 15, lookahead_prefetched: bool = True) -> float:
        """
        Compute expected logical Bell pair generation latency across `wdm_multiplexing_channels`
        (default 8 C-band WDM channels) for `code_distance` physical EPR pairs per logical patch.
        """
        wdm_channels = float(max(1, self.wdm_multiplexing_channels))
        raw_wait_us = self.mean_epr_pair_arrival_time_us() * float(code_distance) / wdm_channels
        if lookahead_prefetched:
            # Lookahead flow scheduler hides 85% of optical EPR generation latency behind local compute
            return max(2.0, raw_wait_us * 0.15)
        return max(2.0, raw_wait_us)


@dataclass
class CrossCodeLatticeSurgeryAdapterBus:
    """
    Bus 5: Universal Cross-Code Lattice Surgery Adapter bridging Rotated Surface Code CPU,
    Gross [[144,12,12]] Bivariate Bicycle qLDPC RAM, and Cultivated Magic State Factory boundaries
    (Swaroop et al., arXiv:2410.03628; Cohen et al., Sci. Adv. 2022).
    Latency: 500 ns (0.5 us) boundary merge/split handoff, zero M2O conversion!
    """

    adapter_latency_us: float = 0.5
    cpu_distance: int = 15
    target_distance: int = 12
    boundary_error_rate: float = 3.5e-4
    requires_m2o_transduction: bool = False
    bus_name: str = "Bus5_CrossCodeLatticeSurgeryAdapter"

    @classmethod
    def from_config(cls, config: HardwareArchitectureConfig) -> "CrossCodeLatticeSurgeryAdapterBus":
        return cls(
            adapter_latency_us=config.bus5_cross_code_adapter_latency_us,
            cpu_distance=config.cpu_code_distance,
            target_distance=config.ram_code_distance,
            boundary_error_rate=config.cpu_two_qubit_error,
        )

    def handoff_latency_us(self) -> float:
        return self.adapter_latency_us

    def adapter_logical_error(self) -> float:
        d_eff = max(3, self.cpu_distance | 1)
        return 0.03 * ((self.boundary_error_rate / 0.01) ** ((d_eff + 1) / 2.0))


@dataclass
class IntraCrystalHyperfineBus:
    """
    Bus 5b: Intra-crystal RF/optical Hartmann-Hahn hyperfine spin transfer between
    the Rare-Earth Electron Spin L1 Cache and Deep ZEFOZ Nuclear Spin Cold Storage
    (Zhong et al., Nature 517, 177; Wang et al., PRX Quantum 2025).
    Zero M2O conversion!
    """

    transfer_time_ms: float = 2.0
    transfer_fidelity: float = 0.9995
    code_distance: int = 19
    requires_m2o_transduction: bool = False
    bus_name: str = "Bus5b_IntraCrystalHyperfineSpinBus"

    @classmethod
    def from_config(cls, config: HardwareArchitectureConfig) -> "IntraCrystalHyperfineBus":
        return cls(
            transfer_time_ms=config.cold_storage_transfer_time_ms,
            transfer_fidelity=0.9995,
            code_distance=config.spin_cache_z_distance,
        )

    def transfer_latency_us(self, hidden_by_dma_prefetch: bool = True) -> float:
        if hidden_by_dma_prefetch:
            return 5.0  # Residual book-keeping overhead when prefetched ahead of epoch
        return self.transfer_time_ms * 1000.0

    def transfer_logical_error(self) -> float:
        p_phys = 1.0 - self.transfer_fidelity
        return 0.03 * ((p_phys / 0.01) ** ((self.code_distance + 1) / 2.0))

