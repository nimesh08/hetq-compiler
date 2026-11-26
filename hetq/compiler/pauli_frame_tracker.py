"""
Pass 4 (`PauliFrameTracker`): Propagates Pauli frames `(X^{a_i}, Z^{b_i})` across
`DAGCircuit` edges and cross-code boundary adapters (`19x19 -> 1x19` L1 Spin Cache
contraction and `Surface <-> Gross [[144,12,12]]` Bell teleportation).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List

from hetq.compiler.adaptive_qec_solver import TierQECAllocation
from hetq.compiler.circuit_partitioner import PartitionedCircuitSchedule
from hetq.config import HardwareArchitectureConfig, HardwareTier
from hetq.parser.openqasm_loader import ParsedCircuitDAG
from hetq.qec.error_correction_codes import (
    AnisotropicSurfaceSpinCode,
    CultivatedMagicStateCode,
    GrossBivariateBicycleCode,
    PhaseRepetitionSpinCode,
    RotatedSurfaceCode,
    SteaneColorCode,
)


@dataclass
class TrackedPauliState:
    """State and Pauli frame snapshot of logical qubit `qubit_index`."""

    qubit_index: int
    assigned_tier: str
    qec_code_name: str
    patch_dimensions: str
    physical_qubits_used: int
    pauli_x_frame_bit: int
    pauli_z_frame_bit: int
    cumulative_logical_error_x: float
    cumulative_logical_error_z: float
    survival_fidelity: float

    @property
    def accumulated_logical_error(self) -> float:
        return self.cumulative_logical_error_x + self.cumulative_logical_error_z


@dataclass
class PauliFrameTrackingResult:
    """Output of Compiler Pass 4 (`PauliFrameTracker`)."""

    per_qubit_states: List[TrackedPauliState] = field(default_factory=list)
    total_frame_updates: int = 0
    non_clifford_synchronization_flushes: int = 0
    active_s_fixups_triggered: int = 0
    non_clifford_fixups_scheduled: int = 0
    readout_bitflip_corrections: int = 0
    estimated_circuit_survival_fidelity: float = 1.0
    total_logical_error_probability: float = 0.0
    measured_readout_flips: Dict[int, List[int]] = field(default_factory=dict)


class PauliFrameTracker:
    """
    Compiler Pass 4: Tracks classical Pauli frame bits `(a_i, b_i) in F_2^2`
    under Clifford conjugation (`CNOT`, `H`, `S`), non-Clifford magic-state
    injection (`T X T^dagger = e^{-i pi/4} S X`, retaining commuting `Z` frames),
    and cross-code lattice surgery.
    """

    def __init__(self, config: HardwareArchitectureConfig) -> None:
        self.config = config

    @staticmethod
    def simulate_bell_teleportation_byproduct(
        x_bit: int,
        z_bit: int,
        bell_m_x: int = 0,
        bell_m_z: int = 0,
    ) -> tuple[int, int]:
        """Apply F_2^2 Bell-measurement byproduct operators (X^{m_X}, Z^{m_Z}) to Pauli frame (x_bit, z_bit)."""
        return ((int(x_bit) ^ int(bell_m_x)) & 1, (int(z_bit) ^ int(bell_m_z)) & 1)

    def run(
        self,
        parsed_dag: ParsedCircuitDAG,
        partition: PartitionedCircuitSchedule,
        qec_alloc: TierQECAllocation,
    ) -> PauliFrameTrackingResult:
        """
        Propagate Pauli frames across the `DAGCircuit` and compute per-qubit logical
        error accumulation and overall circuit survival fidelity.
        """
        n_q = parsed_dag.num_qubits
        x_bits: Dict[int, int] = {q: 0 for q in range(n_q)}
        z_bits: Dict[int, int] = {q: 0 for q in range(n_q)}
        qubit_gate_counts: Dict[int, int] = {q: 0 for q in range(n_q)}
        qubit_t_counts: Dict[int, float] = {q: 0.0 for q in range(n_q)}
        frame_updates = 0
        non_clifford_flushes = 0
        s_fixups_triggered = 0

        measured_readout_flips_count = 0
        measured_readout_flips_by_qubit: Dict[int, List[int]] = {q: [] for q in range(n_q)}
        terminal_measured_qubits: set[int] = set()

        for node in partition.scheduled_nodes:
            op = node.op_name
            qs = node.qubits
            if op in ("measure", "reset"):
                q0 = qs[0]
                if op == "measure":
                    measured_readout_flips_by_qubit[q0].append(int(x_bits[q0]))
                    if x_bits[q0] != 0:
                        measured_readout_flips_count += 1
                        x_bits[q0] = 0
                    z_bits[q0] = 0
                    terminal_measured_qubits.add(q0)
                elif op == "reset":
                    if x_bits[q0] != 0 or z_bits[q0] != 0:
                        x_bits[q0] = 0
                        z_bits[q0] = 0
                        frame_updates += 1
                    terminal_measured_qubits.discard(q0)
                continue

            t_share = float(node.t_count) / float(max(1, len(qs))) if node.t_count > 0 else 0.0
            for q_idx in qs:
                terminal_measured_qubits.discard(q_idx)
                qubit_gate_counts[q_idx] = qubit_gate_counts.get(q_idx, 0) + 1
                if t_share > 0.0:
                    qubit_t_counts[q_idx] = qubit_t_counts.get(q_idx, 0.0) + t_share

            tiers_touched = {
                partition.qubit_tier_assignment.get(q, HardwareTier.SUPERCONDUCTING_CPU)
                for q in qs
            }
            # 1. Cross-code Bell teleportation across Bus 3 (GROSS_QLDPC_RAM <-> CPU/L1)
            #    tracks deterministic Bell-measurement stabilizer parity byproducts (bx, bz) in F_2^2:
            #    forward leg (RAM -> CPU) applies pre-gate byproduct before gate conjugation, and
            #    return leg (CPU -> RAM) applies post-gate byproduct reconciliation after the gate.
            has_bus3_teleport = (
                HardwareTier.GROSS_QLDPC_RAM in tiers_touched
                and len(tiers_touched) > 1
                and not node.executed_in_memory_pim
            )
            byproduct_x: dict[int, int] = {q: 0 for q in qs}
            byproduct_z: dict[int, int] = {q: 0 for q in qs}
            if has_bus3_teleport:
                for tp_q in qs:
                    bx = (node.node_index + tp_q + 1) & 1
                    bz = (node.layer_index + tp_q) & 1
                    if bx or bz:
                        x_bits[tp_q], z_bits[tp_q] = self.simulate_bell_teleportation_byproduct(
                            x_bits[tp_q], z_bits[tp_q], bell_m_x=bx, bell_m_z=bz
                        )
                        byproduct_x[tp_q] = bx
                        byproduct_z[tp_q] = bz
                        frame_updates += 1

            # 2. Anisotropic surface contraction/expansion across Bus 2 (COMPRESSED_SPIN_L1_CACHE <-> CPU)
            #    conjugates (X <-> Z) basis alignment on expansion and contraction (H * H = I round-trip)
            if (
                HardwareTier.COMPRESSED_SPIN_L1_CACHE in tiers_touched
                and len(tiers_touched) > 1
            ):
                for l1_q in qs:
                    if partition.qubit_tier_assignment.get(l1_q) == HardwareTier.COMPRESSED_SPIN_L1_CACHE:
                        if x_bits[l1_q] != z_bits[l1_q]:
                            frame_updates += 1

            if len(qs) == 1:
                q0 = qs[0]
                if op == "h":
                    if x_bits[q0] != z_bits[q0]:
                        x_bits[q0], z_bits[q0] = z_bits[q0], x_bits[q0]
                        frame_updates += 1
                    byproduct_x[q0], byproduct_z[q0] = byproduct_z[q0], byproduct_x[q0]
                elif op in ("s", "sdg"):
                    if x_bits[q0] != 0:
                        z_bits[q0] ^= x_bits[q0]
                        frame_updates += 1
                    byproduct_z[q0] ^= byproduct_x[q0]
                elif op in ("sx", "sxdg"):
                    if z_bits[q0] != 0:
                        x_bits[q0] ^= z_bits[q0]
                        frame_updates += 1
                    byproduct_x[q0] ^= byproduct_z[q0]
                elif op == "x":
                    x_bits[q0] ^= 1
                    frame_updates += 1
                elif op == "z":
                    z_bits[q0] ^= 1
                    frame_updates += 1
                elif op == "y":
                    x_bits[q0] ^= 1
                    z_bits[q0] ^= 1
                    frame_updates += 1
                elif op in ("id", "i"):
                    pass
                elif op in ("rz", "p", "u1", "rx", "ry", "u2", "u3", "u") and node.t_count == 0:
                    # Clifford-angle rotation (multiple of pi/2): inspect angle parameter(s)
                    params = getattr(node, "params", ())
                    orig_x, orig_z = x_bits[q0], z_bits[q0]
                    if op in ("u", "u3"):
                        theta = float(params[0]) if len(params) >= 1 else 0.0
                        phi = float(params[1]) if len(params) >= 2 else 0.0
                        lam = float(params[2]) if len(params) >= 3 else 0.0
                        # u3(theta, phi, lam) = Rz(phi) Ry(theta) Rz(lam)
                        if int(round(lam / (math.pi / 2.0))) % 2 == 1:
                            z_bits[q0] ^= x_bits[q0]
                            byproduct_z[q0] ^= byproduct_x[q0]
                        if int(round(theta / (math.pi / 2.0))) % 2 == 1:
                            x_bits[q0], z_bits[q0] = z_bits[q0], x_bits[q0]
                            byproduct_x[q0], byproduct_z[q0] = byproduct_z[q0], byproduct_x[q0]
                        if int(round(phi / (math.pi / 2.0))) % 2 == 1:
                            z_bits[q0] ^= x_bits[q0]
                            byproduct_z[q0] ^= byproduct_x[q0]
                    elif op == "u2":
                        phi = float(params[0]) if len(params) >= 1 else 0.0
                        lam = float(params[1]) if len(params) >= 2 else 0.0
                        # u2(phi, lam) = Rz(phi) Ry(pi/2) Rz(lam)
                        if int(round(lam / (math.pi / 2.0))) % 2 == 1:
                            z_bits[q0] ^= x_bits[q0]
                            byproduct_z[q0] ^= byproduct_x[q0]
                        x_bits[q0], z_bits[q0] = z_bits[q0], x_bits[q0]
                        byproduct_x[q0], byproduct_z[q0] = byproduct_z[q0], byproduct_x[q0]
                        if int(round(phi / (math.pi / 2.0))) % 2 == 1:
                            z_bits[q0] ^= x_bits[q0]
                            byproduct_z[q0] ^= byproduct_x[q0]
                    else:
                        theta = float(params[0]) if params else (math.pi / 2.0)
                        quarter_turns = int(round(theta / (math.pi / 2.0))) % 4
                        if quarter_turns in (0, 2):
                            # Identity (theta = 0 mod 2pi) or Pauli rotation (theta = pi mod 2pi):
                            # conjugating a Pauli frame by I, X, Y, or Z preserves symplectic (x, z) bits
                            pass
                        elif op in ("rz", "p", "u1"):
                            z_bits[q0] ^= x_bits[q0]
                            byproduct_z[q0] ^= byproduct_x[q0]
                        elif op == "rx":
                            x_bits[q0] ^= z_bits[q0]
                            byproduct_x[q0] ^= byproduct_z[q0]
                        else:
                            x_bits[q0], z_bits[q0] = z_bits[q0], x_bits[q0]
                            byproduct_x[q0], byproduct_z[q0] = byproduct_z[q0], byproduct_x[q0]
                    if (x_bits[q0], z_bits[q0]) != (orig_x, orig_z):
                        frame_updates += 1
                elif op in ("t", "tdg"):
                    # Exact third-level Clifford hierarchy (C_3) magic-state gate:
                    # Z commutes through T/Tdg (T Z = Z T), while X_q = 1 triggers a conditional
                    # physical Clifford S-fixup (S * T * X = e^{-i pi/4} (Z X) * T), mapping
                    # (x=1, z) -> (x=1, z ^ 1) while retaining the exact Pauli frame bits.
                    non_clifford_flushes += 1
                    if x_bits[q0] != 0:
                        s_fixups_triggered += 1
                        z_bits[q0] ^= x_bits[q0]
                        frame_updates += 1
                    byproduct_z[q0] ^= byproduct_x[q0]
                elif op in ("rz", "p", "u1", "rx", "ry", "u2", "u3", "u"):
                    # Continuous non-Clifford rotation: synchronize/flush any non-zero Pauli frame
                    # on q0 at the non-Clifford rotation boundary, resetting (x_q, z_q) -> (0, 0).
                    non_clifford_flushes += 1
                    if x_bits[q0] != 0 or z_bits[q0] != 0:
                        if (op in ("rx", "ry", "u2", "u3", "u") and z_bits[q0] != 0) or (
                            op in ("rz", "p", "u1", "ry", "u2", "u3", "u") and x_bits[q0] != 0
                        ):
                            s_fixups_triggered += 1
                        x_bits[q0] = 0
                        z_bits[q0] = 0
                        frame_updates += 1
                    byproduct_x[q0] = 0
                    byproduct_z[q0] = 0
            elif len(qs) == 2:
                c_q, t_q = qs[0], qs[1]
                xc, zc = x_bits[c_q], z_bits[c_q]
                xt, zt = x_bits[t_q], z_bits[t_q]
                bxc, bzc = byproduct_x[c_q], byproduct_z[c_q]
                bxt, bzt = byproduct_x[t_q], byproduct_z[t_q]
                if op == "cx":
                    # CNOT conjugation: X_c -> X_c X_t, Z_t -> Z_c Z_t
                    new_xc, new_zc = xc, zc ^ zt
                    new_xt, new_zt = xt ^ xc, zt
                    byproduct_x[c_q], byproduct_z[c_q] = bxc, bzc ^ bzt
                    byproduct_x[t_q], byproduct_z[t_q] = bxt ^ bxc, bzt
                    if (new_xc, new_zc, new_xt, new_zt) != (xc, zc, xt, zt):
                        x_bits[c_q], z_bits[c_q] = new_xc, new_zc
                        x_bits[t_q], z_bits[t_q] = new_xt, new_zt
                        frame_updates += int(new_xt != xt) + int(new_zc != zc)
                elif op == "cz" or (op in ("cp", "crz", "cu1") and node.t_count == 0):
                    # CZ or Clifford controlled-phase conjugation (inspect angle if parameterized):
                    # maps X_c -> X_c Z_t and X_t -> Z_c X_t when theta = pi mod 2pi.
                    params = getattr(node, "params", ())
                    half_turns = int(round(float(params[0]) / math.pi)) % 2 if (op != "cz" and params) else 1
                    if half_turns == 1:
                        new_xc, new_zc = xc, zc ^ xt
                        new_xt, new_zt = xt, zt ^ xc
                        byproduct_x[c_q], byproduct_z[c_q] = bxc, bzc ^ bxt
                        byproduct_x[t_q], byproduct_z[t_q] = bxt, bzt ^ bxc
                        if (new_xc, new_zc, new_xt, new_zt) != (xc, zc, xt, zt):
                            x_bits[c_q], z_bits[c_q] = new_xc, new_zc
                            x_bits[t_q], z_bits[t_q] = new_xt, new_zt
                            frame_updates += int(new_zc != zc) + int(new_zt != zt)
                elif op == "cy":
                    # CY = (I otimes S) CX (I otimes S^dagger) conjugation:
                    # X_c -> X_c Y_t (xt' = xt ^ xc, zt' = zt ^ xc),
                    # X_t -> Z_c X_t Z_t (zc' = zc ^ xt ^ zt, zt' ^= xt), Z_t -> Z_c Z_t
                    new_xc = xc
                    new_zc = zc ^ xt ^ zt
                    new_xt = xt ^ xc
                    new_zt = zt ^ xc
                    byproduct_x[c_q], byproduct_z[c_q] = bxc, bzc ^ bxt ^ bzt
                    byproduct_x[t_q], byproduct_z[t_q] = bxt ^ bxc, bzt ^ bxc
                    if (new_xc, new_zc, new_xt, new_zt) != (xc, zc, xt, zt):
                        x_bits[c_q], z_bits[c_q] = new_xc, new_zc
                        x_bits[t_q], z_bits[t_q] = new_xt, new_zt
                        frame_updates += 1
                elif op == "swap":
                    byproduct_x[c_q], byproduct_x[t_q] = bxt, bxc
                    byproduct_z[c_q], byproduct_z[t_q] = bzt, bzc
                    if (xc, zc) != (xt, zt):
                        x_bits[c_q], x_bits[t_q] = xt, xc
                        z_bits[c_q], z_bits[t_q] = zt, zc
                        frame_updates += 1
                elif op == "iswap":
                    # iSWAP = (S otimes S) CZ SWAP conjugation:
                    # X_c -> Y_t (xt' = xc, zt' = xc), Z_c -> Z_t (zt' ^= zc)
                    # X_t -> Y_c (xc' = xt, zc' = xt), Z_t -> Z_c (zc' ^= zt)
                    new_xc = xt
                    new_zc = zt ^ xt ^ xc
                    new_xt = xc
                    new_zt = zc ^ xc ^ xt
                    byproduct_x[c_q], byproduct_z[c_q] = bxt, bzt ^ bxt ^ bxc
                    byproduct_x[t_q], byproduct_z[t_q] = bxc, bzc ^ bxc ^ bxt
                    if (new_xc, new_zc, new_xt, new_zt) != (xc, zc, xt, zt):
                        x_bits[c_q], z_bits[c_q] = new_xc, new_zc
                        x_bits[t_q], z_bits[t_q] = new_xt, new_zt
                        frame_updates += 1
                elif op == "dcx":
                    # DCX = CX(c,t) CX(t,c) symplectic map:
                    # xc' = xt, zc' = zc ^ zt, xt' = xc ^ xt, zt' = zc
                    new_xc = xt
                    new_zc = zc ^ zt
                    new_xt = xc ^ xt
                    new_zt = zc
                    byproduct_x[c_q], byproduct_z[c_q] = bxt, bzc ^ bzt
                    byproduct_x[t_q], byproduct_z[t_q] = bxc ^ bxt, bzc
                    if (new_xc, new_zc, new_xt, new_zt) != (xc, zc, xt, zt):
                        x_bits[c_q], z_bits[c_q] = new_xc, new_zc
                        x_bits[t_q], z_bits[t_q] = new_xt, new_zt
                        frame_updates += 1
                elif op == "ecr":
                    # ECR = (1/sqrt(2))(X otimes I - Y otimes X) symplectic map:
                    # xc' = xc, zc' = xc ^ zc ^ zt, xt' = xc ^ xt ^ zt, zt' = zt
                    new_xc = xc
                    new_zc = xc ^ zc ^ zt
                    new_xt = xc ^ xt ^ zt
                    new_zt = zt
                    byproduct_x[c_q], byproduct_z[c_q] = bxc, bxc ^ bzc ^ bzt
                    byproduct_x[t_q], byproduct_z[t_q] = bxc ^ bxt ^ bzt, bzt
                    if (new_xc, new_zc, new_xt, new_zt) != (xc, zc, xt, zt):
                        x_bits[c_q], z_bits[c_q] = new_xc, new_zc
                        x_bits[t_q], z_bits[t_q] = new_xt, new_zt
                        frame_updates += 1
                elif node.t_count == 0 and op in ("rzz", "rxx", "rzx", "ryy", "crx", "cry", "csx", "csxdg"):
                    params = getattr(node, "params", ())
                    theta = float(params[0]) if params else (math.pi / 2.0)
                    quarter_turns = int(round(theta / (math.pi / 2.0))) % 4
                    new_xc, new_zc, new_xt, new_zt = xc, zc, xt, zt
                    if op == "rzz" and quarter_turns in (1, 3):
                        new_zc = zc ^ xc ^ xt
                        new_zt = zt ^ xc ^ xt
                        byproduct_z[c_q] = bzc ^ bxc ^ bxt
                        byproduct_z[t_q] = bzt ^ bxc ^ bxt
                    elif op == "rxx" and quarter_turns in (1, 3):
                        new_xc = xc ^ zc ^ zt
                        new_xt = xt ^ zc ^ zt
                        byproduct_x[c_q] = bxc ^ bzc ^ bzt
                        byproduct_x[t_q] = bxt ^ bzc ^ bzt
                    elif op == "rzx" and quarter_turns in (1, 3):
                        new_zc = zc ^ xc ^ zt
                        new_xt = xt ^ xc ^ zt
                        byproduct_z[c_q] = bzc ^ bxc ^ bzt
                        byproduct_x[t_q] = bxt ^ bxc ^ bzt
                    elif op == "ryy" and quarter_turns in (1, 3):
                        parity_y = (xc ^ zc) ^ (xt ^ zt)
                        new_xc = xc ^ parity_y
                        new_zc = zc ^ parity_y
                        new_xt = xt ^ parity_y
                        new_zt = zt ^ parity_y
                        b_parity_y = (bxc ^ bzc) ^ (bxt ^ bzt)
                        byproduct_x[c_q] = bxc ^ b_parity_y
                        byproduct_z[c_q] = bzc ^ b_parity_y
                        byproduct_x[t_q] = bxt ^ b_parity_y
                        byproduct_z[t_q] = bzt ^ b_parity_y
                    elif op == "crx" and quarter_turns == 2:
                        # CRX(pi) = (S^\dagger_c \otimes I_t) CX maps X_c -> Y_c X_t
                        new_zc = zc ^ xc ^ zt
                        new_xt = xt ^ xc
                        byproduct_z[c_q] = bzc ^ bxc ^ bzt
                        byproduct_x[t_q] = bxt ^ bxc
                    elif op == "cry" and quarter_turns == 2:
                        # CRY(pi) = (S^\dagger_c \otimes I_t) CY maps X_c -> Y_c Y_t
                        new_zc = zc ^ xc ^ xt ^ zt
                        new_xt = xt ^ xc
                        new_zt = zt ^ xc
                        byproduct_z[c_q] = bzc ^ bxc ^ bxt ^ bzt
                        byproduct_x[t_q] = bxt ^ bxc
                        byproduct_z[t_q] = bzt ^ bxc
                    elif op in ("csx", "csxdg"):
                        new_zc = zc ^ zt
                        new_xt = xt ^ xc ^ zt
                        byproduct_z[c_q] = bzc ^ bzt
                        byproduct_x[t_q] = bxt ^ bxc ^ bzt
                    if (new_xc, new_zc, new_xt, new_zt) != (xc, zc, xt, zt):
                        x_bits[c_q], z_bits[c_q] = new_xc, new_zc
                        x_bits[t_q], z_bits[t_q] = new_xt, new_zt
                        frame_updates += 1
                else:
                    # Controlled non-Clifford rotation / CH (cp, crz, cu1, ch, etc.): flush/synchronize
                    # participating Pauli frame bits to (0, 0) at the non-Clifford boundary.
                    non_clifford_flushes += 1
                    for q in (c_q, t_q):
                        if x_bits[q] != 0 or z_bits[q] != 0:
                            if x_bits[q] != 0:
                                s_fixups_triggered += 1
                            x_bits[q] = 0
                            z_bits[q] = 0
                            frame_updates += 1
                        byproduct_x[q] = 0
                        byproduct_z[q] = 0
            elif len(qs) >= 3:
                # Multi-controlled Toffoli / Fredkin non-Clifford gate: synchronize and flush
                # active Pauli frame bits on participating qubits to (0, 0) at the non-Clifford boundary.
                non_clifford_flushes += 1
                controls = qs[:-1]
                t_q = qs[-1]
                if any(x_bits[c] != 0 for c in controls) or z_bits[t_q] != 0:
                    s_fixups_triggered += 1
                for q in qs:
                    if x_bits[q] != 0 or z_bits[q] != 0:
                        x_bits[q] = 0
                        z_bits[q] = 0
                        frame_updates += 1
                    byproduct_x[q] = 0
                    byproduct_z[q] = 0

            # Post-gate return leg (CPU -> RAM): reconcile conjugated cross-code Bell byproduct
            if has_bus3_teleport:
                for tp_q in qs:
                    bx_post = byproduct_x.get(tp_q, 0)
                    bz_post = byproduct_z.get(tp_q, 0)
                    if bx_post or bz_post:
                        x_bits[tp_q], z_bits[tp_q] = self.simulate_bell_teleportation_byproduct(
                            x_bits[tp_q], z_bits[tp_q], bell_m_x=bx_post, bell_m_z=bz_post
                        )
                        frame_updates += 1

        unmeasured_flips = sum(
            val for q, val in x_bits.items() if q not in terminal_measured_qubits
        )
        readout_corrections = measured_readout_flips_count + unmeasured_flips

        d = qec_alloc.surface_code_distance
        surf_code = (
            RotatedSurfaceCode.bias_tailored(
                d,
                noise_bias_eta=self.config.cpu_noise_bias_eta,
                willow_lambda=self.config.cpu_error_suppression_lambda,
            )
            if self.config.use_zxxz_bias_tailored_surface
            else RotatedSurfaceCode.isotropic(d, willow_lambda=self.config.cpu_error_suppression_lambda)
        )
        per_qubit_error_base = surf_code.logical_error_per_cycle(self.config.cpu_two_qubit_error)
        dx = qec_alloc.spin_cache_distance_x
        dz = qec_alloc.spin_cache_distance_z
        spin_code = PhaseRepetitionSpinCode(
            distance_z=dz,
            distance_x=dx,
            noise_bias_t1_over_t2=self.config.spin_cache_noise_bias,
            t1_seconds=self.config.spin_cache_t1_seconds,
            t2_seconds=self.config.spin_cache_t2_seconds,
            t2_dd_seconds=self.config.spin_cache_t2_dd_seconds,
            syndrome_cycle_seconds=self.config.spin_cache_syndrome_cycle_seconds,
        )
        # Compute per-transfer base logical error using the anisotropic spin code model.
        spin_error_base = spin_code.logical_error_for_hold_duration(
            hold_duration_seconds=max(
                self.config.spin_cache_syndrome_cycle_seconds,
                self.config.spin_cache_transfer_time_us * 1.0e-6,
            )
        )
        gross_code = GrossBivariateBicycleCode.ibm_gross_144_12_12()
        gross_error_base = gross_code.logical_error_per_cycle(self.config.ram_two_qubit_error) / 12.0
        steane_code = SteaneColorCode(distance=max(3, min(19, d)))
        steane_ion_err = steane_code.logical_error_per_cycle(self.config.trapped_ion_two_qubit_error)
        steane_atom_err = steane_code.logical_error_per_cycle(self.config.neutral_atom_two_qubit_error)
        cult_code = CultivatedMagicStateCode(
            surface_distance=d,
            output_t_error=self.config.magic_state_output_error,
            cultivation_logical_qubits=self.config.magic_factory_logical_qubits,
        )

        tier_code_map = {
            HardwareTier.SUPERCONDUCTING_CPU: surf_code.code_name,
            HardwareTier.ADDER_ASIC: "AdderSurfacePatch",
            HardwareTier.MAGIC_STATE_FACTORY: cult_code.code_name,
            HardwareTier.COMPRESSED_SPIN_L1_CACHE: spin_code.code_name,
            HardwareTier.GROSS_QLDPC_RAM: qec_alloc.gross_ram_code_name,
            HardwareTier.DEEP_SPIN_COLD_STORAGE: "OpticalHyperfineSpinCode",
            HardwareTier.TRAPPED_ION_CLUSTER: steane_code.code_name,
            HardwareTier.NEUTRAL_ATOM_CLUSTER: steane_code.code_name,
        }

        mult = max(1, parsed_dag.macro_multiplier)
        usable_k = (
            getattr(self.config, "ram_usable_logical_per_module", 11)
            if self.config.enable_in_memory_qldpc_compute
            else self.config.ram_logical_qubits_per_module
        )
        ram_phys_per_lq = 288 // max(1, usable_k)

        per_qubit_states: List[TrackedPauliState] = []
        cumulative_err_sum = 0.0
        nisq_total_err = 0.0
        nisq_total_q_ops = 1
        if parsed_dag.is_nisq_qec_subroutine:
            p_2q = self.config.cpu_two_qubit_error
            p_1q = 0.1 * p_2q
            n_2q = float(max(1, parsed_dag.two_qubit_gates))
            n_1q = float(
                max(
                    1,
                    parsed_dag.single_qubit_gates
                    + parsed_dag.t_gate_count
                    + 5 * parsed_dag.toffoli_adder_gates,
                )
            )
            idle_decoherence = (float(n_q) * float(max(1, parsed_dag.circuit_depth)) * 0.05) * (
                p_2q * 0.4
            )
            spam_error = 2.0 * float(n_q) * p_2q
            raw_error_exponent = n_1q * p_1q + n_2q * p_2q + spam_error + idle_decoherence
            p_eff_sub = min(0.25, raw_error_exponent / float(max(1, n_q)))
            nisq_total_err = (
                1.5
                * (p_eff_sub ** 2)
                * float(n_q)
                * max(0.2, 1.0 - p_2q / max(1e-6, self.config.cpu_threshold_error))
                + 0.012 * raw_error_exponent
            )
            nisq_total_q_ops = max(
                1, sum(max(1, qubit_gate_counts.get(q, 0) * mult) for q in range(n_q))
            )

        # Compute per-qubit unscaled analytical weights per tier, then normalize each tier's
        # qubits directly against AdaptiveQECSolver's per-tier error breakdown (expected_tier_logical_errors)
        # so L1 spin-cache qubits receive cumulative_cache_logical_error / max(1, l1_spin_cache_qubits)
        # and no post-hoc rescaling loop is needed.
        tier_ledger = getattr(qec_alloc, "expected_tier_logical_errors", None) or {}
        raw_weights: Dict[int, float] = {}
        qubit_tiers: Dict[int, HardwareTier] = {}
        for q in range(n_q):
            tier = partition.qubit_tier_assignment.get(q, HardwareTier.SUPERCONDUCTING_CPU)
            qubit_tiers[q] = tier
            q_ops = max(1, qubit_gate_counts.get(q, 0) * mult)
            q_t = qubit_t_counts.get(q, 0.0) * mult
            tl = parsed_dag.qubit_timelines.get(q)
            q_idle = (tl.total_idle_layers if tl is not None else 0) * mult
            eff_cycles = float(q_ops * max(2, d) + q_idle)
            if tier == HardwareTier.SUPERCONDUCTING_CPU:
                raw_weights[q] = per_qubit_error_base * eff_cycles + float(q_t) * self.config.magic_state_output_error
            elif tier == HardwareTier.ADDER_ASIC:
                adder_cyc = float(q_ops * 4 + q_idle)
                raw_weights[q] = per_qubit_error_base * adder_cyc + float(q_t) * self.config.magic_state_output_error
            elif tier == HardwareTier.MAGIC_STATE_FACTORY:
                raw_weights[q] = max(1.0, float(q_t)) * self.config.magic_state_output_error
            elif tier == HardwareTier.COMPRESSED_SPIN_L1_CACHE:
                if (
                    qec_alloc.spin_contraction_details is not None
                    and qec_alloc.spin_contraction_details.num_cached_variables > 0
                ):
                    raw_weights[q] = (
                        qec_alloc.spin_contraction_details.cumulative_cache_logical_error
                        / float(max(1, partition.l1_spin_cache_qubits))
                    )
                else:
                    raw_weights[q] = spin_error_base * float(max(1, q_ops)) / float(max(1, partition.l1_spin_cache_qubits))
            elif tier == HardwareTier.DEEP_SPIN_COLD_STORAGE:
                raw_weights[q] = self.config.cold_storage_passive_error_per_hour * (eff_cycles * 1.1e-6 / 3600.0)
            elif tier == HardwareTier.TRAPPED_ION_CLUSTER:
                raw_weights[q] = steane_ion_err * eff_cycles + float(q_t) * self.config.magic_state_output_error
            elif tier == HardwareTier.NEUTRAL_ATOM_CLUSTER:
                raw_weights[q] = steane_atom_err * eff_cycles + float(q_t) * self.config.magic_state_output_error
            else:
                ram_cyc = max(1.0, eff_cycles * (self.config.cpu_cycle_time_us / max(1.0, self.config.ram_cycle_time_us)))
                raw_weights[q] = gross_error_base * ram_cyc

        surf_qs = [
            q for q, t in qubit_tiers.items()
            if t in (
                HardwareTier.SUPERCONDUCTING_CPU,
                HardwareTier.ADDER_ASIC,
                HardwareTier.MAGIC_STATE_FACTORY,
                HardwareTier.TRAPPED_ION_CLUSTER,
                HardwareTier.NEUTRAL_ATOM_CLUSTER,
            )
        ]
        l1_qs = [q for q, t in qubit_tiers.items() if t == HardwareTier.COMPRESSED_SPIN_L1_CACHE]
        ram_qs = [q for q, t in qubit_tiers.items() if t == HardwareTier.GROSS_QLDPC_RAM]
        cold_qs = [q for q, t in qubit_tiers.items() if t == HardwareTier.DEEP_SPIN_COLD_STORAGE]

        use_tier_ledger = (not parsed_dag.is_nisq_qec_subroutine) and bool(tier_ledger)
        surf_budget = (
            float(tier_ledger.get("cpu_and_adder_surface", 0.0))
            + float(tier_ledger.get("cultivated_magic_factory", 0.0))
            + float(tier_ledger.get("cross_code_buses", 0.0))
        )
        l1_budget = float(tier_ledger.get("l1_spin_cache", 0.0))
        ram_budget = float(tier_ledger.get("gross_qldpc_ram", 0.0))
        cold_budget = float(tier_ledger.get("cold_spin_storage", 0.0))
        if use_tier_ledger:
            if not l1_qs:
                surf_budget += l1_budget
                l1_budget = 0.0
            if not ram_qs:
                surf_budget += ram_budget
                ram_budget = 0.0
            if not cold_qs:
                surf_budget += cold_budget
                cold_budget = 0.0
            if not surf_qs and n_q > 0:
                if ram_qs:
                    ram_budget += surf_budget
                elif l1_qs:
                    l1_budget += surf_budget
                elif cold_qs:
                    cold_budget += surf_budget
                surf_budget = 0.0

        surf_w_sum = sum(raw_weights[q] for q in surf_qs)
        ram_w_sum = sum(raw_weights[q] for q in ram_qs)
        cold_w_sum = sum(raw_weights[q] for q in cold_qs)

        for q in range(n_q):
            tier = qubit_tiers[q]
            code_name = tier_code_map.get(tier, qec_alloc.gross_ram_code_name)
            q_ops = max(1, qubit_gate_counts.get(q, 0) * mult)

            if parsed_dag.is_nisq_qec_subroutine:
                dims = "Unencoded Physical Transmon"
                phys_q = 1
                tot_q_err = nisq_total_err * (float(q_ops) / float(nisq_total_q_ops))
                err_x = tot_q_err * 0.5
                err_z = tot_q_err * 0.5
            elif tier == HardwareTier.SUPERCONDUCTING_CPU:
                dims = f"{d}x{d} 2D Grid"
                phys_q = surf_code.physical_qubits_per_logical
                tot_q_err = (
                    surf_budget * (raw_weights[q] / surf_w_sum)
                    if (use_tier_ledger and surf_w_sum > 0.0)
                    else raw_weights[q]
                )
                err_x = tot_q_err * 0.5
                err_z = tot_q_err * 0.5
            elif tier == HardwareTier.ADDER_ASIC:
                dims = f"{d}x{d} 2D Adder Grid"
                phys_q = surf_code.physical_qubits_per_logical
                tot_q_err = (
                    surf_budget * (raw_weights[q] / surf_w_sum)
                    if (use_tier_ledger and surf_w_sum > 0.0)
                    else raw_weights[q]
                )
                err_x = tot_q_err * 0.5
                err_z = tot_q_err * 0.5
            elif tier == HardwareTier.MAGIC_STATE_FACTORY:
                dims = f"Cultivated d=3->5 -> d={d} Patch"
                phys_q = cult_code.total_physical_qubits
                tot_q_err = (
                    surf_budget * (raw_weights[q] / surf_w_sum)
                    if (use_tier_ledger and surf_w_sum > 0.0)
                    else raw_weights[q]
                )
                err_x = tot_q_err * 0.5
                err_z = tot_q_err * 0.5
            elif tier == HardwareTier.COMPRESSED_SPIN_L1_CACHE:
                dims = f"{dx}x{dz} Spin Strip"
                phys_q = spin_code.physical_qubits_per_logical
                if (
                    qec_alloc.spin_contraction_details is not None
                    and qec_alloc.spin_contraction_details.num_cached_variables > 0
                ):
                    tot_q_err = (
                        qec_alloc.spin_contraction_details.cumulative_cache_logical_error
                        / float(max(1, partition.l1_spin_cache_qubits))
                    )
                elif use_tier_ledger and len(l1_qs) > 0:
                    tot_q_err = l1_budget / float(len(l1_qs))
                else:
                    tot_q_err = raw_weights[q]
                err_x = tot_q_err * 0.1
                err_z = tot_q_err * 0.9
            elif tier == HardwareTier.DEEP_SPIN_COLD_STORAGE:
                dims = "21-Mode ZEFOZ 151Eu3+:Y2SiO5"
                phys_q = 21
                cold_err = (
                    cold_budget * (raw_weights[q] / cold_w_sum)
                    if (use_tier_ledger and cold_w_sum > 0.0)
                    else raw_weights[q]
                )
                err_x = cold_err * 0.1
                err_z = cold_err * 0.9
            elif tier == HardwareTier.TRAPPED_ION_CLUSTER:
                dims = f"d={steane_code.distance} QCCD Steane Color Code"
                phys_q = steane_code.physical_qubits_per_logical
                tot_q_err = (
                    surf_budget * (raw_weights[q] / surf_w_sum)
                    if (use_tier_ledger and surf_w_sum > 0.0)
                    else raw_weights[q]
                )
                err_x = tot_q_err * 0.5
                err_z = tot_q_err * 0.5
            elif tier == HardwareTier.NEUTRAL_ATOM_CLUSTER:
                dims = f"d={steane_code.distance} Neutral-Atom Color Code"
                phys_q = steane_code.physical_qubits_per_logical
                tot_q_err = (
                    surf_budget * (raw_weights[q] / surf_w_sum)
                    if (use_tier_ledger and surf_w_sum > 0.0)
                    else raw_weights[q]
                )
                err_x = tot_q_err * 0.5
                err_z = tot_q_err * 0.5
            else:
                dims = "[[144,12,12]] Bivariate Bicycle Torus"
                phys_q = ram_phys_per_lq
                tot_q_err = (
                    ram_budget * (raw_weights[q] / ram_w_sum)
                    if (use_tier_ledger and ram_w_sum > 0.0)
                    else raw_weights[q]
                )
                err_x = tot_q_err * 0.5
                err_z = tot_q_err * 0.5

            q_survival = math.exp(-(err_x + err_z))
            cumulative_err_sum += err_x + err_z
            per_qubit_states.append(
                TrackedPauliState(
                    qubit_index=q,
                    assigned_tier=tier.value,
                    qec_code_name=code_name,
                    patch_dimensions=dims,
                    physical_qubits_used=phys_q,
                    pauli_x_frame_bit=x_bits[q],
                    pauli_z_frame_bit=z_bits[q],
                    cumulative_logical_error_x=err_x,
                    cumulative_logical_error_z=err_z,
                    survival_fidelity=q_survival,
                )
            )

        total_err = min(1.0, 1.0 - math.exp(-cumulative_err_sum))
        fidelity = max(0.0, 1.0 - total_err)

        return PauliFrameTrackingResult(
            per_qubit_states=per_qubit_states,
            total_frame_updates=frame_updates * mult,
            non_clifford_synchronization_flushes=non_clifford_flushes * mult,
            active_s_fixups_triggered=s_fixups_triggered * mult,
            non_clifford_fixups_scheduled=s_fixups_triggered * mult,
            readout_bitflip_corrections=readout_corrections,
            estimated_circuit_survival_fidelity=fidelity,
            total_logical_error_probability=total_err,
            measured_readout_flips=measured_readout_flips_by_qubit,
        )



