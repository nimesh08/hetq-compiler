"""
Four-pass Heterogeneous Quantum Compiler built on Qiskit's `DAGCircuit` (`rustworkx`).

Passes:
- Pass 1 (`CircuitPartitioner`): DAG topological partitioning, PIM Clifford subgraph extraction,
  Adder ASIC routing, and Cat-Entangler hypergraph grouping.
- Pass 2 (`AdaptiveQECSolver`): Per-tier official QEC code and anisotropic distance `(d_X, d_Z)` solver.
- Pass 3 (`LookaheadEntanglementScheduler`): Lookahead Min-Cost Flow pre-scheduler for cross-code
  Bell pairs and cultivated magic states.
- Pass 4 (`PauliFrameTracker`): Cross-code Pauli frame propagation and hardware bus Gantt emitter.
"""

from hetq.compiler.adaptive_qec_solver import AdaptiveQECSolver, TierQECAllocation
from hetq.compiler.circuit_partitioner import (
    CircuitPartitioner,
    PartitionedCircuitSchedule,
    ScheduledDAGNode,
)
from hetq.compiler.entanglement_scheduler import (
    BusGanttEvent,
    EntanglementFlowSchedule,
    LookaheadEntanglementScheduler,
)
from hetq.compiler.pauli_frame_tracker import PauliFrameTracker, TrackedPauliState
from hetq.compiler.pipeline import CompilationReport, HeterogeneousQuantumCompiler

__all__ = [
    "AdaptiveQECSolver",
    "BusGanttEvent",
    "CircuitPartitioner",
    "CompilationReport",
    "EntanglementFlowSchedule",
    "HeterogeneousQuantumCompiler",
    "LookaheadEntanglementScheduler",
    "PartitionedCircuitSchedule",
    "PauliFrameTracker",
    "ScheduledDAGNode",
    "TierQECAllocation",
    "TrackedPauliState",
]
