"""
Multi-Tier Resource, Latency, and 4-Mode Noise/QEC Simulator (`ResourceAndNoiseSimulator`).
Evaluates all 6 Architectural Baselines, 4 Noise/QEC Modes, and 4 Ablation Configurations.
"""

from hetq.simulator.resource_and_noise_simulator import (
    AblationResult,
    BaselineSimulationResult,
    ResourceAndNoiseSimulator,
)

__all__ = [
    "AblationResult",
    "BaselineSimulationResult",
    "ResourceAndNoiseSimulator",
]
