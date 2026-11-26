"""Hardware processor models and physical interconnect buses (`Bus 1` to `Bus 5`)."""

from hetq.hardware.interconnects import (
    CryogenicCoaxialCouplerBus,
    IntraCrystalHyperfineBus,
    MicrowaveCavityBus,
    OnChipSuperconductingBus,
    OpticalTelecomSwitchBus,
)
from hetq.hardware.processor_models import (
    ApplicationSpecificAdderProcessor,
    BivariateBicycleMemoryBank,
    DeepSpinColdStorage,
    MagicStateFactory,
    NeutralAtomProcessor,
    RareEarthSpinCache,
    SuperconductingProcessor,
    TrappedIonProcessor,
)

__all__ = [
    "ApplicationSpecificAdderProcessor",
    "BivariateBicycleMemoryBank",
    "CryogenicCoaxialCouplerBus",
    "DeepSpinColdStorage",
    "IntraCrystalHyperfineBus",
    "MagicStateFactory",
    "MicrowaveCavityBus",
    "NeutralAtomProcessor",
    "OnChipSuperconductingBus",
    "OpticalTelecomSwitchBus",
    "RareEarthSpinCache",
    "SuperconductingProcessor",
    "TrappedIonProcessor",
]
