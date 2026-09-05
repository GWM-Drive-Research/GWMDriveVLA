"""Closed-loop policy contracts and model integrations."""

from .base import (
    ClosedLoopPolicy,
    PolicyStep,
    SensorSpec,
    SimulationFrame,
    VehicleControl,
)


def __getattr__(name: str):
    """Load concrete policies only when requested.

    The shared controller imports the policy value types, so eagerly importing
    concrete policies here would create a package-initialization cycle.
    """

    if name == "DriveMoEClosedLoopPolicy":
        from .drivemoe import DriveMoEClosedLoopPolicy

        return DriveMoEClosedLoopPolicy
    if name == "UniDriveVLAClosedLoopPolicy":
        from .unidrivevla import UniDriveVLAClosedLoopPolicy

        return UniDriveVLAClosedLoopPolicy
    raise AttributeError(name)

__all__ = [
    "ClosedLoopPolicy",
    "DriveMoEClosedLoopPolicy",
    "PolicyStep",
    "SensorSpec",
    "SimulationFrame",
    "VehicleControl",
    "UniDriveVLAClosedLoopPolicy",
]
