from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Pose:
    """Fixed translation and orientation relative to a reference frame.

    xyz contains X, Y, Z translation in metres.
    rpy contains roll, pitch, yaw angles in radians.

    Using column vectors, the corresponding transformation is:
        Translation(xyz) @ Rz(yaw) @ Ry(pitch) @ Rx(roll)
    """

    xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rpy: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        """Validate both vectors and store them as tuples."""
        
        for name in ("xyz", "rpy"):
            values = tuple(getattr(self, name))

            if len(values) != 3:
                raise ValueError(f"{name} must be a three-component vector.")

            if not all(isfinite(value) for value in values):
                raise ValueError(f"{name} must contain finite values.")

            object.__setattr__(self, name, tuple(float(value) for value in values))