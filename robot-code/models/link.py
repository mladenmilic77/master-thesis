from dataclasses import dataclass, field
from math import isfinite

from .joint import Joint

dataclass(frozen=True)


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


@dataclass(frozen=True)
class Link:
    """A starting joint and its rigid segment.

    length is the extension along local X in metres.
    offset is a fixed pose applied after joint motion, before the extension.
    The endpoint frame becomes the next link's starting frame.

    FK order: start @ joint_motion(q) @ offset @ translation_x(length).
    """
    
    name: str
    joint: Joint
    length: float = 0.0
    offset: Pose = field(default_factory=Pose)
    
    def __post_init__(self) -> None:
        """Validate the joint, rigid length, and fixed offset."""
        
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Link name must not be empty or whitespace.")
        
        if not isinstance(self.joint, Joint):
            raise TypeError("Link joint must be a Joint instance.")
        
        if not isfinite(self.length) or self.length < 0:
            raise ValueError("Link length must be a nonnegative finite value.")
        
        if not isinstance(self.offset, Pose):
            raise TypeError("Link offset must be a Pose instance.")
        
        object.__setattr__(self, "length", self.length)