from dataclasses import dataclass, field
from math import hypot, isfinite
from typing import Literal, get_args

from .pose import Pose

JOINT_TYPES = Literal["revolute", "prismatic", "fixed", "continuous"]

@dataclass(frozen=True)
class Joint:
    """Connection between two rigid links.

    The origin defines the fixed transformation from the
    parent link frame to the joint frame at zero position.

    The axis is expressed in the local joint frame.

    Transformation convention:
        T_parent_child(q) = T_origin @ T_motion(q)

    Rotating joints use radians and N·m.
    Sliding joints use metres and N.
    """

    name: str
    type: JOINT_TYPES

    parent: str
    child: str

    origin: Pose = field(default_factory=Pose)

    axis: tuple[float, float, float] | None = None

    position_limits: tuple[float, float] | None = None

    max_velocity: float | None = None
    max_acceleration: float | None = None
    max_deceleration: float | None = None
    max_jerk: float | None = None
    max_effort: float | None = None

    damping: float | None = None
    friction: float | None = None

    def __post_init__(self) -> None:
        for name in ("name", "parent", "child"):
            value = getattr(self, name)

            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonempty string.")

        if self.parent == self.child:
            raise ValueError("A joint cannot connect a link to itself.")

        if self.type not in get_args(JOINT_TYPES):
            raise ValueError(f"Unknown joint type: {self.type!r}")

        if not isinstance(self.origin, Pose):
            raise TypeError("Joint origin must be a Pose instance.")

        magnitudes = {
            "max_velocity": self.max_velocity,
            "max_acceleration": self.max_acceleration,
            "max_deceleration": self.max_deceleration,
            "max_jerk": self.max_jerk,
            "max_effort": self.max_effort,
            "damping": self.damping,
            "friction": self.friction
        }

        if not self.is_movable:

            if (
                self.axis is not None
                or self.position_limits is not None
                or any(v is not None for v in magnitudes.values())
            ):
                raise ValueError("A fixed joint cannot have motion parameters.")

            return

        if self.axis is None or len(self.axis) != 3:
            raise ValueError("A movable joint requires a three-component axis.")

        length = hypot(*self.axis)

        if not isfinite(length) or length == 0:
            raise ValueError("Joint axis must be a finite non-zero vector.")

        object.__setattr__(self, "axis", tuple(component / length for component in self.axis))

        if self.position_limits is not None:

            if self.type == "continuous":
                raise ValueError("Continuous joints cannot have position bounds.")

            lower, upper = self.position_limits

            if not (isfinite(lower) and isfinite(upper) and lower < upper):
                raise ValueError("Position limits must be finite and ordered.")

            object.__setattr__(self, "position_limits", (lower, upper))

        for name, value in magnitudes.items():

            if value is not None and (not isfinite(value) or value < 0):
                raise ValueError(f"{name} must be finite and nonnegative.")

    @property
    def is_movable(self) -> bool:
        return self.type != "fixed"

    @property
    def position_unit(self) -> Literal["rad", "m"] | None:
        if not self.is_movable:
            return None

        return "m" if self.type == "prismatic" else "rad"

    def is_position_within_limits(self, position: float) -> bool:
        if not self.is_movable:
            raise ValueError("Cannot check position limits for a fixed joint.")

        if not isfinite(position):
            return False

        if self.position_limits is None:
            return True

        lower, upper = self.position_limits

        return lower <= position <= upper
