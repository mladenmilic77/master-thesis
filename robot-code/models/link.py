from dataclasses import dataclass


@dataclass(frozen=True)
class Link:
    """A rigid body in the robot's kinematic structure.

    Its coordinate frame is established through the joint
    connecting it to its parent link.
    """

    name: str

    def __post_init__(self) -> None:

        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Link name must not be empty or whitespace.")