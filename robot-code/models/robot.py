from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np

from .joint import Joint
from .link import Link


@dataclass(frozen=True)
class Robot:
    """A fixed-base robot described by a rooted kinematic tree.

    Links and joints are stored in depth-first, parent-before-child
    order. Sibling joints are visited in alphabetical name order.

    Only movable joints occupy entries in the configuration vector q.
    Fixed joints remain part of the kinematic tree.
    """

    name:str
    links: tuple[Link, ...]
    joints: tuple[Joint, ...]

    root_link: Link = field(init=False)
    end_links: tuple[Link, ...] = field(init=False)
    movable_joints: tuple[Joint, ...] = field(init=False)

    _link_map: Mapping[str, Link] = field(init=False, repr=False, compare=False)
    _joint_map: Mapping[str, Joint] = field(init=False, repr=False, compare=False)
    _parent_joint: Mapping[str, Joint] = field(init=False, repr=False, compare=False)
    joint_indices: Mapping[str, int] = field(init=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Robot name must be a nonempty string.")

        links = tuple(self.links)
        joints = tuple(self.joints)

        if not links:
            raise ValueError("Robot must have at least one link.")

        # Register links and joints by name for fast lookup.
        link_map = {}

        for link in links:
            if not isinstance(link, Link):
                raise TypeError("All links must be Link instances.")

            if link.name in link_map:
                raise ValueError(f"Duplicate link name: {link.name!r}")

            link_map[link.name] = link

        joint_map = {}
        parent_joint = {}
        children = {name: [] for name in link_map}

        # Register joints and build parent-child relationships.
        for joint in joints:
            if not isinstance(joint, Joint):
                raise TypeError("All joints must be Joint instances.")

            if joint.name in joint_map:
                raise ValueError(f"Duplicate joint name: {joint.name!r}")

            if joint.parent not in link_map or joint.child not in link_map:
                raise ValueError(f"Joint {joint.name!r} references an undefined link.")

            if joint.child in parent_joint:
                raise ValueError(f"Link {joint.child!r} has multiple parent joints.")

            joint_map[joint.name] = joint
            parent_joint[joint.child] = joint
            children[joint.parent].append(joint.child)

        # Identify the root link (the one without a parent joint).
        roots = [name for name in link_map if name not in parent_joint]

        if len(roots) != 1:
            raise ValueError(f"Robot must have exactly one root link.(found {len(roots)} roots: {roots})")

        root = roots[0]

        # Traverse the tree and establish a deterministic joint order.
        ordered_links = []
        ordered_joints = []
        visited = set()
        stack = [root]

        while stack:
            name = stack.pop()

            if name in visited:
                raise ValueError(f"Robot kinematic tree contains a cycle at link {name!r}.")

            visited.add(name)
            ordered_links.append(link_map[name])

            if name in parent_joint:
                ordered_joints.append(parent_joint[name])

            # Reverse the push order because the stack is LIFO.
            child_joints = sorted(children[name], key=lambda joint: joint.name, reverse=True)
            stack.extend(joint.child for joint in child_joints)

        if len(visited) != len(links):
            raise ValueError("Robot contains disconnected links or a disconnected cycle.")

        # Identify movable joints and terminal links.
        movable_joints = tuple(joint for joint in ordered_joints if joint.is_movable)
        end_links = tuple(link for link in ordered_links if not children[link.name])
        joint_indices = {joint.name: i for i, joint in enumerate(movable_joints)}

        # Store the computed attributes in the frozen dataclass.
        object.__setattr__(self, "links", tuple(ordered_links))
        object.__setattr__(self, "joints", tuple(ordered_joints))
        object.__setattr__(self, "root_link", link_map[root])
        object.__setattr__(self, "end_links", end_links)
        object.__setattr__(self, "movable_joints", movable_joints)
        object.__setattr__(self, "_link_map", MappingProxyType(link_map))
        object.__setattr__(self, "_joint_map", MappingProxyType(joint_map))
        object.__setattr__(self, "_parent_joint", MappingProxyType(parent_joint))
        object.__setattr__(self, "joint_indices", MappingProxyType(joint_indices))

    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ Properties ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    @property
    def n_dof(self) -> int:
        """Number of degrees of freedom (movable joints)."""
        return len(self.movable_joints)

    @property
    def joint_names(self) -> tuple[str, ...]:
        """Names of all joints in depth-first order."""
        return tuple(joint.name for joint in self.movable_joints)

    @property
    def joint_limits(self) -> tuple[tuple[float, float] | None, ...]:
        """Position limits for all movable joints in depth-first order."""
        return tuple(joint.position_limits for joint in self.movable_joints)

    @property
    def q_lower(self) -> np.ndarray:
        """Lower bounds; -inf denotes an unspecified bound."""
        return np.array([limits[0] if limits is not None else -np.inf for limits in self.joint_limits], dtype=float)

    @property
    def q_upper(self) -> np.ndarray:
        """Upper bounds; +inf denotes an unspecified bound."""
        return np.array([limits[1] if limits is not None else np.inf for limits in self.joint_limits], dtype=float)

    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ Methods ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    def get_link(self, name: str) -> Link:
        """Retrieve a link by name."""
        try:
            return self._link_map[name]
        except KeyError:
            raise ValueError(f"Link {name!r} not found in robot.")

    def get_joint(self, name: str) -> Joint:
        """Retrieve a joint by name."""
        try:
            return self._joint_map[name]
        except KeyError:
            raise ValueError(f"Joint {name!r} not found in robot.")

    def get_chain(self, end: str, start: str | None = None) -> tuple[Joint, ...]:
        """Return joints from an ancestor link to a descendant link.
        
        The root link is used by default. Fixed joints are included.
        """
        if start is None:
            start = self.root_link.name

        self.get_link(start)
        self.get_link(end)

        chain = []
        current = end

        while current != start:
            if current not in self._parent_joint:
                raise ValueError(f"Link {start!r} is not an ancestor of {end!r}.")

            joint = self._parent_joint[current]
            chain.append(joint)
            current = joint.parent

        return tuple(reversed(chain))

    def validate_configuration(self, q: Sequence[float] | np.ndarray, *, check_limits: bool = False) -> np.ndarray:
        """Validate shape, finite values and optionally declared limits.

        Returns a new float array in movable-joint order.
        Limits are optional so unconstrained FK and Jacobian evaluation
        remain possible outside the declared joint bounds.
        """
        q = np.asarray(q, dtype=float)

        if q.shape != (self.n_dof,):
            raise ValueError(f"Expected configuration shape ({self.n_dof},), got {q.shape}.")

        if not np.all(np.isfinite(q)):
            raise ValueError("Joint positions must be finite.")

        if check_limits:
            for joint, position in zip(self.movable_joints, q):
                if not joint.is_position_within_limits(float(position)):
                    raise ValueError(f"Joint {joint.name!r} is outside its position limits.")

        return q.copy()