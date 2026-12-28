"""Geometric Jacobians for fixed-base kinematic trees.

Convention is [linear velocity; angular velocity], both expressed
in the robot root frame."""

from collections.abc import Sequence

import numpy as np
from models.robot import Robot
from numpy.typing import NDArray

from .forward import _all_transforms


def geometric_jacobian(robot: Robot, q: Sequence[float] | np.ndarray,end: str | None = None) -> NDArray[np.float64]:
    """Return the 6 x n_dof geometric Jacobian of a selected link.

    J @ q_dot = [p_dot_x, p_dot_y, p_dot_z, omega_x, omega_y, omega_z].

    Rows 0:3 are linear velocity of the selected link origin.
    Rows 3:6 are angular velocity, expressed in the root frame.

    Columns follow robot.joint_indices. Joints outside the selected
    chain have zero columns. Fixed joints have no columns.

    If end is omitted, the robot must have exactly one terminal link.
    """

    if end is None:
        if len(robot.end_links) != 1:
            raise ValueError("Robot has multiple terminal links; specify end explicitly.")

        end = robot.end_links[0].name

    chain = robot.get_chain(end)

    # Reuse the same FK traversal for both sets of transformations.
    links, joints = _all_transforms(robot, q)

    p_end = links[end][:3, 3]
    J = np.zeros((6, robot.n_dof), dtype=np.float64)

    for joint in chain:
        if not joint.is_movable:
            continue

        i = robot.joint_indices[joint.name]
        T_joint = joints[joint.name]

        p_joint = T_joint[:3, 3]
        R_joint = T_joint[:3, :3]

        if joint.axis is None:
            raise ValueError(f"Movable joint {joint.name!r} has no axis.")

        # The stored motion axis is local to the pre-motion joint frame.
        axis = R_joint @ np.asarray(joint.axis, dtype=np.float64)

        if joint.type in ("revolute", "continuous"):
            J[:3, i] = np.cross(axis, p_end - p_joint)
            J[3:, i] = axis

        elif joint.type == "prismatic":
            J[:3, i] = axis

        else:
            raise ValueError(f"Unsupported joint type: {joint.type!r}")

    return J
