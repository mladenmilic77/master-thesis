"""Forward kinematics for fixed-base kinematic trees."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from ..models.joint import Joint
from ..models.robot import Robot
from .joint_transform import (
    joint_motion_transform,
    joint_origin_transform,
    joint_transform,
)


def _joint_position(robot: Robot, joint: Joint, q: NDArray[np.float64]) -> float:
    """Read a movable joint's coordinate; fixed joints consume no entry."""
    if joint.type == "fixed":
        return 0.0

    return float(q[robot.joint_indices[joint.name]])

def forward_kinematics(robot: Robot, q: Sequence[float] | np.ndarray, end: str | None = None) -> NDArray[np.float64]:
    """Calculate the root-to-end link transformation.

    If end is omitted, the robot must have exactly one terminal link.
    For a branched robot, select the desired link explicitly.
    The configuration always contains all movable joints of the robot.
    """
    q = robot.validate_configuration(q)

    if end is None:
        if len(robot.end_links) != 1:
            raise ValueError("Robot has multiple end links; specify the desired link explicitly.")
        
        end = robot.end_links[0].name

    T = np.eye(4, dtype=np.float64)

    for joint in robot.get_chain(end):
        position = _joint_position(robot, joint, q)
        T = T @ joint_transform(joint, position)

    return T

def _all_transforms(robot: Robot, q: Sequence[float] | np.ndarray) -> tuple[
    dict[str, NDArray[np.float64]],
    dict[str, NDArray[np.float64]]]:
    """Traverse parent before child and calculate link and joint poses."""
    q = robot.validate_configuration(q)
    links = {robot.root_link.name: np.eye(4, dtype=np.float64)}
    joints = {}

    # Robot.joints is already in parent-before-child order.
    for joint in robot.joints:
        T_parent = links[joint.parent]

        # Joint frame before applying its own joint motion.
        T_joint = T_parent @ joint_origin_transform(joint)

        position = _joint_position(robot, joint, q)

        joints[joint.name] = T_joint
        links[joint.child] = T_joint @ joint_motion_transform(joint, position)

    return links, joints

def link_transforms(robot: Robot, q: Sequence[float] | np.ndarray) -> dict[str, NDArray[np.float64]]:
    """Return all root-to-link transforms, indexed by link name."""
    links, _ = _all_transforms(robot, q)
    return links

def joint_transforms(robot: Robot, q: Sequence[float] | np.ndarray) -> dict[str, NDArray[np.float64]]:
    """Return all root-to-joint transforms, indexed by joint name.

    These are the pre-motion joint frames: they include ancestor motion
    and the joint's fixed origin but exclude its own motion. This is the
    frame used to express its motion axis for geometric Jacobians.
    """
    _, joints = _all_transforms(robot, q)
    return joints