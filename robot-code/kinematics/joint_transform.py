"""Relative transformations between links in a URDF-style robot."""

from math import isfinite

import numpy as np
from mathematics.transforms import (
    homogeneous_transform,
    rotation_axis,
    rotation_rpy,
    translation,
)
from models.joint import Joint
from numpy.typing import NDArray


def joint_origin_transform(joint: Joint) -> NDArray[np.float64]:
    """Fixed pose of the zero-position joint frame in the parent frame."""
    origin = joint.origin
    R = rotation_rpy(*origin.rpy)
    return homogeneous_transform(R, origin.xyz)

def joint_motion_transform(joint: Joint, q: float = 0.0) -> NDArray[np.float64]:
    """Motion relative to the zero-position joint frame.

    q is in radians for rotating joints and metres for prismatic joints.
    Fixed joints have no coordinate; their motion is identity.

    Position limits are intentionally not enforced here: kinematics
    can evaluate any finite joint coordinate."""
    q = float(q)

    if not isfinite(q):
        raise ValueError(f"Joint coordinate must be finite, got {q}")

    if joint.type == "fixed":
        if q != 0.0:
            raise ValueError(f"Fixed joint has no coordinate, got {q}")
        return np.eye(4, dtype=np.float64)

    # Joint already validates and normalizes its local motion axis.
    if joint.axis is None:
        raise ValueError(f"Movable joint {joint.name} has no axis defined")

    if joint.type in ("revolute", "continuous"):
        R = rotation_axis(joint.axis, q)
        return homogeneous_transform(R, np.zeros(3, dtype=np.float64))

    if joint.type == "prismatic":
        return translation(q * np.asarray(joint.axis, dtype=np.float64))

    raise ValueError(f"Unknown joint type {joint.type} for joint {joint.name}")

def joint_transform(joint: Joint, q: float = 0.0) -> NDArray[np.float64]:
    """Return T_parent_child(q), mapping child coordinates into parent."""
    return joint_origin_transform(joint) @ joint_motion_transform(joint, q)
    
