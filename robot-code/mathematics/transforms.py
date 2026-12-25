"""Rotation matrices and rigid-body transformations.

Conventions:
    - Column vectors and right-handed coordinate frames.
    - Angles in radians, translations in metres.
    - RPY means Rz(yaw) @ Ry(pitch) @ Rx(roll).
    - T_parent_child maps child-frame coordinates into the parent frame.
"""

from math import cos, sin

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _vector3(vector: ArrayLike) -> NDArray[np.float64]:
    """Convert a 3-element array-like to a 3D vector."""
    v = np.asarray(vector, dtype=np.float64)
    
    if v.shape != (3,):
        raise ValueError(f"Expected a 3-element vector, got shape {v.shape}.")
    
    return v

def _angle(theta: float) -> float:
    """Ensure angle is a finite float."""
    if not np.isfinite(theta):
        raise ValueError(f"Angle must be finite, got {theta}.")
    
    return float(theta)

def _rotation_matrix(R: ArrayLike) -> NDArray[np.float64]:
    """Ensure a 3x3 rotation matrix is valid."""
    R = np.asarray(R, dtype=np.float64)
    
    if R.shape != (3, 3) or not np.all(np.isfinite(R)):
        raise ValueError(f"Expected a finite 3x3 rotation matrix, got {R.shape}.")
    
    if not np.allclose(R @ R.T, np.eye(3), atol=1e-9, rtol=0.0):
        raise ValueError("Rotation matrix must be orthogonal.")
    
    if not np.isclose(np.linalg.det(R), 1.0, atol=1e-9, rtol=0.0):
        raise ValueError("Rotation matrix must have determinant +1.")
    
    return R

def rotation_x(theta: float) -> NDArray[np.float64]:
    """Rotation matrix about the x-axis."""
    theta = _angle(theta)
    c, s = cos(theta), sin(theta)
    return np.array([
        [1, 0, 0], 
        [0, c, -s],
        [0, s, c]], dtype=np.float64)

def rotation_y(theta: float) -> NDArray[np.float64]:
    """Rotation matrix about the y-axis."""
    theta = _angle(theta)
    c, s = cos(theta), sin(theta)
    return np.array([
        [c, 0, s], 
        [0, 1, 0],
        [-s, 0, c]], dtype=np.float64)

def rotation_z(theta: float) -> NDArray[np.float64]:
    """Rotation matrix about the z-axis."""
    theta = _angle(theta)
    c, s = cos(theta), sin(theta)
    return np.array([
        [c, -s, 0], 
        [s, c, 0],
        [0, 0, 1]], dtype=np.float64)

def rotation_rpy(roll: float, pitch: float, yaw: float) -> NDArray[np.float64]:
    """Rotation matrix from roll-pitch-yaw angles."""
    return rotation_z(yaw) @ rotation_y(pitch) @ rotation_x(roll)

def skew(vector: ArrayLike) -> NDArray[np.float64]:
    """Skew-symmetric matrix for a 3D vector."""
    x, y, z = _vector3(vector)
    return np.array([
        [0, -z, y],
        [z, 0, -x],
        [-y, x, 0]], dtype=np.float64)

def rotation_axis(axis: ArrayLike, theta: float) -> NDArray[np.float64]:
    """Rodrigues' formula for rotation about an arbitrary nonzero axis."""
    axis = _vector3(axis)
    theta = _angle(theta)

    scale = np.max(np.abs(axis))

    if scale == 0.0:
        raise ValueError("Rotation axis must be nonzero.")

    axis /= scale
    axis /= np.linalg.norm(axis)
    K = skew(axis)
    return np.eye(3) + sin(theta) * K + 2.0 * sin(theta / 2.0)**2 * (K @ K)

def translation(xyz: ArrayLike) -> NDArray[np.float64]:
    """Return a 4x4 pure translation transformation."""
    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = _vector3(xyz)
    return T

def homogeneous_transform(R: ArrayLike, p: ArrayLike) -> NDArray[np.float64]:
    """Return a 4x4 homogeneous transformation matrix from rotation and translation."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = _rotation_matrix(R)
    T[:3, 3] = _vector3(p)
    return T

def transfrom_from_xyz_rpy(xyz: ArrayLike, rpy: ArrayLike) -> NDArray[np.float64]:
    """Construct a fixed transform from URDF-style xyz and rpy."""
    return homogeneous_transform(rotation_rpy(*_vector3(rpy)), _vector3(xyz))

def inverse_transform(T: ArrayLike) -> NDArray[np.float64]:
    """Invert a rigid transformation using R transpose and -R transpose p."""
    T = np.asarray(T, dtype=np.float64)
    
    if T.shape != (4, 4) or not np.all(np.isfinite(T)):
        raise ValueError(f"Expected a finite 4x4 transformation matrix, got {T.shape}.")
    
    if not np.allclose(T[3, :], [0, 0, 0, 1], atol=1e-9, rtol=0.0):
        raise ValueError("Last row of transformation matrix must be [0, 0, 0, 1].")

    R_transpose = _rotation_matrix(T[:3, :3]).T
    T_inverse = np.eye(4, dtype=np.float64)
    T_inverse[:3, :3] = R_transpose
    T_inverse[:3, 3] = -R_transpose @ T[:3, 3]
    return T_inverse