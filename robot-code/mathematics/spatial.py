"""Lie algebra and screw-theory operations for robot kinematics.

Twists and screw axes use [omega; v] (angular first). The existing geometric Jacobian uses [p_dot; omega].
These are different velocity representations, not just different orders.
"""

from math import atan2, hypot, isfinite, pi, sin, tan

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .transforms import _rotation_matrix, homogeneous_transform, skew


def _finite_array(value: ArrayLike, shape: tuple[int, ...]) -> NDArray[np.float64]:
    """Check dimensions and finite values of a mathematical object."""
    a = np.asarray(value, dtype=np.float64)
    if a.shape != shape or not np.all(np.isfinite(a)):
        raise ValueError(f"Expected a finite array of shape {shape}.")
    return a

def _unit_axis(axis: ArrayLike) -> NDArray[np.float64]:
    """Normalize a nonzero direction without modifying the input."""
    a = _finite_array(axis, (3,))
    scale = np.max(np.abs(a))
    if scale == 0:
        raise ValueError("Screw axis direction must be nonzero.")
    a = a / scale
    return a / hypot(*a)

def _validate_transform(T: ArrayLike) -> NDArray[np.float64]:
    """Validate an SE(3) transformation."""
    T = _finite_array(T, (4, 4))
    _rotation_matrix(T[:3, :3])
    if not np.allclose(T[3], [0, 0, 0, 1], atol=1e-9, rtol=0):
        raise ValueError("Invalid homogeneous transformation bottom row.")
    return T

def so3_to_vec(omega_hat: ArrayLike) -> NDArray[np.float64]:
    """Inverse of skew(): extract a vector from an so(3) matrix."""
    A = _finite_array(omega_hat, (3, 3))
    if not np.allclose(A, -A.T, atol=1e-12, rtol=0):
        raise ValueError("Expected a skew-symmetric so(3) matrix.")
    A = (A - A.T) / 2
    return np.array([A[2, 1], A[0, 2], A[1, 0]])

def vec_to_se3(twist: ArrayLike) -> NDArray[np.float64]:
    """Map a six-vector [omega; v] into an se(3) matrix."""
    xi = _finite_array(twist, (6,))
    A = np.zeros((4, 4))
    A[:3, :3] = skew(xi[:3])
    A[:3, 3] = xi[3:]
    return A

def se3_to_vec(A: ArrayLike) -> NDArray[np.float64]:
    """Map an se(3) matrix back into [omega; v]."""
    A = _finite_array(A, (4, 4))
    if not np.allclose(A[3], 0, atol=1e-12, rtol=0):
        raise ValueError("The last row of an se(3) matrix must be zero.")
    return np.concatenate((so3_to_vec(A[:3, :3]), A[:3, 3]))


def screw_axis(point: ArrayLike, axis: ArrayLike, pitch: float = 0.0) -> NDArray[np.float64]:
    """Construct S = [omega; -omega x point + pitch * omega].

    point is any point on the axis in the reference frame.
    pitch is metres per radian; zero denotes a revolute joint.
    """
    p = _finite_array(point, (3,))
    omega = _unit_axis(axis)
    pitch = float(pitch)
    
    if not isfinite(pitch):
        raise ValueError("Screw pitch must be finite.")
    
    return np.concatenate((omega, -np.cross(omega, p) + pitch * omega))


def prismatic_screw_axis(axis: ArrayLike) -> NDArray[np.float64]:
    """Construct a pure translation screw [0; unit_axis]."""
    return np.concatenate((np.zeros(3), _unit_axis(axis)))


def adjoint(T: ArrayLike) -> NDArray[np.float64]:
    """Return Ad_T for angular-first twists."""
    T = _validate_transform(T)
    R, p = T[:3, :3], T[:3, 3]
    Ad = np.zeros((6, 6))
    Ad[:3, :3] = R
    Ad[3:, 3:] = R
    Ad[3:, :3] = skew(p) @ R
    return Ad


def _coefficients(theta: float) -> tuple[float, float, float]:
    """Stable coefficients of Rodrigues' formula and the SO(3) left Jacobian."""
    if theta < 1e-3:
        t2 = theta * theta
        a = 1 - t2 / 6 + t2*t2 / 120
        b = 0.5 - t2 / 24 + t2*t2 / 720
        c = 1/6 - t2 / 120 + t2*t2 / 5040
    else:
        a = sin(theta) / theta
        b = 2 * (sin(theta / 2) / theta)**2
        c = (1 - a) / (theta*theta)
    
    return a, b, c

#mmilic
def matrix_exp3(A: ArrayLike) -> NDArray[np.float64]:
    """Map so(3) to SO(3), where A = [omega] * theta.

    Modern Robotics equivalent: MatrixExp3().
    """
    phi = so3_to_vec(A)
    K = skew(phi)
    theta = hypot(*phi)
    a, b, _ = _coefficients(theta)
    return np.eye(3) + a*K + b*(K @ K)


def matrix_log3(R: ArrayLike) -> NDArray[np.float64]:
    """Principal logarithm of SO(3), with angle in [0, pi].

    The rotation axis is ambiguous at exactly pi. Returns any valid
    principal-axis choice there, not a globally continuous logarithm.
    Modern Robotics equivalent: MatrixLog3().
    """
    R = _rotation_matrix(R)
    s = so3_to_vec((R - R.T) / 2)
    sin_theta = hypot(*s)
    cos_theta = float(np.clip((np.trace(R) - 1) / 2, -1, 1))
    theta = atan2(sin_theta, cos_theta)

    if pi - theta < 1e-5:
        # The antisymmetric part is unreliable near pi. The symmetric
        # part has a unique largest eigenvalue along the rotation axis.
        _, vectors = np.linalg.eigh((R + R.T) / 2)
        axis = vectors[:, -1]
        if sin_theta > 1e-15:
            if np.dot(axis, s) < 0:
                axis = -axis
        elif axis[np.argmax(np.abs(axis))] < 0:
            axis = -axis
        return skew(theta * axis)

    if theta < 1e-8:
        # theta / sin(theta) tends to one.
        return skew(s)

    return skew((theta / sin_theta) * s)


def matrix_exp6(A: ArrayLike) -> NDArray[np.float64]:
    """Map se(3) to SE(3), where A = [S] * q.

    Modern Robotics equivalent: MatrixExp6().
    """
    xi = se3_to_vec(A)
    phi, rho = xi[:3], xi[3:]
    K = skew(phi)
    _, b, c = _coefficients(hypot(*phi))
    left_jacobian = np.eye(3) + b*K + c*(K @ K)
    return homogeneous_transform(matrix_exp3(K), left_jacobian @ rho)


def matrix_log6(T: ArrayLike) -> NDArray[np.float64]:
    """Principal SE(3) logarithm, including pure translation.

    Modern Robotics equivalent: MatrixLog6().
    """
    T = _validate_transform(T)
    K = matrix_log3(T[:3, :3])
    theta = hypot(*so3_to_vec(K))

    if theta < 1e-3:
        t2 = theta * theta
        d = 1/12 + t2/720 + t2*t2/30240
    else:
        d = (1 - (theta/2) / tan(theta/2)) / (theta*theta)

    left_jacobian_inverse = np.eye(3) - 0.5*K + d*(K @ K)
    rho = left_jacobian_inverse @ T[:3, 3]
    return vec_to_se3(np.concatenate((so3_to_vec(K), rho)))
