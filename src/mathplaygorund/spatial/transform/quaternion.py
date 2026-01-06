from __future__ import annotations

from dataclasses import dataclass
from math import acos, asin, atan2, cos, isclose, sin, sqrt
from typing import Sequence, Tuple, Union

import numpy as np
from numpy.typing import NDArray


def _clamp(v: float, lo: float, hi: float) -> float:
    return hi if v > hi else lo if v < lo else v


@dataclass(frozen=True)
class Quaternion:
    """
    Quaternion in (w, x, y, z) form.
    - w: scalar part
    - (x, y, z): vector part

    Conventions:
      * Euler here is roll-pitch-yaw = rotations around X, then Y, then Z (intrinsic XYZ).
      * rotate_vector applies q * (0, v) * q.conjugate().

    All operations return NEW quaternions; the class is immutable.
    """

    w: float
    x: float
    y: float
    z: float

    # ---------- Constructors ----------
    @classmethod
    def identity(cls) -> "Quaternion":
        return cls(1.0, 0.0, 0.0, 0.0)

    @classmethod
    def from_seq(
        cls, seq: Union[NDArray[np.floating], Sequence[float]]
    ) -> "Quaternion":
        """Accept list/tuple/ndarray/any iterable of length 4 in (w,x,y,z) order."""
        try:
            w, x, y, z = tuple(seq)
        except Exception as e:
            raise ValueError("Expected an iterable of length 4 (w,x,y,z).") from e
        return cls(float(w), float(x), float(y), float(z))

    @classmethod
    def from_axis_angle(
        cls, axis: Union[NDArray[np.floating], Sequence[float]], angle_rad: float
    ) -> "Quaternion":
        ax, ay, az = axis
        n = sqrt(ax * ax + ay * ay + az * az)
        if n == 0.0:
            return Quaternion.identity()
        ax, ay, az = ax / n, ay / n, az / n
        h = 0.5 * angle_rad
        s = sin(h)
        return cls(cos(h), ax * s, ay * s, az * s)

    @classmethod
    def from_euler(cls, roll_x: float, pitch_y: float, yaw_z: float) -> "Quaternion":
        """
        roll (X), pitch (Y), yaw (Z). Intrinsic XYZ.
        """
        cx, sx = cos(roll_x / 2), sin(roll_x / 2)
        cy, sy = cos(pitch_y / 2), sin(pitch_y / 2)
        cz, sz = cos(yaw_z / 2), sin(yaw_z / 2)

        # q = qz * qy * qx (intrinsic XYZ equals extrinsic ZYX)
        w = cz * cy * cx + sz * sy * sx
        x = cz * cy * sx - sz * sy * cx
        y = cz * sy * cx + sz * cy * sx
        z = sz * cy * cx - cz * sy * sx
        return cls(w, x, y, z)

    @classmethod
    def from_rotation_matrix(
        cls, R: Union[NDArray[np.floating], Sequence[Sequence[float]]]
    ) -> "Quaternion":
        """
        R is 3x3 iterable (rows). Handles numerical stability branches.
        """
        r00, r01, r02 = R[0]
        r10, r11, r12 = R[1]
        r20, r21, r22 = R[2]
        trace = r00 + r11 + r22
        if trace > 0:
            s = sqrt(trace + 1.0) * 2
            w = 0.25 * s
            x = (r21 - r12) / s
            y = (r02 - r20) / s
            z = (r10 - r01) / s
        elif (r00 > r11) and (r00 > r22):
            s = sqrt(1.0 + r00 - r11 - r22) * 2
            w = (r21 - r12) / s
            x = 0.25 * s
            y = (r01 + r10) / s
            z = (r02 + r20) / s
        elif r11 > r22:
            s = sqrt(1.0 + r11 - r00 - r22) * 2
            w = (r02 - r20) / s
            x = (r01 + r10) / s
            y = 0.25 * s
            z = (r12 + r21) / s
        else:
            s = sqrt(1.0 + r22 - r00 - r11) * 2
            w = (r10 - r01) / s
            x = (r02 + r20) / s
            y = (r12 + r21) / s
            z = 0.25 * s
        return Quaternion(w, x, y, z).normalized()

    def as_numpy(self) -> NDArray:
        return np.array([self.w, self.x, self.y, self.z], dtype=float)

    # ---------- Basic algebra ----------
    def __iter__(self):
        yield self.w
        yield self.x
        yield self.y
        yield self.z

    def __repr__(self) -> str:
        return f"Quaternion(w={self.w:.6g}, x={self.x:.6g}, y={self.y:.6g}, z={self.z:.6g})"

    def __add__(self, other: "Quaternion") -> "Quaternion":
        return Quaternion(
            self.w + other.w, self.x + other.x, self.y + other.y, self.z + other.z
        )

    def __sub__(self, other: "Quaternion") -> "Quaternion":
        return Quaternion(
            self.w - other.w, self.x - other.x, self.y - other.y, self.z - other.z
        )

    def __neg__(self) -> "Quaternion":
        return Quaternion(-self.w, -self.x, -self.y, -self.z)

    def __mul__(self, other) -> "Quaternion":
        """
        Hamilton product (Quaternion * Quaternion) or scalar product.
        """
        if isinstance(other, Quaternion):
            w1, x1, y1, z1 = self
            w2, x2, y2, z2 = other
            return Quaternion(
                w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            )
        elif isinstance(other, (int, float)):
            return Quaternion(
                self.w * other, self.x * other, self.y * other, self.z * other
            )
        else:
            return NotImplemented

    def __rmul__(self, other) -> "Quaternion":
        if isinstance(other, (int, float)):
            return self * other
        return NotImplemented

    def __truediv__(self, other) -> "Quaternion":
        if isinstance(other, (int, float)):
            return Quaternion(
                self.w / other, self.x / other, self.y / other, self.z / other
            )
        return NotImplemented

    # ---------- Utilities ----------
    def copy(self) -> "Quaternion":
        return Quaternion(self.w, self.x, self.y, self.z)

    def vector(self) -> Tuple[float, float, float]:
        return (self.x, self.y, self.z)

    def conjugate(self) -> "Quaternion":
        return Quaternion(self.w, -self.x, -self.y, -self.z)

    def dot(self, other: "Quaternion") -> float:
        return self.w * other.w + self.x * other.x + self.y * other.y + self.z * other.z

    def norm(self) -> float:
        return sqrt(self.dot(self))

    def normalized(self) -> "Quaternion":
        n = self.norm()
        if n == 0.0:
            return Quaternion.identity()
        return self / n

    def inverse(self) -> "Quaternion":
        n2 = self.dot(self)
        if n2 == 0.0:
            return Quaternion.identity()
        return self.conjugate() / n2

    # ---------- Rotations ----------
    def rotate_vector(
        self, v: Union[NDArray[np.floating], Sequence[float]]
    ) -> Tuple[float, float, float]:
        """
        Rotate 3D vector v by this quaternion: v' = q * (0, v) * q*
        """
        vx, vy, vz = v
        qv = Quaternion(0.0, vx, vy, vz)
        r = self * qv * self.conjugate()
        return (r.x, r.y, r.z)

    def rotate_vector_new(
        self, v: Union[NDArray[np.floating], Sequence[float]]
    ) -> Tuple[float, float, float]:
        # TODO implement this
        raise NotImplementedError

    def to_axis_angle(self) -> Tuple[Tuple[float, float, float], float]:
        q = self.normalized()
        angle = 2.0 * acos(_clamp(q.w, -1.0, 1.0))
        s = sqrt(max(0.0, 1.0 - q.w * q.w))
        if s < 1e-8:
            # Axis can be arbitrary if angle is ~0
            return (1.0, 0.0, 0.0), 0.0
        return (q.x / s, q.y / s, q.z / s), angle

    def to_euler(self) -> Tuple[float, float, float]:
        """
        Return roll (X), pitch (Y), yaw (Z) for intrinsic XYZ.
        """
        w, x, y, z = self.normalized()
        # roll (x-axis)
        t0 = +2.0 * (w * x + y * z)
        t1 = +1.0 - 2.0 * (x * x + y * y)
        roll = atan2(t0, t1)

        # pitch (y-axis)
        t2 = +2.0 * (w * y - z * x)
        t2 = _clamp(t2, -1.0, +1.0)
        pitch = asin(t2)

        # yaw (z-axis)
        t3 = +2.0 * (w * z + x * y)
        t4 = +1.0 - 2.0 * (y * y + z * z)
        yaw = atan2(t3, t4)
        return roll, pitch, yaw

    def to_rotation_matrix(self) -> Tuple[Tuple[float, float, float], ...]:
        w, x, y, z = self.normalized()
        xx, yy, zz = x * x, y * y, z * z
        wx, wy, wz = w * x, w * y, w * z
        xy, xz, yz = x * y, x * z, y * z

        return (
            (1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)),
            (2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)),
            (2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)),
        )

    # ---------- Interpolation ----------
    @staticmethod
    def slerp(q0: "Quaternion", q1: "Quaternion", t: float) -> "Quaternion":
        """
        Spherical linear interpolation between q0 and q1 for t in [0, 1].
        """
        if t <= 0.0:
            return q0
        if t >= 1.0:
            return q1

        q0n = q0.normalized()
        q1n = q1.normalized()

        dot = q0n.dot(q1n)

        # If dot < 0, use the opposite of q1 to take shortest path
        if dot < 0.0:
            q1n = -q1n
            dot = -dot

        # If very close, fall back to nlerp
        if dot > 0.9995:
            out = Quaternion(
                q0n.w + t * (q1n.w - q0n.w),
                q0n.x + t * (q1n.x - q0n.x),
                q0n.y + t * (q1n.y - q0n.y),
                q0n.z + t * (q1n.z - q0n.z),
            ).normalized()
            return out

        theta_0 = acos(_clamp(dot, -1.0, 1.0))  # angle between
        theta = theta_0 * t
        sin_theta_0 = sin(theta_0)
        sin_theta = sin(theta)

        s0 = cos(theta) - dot * sin_theta / sin_theta_0
        s1 = sin_theta / sin_theta_0
        return (q0n * s0) + (q1n * s1)

    @staticmethod
    def nlerp(q0: "Quaternion", q1: "Quaternion", t: float) -> "Quaternion":
        if t <= 0.0:
            return q0
        if t >= 1.0:
            return q1
        # Ensure shortest path
        if q0.dot(q1) < 0:
            q1 = -q1
        out = Quaternion(
            q0.w + t * (q1.w - q0.w),
            q0.x + t * (q1.x - q0.x),
            q0.y + t * (q1.y - q0.y),
            q0.z + t * (q1.z - q0.z),
        )
        return out.normalized()

    # ---------- Exponential / Logarithm (optional, useful for advanced blending) ----------
    def log(self) -> "Quaternion":
        """
        Quaternion logarithm. For unit q = [w, v], log(q) = [0, (acos(w)/|v|) * v]
        For non-unit q, log(q) = [ln(|q|), (acos(w/|q|)/|v|) * v]
        """
        n = self.norm()
        vnorm = sqrt(self.x * self.x + self.y * self.y + self.z * self.z)
        if vnorm < 1e-12:
            # Pure real
            return Quaternion(
                (
                    0.0
                    if isclose(n, 1.0, rel_tol=0, abs_tol=1e-12)
                    else (0.0 if n == 0 else (0.0))
                ),
                0.0,
                0.0,
                0.0,
            )
        if n == 0.0:
            return Quaternion(0.0, 0.0, 0.0, 0.0)
        w_over_n = _clamp(self.w / n, -1.0, 1.0)
        a = acos(w_over_n) / vnorm
        return Quaternion(
            0.0 if isclose(n, 1.0, abs_tol=1e-12) else (0.0),
            self.x * a,
            self.y * a,
            self.z * a,
        )

    def exp(self) -> "Quaternion":
        """
        Quaternion exponential. For q = [w0, v], with w0 assumed 0 for typical rot usage:
        exp([0, v]) = [cos(|v|), sin(|v|) * (v/|v|)]
        If scalar part != 0, this omits e^(w0) scaling (kept simple for rotation use-cases).
        """
        vnorm = sqrt(self.x * self.x + self.y * self.y + self.z * self.z)
        if vnorm < 1e-12:
            return Quaternion(cos(vnorm), 0.0, 0.0, 0.0)
        s = sin(vnorm) / vnorm
        return Quaternion(cos(vnorm), self.x * s, self.y * s, self.z * s)

    # ---------- Misc ----------
    def is_close(self, other: "Quaternion", atol: float = 1e-9) -> bool:
        # Equivalent up to sign (q == -q) for rotations:
        if all(isclose(a, -b, abs_tol=atol) for a, b in zip(self, other)):
            return True
        return all(isclose(a, b, abs_tol=atol) for a, b in zip(self, other))

    # Enable (q0 * s0) + (q1 * s1) pattern used in slerp
    def __radd__(self, other):
        if other == 0:
            return self
        return NotImplemented
