from __future__ import annotations

from math import sqrt

import matplotlib.pyplot as plt
import numpy as np
import quaternion
from numpy.typing import NDArray
from scipy.spatial.transform import RigidTransform, Rotation

from mathplayground.spatial.transform.quaternion import Quaternion
from mathplayground.spatial.transform.rotationmatrix import RotationMatrix
from mathplayground.spatial.transform.transformationmatrix import TransformationMatrix


def plot_frame(ax, frame: NDArray, color):
    pass


def main():
    ax1 = np.array([0.0, 1.0, 0.0])
    angle = np.pi / 2

    q1_np = np.array([np.cos(angle / 2), 0.0, np.sin(angle / 2), 0.0])
    t1 = np.array([8.0, 2, 4.0])

    qq1 = quaternion.quaternion(q1_np[0], q1_np[1], q1_np[2], q1_np[3])

    qm1 = Quaternion.from_axis_angle(ax1, angle)

    rm_1 = RotationMatrix.from_axis_angle(axis_vec=ax1, angle=angle)
    r1 = Rotation.from_rotvec(angle * ax1)
    rg_t1 = RigidTransform.from_components(rotation=r1, translation=t1)

    ax2 = np.array([1.0, 1.0, 0.0])
    ax2 = ax2 / np.linalg.norm(ax2)
    angle2 = np.pi / 4

    q2_np = np.array(
        [
            np.cos(angle2 / 2),
            ax2[0] * np.sin((angle2) / 2),
            ax2[1] * np.sin((angle2) / 2),
            0.0,
        ]
    )
    t2 = np.array([3.0, 1, 7.0])

    qq2 = quaternion.quaternion(q2_np[0], q2_np[1], q2_np[2], q2_np[3])
    qm2 = Quaternion.from_axis_angle(ax2, angle2)

    rm_2 = RotationMatrix.from_axis_angle(axis_vec=ax2, angle=angle2)
    r2 = Rotation.from_rotvec(angle2 * ax2)
    rg_t2 = RigidTransform.from_components(rotation=r2, translation=t2)

    print(f"Compare quaternions: \n")

    print(f"q1_np: {q1_np}")
    print(f"qq1: {qq1}")
    print(f"qm1: {qm1}")
    print(f"r1_quat: {r1.as_quat(scalar_first=True)}")
    print()
    print(f"q2_np: {q2_np}")
    print(f"qq2: {qq2}")
    print(f"qm2: {qm2}")
    print(f"r2_quat: {r2.as_quat(scalar_first=True)}")

    assert np.allclose(
        q1_np, quaternion.as_float_array(qq1), atol=1e6
    ), f"quaternions are not equal q1_np: {q1_np}, qq1: {quaternion.as_float_array(qq1)}"
    assert np.allclose(
        q1_np, qm1.as_numpy()
    ), f"quaternions are not equal q1_np: {q1_np}, qm1: {qm1}"
    assert np.allclose(
        q1_np, r1.as_quat(scalar_first=True)
    ), f"quaternions are not equal q1_np: {q1_np}, r1_quat: {r1.as_quat(scalar_first=True)}"

    assert np.allclose(
        q2_np, quaternion.as_float_array(qq2), atol=1e6
    ), f"quaternions are not equal q2_np: {q2_np}, qq2: {qq2}"
    assert np.allclose(
        q2_np, qm2.as_numpy()
    ), f"quaternions are not equal q2_np: {q2_np}, qm2: {qm2}"
    assert np.allclose(
        q2_np, r2.as_quat(scalar_first=True)
    ), f"quaternions are not equal q2_np: {q2_np}, r2_quat: {r2.as_quat(scalar_first=True)}"

    print(f"Compare rotation matrices: \n")

    print(f"rm_1: {rm_1}")
    print(f"r1: {r1.as_matrix()}")
    print()
    print(f"rm_2: {rm_2}")
    print(f"r2: {r2.as_matrix()}")
    print()
    assert np.allclose(
        rm_1.matrix, r1.as_matrix()
    ), f"rotation matrices are not equal rm_1: {rm_1}, r1: {r1.as_matrix()}"

    # t2 in t1 frame (quaternion)

    qm2_inv = qm2.inverse()
    qm1_in_2 = qm2_inv * qm1

    qq2_inv = qq2.conjugate() / np.power(np.linalg.norm(qq2), 2)
    qq1_in_2 = qq2_inv * qq1

    print(f"qm2_inv: {qm2_inv}")
    print(f"qq2_inv: {qq2_inv}")
    print(f"qm1_in_2: {qm1_in_2}")
    print(f"qq1_in_2: {qq1_in_2}")
    print()

    assert np.allclose(
        qm2_inv.as_numpy(), qq2_inv.as_numpy()
    ), f"quaternions are not equal qm2_inv: {qm2_inv}, qq2_inv: {qq2_inv}"
    assert np.allclose(
        qm1_in_2.as_numpy(), qq1_in_2.as_numpy()
    ), f"quaternions are not equal qm1_in_2: {qm1_in_2}, qq1_in_2: {qq1_in_2}"

    t1_in_t2_t = qm1_in_2.rotate_vector(())

    # t2 in t1 frame (rotation matrix)
    t1_in_t2_m = rg_t2.inverse().dot(rg_t1)


if __name__ == "__main__":
    main()
