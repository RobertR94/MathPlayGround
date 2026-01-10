from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Union

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class RotationMatrix:
    
    matrix: NDArray[np.floating]

    @classmethod
    def from_matrix(
        cls, matrix: Union[NDArray[np.floating], Sequence[Sequence[float]]]
    ) -> RotationMatrix:
        """
        create a rotation matrix from a matrix
        - param matrix (NDArray[np.floating]): rotation matrix
        - return (RotationMatrix): rotation matrix
        """
        m = np.array(matrix)

        if m.shape != (3, 3):
            raise ValueError("matrix must be a 3x3 matrix")

        return cls(m)

    @classmethod
    def from_quaternion(cls, quaternion: NDArray[np.floating]) -> RotationMatrix:
        raise NotImplementedError, "not implemented yet"
        # TODO: implement

    @classmethod
    def from_axis_angle(
        cls, axis_vec: Union[NDArray[np.floating], Sequence[float]], angle: float
    ) -> RotationMatrix:
        """
        create a transformation matrix from an axis angle
        - param axis_vec (NdArray[np.flaoting], Sequence[float]): axis vector
        - param angle (float): angle in radians
        - return (TransformationMatrix): transformation matrix
        """
        if angle < 0:
            raise ValueError("angle must be positive")
        elif angle > np.pi:
            raise ValueError("angle must be smaller than pi")

        t = 1 - np.cos(angle)
        c = np.cos(angle)
        s = np.sin(angle)
        a = np.array(
            [
                [
                    t * np.square(axis_vec[0]) + c,
                    t * axis_vec[0] * axis_vec[1] - s * axis_vec[2],
                    t * axis_vec[0] * axis_vec[2] + s * axis_vec[1],
                ],
                [
                    t * axis_vec[0] * axis_vec[1] + s * axis_vec[2],
                    t * np.square(axis_vec[1]) + c,
                    t * axis_vec[1] * axis_vec[2] - s * axis_vec[0],
                ],
                [
                    t * axis_vec[0] * axis_vec[2] - s * axis_vec[1],
                    t * axis_vec[1] * axis_vec[2] + s * axis_vec[0],
                    t * np.square(axis_vec[2]) + c,
                ]
            ]
        )

        return cls(a)

    def __matmul__(self, other: RotationMatrix) -> RotationMatrix:
        return RotationMatrix(self.matrix @ other.matrix)
    
