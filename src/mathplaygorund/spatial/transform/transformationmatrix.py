from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Union

import numpy as np
from numpy._typing import NDArray


@dataclass(frozen=True)
class TransformationMatrix:

    matrix: NDArray[np.floating]

    @classmethod
    def from_matrix(
        cls, matrix: Union[NDArray[np.floating], Sequence[Sequence[float]]]
    ) -> TransformationMatrix:
        """
        create a transformation matrix from a matrix
        - param matrix (NDArray[np.floating]): transformation matrix
        - return (TransformationMatrix): transformation matrix
        """
        m = np.array(matrix)

        if m.shape != (4, 4):
            raise ValueError("matrix must be a 4x4 matrix")

        return cls(m)

    @classmethod
    def from_axis_angle(
        cls, axis_vec: Union[NdArray[np.flaoting], Sequence[float]], angle: float
    ) -> TransformationMatrix:
        """
        create a transformation matrix from an axis angle
        - param axis_vec (NdArray[np.flaoting], Sequence[float]): axis vector
        - param angle (float): angle in radians
        - return (TransformationMatrix): transformation matrix
        """
        return cls()
