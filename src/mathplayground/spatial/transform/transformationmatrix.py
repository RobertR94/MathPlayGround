from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Union

import numpy as np
from numpy.typing import NDArray

from mathplayground.spatial.transform import rotationmatrix
from mathplayground.spatial.transform.rotationmatrix import RotationMatrix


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
    def from_components(
        cls,
        rmatrix: RotationMatrix,
        translation: Union[NDArray[np.floating], Sequence[float]],
    ) -> TransformationMatrix:
        """
        create a transformation matrix from a rotation matrix and a translation vector
        - param rotationmatrix (NDArray[np.floating]): rotation matrix
        - param translation (NDArray[np.floating]): translation vector
        - return (TransformationMatrix): transformation matrix
        """
        t: NDArray[np.floating] = np.array(translation)
        if t.shape != (3,):
            raise ValueError("translation must be a 3x1 vector")
        return cls(
            np.vstack(
                (
                    np.hstack((rmatrix.matrix, translation)),
                    np.array([0, 0, 0, 1]),
                )
            )
        )
