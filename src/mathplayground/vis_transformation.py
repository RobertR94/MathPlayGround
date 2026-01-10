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

    q1_np = np.array([np.cos(np.sqrt(angle / 2)), 0.0, np.sin(np.sqrt(angle / 2)), 0.0])
    t1 = np.array([8.0, 2, 4.0, 3.0])

    qq1 = np.quaternion(q1_np[0], q1_np[1], q1_np[2], q1_np[3])
    qm1 = Quaternion.from_axis_angle(ax1, angle)

    rm_1 = RotationMatrix.from_axis_angle(axis_vec=ax1, angle=angle)
    r1 = Rotation.from_axis_angle(ax1, angle)

    ax2 = np.array([1.0, 1.0, 0.0])
    angle = np.pi / 4
