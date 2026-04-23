import numpy as np
from scipy.spatial.transform import Rotation
from typing import List, Tuple
from navlie.lib.states import SE3State
import pymlg
from pymlg import SE3
import cv2


def transform_to_relative_transformations(seq: List[SE3State]):
    # Given T_{a b_k} sequence, get T_{b_{k-1} b_k} sequence.
    T_list = []
    for T_km, T_k in zip(seq[:-1], seq[1:]):
        # T_{b_{k-1} b_k} =   T_{b_{k-1} a} @ T_{ab_k}
        T_list.append(
            SE3State(value=pymlg.SE3.inverse(T_km.value) @ T_k.value, stamp=T_km.stamp)
        )
    return T_list


def left_quat_matrix(w: float, v: np.ndarray) -> np.ndarray:
    x, y, z = v
    return np.array(
        [
            [w, -x, -y, -z],
            [x, w, -z, y],
            [y, z, w, -x],
            [z, -y, x, w],
        ]
    )


def right_quat_matrix(w: float, v: np.ndarray) -> np.ndarray:
    x, y, z = v
    return np.array(
        [
            [w, -x, -y, -z],
            [x, w, z, -y],
            [y, -z, w, x],
            [z, y, -x, w],
        ]
    )


def hand_eye_quaternion(
    seq1: List[SE3State], seq2: List[SE3State], use_weight_factor: bool = False
) -> Tuple[np.ndarray, np.ndarray]:
    """SO(3) hand-eye calibration via quaternion linear system (Daniilidis 1999).

    Solves for the rotation ``R_bl`` (from sensor ``l`` to body ``b``) given
    two sequences of *relative* SE(3) transformations.

    The method builds the linear system ``A @ q_bl = 0`` from consecutive
    relative-pose pairs using quaternion product matrices, then extracts the
    calibration quaternion as the right singular vector of ``A``.

    Args:
        seq1: Relative body-frame transforms ``T_{b_{k-1} b_k}`` (e.g. from
            ground truth or wheel odometry).
        seq2: Relative sensor-frame transforms ``T_{l_{k-1} l_k}`` (e.g. from
            LiDAR odometry).
        use_weight_factor: If True, down-weight pairs with large rotation-angle
            discrepancy between the two sensors.

    Returns:
        Tuple ``(R_bl, singular_values)`` — calibration rotation matrix and
        the singular values of ``A`` (useful for diagnosing excitation).
    """
    # seq1: T_{b_{k-1} b_k}
    # seq2: T_{l_{k-1} l_k}
    # Return rotation: R_bl

    A_list = []

    angles1 = [np.linalg.norm(pymlg.SO3.Log(T.attitude)) for T in seq1]
    angles2 = [np.linalg.norm(pymlg.SO3.Log(T.attitude)) for T in seq2]
    angle_diffs = [np.abs(a1) - np.abs(a2) for a1, a2 in zip(angles1, angles2)]

    for T1, T2, angle_diff in zip(seq1, seq2, angle_diffs):
        C1, _ = pymlg.SE3.to_components(T1.value)
        C2, _ = pymlg.SE3.to_components(T2.value)
        q1 = Rotation.from_matrix(C1).as_quat(scalar_first=True)
        q2 = Rotation.from_matrix(C2).as_quat(scalar_first=True)

        A_list.append(
            left_quat_matrix(q1[0], q1[1:]) - right_quat_matrix(q2[0], q2[1:])
        )
        if use_weight_factor:
            factor = 1
            if angle_diff > 1:
                factor = 1 / angle_diff
            A_list[-1] = factor * A_list[-1]

    A = np.vstack(A_list)
    U, S, V = np.linalg.svd(A)
    q_bl = V[3, :]
    R_bl = Rotation.from_quat(q_bl, scalar_first=True).as_matrix()
    return R_bl, S


def hand_eye_cv2(seq1: List[SE3State], seq2: List[SE3State]) -> np.ndarray:
    """SE(3) hand-eye calibration via OpenCV's ``calibrateHandEye``.

    Args:
        seq1: Relative body-frame transforms ``T_{b_{k-1} b_k}``.
        seq2: Relative sensor-frame transforms ``T_{l_{k-1} l_k}``.

    Returns:
        ``T_bl`` as a 4×4 SE(3) matrix (body → sensor).
    """
    # seq1: T_{b_{k-1} b_k}
    # seq2: T_{l_{k-1} l_k}
    C_bl, r_l_bl = cv2.calibrateHandEye(
        [s.attitude for s in seq1],
        [s.position.reshape(-1) for s in seq1],
        [s.attitude for s in seq2],
        [s.position.reshape(-1) for s in seq2],
    )

    T_bl = SE3.from_components(C_bl, r_l_bl)
    return T_bl
