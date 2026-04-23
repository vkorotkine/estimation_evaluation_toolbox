import navlie.lib.states as nv_states
import pymlg
import numpy as np
from typing import List
from scipy.spatial.transform import Rotation


def linear_interpolation(x1: nv_states.State, x2: nv_states.State, t: float):
    dt = x2.stamp - x1.stamp
    assert dt >= 0
    s = (t - x1.stamp) / dt
    return x1.plus(s * (x2.minus(x1)))


def se23_to_se3(state: nv_states.SE23State):
    C = state.attitude
    r = state.position
    return nv_states.SE3State(pymlg.SE3.from_components(C, r), state.stamp)


def se23_to_so3(state: nv_states.SE23State):
    C = state.attitude
    return nv_states.SO3State(value=C, stamp=state.stamp)


def extract_euler_angles(states: List[nv_states.SE3State]):
    """Returns (timestamps, euler_angles_deg) where euler_angles_deg is (N, 3) roll/pitch/yaw."""
    stamps = np.array([s.stamp for s in states])
    euler = np.array(
        [
            Rotation.from_matrix(s.value[:3, :3]).as_euler("xyz", degrees=True)
            for s in states
        ]
    )
    return stamps, euler
