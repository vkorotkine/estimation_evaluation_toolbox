import yaml
import numpy as np
from pathlib import Path
from typing import List, Union
from navlie.lib.states import SE3State, SE23State
from pymlg import SO3, SE3, SE23
from scipy.spatial.transform import Rotation


def save_to_tum_format(
    fpath: Path,
    traj: List[Union[SE3State, SE23State]],
    C_ba: bool = True,
    jpl: bool = True,
) -> None:
    """Save a trajectory to TUM format.

    TUM format per line: ``timestamp tx ty tz qx qy qz qw``
    For SE(2,3) states an additional ``vx vy vz`` is appended.

    This mirrors :func:`load_from_tum_format` — the ``C_ba`` parameter controls
    which rotation convention is written to disk.

    Args:
        fpath: Output file path.
        traj: List of SE3State or SE23State objects. The ``.attitude`` attribute
            must hold C_ab (the navlie convention).
        C_ba: If True, transpose each rotation before saving so that the file
            stores C_ba. If False, C_ab is stored directly.
        jpl: If True, negate the quaternion vector part to convert from
            Hamilton (scipy default) to JPL convention.
    """
    jpl_vs_hamilton = {True: "JPL", False: "Hamilton"}
    se3_case = traj[0].dof == 6  # otherwise assume SE23
    pose_header = {
        True: "# timestamp(s) tx ty tz qx qy qz qw",
        False: "# timestamp(s) tx ty tz qx qy qz qw vx vy vz",
    }
    # state.attitude = C_ab; optionally transpose to store C_ba
    rot_list = [state.attitude.T if C_ba else state.attitude for state in traj]
    # scipy as_quat() returns Hamilton [qx, qy, qz, qw] (scalar last)
    quat_list = [Rotation.from_matrix(C).as_quat() for C in rot_list]
    pos_list = [T.position for T in traj]
    if not se3_case:
        vel_list = [T.velocity for T in traj]

    with open(fpath, "w+") as f:
        f.write(f"# Quaternion convention: {jpl_vs_hamilton[jpl]}\n")
        f.write(pose_header[se3_case] + "\n")
        for lv1 in range(len(pos_list)):
            q = quat_list[lv1].copy()  # [qx, qy, qz, qw]
            if jpl:
                q[0:3] = -q[0:3]  # negate vector part for JPL
            line = "{:.9f} {:.5f} {:.5f} {:.5f} {:.5f} {:.5f} {:.5f} {:.5f}".format(
                traj[lv1].stamp,
                pos_list[lv1][0],
                pos_list[lv1][1],
                pos_list[lv1][2],
                q[0],
                q[1],
                q[2],
                q[3],
            )
            if not se3_case:
                line = line + " {:.5f} {:.5f} {:.5f}".format(
                    vel_list[lv1][0],
                    vel_list[lv1][1],
                    vel_list[lv1][2],
                )
            f.write(line + "\n")


def load_from_tum_format(
    fpath: str,
    C_ba: bool,
    jpl: bool = False,
) -> List[Union[SE3State, SE23State]]:
    """Load a trajectory from TUM format.

    Lines starting with ``#`` are treated as comments and skipped.
    Lines with 8 fields are parsed as SE(3); lines with 11 fields include
    velocity and are parsed as SE(2,3).

    Args:
        fpath: Path to the TUM trajectory file.
        C_ba: If True, the file stores ``C_ba`` (body-to-world rotation) and
            the attitude is set to ``C_ab = C_ba.T``.  If False, the file
            stores ``C_ab`` directly.
        jpl: If True, negate the quaternion vector part before conversion
            (JPL → Hamilton).  Defaults to False (Hamilton / scipy convention).

    Returns:
        List of SE3State or SE23State objects with ``.attitude = C_ab`` and
        ``.position = r_a_ba``. Note: If quaternion part of the line is all zeros, orientation is set to identity.
    """
    states = []
    with open(fpath, "r") as f:
        for line in f:
            parts = line.strip().split()
            if not parts or line.startswith("#"):
                continue

            t = float(parts[0])
            r_a_ba = np.array([float(parts[1]), float(parts[2]), float(parts[3])])
            quat = np.array(
                [float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])]
            )

            if jpl:
                quat[0:3] = -quat[0:3]

            if not np.allclose(quat, np.zeros(quat.shape)):
                C = Rotation.from_quat(quat).as_matrix()
            else:
                C = np.eye(3)

            if C_ba:
                C_ab = C.T
            else:
                C_ab = C
            if len(parts) == 8:  # t, r, q, standard tum format
                state = SE3State(value=SE3.from_components(C=C_ab, r=r_a_ba), stamp=t)
            if len(parts) == 11:  # if we have velocity in addition to everything else.
                v_a_ba = np.array([float(parts[8]), float(parts[9]), float(parts[10])])
                state = SE23State(
                    value=SE23.from_components(C=C_ab, r=r_a_ba, v=v_a_ba), stamp=t
                )
            states.append(state)

    return states
