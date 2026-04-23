from typing import List
import navlie as nav
from navlie.lib import (
    SE3State,
)
import numpy as np
from pymlg import SO3, SE3, SE23


def get_trajectories(ds_id: str, freq: float, t_start: float = 0, t_end: float = 50):

    dt = 1 / freq
    t = np.arange(t_start, t_end, dt)
    xi_list = [
        5 * np.array([np.sin(t[lv1]), np.sin(3 * t[lv1]), np.sin(0.5 * t[lv1])])
        for lv1 in range(t.shape[0])
    ]
    r_list = [
        np.array([np.cos(stamp), np.sin(stamp), np.sin(3 * stamp)]) for stamp in t
    ]

    if ds_id == "DECAR_Zero_Acc":
        states = [
            SE3State(
                SE3.from_components(
                    C=SO3.Exp(xi_list[lv1]),
                    r=np.array([0, 0, 0]),
                ),
                stamp=t[lv1],
            )
            for lv1 in range(t.shape[0])
        ]
    if ds_id == "DECAR_Zero_Gyro":

        states = [
            SE3State(
                SE3.from_components(C=np.eye(3), r=r_list[lv1]),
                stamp=t[lv1],
            )
            for lv1 in range(t.shape[0])
        ]
    if ds_id == "DECAR_Fully_Excited":

        states = [
            SE3State(
                SE3.from_components(C=SO3.Exp(xi_list[lv1]), r=r_list[lv1]),
                stamp=t[lv1],
            )
            for lv1 in range(t.shape[0])
        ]
    if ds_id == "DECAR_Zero_Motion":

        states = [
            SE3State(
                SE3.from_components(
                    C=np.eye(3),
                    r=np.zeros(
                        3,
                    ),
                ),
                stamp=t[lv1],
            )
            for lv1 in range(t.shape[0])
        ]
    if ds_id == "DECAR_Circular":

        cur_att = np.eye(3)

        states = []
        for lv1 in range(t.shape[0]):
            stamp = t[lv1]
            speed = 1.0
            x = 1.0 * np.cos(speed * stamp)
            y = 1.0 * np.sin(speed * stamp)
            z = 0.5 * np.sin(3 * speed * stamp)
            omega = np.array([0.0, 0.0, 1.0])
            cur_att = cur_att @ SO3.Exp(omega * dt)
            pose = SE3State(
                value=SE3.from_components(cur_att, np.array([x, y, z])),
                stamp=stamp,
            )
            states.append(pose)
    if ds_id == "DECAR_Straight_Line":
        states = [
            SE3State(
                SE3.from_components(
                    C=np.eye(3),
                    r=np.array([t[lv1], 0, 0]),
                ),
                stamp=t[lv1],
            )
            for lv1 in range(t.shape[0])
        ]
    return states
