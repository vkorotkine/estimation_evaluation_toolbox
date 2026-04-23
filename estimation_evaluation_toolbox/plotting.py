import logging
import matplotlib.pyplot as plt
from typing import List, Dict
import navlie.lib.states as nv_states
from navlie.lib.imu import IMUKinematics, IMUState, IMU
import numpy as np
import pymlg
import navlie.utils as nv_utils
from pathlib import Path
from datetime import datetime


def plot_imu(
    imu_data: List[IMU],
    gt_states: List[nv_states.SE23State],
    dr_states: List[nv_states.SE3State],
    plot_dir: Path,
    grav_mag=9.8065,
    stylesheet: str = None,
):
    if stylesheet:
        plt.style.use(stylesheet)
    plot_dir = plot_dir / "imu"

    gt_states: List[nv_states.SE23State] = gt_states

    T0 = IMUState(
        nav_state=gt_states[0].value,
        bias_gyro=np.zeros(3),
        bias_accel=np.zeros(3),
        stamp=gt_states[0].stamp,
        direction="left",
    )
    T_list: List[IMUState] = [T0]

    gravity = np.array([0, 0, -grav_mag])
    imu_kin = IMUKinematics(np.eye(5), gravity=gravity)

    # the last IMU measurement was used to predict past the time we wanted, hence the -1
    dt = imu_data[1].stamp - imu_data[0].stamp
    for lv1, u in enumerate(imu_data[:-1]):
        T_km = T_list[-1]
        T_k = imu_kin.evaluate(T_km.copy(), u, dt)
        T_k.stamp = u.stamp
        T_list.append(T_k)
        dt = T_k.stamp - T_km.stamp

    states_dr: List[nv_states.SE23State] = [
        nv_states.SE23State(value=T.nav_state, stamp=T.stamp) for T in T_list
    ]
    plot_2d = True

    t_dr_input = np.array([s.stamp for s in dr_states])

    log_dr_input = np.hstack(
        [pymlg.SO3.Log(s.attitude).reshape(-1, 1) for s in dr_states]
    )

    if plot_dir is not None:
        logging.info("Plotting.. ")
        plot_dir.mkdir(exist_ok=True, parents=True)
        fig, ax = nv_utils.plot_poses(
            gt_states, arrow_length=0.2, plot_2d=plot_2d, step=30
        )
        plt.title("GT")
        plt.savefig(plot_dir / "gt_states.png")
        logging.info(f"Saved: {plot_dir / 'gt_states.png'}")
        fig, ax = nv_utils.plot_poses(states_dr, arrow_length=0.2, plot_2d=plot_2d)
        plt.title("DR")
        plt.savefig(plot_dir / "states_dr_navlie.png")
        logging.info(f"Saved: {plot_dir / 'states_dr_navlie.png'}")

        t_gt = np.array([s.stamp for s in gt_states])
        t_dr = np.array([s.stamp for s in states_dr])

        pos_gt = np.hstack([s.position.reshape(-1, 1) for s in gt_states])
        pos_dr = np.hstack([s.position.reshape(-1, 1) for s in states_dr])

        fig, axes = plt.subplots(3, 1, figsize=(10, 8))
        labels = ["x", "y", "z"]
        for i in range(3):
            axes[i].plot(t_gt, pos_gt[i, :], label="GT")
            axes[i].plot(t_dr, pos_dr[i, :], "--", label="DR")
            axes[i].set_ylabel(f"{labels[i]} (m)")
            axes[i].grid(True)
        axes[2].legend(loc="lower right")
        axes[2].set_xlabel("Time (s)")
        plt.tight_layout()
        plt.savefig(plot_dir / "positions.png")
        logging.info(f"Saved: {plot_dir / 'positions.png'}")

        log_gt = np.hstack(
            [pymlg.SO3.Log(s.attitude).reshape(-1, 1) for s in gt_states]
        )
        log_dr = np.hstack(
            [pymlg.SO3.Log(s.attitude).reshape(-1, 1) for s in states_dr]
        )

        fig, axes = plt.subplots(3, 1, figsize=(10, 8))
        labels = ["x", "y", "z"]
        for i in range(3):
            axes[i].plot(t_gt, log_gt[i, :], label="Groundtruth")
            axes[i].plot(
                t_dr,
                log_dr[i, :],
                "--",
                label="Deadreckoned, navlie with sim measurements",
            )
            axes[i].plot(
                t_dr_input, log_dr_input[i, :], "-", label="DR (input)"
            )
            axes[i].set_ylabel(f"$\\xi_{{{labels[i]}}}$ (rad)")
            axes[i].grid(True)
        axes[2].legend(loc="lower right")
        axes[2].set_xlabel("Time (s)")
        plt.tight_layout()
        plt.savefig(plot_dir / "rotations.png")
        logging.info(f"Saved: {plot_dir / 'rotations.png'}")

        vel_gt = np.hstack([s.velocity.reshape(-1, 1) for s in gt_states])
        vel_dr = np.hstack([s.velocity.reshape(-1, 1) for s in states_dr])

        fig, axes = plt.subplots(3, 1, figsize=(10, 8))
        labels = ["x", "y", "z"]
        for i in range(3):
            axes[i].plot(t_gt, vel_gt[i, :], label="GT")
            axes[i].plot(t_dr, vel_dr[i, :], "--", label="DR")
            axes[i].set_ylabel(f"{labels[i]} (m/s)")

            axes[i].grid(True)
        axes[2].legend(loc="lower right")
        axes[2].set_xlabel("Time (s)")
        plt.tight_layout()
        plt.savefig(plot_dir / "velocities.png")
        logging.info(f"Saved: {plot_dir / 'velocities.png'}")


def plot_timestamps(
    all_timestamps, plot_start=None, plot_end=None, plot_dir=None, fig_name=None
):
    """Plot message timestamps for each topic."""
    # Find global start time
    global_start = min(min(timestamps) for timestamps in all_timestamps.values())
    global_end = max(max(timestamps) for timestamps in all_timestamps.values())

    # Apply time range filter and normalize
    filtered_timestamps = {}
    for topic, timestamps in all_timestamps.items():
        relative_times = [t - global_start for t in timestamps]
        if plot_start is not None or plot_end is not None:
            start = plot_start if plot_start is not None else 0
            end = plot_end if plot_end is not None else max(relative_times)
            filtered = [t for t in relative_times if start <= t <= end]
            filtered_timestamps[topic] = filtered
        else:
            filtered_timestamps[topic] = relative_times

    # Create plot
    fig, ax = plt.subplots(figsize=(12, 6))
    colors = plt.cm.tab10(range(len(filtered_timestamps)))

    for idx, (topic, timestamps) in enumerate(sorted(filtered_timestamps.items())):
        y_pos = idx
        ax.scatter(
            timestamps,
            [y_pos] * len(timestamps),
            c=[colors[idx]],
            marker="|",
            s=100,
            label=topic,
        )

    ax.set_yticks(range(len(filtered_timestamps)))
    ax.set_yticklabels(sorted(filtered_timestamps.keys()))
    ax.set_xlabel("Time (seconds, relative to start)")
    ax.set_ylabel("Topic")
    ax.grid(True, alpha=0.3)

    # Title with actual start time
    start_datetime = datetime.fromtimestamp(global_start)
    end_datetime = datetime.fromtimestamp(global_end)
    ax.set_title(f"Start: {start_datetime}, End: {end_datetime}")

    plt.tight_layout()

    if fig_name is None:
        fig_name = "timestamps.png"

    if plot_dir:
        plot_path = Path(plot_dir)
        plot_path.mkdir(parents=True, exist_ok=True)
        save_path = plot_path / fig_name
        plt.savefig(save_path, dpi=150)
        logging.info(f"Plot saved to: {save_path}")
        plt.close()
    else:
        plt.show()

