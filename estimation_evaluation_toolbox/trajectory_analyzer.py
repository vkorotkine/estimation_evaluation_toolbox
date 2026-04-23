import logging
import typing
from pathlib import Path

import matplotlib.pyplot as plt
import navlie.bspline as nv_bspline
import navlie.lib.states as nv_states
import navlie.utils as nv_utils
import numpy as np
from navlie.utils import plot_poses
from estimation_evaluation_toolbox.utils.lie import extract_euler_angles


class TrajectoryAnalyzer:
    """A class to analyze a trajectory, computing velocities and plotting results."""

    # Translational velocities
    linear_velocities: np.ndarray
    # Angular velocities
    angular_velocities: np.ndarray
    # Body frame translational velocities
    body_frame_velocities: np.ndarray
    # Timestamps corresponding to the velocities
    timestamps: np.ndarray
    # Poses evaluated at the timestamps
    eval_poses: typing.List[nv_states.SE3State]
    # Original input poses
    poses: typing.List[nv_states.SE3State]

    # Trajectory statistics
    trajectory_length: float
    average_speed: float
    max_speed: float

    def __init__(
        self,
        poses: typing.List[nv_states.SE3State],
        eval_dt: float = 0.10,
    ):
        self.poses = poses
        spline = nv_bspline.SE3Bspline(poses)
        start_time = spline.start_time
        end_time = spline.end_time

        logging.info("Analyzing trajectory...")
        logging.info(f"Number of input poses: {len(poses)}")
        eval_stamps = np.arange(start_time, end_time, eval_dt)
        omegas = []
        alphas = []
        velocities = []
        accelerations = []
        stamps = []
        eval_poses = []
        body_frame_velocities = []
        for t in eval_stamps:
            pose = spline.get_pose(t)
            omega_b_ba, v_a_ba = spline.get_velocity(t)
            alpha_b_ba, a_a_ba = spline.get_acceleration(t)
            if pose is not None and omega_b_ba is not None:
                omegas.append(omega_b_ba)
                velocities.append(v_a_ba)
                alphas.append(alpha_b_ba)
                accelerations.append(a_a_ba)

                # Compute body frame velocities
                v_b_ba = pose.attitude.T @ v_a_ba
                body_frame_velocities.append(v_b_ba)
                stamps.append(t)
                eval_poses.append(pose)

        end_time = stamps[-1]
        start_time = stamps[0]
        logging.info(f"Dataset total duration: {end_time - start_time:.2f} seconds")
        self.linear_velocities = np.array(velocities)
        self.linear_accelerations = np.array(accelerations)
        self.angular_velocities = np.array(omegas)
        self.angular_accelerations = np.array(alphas)
        self.body_frame_velocities = np.array(body_frame_velocities)

        self.timestamps = np.array(stamps)
        self.eval_poses = eval_poses

        # Compute trajectory length
        traj_length = 0.0
        for i in range(1, len(self.eval_poses)):
            p1 = self.eval_poses[i - 1].position
            p2 = self.eval_poses[i].position
            traj_length += np.linalg.norm(p2 - p1)

        self.trajectory_length = traj_length
        logging.info(f"Trajectory length: {self.trajectory_length:.2f} m")

        # Compute average speed
        total_time = self.timestamps[-1] - self.timestamps[0]
        avg_speed = traj_length / total_time
        self.average_speed = avg_speed
        logging.info(f"Average speed: {self.average_speed:.2f} m/s")
        # Compute max speed
        speeds = np.linalg.norm(self.linear_velocities, axis=1)
        max_speed = np.max(speeds)
        self.max_speed = max_speed
        logging.info(f"Max speed: {self.max_speed:.2f} m/s")

        # Print total trajectory time
        logging.info(f"Total trajectory time: {total_time:.2f} seconds")

    def plot_trajectory(self, step=50, plot_2d=False):
        fig, ax = plot_poses(
            self.eval_poses,
            label="Trajectory",
            step=step,
            plot_2d=plot_2d,
        )
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        # ax.set_zlabel("z (m)")
        ax.set_title("Trajectory")
        return fig, ax

    def plot_positions(self):
        positions = np.hstack([s.position.reshape(-1, 1) for s in self.eval_poses])
        positions = positions - positions[:, 0].reshape(-1, 1)
        positions = positions.T
        fig, ax = plt.subplots(1, 1, figsize=(10, 8))
        ax = [ax]
        ax[0].set_title("Positions")
        ax[0].plot(self.timestamps, positions[:, 0], label="Pos X")
        ax[0].plot(self.timestamps, positions[:, 1], label="Pos Y")
        ax[0].plot(self.timestamps, positions[:, 2], label="Pos Z")
        ax[0].set_ylabel("Position (m)")
        ax[0].legend()

        return fig, ax

    def plot_velocities(self):
        fig, ax = plt.subplots(3, 1, figsize=(10, 8))
        ax[0].set_title("Angular Velocities")
        ax[0].plot(self.timestamps, self.angular_velocities[:, 0], label="Omega X")
        ax[0].plot(self.timestamps, self.angular_velocities[:, 1], label="Omega Y")
        ax[0].plot(self.timestamps, self.angular_velocities[:, 2], label="Omega Z")
        ax[0].set_ylabel("Angular Velocity [rad/s]")
        ax[0].legend()

        ax[1].set_title("Inertial Velocities")
        ax[1].plot(self.timestamps, self.linear_velocities[:, 0], label="Velocity X")
        ax[1].plot(self.timestamps, self.linear_velocities[:, 1], label="Velocity Y")
        ax[1].plot(self.timestamps, self.linear_velocities[:, 2], label="Velocity Z")
        ax[1].set_ylabel("Linear Velocity [m/s]")
        ax[1].set_xlabel("Time [s]")
        ax[1].legend()

        ax[2].set_title("Body Frame Velocities")
        ax[2].plot(
            self.timestamps, self.body_frame_velocities[:, 0], label="Velocity X"
        )
        ax[2].plot(
            self.timestamps, self.body_frame_velocities[:, 1], label="Velocity Y"
        )
        ax[2].plot(
            self.timestamps, self.body_frame_velocities[:, 2], label="Velocity Z"
        )
        ax[2].set_ylabel("Linear Velocity [m/s]")
        ax[2].set_xlabel("Time [s]")
        ax[2].legend()
        fig.tight_layout()
        return fig, ax

    def plot_accelerations(self):
        fig, ax = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
        ax[0].set_title("Angular Accelerations")
        ax[0].plot(self.timestamps, self.angular_accelerations[:, 0], label="Alpha X")
        ax[0].plot(self.timestamps, self.angular_accelerations[:, 1], label="Alpha Y")
        ax[0].plot(self.timestamps, self.angular_accelerations[:, 2], label="Alpha Z")
        ax[0].set_ylabel("Angular Acceleration [rad/s²]")
        ax[0].legend()

        ax[1].set_title("Linear Accelerations")
        ax[1].plot(self.timestamps, self.linear_accelerations[:, 0], label="Accel X")
        ax[1].plot(self.timestamps, self.linear_accelerations[:, 1], label="Accel Y")
        ax[1].plot(self.timestamps, self.linear_accelerations[:, 2], label="Accel Z")
        ax[1].set_ylabel("Linear Acceleration [m/s²]")
        ax[1].set_xlabel("Time [s]")
        ax[1].legend()
        fig.tight_layout()
        return fig, ax

    def plot_euler(self, step=50):
        fig, ax = plot_poses(
            self.eval_poses,
            label="Trajectory",
            step=step,
            plot_2d=False,
        )

        t, euler = extract_euler_angles(self.eval_poses)
        fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
        labels = ["Roll (deg)", "Pitch (deg)", "Yaw (deg)"]
        for i, (ax, ylabel) in enumerate(zip(axes, labels)):
            ax.plot(t, euler[:, i])
            ax.set_ylabel(ylabel)
            ax.legend()
            ax.grid(True)
        axes[-1].set_xlabel("Time (s)")
        fig.tight_layout()

        return fig, ax

    def save_plots(self, plot_dir: Path):
        plot_dir = Path(plot_dir)
        plot_dir.mkdir(parents=True, exist_ok=True)

        fig, _ = self.plot_trajectory(plot_2d=True)
        fig.savefig(plot_dir / "trajectory_2d.pdf", bbox_inches="tight")
        plt.close(fig)

        fig, _ = self.plot_trajectory(plot_2d=False)
        fig.savefig(plot_dir / "trajectory_3d.pdf", bbox_inches="tight")
        plt.close(fig)

        fig, _ = self.plot_positions()
        fig.savefig(plot_dir / "positions.pdf", bbox_inches="tight")
        plt.close(fig)

        fig, _ = self.plot_velocities()
        fig.savefig(plot_dir / "velocities.pdf", bbox_inches="tight")
        plt.close(fig)

        fig, _ = self.plot_accelerations()
        fig.savefig(plot_dir / "accelerations.pdf", bbox_inches="tight")
        plt.close(fig)

        fig, _ = self.plot_euler()
        fig.savefig(plot_dir / "euler_angles.pdf", bbox_inches="tight")
        plt.close(fig)

        logging.info(f"Plots saved to {plot_dir}")
