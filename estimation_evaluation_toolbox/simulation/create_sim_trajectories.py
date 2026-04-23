# Specify folder.
# Need to create a trajectory and plot it.
# Open and Write a small rosbag.
import navlie
from estimation_evaluation_toolbox.simulation.bspline_generation import get_trajectories
import navlie.bspline as nv_bspline
import navlie.lib.states as nv_states
from typing import List
import numpy as np
import pymlg
from estimation_evaluation_toolbox.io.text_files import save_to_tum_format
import struct
import rosbag
from sensor_msgs.msg import PointCloud2, PointField
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu
from pathlib import Path
from scipy.spatial.transform import Rotation
from tf2_msgs.msg import TFMessage
from rospy import Time
from geometry_msgs.msg import TransformStamped
import navlie.utils as nv_utils
from estimation_evaluation_toolbox.datasets import BagDataset
import matplotlib.pyplot as plt


def main():
    traj_dir = Path("sim_data")  # override by passing a path to write_bag directly
    ds_ids = [
        "DECAR_Zero_Acc",
        "DECAR_Zero_Gyro",
        "DECAR_Fully_Excited",
        "DECAR_Zero_Motion",
        "DECAR_Circular",
        "DECAR_Straight_Line",
    ]
    ds_dict = {ds_id: get_trajectories(ds_id, freq=20, t_end=1) for ds_id in ds_ids}
    landmarks_ = landmarks(n_landmarks=3, debug=False)
    for ds_id, se3_traj in ds_dict.items():
        save_dir = traj_dir / ds_id
        save_dir.mkdir(parents=True, exist_ok=True)
        se23_traj = se3_to_se23(se3_traj)
        save_to_tum_format(save_dir / "gt_trajectory.txt", se23_traj)
        bag_path = save_dir / "data.bag"
        write_bag(
            se3_traj,
            landmarks_,
            save_dir / "data.bag",
            "/groundtruth",
            "/radar0",
            "odom",
            "base_link",
            "imu",
            "/lidar0",
        )

        ds = BagDataset(ds_id, bag_path, "/groundtruth", None, None)
        plt.figure()
        nv_utils.plot_poses(ds.gt_states())
        plt.savefig(save_dir / "gt_poses.pdf", bbox_inches="tight")
        plot_velocities(ds.gt_states(), save_dir / "body_vels.pdf")


def plot_velocities(states: List[nv_states.SE23State], save_path: Path):
    vels = []
    t = np.array([x.stamp for x in states])
    for T in states:
        C_ab = T.attitude
        v_a_ba = T.velocity
        v_b_ba = C_ab.T @ v_a_ba.reshape(-1, 1)
        vels.append(v_b_ba)

    v = np.hstack([v.reshape(-1, 1) for v in vels])
    fig, axs = plt.subplots(3, 1, sharex=True)
    axs: List[plt.Axes]
    labels = ["vx", "vy", "vz"]
    for lv1, ax in enumerate(axs):
        ax.plot(t, v[lv1, :])
        ax.set_ylabel(labels[lv1])
    axs[2].set_xlabel("Time (s)")
    plt.title("Body-frame velocity, m/s")
    plt.savefig(save_path, bbox_inches="tight")


def write_bag(
    se3_traj: List[nv_states.SE3State],
    landmarks: List[np.ndarray],
    bag_path: Path,
    odom_topic="/groundtruth",
    radar_topic="/radar0",
    world_frame: str = "odom",
    robot_frame: str = "base_link",
    imu_topic: str = "/imu",
    lidar_topic: str = "/lidar0",
):
    ds_bspline = nv_bspline.SE3Bspline(se3_traj, True)
    se23_traj = se3_to_se23(se3_traj)
    bag = rosbag.Bag(bag_path, "w")

    for T in se23_traj:
        odom_msg = Se23State2OdometryMsg(T, world_frame, robot_frame)
        bag.write(odom_topic, odom_msg, Time.from_sec(T.stamp))
        cloud_msg = create_pointcloud_message_radar(T, landmarks, robot_frame)
        bag.write(radar_topic, cloud_msg, Time.from_sec(T.stamp))

        cloud_msg = create_pointcloud_message_lidar(T, landmarks, robot_frame)
        bag.write(lidar_topic, cloud_msg, Time.from_sec(T.stamp))

        tf_msg = create_tf_message(T, world_frame, robot_frame)
        bag.write("/tf", tf_msg, Time.from_sec(T.stamp))

        _, acc = ds_bspline.get_acceleration(T.stamp)
        omega, _ = ds_bspline.get_velocity(T.stamp)
        imu_msg = create_imu_message(T, acc, omega, np.array([0, 0, -9.81]))
        bag.write(imu_topic, imu_msg, Time.from_sec(T.stamp))

    bag.close()


def create_imu_message(
    T: nv_states.SE23State,
    acc: np.ndarray,
    ang_vel: np.ndarray,
    grav: np.ndarray,
):
    msg = Imu()
    C_ab = T.attitude
    f = C_ab.T @ (acc.reshape(-1, 1) - grav.reshape(-1, 1))
    msg.linear_acceleration.x = float(f[0].squeeze())
    msg.linear_acceleration.y = float(f[1].squeeze())
    msg.linear_acceleration.z = float(f[2].squeeze())
    msg.angular_velocity.x = float(ang_vel[0].squeeze())
    msg.angular_velocity.y = float(ang_vel[1].squeeze())
    msg.angular_velocity.z = float(ang_vel[2].squeeze())
    msg.header.stamp = Time.from_sec(T.stamp)
    return msg


def create_pointcloud_message_radar(
    T: nv_states.SE23State, landmarks: List[np.ndarray], frame_id: str
):
    msg = PointCloud2()
    msg.header.stamp = Time.from_sec(T.stamp)
    msg.header.frame_id = frame_id

    msg.fields = [
        PointField("x", 0, PointField.FLOAT32, 1),
        PointField("y", 4, PointField.FLOAT32, 1),
        PointField("z", 8, PointField.FLOAT32, 1),
        PointField("velocity", 12, PointField.FLOAT32, 1),
    ]
    msg.point_step = 16
    msg.height = 1
    msg.width = len(landmarks)
    msg.row_step = msg.point_step * msg.width
    msg.is_dense = True

    data = []
    for i in range(len(landmarks)):
        r = relative_position(T, landmarks[i])
        doppler_vel = doppler_velocity(T, landmarks[i])
        rx = r[0].squeeze()
        ry = r[1].squeeze()
        rz = r[2].squeeze()
        dopp = doppler_vel.squeeze()
        data.append(
            struct.pack(
                "ffff",
                rx,
                ry,
                rz,
                dopp,
            )
        )
    msg.data = b"".join(data)
    return msg


def create_pointcloud_message_lidar(
    T: nv_states.SE23State, landmarks: List[np.ndarray], frame_id: str
):
    msg = PointCloud2()
    msg.header.stamp = Time.from_sec(T.stamp)
    msg.header.frame_id = frame_id

    msg.fields = [
        PointField("x", 0, PointField.FLOAT32, 1),
        PointField("y", 4, PointField.FLOAT32, 1),
        PointField("z", 8, PointField.FLOAT32, 1),
    ]
    msg.point_step = 12
    msg.height = 1
    msg.width = len(landmarks)
    msg.row_step = msg.point_step * msg.width
    msg.is_dense = True

    data = []
    for i in range(len(landmarks)):
        r = relative_position(T, landmarks[i])
        rx = r[0].squeeze()
        ry = r[1].squeeze()
        rz = r[2].squeeze()
        data.append(
            struct.pack(
                "fff",
                rx,
                ry,
                rz,
            )
        )
    msg.data = b"".join(data)
    return msg


def Se23State2OdometryMsg(T: nv_states.SE23State, world_frame: str, robot_frame: str):
    odom_msg = Odometry()
    r = T.position
    v_b_ba = T.attitude.T @ T.velocity  # v_b_ba = C_ab.T @ v_a_ba
    odom_msg.header.stamp = Time.from_sec(T.stamp)
    # odometry message is T_{frame_id, child_frame_id}.
    odom_msg.header.frame_id = world_frame
    odom_msg.child_frame_id = robot_frame
    odom_msg.pose.pose.position.x = r[0]  # r_a_ba
    odom_msg.pose.pose.position.y = r[1]
    odom_msg.pose.pose.position.z = r[2]
    q = Rotation.from_matrix(T.attitude).as_quat()  # q_ab
    odom_msg.pose.pose.orientation.x = q[0]  # r_a_ba
    odom_msg.pose.pose.orientation.y = q[1]
    odom_msg.pose.pose.orientation.z = q[2]
    odom_msg.pose.pose.orientation.w = q[3]

    odom_msg.twist.twist.linear.x = v_b_ba[0]
    odom_msg.twist.twist.linear.y = v_b_ba[1]
    odom_msg.twist.twist.linear.z = v_b_ba[2]
    return odom_msg


def create_tf_message(T: nv_states.SE23State, world_frame: str, robot_frame: str):
    tf_stamped = TransformStamped()
    tf_stamped.header.stamp = Time.from_sec(T.stamp)
    tf_stamped.header.frame_id = world_frame
    tf_stamped.child_frame_id = robot_frame

    tf_stamped.transform.translation.x = T.position[0]
    tf_stamped.transform.translation.y = T.position[1]
    tf_stamped.transform.translation.z = T.position[2]

    q = Rotation.from_matrix(T.attitude).as_quat()
    tf_stamped.transform.rotation.x = q[0]  # r_a_ba
    tf_stamped.transform.rotation.y = q[1]
    tf_stamped.transform.rotation.z = q[2]
    tf_stamped.transform.rotation.w = q[3]

    tf_msg = TFMessage()
    tf_msg.transforms = [tf_stamped]
    return tf_msg


def landmarks(n_landmarks=40, debug=False):
    lndmrk_random = np.random.rand(3, n_landmarks)
    lndmrk_random = 2 * lndmrk_random - 1
    landmarks_list = [lndmrk_random[:, lv1] for lv1 in range(lndmrk_random.shape[1])]
    if debug:
        landmarks_list = [np.array([-2, 0, 0])]
    return landmarks_list


def relative_position(T: nv_states.SE23State, lndmrk: np.ndarray):
    C_ab = T.attitude
    r_a_ba = T.position

    r_a_la = lndmrk
    r_b_pb = C_ab.T @ (r_a_la.reshape(-1, 1) - r_a_ba.reshape(-1, 1))

    return r_b_pb


def doppler_velocity(T: nv_states.SE23State, lndmrk: np.ndarray):
    C_ab = T.attitude
    v_a_ba = T.velocity
    v_b_ba = C_ab @ v_a_ba.reshape(-1, 1)
    v_b_ba = v_b_ba.reshape(-1, 1)

    r_b_pb = relative_position(T, lndmrk)
    d = r_b_pb / np.linalg.norm(r_b_pb)
    d = d.reshape(-1, 1)
    r_b_pb = r_b_pb.reshape(-1, 1)

    return -d.T @ v_b_ba


def se3_to_se23(se3_traj: List[nv_states.SE3State]) -> List[nv_states.SE23State]:
    ds_bspline = nv_bspline.SE3Bspline(se3_traj, True)
    dt = se3_traj[1].stamp - se3_traj[0].stamp

    t = np.arange(ds_bspline.start_time, ds_bspline.end_time, dt)
    se23_traj = []
    for lv1 in range(t.shape[0] - 5):
        T = ds_bspline.get_pose(t[lv1])
        _, vel_a_ba = ds_bspline.get_velocity(t[lv1])
        T_se23 = pymlg.SE23.from_components(T.attitude, vel_a_ba, T.position)
        se23_traj.append(nv_states.SE23State(T_se23, t[lv1]))

    return se23_traj


if __name__ == "__main__":
    main()
