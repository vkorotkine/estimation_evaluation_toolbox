import rosbag
import numpy as np
from collections import defaultdict
from typing import Dict, Any, List
from navlie.lib import IMU
from navlie.lib.states import SE23State
import navlie.lib.states as nv_states
import pymlg
from scipy.spatial.transform import Rotation


def load_data_from_bag(bag_path: str) -> Dict[str, List[IMU]]:

    all_data = {}

    # for msg_type in msg_types:

    with rosbag.Bag(bag_path, "r") as bag:
        topics_info = bag.get_type_and_topic_info()[1]
        imu_topics = [
            t for t, info in topics_info.items() if info.msg_type == "sensor_msgs/Imu"
        ]

        imu_data = defaultdict(list)

        if imu_topics:
            for topic, msg, t in bag.read_messages(topics=imu_topics):
                imu_data[topic].append(
                    IMU(
                        gyro=np.array(
                            [
                                msg.angular_velocity.x,
                                msg.angular_velocity.y,
                                msg.angular_velocity.z,
                            ]
                        ),
                        accel=np.array(
                            [
                                msg.linear_acceleration.x,
                                msg.linear_acceleration.y,
                                msg.linear_acceleration.z,
                            ]
                        ),
                        stamp=msg.header.stamp.to_sec(),
                    )
                )
            all_data["sensor_msgs/Imu"] = imu_data

        # Load Odometry data
        odom_topics = [
            t for t, info in topics_info.items() if info.msg_type == "nav_msgs/Odometry"
        ]
        if odom_topics:
            odom_data = defaultdict(list)
            for topic, msg, t in bag.read_messages(topics=odom_topics):
                # Extract pose
                pos = msg.pose.pose.position
                vel_linear = msg.twist.twist.linear
                quat = msg.pose.pose.orientation

                # Convert quaternion to rotation matrix (if using pymlg)
                C_ab = Rotation.from_quat(
                    np.array([quat.x, quat.y, quat.z, quat.w])
                ).as_matrix()

                r_a = np.array([pos.x, pos.y, pos.z])
                v_a = C_ab @ np.array(
                    [vel_linear.x, vel_linear.y, vel_linear.z]
                ).reshape(-1, 1)

                T = pymlg.SE23.from_components(C=C_ab, v=v_a, r=r_a)

                odom_data[topic].append(
                    nv_states.SE23State(value=T, stamp=msg.header.stamp.to_sec())
                )
            all_data["nav_msgs/Odometry"] = dict(odom_data)
        else:
            all_data["nav_msgs/Odometry"] = {"None": None}
        # Load Pose Stamped data
        pose_topics = [
            topic
            for topic, info in topics_info.items()
            if info.msg_type == "geometry_msgs/PoseStamped"
        ]
        if pose_topics:
            pose_data = defaultdict(list)
            for topic, msg, timestamp in bag.read_messages(topics=pose_topics):
                # Skip if this is not actually a PoseStamped message
                if not hasattr(msg, "pose"):
                    continue

                # Extract pose
                pos = msg.pose.position
                quat = msg.pose.orientation

                # Convert quaternion to rotation matrix
                C_ab = Rotation.from_quat(
                    np.array([quat.x, quat.y, quat.z, quat.w])
                ).as_matrix()
                r_a = np.array([pos.x, pos.y, pos.z])

                # For PoseStamped, we don't have velocity, so set it to zero
                v_a = np.zeros((3, 1))

                T = pymlg.SE23.from_components(C=C_ab, v=v_a, r=r_a)
                pose_data[topic].append(
                    nv_states.SE23State(value=T, stamp=msg.header.stamp.to_sec())
                )
            all_data["geometry_msgs/PoseStamped"] = dict(pose_data)
        else:
            all_data["geometry_msgs/PoseStamped"] = {"None": None}
    return dict(all_data)
