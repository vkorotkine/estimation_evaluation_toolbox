from abc import ABC, abstractmethod
from typing import List, Dict, Any
import navlie.lib.states as nv_states
from navlie.lib.imu import IMU
from estimation_evaluation_toolbox.io.load_bag import load_data_from_bag
from pathlib import Path
import numpy as np
import rosbag

from enum import Enum
from dataclasses import dataclass


class SensorType(Enum):
    RADAR = "radar"
    LIDAR = "lidar"
    IMU = "imu"


@dataclass
class TopicConfig:
    """Configuration for a single ROS topic / sensor.

    Args:
        name: ROS topic name (e.g. ``"/lidar0"``).
        sensor_type: Type of sensor (:class:`SensorType`).
        calib: Extrinsic calibration as a 4×4 SE(3) matrix (``T_rb``: from
            the robot body frame to this sensor).  Defaults to identity.
    """

    name: str
    sensor_type: SensorType
    calib: np.ndarray = None

    def __post_init__(self):
        if self.calib is None:
            self.calib = np.eye(4)


class Dataset(ABC):

    @abstractmethod
    def dataset_id(self) -> str:
        pass

    @abstractmethod
    def bag_path(self) -> str:
        pass

    @abstractmethod
    def gt_states(self) -> List[nv_states.SE23State]:
        pass

    @abstractmethod
    def timestamps(self) -> Dict[str, List[float]]:
        pass

    @abstractmethod
    def pipeline_specific_data(self) -> Dict[str, Any]:
        pass


class BagDataset:
    """A dataset backed by a ROS bag file.

    Extend this class to add custom ground-truth loaders or dataset-specific
    helpers.  The :meth:`gt_states` method lazily loads the ground-truth
    trajectory on first access.

    Args:
        dataset_id: Short unique identifier string (e.g. ``"run_01"``).
        bag_path: Path to the ROS bag file.
        gt_topic: ROS topic name for the ground-truth trajectory.  Must
            publish ``nav_msgs/Odometry`` or ``geometry_msgs/PoseStamped``.
        pipeline_specific_data: Arbitrary dict of extra data forwarded to the
            :class:`~estimation_evaluation_toolbox.orchestration.Orchestrator`.
        topic_configs: Per-sensor topic configurations (calibration, type).
    """

    def __init__(
        self,
        dataset_id: str,
        bag_path: str,
        gt_topic: str,
        pipeline_specific_data: Dict[str, Any],
        topic_configs: List[TopicConfig],
    ):
        self.dataset_id_ = dataset_id
        self.bag_path_ = bag_path
        self.gt_topic = gt_topic
        self._gt_states = None
        self.pipeline_specific_data_ = pipeline_specific_data
        self.topic_configs_: List[TopicConfig] = topic_configs

    def topics_by_type(self, sensor_type: SensorType) -> List[TopicConfig]:
        return [t for t in self.topic_configs_ if t.sensor_type == sensor_type]

    def dataset_id(self) -> str:
        return self.dataset_id_

    def gt_states(self) -> List[nv_states.SE23State]:
        if self._gt_states is None:
            state_dicts = []
            bag_data = load_data_from_bag(self.bag_path())
            if "nav_msgs/Odometry" in bag_data.keys():
                state_dicts.append(bag_data["nav_msgs/Odometry"])
            if "geometry_msgs/PoseStamped" in bag_data.keys():
                state_dicts.append(bag_data["geometry_msgs/PoseStamped"])

            for state_dict in state_dicts:
                if self.gt_topic in list(state_dict.keys()):
                    self._gt_states = state_dict[self.gt_topic]
                    break

        return self._gt_states

    def timestamps(self):
        bag = rosbag.Bag(self.bag_path())
        all_timestamps = {}

        for topic, msg, t in bag.read_messages():
            if topic not in all_timestamps:
                all_timestamps[topic] = []
            all_timestamps[topic].append(t.to_sec())

        bag.close()
        return all_timestamps

    def bag_path(self) -> str:
        return self.bag_path_

    def pipeline_specific_data(self) -> Dict[str, Any]:
        return self.pipeline_specific_data_


