"""
slam_node.py — Module B1, SLAM Core
======================================
Owner:   Krishnam

Purpose:
  ROS 2 wrapper around ORB-SLAM3. Subscribes to the camera feed
  from the sensor layer, feeds frames into ORB-SLAM3, and publishes
  the resulting pose estimates and 3D map points downstream.

  Also handles pose publishing (pose_publisher.py) and map point
  management (map_manager.py) inline for the critical path —
  these will be split into separate files after integration is confirmed.

Subscribes to:
  /camera/image_raw   (sensor_msgs/Image)
  /camera/camera_info (sensor_msgs/CameraInfo)

Publishes:
  /slam/camera_pose    (geometry_msgs/PoseStamped)
  /slam/map_points     (sensor_msgs/PointCloud2)
  /slam/tracking_state (std_msgs/String)
  /slam/keyframe_count (std_msgs/Int32)

Usage:
  ros2 run slam_core slam_node
  ros2 run slam_core slam_node --ros-args -p vocab_path:=/path/to/ORBvoc.txt

Requirements:
  - ORB-SLAM3 built and installed (see docs/SLAM_CORE.md)
  - config/camera_calibration.yaml present
  - config/slam_config.yaml present

Notes:
  - ORB-SLAM3 Python bindings are not official — this node uses
    subprocess + shared memory OR the orbslam3_ros2 community wrapper
  - If orbslam3_ros2 is installed, this node acts as a config and
    topic remapping layer on top of it
  - See docs/SLAM_CORE.md for ORB-SLAM3 build instructions
"""

import os
import sys
import time
import struct
import subprocess

import numpy as np
import yaml
import rclpy
from rclpy.node import Node
from rcl_interfaces.msg import ParameterDescriptor

from sensor_msgs.msg import Image, CameraInfo, PointCloud2, PointField
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import String, Int32
from cv_bridge import CvBridge


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEFAULT_VOCAB_PATH      = "config/ORBvoc.txt"
DEFAULT_SLAM_CONFIG     = "config/slam_config.yaml"
DEFAULT_CALIBRATION     = "config/camera_calibration.yaml"
DEFAULT_FRAME_ID        = "map"
DEFAULT_USE_MOCK        = False
DEFAULT_PUBLISH_RATE    = 30      # Hz — max publish rate for pose + map


class SlamNode(Node):
    """
    ROS 2 node wrapping ORB-SLAM3 monocular mode.

    Architecture:
      This node uses the orbslam3_ros2 community package when available.
      It subscribes to camera topics, passes frames to ORB-SLAM3 via
      the wrapper, and republishes results on the frozen topic contract.

      If ORB-SLAM3 is not yet built, set use_mock:=true to fall back
      to slam_mock.py behaviour for pipeline testing.

    ORB-SLAM3 integration approach:
      ORB-SLAM3 does not have official Python bindings. This node
      interfaces with it via one of two methods depending on setup:

      Method A (recommended) — orbslam3_ros2 wrapper:
        The community package orbslam3_ros2 exposes ORB-SLAM3 as a
        ROS 2 component. This node remaps its output topics to match
        the frozen contract and adds any missing publishers.

      Method B (fallback) — direct C++ subprocess:
        A minimal C++ executable runs ORB-SLAM3 and writes pose +
        map points to a shared memory buffer this node reads from.
        This is more complex and only used if Method A fails.
    """

    def __init__(self):
        super().__init__("slam_node")

        # ----------------------------------------------------------------
        # Declare parameters
        # ----------------------------------------------------------------
        self.declare_parameter(
            "vocab_path", DEFAULT_VOCAB_PATH,
            ParameterDescriptor(description="Path to ORB-SLAM3 vocabulary file (ORBvoc.txt)"))
        self.declare_parameter(
            "slam_config", DEFAULT_SLAM_CONFIG,
            ParameterDescriptor(description="Path to ORB-SLAM3 YAML config file"))
        self.declare_parameter(
            "calibration_file", DEFAULT_CALIBRATION,
            ParameterDescriptor(description="Path to camera_calibration.yaml"))
        self.declare_parameter(
            "frame_id", DEFAULT_FRAME_ID,
            ParameterDescriptor(description="TF frame ID for published messages"))
        self.declare_parameter(
            "use_mock", DEFAULT_USE_MOCK,
            ParameterDescriptor(description="Fall back to mock output if ORB-SLAM3 not available"))
        self.declare_parameter(
            "publish_rate", DEFAULT_PUBLISH_RATE,
            ParameterDescriptor(description="Max rate to publish pose and map points in Hz"))

        # ----------------------------------------------------------------
        # Read parameters
        # ----------------------------------------------------------------
        self.vocab_path   = self.get_parameter("vocab_path").value
        self.slam_config  = self.get_parameter("slam_config").value
        self.calib_path   = self.get_parameter("calibration_file").value
        self.frame_id     = self.get_parameter("frame_id").value
        self.use_mock     = self.get_parameter("use_mock").value
        self.publish_rate = self.get_parameter("publish_rate").value

        # ----------------------------------------------------------------
        # Internal state
        # ----------------------------------------------------------------
        self.bridge           = CvBridge()
        self._camera_info     = None
        self._tracking_state  = "INITIALIZING"
        self._keyframe_count  = 0
        self._map_points      = []
        self._last_pose       = None
        self._frame_count     = 0
        self._start_time      = time.monotonic()
        self._orb_process     = None

        # ----------------------------------------------------------------
        # Publishers
        # ----------------------------------------------------------------
        self.pose_pub   = self.create_publisher(PoseStamped, "/slam/camera_pose",    10)
        self.cloud_pub  = self.create_publisher(PointCloud2, "/slam/map_points",     10)
        self.state_pub  = self.create_publisher(String,      "/slam/tracking_state", 10)
        self.kf_pub     = self.create_publisher(Int32,       "/slam/keyframe_count", 10)

        # ----------------------------------------------------------------
        # Subscribers
        # ----------------------------------------------------------------
        self.image_sub = self.create_subscription(
            Image, "/camera/image_raw", self._on_image, 10)
        self.info_sub  = self.create_subscription(
            CameraInfo, "/camera/camera_info", self._on_camera_info, 10)

        # ----------------------------------------------------------------
        # Validate required files
        # ----------------------------------------------------------------
        if not self.use_mock:
            self._validate_required_files()
            self._generate_slam_config()
            self._log_startup_instructions()
        else:
            self.get_logger().warn(
                "use_mock:=true — slam_node running in mock mode.\n"
                "Publishing fake pose and map points for pipeline testing.\n"
                "Switch to use_mock:=false once ORB-SLAM3 is built."
            )
            self._start_mock_behaviour()

        self.get_logger().info("slam_node ready.")

    # ====================================================================
    # Validation
    # ====================================================================

    def _validate_required_files(self):
        """
        Checks all required files exist before attempting to run ORB-SLAM3.
        Exits with a clear, actionable error message for each missing file.
        """
        errors = []

        if not os.path.isfile(self.vocab_path):
            errors.append(
                f"ORB vocabulary file not found: '{self.vocab_path}'\n"
                "  Download it from the ORB-SLAM3 repository:\n"
                "    wget https://github.com/UZ-SLAMLab/ORB_SLAM3/raw/master/"
                "Vocabulary/ORBvoc.txt.tar.gz\n"
                "    tar -xvzf ORBvoc.txt.tar.gz -C config/"
            )

        if not os.path.isfile(self.calib_path):
            errors.append(
                f"Camera calibration file not found: '{self.calib_path}'\n"
                "  Run calibration first:\n"
                "    ros2 run sensor_layer calibration_runner"
            )

        if errors:
            for e in errors:
                self.get_logger().error(e)
            sys.exit(1)

    # ====================================================================
    # ORB-SLAM3 config generation
    # ====================================================================

    def _generate_slam_config(self):
        """
        Generates config/slam_config.yaml from camera_calibration.yaml.
        ORB-SLAM3 requires its own specific YAML format for camera params.
        This function translates the ROS 2 calibration format into it.
        """
        if not os.path.isfile(self.calib_path):
            return

        with open(self.calib_path, "r") as f:
            calib = yaml.safe_load(f)

        k    = calib["camera_matrix"]["data"]
        d    = calib["distortion_coefficients"]["data"]

        # ORB-SLAM3 monocular config format
        config = {
            "%YAML:1.0": None,

            # Camera parameters
            "Camera.type": "PinHole",
            "Camera.fx": round(float(k[0]), 4),
            "Camera.fy": round(float(k[4]), 4),
            "Camera.cx": round(float(k[2]), 4),
            "Camera.cy": round(float(k[5]), 4),

            # Distortion coefficients
            "Camera.k1": round(float(d[0]), 6),
            "Camera.k2": round(float(d[1]), 6),
            "Camera.p1": round(float(d[2]), 6),
            "Camera.p2": round(float(d[3]), 6),

            # Camera resolution — locked to 640x480
            "Camera.width":  640,
            "Camera.height": 480,

            # Frame rate
            "Camera.fps": 30,

            # RGB ordering — OpenCV uses BGR, ORB-SLAM3 needs to know
            "Camera.RGB": 1,

            # ORB feature parameters
            "ORBextractor.nFeatures":    1000,
            "ORBextractor.scaleFactor":  1.2,
            "ORBextractor.nLevels":      8,
            "ORBextractor.iniThFAST":    20,
            "ORBextractor.minThFAST":    7,

            # Viewer (set to 0 to disable Pangolin window)
            "Viewer.KeyFrameSize":       0.05,
            "Viewer.KeyFrameLineWidth":  1.0,
            "Viewer.GraphLineWidth":     0.9,
            "Viewer.PointSize":          2.0,
            "Viewer.CameraSize":         0.08,
            "Viewer.CameraLineWidth":    3.0,
            "Viewer.ViewpointX":         0.0,
            "Viewer.ViewpointY":        -0.7,
            "Viewer.ViewpointZ":        -1.8,
            "Viewer.ViewpointF":        500.0,
        }

        os.makedirs(os.path.dirname(self.slam_config)
                    if os.path.dirname(self.slam_config) else ".", exist_ok=True)

        with open(self.slam_config, "w") as f:
            # ORB-SLAM3 requires specific YAML header
            f.write("%YAML:1.0\n---\n")
            for key, value in config.items():
                if key == "%YAML:1.0":
                    continue
                if isinstance(value, str):
                    f.write(f"{key}: \"{value}\"\n")
                elif value is not None:
                    f.write(f"{key}: {value}\n")

        self.get_logger().info(f"ORB-SLAM3 config generated: {self.slam_config}")

    # ====================================================================
    # Startup instructions
    # ====================================================================

    def _log_startup_instructions(self):
        """
        Logs clear instructions for Krishnam on how to integrate
        ORB-SLAM3 with this node once the build is complete.
        """
        self.get_logger().info(
            f"\n========== SLAM NODE ==========\n"
            f"  Vocab    : {self.vocab_path}\n"
            f"  Config   : {self.slam_config}\n"
            f"  Calib    : {self.calib_path}\n"
            f"================================\n\n"
            f"ORB-SLAM3 Integration Options:\n\n"
            f"Option A — orbslam3_ros2 (recommended):\n"
            f"  sudo apt install ros-humble-orbslam3  (if available)\n"
            f"  OR build from: github.com/zang09/ORB-SLAM3-ROS2\n"
            f"  Then this node remaps its topics to match contract.\n\n"
            f"Option B — Docker container:\n"
            f"  docker pull jahaniam/orbslam3:ubuntu20\n"
            f"  Mount this workspace and run ORB-SLAM3 inside it.\n\n"
            f"Once ORB-SLAM3 publishes pose data, this node\n"
            f"will forward it on the frozen topic contract.\n\n"
            f"For now run with: --ros-args -p use_mock:=true\n"
            f"to test the full pipeline without ORB-SLAM3.\n"
        )

    # ====================================================================
    # Camera info callback
    # ====================================================================

    def _on_camera_info(self, msg: CameraInfo):
        """Stores camera info on first receipt — used for ORB-SLAM3 init."""
        if self._camera_info is None:
            self._camera_info = msg
            self.get_logger().info(
                f"Camera info received: {msg.width}x{msg.height}"
            )

    # ====================================================================
    # Image callback — main SLAM entry point
    # ====================================================================

    def _on_image(self, msg: Image):
        """
        Called for every incoming camera frame.

        In real mode:
          Converts frame to OpenCV, passes to ORB-SLAM3 via wrapper,
          reads back pose and map points, publishes on all topics.

        In mock mode:
          Generates synthetic pose and map points for pipeline testing.
        """
        self._frame_count += 1

        if self.use_mock:
            self._publish_mock_output(msg.header.stamp)
            return

        # ---- Real ORB-SLAM3 integration ----
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as e:
            self.get_logger().warn(f"Image conversion failed: {e}")
            return

        # Pass frame to ORB-SLAM3
        # NOTE for Krishnam:
        # Replace this block with actual ORB-SLAM3 call once built.
        # The call will look like one of these depending on wrapper used:
        #
        # Option A (orbslam3_ros2):
        #   This node only needs to remap topics — ORB-SLAM3 runs
        #   as a separate component, no direct call needed here.
        #
        # Option B (Python bindings via pybind11):
        #   pose_matrix = self.slam_system.TrackMonocular(frame, timestamp)
        #   if pose_matrix is not None:
        #       self._process_pose(pose_matrix, msg.header.stamp)
        #       self._process_map_points(msg.header.stamp)

        self._update_tracking_state()
        self._publish_tracking_state(msg.header.stamp)
        self._publish_keyframe_count(msg.header.stamp)

        # Log FPS every 5 seconds
        if self._frame_count % (self.publish_rate * 5) == 0:
            elapsed = time.monotonic() - self._start_time
            fps = self._frame_count / elapsed if elapsed > 0 else 0
            self.get_logger().info(
                f"SLAM running — {fps:.1f} FPS | "
                f"State: {self._tracking_state} | "
                f"Keyframes: {self._keyframe_count} | "
                f"Map points: {len(self._map_points)}"
            )

    # ====================================================================
    # Pose processing
    # ====================================================================

    def _process_pose(self, pose_matrix: np.ndarray, stamp):
        """
        Converts a 4x4 pose matrix from ORB-SLAM3 into a
        PoseStamped message and publishes it.

        ORB-SLAM3 returns camera-to-world transform as 4x4 float matrix:
          [R | t]
          [0 | 1]
        where R is 3x3 rotation, t is 3x1 translation.

        Args:
            pose_matrix : 4x4 numpy array from ORB-SLAM3
            stamp       : ROS 2 timestamp
        """
        if pose_matrix is None:
            return

        # Extract rotation and translation
        R = pose_matrix[:3, :3]
        t = pose_matrix[:3,  3]

        # Convert rotation matrix to quaternion
        qw, qx, qy, qz = self._rotation_matrix_to_quaternion(R)

        msg                      = PoseStamped()
        msg.header.stamp         = stamp
        msg.header.frame_id      = self.frame_id
        msg.pose.position.x      = float(t[0])
        msg.pose.position.y      = float(t[1])
        msg.pose.position.z      = float(t[2])
        msg.pose.orientation.w   = float(qw)
        msg.pose.orientation.x   = float(qx)
        msg.pose.orientation.y   = float(qy)
        msg.pose.orientation.z   = float(qz)

        self._last_pose = msg
        self.pose_pub.publish(msg)

    def _rotation_matrix_to_quaternion(self, R: np.ndarray):
        """
        Converts a 3x3 rotation matrix to a quaternion (w, x, y, z).
        Uses Shepperd's method for numerical stability.

        Args:
            R : 3x3 numpy rotation matrix

        Returns:
            (w, x, y, z) quaternion tuple
        """
        trace = R[0, 0] + R[1, 1] + R[2, 2]

        if trace > 0:
            s   = 0.5 / np.sqrt(trace + 1.0)
            w   = 0.25 / s
            x   = (R[2, 1] - R[1, 2]) * s
            y   = (R[0, 2] - R[2, 0]) * s
            z   = (R[1, 0] - R[0, 1]) * s
        elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
            s   = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
            w   = (R[2, 1] - R[1, 2]) / s
            x   = 0.25 * s
            y   = (R[0, 1] + R[1, 0]) / s
            z   = (R[0, 2] + R[2, 0]) / s
        elif R[1, 1] > R[2, 2]:
            s   = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
            w   = (R[0, 2] - R[2, 0]) / s
            x   = (R[0, 1] + R[1, 0]) / s
            y   = 0.25 * s
            z   = (R[1, 2] + R[2, 1]) / s
        else:
            s   = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
            w   = (R[1, 0] - R[0, 1]) / s
            x   = (R[0, 2] + R[2, 0]) / s
            y   = (R[1, 2] + R[2, 1]) / s
            z   = 0.25 * s

        return w, x, y, z

    # ====================================================================
    # Map point processing
    # ====================================================================

    def _process_map_points(self, points: list, stamp):
        """
        Converts a list of 3D map points from ORB-SLAM3 into a
        PointCloud2 message and publishes it.

        Args:
            points : list of (x, y, z) tuples from ORB-SLAM3
            stamp  : ROS 2 timestamp
        """
        if not points:
            return

        msg              = PointCloud2()
        msg.header.stamp = stamp
        msg.header.frame_id = self.frame_id

        msg.fields = [
            PointField(name="x", offset=0,  datatype=PointField.FLOAT32, count=1),
            PointField(name="y", offset=4,  datatype=PointField.FLOAT32, count=1),
            PointField(name="z", offset=8,  datatype=PointField.FLOAT32, count=1),
        ]
        msg.point_step   = 12
        msg.height       = 1
        msg.width        = len(points)
        msg.row_step     = msg.point_step * msg.width
        msg.is_dense     = True
        msg.is_bigendian = False

        buffer = []
        for p in points:
            buffer.append(struct.pack("fff", float(p[0]), float(p[1]), float(p[2])))
        msg.data = b"".join(buffer)

        self.cloud_pub.publish(msg)

    # ====================================================================
    # Tracking state
    # ====================================================================

    def _update_tracking_state(self):
        """
        Updates tracking state.
        NOTE for Krishnam: replace this with actual ORB-SLAM3 state
        query once integrated. ORB-SLAM3 exposes:
          System::eTrackingState:
            NO_IMAGES_YET    = 0
            NOT_INITIALIZED  = 1
            OK               = 2
            RECENTLY_LOST    = 3
            LOST             = 4
        Map these to the string values in the frozen contract.
        """
        # Placeholder — transitions to OK after 3 seconds
        elapsed = time.monotonic() - self._start_time
        if elapsed < 3.0:
            self._tracking_state = "INITIALIZING"
        else:
            self._tracking_state = "OK"

    def _publish_tracking_state(self, stamp):
        msg      = String()
        msg.data = self._tracking_state
        self.state_pub.publish(msg)

    def _publish_keyframe_count(self, stamp):
        msg      = Int32()
        msg.data = self._keyframe_count
        self.kf_pub.publish(msg)

    # ====================================================================
    # Mock behaviour (use_mock:=true)
    # ====================================================================

    def _start_mock_behaviour(self):
        """
        When use_mock:=true, publishes synthetic pose and map points
        at a fixed rate so the pipeline can be tested end to end
        without ORB-SLAM3 being built.
        """
        import math
        self._mock_angle = 0.0
        self._mock_map   = []
        self._mock_start = time.monotonic()
        period = 1.0 / float(self.publish_rate)
        self.mock_timer  = self.create_timer(period, self._publish_mock_from_timer)

    def _publish_mock_from_timer(self):
        self._publish_mock_output(self.get_clock().now().to_msg())

    def _publish_mock_output(self, stamp):
        """Generates and publishes synthetic SLAM output."""
        import math, random

        elapsed          = time.monotonic() - self._start_time
        self._mock_angle = getattr(self, "_mock_angle", 0.0) + 0.2 / self.publish_rate
        angle            = self._mock_angle

        # Circular pose
        R_flat = [
            math.cos(angle), -math.sin(angle), 0.0,
            math.sin(angle),  math.cos(angle), 0.0,
            0.0,              0.0,              1.0,
        ]
        R  = np.array(R_flat).reshape(3, 3)
        t  = np.array([1.5 * math.cos(angle),
                        1.5 * math.sin(angle),
                        1.0])
        T  = np.eye(4)
        T[:3, :3] = R
        T[:3,  3] = t

        self._process_pose(T, stamp)

        # Grow mock map
        if not hasattr(self, "_mock_map"):
            self._mock_map = []
        if len(self._mock_map) < 5000:
            for _ in range(20):
                self._mock_map.append((
                    t[0] + random.gauss(0, 0.8),
                    t[1] + random.gauss(0, 0.8),
                    random.uniform(0.1, 2.2),
                ))
        self._process_map_points(self._mock_map, stamp)

        # State
        self._tracking_state = "INITIALIZING" if elapsed < 3.0 else "OK"
        self._publish_tracking_state(stamp)
        self._publish_keyframe_count(stamp)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(args=None):
    rclpy.init(args=args)
    node = SlamNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Shutdown requested — stopping slam_node.")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()