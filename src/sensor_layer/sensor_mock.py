"""
sensor_mock.py — Module A1, Sensor Layer
=========================================
Purpose:
  Standalone mock publisher for the sensor layer.
  Replays a pre-recorded .db3 bag file OR generates synthetic
  test frames when no bag file is available.
  Allows the entire team (Krishnam, Ryan, Karthik, Yash) to
  develop and test their modules from Day 1 without needing
  the physical C920 camera.

Subscribes to: nothing
Publishes to:
  /camera/image_raw   (sensor_msgs/Image)
  /camera/camera_info (sensor_msgs/CameraInfo)

Modes:
  bag      : replays bags/test_room_run1.db3 (default if file exists)
  synthetic: generates fake frames with moving pattern (fallback)

Usage:
  ros2 run sensor_layer sensor_mock
  ros2 run sensor_layer sensor_mock --ros-args -p mode:=synthetic
  ros2 run sensor_layer sensor_mock --ros-args -p bag_path:=bags/my_bag.db3
"""

import os
import sys
import time
import subprocess

import cv2
import numpy as np
import yaml
import rclpy
from rclpy.node import Node
from rcl_interfaces.msg import ParameterDescriptor
from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEFAULT_MODE          = "bag"           # "bag" or "synthetic"
DEFAULT_BAG_PATH      = "bags/test_room_run1.db3"
DEFAULT_CALIBRATION   = "config/camera_calibration.yaml"
DEFAULT_WIDTH         = 640
DEFAULT_HEIGHT        = 480
DEFAULT_FPS           = 30
DEFAULT_FRAME_ID      = "camera"


class SensorMock(Node):
    """
    Mock sensor node for the Visual SLAM pipeline.

    Provides the same /camera/image_raw and /camera/camera_info topics
    as sensor_node.py so all downstream modules can develop independently
    without the physical C920 camera.

    Two modes:
      bag       — replays a real recorded session for realistic data
      synthetic — generates moving checkerboard/noise frames as fallback
    """

    def __init__(self):
        super().__init__("sensor_mock")

        # ----------------------------------------------------------------
        # Declare parameters
        # ----------------------------------------------------------------
        self.declare_parameter(
            "mode", DEFAULT_MODE,
            ParameterDescriptor(description="'bag' to replay recording, 'synthetic' for generated frames"))
        self.declare_parameter(
            "bag_path", DEFAULT_BAG_PATH,
            ParameterDescriptor(description="Path to .db3 bag file for bag mode"))
        self.declare_parameter(
            "calibration_file", DEFAULT_CALIBRATION,
            ParameterDescriptor(description="Path to camera_calibration.yaml"))
        self.declare_parameter(
            "image_width", DEFAULT_WIDTH,
            ParameterDescriptor(description="Frame width in pixels"))
        self.declare_parameter(
            "image_height", DEFAULT_HEIGHT,
            ParameterDescriptor(description="Frame height in pixels"))
        self.declare_parameter(
            "fps", DEFAULT_FPS,
            ParameterDescriptor(description="Publish rate in frames per second"))
        self.declare_parameter(
            "frame_id", DEFAULT_FRAME_ID,
            ParameterDescriptor(description="TF frame ID stamped on every message"))

        # ----------------------------------------------------------------
        # Read parameters
        # ----------------------------------------------------------------
        self.mode         = self.get_parameter("mode").value
        self.bag_path     = self.get_parameter("bag_path").value
        self.calib_path   = self.get_parameter("calibration_file").value
        self.width        = self.get_parameter("image_width").value
        self.height       = self.get_parameter("image_height").value
        self.fps          = self.get_parameter("fps").value
        self.frame_id     = self.get_parameter("frame_id").value

        # ----------------------------------------------------------------
        # Publishers
        # ----------------------------------------------------------------
        self.image_pub = self.create_publisher(Image,      "/camera/image_raw",   10)
        self.info_pub  = self.create_publisher(CameraInfo, "/camera/camera_info", 10)

        # ----------------------------------------------------------------
        # Utilities
        # ----------------------------------------------------------------
        self.bridge        = CvBridge()
        self.camera_info   = None
        self.mock_process  = None
        self._frame_count  = 0
        self._start_time   = time.monotonic()

        # ----------------------------------------------------------------
        # Load calibration — use defaults if file missing (mock tolerance)
        # ----------------------------------------------------------------
        self._load_calibration_or_default()

        # ----------------------------------------------------------------
        # Start correct mode
        # ----------------------------------------------------------------
        if self.mode == "bag":
            self._start_bag_mode()
        elif self.mode == "synthetic":
            self._start_synthetic_mode()
        else:
            self.get_logger().error(
                f"Unknown mode '{self.mode}'. Use 'bag' or 'synthetic'."
            )
            sys.exit(1)

        self.get_logger().info(
            f"sensor_mock ready — mode: {self.mode} | "
            f"{self.width}x{self.height} @ {self.fps} FPS"
        )

    # ====================================================================
    # Calibration — tolerant version for mock use
    # ====================================================================

    def _load_calibration_or_default(self):
        """
        Attempts to load camera_calibration.yaml.
        If the file doesn't exist yet (calibration not run),
        falls back to reasonable default values for a C920 at 640x480.
        Logs a clear warning so teammates know it's using defaults.
        """
        if os.path.isfile(self.calib_path):
            with open(self.calib_path, "r") as f:
                data = yaml.safe_load(f)
            try:
                msg              = CameraInfo()
                msg.width        = int(data["image_width"])
                msg.height       = int(data["image_height"])
                msg.distortion_model = data.get("distortion_model", "plumb_bob")
                msg.k            = list(data["camera_matrix"]["data"])
                msg.d            = list(data["distortion_coefficients"]["data"])
                msg.r            = [1.0, 0.0, 0.0,
                                     0.0, 1.0, 0.0,
                                     0.0, 0.0, 1.0]
                msg.p            = [msg.k[0], msg.k[1], msg.k[2], 0.0,
                                     msg.k[3], msg.k[4], msg.k[5], 0.0,
                                     msg.k[6], msg.k[7], msg.k[8], 0.0]
                self.camera_info = msg
                self.get_logger().info(f"Calibration loaded: {self.calib_path}")
                return
            except KeyError as e:
                self.get_logger().warn(
                    f"Calibration file malformed (missing {e}) — using defaults."
                )

        # ---- Fallback defaults for C920 at 640x480 ----
        # These are approximate values — good enough for mock development
        # Replace with real values once calibration_runner.py has been run
        self.get_logger().warn(
            f"Calibration file not found at '{self.calib_path}'. "
            "Using approximate C920 defaults. "
            "Run calibration_runner.py for accurate values."
        )
        msg              = CameraInfo()
        msg.width        = self.width
        msg.height       = self.height
        msg.distortion_model = "plumb_bob"
        # Approximate C920 intrinsics at 640x480
        fx, fy           = 605.0, 605.0
        cx, cy           = 320.0, 240.0
        msg.k            = [fx,  0.0, cx,
                             0.0,  fy, cy,
                             0.0, 0.0, 1.0]
        msg.d            = [0.0, 0.0, 0.0, 0.0, 0.0]   # zero distortion assumed
        msg.r            = [1.0, 0.0, 0.0,
                             0.0, 1.0, 0.0,
                             0.0, 0.0, 1.0]
        msg.p            = [fx,  0.0, cx, 0.0,
                             0.0,  fy, cy, 0.0,
                             0.0, 0.0, 1.0, 0.0]
        self.camera_info = msg

    # ====================================================================
    # Bag mode
    # ====================================================================

    def _start_bag_mode(self):
        """
        Launches ros2 bag play as a looping subprocess.
        The bag publishes /camera/image_raw and /camera/camera_info directly.
        No timer needed — bag drives its own playback timing.
        """
        if not os.path.isfile(self.bag_path):
            self.get_logger().warn(
                f"Bag file not found at '{self.bag_path}'. "
                "Falling back to synthetic mode automatically."
            )
            self.mode = "synthetic"
            self._start_synthetic_mode()
            return

        self.get_logger().info(f"Bag mode: replaying {self.bag_path} (looping)")
        self.mock_process = subprocess.Popen(
            ["ros2", "bag", "play", self.bag_path, "--loop"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self.get_logger().info(
            "Bag replay running. Topics live:\n"
            "  /camera/image_raw\n"
            "  /camera/camera_info"
        )

    # ====================================================================
    # Synthetic mode
    # ====================================================================

    def _start_synthetic_mode(self):
        """
        Creates a timer that publishes generated frames at target FPS.
        Frames contain a moving checkerboard pattern — provides enough
        visual texture for ORB-SLAM3 to detect features.
        """
        self.get_logger().info(
            "Synthetic mode: generating moving checkerboard frames."
        )
        period = 1.0 / float(self.fps)
        self.timer = self.create_timer(period, self._publish_synthetic_frame)

    def _publish_synthetic_frame(self):
        """
        Generates and publishes one synthetic frame.

        Frame content: moving checkerboard pattern with slight noise.
        The pattern shifts horizontally each frame to simulate camera
        motion — gives ORB-SLAM3 trackable features across frames.
        """
        frame = self._generate_checkerboard_frame(self._frame_count)
        self._frame_count += 1

        now = self.get_clock().now().to_msg()

        # Publish image
        img_msg                  = self.bridge.cv2_to_imgmsg(frame, encoding="bgr8")
        img_msg.header.stamp     = now
        img_msg.header.frame_id  = self.frame_id
        self.image_pub.publish(img_msg)

        # Publish camera info
        self.camera_info.header.stamp    = now
        self.camera_info.header.frame_id = self.frame_id
        self.info_pub.publish(self.camera_info)

        # Log progress every 5 seconds
        elapsed = time.monotonic() - self._start_time
        if self._frame_count % (self.fps * 5) == 0:
            self.get_logger().info(
                f"Synthetic frames published: {self._frame_count} "
                f"| uptime: {elapsed:.0f}s"
            )

    def _generate_checkerboard_frame(self, frame_index: int) -> np.ndarray:
        """
        Generates a BGR frame containing a moving checkerboard pattern.

        Args:
            frame_index: Used to shift the pattern, simulating camera motion.

        Returns:
            numpy array of shape (height, width, 3), dtype uint8
        """
        frame      = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        cell_size  = 40   # pixels per checkerboard square
        shift      = (frame_index * 2) % (cell_size * 2)  # slow horizontal drift

        for row in range(self.height):
            for col in range(self.width):
                shifted_col = (col + shift) // cell_size
                shifted_row = row // cell_size
                if (shifted_col + shifted_row) % 2 == 0:
                    frame[row, col] = [220, 220, 220]   # light square
                else:
                    frame[row, col] = [30, 30, 30]      # dark square

        # Add slight Gaussian noise — makes features more stable for ORB
        noise = np.random.normal(0, 8, frame.shape).astype(np.int16)
        frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        # Overlay frame counter for visual debugging
        cv2.putText(
            frame,
            f"MOCK FRAME {frame_index}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )

        return frame

    # ====================================================================
    # Cleanup
    # ====================================================================

    def destroy_node(self):
        if self.mock_process is not None and self.mock_process.poll() is None:
            self.mock_process.terminate()
            self.get_logger().info("Bag replay process terminated.")
        super().destroy_node()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(args=None):
    rclpy.init(args=args)
    node = SensorMock()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Shutdown requested — stopping sensor_mock.")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()