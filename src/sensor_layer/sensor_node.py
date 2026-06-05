"""
sensor_node.py — Module A1, Sensor Layer
=========================================
Subscribes to: nothing
Publishes to:
  /camera/image_raw   (sensor_msgs/Image)
  /camera/camera_info (sensor_msgs/CameraInfo)

Modes:
  Normal : reads from physical Logitech C920 via OpenCV
  Mock   : replays bags/test_room_run1.db3 via ros2bag play subprocess

Usage:
  ros2 run sensor_layer sensor_node
  ros2 run sensor_layer sensor_node --ros-args -p use_mock:=true
"""

import os
import sys
import time
import subprocess
import yaml

import cv2
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rcl_interfaces.msg import ParameterDescriptor

from sensor_msgs.msg import Image, CameraInfo
from std_msgs.msg import Header
from builtin_interfaces.msg import Time
from cv_bridge import CvBridge


# ---------------------------------------------------------------------------
# Constants — change via ROS 2 params, never hardcode at call sites
# ---------------------------------------------------------------------------
DEFAULT_DEVICE        = "/dev/video0"
DEFAULT_WIDTH         = 640
DEFAULT_HEIGHT        = 480
DEFAULT_FPS           = 30
DEFAULT_CALIBRATION   = "config/camera_calibration.yaml"
DEFAULT_BAG_PATH      = "bags/test_room_run1.db3"
DEFAULT_FRAME_ID      = "camera"
DEFAULT_USE_MOCK      = False


class SensorNode(Node):
    """
    ROS 2 node that captures frames from the Logitech C920
    and publishes them as sensor_msgs/Image on /camera/image_raw.
    Simultaneously publishes calibration data on /camera/camera_info.
    In mock mode, replays a pre-recorded bag file instead.
    """

    def __init__(self):
        super().__init__("sensor_node")

        # ----------------------------------------------------------------
        # Declare all parameters — nothing is hardcoded below this block
        # ----------------------------------------------------------------
        self.declare_parameter(
            "device", DEFAULT_DEVICE,
            ParameterDescriptor(description="Video device path, e.g. /dev/video0"))
        self.declare_parameter(
            "image_width", DEFAULT_WIDTH,
            ParameterDescriptor(description="Capture width in pixels (locked to 640)"))
        self.declare_parameter(
            "image_height", DEFAULT_HEIGHT,
            ParameterDescriptor(description="Capture height in pixels (locked to 480)"))
        self.declare_parameter(
            "fps", DEFAULT_FPS,
            ParameterDescriptor(description="Target frames per second"))
        self.declare_parameter(
            "calibration_file", DEFAULT_CALIBRATION,
            ParameterDescriptor(description="Path to camera_calibration.yaml"))
        self.declare_parameter(
            "bag_path", DEFAULT_BAG_PATH,
            ParameterDescriptor(description="Path to .db3 bag file used in mock mode"))
        self.declare_parameter(
            "frame_id", DEFAULT_FRAME_ID,
            ParameterDescriptor(description="TF frame ID stamped on every message"))
        self.declare_parameter(
            "use_mock", DEFAULT_USE_MOCK,
            ParameterDescriptor(description="If true, replay bag instead of reading camera"))

        # ----------------------------------------------------------------
        # Read parameters
        # ----------------------------------------------------------------
        self.device         = self.get_parameter("device").value
        self.width          = self.get_parameter("image_width").value
        self.height         = self.get_parameter("image_height").value
        self.fps            = self.get_parameter("fps").value
        self.calib_path     = self.get_parameter("calibration_file").value
        self.bag_path       = self.get_parameter("bag_path").value
        self.frame_id       = self.get_parameter("frame_id").value
        self.use_mock       = self.get_parameter("use_mock").value

        # ----------------------------------------------------------------
        # Publishers
        # ----------------------------------------------------------------
        self.image_pub = self.create_publisher(Image, "/camera/image_raw", 10)
        self.info_pub  = self.create_publisher(CameraInfo, "/camera/camera_info", 10)

        # ----------------------------------------------------------------
        # Utilities
        # ----------------------------------------------------------------
        self.bridge        = CvBridge()
        self.camera_info   = None   # populated by _load_calibration()
        self.cap           = None   # cv2.VideoCapture handle
        self.mock_process  = None   # subprocess handle for bag replay
        self._frame_times  = []     # rolling window for FPS calculation

        # ----------------------------------------------------------------
        # Startup sequence
        # ----------------------------------------------------------------
        self._load_calibration()    # must succeed or node exits

        if self.use_mock:
            self._start_mock_mode()
        else:
            self._open_camera()

        # ----------------------------------------------------------------
        # Timer — fires at target FPS (mock mode: timer publishes nothing,
        # bag replay handles its own timing via ros2 bag play)
        # ----------------------------------------------------------------
        period = 1.0 / float(self.fps)
        self.timer = self.create_timer(period, self._timer_callback)

        self.get_logger().info("sensor_node ready.")

    # ====================================================================
    # Calibration
    # ====================================================================

    def _load_calibration(self):
        """
        Load camera_calibration.yaml and build a CameraInfo message.
        Exits the node with a clear error if the file is missing or malformed.
        """
        if not os.path.isfile(self.calib_path):
            self.get_logger().error(
                f"Calibration file not found: '{self.calib_path}'\n"
                "Run calibration_runner.py first, then retry."
            )
            sys.exit(1)

        with open(self.calib_path, "r") as f:
            data = yaml.safe_load(f)

        try:
            msg              = CameraInfo()
            msg.width        = int(data["image_width"])
            msg.height       = int(data["image_height"])
            msg.distortion_model = data.get("distortion_model", "plumb_bob")
            msg.k            = list(data["camera_matrix"]["data"])       # 3x3 → 9 values
            msg.d            = list(data["distortion_coefficients"]["data"])  # 5 values
            msg.r            = [1.0, 0.0, 0.0,
                                 0.0, 1.0, 0.0,
                                 0.0, 0.0, 1.0]  # identity for monocular
            msg.p            = [msg.k[0], msg.k[1], msg.k[2], 0.0,
                                 msg.k[3], msg.k[4], msg.k[5], 0.0,
                                 msg.k[6], msg.k[7], msg.k[8], 0.0]
            self.camera_info = msg
        except KeyError as e:
            self.get_logger().error(
                f"Calibration file is malformed — missing key: {e}\n"
                "Re-run calibration_runner.py to regenerate a valid file."
            )
            sys.exit(1)

        # Validate resolution matches locked 640x480
        if msg.width != DEFAULT_WIDTH or msg.height != DEFAULT_HEIGHT:
            self.get_logger().error(
                f"Calibration resolution {msg.width}x{msg.height} "
                f"does not match required {DEFAULT_WIDTH}x{DEFAULT_HEIGHT}.\n"
                "Re-run calibration at 640x480."
            )
            sys.exit(1)

        self.get_logger().info(
            f"Calibration loaded: {self.calib_path} "
            f"({msg.width}x{msg.height}, {len(msg.d)} distortion coeffs)"
        )

    # ====================================================================
    # Camera initialisation (normal mode)
    # ====================================================================

    def _open_camera(self):
        """
        Open the C920 via OpenCV and enforce 640x480 @ target FPS.
        Exits cleanly if the device is not found or refuses the resolution.
        """
        self.get_logger().info(f"Opening camera: {self.device}")
        self.cap = cv2.VideoCapture(self.device)

        if not self.cap.isOpened():
            self.get_logger().error(
                f"Cannot open camera at '{self.device}'.\n"
                "Check that the C920 is plugged in and Docker has USB passthrough "
                "(--device /dev/video0 or privileged: true in docker-compose.yml)."
            )
            sys.exit(1)

        # Force resolution and FPS — C920 supports 640x480 @ 30 natively
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS,          self.fps)

        # Read back and verify — camera may silently ignore unsupported modes
        actual_w   = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h   = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = self.cap.get(cv2.CAP_PROP_FPS)

        if actual_w != self.width or actual_h != self.height:
            self.get_logger().error(
                f"Camera returned {actual_w}x{actual_h} "
                f"but {self.width}x{self.height} is required.\n"
                "Try a different USB port or check usb_cam driver configuration."
            )
            self.cap.release()
            sys.exit(1)

        self.get_logger().info(
            f"Camera opened: {actual_w}x{actual_h} @ {actual_fps:.1f} FPS "
            f"on {self.device}"
        )

    # ====================================================================
    # Mock mode
    # ====================================================================

    def _start_mock_mode(self):
        """
        Launch ros2 bag play as a subprocess so the bag publishes
        /camera/image_raw and /camera/camera_info directly.
        The timer callback is suppressed in mock mode — the bag drives timing.
        """
        if not os.path.isfile(self.bag_path):
            self.get_logger().error(
                f"Bag file not found: '{self.bag_path}'\n"
                "Run bag_recorder.py first to record a session, "
                "or ask Divyansh for the team's shared bag file."
            )
            sys.exit(1)

        self.get_logger().info(f"Mock mode: replaying bag — {self.bag_path}")
        self.mock_process = subprocess.Popen(
            ["ros2", "bag", "play", self.bag_path, "--loop"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self.get_logger().info(
            "Bag replay started (looping). "
            "Topics /camera/image_raw and /camera/camera_info are now live."
        )

    # ====================================================================
    # Timer callback — main publish loop (normal mode only)
    # ====================================================================

    def _timer_callback(self):
        """
        Called at self.fps Hz.
        In mock mode: does nothing — bag play drives its own timing.
        In normal mode: grabs a frame, publishes Image + CameraInfo.
        """
        if self.use_mock:
            return  # bag subprocess handles publishing

        if self.cap is None or not self.cap.isOpened():
            self.get_logger().warn("Camera not available — skipping frame.")
            return

        ret, frame = self.cap.read()
        if not ret or frame is None:
            self.get_logger().warn(
                "Failed to read frame from camera. "
                "Check USB connection and power supply."
            )
            return

        now = self.get_clock().now().to_msg()

        # --- Publish Image ---
        img_msg              = self.bridge.cv2_to_imgmsg(frame, encoding="bgr8")
        img_msg.header.stamp = now
        img_msg.header.frame_id = self.frame_id
        self.image_pub.publish(img_msg)

        # --- Publish CameraInfo (same timestamp) ---
        self.camera_info.header.stamp    = now
        self.camera_info.header.frame_id = self.frame_id
        self.info_pub.publish(self.camera_info)

        # --- FPS logging (every 5 seconds) ---
        self._log_fps()

    # ====================================================================
    # FPS logging helper
    # ====================================================================

    def _log_fps(self):
        """
        Maintains a rolling 30-frame window and logs actual FPS
        to terminal every 5 seconds.
        """
        now = time.monotonic()
        self._frame_times.append(now)

        # Keep only the last 30 timestamps
        if len(self._frame_times) > 30:
            self._frame_times.pop(0)

        # Log once every ~5 seconds (approximate via frame count)
        if len(self._frame_times) == 30:
            elapsed = self._frame_times[-1] - self._frame_times[0]
            if elapsed > 0:
                actual_fps = 29.0 / elapsed  # 29 intervals between 30 frames
                self.get_logger().info(
                    f"Publishing — {actual_fps:.1f} FPS | "
                    f"{self.width}x{self.height} | "
                    f"frame_id: {self.frame_id}"
                )
            self._frame_times.clear()   # reset window after logging

    # ====================================================================
    # Cleanup
    # ====================================================================

    def destroy_node(self):
        """Release hardware and subprocess resources on shutdown."""
        if self.cap is not None and self.cap.isOpened():
            self.cap.release()
            self.get_logger().info("Camera released.")

        if self.mock_process is not None and self.mock_process.poll() is None:
            self.mock_process.terminate()
            self.get_logger().info("Bag replay process terminated.")

        super().destroy_node()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(args=None):
    rclpy.init(args=args)
    node = SensorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Shutdown requested — stopping sensor_node.")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()