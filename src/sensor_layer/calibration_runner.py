"""
calibration_runner.py — Module A2, Sensor Layer
=================================================
Owner:   Dolat (writes this remotely)
Runs on: Divyansh's machine physically (has the C920 + checkerboard)

Purpose:
  Automates the ROS 2 camera calibration process for the Logitech C920
  at 640x480 resolution. Detects checkerboard corners across 20+ frames,
  computes intrinsic matrix K and distortion coefficients D, validates
  output quality via reprojection error, and saves the result to
  config/camera_calibration.yaml.

  Every other module depends on this file's output:
    - slam_node.py    (Krishnam) — loads K for ORB-SLAM3
    - sensor_node.py  (Divyansh) — publishes CameraInfo alongside image
    - sensor_mock.py  (Divyansh) — uses as fallback calibration

Subscribes to:
  /camera/image_raw  (sensor_msgs/Image)

Output:
  config/camera_calibration.yaml

Usage:
  # Start sensor_node first, then:
  ros2 run sensor_layer calibration_runner

  # Custom checkerboard size (inner corners):
  ros2 run sensor_layer calibration_runner \
    --ros-args -p board_cols:=9 -p board_rows:=6

Requirements:
  - Printed A4 checkerboard (default 8 cols x 6 rows inner corners)
  - Checkerboard taped flat to a rigid surface (book, clipboard)
  - Good even lighting — no shadows on the checkerboard
  - Collect 20+ samples at varied angles and distances
"""

import os
import sys
import time

import cv2
import numpy as np
import yaml
import rclpy
from rclpy.node import Node
from rcl_interfaces.msg import ParameterDescriptor
from sensor_msgs.msg import Image
from cv_bridge import CvBridge


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEFAULT_BOARD_COLS      = 8        # inner corners horizontally
DEFAULT_BOARD_ROWS      = 6        # inner corners vertically
DEFAULT_SQUARE_SIZE_MM  = 25.0     # physical size of one square in mm
DEFAULT_MIN_SAMPLES     = 20       # minimum frames before calibration runs
DEFAULT_REPROJ_WARN     = 0.5      # warn if reprojection error exceeds this
DEFAULT_REPROJ_FAIL     = 1.0      # exit if reprojection error exceeds this
DEFAULT_OUTPUT_PATH     = "config/camera_calibration.yaml"
DEFAULT_REQUIRED_WIDTH  = 640
DEFAULT_REQUIRED_HEIGHT = 480

# Minimum pixel distance a new sample's corners must differ from all
# existing samples — enforces spatial coverage across the frame
COVERAGE_MIN_DISTANCE   = 20.0


class CalibrationRunner(Node):
    """
    ROS 2 node that collects checkerboard frames from /camera/image_raw,
    runs OpenCV camera calibration, validates the result, and saves
    camera_calibration.yaml to the config/ directory.
    """

    def __init__(self):
        super().__init__("calibration_runner")

        # ----------------------------------------------------------------
        # Declare parameters
        # ----------------------------------------------------------------
        self.declare_parameter(
            "board_cols", DEFAULT_BOARD_COLS,
            ParameterDescriptor(description="Number of inner corners horizontally on checkerboard"))
        self.declare_parameter(
            "board_rows", DEFAULT_BOARD_ROWS,
            ParameterDescriptor(description="Number of inner corners vertically on checkerboard"))
        self.declare_parameter(
            "square_size_mm", DEFAULT_SQUARE_SIZE_MM,
            ParameterDescriptor(description="Physical size of one checkerboard square in mm"))
        self.declare_parameter(
            "min_samples", DEFAULT_MIN_SAMPLES,
            ParameterDescriptor(description="Minimum number of valid frames before calibration runs"))
        self.declare_parameter(
            "reproj_warn", DEFAULT_REPROJ_WARN,
            ParameterDescriptor(description="Reprojection error threshold for warning"))
        self.declare_parameter(
            "reproj_fail", DEFAULT_REPROJ_FAIL,
            ParameterDescriptor(description="Reprojection error threshold for failure"))
        self.declare_parameter(
            "output_path", DEFAULT_OUTPUT_PATH,
            ParameterDescriptor(description="Path to save camera_calibration.yaml"))

        # ----------------------------------------------------------------
        # Read parameters
        # ----------------------------------------------------------------
        self.board_cols     = self.get_parameter("board_cols").value
        self.board_rows     = self.get_parameter("board_rows").value
        self.square_size    = self.get_parameter("square_size_mm").value
        self.min_samples    = self.get_parameter("min_samples").value
        self.reproj_warn    = self.get_parameter("reproj_warn").value
        self.reproj_fail    = self.get_parameter("reproj_fail").value
        self.output_path    = self.get_parameter("output_path").value

        self.board_size     = (self.board_cols, self.board_rows)

        # ----------------------------------------------------------------
        # Internal state
        # ----------------------------------------------------------------
        self.bridge         = CvBridge()
        self.obj_points     = []   # 3D world points per sample
        self.img_points     = []   # 2D image points per sample
        self._last_corners  = None # corners from last accepted sample
        self._done          = False

        # ----------------------------------------------------------------
        # Pre-compute the fixed 3D checkerboard coordinates
        # These are the same for every frame — only image points vary
        # ----------------------------------------------------------------
        self.objp = np.zeros(
            (self.board_cols * self.board_rows, 3), np.float32
        )
        self.objp[:, :2] = np.mgrid[
            0:self.board_cols, 0:self.board_rows
        ].T.reshape(-1, 2)
        self.objp *= self.square_size   # scale to real-world mm

        # ----------------------------------------------------------------
        # Check output directory exists
        # ----------------------------------------------------------------
        output_dir = os.path.dirname(self.output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        # ----------------------------------------------------------------
        # Warn if calibration file already exists
        # ----------------------------------------------------------------
        if os.path.isfile(self.output_path):
            self.get_logger().warn(
                f"Calibration file already exists at '{self.output_path}'.\n"
                "This run will OVERWRITE it. Press Ctrl+C now to cancel.\n"
                "Continuing in 5 seconds..."
            )
            time.sleep(5)

        # ----------------------------------------------------------------
        # Subscribe to camera feed
        # ----------------------------------------------------------------
        self.image_sub = self.create_subscription(
            Image,
            "/camera/image_raw",
            self._on_image,
            10
        )

        self.get_logger().info(
            f"\n========== CALIBRATION RUNNER ==========\n"
            f"  Board     : {self.board_cols}x{self.board_rows} inner corners\n"
            f"  Square    : {self.square_size:.1f}mm\n"
            f"  Samples   : need {self.min_samples} valid frames\n"
            f"  Output    : {self.output_path}\n"
            f"=========================================\n\n"
            f"Instructions:\n"
            f"  1. Hold the checkerboard in front of the camera\n"
            f"  2. Move it slowly to different positions and angles\n"
            f"  3. Cover all corners of the camera frame\n"
            f"  4. Tilt left, right, up, down, diagonal\n"
            f"  5. Vary distance — close (~30cm) and far (~80cm)\n"
            f"  6. Keep checkerboard flat and fully visible\n\n"
            f"A sample is accepted automatically when corners are detected\n"
            f"in a sufficiently different position from previous samples.\n"
        )

    # ====================================================================
    # Image callback
    # ====================================================================

    def _on_image(self, msg: Image):
        """
        Called for every incoming camera frame.
        Attempts corner detection and accepts the frame as a calibration
        sample if it passes the coverage check.
        Triggers calibration automatically once min_samples is reached.
        """
        if self._done:
            return

        # Convert ROS image to OpenCV
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as e:
            self.get_logger().warn(f"Image conversion failed: {e}")
            return

        # ---- Validate resolution ----
        h, w = frame.shape[:2]
        if w != DEFAULT_REQUIRED_WIDTH or h != DEFAULT_REQUIRED_HEIGHT:
            self.get_logger().error(
                f"Frame is {w}x{h} but calibration requires "
                f"{DEFAULT_REQUIRED_WIDTH}x{DEFAULT_REQUIRED_HEIGHT}.\n"
                "Fix sensor_node resolution and restart."
            )
            sys.exit(1)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # ---- Detect checkerboard corners ----
        found, corners = cv2.findChessboardCorners(
            gray,
            self.board_size,
            cv2.CALIB_CB_ADAPTIVE_THRESH
            | cv2.CALIB_CB_NORMALIZE_IMAGE
            | cv2.CALIB_CB_FAST_CHECK,
        )

        if not found:
            return  # no board visible this frame — silently skip

        # ---- Subpixel refinement for accuracy ----
        criteria = (
            cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
            30,   # max iterations
            0.01, # epsilon
        )
        corners_refined = cv2.cornerSubPix(
            gray, corners, (11, 11), (-1, -1), criteria
        )

        # ---- Coverage check — reject if too similar to existing sample ----
        if not self._is_new_coverage(corners_refined):
            return

        # ---- Accept sample ----
        self.obj_points.append(self.objp)
        self.img_points.append(corners_refined)
        self._last_corners = corners_refined

        sample_count = len(self.img_points)
        self.get_logger().info(
            f"Sample {sample_count}/{self.min_samples} accepted "
            f"— keep moving the board to new positions."
        )

        # ---- Run calibration once enough samples collected ----
        if sample_count >= self.min_samples:
            self._run_calibration(gray.shape[::-1])  # shape is (h,w) → pass (w,h)

    # ====================================================================
    # Coverage enforcement
    # ====================================================================

    def _is_new_coverage(self, corners: np.ndarray) -> bool:
        """
        Returns True if this frame's corners are sufficiently different
        from all previously accepted samples.

        Compares mean corner position of the new frame against all stored
        samples. Rejects if mean distance to any existing sample is below
        COVERAGE_MIN_DISTANCE pixels.

        This prevents 20 frames from the same angle producing a
        poorly-conditioned calibration.
        """
        if not self.img_points:
            return True  # first sample always accepted

        new_mean = corners.mean(axis=0)

        for existing_corners in self.img_points:
            existing_mean = existing_corners.mean(axis=0)
            dist = np.linalg.norm(new_mean - existing_mean)
            if dist < COVERAGE_MIN_DISTANCE:
                return False  # too similar to this existing sample

        return True

    # ====================================================================
    # Calibration
    # ====================================================================

    def _run_calibration(self, image_size: tuple):
        """
        Runs cv2.calibrateCamera on all collected samples.
        Validates reprojection error, then saves YAML.
        Shuts down the node when complete.

        Args:
            image_size: (width, height) of the calibration images
        """
        self._done = True  # stop accepting new frames
        self.get_logger().info(
            f"\nRunning calibration on {len(self.img_points)} samples..."
        )

        try:
            reproj_error, K, D, rvecs, tvecs = cv2.calibrateCamera(
                self.obj_points,
                self.img_points,
                image_size,
                None,
                None,
            )
        except cv2.error as e:
            self.get_logger().error(
                f"Calibration failed — OpenCV error: {e}\n"
                "Try collecting more samples with better coverage."
            )
            sys.exit(1)

        self.get_logger().info(
            f"Calibration complete.\n"
            f"  Reprojection error : {reproj_error:.4f} pixels\n"
            f"  fx={K[0,0]:.2f}  fy={K[1,1]:.2f}\n"
            f"  cx={K[0,2]:.2f}  cy={K[1,2]:.2f}\n"
            f"  Distortion         : {D.flatten().tolist()}"
        )

        # ---- Validate reprojection error ----
        self._validate_reprojection_error(reproj_error)

        # ---- Save YAML ----
        self._save_calibration(K, D, image_size)

        self.get_logger().info(
            f"\n========== CALIBRATION SAVED ==========\n"
            f"  File  : {self.output_path}\n"
            f"  Error : {reproj_error:.4f} pixels "
            f"({'✓ excellent' if reproj_error < 0.3 else '✓ good' if reproj_error < self.reproj_warn else '⚠ acceptable'})\n"
            f"========================================\n\n"
            f"Next steps:\n"
            f"  1. Send {self.output_path} to Dolat for validation\n"
            f"  2. Commit to GitHub:\n"
            f"       git add {self.output_path}\n"
            f"       git commit -m '[sensor] add camera calibration YAML'\n"
            f"  3. Restart sensor_node — it will now publish CameraInfo\n"
        )

        rclpy.shutdown()

    def _validate_reprojection_error(self, error: float):
        """
        Validates calibration quality via reprojection error.

        < 0.3  — excellent
        < 0.5  — good, acceptable for SLAM
        0.5–1.0 — warn, SLAM may be less accurate
        > 1.0  — fail, recalibrate with better samples
        """
        if error > self.reproj_fail:
            self.get_logger().error(
                f"Reprojection error {error:.4f} exceeds failure threshold "
                f"{self.reproj_fail}.\n"
                "Calibration quality is too poor for SLAM use.\n"
                "Common causes:\n"
                "  - Checkerboard was bent or not flat\n"
                "  - Too few samples or poor coverage\n"
                "  - Motion blur during capture\n"
                "  - Incorrect square_size_mm parameter\n"
                "Please recalibrate."
            )
            sys.exit(1)

        if error > self.reproj_warn:
            self.get_logger().warn(
                f"Reprojection error {error:.4f} is above ideal threshold "
                f"{self.reproj_warn}.\n"
                "Calibration saved but SLAM accuracy may be reduced.\n"
                "Consider recalibrating with more samples for better coverage."
            )

    # ====================================================================
    # YAML output
    # ====================================================================

    def _save_calibration(self, K: np.ndarray, D: np.ndarray, image_size: tuple):
        """
        Saves calibration results to camera_calibration.yaml in the
        standard ROS 2 camera_info format.

        Args:
            K          : 3x3 intrinsic matrix
            D          : distortion coefficients (1x5)
            image_size : (width, height)
        """
        data = {
            "image_width":  int(image_size[0]),
            "image_height": int(image_size[1]),
            "camera_name":  "c920",
            "distortion_model": "plumb_bob",
            "camera_matrix": {
                "rows": 3,
                "cols": 3,
                "data": [round(float(v), 6) for v in K.flatten().tolist()],
            },
            "distortion_coefficients": {
                "rows": 1,
                "cols": int(D.flatten().shape[0]),
                "data": [round(float(v), 6) for v in D.flatten().tolist()],
            },
            "rectification_matrix": {
                "rows": 3,
                "cols": 3,
                "data": [1.0, 0.0, 0.0,
                         0.0, 1.0, 0.0,
                         0.0, 0.0, 1.0],
            },
            "projection_matrix": {
                "rows": 3,
                "cols": 4,
                "data": [
                    round(float(K[0, 0]), 6), 0.0,
                    round(float(K[0, 2]), 6), 0.0,
                    0.0, round(float(K[1, 1]), 6),
                    round(float(K[1, 2]), 6), 0.0,
                    0.0, 0.0, 1.0, 0.0,
                ],
            },
        }

        with open(self.output_path, "w") as f:
            yaml.dump(data, f, default_flow_style=False, sort_keys=False)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(args=None):
    rclpy.init(args=args)
    node = CalibrationRunner()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Calibration cancelled by user.")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()