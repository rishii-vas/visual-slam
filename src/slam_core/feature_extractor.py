"""
feature_extractor.py — Module B2, SLAM Core
=============================================
Owner:   Ryan

Purpose:
  Subscribes to the raw camera feed, runs ORB feature detection
  on every frame, and publishes feature count and a debug image
  showing detected keypoints.

  This runs independently of ORB-SLAM3 — it uses OpenCV's ORB
  detector directly on /camera/image_raw. This gives the pipeline
  real feature data immediately without waiting for ORB-SLAM3
  to be integrated.

  The feature count published here feeds directly into:
    - Yash's AI tracking loss detector
    - The dashboard warning system
    - Ryan's feature_matcher.py

Subscribes to:
  /camera/image_raw        (sensor_msgs/Image)   — raw camera feed

Publishes:
  /slam/feature_count      (std_msgs/Int32)       — number of ORB features detected
  /slam/keypoints_image    (sensor_msgs/Image)    — debug image with keypoints drawn

Usage:
  ros2 run slam_core feature_extractor
  ros2 run slam_core feature_extractor --ros-args -p n_features:=1500
  ros2 run slam_core feature_extractor --ros-args -p publish_debug:=false
"""

import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rcl_interfaces.msg import ParameterDescriptor

from sensor_msgs.msg import Image
from std_msgs.msg import Int32
from cv_bridge import CvBridge


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEFAULT_N_FEATURES      = 1000    # max ORB features to detect per frame
DEFAULT_SCALE_FACTOR    = 1.2     # scale factor between pyramid levels
DEFAULT_N_LEVELS        = 8       # number of pyramid levels
DEFAULT_INI_TH_FAST     = 20      # initial FAST threshold
DEFAULT_MIN_TH_FAST     = 7       # minimum FAST threshold
DEFAULT_PUBLISH_DEBUG   = True    # publish keypoint visualization image
DEFAULT_PUBLISH_RATE    = 30      # Hz — max publish rate


class FeatureExtractor(Node):
    """
    Runs ORB feature detection on incoming camera frames and
    publishes the feature count per frame.

    Uses exactly the same ORB parameters as ORB-SLAM3's default
    configuration — so the feature count here is representative
    of what ORB-SLAM3 will detect when integrated.

    Debug image: draws detected keypoints as colored circles on
    the camera frame and publishes it — useful for visually
    verifying feature quality in different environments.
    """

    def __init__(self):
        super().__init__("feature_extractor")

        # ----------------------------------------------------------------
        # Declare parameters
        # ----------------------------------------------------------------
        self.declare_parameter(
            "n_features", DEFAULT_N_FEATURES,
            ParameterDescriptor(description="Max ORB features to detect per frame"))
        self.declare_parameter(
            "scale_factor", DEFAULT_SCALE_FACTOR,
            ParameterDescriptor(description="Scale factor between ORB pyramid levels"))
        self.declare_parameter(
            "n_levels", DEFAULT_N_LEVELS,
            ParameterDescriptor(description="Number of ORB scale pyramid levels"))
        self.declare_parameter(
            "ini_th_fast", DEFAULT_INI_TH_FAST,
            ParameterDescriptor(description="Initial FAST corner detection threshold"))
        self.declare_parameter(
            "min_th_fast", DEFAULT_MIN_TH_FAST,
            ParameterDescriptor(description="Minimum FAST threshold for low texture scenes"))
        self.declare_parameter(
            "publish_debug", DEFAULT_PUBLISH_DEBUG,
            ParameterDescriptor(description="Publish keypoint visualization image"))
        self.declare_parameter(
            "publish_rate", DEFAULT_PUBLISH_RATE,
            ParameterDescriptor(description="Maximum publish rate in Hz"))

        # ----------------------------------------------------------------
        # Read parameters
        # ----------------------------------------------------------------
        self.n_features    = self.get_parameter("n_features").value
        self.scale_factor  = self.get_parameter("scale_factor").value
        self.n_levels      = self.get_parameter("n_levels").value
        self.ini_th_fast   = self.get_parameter("ini_th_fast").value
        self.min_th_fast   = self.get_parameter("min_th_fast").value
        self.publish_debug = self.get_parameter("publish_debug").value
        self.publish_rate  = self.get_parameter("publish_rate").value

        # ----------------------------------------------------------------
        # ORB detector — same params as ORB-SLAM3 default config
        # ----------------------------------------------------------------
        self.orb = cv2.ORB_create(
            nfeatures    = self.n_features,
            scaleFactor  = self.scale_factor,
            nlevels      = self.n_levels,
            edgeThreshold= 31,
            firstLevel   = 0,
            WTA_K        = 2,
            scoreType    = cv2.ORB_HARRIS_SCORE,
            patchSize    = 31,
            fastThreshold= self.ini_th_fast,
        )

        # ----------------------------------------------------------------
        # Publishers
        # ----------------------------------------------------------------
        self.count_pub = self.create_publisher(
            Int32, "/slam/feature_count", 10)

        if self.publish_debug:
            self.debug_pub = self.create_publisher(
                Image, "/slam/keypoints_image", 10)
        else:
            self.debug_pub = None

        # ----------------------------------------------------------------
        # Subscriber
        # ----------------------------------------------------------------
        self.image_sub = self.create_subscription(
            Image, "/camera/image_raw", self._on_image, 10)

        # ----------------------------------------------------------------
        # Internal state
        # ----------------------------------------------------------------
        self.bridge          = CvBridge()
        self._frame_count    = 0
        self._total_features = 0
        self._start_time     = time.monotonic()
        self._last_publish   = 0.0
        self._min_period     = 1.0 / self.publish_rate

        self.get_logger().info(
            f"\n========== FEATURE EXTRACTOR ==========\n"
            f"  ORB features   : {self.n_features}\n"
            f"  Scale factor   : {self.scale_factor}\n"
            f"  Pyramid levels : {self.n_levels}\n"
            f"  FAST threshold : {self.ini_th_fast} (min: {self.min_th_fast})\n"
            f"  Debug image    : {self.publish_debug}\n"
            f"========================================\n"
        )

    # ====================================================================
    # Image callback
    # ====================================================================

    def _on_image(self, msg: Image):
        """
        Called for every incoming camera frame.
        Runs ORB detection and publishes feature count.
        Rate-limited to publish_rate Hz.
        """
        now = time.monotonic()
        if now - self._last_publish < self._min_period:
            return
        self._last_publish = now

        # ---- Convert to OpenCV ----
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as e:
            self.get_logger().warn(f"Image conversion failed: {e}")
            return

        # ---- Convert to grayscale — ORB works on grayscale ----
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # ---- Detect ORB keypoints ----
        keypoints = self._detect_keypoints(gray)
        count     = len(keypoints)

        # ---- Publish feature count ----
        count_msg      = Int32()
        count_msg.data = count
        self.count_pub.publish(count_msg)

        # ---- Publish debug image ----
        if self.publish_debug and self.debug_pub is not None:
            debug_image = self._draw_keypoints(frame, keypoints)
            debug_msg   = self.bridge.cv2_to_imgmsg(debug_image, encoding="bgr8")
            debug_msg.header.stamp    = msg.header.stamp
            debug_msg.header.frame_id = msg.header.frame_id
            self.debug_pub.publish(debug_msg)

        # ---- Update stats ----
        self._frame_count    += 1
        self._total_features += count

        # ---- Log every 5 seconds ----
        if self._frame_count % (self.publish_rate * 5) == 0:
            avg = self._total_features / self._frame_count
            elapsed = time.monotonic() - self._start_time
            fps = self._frame_count / elapsed if elapsed > 0 else 0
            self.get_logger().info(
                f"Feature extraction — "
                f"Current: {count} | "
                f"Avg: {avg:.0f} | "
                f"FPS: {fps:.1f}"
            )
            self._assess_scene_quality(count)

    # ====================================================================
    # ORB detection
    # ====================================================================

    def _detect_keypoints(self, gray: np.ndarray):
        """
        Runs ORB keypoint detection on a grayscale image.

        Two-threshold strategy — same as ORB-SLAM3:
          First try with ini_th_fast (default 20).
          If fewer than 100 features found, retry with min_th_fast (7).
          This handles low-texture scenes where the default threshold
          is too strict.

        Args:
            gray : grayscale numpy image (H x W)

        Returns:
            List of cv2.KeyPoint objects
        """
        keypoints = self.orb.detect(gray, None)

        # Retry with lower threshold if too few features found
        if len(keypoints) < 100:
            low_threshold_orb = cv2.ORB_create(
                nfeatures     = self.n_features,
                scaleFactor   = self.scale_factor,
                nlevels       = self.n_levels,
                fastThreshold = self.min_th_fast,
            )
            keypoints = low_threshold_orb.detect(gray, None)

        return keypoints

    # ====================================================================
    # Debug visualization
    # ====================================================================

    def _draw_keypoints(
        self, frame: np.ndarray, keypoints
    ) -> np.ndarray:
        """
        Draws detected keypoints on the camera frame.

        Keypoints are colored by scale level:
          Small features  → green circles
          Medium features → yellow circles
          Large features  → red circles

        Also draws feature count and quality assessment in top-left corner.

        Args:
            frame     : BGR camera frame
            keypoints : list of cv2.KeyPoint

        Returns:
            BGR image with keypoints drawn
        """
        debug = frame.copy()

        # Color keypoints by size
        for kp in keypoints:
            x, y   = int(kp.pt[0]), int(kp.pt[1])
            radius = max(2, int(kp.size / 4))

            if kp.size < 10:
                color = (0, 200, 0)       # green — small/fine features
            elif kp.size < 20:
                color = (0, 200, 200)     # yellow — medium features
            else:
                color = (0, 0, 200)       # red — large/coarse features

            cv2.circle(debug, (x, y), radius, color, 1, lineType=cv2.LINE_AA)

        # Info panel
        count       = len(keypoints)
        quality     = self._quality_label(count)
        panel_color = (0, 0, 0)

        overlay = debug.copy()
        cv2.rectangle(overlay, (0, 0), (220, 42), panel_color, -1)
        cv2.addWeighted(overlay, 0.5, debug, 0.5, 0, debug)

        cv2.putText(
            debug,
            f"Features: {count}  [{quality}]",
            (4, 14),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (220, 220, 220), 1,
        )
        cv2.putText(
            debug,
            "Green=small  Yellow=med  Red=large",
            (4, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.3, (180, 180, 180), 1,
        )

        return debug

    # ====================================================================
    # Scene quality assessment
    # ====================================================================

    def _quality_label(self, count: int) -> str:
        """Returns a human readable quality label for a feature count."""
        if count >= 800:
            return "EXCELLENT"
        if count >= 500:
            return "GOOD"
        if count >= 200:
            return "FAIR"
        if count >= 100:
            return "POOR"
        return "CRITICAL"

    def _assess_scene_quality(self, count: int):
        """
        Logs a scene quality warning if feature count is low.
        Gives actionable advice for improving the scene.
        """
        if count < 100:
            self.get_logger().warn(
                f"CRITICAL: Only {count} features detected.\n"
                "SLAM will fail at this level. Try:\n"
                "  - More lighting in the room\n"
                "  - Add textured objects (books, posters, furniture)\n"
                "  - Avoid pointing at plain white walls\n"
                "  - Check camera is not blurry or obstructed"
            )
        elif count < 200:
            self.get_logger().warn(
                f"Low feature count: {count}. "
                "SLAM may struggle. Improve lighting or add scene texture."
            )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(args=None):
    rclpy.init(args=args)
    node = FeatureExtractor()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Shutdown requested — stopping feature_extractor.")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()