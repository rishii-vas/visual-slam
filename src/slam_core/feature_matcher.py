"""
feature_matcher.py — Module B2, SLAM Core
==========================================
Owner:   Ryan

Purpose:
  Subscribes to the raw camera feed, runs ORB feature detection
  and matching between consecutive frames, and publishes the
  match ratio — the fraction of features successfully matched
  between the current frame and the previous frame.

  Match ratio is a direct indicator of camera motion quality:
    High ratio (>0.7)  — camera moving smoothly, SLAM healthy
    Medium (0.4-0.7)   — moderate motion, SLAM may struggle
    Low (<0.4)         — too fast or scene changed, SLAM at risk

  The match ratio published here feeds directly into:
    - Yash's AI tracking loss detector (/slam/match_ratio)
    - The dashboard warning system

Subscribes to:
  /camera/image_raw      (sensor_msgs/Image)  — raw camera feed

Publishes:
  /slam/match_ratio      (std_msgs/Float32)   — fraction of matched features
  /slam/matches_image    (sensor_msgs/Image)  — debug image showing matches

Usage:
  ros2 run slam_core feature_matcher
  ros2 run slam_core feature_matcher --ros-args -p publish_debug:=false
"""

import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rcl_interfaces.msg import ParameterDescriptor

from sensor_msgs.msg import Image
from std_msgs.msg import Float32
from cv_bridge import CvBridge


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEFAULT_N_FEATURES       = 1000
DEFAULT_SCALE_FACTOR     = 1.2
DEFAULT_N_LEVELS         = 8
DEFAULT_FAST_THRESHOLD   = 20
DEFAULT_RATIO_THRESHOLD  = 0.75    # Lowe's ratio test threshold
DEFAULT_MIN_MATCHES      = 10      # minimum matches to compute ratio
DEFAULT_PUBLISH_DEBUG    = True
DEFAULT_PUBLISH_RATE     = 15      # Hz — matching is heavier than detection


class FeatureMatcher(Node):
    """
    Detects and matches ORB features between consecutive camera frames.

    Uses Lowe's ratio test to filter bad matches:
      For each feature, finds the two nearest descriptor matches.
      A match is accepted only if the best match distance is
      significantly better than the second best (ratio < 0.75).
      This eliminates ambiguous matches that would give wrong motion estimates.

    Publishes match ratio = accepted_matches / total_features_in_prev_frame.
    """

    def __init__(self):
        super().__init__("feature_matcher")

        # ----------------------------------------------------------------
        # Declare parameters
        # ----------------------------------------------------------------
        self.declare_parameter(
            "n_features", DEFAULT_N_FEATURES,
            ParameterDescriptor(description="Max ORB features per frame"))
        self.declare_parameter(
            "scale_factor", DEFAULT_SCALE_FACTOR,
            ParameterDescriptor(description="ORB scale factor"))
        self.declare_parameter(
            "n_levels", DEFAULT_N_LEVELS,
            ParameterDescriptor(description="ORB pyramid levels"))
        self.declare_parameter(
            "fast_threshold", DEFAULT_FAST_THRESHOLD,
            ParameterDescriptor(description="FAST corner threshold"))
        self.declare_parameter(
            "ratio_threshold", DEFAULT_RATIO_THRESHOLD,
            ParameterDescriptor(description="Lowe's ratio test threshold (0.0-1.0)"))
        self.declare_parameter(
            "min_matches", DEFAULT_MIN_MATCHES,
            ParameterDescriptor(description="Minimum matches needed to publish ratio"))
        self.declare_parameter(
            "publish_debug", DEFAULT_PUBLISH_DEBUG,
            ParameterDescriptor(description="Publish debug match visualization image"))
        self.declare_parameter(
            "publish_rate", DEFAULT_PUBLISH_RATE,
            ParameterDescriptor(description="Maximum publish rate in Hz"))

        # ----------------------------------------------------------------
        # Read parameters
        # ----------------------------------------------------------------
        self.n_features      = self.get_parameter("n_features").value
        self.scale_factor    = self.get_parameter("scale_factor").value
        self.n_levels        = self.get_parameter("n_levels").value
        self.fast_threshold  = self.get_parameter("fast_threshold").value
        self.ratio_threshold = self.get_parameter("ratio_threshold").value
        self.min_matches     = self.get_parameter("min_matches").value
        self.publish_debug   = self.get_parameter("publish_debug").value
        self.publish_rate    = self.get_parameter("publish_rate").value

        # ----------------------------------------------------------------
        # ORB detector + BF matcher
        # ----------------------------------------------------------------
        self.orb = cv2.ORB_create(
            nfeatures     = self.n_features,
            scaleFactor   = self.scale_factor,
            nlevels       = self.n_levels,
            fastThreshold = self.fast_threshold,
        )

        # BruteForce matcher with Hamming distance — correct for ORB binary descriptors
        # crossCheck=False required for knnMatch (Lowe's ratio test needs k=2)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

        # ----------------------------------------------------------------
        # Publishers
        # ----------------------------------------------------------------
        self.ratio_pub = self.create_publisher(
            Float32, "/slam/match_ratio", 10)

        if self.publish_debug:
            self.debug_pub = self.create_publisher(
                Image, "/slam/matches_image", 10)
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
        self.bridge           = CvBridge()
        self._prev_gray       = None      # previous frame grayscale
        self._prev_kp         = None      # previous frame keypoints
        self._prev_desc       = None      # previous frame descriptors
        self._frame_count     = 0
        self._total_ratio     = 0.0
        self._start_time      = time.monotonic()
        self._last_publish    = 0.0
        self._min_period      = 1.0 / self.publish_rate

        self.get_logger().info(
            f"\n========== FEATURE MATCHER ==========\n"
            f"  ORB features   : {self.n_features}\n"
            f"  Ratio threshold: {self.ratio_threshold} (Lowe's test)\n"
            f"  Min matches    : {self.min_matches}\n"
            f"  Debug image    : {self.publish_debug}\n"
            f"  Publish rate   : {self.publish_rate} Hz\n"
            f"=====================================\n"
        )

    # ====================================================================
    # Image callback
    # ====================================================================

    def _on_image(self, msg: Image):
        """
        Called for every incoming camera frame.
        Detects ORB features, matches against previous frame,
        computes and publishes match ratio.
        """
        now = time.monotonic()
        if now - self._last_publish < self._min_period:
            return
        self._last_publish = now

        # ---- Convert to grayscale ----
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as e:
            self.get_logger().warn(f"Image conversion failed: {e}")
            return

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # ---- Detect + compute descriptors ----
        kp, desc = self.orb.detectAndCompute(gray, None)

        if desc is None or len(kp) == 0:
            self._update_previous(gray, kp, desc)
            self._publish_ratio(0.0, msg.header.stamp)
            return

        # ---- First frame — nothing to match against yet ----
        if self._prev_desc is None:
            self._update_previous(gray, kp, desc)
            return

        # ---- Match against previous frame ----
        good_matches, all_matches = self._match_descriptors(desc, self._prev_desc)

        # ---- Compute match ratio ----
        total = len(self._prev_kp) if self._prev_kp else 1
        ratio = len(good_matches) / total if total > 0 else 0.0
        ratio = min(1.0, ratio)   # cap at 1.0

        # ---- Publish ----
        if len(good_matches) >= self.min_matches or self._frame_count > 5:
            self._publish_ratio(ratio, msg.header.stamp)

        # ---- Publish debug image ----
        if self.publish_debug and self.debug_pub is not None:
            debug_img = self._draw_matches(
                frame, kp, self._prev_gray, self._prev_kp, good_matches
            )
            debug_msg                  = self.bridge.cv2_to_imgmsg(debug_img, encoding="bgr8")
            debug_msg.header.stamp     = msg.header.stamp
            debug_msg.header.frame_id  = msg.header.frame_id
            self.debug_pub.publish(debug_msg)

        # ---- Update state ----
        self._update_previous(gray, kp, desc)
        self._frame_count   += 1
        self._total_ratio   += ratio

        # ---- Log every 5 seconds ----
        if self._frame_count % (self.publish_rate * 5) == 0:
            avg_ratio = self._total_ratio / self._frame_count
            self.get_logger().info(
                f"Feature matching — "
                f"Good: {len(good_matches)}/{len(all_matches)} | "
                f"Ratio: {ratio:.2f} | "
                f"Avg ratio: {avg_ratio:.2f}"
            )
            self._assess_match_quality(ratio)

    # ====================================================================
    # Feature matching
    # ====================================================================

    def _match_descriptors(self, desc_curr, desc_prev):
        """
        Matches current frame descriptors against previous frame
        using Lowe's ratio test.

        Lowe's ratio test:
          For each feature, knnMatch finds the 2 best matches.
          A match is kept only if:
            best_match.distance < ratio_threshold * second_best.distance

          This rejects ambiguous matches where two map points look
          similarly close to a query feature — these would give
          wrong correspondences.

        Args:
            desc_curr : ORB descriptors from current frame
            desc_prev : ORB descriptors from previous frame

        Returns:
            (good_matches, all_matches)
            good_matches : matches passing Lowe's test
            all_matches  : all raw matches before filtering
        """
        try:
            all_matches = self.matcher.knnMatch(desc_curr, desc_prev, k=2)
        except cv2.error as e:
            self.get_logger().warn(f"knnMatch failed: {e}")
            return [], []

        good_matches = []
        for match_pair in all_matches:
            # knnMatch may return fewer than k matches near descriptor space edges
            if len(match_pair) < 2:
                continue
            m, n = match_pair
            if m.distance < self.ratio_threshold * n.distance:
                good_matches.append(m)

        return good_matches, all_matches

    # ====================================================================
    # Publishers
    # ====================================================================

    def _publish_ratio(self, ratio: float, stamp):
        """Publishes match ratio as Float32."""
        msg      = Float32()
        msg.data = float(ratio)
        self.ratio_pub.publish(msg)

    # ====================================================================
    # Debug visualization
    # ====================================================================

    def _draw_matches(
        self,
        curr_frame: np.ndarray,
        curr_kp,
        prev_frame: np.ndarray,
        prev_kp,
        good_matches,
    ) -> np.ndarray:
        """
        Draws matched feature pairs side by side.

        Left image  — current frame
        Right image — previous frame
        Green lines — good matches passing Lowe's test

        Also shows match count and ratio in top-left corner.

        Args:
            curr_frame   : current BGR frame
            curr_kp      : current frame keypoints
            prev_frame   : previous BGR frame (grayscale stored, convert for display)
            prev_kp      : previous frame keypoints
            good_matches : list of DMatch objects passing Lowe's test

        Returns:
            Side-by-side BGR match visualization image
        """
        if prev_frame is None or prev_kp is None:
            return curr_frame

        # Convert previous grayscale to BGR for visualization
        prev_bgr = cv2.cvtColor(prev_frame, cv2.COLOR_GRAY2BGR)

        # Limit drawn matches for readability
        draw_matches = good_matches[:80]

        match_img = cv2.drawMatches(
            curr_frame, curr_kp,
            prev_bgr,   prev_kp,
            draw_matches,
            None,
            matchColor      = (0, 200, 0),   # green lines
            singlePointColor= (200, 0, 0),   # red dots for unmatched
            flags           = cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
        )

        # Info panel
        total_curr = len(curr_kp)
        total_prev = len(prev_kp) if prev_kp else 0
        ratio      = len(good_matches) / total_prev if total_prev > 0 else 0.0
        quality    = self._quality_label(ratio)

        overlay = match_img.copy()
        cv2.rectangle(overlay, (0, 0), (300, 42), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.5, match_img, 0.5, 0, match_img)

        cv2.putText(
            match_img,
            f"Matches: {len(good_matches)}/{total_curr}  Ratio: {ratio:.2f}  [{quality}]",
            (4, 14),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (220, 220, 220), 1,
        )
        cv2.putText(
            match_img,
            "Current frame (left)  |  Previous frame (right)",
            (4, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.3, (180, 180, 180), 1,
        )

        return match_img

    # ====================================================================
    # State management
    # ====================================================================

    def _update_previous(self, gray, kp, desc):
        """Stores current frame as the new previous frame."""
        self._prev_gray = gray
        self._prev_kp   = kp
        self._prev_desc = desc

    # ====================================================================
    # Quality assessment
    # ====================================================================

    def _quality_label(self, ratio: float) -> str:
        """Returns human readable quality label for a match ratio."""
        if ratio >= 0.75:
            return "EXCELLENT"
        if ratio >= 0.55:
            return "GOOD"
        if ratio >= 0.35:
            return "FAIR"
        if ratio >= 0.15:
            return "POOR"
        return "CRITICAL"

    def _assess_match_quality(self, ratio: float):
        """Logs actionable warnings for low match ratios."""
        if ratio < 0.15:
            self.get_logger().warn(
                f"CRITICAL match ratio: {ratio:.2f}\n"
                "SLAM tracking will fail. Try:\n"
                "  - Slow down camera movement significantly\n"
                "  - Check for motion blur (improve lighting)\n"
                "  - Ensure scene has sufficient texture"
            )
        elif ratio < 0.35:
            self.get_logger().warn(
                f"Low match ratio: {ratio:.2f} — "
                "slow camera movement to improve tracking stability."
            )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(args=None):
    rclpy.init(args=args)
    node = FeatureMatcher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Shutdown requested — stopping feature_matcher.")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()