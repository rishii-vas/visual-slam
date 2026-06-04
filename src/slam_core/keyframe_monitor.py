"""
keyframe_monitor.py — Module B3, SLAM Core
============================================
Owner:   Ryan

Purpose:
  Monitors ORB-SLAM3 keyframe selection events and publishes
  the running keyframe count and keyframe insertion rate.

  A keyframe is selected by ORB-SLAM3 when the camera has moved
  enough or seen enough new content to warrant storing this frame
  permanently in the map. The rate at which keyframes are added
  tells you how actively the map is being built.

  Keyframe count feeds into:
    - trajectory_display.py  — status reporting
    - dashboard_node.py      — live display
    - Yash's AI detector     — map building activity signal

  In the critical path, this node monitors the /slam/camera_pose
  topic and infers keyframe selection from pose change magnitude
  until real ORB-SLAM3 integration provides direct keyframe events.

Subscribes to:
  /slam/camera_pose      (geometry_msgs/PoseStamped) — to infer keyframes
  /slam/tracking_state   (std_msgs/String)           — to gate keyframe counting

Publishes:
  /slam/keyframe_count   (std_msgs/Int32)    — total keyframes since session start
  /slam/keyframe_rate    (std_msgs/Float32)  — keyframes per second (rolling avg)

Usage:
  ros2 run slam_core keyframe_monitor
  ros2 run slam_core keyframe_monitor --ros-args -p min_translation:=0.1
"""

import math
import time
from collections import deque

import rclpy
from rclpy.node import Node
from rcl_interfaces.msg import ParameterDescriptor

from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Int32, Float32, String


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEFAULT_MIN_TRANSLATION  = 0.1     # metres — min movement to trigger keyframe
DEFAULT_MIN_ROTATION     = 0.2     # radians — min rotation to trigger keyframe
DEFAULT_MIN_INTERVAL     = 0.5     # seconds — min time between keyframes
DEFAULT_RATE_WINDOW      = 10      # keyframes in rolling rate window
DEFAULT_PUBLISH_RATE     = 5.0     # Hz


class KeyframeMonitor(Node):
    """
    Infers keyframe selection from camera pose changes and publishes
    keyframe count and insertion rate.

    Keyframe selection heuristic (mirrors ORB-SLAM3 criteria):
      A new keyframe is inferred when ANY of these conditions is met:
        1. Camera has translated more than min_translation metres
           since last keyframe
        2. Camera has rotated more than min_rotation radians
           since last keyframe
      AND:
        3. At least min_interval seconds have passed since last keyframe
        4. Tracking state is OK (no keyframes during lost tracking)

    NOTE for Ryan/Krishnam:
      Once ORB-SLAM3 is integrated, replace the inference logic with
      a direct subscription to ORB-SLAM3's keyframe topic or callback.
      The published topics remain the same — no downstream changes needed.
    """

    def __init__(self):
        super().__init__("keyframe_monitor")

        # ----------------------------------------------------------------
        # Declare parameters
        # ----------------------------------------------------------------
        self.declare_parameter(
            "min_translation", DEFAULT_MIN_TRANSLATION,
            ParameterDescriptor(description="Min camera translation in metres to trigger keyframe"))
        self.declare_parameter(
            "min_rotation", DEFAULT_MIN_ROTATION,
            ParameterDescriptor(description="Min camera rotation in radians to trigger keyframe"))
        self.declare_parameter(
            "min_interval", DEFAULT_MIN_INTERVAL,
            ParameterDescriptor(description="Min seconds between consecutive keyframes"))
        self.declare_parameter(
            "rate_window", DEFAULT_RATE_WINDOW,
            ParameterDescriptor(description="Number of keyframes in rolling rate window"))
        self.declare_parameter(
            "publish_rate", DEFAULT_PUBLISH_RATE,
            ParameterDescriptor(description="Publish rate in Hz"))

        # ----------------------------------------------------------------
        # Read parameters
        # ----------------------------------------------------------------
        self.min_translation = self.get_parameter("min_translation").value
        self.min_rotation    = self.get_parameter("min_rotation").value
        self.min_interval    = self.get_parameter("min_interval").value
        self.rate_window     = self.get_parameter("rate_window").value
        self.publish_rate    = self.get_parameter("publish_rate").value

        # ----------------------------------------------------------------
        # Publishers
        # ----------------------------------------------------------------
        self.count_pub = self.create_publisher(
            Int32,   "/slam/keyframe_count", 10)
        self.rate_pub  = self.create_publisher(
            Float32, "/slam/keyframe_rate",  10)

        # ----------------------------------------------------------------
        # Subscribers
        # ----------------------------------------------------------------
        self.pose_sub = self.create_subscription(
            PoseStamped, "/slam/camera_pose",
            self._on_pose, 10)
        self.state_sub = self.create_subscription(
            String, "/slam/tracking_state",
            self._on_tracking_state, 10)

        # ----------------------------------------------------------------
        # Internal state
        # ----------------------------------------------------------------
        self._keyframe_count   = 0
        self._tracking_state   = "INITIALIZING"
        self._last_kf_pose     = None     # PoseStamped at last keyframe
        self._last_kf_time     = 0.0      # monotonic time of last keyframe
        self._kf_timestamps    = deque(maxlen=self.rate_window)  # rolling window
        self._start_time       = time.monotonic()

        # ----------------------------------------------------------------
        # Timer
        # ----------------------------------------------------------------
        period = 1.0 / self.publish_rate
        self.timer = self.create_timer(period, self._publish_counts)

        self.get_logger().info(
            f"\n========== KEYFRAME MONITOR ==========\n"
            f"  Min translation : {self.min_translation}m\n"
            f"  Min rotation    : {self.min_rotation:.2f} rad\n"
            f"  Min interval    : {self.min_interval}s\n"
            f"  Rate window     : {self.rate_window} keyframes\n"
            f"=======================================\n"
        )

    # ====================================================================
    # Subscriber callbacks
    # ====================================================================

    def _on_tracking_state(self, msg: String):
        self._tracking_state = msg.data

    def _on_pose(self, msg: PoseStamped):
        """
        Receives camera pose and checks if a new keyframe should
        be inferred based on pose change from last keyframe.
        """
        if self._tracking_state != "OK":
            return

        now = time.monotonic()

        # First pose — always a keyframe
        if self._last_kf_pose is None:
            self._register_keyframe(msg, now)
            return

        # Check time interval
        if now - self._last_kf_time < self.min_interval:
            return

        # Compute pose change from last keyframe
        translation, rotation = self._compute_pose_change(
            self._last_kf_pose, msg
        )

        # Check if movement threshold exceeded
        if translation >= self.min_translation or rotation >= self.min_rotation:
            self._register_keyframe(msg, now)

    # ====================================================================
    # Keyframe registration
    # ====================================================================

    def _register_keyframe(self, pose_msg: PoseStamped, timestamp: float):
        """
        Registers a new keyframe — increments count, records timestamp,
        updates rolling rate window, logs event.

        Args:
            pose_msg  : PoseStamped at keyframe selection
            timestamp : monotonic time of keyframe
        """
        self._keyframe_count += 1
        self._last_kf_pose   = pose_msg
        self._last_kf_time   = timestamp
        self._kf_timestamps.append(timestamp)

        pos = pose_msg.pose.position
        self.get_logger().debug(
            f"Keyframe #{self._keyframe_count} at "
            f"({pos.x:.2f}, {pos.y:.2f}, {pos.z:.2f})"
        )

        # Log milestone keyframes
        if self._keyframe_count in (1, 5, 10, 25, 50, 100) or \
           self._keyframe_count % 50 == 0:
            rate = self._compute_rate()
            self.get_logger().info(
                f"Keyframe milestone: #{self._keyframe_count} | "
                f"Rate: {rate:.2f} KF/s | "
                f"Uptime: {timestamp - self._start_time:.0f}s"
            )

    # ====================================================================
    # Timer callback
    # ====================================================================

    def _publish_counts(self):
        """Publishes keyframe count and rate at fixed rate."""
        count_msg      = Int32()
        count_msg.data = self._keyframe_count
        self.count_pub.publish(count_msg)

        rate_msg      = Float32()
        rate_msg.data = self._compute_rate()
        self.rate_pub.publish(rate_msg)

    # ====================================================================
    # Computation helpers
    # ====================================================================

    def _compute_pose_change(self, prev: PoseStamped, curr: PoseStamped):
        """
        Computes translation and rotation change between two poses.

        Args:
            prev : previous PoseStamped
            curr : current PoseStamped

        Returns:
            (translation_metres, rotation_radians)
        """
        # Translation — Euclidean distance between positions
        dx = curr.pose.position.x - prev.pose.position.x
        dy = curr.pose.position.y - prev.pose.position.y
        dz = curr.pose.position.z - prev.pose.position.z
        translation = math.sqrt(dx*dx + dy*dy + dz*dz)

        # Rotation — angular difference between quaternions
        # Using dot product method: angle = 2 * arccos(|q1 · q2|)
        q1 = prev.pose.orientation
        q2 = curr.pose.orientation
        dot = abs(
            q1.w * q2.w +
            q1.x * q2.x +
            q1.y * q2.y +
            q1.z * q2.z
        )
        dot      = min(1.0, dot)   # clamp for numerical safety
        rotation = 2.0 * math.acos(dot)

        return translation, rotation

    def _compute_rate(self) -> float:
        """
        Computes keyframe insertion rate from rolling timestamp window.

        Returns:
            Keyframes per second as float, 0.0 if insufficient data
        """
        if len(self._kf_timestamps) < 2:
            return 0.0
        elapsed = self._kf_timestamps[-1] - self._kf_timestamps[0]
        if elapsed <= 0:
            return 0.0
        return (len(self._kf_timestamps) - 1) / elapsed


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(args=None):
    rclpy.init(args=args)
    node = KeyframeMonitor()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Shutdown requested — stopping keyframe_monitor.")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()