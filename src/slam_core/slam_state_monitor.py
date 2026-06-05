"""
slam_state_monitor.py — Module B3, SLAM Core
==============================================
Owner:   Ryan

Purpose:
  Monitors ORB-SLAM3 tracking state and relocalization events,
  publishes the current tracking state string, and logs state
  transitions with timestamps for post-session analysis.

  Tracking state is the most important health signal in the
  entire SLAM pipeline. Everything downstream — the AI detector,
  the dashboard, the map quality — depends on knowing whether
  ORB-SLAM3 is currently tracking successfully or not.

  In the critical path, this node infers tracking state from
  feature count and match ratio until real ORB-SLAM3 integration
  provides direct state callbacks.

Subscribes to:
  /slam/feature_count    (std_msgs/Int32)    — from feature_extractor
  /slam/match_ratio      (std_msgs/Float32)  — from feature_matcher
  /slam/camera_pose      (geometry_msgs/PoseStamped) — pose liveness check

Publishes:
  /slam/tracking_state   (std_msgs/String)   — OK/LOST/RELOCALIZATION/INITIALIZING
  /slam/state_log        (std_msgs/String)   — JSON log of state transitions

Usage:
  ros2 run slam_core slam_state_monitor
  ros2 run slam_core slam_state_monitor --ros-args -p lost_feature_threshold:=80
"""

import json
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
DEFAULT_LOST_FEATURE_THRESHOLD   = 80     # feature count below = likely lost
DEFAULT_LOST_RATIO_THRESHOLD     = 0.20   # match ratio below = likely lost
DEFAULT_RELOC_FEATURE_THRESHOLD  = 150    # feature count for relocalization attempt
DEFAULT_OK_FEATURE_THRESHOLD     = 200    # feature count to confirm OK state
DEFAULT_OK_RATIO_THRESHOLD       = 0.40   # match ratio to confirm OK state
DEFAULT_POSE_TIMEOUT             = 2.0    # seconds without pose = lost
DEFAULT_WINDOW_SIZE              = 10     # frames in rolling inference window
DEFAULT_PUBLISH_RATE             = 10.0   # Hz

# State strings — match frozen topic contract exactly
STATE_OK            = "OK"
STATE_LOST          = "LOST"
STATE_RELOC         = "RELOCALIZATION"
STATE_INITIALIZING  = "INITIALIZING"


class SlamStateMonitor(Node):
    """
    Infers and publishes ORB-SLAM3 tracking state from observable signals.

    State machine:
      INITIALIZING → OK        when features and ratio both above threshold
                                and pose is being received
      OK           → LOST      when features OR ratio drop below lost threshold
                                OR pose topic goes silent for pose_timeout seconds
      LOST         → RELOC     when features rise above reloc threshold
                                (camera found recognizable scene again)
      RELOC        → OK        when features AND ratio both above OK threshold
                                (relocalization successful)
      RELOC        → LOST      when features drop back below lost threshold
                                (relocalization failed)

    NOTE for Ryan/Krishnam:
      Once ORB-SLAM3 is integrated, replace _infer_state() with a direct
      subscription to ORB-SLAM3's tracking state output. All published
      topics remain identical — no downstream changes needed.
    """

    def __init__(self):
        super().__init__("slam_state_monitor")

        # ----------------------------------------------------------------
        # Declare parameters
        # ----------------------------------------------------------------
        self.declare_parameter(
            "lost_feature_threshold", DEFAULT_LOST_FEATURE_THRESHOLD,
            ParameterDescriptor(description="Feature count below which state becomes LOST"))
        self.declare_parameter(
            "lost_ratio_threshold", DEFAULT_LOST_RATIO_THRESHOLD,
            ParameterDescriptor(description="Match ratio below which state becomes LOST"))
        self.declare_parameter(
            "reloc_feature_threshold", DEFAULT_RELOC_FEATURE_THRESHOLD,
            ParameterDescriptor(description="Feature count to trigger RELOCALIZATION attempt"))
        self.declare_parameter(
            "ok_feature_threshold", DEFAULT_OK_FEATURE_THRESHOLD,
            ParameterDescriptor(description="Feature count to confirm OK state"))
        self.declare_parameter(
            "ok_ratio_threshold", DEFAULT_OK_RATIO_THRESHOLD,
            ParameterDescriptor(description="Match ratio to confirm OK state"))
        self.declare_parameter(
            "pose_timeout", DEFAULT_POSE_TIMEOUT,
            ParameterDescriptor(description="Seconds without pose before declaring LOST"))
        self.declare_parameter(
            "window_size", DEFAULT_WINDOW_SIZE,
            ParameterDescriptor(description="Rolling window size for state inference"))
        self.declare_parameter(
            "publish_rate", DEFAULT_PUBLISH_RATE,
            ParameterDescriptor(description="State publish rate in Hz"))

        # ----------------------------------------------------------------
        # Read parameters
        # ----------------------------------------------------------------
        self.lost_feat_thresh  = self.get_parameter("lost_feature_threshold").value
        self.lost_ratio_thresh = self.get_parameter("lost_ratio_threshold").value
        self.reloc_feat_thresh = self.get_parameter("reloc_feature_threshold").value
        self.ok_feat_thresh    = self.get_parameter("ok_feature_threshold").value
        self.ok_ratio_thresh   = self.get_parameter("ok_ratio_threshold").value
        self.pose_timeout      = self.get_parameter("pose_timeout").value
        self.window_size       = self.get_parameter("window_size").value
        self.publish_rate      = self.get_parameter("publish_rate").value

        # ----------------------------------------------------------------
        # Publishers
        # ----------------------------------------------------------------
        self.state_pub = self.create_publisher(
            String, "/slam/tracking_state", 10)
        self.log_pub   = self.create_publisher(
            String, "/slam/state_log",      10)

        # ----------------------------------------------------------------
        # Subscribers
        # ----------------------------------------------------------------
        self.feat_sub  = self.create_subscription(
            Int32,        "/slam/feature_count", self._on_feature_count, 10)
        self.ratio_sub = self.create_subscription(
            Float32,      "/slam/match_ratio",   self._on_match_ratio,   10)
        self.pose_sub  = self.create_subscription(
            PoseStamped,  "/slam/camera_pose",   self._on_pose,          10)

        # ----------------------------------------------------------------
        # Internal state
        # ----------------------------------------------------------------
        self._state              = STATE_INITIALIZING
        self._prev_state         = None
        self._feature_count      = 0
        self._match_ratio        = 0.0
        self._last_pose_time     = 0.0
        self._start_time         = time.monotonic()
        self._state_entered_time = time.monotonic()

        # Rolling windows for stable inference
        self._feature_window     = deque(maxlen=self.window_size)
        self._ratio_window       = deque(maxlen=self.window_size)

        # State transition log
        self._transition_log     = []
        self._transition_count   = 0

        # ----------------------------------------------------------------
        # Timer
        # ----------------------------------------------------------------
        period = 1.0 / self.publish_rate
        self.timer = self.create_timer(period, self._update_and_publish)

        self.get_logger().info(
            f"\n========== SLAM STATE MONITOR ==========\n"
            f"  Lost thresholds  : feat<{self.lost_feat_thresh} OR ratio<{self.lost_ratio_thresh}\n"
            f"  OK thresholds    : feat>{self.ok_feat_thresh} AND ratio>{self.ok_ratio_thresh}\n"
            f"  Reloc threshold  : feat>{self.reloc_feat_thresh}\n"
            f"  Pose timeout     : {self.pose_timeout}s\n"
            f"  Window size      : {self.window_size} frames\n"
            f"=========================================\n"
        )

    # ====================================================================
    # Subscriber callbacks
    # ====================================================================

    def _on_feature_count(self, msg: Int32):
        self._feature_count = msg.data
        self._feature_window.append(msg.data)

    def _on_match_ratio(self, msg: Float32):
        self._match_ratio = msg.data
        self._ratio_window.append(msg.data)

    def _on_pose(self, msg: PoseStamped):
        self._last_pose_time = time.monotonic()

    # ====================================================================
    # Timer callback
    # ====================================================================

    def _update_and_publish(self):
        """
        Infers current tracking state, handles transitions,
        publishes state string and log.
        """
        new_state = self._infer_state()
        self._handle_transition(new_state)

        # Publish state
        state_msg      = String()
        state_msg.data = self._state
        self.state_pub.publish(state_msg)

    # ====================================================================
    # State inference
    # ====================================================================

    def _infer_state(self) -> str:
        """
        Infers tracking state from observable signals using
        rolling window averages for stability.

        Rolling averages prevent single-frame noise from causing
        rapid state flickering — a single dark frame shouldn't
        trigger LOST if the previous 9 frames were healthy.

        Returns:
            State string — one of OK/LOST/RELOCALIZATION/INITIALIZING
        """
        now = time.monotonic()

        # Not enough data yet
        if len(self._feature_window) < 3:
            return STATE_INITIALIZING

        # Compute rolling averages
        avg_features = sum(self._feature_window) / len(self._feature_window)
        avg_ratio    = (
            sum(self._ratio_window) / len(self._ratio_window)
            if self._ratio_window else 0.0
        )

        # Pose timeout check — pose went silent
        pose_age = now - self._last_pose_time if self._last_pose_time > 0 else float("inf")
        pose_live = pose_age < self.pose_timeout

        # ---- State machine transitions ----

        if self._state == STATE_INITIALIZING:
            if (avg_features >= self.ok_feat_thresh and
                    avg_ratio >= self.ok_ratio_thresh and
                    pose_live):
                return STATE_OK
            return STATE_INITIALIZING

        elif self._state == STATE_OK:
            if not pose_live:
                return STATE_LOST
            if (avg_features < self.lost_feat_thresh or
                    avg_ratio < self.lost_ratio_thresh):
                return STATE_LOST
            return STATE_OK

        elif self._state == STATE_LOST:
            if avg_features >= self.reloc_feat_thresh:
                return STATE_RELOC
            return STATE_LOST

        elif self._state == STATE_RELOC:
            if (avg_features >= self.ok_feat_thresh and
                    avg_ratio >= self.ok_ratio_thresh and
                    pose_live):
                return STATE_OK
            if avg_features < self.lost_feat_thresh:
                return STATE_LOST
            return STATE_RELOC

        return self._state

    # ====================================================================
    # Transition handling
    # ====================================================================

    def _handle_transition(self, new_state: str):
        """
        Handles state transitions — logs the event, updates internal
        state, publishes transition log entry.

        Args:
            new_state : newly inferred state string
        """
        if new_state == self._state:
            return

        now       = time.monotonic()
        elapsed   = now - self._state_entered_time
        uptime    = now - self._start_time

        # Log the transition
        transition = {
            "from":          self._state,
            "to":            new_state,
            "duration_s":    round(elapsed, 2),
            "uptime_s":      round(uptime, 2),
            "features":      self._feature_count,
            "match_ratio":   round(self._match_ratio, 3),
            "count":         self._transition_count,
        }
        self._transition_log.append(transition)
        self._transition_count += 1

        # Log level depends on transition severity
        if new_state == STATE_LOST:
            self.get_logger().warn(
                f"Tracking LOST after {elapsed:.1f}s in OK state | "
                f"Features: {self._feature_count} | "
                f"Match ratio: {self._match_ratio:.2f}\n"
                "Hold camera still or improve scene texture."
            )
        elif new_state == STATE_OK and self._state in (STATE_LOST, STATE_RELOC):
            self.get_logger().info(
                f"Tracking RECOVERED ({self._state} → OK) | "
                f"Lost for {elapsed:.1f}s | "
                f"Features: {self._feature_count}"
            )
        elif new_state == STATE_RELOC:
            self.get_logger().info(
                f"Relocalization attempt started | "
                f"Features: {self._feature_count}"
            )
        elif new_state == STATE_OK and self._state == STATE_INITIALIZING:
            self.get_logger().info(
                f"SLAM initialized successfully | "
                f"Features: {self._feature_count} | "
                f"Match ratio: {self._match_ratio:.2f}"
            )

        # Update state
        self._prev_state         = self._state
        self._state              = new_state
        self._state_entered_time = now

        # Publish transition log as JSON
        log_msg      = String()
        log_msg.data = json.dumps(transition)
        self.log_pub.publish(log_msg)

    # ====================================================================
    # Cleanup
    # ====================================================================

    def destroy_node(self):
        """Prints session summary on shutdown."""
        total_time = time.monotonic() - self._start_time

        if self._transition_log:
            lost_events = [t for t in self._transition_log if t["to"] == STATE_LOST]
            reloc_events = [t for t in self._transition_log if t["to"] == STATE_RELOC]
            ok_events = [t for t in self._transition_log if t["to"] == STATE_OK]

            self.get_logger().info(
                f"\n========== SESSION SUMMARY ==========\n"
                f"  Total uptime      : {total_time:.1f}s\n"
                f"  Total transitions : {self._transition_count}\n"
                f"  Tracking lost     : {len(lost_events)} times\n"
                f"  Relocalization    : {len(reloc_events)} attempts\n"
                f"  Recovery          : {len(ok_events) - 1} times\n"
                f"=====================================\n"
            )

        super().destroy_node()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(args=None):
    rclpy.init(args=args)
    node = SlamStateMonitor()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Shutdown requested — stopping slam_state_monitor.")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()