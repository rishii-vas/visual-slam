"""
dashboard_node.py — Module D1, Visualization & AI
===================================================
Owner:   Yashvardhan

Purpose:
  Aggregates system status from all modules and prints a live
  terminal dashboard showing the health of the entire SLAM pipeline.

  This is the single place where you can see everything at once:
    - Whether each node is alive and publishing
    - SLAM tracking state and health score
    - FPS, keyframe count, map point count
    - Map coverage and dimensions
    - Any active warnings or errors

  Also acts as an integration health check — if a node goes silent
  the dashboard immediately flags it, making integration debugging
  much faster.

Subscribes to:
  /viz/status            (std_msgs/String)           — JSON from trajectory_display
  /slam/tracking_state   (std_msgs/String)           — tracking state
  /slam/tracking_health  (std_msgs/Float32)          — AI health score
  /slam/feature_count    (std_msgs/Int32)            — ORB feature count
  /slam/match_ratio      (std_msgs/Float32)          — feature match ratio
  /slam/keyframe_count   (std_msgs/Int32)            — keyframe count
  /camera/image_raw      (sensor_msgs/Image)         — camera feed (for FPS check)
  /map/occupancy_grid    (nav_msgs/OccupancyGrid)    — map (for coverage)
  /viz/map_overlay       (sensor_msgs/Image)         — overlay (liveness check)

Publishes:
  nothing — terminal output only

Usage:
  ros2 run visualization_ai dashboard_node
"""

import json
import time
import os
import sys

import rclpy
from rclpy.node import Node
from rcl_interfaces.msg import ParameterDescriptor

from std_msgs.msg import String, Int32, Float32
from sensor_msgs.msg import Image
from nav_msgs.msg import OccupancyGrid


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEFAULT_REFRESH_RATE     = 1.0     # Hz — dashboard refresh rate
DEFAULT_TIMEOUT          = 3.0     # seconds — topic considered dead after this
DEFAULT_WARN_FPS         = 10.0    # FPS below this triggers a warning
DEFAULT_WARN_HEALTH      = 0.4     # health below this triggers a warning
DEFAULT_WARN_FEATURES    = 200     # feature count below this triggers a warning


class DashboardNode(Node):
    """
    Live terminal dashboard for the Visual SLAM pipeline.

    Monitors all topics defined in the frozen contract and
    prints a formatted status panel at a fixed refresh rate.

    Topic liveness is tracked by recording the last time each
    topic received a message. Any topic silent for more than
    DEFAULT_TIMEOUT seconds is flagged as DEAD.
    """

    def __init__(self):
        super().__init__("dashboard_node")

        # ----------------------------------------------------------------
        # Declare parameters
        # ----------------------------------------------------------------
        self.declare_parameter(
            "refresh_rate", DEFAULT_REFRESH_RATE,
            ParameterDescriptor(description="Dashboard refresh rate in Hz"))
        self.declare_parameter(
            "timeout", DEFAULT_TIMEOUT,
            ParameterDescriptor(description="Seconds before a topic is considered dead"))
        self.declare_parameter(
            "warn_fps", DEFAULT_WARN_FPS,
            ParameterDescriptor(description="FPS below this value triggers a warning"))
        self.declare_parameter(
            "warn_health", DEFAULT_WARN_HEALTH,
            ParameterDescriptor(description="Tracking health below this triggers a warning"))
        self.declare_parameter(
            "warn_features", DEFAULT_WARN_FEATURES,
            ParameterDescriptor(description="Feature count below this triggers a warning"))

        # ----------------------------------------------------------------
        # Read parameters
        # ----------------------------------------------------------------
        self.refresh_rate  = self.get_parameter("refresh_rate").value
        self.timeout       = self.get_parameter("timeout").value
        self.warn_fps      = self.get_parameter("warn_fps").value
        self.warn_health   = self.get_parameter("warn_health").value
        self.warn_features = self.get_parameter("warn_features").value

        # ----------------------------------------------------------------
        # Subscribers
        # ----------------------------------------------------------------
        self.create_subscription(
            String, "/viz/status", self._on_status, 10)
        self.create_subscription(
            String, "/slam/tracking_state", self._on_tracking_state, 10)
        self.create_subscription(
            Float32, "/slam/tracking_health", self._on_tracking_health, 10)
        self.create_subscription(
            Int32, "/slam/feature_count", self._on_feature_count, 10)
        self.create_subscription(
            Float32, "/slam/match_ratio", self._on_match_ratio, 10)
        self.create_subscription(
            Int32, "/slam/keyframe_count", self._on_keyframe_count, 10)
        self.create_subscription(
            Image, "/camera/image_raw", self._on_camera_image, 10)
        self.create_subscription(
            OccupancyGrid, "/map/occupancy_grid", self._on_occupancy_grid, 10)
        self.create_subscription(
            Image, "/viz/map_overlay", self._on_map_overlay, 10)

        # ----------------------------------------------------------------
        # Internal state — data values
        # ----------------------------------------------------------------
        self._status_json      = {}
        self._tracking_state   = "WAITING"
        self._tracking_health  = 0.0
        self._feature_count    = 0
        self._match_ratio      = 0.0
        self._keyframe_count   = 0
        self._map_width        = 0
        self._map_height       = 0
        self._map_resolution   = 0.0
        self._slam_fps         = 0.0
        self._trajectory_len   = 0
        self._uptime_s         = 0.0
        self._start_time       = time.monotonic()

        # Camera FPS tracking
        self._cam_timestamps   = []

        # ----------------------------------------------------------------
        # Topic liveness tracking
        # last time each topic received a message
        # ----------------------------------------------------------------
        self._last_seen = {
            "/camera/image_raw":    0.0,
            "/slam/camera_pose":    0.0,
            "/slam/map_points":     0.0,
            "/slam/tracking_state": 0.0,
            "/map/occupancy_grid":  0.0,
            "/viz/map_overlay":     0.0,
        }

        # ----------------------------------------------------------------
        # Warnings accumulator — cleared each refresh cycle
        # ----------------------------------------------------------------
        self._warnings = []

        # ----------------------------------------------------------------
        # Timer
        # ----------------------------------------------------------------
        period = 1.0 / self.refresh_rate
        self.timer = self.create_timer(period, self._refresh_dashboard)

        self.get_logger().info("dashboard_node started — terminal dashboard active.")

    # ====================================================================
    # Subscriber callbacks
    # ====================================================================

    def _on_status(self, msg: String):
        """Parses JSON status from trajectory_display.py."""
        self._last_seen["/slam/camera_pose"] = time.monotonic()
        try:
            data                  = json.loads(msg.data)
            self._slam_fps        = data.get("slam_fps", 0.0)
            self._trajectory_len  = data.get("trajectory_len", 0)
            self._keyframe_count  = data.get("keyframe_count", self._keyframe_count)
            self._uptime_s        = data.get("uptime_s", 0.0)
            self._status_json     = data
        except json.JSONDecodeError:
            pass

    def _on_tracking_state(self, msg: String):
        self._last_seen["/slam/tracking_state"] = time.monotonic()
        self._tracking_state = msg.data

    def _on_tracking_health(self, msg: Float32):
        self._tracking_health = msg.data

    def _on_feature_count(self, msg: Int32):
        self._feature_count = msg.data

    def _on_match_ratio(self, msg: Float32):
        self._match_ratio = msg.data

    def _on_keyframe_count(self, msg: Int32):
        self._keyframe_count = msg.data

    def _on_camera_image(self, msg: Image):
        """Tracks camera topic liveness and computes camera FPS."""
        now = time.monotonic()
        self._last_seen["/camera/image_raw"] = now
        self._cam_timestamps.append(now)
        if len(self._cam_timestamps) > 30:
            self._cam_timestamps.pop(0)

    def _on_occupancy_grid(self, msg: OccupancyGrid):
        self._last_seen["/map/occupancy_grid"] = now = time.monotonic()
        self._last_seen["/slam/map_points"]    = now
        self._map_width      = msg.info.width
        self._map_height     = msg.info.height
        self._map_resolution = msg.info.resolution

    def _on_map_overlay(self, msg: Image):
        self._last_seen["/viz/map_overlay"] = time.monotonic()

    # ====================================================================
    # FPS helpers
    # ====================================================================

    def _compute_camera_fps(self) -> float:
        if len(self._cam_timestamps) < 2:
            return 0.0
        elapsed = self._cam_timestamps[-1] - self._cam_timestamps[0]
        if elapsed <= 0:
            return 0.0
        return (len(self._cam_timestamps) - 1) / elapsed

    def _topic_age(self, topic: str) -> float:
        """Returns seconds since topic last received a message."""
        last = self._last_seen.get(topic, 0.0)
        if last == 0.0:
            return float("inf")
        return time.monotonic() - last

    def _topic_status(self, topic: str) -> str:
        """Returns LIVE, STALE, or DEAD based on last message time."""
        age = self._topic_age(topic)
        if age == float("inf"):
            return "DEAD   "
        if age > self.timeout:
            return "STALE  "
        return "LIVE   "

    # ====================================================================
    # Warning accumulator
    # ====================================================================

    def _check_warnings(self):
        """Checks all metrics and populates self._warnings list."""
        self._warnings.clear()

        camera_fps = self._compute_camera_fps()
        if camera_fps > 0 and camera_fps < self.warn_fps:
            self._warnings.append(
                f"Camera FPS low: {camera_fps:.1f} (expected ~30)"
            )

        if self._slam_fps > 0 and self._slam_fps < self.warn_fps:
            self._warnings.append(
                f"SLAM FPS low: {self._slam_fps:.1f} — Pi 4 may be overloaded"
            )

        if self._tracking_health > 0 and self._tracking_health < self.warn_health:
            self._warnings.append(
                f"Tracking health low: {self._tracking_health:.2f} — slow down camera"
            )

        if self._feature_count > 0 and self._feature_count < self.warn_features:
            self._warnings.append(
                f"Low feature count: {self._feature_count} — improve lighting or texture"
            )

        if self._tracking_state == "LOST":
            self._warnings.append(
                "TRACKING LOST — stop moving and wait for relocalization"
            )

        if self._tracking_state == "RELOCALIZATION":
            self._warnings.append(
                "Relocalization in progress — hold camera still"
            )

        for topic, _ in self._last_seen.items():
            status = self._topic_status(topic)
            if "DEAD" in status or "STALE" in status:
                self._warnings.append(
                    f"Topic not publishing: {topic}"
                )

    # ====================================================================
    # Dashboard renderer
    # ====================================================================

    def _refresh_dashboard(self):
        """
        Clears terminal and prints the complete dashboard panel.
        Called at refresh_rate Hz.
        """
        self._check_warnings()

        camera_fps  = self._compute_camera_fps()
        uptime      = time.monotonic() - self._start_time
        map_area    = (
            self._map_width * self._map_height * self._map_resolution ** 2
            if self._map_resolution > 0 else 0.0
        )

        # ---- State display helpers ----
        state_symbol = {
            "OK":             "✓  OK",
            "INITIALIZING":   "…  INITIALIZING",
            "LOST":           "✗  LOST",
            "RELOCALIZATION": "⟳  RELOCALIZATION",
            "WAITING":        "?  WAITING",
        }.get(self._tracking_state, self._tracking_state)

        health_bar   = self._make_bar(self._tracking_health, 20)
        match_bar    = self._make_bar(self._match_ratio,     20)

        # ---- Clear terminal ----
        os.system("clear" if os.name == "posix" else "cls")

        # ---- Print dashboard ----
        print("╔══════════════════════════════════════════════════════╗")
        print("║            VISUAL SLAM — LIVE DASHBOARD              ║")
        print("╠══════════════════════════════════════════════════════╣")

        # Uptime
        mins = int(uptime // 60)
        secs = int(uptime % 60)
        print(f"║  Uptime        : {mins:02d}:{secs:02d}                               ║")
        print("╠══════════════════════════════════════════════════════╣")

        # Topic liveness
        print("║  TOPIC STATUS                                        ║")
        for topic, _ in self._last_seen.items():
            status = self._topic_status(topic)
            age    = self._topic_age(topic)
            age_str = f"{age:.1f}s ago" if age != float("inf") else "never"
            short  = topic.ljust(28)[:28]
            print(f"║    {short}  {status}  {age_str:<10}   ║")

        print("╠══════════════════════════════════════════════════════╣")

        # SLAM metrics
        print("║  SLAM METRICS                                        ║")
        print(f"║  Tracking state : {state_symbol:<34} ║")
        print(f"║  Health score   : {health_bar}  {self._tracking_health:.2f}  ║")
        print(f"║  Match ratio    : {match_bar}  {self._match_ratio:.2f}  ║")
        print(f"║  Feature count  : {str(self._feature_count):<34} ║")
        print(f"║  Keyframes      : {str(self._keyframe_count):<34} ║")
        print(f"║  Trajectory len : {str(self._trajectory_len):<34} ║")

        print("╠══════════════════════════════════════════════════════╣")

        # FPS
        print("║  PERFORMANCE                                         ║")
        cam_fps_str  = f"{camera_fps:.1f} Hz" if camera_fps > 0 else "waiting..."
        slam_fps_str = f"{self._slam_fps:.1f} Hz" if self._slam_fps > 0 else "waiting..."
        print(f"║  Camera FPS     : {cam_fps_str:<34} ║")
        print(f"║  SLAM FPS       : {slam_fps_str:<34} ║")

        print("╠══════════════════════════════════════════════════════╣")

        # Map
        print("║  MAP                                                 ║")
        grid_str = (
            f"{self._map_width}x{self._map_height} cells @ {self._map_resolution:.2f}m"
            if self._map_width > 0 else "waiting..."
        )
        area_str = f"{map_area:.1f} m²" if map_area > 0 else "—"
        print(f"║  Grid size      : {grid_str:<34} ║")
        print(f"║  Mapped area    : {area_str:<34} ║")

        print("╠══════════════════════════════════════════════════════╣")

        # Warnings
        if self._warnings:
            print("║  ⚠  WARNINGS                                         ║")
            for w in self._warnings[:4]:   # show max 4 warnings
                short_w = w[:50].ljust(50)
                print(f"║    {short_w}  ║")
        else:
            print("║  ✓  No warnings — pipeline healthy                    ║")

        print("╚══════════════════════════════════════════════════════╝")
        print("  Ctrl+C to stop dashboard_node")

    # ====================================================================
    # Helpers
    # ====================================================================

    def _make_bar(self, value: float, width: int) -> str:
        """
        Creates an ASCII progress bar for a 0.0-1.0 value.

        Args:
            value : float between 0.0 and 1.0
            width : total bar width in characters

        Returns:
            String like [████████░░░░░░░░░░░░]
        """
        value    = max(0.0, min(1.0, value))
        filled   = int(value * width)
        empty    = width - filled
        return f"[{'█' * filled}{'░' * empty}]"


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(args=None):
    rclpy.init(args=args)
    node = DashboardNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Shutdown requested — stopping dashboard_node.")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()