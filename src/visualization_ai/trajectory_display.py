"""
trajectory_display.py — Module D1, Visualization & AI
=======================================================
Owner:   Yashvardhan

Purpose:
  Subscribes to individual camera poses from slam_node.py,
  accumulates them into a full trajectory history, and publishes
  the complete path as nav_msgs/Path for RViz2 to display.

  Also broadcasts the camera pose as a TF2 transform so RViz2
  can correctly place all other displays (point cloud, map)
  relative to the camera.

  Publishes system status metrics — FPS, tracking state,
  keyframe count, map point count — aggregated from all
  SLAM topics into one place.

Subscribes to:
  /slam/camera_pose      (geometry_msgs/PoseStamped) — from slam_node
  /slam/tracking_state   (std_msgs/String)           — from slam_state_monitor
  /slam/keyframe_count   (std_msgs/Int32)            — from keyframe_monitor
  /slam/tracking_health  (std_msgs/Float32)          — from AI detector
  /map/occupancy_grid    (nav_msgs/OccupancyGrid)    — from occupancy_grid_pub

Publishes:
  /slam/trajectory       (nav_msgs/Path)             — full camera path
  /viz/status            (std_msgs/String)           — JSON system status

Usage:
  ros2 run visualization_ai trajectory_display
  ros2 run visualization_ai trajectory_display --ros-args -p max_poses:=500
"""

import json
import math
import time

import rclpy
from rclpy.node import Node
from rcl_interfaces.msg import ParameterDescriptor

from geometry_msgs.msg import PoseStamped, TransformStamped
from nav_msgs.msg import Path, OccupancyGrid
from std_msgs.msg import String, Int32, Float32

try:
    from tf2_ros import TransformBroadcaster
    TF2_AVAILABLE = True
except ImportError:
    TF2_AVAILABLE = False


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEFAULT_MAX_POSES        = 1000    # maximum poses to keep in trajectory history
DEFAULT_MIN_POSE_DIST    = 0.02    # metres — minimum distance between stored poses
DEFAULT_FRAME_ID         = "map"
DEFAULT_CHILD_FRAME_ID   = "camera"
DEFAULT_PUBLISH_RATE     = 5.0     # Hz — trajectory publish rate
DEFAULT_STATUS_RATE      = 2.0     # Hz — status publish rate


class TrajectoryDisplay(Node):
    """
    Builds and publishes the camera trajectory as nav_msgs/Path.

    Key behaviours:
      - Accumulates poses into a history list
      - Filters out poses too close to the previous one (reduces noise)
      - Caps history at max_poses to prevent memory growth
      - Broadcasts camera pose as TF2 transform for RViz2
      - Publishes aggregated system status as JSON string
    """

    def __init__(self):
        super().__init__("trajectory_display")

        # ----------------------------------------------------------------
        # Declare parameters
        # ----------------------------------------------------------------
        self.declare_parameter(
            "max_poses", DEFAULT_MAX_POSES,
            ParameterDescriptor(description="Maximum number of poses to keep in trajectory"))
        self.declare_parameter(
            "min_pose_dist", DEFAULT_MIN_POSE_DIST,
            ParameterDescriptor(description="Minimum distance between stored poses in metres"))
        self.declare_parameter(
            "frame_id", DEFAULT_FRAME_ID,
            ParameterDescriptor(description="Fixed TF frame for trajectory"))
        self.declare_parameter(
            "child_frame_id", DEFAULT_CHILD_FRAME_ID,
            ParameterDescriptor(description="Camera TF frame ID"))
        self.declare_parameter(
            "publish_rate", DEFAULT_PUBLISH_RATE,
            ParameterDescriptor(description="Trajectory publish rate in Hz"))
        self.declare_parameter(
            "status_rate", DEFAULT_STATUS_RATE,
            ParameterDescriptor(description="Status publish rate in Hz"))

        # ----------------------------------------------------------------
        # Read parameters
        # ----------------------------------------------------------------
        self.max_poses       = self.get_parameter("max_poses").value
        self.min_pose_dist   = self.get_parameter("min_pose_dist").value
        self.frame_id        = self.get_parameter("frame_id").value
        self.child_frame_id  = self.get_parameter("child_frame_id").value
        self.publish_rate    = self.get_parameter("publish_rate").value
        self.status_rate     = self.get_parameter("status_rate").value

        # ----------------------------------------------------------------
        # Publishers
        # ----------------------------------------------------------------
        self.trajectory_pub = self.create_publisher(
            Path,   "/slam/trajectory", 10)
        self.status_pub     = self.create_publisher(
            String, "/viz/status",      10)

        # ----------------------------------------------------------------
        # TF2 broadcaster
        # ----------------------------------------------------------------
        if TF2_AVAILABLE:
            self.tf_broadcaster = TransformBroadcaster(self)
        else:
            self.tf_broadcaster = None
            self.get_logger().warn(
                "tf2_ros not available — TF transforms will not be broadcast. "
                "Install with: sudo apt install ros-humble-tf2-ros"
            )

        # ----------------------------------------------------------------
        # Subscribers
        # ----------------------------------------------------------------
        self.pose_sub = self.create_subscription(
            PoseStamped, "/slam/camera_pose",
            self._on_pose, 10)
        self.state_sub = self.create_subscription(
            String, "/slam/tracking_state",
            self._on_tracking_state, 10)
        self.kf_sub = self.create_subscription(
            Int32, "/slam/keyframe_count",
            self._on_keyframe_count, 10)
        self.health_sub = self.create_subscription(
            Float32, "/slam/tracking_health",
            self._on_tracking_health, 10)
        self.grid_sub = self.create_subscription(
            OccupancyGrid, "/map/occupancy_grid",
            self._on_occupancy_grid, 10)

        # ----------------------------------------------------------------
        # Internal state
        # ----------------------------------------------------------------
        self._pose_history     = []      # list of PoseStamped
        self._tracking_state   = "INITIALIZING"
        self._keyframe_count   = 0
        self._tracking_health  = 1.0
        self._map_width        = 0
        self._map_height       = 0
        self._map_resolution   = 0.0
        self._last_pose_pos    = None    # (x, y, z) of last stored pose
        self._pose_count       = 0       # total poses received
        self._start_time       = time.monotonic()

        # FPS tracking
        self._pose_timestamps  = []      # rolling window for FPS calc

        # ----------------------------------------------------------------
        # Timers
        # ----------------------------------------------------------------
        traj_period   = 1.0 / self.publish_rate
        status_period = 1.0 / self.status_rate
        self.traj_timer   = self.create_timer(traj_period,   self._publish_trajectory)
        self.status_timer = self.create_timer(status_period, self._publish_status)

        self.get_logger().info(
            f"\n========== TRAJECTORY DISPLAY ==========\n"
            f"  Max poses      : {self.max_poses}\n"
            f"  Min pose dist  : {self.min_pose_dist}m\n"
            f"  Traj rate      : {self.publish_rate} Hz\n"
            f"  Status rate    : {self.status_rate} Hz\n"
            f"  TF2 available  : {TF2_AVAILABLE}\n"
            f"=========================================\n"
        )

    # ====================================================================
    # Subscriber callbacks
    # ====================================================================

    def _on_pose(self, msg: PoseStamped):
        """
        Receives a new camera pose from slam_node.
        Filters it for minimum distance from last stored pose,
        appends to history, broadcasts TF2 transform.
        """
        self._pose_count += 1
        self._update_fps()

        pos = msg.pose.position
        new_pos = (pos.x, pos.y, pos.z)

        # ---- Distance filter — skip if too close to last pose ----
        if self._last_pose_pos is not None:
            dist = math.sqrt(
                (new_pos[0] - self._last_pose_pos[0]) ** 2 +
                (new_pos[1] - self._last_pose_pos[1]) ** 2 +
                (new_pos[2] - self._last_pose_pos[2]) ** 2
            )
            if dist < self.min_pose_dist:
                return   # pose too close — skip to reduce clutter

        # ---- Only store poses when tracking is healthy ----
        if self._tracking_state == "LOST":
            return

        # ---- Append to history ----
        self._pose_history.append(msg)
        self._last_pose_pos = new_pos

        # ---- Cap history size ----
        if len(self._pose_history) > self.max_poses:
            self._pose_history.pop(0)

        # ---- Broadcast TF2 transform ----
        self._broadcast_tf(msg)

    def _on_tracking_state(self, msg: String):
        """Updates tracking state. Logs state transitions."""
        new_state = msg.data
        if new_state != self._tracking_state:
            self.get_logger().info(
                f"Tracking state: {self._tracking_state} → {new_state}"
            )
            self._tracking_state = new_state

    def _on_keyframe_count(self, msg: Int32):
        self._keyframe_count = msg.data

    def _on_tracking_health(self, msg: Float32):
        self._tracking_health = msg.data

        # Warn when health drops below threshold
        if msg.data < 0.3:
            self.get_logger().warn(
                f"Tracking health LOW: {msg.data:.2f} — "
                "consider slowing camera movement or improving lighting."
            )

    def _on_occupancy_grid(self, msg: OccupancyGrid):
        """Stores map metadata for status reporting."""
        self._map_width      = msg.info.width
        self._map_height     = msg.info.height
        self._map_resolution = msg.info.resolution

    # ====================================================================
    # TF2 broadcast
    # ====================================================================

    def _broadcast_tf(self, pose_msg: PoseStamped):
        """
        Broadcasts camera pose as a TF2 transform: map → camera.

        This allows RViz2 to correctly position the camera frame
        relative to the map frame, and lets other nodes query
        the camera's location in the world via TF2 lookups.

        Args:
            pose_msg : PoseStamped containing current camera pose
        """
        if self.tf_broadcaster is None:
            return

        t                           = TransformStamped()
        t.header.stamp              = pose_msg.header.stamp
        t.header.frame_id           = self.frame_id
        t.child_frame_id            = self.child_frame_id

        t.transform.translation.x   = pose_msg.pose.position.x
        t.transform.translation.y   = pose_msg.pose.position.y
        t.transform.translation.z   = pose_msg.pose.position.z
        t.transform.rotation.w      = pose_msg.pose.orientation.w
        t.transform.rotation.x      = pose_msg.pose.orientation.x
        t.transform.rotation.y      = pose_msg.pose.orientation.y
        t.transform.rotation.z      = pose_msg.pose.orientation.z

        self.tf_broadcaster.sendTransform(t)

    # ====================================================================
    # Trajectory publisher
    # ====================================================================

    def _publish_trajectory(self):
        """
        Builds and publishes nav_msgs/Path from pose history.
        Called at publish_rate Hz.
        """
        if not self._pose_history:
            return

        path                 = Path()
        path.header.stamp    = self.get_clock().now().to_msg()
        path.header.frame_id = self.frame_id
        path.poses           = self._pose_history

        self.trajectory_pub.publish(path)

    # ====================================================================
    # Status publisher
    # ====================================================================

    def _publish_status(self):
        """
        Publishes aggregated system status as a JSON string.
        Consumed by dashboard_node.py for display.

        Status includes:
          - Tracking state and health score
          - SLAM FPS (computed from pose arrival rate)
          - Trajectory length
          - Keyframe count
          - Map dimensions
          - System uptime
        """
        uptime = time.monotonic() - self._start_time

        status = {
            "tracking_state":  self._tracking_state,
            "tracking_health": round(self._tracking_health, 3),
            "slam_fps":        round(self._compute_fps(), 1),
            "trajectory_len":  len(self._pose_history),
            "total_poses":     self._pose_count,
            "keyframe_count":  self._keyframe_count,
            "map_width_cells": self._map_width,
            "map_height_cells": self._map_height,
            "map_resolution":  round(self._map_resolution, 3),
            "map_area_m2":     round(
                self._map_width * self._map_height * self._map_resolution ** 2, 2
            ) if self._map_resolution > 0 else 0.0,
            "uptime_s":        round(uptime, 1),
        }

        msg      = String()
        msg.data = json.dumps(status)
        self.status_pub.publish(msg)

    # ====================================================================
    # FPS computation
    # ====================================================================

    def _update_fps(self):
        """Appends current timestamp to rolling FPS window."""
        now = time.monotonic()
        self._pose_timestamps.append(now)
        # Keep only last 30 timestamps
        if len(self._pose_timestamps) > 30:
            self._pose_timestamps.pop(0)

    def _compute_fps(self) -> float:
        """
        Computes actual SLAM FPS from rolling pose timestamp window.

        Returns:
            Actual frames per second as float, 0.0 if insufficient data
        """
        if len(self._pose_timestamps) < 2:
            return 0.0
        elapsed = self._pose_timestamps[-1] - self._pose_timestamps[0]
        if elapsed <= 0:
            return 0.0
        return (len(self._pose_timestamps) - 1) / elapsed


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(args=None):
    rclpy.init(args=args)
    node = TrajectoryDisplay()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Shutdown requested — stopping trajectory_display.")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()