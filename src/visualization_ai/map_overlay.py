"""
map_overlay.py — Module D1, Visualization & AI
================================================
Owner:   Yashvardhan

Purpose:
  Subscribes to the 2D occupancy grid and the camera trajectory,
  draws the trajectory path on top of the map image, and publishes
  the combined image for display in RViz2.

  This produces the most visually meaningful output of the entire
  project — a top-down 2D floor map with the camera's path drawn
  on it, showing exactly where SLAM has explored.

Subscribes to:
  /map/occupancy_grid  (nav_msgs/OccupancyGrid)  — 2D floor map
  /slam/trajectory     (nav_msgs/Path)           — camera path history
  /slam/camera_pose    (geometry_msgs/PoseStamped) — current camera position

Publishes:
  /viz/map_overlay     (sensor_msgs/Image)       — map + trajectory image

Usage:
  ros2 run visualization_ai map_overlay
  ros2 run visualization_ai map_overlay --ros-args -p trajectory_color_r:=0
"""

import numpy as np
import cv2
import rclpy
from rclpy.node import Node
from rcl_interfaces.msg import ParameterDescriptor

from nav_msgs.msg import OccupancyGrid, Path
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import Image
from cv_bridge import CvBridge


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEFAULT_PUBLISH_RATE        = 2.0    # Hz
DEFAULT_TRAJECTORY_COLOR_R  = 0
DEFAULT_TRAJECTORY_COLOR_G  = 200
DEFAULT_TRAJECTORY_COLOR_B  = 0      # green trajectory by default
DEFAULT_POSE_COLOR_R        = 0
DEFAULT_POSE_COLOR_G        = 0
DEFAULT_POSE_COLOR_B        = 255    # blue dot for current position
DEFAULT_TRAJECTORY_THICKNESS = 2
DEFAULT_POSE_RADIUS         = 5
DEFAULT_SCALE               = 2      # pixel scale multiplier for readability

# Occupancy grid color mapping (BGR)
COLOR_FREE     = (240, 240, 240)   # light gray — free space
COLOR_OCCUPIED = (40,  40,  40)    # dark gray  — walls/obstacles
COLOR_UNKNOWN  = (128, 128, 128)   # mid gray   — unknown


class MapOverlay(Node):
    """
    Renders the 2D occupancy grid as an image and draws the
    camera trajectory on top of it.

    Color scheme:
      Light gray  — free space
      Dark gray   — walls and obstacles
      Mid gray    — unknown/unmapped areas
      Green line  — camera trajectory history
      Blue dot    — current camera position
      Red dot     — trajectory start point
    """

    def __init__(self):
        super().__init__("map_overlay")

        # ----------------------------------------------------------------
        # Declare parameters
        # ----------------------------------------------------------------
        self.declare_parameter(
            "publish_rate", DEFAULT_PUBLISH_RATE,
            ParameterDescriptor(description="Overlay image publish rate in Hz"))
        self.declare_parameter(
            "trajectory_color_r", DEFAULT_TRAJECTORY_COLOR_R,
            ParameterDescriptor(description="Trajectory line red channel (0-255)"))
        self.declare_parameter(
            "trajectory_color_g", DEFAULT_TRAJECTORY_COLOR_G,
            ParameterDescriptor(description="Trajectory line green channel (0-255)"))
        self.declare_parameter(
            "trajectory_color_b", DEFAULT_TRAJECTORY_COLOR_B,
            ParameterDescriptor(description="Trajectory line blue channel (0-255)"))
        self.declare_parameter(
            "trajectory_thickness", DEFAULT_TRAJECTORY_THICKNESS,
            ParameterDescriptor(description="Trajectory line thickness in pixels"))
        self.declare_parameter(
            "pose_radius", DEFAULT_POSE_RADIUS,
            ParameterDescriptor(description="Current pose dot radius in pixels"))
        self.declare_parameter(
            "scale", DEFAULT_SCALE,
            ParameterDescriptor(description="Image scale multiplier for readability"))

        # ----------------------------------------------------------------
        # Read parameters
        # ----------------------------------------------------------------
        self.publish_rate   = self.get_parameter("publish_rate").value
        self.traj_color     = (
            self.get_parameter("trajectory_color_b").value,
            self.get_parameter("trajectory_color_g").value,
            self.get_parameter("trajectory_color_r").value,
        )  # OpenCV uses BGR
        self.traj_thickness = self.get_parameter("trajectory_thickness").value
        self.pose_radius    = self.get_parameter("pose_radius").value
        self.scale          = max(1, self.get_parameter("scale").value)

        # ----------------------------------------------------------------
        # Publishers
        # ----------------------------------------------------------------
        self.overlay_pub = self.create_publisher(
            Image, "/viz/map_overlay", 10)

        # ----------------------------------------------------------------
        # Subscribers
        # ----------------------------------------------------------------
        self.grid_sub = self.create_subscription(
            OccupancyGrid, "/map/occupancy_grid",
            self._on_occupancy_grid, 10)
        self.traj_sub = self.create_subscription(
            Path, "/slam/trajectory",
            self._on_trajectory, 10)
        self.pose_sub = self.create_subscription(
            PoseStamped, "/slam/camera_pose",
            self._on_pose, 10)

        # ----------------------------------------------------------------
        # Internal state
        # ----------------------------------------------------------------
        self.bridge          = CvBridge()
        self._latest_grid    = None
        self._latest_traj    = None
        self._current_pose   = None
        self._render_count   = 0

        # ----------------------------------------------------------------
        # Timer
        # ----------------------------------------------------------------
        period = 1.0 / self.publish_rate
        self.timer = self.create_timer(period, self._render_and_publish)

        self.get_logger().info(
            f"\n========== MAP OVERLAY ==========\n"
            f"  Publish rate  : {self.publish_rate} Hz\n"
            f"  Trajectory    : BGR{self.traj_color}, thickness {self.traj_thickness}px\n"
            f"  Scale         : {self.scale}x\n"
            f"==================================\n"
        )

    # ====================================================================
    # Subscriber callbacks
    # ====================================================================

    def _on_occupancy_grid(self, msg: OccupancyGrid):
        self._latest_grid = msg

    def _on_trajectory(self, msg: Path):
        self._latest_traj = msg

    def _on_pose(self, msg: PoseStamped):
        self._current_pose = msg

    # ====================================================================
    # Timer callback — main render loop
    # ====================================================================

    def _render_and_publish(self):
        """
        Called at publish_rate Hz.
        Renders map image, draws trajectory, publishes result.
        """
        if self._latest_grid is None:
            return

        # ---- Render occupancy grid as BGR image ----
        map_image = self._render_grid(self._latest_grid)

        # ---- Draw trajectory on top ----
        if self._latest_traj is not None and len(self._latest_traj.poses) > 0:
            map_image = self._draw_trajectory(map_image, self._latest_traj, self._latest_grid)

        # ---- Draw current camera position ----
        if self._current_pose is not None and self._latest_grid is not None:
            map_image = self._draw_current_pose(map_image, self._current_pose, self._latest_grid)

        # ---- Add info overlay ----
        map_image = self._draw_info_overlay(map_image)

        # ---- Scale up for readability ----
        if self.scale > 1:
            h, w = map_image.shape[:2]
            map_image = cv2.resize(
                map_image,
                (w * self.scale, h * self.scale),
                interpolation=cv2.INTER_NEAREST,
            )

        # ---- Publish ----
        now         = self.get_clock().now().to_msg()
        img_msg     = self.bridge.cv2_to_imgmsg(map_image, encoding="bgr8")
        img_msg.header.stamp    = now
        img_msg.header.frame_id = "map"
        self.overlay_pub.publish(img_msg)

        self._render_count += 1

        if self._render_count % 20 == 1:
            h, w = map_image.shape[:2]
            traj_len = len(self._latest_traj.poses) if self._latest_traj else 0
            self.get_logger().info(
                f"Overlay rendered: {w}x{h}px | "
                f"Trajectory poses: {traj_len}"
            )

    # ====================================================================
    # Rendering functions
    # ====================================================================

    def _render_grid(self, grid_msg: OccupancyGrid) -> np.ndarray:
        """
        Converts nav_msgs/OccupancyGrid to a BGR image.

        Cell value mapping:
          0   (FREE)     → light gray (240, 240, 240)
          100 (OCCUPIED) → dark gray  (40, 40, 40)
          -1  (UNKNOWN)  → mid gray   (128, 128, 128)

        Args:
            grid_msg : OccupancyGrid message

        Returns:
            BGR numpy image array (height x width x 3)
        """
        width  = grid_msg.info.width
        height = grid_msg.info.height
        data   = np.array(grid_msg.data, dtype=np.int8).reshape((height, width))

        image = np.full((height, width, 3), COLOR_UNKNOWN, dtype=np.uint8)
        image[data ==   0] = COLOR_FREE
        image[data == 100] = COLOR_OCCUPIED

        return image

    def _world_to_pixel(
        self,
        world_x: float,
        world_y: float,
        grid_msg: OccupancyGrid,
    ):
        """
        Converts real-world (x, y) coordinates in metres to
        pixel (col, row) coordinates in the grid image.

        Args:
            world_x  : X position in metres (map frame)
            world_y  : Y position in metres (map frame)
            grid_msg : OccupancyGrid message (provides origin + resolution)

        Returns:
            (col, row) pixel tuple, or None if outside grid bounds
        """
        origin_x   = grid_msg.info.origin.position.x
        origin_y   = grid_msg.info.origin.position.y
        resolution = grid_msg.info.resolution
        width      = grid_msg.info.width
        height     = grid_msg.info.height

        col = int((world_x - origin_x) / resolution)
        row = int((world_y - origin_y) / resolution)

        # Check bounds
        if col < 0 or col >= width or row < 0 or row >= height:
            return None

        return (col, row)

    def _draw_trajectory(
        self,
        image: np.ndarray,
        traj: Path,
        grid_msg: OccupancyGrid,
    ) -> np.ndarray:
        """
        Draws the camera trajectory as a polyline on the map image.

        Converts each pose's world position to a pixel coordinate,
        then draws lines connecting consecutive poses.
        Also draws a red dot at the trajectory start point.

        Args:
            image    : BGR map image to draw on
            traj     : nav_msgs/Path containing pose history
            grid_msg : OccupancyGrid for coordinate conversion

        Returns:
            Image with trajectory drawn
        """
        if not traj.poses:
            return image

        # Convert all poses to pixel coordinates
        pixels = []
        for pose_stamped in traj.poses:
            pos = pose_stamped.pose.position
            px  = self._world_to_pixel(pos.x, pos.y, grid_msg)
            if px is not None:
                pixels.append(px)

        if len(pixels) < 2:
            return image

        # Draw trajectory line segments
        for i in range(1, len(pixels)):
            cv2.line(
                image,
                pixels[i - 1],
                pixels[i],
                self.traj_color,
                self.traj_thickness,
                lineType=cv2.LINE_AA,
            )

        # Draw start point as red dot
        cv2.circle(image, pixels[0], self.pose_radius, (0, 0, 200), -1)

        # Label start
        cv2.putText(
            image, "START",
            (pixels[0][0] + 6, pixels[0][1] - 6),
            cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 0, 200), 1,
        )

        return image

    def _draw_current_pose(
        self,
        image: np.ndarray,
        pose_msg: PoseStamped,
        grid_msg: OccupancyGrid,
    ) -> np.ndarray:
        """
        Draws the current camera position as a blue filled circle
        with a direction arrow showing camera orientation.

        Args:
            image    : BGR map image to draw on
            pose_msg : Current PoseStamped
            grid_msg : OccupancyGrid for coordinate conversion

        Returns:
            Image with current pose drawn
        """
        pos = pose_msg.pose.position
        px  = self._world_to_pixel(pos.x, pos.y, grid_msg)

        if px is None:
            return image

        # Draw filled circle for current position
        cv2.circle(image, px, self.pose_radius, (200, 0, 0), -1)

        # Draw direction arrow from quaternion yaw
        q   = pose_msg.pose.orientation
        yaw = self._quaternion_to_yaw(q.w, q.x, q.y, q.z)

        arrow_length = 12
        end_x = int(px[0] + arrow_length * np.cos(yaw))
        end_y = int(px[1] + arrow_length * np.sin(yaw))

        # Clamp arrow endpoint to image bounds
        h, w  = image.shape[:2]
        end_x = max(0, min(w - 1, end_x))
        end_y = max(0, min(h - 1, end_y))

        cv2.arrowedLine(
            image, px, (end_x, end_y),
            (200, 0, 0), 1, tipLength=0.4,
        )

        # Label
        cv2.putText(
            image, "CAM",
            (px[0] + 6, px[1] - 6),
            cv2.FONT_HERSHEY_SIMPLEX, 0.3, (200, 0, 0), 1,
        )

        return image

    def _draw_info_overlay(self, image: np.ndarray) -> np.ndarray:
        """
        Draws a small info panel in the top-left corner of the image
        showing map dimensions and trajectory length.

        Args:
            image : BGR image

        Returns:
            Image with info panel drawn
        """
        traj_len   = len(self._latest_traj.poses) if self._latest_traj else 0
        grid_w     = self._latest_grid.info.width      if self._latest_grid else 0
        grid_h     = self._latest_grid.info.height     if self._latest_grid else 0
        resolution = self._latest_grid.info.resolution if self._latest_grid else 0

        # Semi-transparent black background for text
        overlay    = image.copy()
        cv2.rectangle(overlay, (0, 0), (160, 52), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.5, image, 0.5, 0, image)

        lines = [
            f"Map: {grid_w}x{grid_h} @ {resolution:.2f}m",
            f"Trajectory: {traj_len} poses",
        ]

        for i, line in enumerate(lines):
            cv2.putText(
                image, line,
                (4, 14 + i * 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (220, 220, 220),
                1,
            )

        return image

    # ====================================================================
    # Geometry helpers
    # ====================================================================

    def _quaternion_to_yaw(
        self, w: float, x: float, y: float, z: float
    ) -> float:
        """
        Extracts yaw angle from quaternion.
        Yaw is rotation around Z axis — the heading in the XY plane.

        Args:
            w, x, y, z : quaternion components

        Returns:
            Yaw angle in radians
        """
        siny_cosp = 2.0 * (w * z + x * y)
        cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
        return float(np.arctan2(siny_cosp, cosy_cosp))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(args=None):
    rclpy.init(args=args)
    node = MapOverlay()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Shutdown requested — stopping map_overlay.")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()