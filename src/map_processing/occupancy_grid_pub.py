"""
occupancy_grid_pub.py — Module C3, Map Processing
===================================================
Owner:   Karthik

Purpose:
  Subscribes to the floor-aligned point cloud from floor_plane_detector.py,
  projects 3D points onto a 2D grid, and publishes a nav_msgs/OccupancyGrid.

  This is the primary deliverable of the entire project —
  the 2D floor map of the room.

  The occupancy grid is the standard ROS 2 map format used by
  every navigation system. When the drone phase begins, the
  autopilot will consume exactly this topic unchanged.

Subscribes to:
  /map/aligned_points    (sensor_msgs/PointCloud2)      — floor-aligned cloud
  /map/floor_plane       (std_msgs/Float32MultiArray)   — floor plane [a,b,c,d]

Publishes:
  /map/occupancy_grid    (nav_msgs/OccupancyGrid)       — final 2D floor map

Cell values:
  0    — free space (confirmed empty)
  100  — occupied (wall or obstacle present)
  -1   — unknown (not yet mapped)

Usage:
  ros2 run map_processing occupancy_grid_pub
  ros2 run map_processing occupancy_grid_pub --ros-args -p resolution:=0.05
"""

import struct

import numpy as np
import cv2
import rclpy
from rclpy.node import Node
from rcl_interfaces.msg import ParameterDescriptor
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Float32MultiArray
from nav_msgs.msg import OccupancyGrid, MapMetaData
from geometry_msgs.msg import Pose


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEFAULT_RESOLUTION       = 0.05   # metres per cell
DEFAULT_MIN_HEIGHT       = 0.1    # metres above floor — ignore floor points
DEFAULT_MAX_HEIGHT       = 2.0    # metres above floor — ignore ceiling points
DEFAULT_GRID_PADDING     = 1.0    # metres of padding around occupied area
DEFAULT_PUBLISH_RATE     = 1.0    # Hz
DEFAULT_MORPH_ITERATIONS = 2      # morphological closing iterations
DEFAULT_FRAME_ID         = "map"

FREE     =   0
OCCUPIED = 100
UNKNOWN  =  -1


class OccupancyGridPublisher(Node):
    """
    Converts a floor-aligned 3D point cloud into a 2D occupancy grid.

    Pipeline:
      1. Receive aligned cloud from floor_plane_detector.py
      2. Filter to wall/obstacle height band
      3. Project points onto XY plane (drop Z)
      4. Rasterize into grid cells
      5. Flood fill interior as FREE
      6. Morphological closing to fill small gaps
      7. Publish as nav_msgs/OccupancyGrid
    """

    def __init__(self):
        super().__init__("occupancy_grid_pub")

        # ----------------------------------------------------------------
        # Declare parameters
        # ----------------------------------------------------------------
        self.declare_parameter(
            "resolution", DEFAULT_RESOLUTION,
            ParameterDescriptor(description="Grid resolution in metres per cell"))
        self.declare_parameter(
            "min_height", DEFAULT_MIN_HEIGHT,
            ParameterDescriptor(description="Minimum point height above floor to include"))
        self.declare_parameter(
            "max_height", DEFAULT_MAX_HEIGHT,
            ParameterDescriptor(description="Maximum point height above floor to include"))
        self.declare_parameter(
            "grid_padding", DEFAULT_GRID_PADDING,
            ParameterDescriptor(description="Padding around occupied area in metres"))
        self.declare_parameter(
            "publish_rate", DEFAULT_PUBLISH_RATE,
            ParameterDescriptor(description="Map publish rate in Hz"))
        self.declare_parameter(
            "morph_iterations", DEFAULT_MORPH_ITERATIONS,
            ParameterDescriptor(description="Morphological closing iterations"))
        self.declare_parameter(
            "frame_id", DEFAULT_FRAME_ID,
            ParameterDescriptor(description="TF frame ID for the map"))

        # ----------------------------------------------------------------
        # Read parameters
        # ----------------------------------------------------------------
        self.resolution       = self.get_parameter("resolution").value
        self.min_height       = self.get_parameter("min_height").value
        self.max_height       = self.get_parameter("max_height").value
        self.grid_padding     = self.get_parameter("grid_padding").value
        self.publish_rate     = self.get_parameter("publish_rate").value
        self.morph_iterations = self.get_parameter("morph_iterations").value
        self.frame_id         = self.get_parameter("frame_id").value

        # ----------------------------------------------------------------
        # Publishers
        # ----------------------------------------------------------------
        self.grid_pub = self.create_publisher(
            OccupancyGrid, "/map/occupancy_grid", 10)

        # ----------------------------------------------------------------
        # Subscribers
        # ----------------------------------------------------------------
        self.cloud_sub = self.create_subscription(
            PointCloud2, "/map/aligned_points", self._on_aligned_points, 10)
        self.plane_sub = self.create_subscription(
            Float32MultiArray, "/map/floor_plane", self._on_floor_plane, 10)

        # ----------------------------------------------------------------
        # Internal state
        # ----------------------------------------------------------------
        self._latest_cloud  = None
        self._floor_plane   = None
        self._publish_count = 0

        # ----------------------------------------------------------------
        # Timer
        # ----------------------------------------------------------------
        period = 1.0 / self.publish_rate
        self.timer = self.create_timer(period, self._build_and_publish)

        self.get_logger().info(
            f"\n========== OCCUPANCY GRID PUBLISHER ==========\n"
            f"  Resolution   : {self.resolution}m per cell\n"
            f"  Height band  : {self.min_height}m to {self.max_height}m\n"
            f"  Grid padding : {self.grid_padding}m\n"
            f"  Publish rate : {self.publish_rate} Hz\n"
            f"  Morph iters  : {self.morph_iterations}\n"
            f"===============================================\n"
        )

    # ====================================================================
    # Subscriber callbacks
    # ====================================================================

    def _on_aligned_points(self, msg: PointCloud2):
        self._latest_cloud = msg

    def _on_floor_plane(self, msg: Float32MultiArray):
        if len(msg.data) == 4:
            self._floor_plane = list(msg.data)

    # ====================================================================
    # Timer callback
    # ====================================================================

    def _build_and_publish(self):
        if self._latest_cloud is None:
            return

        if self._floor_plane is None:
            self.get_logger().warn(
                "Waiting for floor plane — make sure floor_plane_detector is running."
            )
            return

        points = self._pointcloud2_to_numpy(self._latest_cloud)
        if points is None or len(points) < 10:
            return

        # Filter to wall/obstacle height band
        points = self._height_band_filter(points)
        if len(points) < 5:
            self.get_logger().warn(
                f"Too few points in height band "
                f"[{self.min_height}, {self.max_height}]m — no walls visible."
            )
            return

        # Project to 2D
        points_2d = points[:, :2]

        # Build grid
        grid, origin_x, origin_y, width, height = self._build_grid(points_2d)

        # Morphological closing
        grid = self._morphological_closing(grid)

        # Publish
        msg = self._build_occupancy_grid_msg(grid, origin_x, origin_y, width, height)
        self.grid_pub.publish(msg)

        self._publish_count += 1

        if self._publish_count % 10 == 1:
            occupied = int(np.sum(grid == OCCUPIED))
            free     = int(np.sum(grid == FREE))
            unknown  = int(np.sum(grid == UNKNOWN))
            coverage = (occupied + free) / (width * height) * 100
            self.get_logger().info(
                f"Map {width}x{height} cells | "
                f"Occupied: {occupied} | Free: {free} | "
                f"Unknown: {unknown} | Coverage: {coverage:.1f}%"
            )

    # ====================================================================
    # Processing steps
    # ====================================================================

    def _height_band_filter(self, points: np.ndarray) -> np.ndarray:
        """
        Keeps only points in the wall/obstacle height band.
        Removes floor points (too low) and ceiling points (too high).

        Args:
            points : Nx3 numpy array (Z = height above floor after alignment)

        Returns:
            Filtered Nx3 numpy array
        """
        mask = (points[:, 2] >= self.min_height) & \
               (points[:, 2] <= self.max_height)
        return points[mask]

    def _build_grid(self, points_2d: np.ndarray):
        """
        Rasterizes 2D projected points into an occupancy grid.

        Steps:
          1. Compute grid bounds from point extents + padding
          2. Initialize all cells as UNKNOWN
          3. Mark cells containing projected points as OCCUPIED
          4. Flood fill interior from centre as FREE

        Args:
            points_2d : Nx2 numpy array of (X, Y) coordinates

        Returns:
            (grid, origin_x, origin_y, width, height)
        """
        min_x    = float(points_2d[:, 0].min()) - self.grid_padding
        max_x    = float(points_2d[:, 0].max()) + self.grid_padding
        min_y    = float(points_2d[:, 1].min()) - self.grid_padding
        max_y    = float(points_2d[:, 1].max()) + self.grid_padding
        origin_x = min_x
        origin_y = min_y

        width  = max(1, int(np.ceil((max_x - min_x) / self.resolution)))
        height = max(1, int(np.ceil((max_y - min_y) / self.resolution)))

        grid = np.full((height, width), UNKNOWN, dtype=np.int8)

        for x, y in points_2d:
            col = int((x - origin_x) / self.resolution)
            row = int((y - origin_y) / self.resolution)
            col = max(0, min(width  - 1, col))
            row = max(0, min(height - 1, row))
            grid[row, col] = OCCUPIED

        grid = self._mark_free_space(grid, width, height)

        return grid, origin_x, origin_y, width, height

    def _mark_free_space(
        self, grid: np.ndarray, width: int, height: int
    ) -> np.ndarray:
        """
        Flood fills interior cells as FREE from the geometric centre.

        Any cell reachable from the grid centre without crossing an
        OCCUPIED cell is marked as FREE.

        Args:
            grid   : 2D numpy int8 array
            width  : grid width in cells
            height : grid height in cells

        Returns:
            Updated grid with FREE cells marked
        """
        binary = np.zeros((height, width), dtype=np.uint8)
        binary[grid == OCCUPIED] = 255

        centre_col = width  // 2
        centre_row = height // 2

        if grid[centre_row, centre_col] != OCCUPIED:
            flood = binary.copy()
            cv2.floodFill(flood, None, (centre_col, centre_row), 128)
            grid[flood == 128] = FREE

        return grid

    def _morphological_closing(self, grid: np.ndarray) -> np.ndarray:
        """
        Applies morphological closing to occupied cells.
        Closing = dilation then erosion.

        Fills small gaps in walls caused by sparse point cloud coverage.

        Args:
            grid : 2D numpy int8 array

        Returns:
            Grid with wall gaps filled
        """
        if self.morph_iterations == 0:
            return grid

        occupied_binary = (grid == OCCUPIED).astype(np.uint8) * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        closed = cv2.morphologyEx(
            occupied_binary,
            cv2.MORPH_CLOSE,
            kernel,
            iterations=self.morph_iterations,
        )
        grid[closed == 255] = OCCUPIED
        return grid

    # ====================================================================
    # Message builder
    # ====================================================================

    def _build_occupancy_grid_msg(
        self,
        grid: np.ndarray,
        origin_x: float,
        origin_y: float,
        width: int,
        height: int,
    ) -> OccupancyGrid:
        """
        Builds nav_msgs/OccupancyGrid from grid array.

        Args:
            grid     : 2D numpy int8 array (height x width)
            origin_x : real-world X of grid corner in metres
            origin_y : real-world Y of grid corner in metres
            width    : grid width in cells
            height   : grid height in cells

        Returns:
            nav_msgs/OccupancyGrid message ready to publish
        """
        msg                 = OccupancyGrid()
        now                 = self.get_clock().now().to_msg()
        msg.header.stamp    = now
        msg.header.frame_id = self.frame_id

        meta               = MapMetaData()
        meta.resolution    = float(self.resolution)
        meta.width         = width
        meta.height        = height
        meta.map_load_time = now

        origin               = Pose()
        origin.position.x    = float(origin_x)
        origin.position.y    = float(origin_y)
        origin.position.z    = 0.0
        origin.orientation.w = 1.0
        meta.origin          = origin

        msg.info = meta
        msg.data = grid.flatten().tolist()

        return msg

    # ====================================================================
    # Format conversion
    # ====================================================================

    def _pointcloud2_to_numpy(self, msg: PointCloud2) -> np.ndarray:
        """Converts PointCloud2 to Nx3 numpy array."""
        try:
            field_offsets = {}
            for field in msg.fields:
                if field.name in ("x", "y", "z"):
                    field_offsets[field.name] = field.offset

            if not all(k in field_offsets for k in ("x", "y", "z")):
                return None

            points = []
            for i in range(msg.width * msg.height):
                offset = i * msg.point_step
                x = struct.unpack_from("f", msg.data, offset + field_offsets["x"])[0]
                y = struct.unpack_from("f", msg.data, offset + field_offsets["y"])[0]
                z = struct.unpack_from("f", msg.data, offset + field_offsets["z"])[0]
                if np.isfinite(x) and np.isfinite(y) and np.isfinite(z):
                    points.append([x, y, z])

            return np.array(points, dtype=np.float32) if points else np.empty((0, 3))

        except Exception as e:
            self.get_logger().error(f"Failed to parse PointCloud2: {e}")
            return None


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(args=None):
    rclpy.init(args=args)
    node = OccupancyGridPublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Shutdown requested — stopping occupancy_grid_pub.")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()