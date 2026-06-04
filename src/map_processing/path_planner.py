"""
path_planner.py — Module C3, Map Processing
=============================================
Owner:   Person B

Purpose:
  Subscribes to the 2D occupancy grid and accepts goal positions,
  then computes a collision-free path from the current camera
  position to the goal using the A* algorithm.

  This is the bridge between the SLAM map and autonomous navigation.
  In Phase 1 (IDP) it demonstrates that the generated map is
  navigation-ready. In Phase 2 (drone) this becomes the core of
  the drone's autonomous flight planning.

  Path is published as nav_msgs/Path — the same format used by
  nav2 — so it can be visualized in RViz2 and consumed by any
  standard ROS 2 navigation controller.

Subscribes to:
  /map/occupancy_grid    (nav_msgs/OccupancyGrid)    — 2D floor map
  /slam/camera_pose      (geometry_msgs/PoseStamped) — current position
  /map/goal_pose         (geometry_msgs/PoseStamped) — target position

Publishes:
  /map/planned_path      (nav_msgs/Path)             — A* computed path
  /map/path_status       (std_msgs/String)           — JSON plan status

Usage:
  ros2 run map_processing path_planner

  Set a goal from command line:
  ros2 topic pub /map/goal_pose geometry_msgs/msg/PoseStamped \
    "{header: {frame_id: 'map'}, pose: {position: {x: 1.0, y: 1.0, z: 0.0}}}"
"""

import json
import heapq
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rcl_interfaces.msg import ParameterDescriptor

from nav_msgs.msg import OccupancyGrid, Path
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import String


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEFAULT_INFLATION_RADIUS  = 0.15   # metres — inflate obstacles for safety margin
DEFAULT_DIAGONAL_MOVEMENT = True   # allow diagonal grid movement
DEFAULT_PUBLISH_RATE      = 1.0    # Hz — replan rate when goal is active
DEFAULT_FRAME_ID          = "map"

# Occupancy thresholds
OCCUPIED_THRESHOLD        = 65     # cells above this are treated as obstacles
UNKNOWN_THRESHOLD         = -1     # unknown cells treated as obstacles


class PathPlanner(Node):
    """
    Plans collision-free paths on the 2D occupancy grid using A*.

    A* algorithm:
      Explores grid cells from start toward goal, always expanding
      the cell with the lowest f = g + h cost where:
        g = actual cost from start to current cell
        h = heuristic estimate from current cell to goal
            (Euclidean distance)

      Guarantees the shortest path on the grid given the heuristic.

    Obstacle inflation:
      Before planning, obstacles are dilated by inflation_radius.
      This keeps the planned path away from walls by at least
      inflation_radius metres — prevents the drone from flying
      too close to walls even if the path looks clear on the grid.
    """

    def __init__(self):
        super().__init__("path_planner")

        # ----------------------------------------------------------------
        # Declare parameters
        # ----------------------------------------------------------------
        self.declare_parameter(
            "inflation_radius", DEFAULT_INFLATION_RADIUS,
            ParameterDescriptor(description="Obstacle inflation radius in metres"))
        self.declare_parameter(
            "diagonal_movement", DEFAULT_DIAGONAL_MOVEMENT,
            ParameterDescriptor(description="Allow diagonal movement on grid"))
        self.declare_parameter(
            "publish_rate", DEFAULT_PUBLISH_RATE,
            ParameterDescriptor(description="Path replan rate in Hz"))
        self.declare_parameter(
            "frame_id", DEFAULT_FRAME_ID,
            ParameterDescriptor(description="TF frame ID for published path"))

        # ----------------------------------------------------------------
        # Read parameters
        # ----------------------------------------------------------------
        self.inflation_radius  = self.get_parameter("inflation_radius").value
        self.diagonal_movement = self.get_parameter("diagonal_movement").value
        self.publish_rate      = self.get_parameter("publish_rate").value
        self.frame_id          = self.get_parameter("frame_id").value

        # ----------------------------------------------------------------
        # Publishers
        # ----------------------------------------------------------------
        self.path_pub   = self.create_publisher(
            Path,   "/map/planned_path", 10)
        self.status_pub = self.create_publisher(
            String, "/map/path_status",  10)

        # ----------------------------------------------------------------
        # Subscribers
        # ----------------------------------------------------------------
        self.grid_sub = self.create_subscription(
            OccupancyGrid, "/map/occupancy_grid",
            self._on_occupancy_grid, 10)
        self.pose_sub = self.create_subscription(
            PoseStamped, "/slam/camera_pose",
            self._on_camera_pose, 10)
        self.goal_sub = self.create_subscription(
            PoseStamped, "/map/goal_pose",
            self._on_goal_pose, 10)

        # ----------------------------------------------------------------
        # Internal state
        # ----------------------------------------------------------------
        self._latest_grid    = None
        self._current_pose   = None
        self._goal_pose      = None
        self._latest_path    = None
        self._plan_count     = 0
        self._inflated_grid  = None   # cached inflated grid

        # ----------------------------------------------------------------
        # Timer
        # ----------------------------------------------------------------
        period = 1.0 / self.publish_rate
        self.timer = self.create_timer(period, self._replan)

        self.get_logger().info(
            f"\n========== PATH PLANNER ==========\n"
            f"  Inflation radius : {self.inflation_radius}m\n"
            f"  Diagonal moves   : {self.diagonal_movement}\n"
            f"  Replan rate      : {self.publish_rate} Hz\n"
            f"\n"
            f"  Set a goal with:\n"
            f"  ros2 topic pub /map/goal_pose \\\n"
            f"    geometry_msgs/msg/PoseStamped \\\n"
            f"    '{{pose: {{position: {{x: 1.0, y: 1.0}}}}}}'\n"
            f"===================================\n"
        )

    # ====================================================================
    # Subscriber callbacks
    # ====================================================================

    def _on_occupancy_grid(self, msg: OccupancyGrid):
        self._latest_grid   = msg
        self._inflated_grid = None   # invalidate cache on new map

    def _on_camera_pose(self, msg: PoseStamped):
        self._current_pose = msg

    def _on_goal_pose(self, msg: PoseStamped):
        self._goal_pose = msg
        self.get_logger().info(
            f"New goal received: "
            f"({msg.pose.position.x:.2f}, {msg.pose.position.y:.2f})"
        )

    # ====================================================================
    # Timer callback — replan
    # ====================================================================

    def _replan(self):
        """
        Called at publish_rate Hz.
        Replans path from current position to goal if both are available.
        """
        if self._latest_grid is None:
            return
        if self._current_pose is None:
            return
        if self._goal_pose is None:
            return

        grid  = self._latest_grid
        start = self._current_pose
        goal  = self._goal_pose

        # ---- Convert world positions to grid cells ----
        start_cell = self._world_to_cell(
            start.pose.position.x,
            start.pose.position.y,
            grid,
        )
        goal_cell  = self._world_to_cell(
            goal.pose.position.x,
            goal.pose.position.y,
            grid,
        )

        if start_cell is None:
            self._publish_status(False, "Start position outside map bounds.")
            return
        if goal_cell is None:
            self._publish_status(False, "Goal position outside map bounds.")
            return

        # ---- Get or build inflated grid ----
        inflated = self._get_inflated_grid(grid)

        # ---- Check goal reachability ----
        if inflated[goal_cell[1], goal_cell[0]] >= OCCUPIED_THRESHOLD:
            self._publish_status(False, "Goal is inside an obstacle or too close to a wall.")
            return

        # ---- Run A* ----
        t_start    = time.monotonic()
        cell_path  = self._astar(inflated, start_cell, goal_cell, grid.info.width, grid.info.height)
        t_elapsed  = time.monotonic() - t_start

        if cell_path is None:
            self._publish_status(False, "No path found — goal may be unreachable.")
            return

        # ---- Convert cell path to world path ----
        world_path = self._cells_to_path(cell_path, grid)

        # ---- Publish ----
        self.path_pub.publish(world_path)
        self._latest_path  = world_path
        self._plan_count  += 1

        self.get_logger().info(
            f"Path planned: {len(cell_path)} cells | "
            f"{t_elapsed*1000:.1f}ms | "
            f"Plan #{self._plan_count}"
        )
        self._publish_status(True, f"Path found: {len(cell_path)} waypoints.")

    # ====================================================================
    # A* algorithm
    # ====================================================================

    def _astar(
        self,
        grid: np.ndarray,
        start: tuple,
        goal: tuple,
        width: int,
        height: int,
    ):
        """
        A* pathfinding on a 2D occupancy grid.

        Grid coordinate convention:
          (col, row) — col increases rightward, row increases upward
          grid[row, col] — numpy indexing

        Cost function:
          g = actual path cost (1.0 per straight move, 1.414 per diagonal)
          h = Euclidean distance to goal
          f = g + h

        Args:
            grid   : 2D numpy array (height x width) — inflated occupancy
            start  : (col, row) start cell
            goal   : (col, row) goal cell
            width  : grid width in cells
            height : grid height in cells

        Returns:
            List of (col, row) tuples from start to goal,
            or None if no path exists
        """
        # Movement directions
        if self.diagonal_movement:
            directions = [
                (0,  1, 1.0),    # up
                (0, -1, 1.0),    # down
                (1,  0, 1.0),    # right
                (-1, 0, 1.0),    # left
                (1,  1, 1.414),  # diagonal
                (-1, 1, 1.414),
                (1, -1, 1.414),
                (-1,-1, 1.414),
            ]
        else:
            directions = [
                (0,  1, 1.0),
                (0, -1, 1.0),
                (1,  0, 1.0),
                (-1, 0, 1.0),
            ]

        def heuristic(a, b):
            return ((a[0]-b[0])**2 + (a[1]-b[1])**2) ** 0.5

        # Open set — min heap of (f, g, cell)
        open_set   = []
        heapq.heappush(open_set, (0.0, 0.0, start))

        came_from  = {}
        g_score    = {start: 0.0}
        closed_set = set()

        while open_set:
            f, g, current = heapq.heappop(open_set)

            if current in closed_set:
                continue
            closed_set.add(current)

            # Goal reached
            if current == goal:
                return self._reconstruct_path(came_from, current)

            col, row = current
            for dc, dr, cost in directions:
                nc, nr = col + dc, row + dr
                neighbor = (nc, nr)

                # Bounds check
                if nc < 0 or nc >= width or nr < 0 or nr >= height:
                    continue

                # Obstacle check
                if grid[nr, nc] >= OCCUPIED_THRESHOLD:
                    continue
                if grid[nr, nc] == UNKNOWN_THRESHOLD:
                    continue

                if neighbor in closed_set:
                    continue

                tentative_g = g + cost

                if tentative_g < g_score.get(neighbor, float("inf")):
                    came_from[neighbor] = current
                    g_score[neighbor]   = tentative_g
                    f_score             = tentative_g + heuristic(neighbor, goal)
                    heapq.heappush(open_set, (f_score, tentative_g, neighbor))

        return None   # no path found

    def _reconstruct_path(self, came_from: dict, current: tuple) -> list:
        """
        Reconstructs path from came_from map by backtracking from goal.

        Args:
            came_from : dict mapping cell → previous cell
            current   : goal cell

        Returns:
            List of (col, row) cells from start to goal
        """
        path = [current]
        while current in came_from:
            current = came_from[current]
            path.append(current)
        path.reverse()
        return path

    # ====================================================================
    # Obstacle inflation
    # ====================================================================

    def _get_inflated_grid(self, grid_msg: OccupancyGrid) -> np.ndarray:
        """
        Returns inflated occupancy grid, using cache if map unchanged.

        Inflation dilates occupied cells by inflation_radius metres.
        This creates a safety buffer around all walls and obstacles.

        Args:
            grid_msg : OccupancyGrid message

        Returns:
            2D numpy array with inflated obstacles
        """
        if self._inflated_grid is not None:
            return self._inflated_grid

        import cv2

        width      = grid_msg.info.width
        height     = grid_msg.info.height
        resolution = grid_msg.info.resolution
        data       = np.array(grid_msg.data, dtype=np.int8).reshape((height, width))

        # Binary obstacle image
        obstacle_binary             = np.zeros((height, width), dtype=np.uint8)
        obstacle_binary[data >= OCCUPIED_THRESHOLD] = 255
        obstacle_binary[data == UNKNOWN_THRESHOLD]  = 255

        # Compute inflation kernel size in pixels
        inflation_cells = max(1, int(self.inflation_radius / resolution))
        kernel          = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (2 * inflation_cells + 1, 2 * inflation_cells + 1)
        )

        # Dilate obstacles
        inflated_binary = cv2.dilate(obstacle_binary, kernel)

        # Build inflated grid — keep original values but mark inflated cells
        inflated = data.copy().astype(np.int8)
        inflated[inflated_binary == 255] = 100   # mark as occupied

        self._inflated_grid = inflated
        return inflated

    # ====================================================================
    # Coordinate conversion
    # ====================================================================

    def _world_to_cell(
        self,
        world_x: float,
        world_y: float,
        grid_msg: OccupancyGrid,
    ):
        """
        Converts real-world (x, y) to grid (col, row).

        Returns None if position is outside grid bounds.
        """
        origin_x   = grid_msg.info.origin.position.x
        origin_y   = grid_msg.info.origin.position.y
        resolution = grid_msg.info.resolution
        width      = grid_msg.info.width
        height     = grid_msg.info.height

        col = int((world_x - origin_x) / resolution)
        row = int((world_y - origin_y) / resolution)

        if col < 0 or col >= width or row < 0 or row >= height:
            return None
        return (col, row)

    def _cell_to_world(
        self,
        col: int,
        row: int,
        grid_msg: OccupancyGrid,
    ):
        """Converts grid (col, row) to real-world (x, y) cell centre."""
        origin_x   = grid_msg.info.origin.position.x
        origin_y   = grid_msg.info.origin.position.y
        resolution = grid_msg.info.resolution

        x = origin_x + (col + 0.5) * resolution
        y = origin_y + (row + 0.5) * resolution
        return x, y

    def _cells_to_path(
        self,
        cell_path: list,
        grid_msg: OccupancyGrid,
    ) -> Path:
        """
        Converts list of grid cells to nav_msgs/Path.

        Args:
            cell_path : list of (col, row) tuples
            grid_msg  : OccupancyGrid for coordinate conversion

        Returns:
            nav_msgs/Path with one PoseStamped per waypoint
        """
        path                 = Path()
        now                  = self.get_clock().now().to_msg()
        path.header.stamp    = now
        path.header.frame_id = self.frame_id

        for col, row in cell_path:
            x, y = self._cell_to_world(col, row, grid_msg)

            pose                     = PoseStamped()
            pose.header.stamp        = now
            pose.header.frame_id     = self.frame_id
            pose.pose.position.x     = x
            pose.pose.position.y     = y
            pose.pose.position.z     = 0.0
            pose.pose.orientation.w  = 1.0
            path.poses.append(pose)

        return path

    # ====================================================================
    # Status publisher
    # ====================================================================

    def _publish_status(self, success: bool, message: str):
        """Publishes plan status as JSON string."""
        status = {
            "success":    success,
            "message":    message,
            "plan_count": self._plan_count,
        }
        msg      = String()
        msg.data = json.dumps(status)
        self.status_pub.publish(msg)

        if not success:
            self.get_logger().warn(f"Path planning: {message}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(args=None):
    rclpy.init(args=args)
    node = PathPlanner()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Shutdown requested — stopping path_planner.")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()