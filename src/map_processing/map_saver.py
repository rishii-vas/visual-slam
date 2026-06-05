"""
map_saver.py — Module C3, Map Processing
==========================================
Owner:   Person B

Purpose:
  Subscribes to the occupancy grid and saves it to disk as a
  standard ROS 2 map file pair — a PGM image and a YAML metadata
  file. This is the format used by nav2 map server and every
  standard ROS 2 navigation stack.

  Saves are triggered either:
    - Automatically at a fixed interval
    - On demand via a ROS 2 service call
    - Once on startup if a previous map exists (loads and republishes)

  The saved map is the project's primary deliverable — the 2D floor
  plan of the mapped room. It is also the input to the drone
  navigation system in Phase 2.

Subscribes to:
  /map/occupancy_grid    (nav_msgs/OccupancyGrid) — from occupancy_grid_pub

Services:
  /map/save              (std_srvs/Trigger)       — save map on demand

Publishes:
  /map/save_status       (std_msgs/String)        — JSON save status

Output files:
  maps/slam_map.pgm      — grayscale map image
  maps/slam_map.yaml     — map metadata

Usage:
  ros2 run map_processing map_saver
  ros2 run map_processing map_saver --ros-args -p output_dir:=maps/session1
  ros2 run map_processing map_saver --ros-args -p auto_save_interval:=30.0

  Save on demand:
  ros2 service call /map/save std_srvs/srv/Trigger
"""

import os
import json
import time
from datetime import datetime

import numpy as np
import cv2
import yaml
import rclpy
from rclpy.node import Node
from rcl_interfaces.msg import ParameterDescriptor

from nav_msgs.msg import OccupancyGrid
from std_msgs.msg import String
from std_srvs.srv import Trigger


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEFAULT_OUTPUT_DIR          = "maps"
DEFAULT_MAP_NAME            = "slam_map"
DEFAULT_AUTO_SAVE_INTERVAL  = 0.0      # 0 = disabled, save on demand only
DEFAULT_SAVE_ON_SHUTDOWN    = True     # always save on Ctrl+C
DEFAULT_OCCUPIED_THRESHOLD  = 0.65    # nav2 standard
DEFAULT_FREE_THRESHOLD      = 0.196   # nav2 standard
DEFAULT_NEGATE              = 0       # standard map polarity

# Occupancy values
FREE     =   0
OCCUPIED = 100
UNKNOWN  =  -1

# PGM pixel values (nav2 convention)
PGM_FREE     = 254   # white
PGM_OCCUPIED =   0   # black
PGM_UNKNOWN  = 205   # gray


class MapSaver(Node):
    """
    Saves the occupancy grid map to disk in standard ROS 2 format.

    Output format:
      slam_map.pgm  — Portable Graymap image
                      White pixels  = free space
                      Black pixels  = occupied (walls)
                      Gray pixels   = unknown
      slam_map.yaml — Metadata file
                      resolution, origin, thresholds, image path

    This format is directly loadable by:
      ros2 run nav2_map_server map_server --ros-args -p yaml_filename:=maps/slam_map.yaml
      Any ROS 2 navigation stack
      RVIZ2 map display
    """

    def __init__(self):
        super().__init__("map_saver")

        # ----------------------------------------------------------------
        # Declare parameters
        # ----------------------------------------------------------------
        self.declare_parameter(
            "output_dir", DEFAULT_OUTPUT_DIR,
            ParameterDescriptor(description="Directory to save map files"))
        self.declare_parameter(
            "map_name", DEFAULT_MAP_NAME,
            ParameterDescriptor(description="Base name for map files (no extension)"))
        self.declare_parameter(
            "auto_save_interval", DEFAULT_AUTO_SAVE_INTERVAL,
            ParameterDescriptor(description="Auto-save interval in seconds. 0 = disabled"))
        self.declare_parameter(
            "save_on_shutdown", DEFAULT_SAVE_ON_SHUTDOWN,
            ParameterDescriptor(description="Save map when node shuts down"))
        self.declare_parameter(
            "occupied_threshold", DEFAULT_OCCUPIED_THRESHOLD,
            ParameterDescriptor(description="Probability above which cell is occupied (nav2)"))
        self.declare_parameter(
            "free_threshold", DEFAULT_FREE_THRESHOLD,
            ParameterDescriptor(description="Probability below which cell is free (nav2)"))

        # ----------------------------------------------------------------
        # Read parameters
        # ----------------------------------------------------------------
        self.output_dir        = self.get_parameter("output_dir").value
        self.map_name          = self.get_parameter("map_name").value
        self.auto_save_interval= self.get_parameter("auto_save_interval").value
        self.save_on_shutdown  = self.get_parameter("save_on_shutdown").value
        self.occupied_threshold= self.get_parameter("occupied_threshold").value
        self.free_threshold    = self.get_parameter("free_threshold").value

        # ----------------------------------------------------------------
        # Ensure output directory exists
        # ----------------------------------------------------------------
        os.makedirs(self.output_dir, exist_ok=True)

        # ----------------------------------------------------------------
        # Publisher
        # ----------------------------------------------------------------
        self.status_pub = self.create_publisher(
            String, "/map/save_status", 10)

        # ----------------------------------------------------------------
        # Subscriber
        # ----------------------------------------------------------------
        self.grid_sub = self.create_subscription(
            OccupancyGrid, "/map/occupancy_grid",
            self._on_occupancy_grid, 10)

        # ----------------------------------------------------------------
        # Service — save on demand
        # ----------------------------------------------------------------
        self.save_service = self.create_service(
            Trigger, "/map/save", self._handle_save_request)

        # ----------------------------------------------------------------
        # Internal state
        # ----------------------------------------------------------------
        self._latest_grid  = None
        self._save_count   = 0
        self._last_save    = 0.0
        self._start_time   = time.monotonic()

        # ----------------------------------------------------------------
        # Auto-save timer
        # ----------------------------------------------------------------
        if self.auto_save_interval > 0:
            self.auto_timer = self.create_timer(
                self.auto_save_interval, self._auto_save)
            self.get_logger().info(
                f"Auto-save enabled every {self.auto_save_interval}s"
            )

        self.get_logger().info(
            f"\n========== MAP SAVER ==========\n"
            f"  Output dir     : {self.output_dir}/\n"
            f"  Map name       : {self.map_name}\n"
            f"  Auto-save      : {'every ' + str(self.auto_save_interval) + 's' if self.auto_save_interval > 0 else 'disabled'}\n"
            f"  Save on shutdown: {self.save_on_shutdown}\n\n"
            f"  Save on demand :\n"
            f"    ros2 service call /map/save std_srvs/srv/Trigger\n"
            f"================================\n"
        )

    # ====================================================================
    # Subscriber callback
    # ====================================================================

    def _on_occupancy_grid(self, msg: OccupancyGrid):
        """Stores latest occupancy grid."""
        self._latest_grid = msg

    # ====================================================================
    # Save triggers
    # ====================================================================

    def _auto_save(self):
        """Called by auto-save timer."""
        if self._latest_grid is None:
            return
        self._save_map(tag="auto")

    def _handle_save_request(self, request, response):
        """
        Handles /map/save service call.
        Returns success/failure in Trigger response.
        """
        if self._latest_grid is None:
            response.success = False
            response.message = "No map received yet — occupancy_grid_pub may not be running."
            self.get_logger().warn(response.message)
            return response

        success, path = self._save_map(tag="manual")
        response.success = success
        response.message = f"Map saved to {path}" if success else "Save failed — check logs."
        return response

    # ====================================================================
    # Core save logic
    # ====================================================================

    def _save_map(self, tag: str = "auto"):
        """
        Saves the current occupancy grid as PGM + YAML.

        Naming strategy:
          Latest save always overwrites slam_map.pgm / slam_map.yaml
          so the most recent map is always at a predictable path.
          A timestamped backup copy is also saved for history.

        Args:
            tag : label for log messages ("auto" or "manual")

        Returns:
            (success, output_path) tuple
        """
        grid = self._latest_grid
        if grid is None:
            return False, ""

        width      = grid.info.width
        height     = grid.info.height
        resolution = grid.info.resolution
        origin_x   = grid.info.origin.position.x
        origin_y   = grid.info.origin.position.y

        if width == 0 or height == 0:
            self.get_logger().warn("Map has zero dimensions — skipping save.")
            return False, ""

        # ---- Convert occupancy data to PGM image ----
        image = self._grid_to_pgm(grid)

        # ---- Build output paths ----
        base_path      = os.path.join(self.output_dir, self.map_name)
        pgm_path       = base_path + ".pgm"
        yaml_path      = base_path + ".yaml"

        # Timestamped backup
        timestamp      = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_base    = os.path.join(
            self.output_dir, f"{self.map_name}_{timestamp}"
        )
        backup_pgm     = backup_base + ".pgm"
        backup_yaml    = backup_base + ".yaml"

        # ---- Save PGM ----
        try:
            cv2.imwrite(pgm_path,    image)
            cv2.imwrite(backup_pgm,  image)
        except Exception as e:
            self.get_logger().error(f"Failed to write PGM: {e}")
            return False, ""

        # ---- Save YAML metadata ----
        metadata = {
            "image":             self.map_name + ".pgm",
            "resolution":        float(resolution),
            "origin":            [
                float(origin_x),
                float(origin_y),
                0.0,
            ],
            "negate":            DEFAULT_NEGATE,
            "occupied_thresh":   self.occupied_threshold,
            "free_thresh":       self.free_threshold,
            "map_width":         width,
            "map_height":        height,
            "saved_at":          datetime.now().isoformat(),
            "save_count":        self._save_count + 1,
        }

        try:
            with open(yaml_path,   "w") as f:
                yaml.dump(metadata, f, default_flow_style=False, sort_keys=False)
            with open(backup_yaml, "w") as f:
                yaml.dump(metadata, f, default_flow_style=False, sort_keys=False)
        except Exception as e:
            self.get_logger().error(f"Failed to write YAML: {e}")
            return False, ""

        # ---- Update state ----
        self._save_count += 1
        self._last_save   = time.monotonic()

        # ---- Compute map stats ----
        data          = np.array(grid.data, dtype=np.int8).reshape((height, width))
        occupied      = int(np.sum(data == OCCUPIED))
        free          = int(np.sum(data == FREE))
        unknown       = int(np.sum(data == UNKNOWN))
        map_area_m2   = free * resolution ** 2

        self.get_logger().info(
            f"\n========== MAP SAVED [{tag}] ==========\n"
            f"  File      : {pgm_path}\n"
            f"  Backup    : {backup_pgm}\n"
            f"  Size      : {width}x{height} cells\n"
            f"  Occupied  : {occupied} cells\n"
            f"  Free      : {free} cells ({map_area_m2:.1f} m²)\n"
            f"  Unknown   : {unknown} cells\n"
            f"  Save #    : {self._save_count}\n"
            f"========================================\n\n"
            f"Load in nav2:\n"
            f"  ros2 run nav2_map_server map_server \\\n"
            f"    --ros-args -p yaml_filename:={yaml_path}\n"
        )

        # ---- Publish status ----
        status = {
            "saved":       True,
            "path":        pgm_path,
            "width":       width,
            "height":      height,
            "free_m2":     round(map_area_m2, 2),
            "save_count":  self._save_count,
            "tag":         tag,
        }
        msg      = String()
        msg.data = json.dumps(status)
        self.status_pub.publish(msg)

        return True, pgm_path

    # ====================================================================
    # Grid to PGM conversion
    # ====================================================================

    def _grid_to_pgm(self, grid: OccupancyGrid) -> np.ndarray:
        """
        Converts OccupancyGrid data to a PGM-compatible grayscale image.

        nav2 PGM convention:
          254 (white) = free space
          0   (black) = occupied
          205 (gray)  = unknown

        The image is flipped vertically because nav2 stores maps
        with row 0 at the bottom (Y-up convention) but image
        row 0 is at the top. Without the flip the map appears
        upside down in image viewers.

        Args:
            grid : OccupancyGrid message

        Returns:
            Grayscale numpy image (height x width), uint8
        """
        width  = grid.info.width
        height = grid.info.height
        data   = np.array(grid.data, dtype=np.int8).reshape((height, width))

        image                  = np.full((height, width), PGM_UNKNOWN, dtype=np.uint8)
        image[data == FREE]     = PGM_FREE
        image[data == OCCUPIED] = PGM_OCCUPIED

        # Flip vertically — nav2 Y-up convention
        image = np.flipud(image)

        return image

    # ====================================================================
    # Cleanup
    # ====================================================================

    def destroy_node(self):
        """Save map on shutdown if enabled and map is available."""
        if self.save_on_shutdown and self._latest_grid is not None:
            self.get_logger().info("Saving map on shutdown...")
            self._save_map(tag="shutdown")
        super().destroy_node()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(args=None):
    rclpy.init(args=args)
    node = MapSaver()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Shutdown requested — stopping map_saver.")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()