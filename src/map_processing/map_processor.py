#!/usr/bin/env python3
"""
map_processor.py — Module C, Map Processing (Main Orchestrator)
=================================================================
Owner:   Karthik

Purpose:
  Main orchestration node for the entire map processing pipeline.
  This node coordinates and monitors the three core map processing
  modules:
    
    C1: map_filter.py         — cleans raw ORB-SLAM3 point cloud
    C2: floor_plane_detector.py — detects floor and aligns cloud
    C3: occupancy_grid_pub.py   — generates 2D occupancy grid map
        path_planner.py          — plans collision-free paths
        map_saver.py             — saves map to disk

  Instead of launching each node separately, this node provides:
    - Unified lifecycle management (start/stop all map nodes)
    - Health monitoring of downstream nodes
    - Parameter propagation to child nodes
    - Single entry point for the entire map processing stack

  This simplifies deployment — run ONE node instead of five.

Publishes:
  (see individual modules for published topics)

Subscribes to:
  (see individual modules for subscribed topics)

Usage:
  ros2 run map_processing map_processor
  ros2 run map_processing map_processor --ros-args -p resolution:=0.05
  ros2 run map_processing map_processor --ros-args -p auto_save:=true

Parameters (propagated to child nodes):
  resolution         : occupancy grid resolution (metres per cell)
  min_height         : minimum point height above floor (metres)
  max_height         : maximum point height above floor (metres)
  grid_padding       : padding around occupied area (metres)
  inflation_radius   : obstacle inflation radius for path planning (metres)
  auto_save          : automatically save map when complete (bool)
  output_dir         : directory to save map files
  publish_rate       : map publish rate (Hz)
  verbose            : print detailed logs from child nodes
"""

import os
import sys
import time
import signal
import subprocess
import json
import threading
from typing import Dict, List, Optional

import rclpy
from rclpy.node import Node
from rcl_interfaces.msg import ParameterDescriptor, ParameterType
from std_msgs.msg import String, Bool
from nav_msgs.msg import OccupancyGrid


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEFAULT_RESOLUTION       = 0.05    # metres per cell
DEFAULT_MIN_HEIGHT       = 0.1     # metres above floor
DEFAULT_MAX_HEIGHT       = 2.0     # metres above floor
DEFAULT_GRID_PADDING     = 1.0     # metres
DEFAULT_INFLATION_RADIUS = 0.15    # metres
DEFAULT_AUTO_SAVE        = True    # auto-save map when coverage reaches threshold
DEFAULT_AUTO_SAVE_THRESH = 80.0    # % coverage to trigger auto-save
DEFAULT_OUTPUT_DIR       = "maps"
DEFAULT_PUBLISH_RATE     = 1.0     # Hz
DEFAULT_VERBOSE          = False

# Node names (must match executable names)
NODE_FILTER      = "map_filter"
NODE_FLOOR       = "floor_plane_detector"
NODE_OCCUPANCY   = "occupancy_grid_pub"
NODE_PLANNER     = "path_planner"
NODE_SAVER       = "map_saver"

# Node dependencies (order of startup)
NODE_START_ORDER = [
    NODE_FILTER,
    NODE_FLOOR,
    NODE_OCCUPANCY,
    NODE_PLANNER,
    NODE_SAVER,
]

# Health check intervals (seconds)
HEALTH_CHECK_INTERVAL = 5.0
TOPIC_TIMEOUT         = 10.0

# Topics to monitor for health
CRITICAL_TOPICS = [
    "/map/filtered_points",
    "/map/aligned_points",
    "/map/occupancy_grid",
    "/map/planned_path",
]


class MapProcessor(Node):
    """
    Main orchestrator for the map processing pipeline.

    Responsibilities:
      1. Launch all map processing nodes as managed subprocesses
      2. Monitor node health (are they still running?)
      3. Check critical topics are publishing
      4. Aggregate status and publish overall health
      5. Trigger auto-save when map quality is sufficient
      6. Forward parameters to child nodes
      7. Gracefully shut down all nodes on exit
    """

    def __init__(self):
        super().__init__("map_processor")

        # ----------------------------------------------------------------
        # Declare parameters
        # ----------------------------------------------------------------
        self.declare_parameter(
            "resolution", DEFAULT_RESOLUTION,
            ParameterDescriptor(description="Occupancy grid resolution in metres per cell"))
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
            "inflation_radius", DEFAULT_INFLATION_RADIUS,
            ParameterDescriptor(description="Obstacle inflation radius for path planning"))
        self.declare_parameter(
            "auto_save", DEFAULT_AUTO_SAVE,
            ParameterDescriptor(description="Auto-save map when coverage threshold reached"))
        self.declare_parameter(
            "auto_save_threshold", DEFAULT_AUTO_SAVE_THRESH,
            ParameterDescriptor(description="Coverage percentage to trigger auto-save"))
        self.declare_parameter(
            "output_dir", DEFAULT_OUTPUT_DIR,
            ParameterDescriptor(description="Directory to save map files"))
        self.declare_parameter(
            "publish_rate", DEFAULT_PUBLISH_RATE,
            ParameterDescriptor(description="Map publish rate in Hz"))
        self.declare_parameter(
            "verbose", DEFAULT_VERBOSE,
            ParameterDescriptor(description="Print detailed logs from child nodes"))

        # ----------------------------------------------------------------
        # Read parameters
        # ----------------------------------------------------------------
        self.resolution         = self.get_parameter("resolution").value
        self.min_height         = self.get_parameter("min_height").value
        self.max_height         = self.get_parameter("max_height").value
        self.grid_padding       = self.get_parameter("grid_padding").value
        self.inflation_radius   = self.get_parameter("inflation_radius").value
        self.auto_save          = self.get_parameter("auto_save").value
        self.auto_save_thresh   = self.get_parameter("auto_save_threshold").value
        self.output_dir         = self.get_parameter("output_dir").value
        self.publish_rate       = self.get_parameter("publish_rate").value
        self.verbose            = self.get_parameter("verbose").value

        # ----------------------------------------------------------------
        # Publishers
        # ----------------------------------------------------------------
        self.status_pub = self.create_publisher(
            String, "/map/processor_status", 10)
        self.health_pub = self.create_publisher(
            Bool, "/map/processor_health", 10)

        # ----------------------------------------------------------------
        # Subscribers (for monitoring)
        # ----------------------------------------------------------------
        self.grid_sub = self.create_subscription(
            OccupancyGrid, "/map/occupancy_grid",
            self._on_occupancy_grid, 10)

        # ----------------------------------------------------------------
        # Internal state
        # ----------------------------------------------------------------
        self._processes: Dict[str, subprocess.Popen] = {}
        self._node_health: Dict[str, bool] = {}
        self._topic_last_seen: Dict[str, float] = {}
        self._latest_grid = None
        self._start_time = time.monotonic()
        self._auto_saved = False
        self._coverages = []  # rolling coverage history

        # ----------------------------------------------------------------
        # Create output directory
        # ----------------------------------------------------------------
        os.makedirs(self.output_dir, exist_ok=True)

        # ----------------------------------------------------------------
        # Health check timer
        # ----------------------------------------------------------------
        self.health_timer = self.create_timer(
            HEALTH_CHECK_INTERVAL, self._check_health)

        # ----------------------------------------------------------------
        # Status publish timer
        # ----------------------------------------------------------------
        status_period = 1.0 / self.publish_rate
        self.status_timer = self.create_timer(status_period, self._publish_status)

        # ----------------------------------------------------------------
        # Launch all child nodes
        # ----------------------------------------------------------------
        self._launch_all_nodes()

        # ----------------------------------------------------------------
        # Register shutdown handler
        # ----------------------------------------------------------------
        self.get_logger().info(
            f"\n{'='*60}\n"
            f"MAP PROCESSOR — MAIN ORCHESTRATOR\n"
            f"{'='*60}\n"
            f"  Resolution       : {self.resolution}m/cell\n"
            f"  Height band      : {self.min_height}m - {self.max_height}m\n"
            f"  Grid padding     : {self.grid_padding}m\n"
            f"  Inflation radius : {self.inflation_radius}m\n"
            f"  Auto-save        : {'enabled' if self.auto_save else 'disabled'}\n"
            f"  Output dir       : {self.output_dir}/\n"
            f"  Publish rate     : {self.publish_rate} Hz\n"
            f"{'='*60}\n\n"
            f"Launching map processing pipeline...\n"
        )

    # ====================================================================
    # Node lifecycle management
    # ====================================================================

    def _launch_all_nodes(self):
        """
        Launches all map processing nodes in dependency order.
        Each node receives the appropriate parameters via command line.
        """
        for node_name in NODE_START_ORDER:
            self._launch_node(node_name)
            # Small delay between launches to allow ROS 2 discovery
            time.sleep(0.5)

        self.get_logger().info(
            f"All {len(NODE_START_ORDER)} map processing nodes launched."
        )

    def _launch_node(self, node_name: str):
        """
        Launches a single map processing node as a subprocess.

        Args:
            node_name: Name of the node/executable to launch
        """
        # Build command with node-specific parameters
        cmd = ["ros2", "run", "map_processing", node_name]

        # Common parameters for all nodes
        common_args = [
            f"--ros-args",
            f"-p", f"publish_rate:={self.publish_rate}",
        ]

        # Node-specific parameters
        if node_name == NODE_FILTER:
            pass  # map_filter uses its own defaults, no conflicting params

        elif node_name == NODE_FLOOR:
            pass  # floor_plane_detector uses its own defaults

        elif node_name == NODE_OCCUPANCY:
            common_args.extend([
                f"-p", f"resolution:={self.resolution}",
                f"-p", f"min_height:={self.min_height}",
                f"-p", f"max_height:={self.max_height}",
                f"-p", f"grid_padding:={self.grid_padding}",
            ])

        elif node_name == NODE_PLANNER:
            common_args.extend([
                f"-p", f"inflation_radius:={self.inflation_radius}",
            ])

        elif node_name == NODE_SAVER:
            common_args.extend([
                f"-p", f"output_dir:={self.output_dir}",
                f"-p", f"auto_save_interval:={30.0 if self.auto_save else 0.0}",
            ])

        # Add verbose flag if enabled
        if self.verbose:
            common_args.append("--log-level")
            common_args.append("info")

        # Assemble full command
        full_cmd = cmd + common_args

        self.get_logger().debug(f"Launching: {' '.join(full_cmd)}")

        try:
            # Capture stderr/stdout for logging if verbose
            if self.verbose:
                process = subprocess.Popen(
                    full_cmd,
                    stdout=None,
                    stderr=None,
                )
            else:
                process = subprocess.Popen(
                    full_cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )

            self._processes[node_name] = process
            self._node_health[node_name] = True

            self.get_logger().info(f"✓ Launched {node_name} (PID: {process.pid})")

        except Exception as e:
            self.get_logger().error(f"✗ Failed to launch {node_name}: {e}")
            self._node_health[node_name] = False

    # ====================================================================
    # Health monitoring
    # ====================================================================

    def _check_health(self):
        """
        Periodically checks the health of all child processes and topics.
        Updates internal health status and restarts failed nodes if possible.
        """
        all_healthy = True

        # Check process health
        for node_name, process in self._processes.items():
            if process.poll() is not None:
                # Process died
                self.get_logger().warn(
                    f"⚠ Node {node_name} died (exit code: {process.returncode})"
                )
                self._node_health[node_name] = False
                all_healthy = False

                # Attempt restart (except for saver which is less critical)
                if node_name != NODE_SAVER:
                    self.get_logger().info(f"Attempting to restart {node_name}...")
                    self._restart_node(node_name)

            else:
                self._node_health[node_name] = True

        # Check critical topic health
        for topic in CRITICAL_TOPICS:
            last_seen = self._topic_last_seen.get(topic, 0.0)
            age = time.monotonic() - last_seen if last_seen > 0 else float("inf")

            if age > TOPIC_TIMEOUT and last_seen > 0:
                self.get_logger().warn(
                    f"⚠ Critical topic {topic} stale ({age:.1f}s ago)"
                )
                all_healthy = False

        # Publish overall health
        health_msg = Bool()
        health_msg.data = all_healthy
        self.health_pub.publish(health_msg)

    def _restart_node(self, node_name: str):
        """
        Restarts a failed node.

        Args:
            node_name: Name of the node to restart
        """
        if node_name in self._processes:
            old_process = self._processes[node_name]
            if old_process.poll() is None:
                old_process.terminate()
                time.sleep(0.5)
                if old_process.poll() is None:
                    old_process.kill()

        self._launch_node(node_name)

    # ====================================================================
    # Map monitoring and auto-save
    # ====================================================================

    def _on_occupancy_grid(self, msg: OccupancyGrid):
        """
        Monitors occupancy grid for map quality and triggers auto-save.
        """
        self._latest_grid = msg
        self._topic_last_seen["/map/occupancy_grid"] = time.monotonic()

        # Track topic liveness for other critical topics
        for topic in CRITICAL_TOPICS:
            if topic not in self._topic_last_seen:
                self._topic_last_seen[topic] = time.monotonic()

        # Compute coverage if auto-save enabled
        if self.auto_save and not self._auto_saved:
            coverage = self._compute_coverage(msg)
            self._coverages.append(coverage)

            # Keep rolling window of last 10 coverages
            if len(self._coverages) > 10:
                self._coverages.pop(0)

            avg_coverage = sum(self._coverages) / len(self._coverages)

            # Trigger auto-save when coverage threshold reached
            if coverage >= self.auto_save_thresh or avg_coverage >= self.auto_save_thresh:
                self._trigger_auto_save()
                self._auto_saved = True

                self.get_logger().info(
                    f"🎯 Auto-save triggered! Coverage: {coverage:.1f}% "
                    f"(avg: {avg_coverage:.1f}%)"
                )

    def _compute_coverage(self, grid_msg: OccupancyGrid) -> float:
        """
        Computes map coverage percentage (free + occupied cells / total cells).

        Args:
            grid_msg: OccupancyGrid message

        Returns:
            Coverage percentage (0-100)
        """
        width = grid_msg.info.width
        height = grid_msg.info.height

        if width == 0 or height == 0:
            return 0.0

        data = grid_msg.data
        total_cells = width * height

        # Count known cells (free=0 or occupied=100, excluding unknown=-1)
        known_cells = sum(1 for cell in data if cell != -1)

        return (known_cells / total_cells) * 100.0

    def _trigger_auto_save(self):
        """
        Triggers auto-save via service call to map_saver.
        """
        from std_srvs.srv import Trigger

        # Create client if not already created
        if not hasattr(self, "_save_client"):
            self._save_client = self.create_client(Trigger, "/map/save")

        if not self._save_client.wait_for_service(timeout_sec=2.0):
            self.get_logger().warn("Auto-save: map_saver service not available")
            return

        future = self._save_client.call_async(Trigger.Request())
        future.add_done_callback(self._on_auto_save_complete)

    def _on_auto_save_complete(self, future):
        """
        Callback when auto-save completes.
        """
        try:
            response = future.result()
            if response.success:
                self.get_logger().info(f"✅ Auto-save successful: {response.message}")
            else:
                self.get_logger().warn(f"❌ Auto-save failed: {response.message}")
        except Exception as e:
            self.get_logger().error(f"Auto-save error: {e}")

    # ====================================================================
    # Status publishing
    # ====================================================================

    def _publish_status(self):
        """
        Publishes overall processor status as JSON.
        """
        uptime = time.monotonic() - self._start_time

        # Build node status dictionary
        node_status = {}
        for node_name in NODE_START_ORDER:
            node_status[node_name] = self._node_health.get(node_name, False)

        # Calculate overall health
        all_nodes_healthy = all(node_status.values())
        topics_healthy = all(
            time.monotonic() - self._topic_last_seen.get(t, 0) < TOPIC_TIMEOUT
            for t in CRITICAL_TOPICS
            if self._topic_last_seen.get(t, 0) > 0
        )

        overall_health = all_nodes_healthy and topics_healthy

        # Get current coverage
        coverage = 0.0
        if self._latest_grid:
            coverage = self._compute_coverage(self._latest_grid)

        status = {
            "timestamp": time.time(),
            "uptime_s": round(uptime, 1),
            "overall_health": overall_health,
            "all_nodes_running": all_nodes_healthy,
            "topics_active": topics_healthy,
            "map_coverage_percent": round(coverage, 1),
            "auto_save_complete": self._auto_saved,
            "nodes": node_status,
            "processes": {
                name: proc.poll() is None
                for name, proc in self._processes.items()
            },
        }

        msg = String()
        msg.data = json.dumps(status)
        self.status_pub.publish(msg)

        # Log summary periodically
        if int(uptime) % 30 == 0 and int(uptime) > 0:
            self.get_logger().info(
                f"Status — "
                f"Health: {'✓' if overall_health else '⚠'} | "
                f"Coverage: {coverage:.1f}% | "
                f"Uptime: {uptime:.0f}s | "
                f"Auto-save: {'done' if self._auto_saved else 'pending'}"
            )

    # ====================================================================
    # Shutdown handling
    # ====================================================================

    def _shutdown_all_nodes(self):
        """
        Gracefully terminates all child processes.
        Sends SIGINT (Ctrl+C) first, then SIGKILL if needed.
        """
        self.get_logger().info("Shutting down all map processing nodes...")

        # Terminate in reverse order
        for node_name in reversed(NODE_START_ORDER):
            if node_name in self._processes:
                proc = self._processes[node_name]
                if proc.poll() is None:
                    self.get_logger().debug(f"Terminating {node_name}...")
                    proc.terminate()

        # Wait for graceful shutdown
        time.sleep(2.0)

        # Force kill any remaining processes
        for node_name, proc in self._processes.items():
            if proc.poll() is None:
                self.get_logger().warn(f"Force killing {node_name}")
                proc.kill()

        self.get_logger().info("All map processing nodes shut down.")

    def destroy_node(self):
        """Clean shutdown of all child nodes."""
        self._shutdown_all_nodes()
        super().destroy_node()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(args=None):
    rclpy.init(args=args)
    node = MapProcessor()

    # Handle SIGINT gracefully
    def sigint_handler(signum, frame):
        node.get_logger().info("SIGINT received — shutting down...")
        node.destroy_node()
        rclpy.shutdown()
        sys.exit(0)

    signal.signal(signal.SIGINT, sigint_handler)

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Shutdown requested — stopping map_processor.")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()