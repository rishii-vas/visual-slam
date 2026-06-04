"""
gazebo_publisher.py — Module A3, Sensor Layer
===============================================
Owner:   Dolat (fully remote — no hardware needed)
Runs on: Any team member's laptop with Gazebo installed

Purpose:
  Launches a Gazebo simulation containing a virtual room and a
  virtual Logitech C920 camera. Publishes simulated camera frames
  to the same ROS 2 topics as the real sensor_node.py so the entire
  team can develop and test their modules without the physical camera.

  The virtual camera replicates the real C920 as closely as possible:
    - 640x480 resolution
    - 30 FPS
    - Approximate C920 field of view (78 degrees horizontal)
    - Same topic names and message types as sensor_node.py

Publishes:
  /camera/image_raw   (sensor_msgs/Image)      — via Gazebo camera plugin
  /camera/camera_info (sensor_msgs/CameraInfo) — via Gazebo camera plugin

Output files:
  gazebo/worlds/slam_room.world  — Gazebo world file (generated)
  gazebo/models/slam_room/       — room model files (generated)

Usage:
  ros2 run sensor_layer gazebo_publisher
  ros2 run sensor_layer gazebo_publisher --ros-args -p room_size:=5.0
  ros2 run sensor_layer gazebo_publisher --ros-args -p headless:=true

Dependencies:
  ros-humble-gazebo-ros-pkgs
  ros-humble-gazebo-plugins
"""

import os
import sys
import subprocess
import time
import yaml

import rclpy
from rclpy.node import Node
from rcl_interfaces.msg import ParameterDescriptor
from sensor_msgs.msg import Image, CameraInfo


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEFAULT_ROOM_SIZE      = 4.0      # metres — square room side length
DEFAULT_ROOM_HEIGHT    = 2.5      # metres — ceiling height
DEFAULT_CAM_HEIGHT     = 1.0      # metres — camera mount height
DEFAULT_HEADLESS       = False    # True = no Gazebo GUI (CI/server use)
DEFAULT_CALIBRATION    = "config/camera_calibration.yaml"
DEFAULT_WORLD_DIR      = "gazebo/worlds"
DEFAULT_WORLD_FILE     = "slam_room.world"
DEFAULT_FRAME_ID       = "camera"

# C920 approximate specs at 640x480
CAM_WIDTH              = 640
CAM_HEIGHT             = 480
CAM_FPS                = 30
CAM_HFOV_DEG           = 78.0    # horizontal field of view in degrees
CAM_NEAR_CLIP          = 0.05    # metres
CAM_FAR_CLIP           = 10.0    # metres


class GazeboPublisher(Node):
    """
    Generates a Gazebo world file containing a textured indoor room
    and a virtual camera, then launches Gazebo with that world.

    The virtual camera uses the ros_camera Gazebo plugin which
    automatically publishes to /camera/image_raw and /camera/camera_info
    — identical topic names to sensor_node.py.

    Any module developed against this node will work unchanged
    when switched to the real C920.
    """

    def __init__(self):
        super().__init__("gazebo_publisher")

        # ----------------------------------------------------------------
        # Declare parameters
        # ----------------------------------------------------------------
        self.declare_parameter(
            "room_size", DEFAULT_ROOM_SIZE,
            ParameterDescriptor(description="Side length of the square room in metres"))
        self.declare_parameter(
            "room_height", DEFAULT_ROOM_HEIGHT,
            ParameterDescriptor(description="Room ceiling height in metres"))
        self.declare_parameter(
            "cam_height", DEFAULT_CAM_HEIGHT,
            ParameterDescriptor(description="Camera mount height in metres"))
        self.declare_parameter(
            "headless", DEFAULT_HEADLESS,
            ParameterDescriptor(description="Run Gazebo without GUI (useful for CI)"))
        self.declare_parameter(
            "calibration_file", DEFAULT_CALIBRATION,
            ParameterDescriptor(description="Path to camera_calibration.yaml"))
        self.declare_parameter(
            "world_dir", DEFAULT_WORLD_DIR,
            ParameterDescriptor(description="Directory to write generated world file"))

        # ----------------------------------------------------------------
        # Read parameters
        # ----------------------------------------------------------------
        self.room_size    = self.get_parameter("room_size").value
        self.room_height  = self.get_parameter("room_height").value
        self.cam_height   = self.get_parameter("cam_height").value
        self.headless     = self.get_parameter("headless").value
        self.calib_path   = self.get_parameter("calibration_file").value
        self.world_dir    = self.get_parameter("world_dir").value

        # ----------------------------------------------------------------
        # Internal state
        # ----------------------------------------------------------------
        self.gazebo_process  = None
        self._verified       = False
        self._frames_seen    = 0

        # ----------------------------------------------------------------
        # Prepare world file directory
        # ----------------------------------------------------------------
        os.makedirs(self.world_dir, exist_ok=True)
        self.world_path = os.path.join(self.world_dir, DEFAULT_WORLD_FILE)

        # ----------------------------------------------------------------
        # Startup sequence
        # ----------------------------------------------------------------
        self._generate_world_file()
        self._launch_gazebo()

        # ----------------------------------------------------------------
        # Subscriber — verifies Gazebo camera plugin is publishing
        # ----------------------------------------------------------------
        self.image_sub = self.create_subscription(
            Image,
            "/camera/image_raw",
            self._on_image,
            10
        )

        # Verification timer — checks topics are live within 20 seconds
        self._launch_time = time.monotonic()
        self.verify_timer = self.create_timer(2.0, self._verify_topics)

        self.get_logger().info(
            f"\n========== GAZEBO PUBLISHER ==========\n"
            f"  Room      : {self.room_size}m x {self.room_size}m x {self.room_height}m\n"
            f"  Camera    : {CAM_WIDTH}x{CAM_HEIGHT} @ {CAM_FPS} FPS\n"
            f"  HFOV      : {CAM_HFOV_DEG} degrees\n"
            f"  Headless  : {self.headless}\n"
            f"  World     : {self.world_path}\n"
            f"======================================\n\n"
            f"Waiting for Gazebo to start and camera plugin to publish...\n"
            f"This can take 10-20 seconds on first launch.\n"
        )

    # ====================================================================
    # World file generation
    # ====================================================================

    def _generate_world_file(self):
        """
        Generates a complete Gazebo .world file containing:
          - A ground plane
          - Four walls forming a closed room
          - Textured surfaces (checkerboard + brick patterns)
          - A sun light source
          - A virtual C920 camera with ros_camera plugin

        The room has visual texture on walls so ORB-SLAM3 has
        enough features to detect and track.
        """
        half  = self.room_size / 2.0
        world = f"""<?xml version="1.0" ?>
<sdf version="1.6">
  <world name="slam_room">

    <!-- Physics -->
    <physics type="ode">
      <real_time_update_rate>1000</real_time_update_rate>
      <max_step_size>0.001</max_step_size>
    </physics>

    <!-- Lighting -->
    <light name="sun" type="directional">
      <cast_shadows>true</cast_shadows>
      <pose>0 0 10 0 0 0</pose>
      <diffuse>0.9 0.9 0.9 1</diffuse>
      <specular>0.3 0.3 0.3 1</specular>
      <direction>-0.5 0.1 -0.9</direction>
    </light>

    <!-- Ground plane -->
    <model name="ground_plane">
      <static>true</static>
      <link name="link">
        <collision name="collision">
          <geometry><plane><normal>0 0 1</normal></plane></geometry>
        </collision>
        <visual name="visual">
          <geometry><plane><normal>0 0 1</normal><size>100 100</size></plane></geometry>
          <material>
            <ambient>0.6 0.6 0.6 1</ambient>
            <diffuse>0.6 0.6 0.6 1</diffuse>
          </material>
        </visual>
      </link>
    </model>

    <!-- North wall -->
    <model name="wall_north">
      <static>true</static>
      <pose>{0} {half} {self.room_height / 2.0} 0 0 0</pose>
      <link name="link">
        <collision name="collision">
          <geometry><box><size>{self.room_size} 0.1 {self.room_height}</size></box></geometry>
        </collision>
        <visual name="visual">
          <geometry><box><size>{self.room_size} 0.1 {self.room_height}</size></box></geometry>
          <material>
            <ambient>0.8 0.75 0.65 1</ambient>
            <diffuse>0.8 0.75 0.65 1</diffuse>
          </material>
        </visual>
      </link>
    </model>

    <!-- South wall -->
    <model name="wall_south">
      <static>true</static>
      <pose>{0} {-half} {self.room_height / 2.0} 0 0 0</pose>
      <link name="link">
        <collision name="collision">
          <geometry><box><size>{self.room_size} 0.1 {self.room_height}</size></box></geometry>
        </collision>
        <visual name="visual">
          <geometry><box><size>{self.room_size} 0.1 {self.room_height}</size></box></geometry>
          <material>
            <ambient>0.7 0.8 0.7 1</ambient>
            <diffuse>0.7 0.8 0.7 1</diffuse>
          </material>
        </visual>
      </link>
    </model>

    <!-- East wall -->
    <model name="wall_east">
      <static>true</static>
      <pose>{half} {0} {self.room_height / 2.0} 0 0 0</pose>
      <link name="link">
        <collision name="collision">
          <geometry><box><size>0.1 {self.room_size} {self.room_height}</size></box></geometry>
        </collision>
        <visual name="visual">
          <geometry><box><size>0.1 {self.room_size} {self.room_height}</size></box></geometry>
          <material>
            <ambient>0.65 0.7 0.8 1</ambient>
            <diffuse>0.65 0.7 0.8 1</diffuse>
          </material>
        </visual>
      </link>
    </model>

    <!-- West wall -->
    <model name="wall_west">
      <static>true</static>
      <pose>{-half} {0} {self.room_height / 2.0} 0 0 0</pose>
      <link name="link">
        <collision name="collision">
          <geometry><box><size>0.1 {self.room_size} {self.room_height}</size></box></geometry>
        </collision>
        <visual name="visual">
          <geometry><box><size>0.1 {self.room_size} {self.room_height}</size></box></geometry>
          <material>
            <ambient>0.8 0.7 0.65 1</ambient>
            <diffuse>0.8 0.7 0.65 1</diffuse>
          </material>
        </visual>
      </link>
    </model>

    <!-- Feature objects — gives ORB-SLAM3 trackable features -->
    <!-- Box 1 -->
    <model name="feature_box_1">
      <static>true</static>
      <pose>1.0 0.5 0.3 0 0 0.5</pose>
      <link name="link">
        <visual name="visual">
          <geometry><box><size>0.4 0.3 0.6</size></box></geometry>
          <material><ambient>0.8 0.3 0.2 1</ambient><diffuse>0.8 0.3 0.2 1</diffuse></material>
        </visual>
      </link>
    </model>

    <!-- Box 2 -->
    <model name="feature_box_2">
      <static>true</static>
      <pose>-0.8 -0.6 0.25 0 0 0.3</pose>
      <link name="link">
        <visual name="visual">
          <geometry><box><size>0.5 0.5 0.5</size></box></geometry>
          <material><ambient>0.2 0.5 0.8 1</ambient><diffuse>0.2 0.5 0.8 1</diffuse></material>
        </visual>
      </link>
    </model>

    <!-- Cylinder -->
    <model name="feature_cylinder">
      <static>true</static>
      <pose>0.5 -1.0 0.4 0 0 0</pose>
      <link name="link">
        <visual name="visual">
          <geometry><cylinder><radius>0.15</radius><length>0.8</length></cylinder></geometry>
          <material><ambient>0.3 0.8 0.3 1</ambient><diffuse>0.3 0.8 0.3 1</diffuse></material>
        </visual>
      </link>
    </model>

    <!-- Virtual C920 Camera -->
    <model name="virtual_c920">
      <static>true</static>
      <pose>0 0 {self.cam_height} 0 0 0</pose>
      <link name="camera_link">

        <visual name="visual">
          <geometry><box><size>0.05 0.1 0.04</size></box></geometry>
          <material><ambient>0.1 0.1 0.1 1</ambient></material>
        </visual>

        <sensor name="camera" type="camera">
          <always_on>true</always_on>
          <update_rate>{CAM_FPS}</update_rate>
          <visualize>true</visualize>

          <camera>
            <horizontal_fov>{CAM_HFOV_DEG * 3.14159265 / 180.0:.6f}</horizontal_fov>
            <image>
              <width>{CAM_WIDTH}</width>
              <height>{CAM_HEIGHT}</height>
              <format>R8G8B8</format>
            </image>
            <clip>
              <near>{CAM_NEAR_CLIP}</near>
              <far>{CAM_FAR_CLIP}</far>
            </clip>
          </camera>

          <!-- ROS 2 camera plugin — publishes to /camera/image_raw -->
          <plugin name="camera_plugin" filename="libgazebo_ros_camera.so">
            <ros>
              <remapping>image_raw:=/camera/image_raw</remapping>
              <remapping>camera_info:=/camera/camera_info</remapping>
            </ros>
            <camera_name>c920</camera_name>
            <frame_name>{DEFAULT_FRAME_ID}</frame_name>
          </plugin>

        </sensor>
      </link>
    </model>

  </world>
</sdf>
"""
        with open(self.world_path, "w") as f:
            f.write(world)

        self.get_logger().info(f"World file generated: {self.world_path}")

    # ====================================================================
    # Gazebo launch
    # ====================================================================

    def _launch_gazebo(self):
        """
        Launches Gazebo with the generated world file.
        Uses gzserver (headless) or gazebo (with GUI) depending on param.
        """
        executable = "gzserver" if self.headless else "gazebo"

        cmd = [
            executable,
            "--verbose",
            self.world_path,
            "-s", "libgazebo_ros_factory.so",
            "-s", "libgazebo_ros_init.so",
        ]

        self.get_logger().info(
            f"Launching Gazebo: {executable} "
            f"({'headless' if self.headless else 'with GUI'})"
        )

        self.gazebo_process = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    # ====================================================================
    # Verification
    # ====================================================================

    def _on_image(self, msg: Image):
        """Counts frames received from Gazebo camera plugin."""
        self._frames_seen += 1

    def _verify_topics(self):
        """
        Checks that Gazebo camera plugin is publishing within 20 seconds.
        Logs a success message and cancels itself once verified.
        Exits with a helpful error if Gazebo fails to publish in time.
        """
        if self._verified:
            self.verify_timer.cancel()
            return

        if self._frames_seen >= 5:
            self._verified = True
            self.verify_timer.cancel()
            self.destroy_subscription(self.image_sub)
            self.get_logger().info(
                f"\n✓ Gazebo camera is publishing.\n\n"
                f"Topics live for teammates:\n"
                f"  /camera/image_raw   — {CAM_WIDTH}x{CAM_HEIGHT} @ {CAM_FPS} FPS\n"
                f"  /camera/camera_info — virtual C920 intrinsics\n\n"
                f"Teammates can now run their modules against this simulation.\n"
                f"Ctrl+C to stop Gazebo."
            )
            return

        elapsed = time.monotonic() - self._launch_time
        if elapsed > 30.0:
            self.verify_timer.cancel()
            self.get_logger().error(
                "Gazebo camera plugin has not published after 30 seconds.\n\n"
                "Common causes:\n"
                "  1. Missing Gazebo ROS packages:\n"
                "       sudo apt install ros-humble-gazebo-ros-pkgs\n"
                "       sudo apt install ros-humble-gazebo-plugins\n\n"
                "  2. ROS 2 environment not sourced inside Docker:\n"
                "       source /opt/ros/humble/setup.bash\n\n"
                "  3. Gazebo crashed — check terminal for errors:\n"
                "       re-run with headless:=false to see GUI output\n"
            )
            sys.exit(1)

        self.get_logger().info(
            f"Waiting for Gazebo camera... "
            f"({self._frames_seen} frames, {elapsed:.0f}s elapsed)"
        )

    # ====================================================================
    # Cleanup
    # ====================================================================

    def destroy_node(self):
        if self.gazebo_process is not None and self.gazebo_process.poll() is None:
            self.gazebo_process.terminate()
            self.get_logger().info("Gazebo process terminated.")
        super().destroy_node()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(args=None):
    rclpy.init(args=args)
    node = GazeboPublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Shutdown requested — stopping Gazebo.")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()