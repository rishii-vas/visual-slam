"""
full_pipeline.launch.py — Visual SLAM Project
===============================================
Owner:   Divyansh

Purpose:
  Launches the complete Visual SLAM pipeline with a single command.
  All 8 critical path nodes start in the correct order with
  correct parameters.

  Supports three modes via the 'mode' launch argument:
    mock     — full pipeline using synthetic/bag data (default)
               no hardware needed, for development and testing
    real     — full pipeline using physical C920 camera
               requires camera connected and calibration done
    sim      — full pipeline using Gazebo simulation
               requires Gazebo installed

Usage:
  # Mock mode — works on any machine, no hardware needed
  ros2 launch visual_slam full_pipeline.launch.py

  # Real camera mode
  ros2 launch visual_slam full_pipeline.launch.py mode:=real

  # Gazebo simulation mode
  ros2 launch visual_slam full_pipeline.launch.py mode:=sim

  # Override any parameter
  ros2 launch visual_slam full_pipeline.launch.py mode:=mock slam_fps:=15

  # Headless — no RViz2 (useful on Pi 4)
  ros2 launch visual_slam full_pipeline.launch.py headless:=true
"""

import os

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    GroupAction,
    LogInfo,
    OpaqueFunction,
    TimerAction,
)
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


# ---------------------------------------------------------------------------
# Helper — build node list based on resolved launch arguments
# ---------------------------------------------------------------------------

def generate_nodes(context, *args, **kwargs):
    """
    OpaqueFunction that reads resolved launch argument values
    and returns the correct set of nodes for the chosen mode.

    Using OpaqueFunction allows us to read the actual string value
    of 'mode' at launch time and branch accordingly.
    """

    mode       = LaunchConfiguration("mode").perform(context)
    headless   = LaunchConfiguration("headless").perform(context)
    slam_fps   = LaunchConfiguration("slam_fps").perform(context)
    resolution = LaunchConfiguration("resolution").perform(context)

    use_mock   = "true" if mode in ("mock", "sim") else "false"
    use_sim    = "true" if mode == "sim" else "false"
    use_rviz   = "false" if headless == "true" else "true"

    nodes = []

    # ----------------------------------------------------------------
    # Startup log
    # ----------------------------------------------------------------
    nodes.append(LogInfo(msg=(
        f"\n"
        f"╔══════════════════════════════════════════╗\n"
        f"║        VISUAL SLAM PIPELINE              ║\n"
        f"║        Mode     : {mode:<22} ║\n"
        f"║        Headless : {headless:<22} ║\n"
        f"╚══════════════════════════════════════════╝\n"
    )))

    # ----------------------------------------------------------------
    # Node 1 — Sensor Layer
    # Starts immediately — provides /camera/image_raw
    # ----------------------------------------------------------------
    if mode == "mock":
        # Use synthetic mock — no hardware, no bag file needed
        nodes.append(Node(
            package    = "sensor_layer",
            executable = "sensor_mock",
            name       = "sensor_mock",
            output     = "screen",
            parameters = [{
                "mode":       "synthetic",
                "image_width":  640,
                "image_height": 480,
                "fps":          30,
            }],
        ))

    elif mode == "real":
        # Use physical C920
        nodes.append(Node(
            package    = "sensor_layer",
            executable = "sensor_node",
            name       = "sensor_node",
            output     = "screen",
            parameters = [{
                "device":           "/dev/video0",
                "image_width":      640,
                "image_height":     480,
                "fps":              30,
                "calibration_file": "config/camera_calibration.yaml",
                "use_mock":         False,
            }],
        ))

    elif mode == "sim":
        # Use Gazebo virtual camera
        nodes.append(Node(
            package    = "sensor_layer",
            executable = "gazebo_publisher",
            name       = "gazebo_publisher",
            output     = "screen",
            parameters = [{
                "room_size":   4.0,
                "room_height": 2.5,
                "cam_height":  1.0,
                "headless":    headless == "true",
            }],
        ))

    # ----------------------------------------------------------------
    # Node 2 — SLAM Core
    # Delayed 3 seconds — waits for sensor to start publishing
    # ----------------------------------------------------------------
    nodes.append(TimerAction(
        period = 3.0,
        actions = [
            LogInfo(msg="Starting SLAM Core..."),
            Node(
                package    = "slam_core",
                executable = "slam_node",
                name       = "slam_node",
                output     = "screen",
                parameters = [{
                    "use_mock":        use_mock == "true",
                    "vocab_path":      "config/ORBvoc.txt",
                    "slam_config":     "config/slam_config.yaml",
                    "calibration_file":"config/camera_calibration.yaml",
                    "publish_rate":    int(slam_fps),
                }],
            ),
        ],
    ))

    # ----------------------------------------------------------------
    # Node 3 — Map Filter
    # Delayed 5 seconds — waits for SLAM to produce map points
    # ----------------------------------------------------------------
    nodes.append(TimerAction(
        period = 5.0,
        actions = [
            LogInfo(msg="Starting Map Processing..."),
            Node(
                package    = "map_processing",
                executable = "map_filter",
                name       = "map_filter",
                output     = "screen",
                parameters = [{
                    "voxel_size":    0.05,
                    "nb_neighbors":  20,
                    "std_ratio":     2.0,
                    "max_range":     8.0,
                    "publish_rate":  2.0,
                }],
            ),
        ],
    ))

    # ----------------------------------------------------------------
    # Node 4 — Floor Plane Detector
    # Delayed 5 seconds — runs alongside map filter
    # ----------------------------------------------------------------
    nodes.append(TimerAction(
        period = 5.0,
        actions = [
            Node(
                package    = "map_processing",
                executable = "floor_plane_detector",
                name       = "floor_plane_detector",
                output     = "screen",
                parameters = [{
                    "distance_threshold": 0.01,
                    "num_iterations":     1000,
                    "publish_rate":       2.0,
                }],
            ),
        ],
    ))

    # ----------------------------------------------------------------
    # Node 5 — Occupancy Grid Publisher
    # Delayed 8 seconds — waits for floor plane to be detected
    # ----------------------------------------------------------------
    nodes.append(TimerAction(
        period = 8.0,
        actions = [
            LogInfo(msg="Starting Occupancy Grid Publisher..."),
            Node(
                package    = "map_processing",
                executable = "occupancy_grid_pub",
                name       = "occupancy_grid_pub",
                output     = "screen",
                parameters = [{
                    "resolution":       float(resolution),
                    "min_height":       0.1,
                    "max_height":       2.0,
                    "grid_padding":     1.0,
                    "publish_rate":     1.0,
                    "morph_iterations": 2,
                }],
            ),
        ],
    ))

    # ----------------------------------------------------------------
    # Node 6 — Trajectory Display
    # Delayed 5 seconds — waits for SLAM poses
    # ----------------------------------------------------------------
    nodes.append(TimerAction(
        period = 5.0,
        actions = [
            LogInfo(msg="Starting Visualization..."),
            Node(
                package    = "visualization_ai",
                executable = "trajectory_display",
                name       = "trajectory_display",
                output     = "screen",
                parameters = [{
                    "max_poses":     1000,
                    "min_pose_dist": 0.02,
                    "publish_rate":  5.0,
                    "status_rate":   2.0,
                }],
            ),
        ],
    ))

    # ----------------------------------------------------------------
    # Node 7 — Map Overlay
    # Delayed 10 seconds — waits for both map and trajectory
    # ----------------------------------------------------------------
    nodes.append(TimerAction(
        period = 10.0,
        actions = [
            Node(
                package    = "visualization_ai",
                executable = "map_overlay",
                name       = "map_overlay",
                output     = "screen",
                parameters = [{
                    "publish_rate":         2.0,
                    "scale":                2,
                    "trajectory_thickness": 2,
                }],
            ),
        ],
    ))

    # ----------------------------------------------------------------
    # Node 8 — Dashboard
    # Delayed 6 seconds — waits for status topics
    # ----------------------------------------------------------------
    nodes.append(TimerAction(
        period = 6.0,
        actions = [
            Node(
                package    = "visualization_ai",
                executable = "dashboard_node",
                name       = "dashboard_node",
                output     = "screen",
                parameters = [{
                    "refresh_rate":  1.0,
                    "timeout":       3.0,
                    "warn_fps":      10.0,
                    "warn_health":   0.4,
                    "warn_features": 200,
                }],
            ),
        ],
    ))

    # ----------------------------------------------------------------
    # RViz2 — only if not headless
    # Delayed 12 seconds — waits for all topics to be live
    # ----------------------------------------------------------------
    if use_rviz == "true":
        rviz_config = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "config", "rviz_config.rviz"
        )
        if os.path.isfile(rviz_config):
            nodes.append(TimerAction(
                period = 12.0,
                actions = [
                    LogInfo(msg="Starting RViz2..."),
                    Node(
                        package    = "rviz2",
                        executable = "rviz2",
                        name       = "rviz2",
                        output     = "screen",
                        arguments  = ["-d", rviz_config],
                    ),
                ],
            ))
        else:
            nodes.append(TimerAction(
                period = 12.0,
                actions = [
                    LogInfo(msg=(
                        "RViz2 config not found at config/rviz_config.rviz — "
                        "launching RViz2 without config. "
                        "Add Map, Path, Image, and PointCloud2 displays manually."
                    )),
                    Node(
                        package    = "rviz2",
                        executable = "rviz2",
                        name       = "rviz2",
                        output     = "screen",
                    ),
                ],
            ))

    return nodes


# ---------------------------------------------------------------------------
# Launch description
# ---------------------------------------------------------------------------

def generate_launch_description():

    # ----------------------------------------------------------------
    # Declare launch arguments
    # ----------------------------------------------------------------
    declared_args = [

        DeclareLaunchArgument(
            "mode",
            default_value = "mock",
            description   = (
                "Pipeline mode: "
                "'mock' (synthetic data, no hardware), "
                "'real' (physical C920 camera), "
                "'sim' (Gazebo simulation)"
            ),
        ),

        DeclareLaunchArgument(
            "headless",
            default_value = "false",
            description   = (
                "If true, skip RViz2. "
                "Use on Pi 4 or any machine without a display."
            ),
        ),

        DeclareLaunchArgument(
            "slam_fps",
            default_value = "30",
            description   = "Target SLAM publish rate in Hz. Use 15 on Pi 4.",
        ),

        DeclareLaunchArgument(
            "resolution",
            default_value = "0.05",
            description   = "Occupancy grid resolution in metres per cell.",
        ),
    ]

    return LaunchDescription(
        declared_args + [OpaqueFunction(function=generate_nodes)]
    )