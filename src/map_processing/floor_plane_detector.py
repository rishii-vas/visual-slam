"""
floor_plane_detector.py — Module C2, Map Processing
=====================================================
Owner:   Person B

Purpose:
  Subscribes to the filtered point cloud from map_filter.py,
  detects the floor plane using RANSAC, aligns the entire point
  cloud so the floor is flat (Z=0), and publishes both the
  aligned cloud and the floor plane equation.

  Without floor plane detection, the 2D occupancy grid generator
  cannot correctly project 3D points onto a flat map — the
  resulting 2D map would be geometrically warped.

Subscribes to:
  /map/filtered_points   (sensor_msgs/PointCloud2)  — from map_filter.py

Publishes:
  /map/aligned_points    (sensor_msgs/PointCloud2)         — floor-aligned cloud
  /map/floor_plane       (std_msgs/Float32MultiArray)      — [a, b, c, d] plane equation

Usage:
  ros2 run map_processing floor_plane_detector
  ros2 run map_processing floor_plane_detector --ros-args -p distance_threshold:=0.02
"""

import struct
import time

import numpy as np
import open3d as o3d
import rclpy
from rclpy.node import Node
from rcl_interfaces.msg import ParameterDescriptor
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Float32MultiArray, MultiArrayDimension


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEFAULT_DISTANCE_THRESHOLD  = 0.01    # metres — RANSAC inlier threshold
DEFAULT_RANSAC_N            = 3       # points sampled per RANSAC iteration
DEFAULT_NUM_ITERATIONS      = 1000    # RANSAC iterations
DEFAULT_MIN_INLIER_RATIO    = 0.15   # minimum fraction of points on floor plane
DEFAULT_UP_VECTOR_THRESHOLD = 0.8    # dot product threshold for "upward" normal
DEFAULT_PUBLISH_RATE        = 2.0    # Hz


class FloorPlaneDetector(Node):
    """
    Detects the floor plane in a 3D point cloud using RANSAC,
    aligns the cloud so the floor is at Z=0, and publishes
    both the aligned cloud and floor plane coefficients.

    Pipeline:
      1. Receive filtered point cloud from map_filter.py
      2. Run RANSAC plane segmentation — finds largest plane
      3. Validate it is the floor (normal points upward)
      4. Compute rotation to align floor normal with Z axis
      5. Apply rotation to entire point cloud
      6. Publish aligned cloud + plane equation [a, b, c, d]
    """

    def __init__(self):
        super().__init__("floor_plane_detector")

        # ----------------------------------------------------------------
        # Declare parameters
        # ----------------------------------------------------------------
        self.declare_parameter(
            "distance_threshold", DEFAULT_DISTANCE_THRESHOLD,
            ParameterDescriptor(description="RANSAC inlier distance threshold in metres"))
        self.declare_parameter(
            "ransac_n", DEFAULT_RANSAC_N,
            ParameterDescriptor(description="Number of points sampled per RANSAC iteration"))
        self.declare_parameter(
            "num_iterations", DEFAULT_NUM_ITERATIONS,
            ParameterDescriptor(description="Number of RANSAC iterations"))
        self.declare_parameter(
            "min_inlier_ratio", DEFAULT_MIN_INLIER_RATIO,
            ParameterDescriptor(description="Minimum fraction of points required on floor plane"))
        self.declare_parameter(
            "up_vector_threshold", DEFAULT_UP_VECTOR_THRESHOLD,
            ParameterDescriptor(description="Minimum dot product of plane normal with up vector"))
        self.declare_parameter(
            "publish_rate", DEFAULT_PUBLISH_RATE,
            ParameterDescriptor(description="Rate to publish results in Hz"))

        # ----------------------------------------------------------------
        # Read parameters
        # ----------------------------------------------------------------
        self.distance_threshold  = self.get_parameter("distance_threshold").value
        self.ransac_n            = self.get_parameter("ransac_n").value
        self.num_iterations      = self.get_parameter("num_iterations").value
        self.min_inlier_ratio    = self.get_parameter("min_inlier_ratio").value
        self.up_threshold        = self.get_parameter("up_vector_threshold").value
        self.publish_rate        = self.get_parameter("publish_rate").value

        # ----------------------------------------------------------------
        # Publishers
        # ----------------------------------------------------------------
        self.aligned_pub = self.create_publisher(
            PointCloud2, "/map/aligned_points", 10)
        self.plane_pub   = self.create_publisher(
            Float32MultiArray, "/map/floor_plane", 10)

        # ----------------------------------------------------------------
        # Subscriber
        # ----------------------------------------------------------------
        self.cloud_sub = self.create_subscription(
            PointCloud2, "/map/filtered_points", self._on_filtered_points, 10)

        # ----------------------------------------------------------------
        # Internal state
        # ----------------------------------------------------------------
        self._latest_cloud    = None
        self._last_plane      = None    # cached [a, b, c, d] from last detection
        self._detection_count = 0
        self._fail_count      = 0

        # ----------------------------------------------------------------
        # Timer
        # ----------------------------------------------------------------
        period = 1.0 / self.publish_rate
        self.timer = self.create_timer(period, self._detect_and_publish)

        self.get_logger().info(
            f"\n========== FLOOR PLANE DETECTOR ==========\n"
            f"  RANSAC threshold : {self.distance_threshold}m\n"
            f"  RANSAC iterations: {self.num_iterations}\n"
            f"  Min inlier ratio : {self.min_inlier_ratio:.0%}\n"
            f"  Up threshold     : {self.up_threshold}\n"
            f"  Publish rate     : {self.publish_rate} Hz\n"
            f"==========================================\n"
        )

    # ====================================================================
    # Subscriber callback
    # ====================================================================

    def _on_filtered_points(self, msg: PointCloud2):
        """Stores latest filtered cloud for timer processing."""
        self._latest_cloud = msg

    # ====================================================================
    # Timer callback — main processing loop
    # ====================================================================

    def _detect_and_publish(self):
        """
        Called at publish_rate Hz.
        Runs floor plane detection on latest cloud and publishes results.
        Uses cached plane if detection fails on current cloud.
        """
        if self._latest_cloud is None:
            return

        points = self._pointcloud2_to_numpy(self._latest_cloud)

        if points is None or len(points) < 50:
            self.get_logger().warn(
                f"Not enough points for floor detection ({len(points) if points is not None else 0}). "
                "Need at least 50."
            )
            return

        # ---- Run RANSAC floor detection ----
        plane_model, inliers = self._detect_floor_plane(points)

        if plane_model is None:
            self._fail_count += 1
            if self._fail_count % 5 == 1:
                self.get_logger().warn(
                    "Floor plane detection failed. "
                    f"{'Using cached plane from last successful detection.' if self._last_plane is not None else 'No cached plane available yet.'}\n"
                    "Common causes:\n"
                    "  - Not enough floor points visible\n"
                    "  - Camera too close to walls\n"
                    "  - Point cloud too sparse\n"
                    "Try reducing distance_threshold or collecting more map points."
                )

            # Fall back to cached plane if available
            if self._last_plane is not None:
                plane_model = self._last_plane
            else:
                return

        # ---- Align point cloud to floor ----
        aligned_points, rotation_matrix = self._align_to_floor(points, plane_model)

        # ---- Publish ----
        now       = self.get_clock().now().to_msg()
        frame_id  = self._latest_cloud.header.frame_id

        self._publish_aligned_cloud(aligned_points, now, frame_id)
        self._publish_floor_plane(plane_model, now)

        self._last_plane       = plane_model
        self._detection_count += 1

        if self._detection_count % 10 == 1:
            a, b, c, d = plane_model
            inlier_ratio = len(inliers) / len(points)
            self.get_logger().info(
                f"Floor plane: [{a:.3f}, {b:.3f}, {c:.3f}, {d:.3f}] | "
                f"Inliers: {len(inliers)}/{len(points)} ({inlier_ratio:.1%}) | "
                f"Aligned points: {len(aligned_points)}"
            )

    # ====================================================================
    # Floor plane detection
    # ====================================================================

    def _detect_floor_plane(self, points: np.ndarray):
        """
        Detects the floor plane using RANSAC segmentation.

        Strategy:
          Run RANSAC to find the largest plane. Validate it is the floor
          by checking its normal points roughly upward. If the largest
          plane is a wall, remove it and try again (up to 3 attempts).

        Args:
            points : Nx3 numpy array

        Returns:
            (plane_model, inlier_indices) or (None, None) on failure
            plane_model is [a, b, c, d] satisfying ax+by+cz+d=0
        """
        pcd        = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points.astype(np.float64))

        remaining_pcd = pcd
        up_vector     = np.array([0.0, 0.0, 1.0])

        # Try up to 3 times — first plane found may be a wall not the floor
        for attempt in range(3):
            if len(remaining_pcd.points) < 50:
                break

            plane_model, inlier_indices = remaining_pcd.segment_plane(
                distance_threshold=self.distance_threshold,
                ransac_n=self.ransac_n,
                num_iterations=self.num_iterations,
            )

            a, b, c, d = plane_model
            normal     = np.array([a, b, c])
            normal     = normal / np.linalg.norm(normal)   # normalise

            # Check: does this plane's normal point upward?
            dot = abs(np.dot(normal, up_vector))

            # Check: does this plane have enough inliers?
            inlier_ratio = len(inlier_indices) / len(remaining_pcd.points)

            if dot >= self.up_threshold and inlier_ratio >= self.min_inlier_ratio:
                # Found the floor
                # Ensure normal points in +Z direction (not -Z)
                if np.dot(normal, up_vector) < 0:
                    plane_model = [-a, -b, -c, -d]
                return plane_model, inlier_indices

            # This plane was a wall — remove its inliers and try again
            if attempt < 2:
                all_indices   = set(range(len(remaining_pcd.points)))
                outlier_idx   = list(all_indices - set(inlier_indices))
                remaining_pcd = remaining_pcd.select_by_index(outlier_idx)
                self.get_logger().debug(
                    f"Attempt {attempt + 1}: plane normal dot={dot:.2f} "
                    f"(not floor) — trying again with {len(outlier_idx)} remaining points."
                )

        return None, None

    # ====================================================================
    # Alignment
    # ====================================================================

    def _align_to_floor(self, points: np.ndarray, plane_model: list):
        """
        Rotates the entire point cloud so the detected floor plane
        becomes Z=0 (flat ground plane).

        Method:
          1. Extract floor normal from plane equation
          2. Compute rotation matrix that maps floor normal to [0, 0, 1]
          3. Apply rotation to all points
          4. Translate so floor is at Z=0

        Args:
            points      : Nx3 numpy array (original)
            plane_model : [a, b, c, d] floor plane equation

        Returns:
            (aligned_points, rotation_matrix)
            aligned_points : Nx3 numpy array with floor at Z=0
            rotation_matrix: 3x3 numpy rotation matrix applied
        """
        a, b, c, d = plane_model
        normal     = np.array([a, b, c], dtype=np.float64)
        normal     = normal / np.linalg.norm(normal)

        up         = np.array([0.0, 0.0, 1.0])

        # Compute rotation from floor normal to up vector
        rotation_matrix = self._rotation_between_vectors(normal, up)

        # Apply rotation
        aligned = (rotation_matrix @ points.T).T

        # Translate so minimum Z (floor) is at Z=0
        min_z   = aligned[:, 2].min()
        aligned[:, 2] -= min_z

        return aligned, rotation_matrix

    def _rotation_between_vectors(
        self, vec_from: np.ndarray, vec_to: np.ndarray
    ) -> np.ndarray:
        """
        Computes the 3x3 rotation matrix that rotates vec_from to vec_to.
        Uses Rodrigues' rotation formula.

        Args:
            vec_from : unit vector (source direction)
            vec_to   : unit vector (target direction)

        Returns:
            3x3 rotation matrix
        """
        # Handle case where vectors are already aligned
        dot = np.dot(vec_from, vec_to)
        if dot > 0.9999:
            return np.eye(3)
        if dot < -0.9999:
            # 180 degree rotation — find perpendicular axis
            perp = np.array([1.0, 0.0, 0.0])
            if abs(vec_from[0]) > 0.9:
                perp = np.array([0.0, 1.0, 0.0])
            axis = np.cross(vec_from, perp)
            axis = axis / np.linalg.norm(axis)
            # 180 degree rotation around axis
            K = np.array([
                [    0, -axis[2],  axis[1]],
                [ axis[2],     0, -axis[0]],
                [-axis[1],  axis[0],     0],
            ])
            return np.eye(3) + 2.0 * K @ K

        # General case — Rodrigues' formula
        axis  = np.cross(vec_from, vec_to)
        s     = np.linalg.norm(axis)
        axis  = axis / s

        K = np.array([
            [     0, -axis[2],  axis[1]],
            [ axis[2],      0, -axis[0]],
            [-axis[1],  axis[0],      0],
        ])

        R = np.eye(3) + K + K @ K * ((1 - dot) / (s * s))
        return R

    # ====================================================================
    # Publishers
    # ====================================================================

    def _publish_aligned_cloud(self, points: np.ndarray, stamp, frame_id: str):
        """Publishes floor-aligned point cloud as PointCloud2."""
        msg              = PointCloud2()
        msg.header.stamp = stamp
        msg.header.frame_id = frame_id

        msg.fields = [
            PointField(name="x", offset=0,  datatype=PointField.FLOAT32, count=1),
            PointField(name="y", offset=4,  datatype=PointField.FLOAT32, count=1),
            PointField(name="z", offset=8,  datatype=PointField.FLOAT32, count=1),
        ]
        msg.point_step   = 12
        msg.height       = 1
        msg.width        = len(points)
        msg.row_step     = msg.point_step * msg.width
        msg.is_dense     = True
        msg.is_bigendian = False

        buffer = []
        for p in points:
            buffer.append(struct.pack("fff", float(p[0]), float(p[1]), float(p[2])))
        msg.data = b"".join(buffer)

        self.aligned_pub.publish(msg)

    def _publish_floor_plane(self, plane_model: list, stamp):
        """
        Publishes floor plane equation [a, b, c, d] as Float32MultiArray.
        Satisfies: ax + by + cz + d = 0
        """
        msg                         = Float32MultiArray()
        msg.data                    = [float(v) for v in plane_model]
        dim                         = MultiArrayDimension()
        dim.label                   = "plane_coefficients"
        dim.size                    = 4
        dim.stride                  = 4
        msg.layout.dim              = [dim]
        msg.layout.data_offset      = 0
        self.plane_pub.publish(msg)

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
                self.get_logger().error("PointCloud2 missing x, y, or z fields.")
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
    node = FloorPlaneDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Shutdown requested — stopping floor_plane_detector.")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()