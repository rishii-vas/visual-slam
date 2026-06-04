"""
map_filter.py — Module C1, Map Processing
==========================================
Owner:   Karthik

Purpose:
  Subscribes to the raw 3D point cloud from ORB-SLAM3, removes
  noise and outlier points, and publishes a clean point cloud
  for downstream processing.

  Raw ORB-SLAM3 point clouds contain:
    - Statistical outliers from triangulation errors
    - Spurious points from moving objects (people walking through)
    - Duplicate points from overlapping keyframes
    - Points far outside the room bounds

  This node removes all of the above before passing the cloud
  to floor_plane_detector.py.

Subscribes to:
  /slam/map_points       (sensor_msgs/PointCloud2)  — raw from ORB-SLAM3

Publishes:
  /map/filtered_points   (sensor_msgs/PointCloud2)  — cleaned point cloud

Usage:
  ros2 run map_processing map_filter
  ros2 run map_processing map_filter --ros-args -p voxel_size:=0.03
"""

import struct
import time

import numpy as np
import open3d as o3d
import rclpy
from rclpy.node import Node
from rcl_interfaces.msg import ParameterDescriptor
from sensor_msgs.msg import PointCloud2, PointField


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEFAULT_VOXEL_SIZE       = 0.05    # metres — voxel downsampling resolution
DEFAULT_NB_NEIGHBORS     = 20      # statistical outlier removal neighbors
DEFAULT_STD_RATIO        = 2.0     # statistical outlier removal std ratio
DEFAULT_MAX_RANGE        = 8.0     # metres — discard points beyond this
DEFAULT_MIN_HEIGHT       = -0.5    # metres — discard points below this
DEFAULT_MAX_HEIGHT       = 3.0     # metres — discard points above this
DEFAULT_PUBLISH_RATE     = 2.0     # Hz — how often to publish filtered cloud


class MapFilter(Node):
    """
    Cleans raw ORB-SLAM3 point cloud using three sequential filters:

      1. Range filter    — removes points beyond room bounds
      2. Voxel filter    — downsamples to reduce density and duplicates
      3. Statistical filter — removes isolated outlier points

    Publishes cleaned cloud to /map/filtered_points for
    floor_plane_detector.py to consume.
    """

    def __init__(self):
        super().__init__("map_filter")

        # ----------------------------------------------------------------
        # Declare parameters
        # ----------------------------------------------------------------
        self.declare_parameter(
            "voxel_size", DEFAULT_VOXEL_SIZE,
            ParameterDescriptor(description="Voxel size for downsampling in metres"))
        self.declare_parameter(
            "nb_neighbors", DEFAULT_NB_NEIGHBORS,
            ParameterDescriptor(description="Number of neighbors for statistical outlier removal"))
        self.declare_parameter(
            "std_ratio", DEFAULT_STD_RATIO,
            ParameterDescriptor(description="Std deviation ratio for outlier removal"))
        self.declare_parameter(
            "max_range", DEFAULT_MAX_RANGE,
            ParameterDescriptor(description="Maximum point distance from origin in metres"))
        self.declare_parameter(
            "min_height", DEFAULT_MIN_HEIGHT,
            ParameterDescriptor(description="Minimum point height in metres"))
        self.declare_parameter(
            "max_height", DEFAULT_MAX_HEIGHT,
            ParameterDescriptor(description="Maximum point height in metres"))
        self.declare_parameter(
            "publish_rate", DEFAULT_PUBLISH_RATE,
            ParameterDescriptor(description="Rate to publish filtered cloud in Hz"))

        # ----------------------------------------------------------------
        # Read parameters
        # ----------------------------------------------------------------
        self.voxel_size   = self.get_parameter("voxel_size").value
        self.nb_neighbors = self.get_parameter("nb_neighbors").value
        self.std_ratio    = self.get_parameter("std_ratio").value
        self.max_range    = self.get_parameter("max_range").value
        self.min_height   = self.get_parameter("min_height").value
        self.max_height   = self.get_parameter("max_height").value
        self.publish_rate = self.get_parameter("publish_rate").value

        # ----------------------------------------------------------------
        # Publishers and subscribers
        # ----------------------------------------------------------------
        self.filtered_pub = self.create_publisher(
            PointCloud2, "/map/filtered_points", 10)

        self.cloud_sub = self.create_subscription(
            PointCloud2, "/slam/map_points", self._on_map_points, 10)

        # ----------------------------------------------------------------
        # Internal state
        # ----------------------------------------------------------------
        self._latest_cloud   = None   # most recent raw cloud
        self._last_published = 0.0    # timestamp of last publish
        self._total_received = 0
        self._total_filtered = 0

        # ----------------------------------------------------------------
        # Timer — publishes at controlled rate regardless of input rate
        # ----------------------------------------------------------------
        period = 1.0 / self.publish_rate
        self.timer = self.create_timer(period, self._filter_and_publish)

        self.get_logger().info(
            f"\n========== MAP FILTER ==========\n"
            f"  Voxel size   : {self.voxel_size}m\n"
            f"  Neighbors    : {self.nb_neighbors}\n"
            f"  Std ratio    : {self.std_ratio}\n"
            f"  Max range    : {self.max_range}m\n"
            f"  Height range : {self.min_height}m to {self.max_height}m\n"
            f"  Publish rate : {self.publish_rate} Hz\n"
            f"=================================\n"
        )

    # ====================================================================
    # Subscriber callback
    # ====================================================================

    def _on_map_points(self, msg: PointCloud2):
        """
        Stores the latest raw point cloud.
        Does not process inline — processing happens on the timer
        to decouple input rate from processing rate.
        """
        self._latest_cloud   = msg
        self._total_received += 1

    # ====================================================================
    # Timer callback — main processing loop
    # ====================================================================

    def _filter_and_publish(self):
        """
        Called at publish_rate Hz.
        Converts latest cloud to Open3D, applies all filters,
        converts back to PointCloud2 and publishes.
        """
        if self._latest_cloud is None:
            return

        msg = self._latest_cloud

        # ---- Convert PointCloud2 to numpy array ----
        points = self._pointcloud2_to_numpy(msg)

        if points is None or len(points) < 10:
            self.get_logger().warn(
                f"Point cloud too small to filter ({len(points) if points is not None else 0} points). "
                "Waiting for more map points from SLAM."
            )
            return

        raw_count = len(points)

        # ---- Apply filters in sequence ----
        points = self._range_filter(points)
        points = self._height_filter(points)

        if len(points) < 10:
            self.get_logger().warn(
                "Too few points remain after range/height filter. "
                "Check min_height, max_height, max_range parameters."
            )
            return

        pcd    = self._numpy_to_open3d(points)
        pcd    = self._voxel_filter(pcd)
        pcd    = self._statistical_filter(pcd)

        filtered_points = np.asarray(pcd.points)
        filtered_count  = len(filtered_points)

        if filtered_count < 10:
            self.get_logger().warn(
                "Too few points after statistical filter. "
                "Consider increasing std_ratio or reducing nb_neighbors."
            )
            return

        # ---- Publish ----
        now        = self.get_clock().now().to_msg()
        cloud_msg  = self._numpy_to_pointcloud2(filtered_points, now, msg.header.frame_id)
        self.filtered_pub.publish(cloud_msg)

        self._total_filtered += 1

        # Log stats every 10 publishes
        if self._total_filtered % 10 == 0:
            reduction = (1.0 - filtered_count / raw_count) * 100 if raw_count > 0 else 0
            self.get_logger().info(
                f"Filtered cloud: {raw_count} → {filtered_count} points "
                f"({reduction:.1f}% reduction)"
            )

    # ====================================================================
    # Filters
    # ====================================================================

    def _range_filter(self, points: np.ndarray) -> np.ndarray:
        """
        Removes points beyond max_range from the origin.
        Eliminates stray triangulation points far outside the room.

        Args:
            points : Nx3 numpy array

        Returns:
            Filtered Nx3 numpy array
        """
        distances = np.linalg.norm(points[:, :2], axis=1)  # XY distance only
        mask      = distances <= self.max_range
        return points[mask]

    def _height_filter(self, points: np.ndarray) -> np.ndarray:
        """
        Removes points outside the valid height range.
        Eliminates ceiling reflections and floor noise.

        Args:
            points : Nx3 numpy array

        Returns:
            Filtered Nx3 numpy array
        """
        mask = (points[:, 2] >= self.min_height) & (points[:, 2] <= self.max_height)
        return points[mask]

    def _voxel_filter(self, pcd: o3d.geometry.PointCloud) -> o3d.geometry.PointCloud:
        """
        Downsamples point cloud using voxel grid.
        Divides space into voxels of size voxel_size — keeps one
        point per voxel (the centroid).

        Reduces density and removes duplicate points from
        overlapping keyframes.

        Args:
            pcd : Open3D PointCloud

        Returns:
            Downsampled Open3D PointCloud
        """
        return pcd.voxel_down_sample(voxel_size=self.voxel_size)

    def _statistical_filter(self, pcd: o3d.geometry.PointCloud) -> o3d.geometry.PointCloud:
        """
        Removes statistical outliers.

        For each point, computes mean distance to its nb_neighbors
        nearest neighbors. Points whose mean distance is more than
        std_ratio standard deviations above the global mean are removed.

        This eliminates isolated noise points that voxel filtering misses.

        Args:
            pcd : Open3D PointCloud

        Returns:
            Filtered Open3D PointCloud (inliers only)
        """
        if len(pcd.points) < self.nb_neighbors + 1:
            return pcd   # not enough points to run statistical filter

        filtered_pcd, _ = pcd.remove_statistical_outlier(
            nb_neighbors=self.nb_neighbors,
            std_ratio=self.std_ratio,
        )
        return filtered_pcd

    # ====================================================================
    # Format conversion helpers
    # ====================================================================

    def _pointcloud2_to_numpy(self, msg: PointCloud2) -> np.ndarray:
        """
        Converts sensor_msgs/PointCloud2 to Nx3 numpy array.

        Reads binary point data from message, unpacks x, y, z floats
        for each point.

        Args:
            msg : PointCloud2 message

        Returns:
            Nx3 numpy array of float32, or None on error
        """
        try:
            # Find x, y, z field offsets from message definition
            field_offsets = {}
            for field in msg.fields:
                if field.name in ("x", "y", "z"):
                    field_offsets[field.name] = field.offset

            if not all(k in field_offsets for k in ("x", "y", "z")):
                self.get_logger().error("PointCloud2 message missing x, y, or z fields.")
                return None

            points = []
            for i in range(msg.width * msg.height):
                offset = i * msg.point_step
                x = struct.unpack_from("f", msg.data, offset + field_offsets["x"])[0]
                y = struct.unpack_from("f", msg.data, offset + field_offsets["y"])[0]
                z = struct.unpack_from("f", msg.data, offset + field_offsets["z"])[0]

                # Skip NaN and Inf points
                if not (np.isfinite(x) and np.isfinite(y) and np.isfinite(z)):
                    continue

                points.append([x, y, z])

            return np.array(points, dtype=np.float32) if points else np.empty((0, 3))

        except Exception as e:
            self.get_logger().error(f"Failed to parse PointCloud2: {e}")
            return None

    def _numpy_to_open3d(self, points: np.ndarray) -> o3d.geometry.PointCloud:
        """
        Converts Nx3 numpy array to Open3D PointCloud.

        Args:
            points : Nx3 numpy array

        Returns:
            Open3D PointCloud
        """
        pcd        = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points.astype(np.float64))
        return pcd

    def _numpy_to_pointcloud2(
        self,
        points: np.ndarray,
        stamp,
        frame_id: str,
    ) -> PointCloud2:
        """
        Converts Nx3 numpy array back to sensor_msgs/PointCloud2.

        Args:
            points   : Nx3 numpy array
            stamp    : ROS 2 timestamp
            frame_id : TF frame ID

        Returns:
            PointCloud2 message
        """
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

        return msg


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(args=None):
    rclpy.init(args=args)
    node = MapFilter()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Shutdown requested — stopping map_filter.")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()