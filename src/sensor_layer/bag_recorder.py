"""
bag_recorder.py — Module A1, Sensor Layer
==========================================
Purpose:
  Records live C920 camera sessions to a ROS 2 .db3 bag file.
  The recorded bag is the team's shared development asset —
  every teammate uses it to develop their module without
  needing the physical camera present.

  Records both topics the sensor layer publishes:
    /camera/image_raw   (sensor_msgs/Image)
    /camera/camera_info (sensor_msgs/CameraInfo)

Usage:
  ros2 run sensor_layer bag_recorder
  ros2 run sensor_layer bag_recorder --ros-args -p duration:=60
  ros2 run sensor_layer bag_recorder --ros-args -p output_dir:=bags/session2

  Stop early at any time with Ctrl+C — partial bag is still valid.

Notes:
  - sensor_node.py must be running before this node is launched
  - Bag file is saved to bags/ by default
  - Existing bags are never overwritten — timestamped filenames used
  - After recording, commit the .db3 file to GitHub so teammates can pull it
"""

import os
import sys
import time
import subprocess
import signal
from datetime import datetime

import rclpy
from rclpy.node import Node
from rcl_interfaces.msg import ParameterDescriptor
from sensor_msgs.msg import Image, CameraInfo


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEFAULT_OUTPUT_DIR    = "bags"
DEFAULT_DURATION      = 0        # 0 = record until Ctrl+C
DEFAULT_MIN_DURATION  = 10       # warn if session shorter than this (seconds)
DEFAULT_FRAME_ID      = "camera"


class BagRecorder(Node):
    """
    Monitors /camera/image_raw and /camera/camera_info to verify
    the sensor_node is publishing, then launches ros2 bag record
    as a subprocess to capture both topics to disk.

    Handles:
      - Verifying sensor_node is live before starting
      - Timestamped output filenames so nothing is overwritten
      - Graceful shutdown on Ctrl+C or timeout
      - Post-recording summary (duration, estimated file size, path)
    """

    def __init__(self):
        super().__init__("bag_recorder")

        # ----------------------------------------------------------------
        # Declare parameters
        # ----------------------------------------------------------------
        self.declare_parameter(
            "output_dir", DEFAULT_OUTPUT_DIR,
            ParameterDescriptor(description="Directory to save bag files"))
        self.declare_parameter(
            "duration", DEFAULT_DURATION,
            ParameterDescriptor(description="Recording duration in seconds. 0 = until Ctrl+C"))
        self.declare_parameter(
            "min_duration", DEFAULT_MIN_DURATION,
            ParameterDescriptor(description="Warn if recording shorter than this many seconds"))

        # ----------------------------------------------------------------
        # Read parameters
        # ----------------------------------------------------------------
        self.output_dir   = self.get_parameter("output_dir").value
        self.duration     = self.get_parameter("duration").value
        self.min_duration = self.get_parameter("min_duration").value

        # ----------------------------------------------------------------
        # Internal state
        # ----------------------------------------------------------------
        self.record_process  = None
        self.recording_start = None
        self.output_path     = None
        self._sensor_live    = False
        self._frames_seen    = 0

        # ----------------------------------------------------------------
        # Subscriber — used only to verify sensor_node is publishing
        # before we start recording
        # ----------------------------------------------------------------
        self.image_sub = self.create_subscription(
            Image,
            "/camera/image_raw",
            self._on_image,
            10
        )

        # ----------------------------------------------------------------
        # Ensure output directory exists
        # ----------------------------------------------------------------
        os.makedirs(self.output_dir, exist_ok=True)

        # ----------------------------------------------------------------
        # Wait briefly for sensor_node, then start recording
        # ----------------------------------------------------------------
        self.get_logger().info(
            "Waiting for sensor_node to publish on /camera/image_raw..."
        )
        self._check_timer = self.create_timer(1.0, self._check_sensor_and_start)

    # ====================================================================
    # Sensor check — waits until sensor_node is confirmed live
    # ====================================================================

    def _on_image(self, msg: Image):
        """Counts incoming frames — used to confirm sensor_node is live."""
        self._frames_seen += 1

    def _check_sensor_and_start(self):
        """
        Called every second until sensor_node is confirmed live.
        Once at least 5 frames have arrived, starts recording.
        Gives up after 15 seconds with a helpful error message.
        """
        elapsed = (
            time.monotonic() - self._check_start
            if hasattr(self, "_check_start")
            else 0.0
        )

        if not hasattr(self, "_check_start"):
            self._check_start = time.monotonic()

        if self._frames_seen >= 5:
            self._check_timer.cancel()
            self.destroy_subscription(self.image_sub)
            self._start_recording()
            return

        elapsed = time.monotonic() - self._check_start
        if elapsed > 15.0:
            self._check_timer.cancel()
            self.get_logger().error(
                "sensor_node does not appear to be publishing on /camera/image_raw.\n"
                "Start sensor_node first:\n"
                "  ros2 run sensor_layer sensor_node\n"
                "Then relaunch bag_recorder."
            )
            sys.exit(1)

        self.get_logger().info(
            f"Waiting for sensor_node... ({self._frames_seen} frames received, "
            f"{15 - int(elapsed):.0f}s before timeout)"
        )

    # ====================================================================
    # Recording
    # ====================================================================

    def _build_output_path(self) -> str:
        """
        Builds a timestamped output path so existing bags are never
        overwritten.
        Example: bags/session_2024_03_15_14_30_22
        """
        timestamp = datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
        return os.path.join(self.output_dir, f"session_{timestamp}")

    def _start_recording(self):
        """
        Launches ros2 bag record as a subprocess capturing both
        /camera/image_raw and /camera/camera_info.
        """
        self.output_path     = self._build_output_path()
        self.recording_start = time.monotonic()

        topics = ["/camera/image_raw", "/camera/camera_info"]

        cmd = [
            "ros2", "bag", "record",
            "--output", self.output_path,
        ] + topics

        self.get_logger().info(
            f"Recording started:\n"
            f"  Output : {self.output_path}\n"
            f"  Topics : {', '.join(topics)}\n"
            f"  Duration: {'until Ctrl+C' if self.duration == 0 else f'{self.duration}s'}\n\n"
            "Walk the camera slowly around the room covering:\n"
            "  - All four walls\n"
            "  - At least two full slow loops\n"
            "  - Varied distances from walls (0.5m to 2m)\n"
            "  - Consistent lighting — no flashing or rapid changes\n\n"
            "Press Ctrl+C when done."
        )

        self.record_process = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        # ---- Duration timer (if set) ----
        if self.duration > 0:
            self.stop_timer = self.create_timer(
                float(self.duration),
                self._stop_recording_on_timeout
            )

        # ---- Progress logger — prints elapsed time every 10 seconds ----
        self.progress_timer = self.create_timer(10.0, self._log_progress)

    def _log_progress(self):
        """Logs elapsed recording time every 10 seconds."""
        if self.recording_start is None:
            return
        elapsed = time.monotonic() - self.recording_start
        self.get_logger().info(
            f"Recording in progress — {elapsed:.0f}s elapsed. "
            f"Ctrl+C to stop."
        )

    def _stop_recording_on_timeout(self):
        """Called when duration param is set and time is up."""
        self.get_logger().info(
            f"Target duration of {self.duration}s reached — stopping."
        )
        self._finalise_recording()
        rclpy.shutdown()

    def _finalise_recording(self):
        """
        Terminates the ros2 bag record subprocess and prints
        a post-recording summary.
        """
        if self.record_process is None:
            return

        if self.record_process.poll() is None:
            self.record_process.send_signal(signal.SIGINT)
            self.record_process.wait(timeout=5)

        elapsed = (
            time.monotonic() - self.recording_start
            if self.recording_start
            else 0.0
        )

        # ---- Warn if session was very short ----
        if elapsed < self.min_duration:
            self.get_logger().warn(
                f"Recording was only {elapsed:.1f}s — shorter than recommended "
                f"minimum of {self.min_duration}s.\n"
                "Short sessions may not give ORB-SLAM3 enough data to initialise.\n"
                "Re-record with a longer session if SLAM fails to initialise."
            )

        # ---- Estimate file size ----
        size_str = self._get_directory_size(self.output_path)

        self.get_logger().info(
            f"\n========== RECORDING COMPLETE ==========\n"
            f"  Path     : {self.output_path}\n"
            f"  Duration : {elapsed:.1f}s\n"
            f"  Size     : {size_str}\n"
            f"=========================================\n\n"
            f"Next steps:\n"
            f"  1. Verify the bag plays back correctly:\n"
            f"       ros2 bag play {self.output_path} --loop\n"
            f"       ros2 topic hz /camera/image_raw\n\n"
            f"  2. Rename to standard name if this is the team's shared bag:\n"
            f"       mv {self.output_path} bags/test_room_run1\n\n"
            f"  3. Commit to GitHub so teammates can pull it:\n"
            f"       git add bags/\n"
            f"       git commit -m '[sensor] add recorded bag file'\n"
            f"       git push origin feature/bag-recorder"
        )

    def _get_directory_size(self, path: str) -> str:
        """Returns human readable size of directory. Returns 'unknown' on error."""
        try:
            total = 0
            for dirpath, _, filenames in os.walk(path):
                for f in filenames:
                    fp = os.path.join(dirpath, f)
                    if os.path.isfile(fp):
                        total += os.path.getsize(fp)
            if total < 1024 ** 2:
                return f"{total / 1024:.1f} KB"
            elif total < 1024 ** 3:
                return f"{total / (1024 ** 2):.1f} MB"
            else:
                return f"{total / (1024 ** 3):.2f} GB"
        except Exception:
            return "unknown"

    # ====================================================================
    # Cleanup
    # ====================================================================

    def destroy_node(self):
        self._finalise_recording()
        super().destroy_node()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(args=None):
    rclpy.init(args=args)
    node = BagRecorder()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Ctrl+C received — finalising recording.")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()