"""
object_detection.py — Module D2, Visualization & AI
=====================================================
Owner:   Yashvardhan

Purpose:
  Detects and tracks objects in the camera feed using YOLOv8 (Ultralytics).
  Publishes detection results for dashboard display and logs statistics
  to aid in pipeline debugging and scene analysis.

  This node is non-critical — it does not affect SLAM or map processing.
  If YOLO is not installed or fails to load, the node exits gracefully
  with a warning but does not crash any dependent nodes.

Subscribes to:
  /camera/image_raw       (sensor_msgs/Image)   — raw camera feed

Publishes:
  /viz/object_detections  (std_msgs/String)     — JSON detection results
  /viz/annotated_image    (sensor_msgs/Image)   — annotated debug image (optional)

Usage:
  ros2 run visualization_ai object_detection
  ros2 run visualization_ai object_detection --ros-args -p confidence:=0.5
  ros2 run visualization_ai object_detection --ros-args -p publish_image:=false

Dependencies:
  pip install ultralytics opencv-python
  Also requires YOLOv8 model (downloaded automatically on first run)
"""

import json
import time
import os
from collections import deque

import rclpy
from rclpy.node import Node
from rcl_interfaces.msg import ParameterDescriptor

from sensor_msgs.msg import Image
from std_msgs.msg import String
from cv_bridge import CvBridge

# Try to import YOLO — gracefully handle missing dependency
try:
    from ultralytics import YOLO
    ULTRALYTICS_AVAILABLE = True
except ImportError:
    ULTRALYTICS_AVAILABLE = False
    YOLO = None


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEFAULT_MODEL_NAME       = "yolov8n.pt"       # nano model (fastest)
DEFAULT_CONFIDENCE       = 0.5               # detection confidence threshold
DEFAULT_IOU              = 0.45              # NMS IoU threshold
DEFAULT_PUBLISH_IMAGE    = True              # publish annotated images
DEFAULT_PUBLISH_RATE     = 5.0               # Hz — limit publish rate
DEFAULT_FPS_PRINT_RATE   = 30                # frames between FPS logs

# COCO class names that are useful for SLAM/scene analysis
INTERESTING_CLASSES = {
    0: "person",
    56: "chair",
    57: "couch",
    58: "potted plant",
    59: "bed",
    61: "dining table",
    62: "toilet",
    63: "tv",
    64: "laptop",
    65: "mouse",
    66: "remote",
    67: "keyboard",
    70: "cell phone",
    72: "book",
    73: "clock",
    74: "vase",
    75: "scissors",
    76: "teddy bear",
    77: "hair drier",
    78: "toothbrush",
}


class ObjectDetectionNode(Node):
    """
    YOLOv8-based object detection for the SLAM pipeline.

    Features:
      - Graceful fallback if Ultralytics not installed
      - Rate-limited publishing to avoid flooding
      - FPS monitoring for performance tracking
      - Non-critical — does NOT crash SLAM pipeline if detection fails
    """

    def __init__(self):
        super().__init__("object_detection")

        # ----------------------------------------------------------------
        # Declare parameters
        # ----------------------------------------------------------------
        self.declare_parameter(
            "model", DEFAULT_MODEL_NAME,
            ParameterDescriptor(description="YOLO model name or path"))
        self.declare_parameter(
            "confidence", DEFAULT_CONFIDENCE,
            ParameterDescriptor(description="Detection confidence threshold (0.0-1.0)"))
        self.declare_parameter(
            "iou", DEFAULT_IOU,
            ParameterDescriptor(description="NMS IoU threshold (0.0-1.0)"))
        self.declare_parameter(
            "publish_image", DEFAULT_PUBLISH_IMAGE,
            ParameterDescriptor(description="Publish annotated detection images"))
        self.declare_parameter(
            "publish_rate", DEFAULT_PUBLISH_RATE,
            ParameterDescriptor(description="Max detection publish rate in Hz"))
        self.declare_parameter(
            "fps_print_rate", DEFAULT_FPS_PRINT_RATE,
            ParameterDescriptor(description="Frames between FPS log messages"))

        # ----------------------------------------------------------------
        # Read parameters
        # ----------------------------------------------------------------
        self.model_name      = self.get_parameter("model").value
        self.confidence      = self.get_parameter("confidence").value
        self.iou             = self.get_parameter("iou").value
        self.publish_image   = self.get_parameter("publish_image").value
        self.publish_rate    = self.get_parameter("publish_rate").value
        self.fps_print_rate  = self.get_parameter("fps_print_rate").value

        # ----------------------------------------------------------------
        # Publishers
        # ----------------------------------------------------------------
        self.detection_pub = self.create_publisher(
            String, "/viz/object_detections", 10)

        if self.publish_image:
            self.image_pub = self.create_publisher(
                Image, "/viz/annotated_image", 10)
        else:
            self.image_pub = None

        # ----------------------------------------------------------------
        # Subscriber
        # ----------------------------------------------------------------
        self.image_sub = self.create_subscription(
            Image, "/camera/image_raw", self._on_image, 10)

        # ----------------------------------------------------------------
        # Internal state
        # ----------------------------------------------------------------
        self.bridge            = CvBridge()
        self.model             = None
        self._frame_count      = 0
        self._detection_count  = 0
        self._last_publish     = 0.0
        self._min_period       = 1.0 / self.publish_rate
        self._timestamps       = deque(maxlen=30)  # for FPS calculation
        self._init_time        = time.monotonic()

        # ----------------------------------------------------------------
        # Initialize YOLO model
        # ----------------------------------------------------------------
        self._init_model()

        # Log startup info
        self._log_startup()

    # ====================================================================
    # Model initialization — graceful fallback
    # ====================================================================

    def _init_model(self):
        """Loads YOLO model or falls back to no-op mode."""
        if not ULTRALYTICS_AVAILABLE:
            self.get_logger().warn(
                "Ultralytics not installed — object_detection running in NO-OP mode.\n"
                "Install with: pip install ultralytics"
            )
            return

        try:
            self.get_logger().info(f"Loading YOLO model: {self.model_name}...")
            self.model = YOLO(self.model_name)
            self.get_logger().info(
                f"YOLO model loaded. Device: {self.model.device}"
            )
        except Exception as e:
            self.get_logger().error(
                f"Failed to load YOLO model '{self.model_name}': {e}\n"
                "Running in NO-OP mode. First run may download the model (~6MB for nano)."
            )
            self.model = None

    def _log_startup(self):
        """Logs startup configuration."""
        status = "ACTIVE" if (self.model is not None and ULTRALYTICS_AVAILABLE) else "NO-OP"
        self.get_logger().info(
            f"\n========== OBJECT DETECTION ==========\n"
            f"  Status         : {status}\n"
            f"  Model          : {self.model_name}\n"
            f"  Confidence     : {self.confidence}\n"
            f"  IoU threshold  : {self.iou}\n"
            f"  Publish image  : {self.publish_image}\n"
            f"  Publish rate   : {self.publish_rate} Hz\n"
            f"======================================\n"
        )

    # ====================================================================
    # Image callback — main detection loop
    # ====================================================================

    def _on_image(self, msg: Image):
        """
        Called for every camera frame.
        Runs YOLO detection and publishes results at limited rate.
        """
        now = time.monotonic()
        self._timestamps.append(now)
        self._frame_count += 1

        # Rate limiting
        if now - self._last_publish < self._min_period:
            return

        # No model = skip detection
        if self.model is None:
            return

        # Convert ROS image to OpenCV
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as e:
            self.get_logger().debug(f"Image conversion failed: {e}")
            return

        # Run inference
        detections = self._run_inference(frame)

        if not detections:
            return

        # Publish detection results
        self._publish_detections(detections, msg.header.stamp)

        # Publish annotated image if enabled
        if self.publish_image and self.image_pub is not None:
            annotated = self._draw_detections(frame, detections)
            img_msg = self.bridge.cv2_to_imgmsg(annotated, encoding="bgr8")
            img_msg.header.stamp = msg.header.stamp
            img_msg.header.frame_id = msg.header.frame_id
            self.image_pub.publish(img_msg)

        self._detection_count += 1
        self._last_publish = now

        # Log FPS periodically
        self._log_performance()

    # ====================================================================
    # Inference
    # ====================================================================

    def _run_inference(self, frame):
        """
        Runs YOLO inference on a single frame.

        Args:
            frame : BGR numpy array

        Returns:
            List of detection dicts or empty list if none/error
        """
        try:
            results = self.model(
                frame,
                conf=self.confidence,
                iou=self.iou,
                verbose=False,
                classes=list(INTERESTING_CLASSES.keys()),  # filter to interesting classes
            )

            detections = []
            if len(results) > 0:
                boxes = results[0].boxes
                if boxes is not None and len(boxes) > 0:
                    for box in boxes:
                        det = {
                            "class_id": int(box.cls[0].item()),
                            "class_name": self._get_class_name(int(box.cls[0].item())),
                            "confidence": float(box.conf[0].item()),
                            "bbox": box.xyxy[0].tolist(),  # [x1, y1, x2, y2]
                        }
                        detections.append(det)
            return detections

        except Exception as e:
            self.get_logger().debug(f"Inference error: {e}")
            return []

    def _get_class_name(self, class_id: int) -> str:
        """Returns human-readable class name for COCO class ID."""
        return INTERESTING_CLASSES.get(class_id, f"class_{class_id}")

    # ====================================================================
    # Drawing utilities
    # ====================================================================

    def _draw_detections(self, frame, detections):
        """
        Draws bounding boxes and labels on the frame.

        Args:
            frame      : BGR numpy array
            detections : list of detection dicts

        Returns:
            Annotated BGR image
        """
        annotated = frame.copy()

        for det in detections:
            x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
            confidence = det["confidence"]
            class_name = det["class_name"]

            # Color based on class type (green for people, blue for furniture, etc.)
            class_id = det["class_id"]
            if class_id == 0:  # person
                color = (0, 200, 0)  # green
            elif class_id in (56, 57, 61):  # furniture
                color = (200, 100, 0)  # orange
            else:
                color = (200, 0, 0)  # red

            # Draw box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            # Draw label background
            label = f"{class_name} {confidence:.2f}"
            (label_w, label_h), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
            )
            cv2.rectangle(
                annotated,
                (x1, y1 - label_h - 4),
                (x1 + label_w + 4, y1),
                color,
                -1,
            )

            # Draw label text
            cv2.putText(
                annotated,
                label,
                (x1 + 2, y1 - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
            )

        return annotated

    # ====================================================================
    # Publishers
    # ====================================================================

    def _publish_detections(self, detections, stamp):
        """
        Publishes detections as JSON string.

        Format:
        {
          "timestamp_ns": 123456789,
          "frame_id": "camera",
          "count": 2,
          "detections": [
            {"class": "person", "confidence": 0.92, "bbox": [x1, y1, x2, y2]},
            ...
          ],
          "fps": 28.5
        }
        """
        now_ns = stamp.sec * 1_000_000_000 + stamp.nanosec

        # Compute detection FPS
        fps = self._compute_fps()

        summary = {
            "timestamp_ns": now_ns,
            "frame_id": self.get_parameter("frame_id").value
                         if self.has_parameter("frame_id") else "camera",
            "detection_count": len(detections),
            "detections": [
                {
                    "class": d["class_name"],
                    "class_id": d["class_id"],
                    "confidence": round(d["confidence"], 3),
                    "bbox": [round(v, 1) for v in d["bbox"]],
                }
                for d in detections
            ],
            "fps": round(fps, 1),
            "total_detections": self._detection_count,
        }

        msg = String()
        msg.data = json.dumps(summary)
        self.detection_pub.publish(msg)

    # ====================================================================
    # Performance monitoring
    # ====================================================================

    def _compute_fps(self) -> float:
        """Computes actual frames per second from rolling timestamp window."""
        if len(self._timestamps) < 2:
            return 0.0
        elapsed = self._timestamps[-1] - self._timestamps[0]
        if elapsed <= 0:
            return 0.0
        return (len(self._timestamps) - 1) / elapsed

    def _log_performance(self):
        """Logs detection FPS at configured interval."""
        if self._frame_count % self.fps_print_rate == 0:
            fps = self._compute_fps()
            if fps > 0:
                elapsed = time.monotonic() - self._init_time
                self.get_logger().info(
                    f"Object detection — {fps:.1f} FPS | "
                    f"Total detections: {self._detection_count} | "
                    f"Uptime: {elapsed:.0f}s"
                )

    # ====================================================================
    # Cleanup
    # ====================================================================

    def destroy_node(self):
        """Logs summary on shutdown."""
        elapsed = time.monotonic() - self._init_time
        if self._detection_count > 0:
            self.get_logger().info(
                f"\n========== OBJECT DETECTION SUMMARY ==========\n"
                f"  Uptime          : {elapsed:.1f}s\n"
                f"  Frames processed: {self._frame_count}\n"
                f"  Detections      : {self._detection_count}\n"
                f"  Avg FPS         : {self._frame_count / elapsed:.1f}\n"
                f"===============================================\n"
            )
        super().destroy_node()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(args=None):
    rclpy.init(args=args)
    node = ObjectDetectionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Shutdown requested — stopping object_detection.")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    import cv2  # Import here to avoid breaking if YOLO missing but cv2 present
    main()