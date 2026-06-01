    #!/usr/bin/env python3
    """
    Sensor Node Module for Visual SLAM System.

    This node is responsible for managing the sensor layer, supporting two modes:
    1. Live Camera Mode: Launches the Logitech C920 using the optimized usb_cam
    ROS 2 package as a subprocess with fallback to a pure-Python OpenCV frame loop
    if usb_cam is not installed or device is not accessible.
    2. Mock Mode: Replays images and calibration data from a recorded sqlite3 ROS 2 bag
    file, automatically rewriting the timestamps to keep them synchronized with the
    current ROS clock.
    """

    import os
    import sys
    import time
    import yaml
    import sqlite3
    import subprocess
    import threading

    import rclpy
    from rclpy.node import Node
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import Image, CameraInfo

    # Detect OpenCV availability for direct fallback capture
    try:
        import cv2
        from cv_bridge import CvBridge
        OPENCV_AVAILABLE = True
    except ImportError:
        OPENCV_AVAILABLE = False

    class SensorNode(Node):
        def __init__(self):
            super().__init__('sensor_node')
            
            # Declare ROS 2 parameters
            self.declare_parameter('mock', False)
            self.declare_parameter('video_device', '/dev/video0')
            self.declare_parameter('image_width', 640)
            self.declare_parameter('image_height', 480)
            self.declare_parameter('framerate', 30.0)
            self.declare_parameter('camera_name', 'c920_webcam')
            self.declare_parameter('calibration_file', 'config/camera_calibration.yaml')
            self.declare_parameter('bag_path', 'bags/test_room_run1.db3')
            
            # Retrieve parameter values
            self.mock = self.get_parameter('mock').value
            self.video_device = self.get_parameter('video_device').value
            self.image_width = self.get_parameter('image_width').value
            self.image_height = self.get_parameter('image_height').value
            self.framerate = self.get_parameter('framerate').value
            self.camera_name = self.get_parameter('camera_name').value
            self.calibration_file = self.get_parameter('calibration_file').value
            self.bag_path = self.get_parameter('bag_path').value
            
            # Override mock mode parameter if `--mock` or `-m` command line flags are supplied
            if '--mock' in sys.argv or '-m' in sys.argv:
                self.mock = True

            # Diagnostics trackers
            self.image_count = 0
            self.last_log_time = time.time()
            self.usb_cam_proc = None
            self.cap = None
            self.conn = None
            
            # Setup output publishers (FROZEN TOPIC CONTRACT)
            self.image_pub = self.create_publisher(Image, '/camera/image_raw', 10)
            self.camera_info_pub = self.create_publisher(CameraInfo, '/camera/camera_info', 10)
            
            # Configure and execute based on selected mode
            if self.mock:
                self.setup_mock_mode()
            else:
                self.setup_live_mode()

        def load_calibration_file(self):
            """Loads and parses the camera calibration yaml file into a CameraInfo message."""
            if not os.path.exists(self.calibration_file):
                return None
                
            try:
                with open(self.calibration_file, 'r') as f:
                    calib_data = yaml.safe_load(f)
                    
                camera_info_msg = CameraInfo()
                camera_info_msg.width = calib_data.get('image_width', self.image_width)
                camera_info_msg.height = calib_data.get('image_height', self.image_height)
                camera_info_msg.distortion_model = calib_data.get('distortion_model', 'plumb_bob')
                
                # Load K (camera matrix)
                if 'camera_matrix' in calib_data:
                    camera_info_msg.k = [float(x) for x in calib_data['camera_matrix']['data']]
                else:
                    camera_info_msg.k = [0.0] * 9
                    
                # Load D (distortion coefficients)
                if 'distortion_coefficients' in calib_data:
                    camera_info_msg.d = [float(x) for x in calib_data['distortion_coefficients']['data']]
                else:
                    camera_info_msg.d = [0.0] * 5
                    
                # Load R (rectification matrix)
                if 'rectification_matrix' in calib_data:
                    camera_info_msg.r = [float(x) for x in calib_data['rectification_matrix']['data']]
                else:
                    camera_info_msg.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
                    
                # Load P (projection matrix)
                if 'projection_matrix' in calib_data:
                    camera_info_msg.p = [float(x) for x in calib_data['projection_matrix']['data']]
                else:
                    camera_info_msg.p = [0.0] * 12
                    
                return camera_info_msg
            except Exception as e:
                self.get_logger().error(f"Failed to parse calibration yaml file: {e}")
                return None

        def setup_mock_mode(self):
            """Initializes and runs the sqlite3 standalone bag reader for playback."""
            self.get_logger().info("Initializing MOCK MODE (Bag Playback)...")
            
            # Exit cleanly if mock bag is missing
            if not os.path.exists(self.bag_path):
                self.get_logger().error(f"CRITICAL: Mock bag file not found at: {self.bag_path}")
                sys.exit(1)
                
            # Exit cleanly if camera calibration config is missing
            if not os.path.exists(self.calibration_file):
                self.get_logger().error(f"CRITICAL: Calibration file missing: {self.calibration_file}")
                sys.exit(1)
                
            # Load and verify camera calibration
            self.camera_info_msg = self.load_calibration_file()
            if self.camera_info_msg is None:
                self.get_logger().error(f"CRITICAL: Failed to load calibration file: {self.calibration_file}")
                sys.exit(1)
            self.get_logger().info(f"Calibration loaded status: SUCCESS from {self.calibration_file}")
            
            # Load messages from standalone sqlite3 bag file
            try:
                self.get_logger().info(f"Loading bag data from: {self.bag_path}")
                self.conn = sqlite3.connect(self.bag_path)
                self.cursor = self.conn.cursor()
                
                # Map topic database keys
                self.cursor.execute("SELECT id, name, type FROM topics")
                self.topics = {row[0]: {'name': row[1], 'type': row[2]} for row in self.cursor.fetchall()}
                
                # Verify if bag contains visual data
                has_image = any('Image' in t['type'] for t in self.topics.values())
                if not has_image:
                    self.get_logger().error("CRITICAL: Mock bag does not contain any image messages. Exiting.")
                    sys.exit(1)
                    
                # Retrieve all messages sorted chronologically
                self.cursor.execute("SELECT topic_id, timestamp, data FROM messages ORDER BY timestamp ASC")
                self.messages = self.cursor.fetchall()
                if not self.messages:
                    self.get_logger().error("CRITICAL: Mock bag contains 0 messages. Exiting.")
                    sys.exit(1)
                    
                self.get_logger().info(f"Successfully loaded {len(self.messages)} messages from mock bag.")
                
                # Playback timestamp variables
                self.bag_index = 0
                self.start_bag_time = self.messages[0][1]
                self.start_sys_time = self.get_clock().now()
                
                # High-resolution playback scheduler timer
                self.playback_timer = self.create_timer(0.005, self.mock_playback_callback)
                
            except Exception as e:
                self.get_logger().error(f"CRITICAL: SQLite3 Bag connection failed: {e}")
                sys.exit(1)

        def mock_playback_callback(self):
            """Callback to publish deserialized bag messages based on relative timestamps."""
            if not self.messages:
                return
                
            current_sys_time = self.get_clock().now()
            elapsed_sys_ns = (current_sys_time - self.start_sys_time).nanoseconds
            
            while self.bag_index < len(self.messages):
                topic_id, timestamp, data = self.messages[self.bag_index]
                relative_bag_ns = timestamp - self.start_bag_time
                
                if relative_bag_ns <= elapsed_sys_ns:
                    topic_info = self.topics.get(topic_id)
                    if topic_info:
                        topic_type = topic_info['type']
                        
                        if 'Image' in topic_type:
                            try:
                                # Deserialize message
                                msg = deserialize_message(data, Image)
                                
                                # Rewrite header parameters to keep downstream SLAM system synchronized
                                msg.header.stamp = current_sys_time.to_msg()
                                msg.header.frame_id = self.camera_name
                                self.image_pub.publish(msg)
                                self.image_count += 1
                                
                                # Publish synchronized CameraInfo matrix
                                if self.camera_info_msg is not None:
                                    self.camera_info_msg.header.stamp = msg.header.stamp
                                    self.camera_info_msg.header.frame_id = self.camera_name
                                    self.camera_info_pub.publish(self.camera_info_msg)
                                
                                # Periodically log diagnostics
                                now = time.time()
                                elapsed = now - self.last_log_time
                                if elapsed >= 2.0:
                                    actual_fps = self.image_count / elapsed
                                    self.get_logger().info(f"--- SENSOR STATUS ---")
                                    self.get_logger().info(f"  Mode: MOCK (sqlite3 bag replay)")
                                    self.get_logger().info(f"  Resolution confirmed: {msg.width}x{msg.height}")
                                    self.get_logger().info(f"  Actual publishing FPS: {actual_fps:.2f}")
                                    self.get_logger().info(f"  Calibration loaded status: SUCCESS")
                                    self.image_count = 0
                                    self.last_log_time = now
                                    
                            except Exception as e:
                                self.get_logger().warn(f"Failed to parse image from bag: {e}")
                    self.bag_index += 1
                else:
                    break
                    
            # Loop playback
            if self.bag_index >= len(self.messages):
                self.get_logger().info("Reached end of mock bag file. Looping playback...")
                self.bag_index = 0
                self.start_sys_time = self.get_clock().now()

        def setup_live_mode(self):
            """Initializes live feed capture from Logitech C920 via usb_cam subprocess / OpenCV."""
            self.get_logger().info("Initializing LIVE MODE (Logitech C920 driver)...")
            
            # Verify calibration configuration file
            if not os.path.exists(self.calibration_file):
                self.get_logger().error(f"CRITICAL: Calibration file missing: {self.calibration_file}")
                sys.exit(1)
                
            # Verify physical USB video device path
            if not os.path.exists(self.video_device):
                self.get_logger().error(f"CRITICAL: Camera device not found: {self.video_device}. Ensure V4L2 USB passthrough is active in Docker.")
                sys.exit(1)
                
            # Parse and verify camera calibration info
            self.camera_info_msg = self.load_calibration_file()
            if self.camera_info_msg is None:
                self.get_logger().error(f"CRITICAL: Failed to parse calibration file: {self.calibration_file}")
                sys.exit(1)
            self.get_logger().info(f"Calibration loaded status: SUCCESS from {self.calibration_file}")
            
            self.use_fallback = False
            
            # Attempt launching the standard C++ usb_cam node as a subprocess
            try:
                cmd = [
                    'ros2', 'run', 'usb_cam', 'usb_cam_node_exe',
                    '--ros-args',
                    '-p', f'video_device:={self.video_device}',
                    '-p', f'image_width:={self.image_width}',
                    '-p', f'image_height:={self.image_height}',
                    '-p', f'framerate:={self.framerate}',
                    '-p', f'camera_info_url:=file://{os.path.abspath(self.calibration_file)}',
                    '-p', f'camera_name:={self.camera_name}',
                    '-r', 'image_raw:=/camera/image_raw',
                    '-r', 'camera_info:=/camera/camera_info'
                ]
                self.get_logger().info("Spawning usb_cam driver node process...")
                self.usb_cam_proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                
                # Confirm subprocess health
                time.sleep(1.0)
                if self.usb_cam_proc.poll() is not None:
                    self.get_logger().warn("usb_cam process closed immediately. Falling back to internal OpenCV capture.")
                    self.use_fallback = True
            except (FileNotFoundError, Exception) as e:
                self.get_logger().warn(f"Unable to launch usb_cam package ({e}). Falling back to internal OpenCV capture.")
                self.use_fallback = True
                
            if self.use_fallback:
                self.setup_opencv_capture()
            else:
                # usb_cam is executing successfully. Subscribe to log performance.
                self.image_sub = self.create_subscription(Image, '/camera/image_raw', self.monitor_live_callback, 10)
                self.get_logger().info("usb_cam driver running. Listening to topics to verify performance...")

        def setup_opencv_capture(self):
            """Configures native OpenCV frame capturer loop if usb_cam package is unavailable."""
            if not OPENCV_AVAILABLE:
                self.get_logger().error("CRITICAL: Internal Fallback impossible. OpenCV (cv2) or cv_bridge is missing.")
                sys.exit(1)
                
            self.get_logger().info("Starting OpenCV camera capture...")
            self.cap = cv2.VideoCapture(self.video_device)
            if not self.cap.isOpened():
                self.get_logger().error(f"CRITICAL: OpenCV could not open camera device {self.video_device}")
                sys.exit(1)
                
            # Set parameters
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.image_width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.image_height)
            self.cap.set(cv2.CAP_PROP_FPS, self.framerate)
            
            # Verify and log camera resolution
            actual_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.get_logger().info(f"OpenCV Camera initialized: confirmed resolution {actual_w}x{actual_h}")
            
            self.bridge = CvBridge()
            
            # Spawn high-performance background capture thread to prevent ROS executor blocking
            self.capture_thread_active = True
            self.capture_thread = threading.Thread(target=self.opencv_capture_loop)
            self.capture_thread.daemon = True
            self.capture_thread.start()

        def opencv_capture_loop(self):
            """High frequency frame capturer thread running OpenCV read loop."""
            rate = self.create_rate(self.framerate)
            while rclpy.ok() and self.capture_thread_active:
                if self.cap is None:
                    break
                ret, frame = self.cap.read()
                if not ret:
                    self.get_logger().warn("Failed to capture frame from video device.")
                    continue
                    
                current_time = self.get_clock().now()
                
                # Construct and publish image
                try:
                    msg = self.bridge.cv2_to_imgmsg(frame, encoding="bgr8")
                    msg.header.stamp = current_time.to_msg()
                    msg.header.frame_id = self.camera_name
                    self.image_pub.publish(msg)
                    self.image_count += 1
                    
                    # Publish calibration CameraInfo
                    if self.camera_info_msg is not None:
                        self.camera_info_msg.header.stamp = msg.header.stamp
                        self.camera_info_msg.header.frame_id = self.camera_name
                        self.camera_info_pub.publish(self.camera_info_msg)
                        
                    # Log diagnostic information periodically
                    now = time.time()
                    elapsed = now - self.last_log_time
                    if elapsed >= 2.0:
                        actual_fps = self.image_count / elapsed
                        self.get_logger().info(f"--- SENSOR STATUS ---")
                        self.get_logger().info(f"  Mode: LIVE (OpenCV Fallback)")
                        self.get_logger().info(f"  Resolution confirmed: {msg.width}x{msg.height}")
                        self.get_logger().info(f"  Actual publishing FPS: {actual_fps:.2f}")
                        self.get_logger().info(f"  Calibration loaded status: SUCCESS")
                        self.image_count = 0
                        self.last_log_time = now
                except Exception as e:
                    self.get_logger().warn(f"Failed to publish OpenCV frame: {e}")
                    
                rate.sleep()

        def monitor_live_callback(self, msg):
            """Callback monitoring external usb_cam publisher output."""
            self.image_count += 1
            
            # Verify resolution configuration
            if msg.width != self.image_width or msg.height != self.image_height:
                self.get_logger().warn(f"Resolution mismatch! Expected {self.image_width}x{self.image_height}, received {msg.width}x{msg.height}")
                
            now = time.time()
            elapsed = now - self.last_log_time
            if elapsed >= 2.0:
                actual_fps = self.image_count / elapsed
                self.get_logger().info(f"--- SENSOR STATUS ---")
                self.get_logger().info(f"  Mode: LIVE (usb_cam driver node)")
                self.get_logger().info(f"  Resolution confirmed: {msg.width}x{msg.height}")
                self.get_logger().info(f"  Actual publishing FPS: {actual_fps:.2f}")
                self.get_logger().info(f"  Calibration loaded status: SUCCESS")
                self.image_count = 0
                self.last_log_time = now

        def destroy_node(self):
            """Lifecycle cleanups on shutdown to ensure subprocesses and camera frames close safely."""
            self.get_logger().info("Executing clean shutdown sequence...")
            
            # Safely shut down background OpenCV capture threads
            if hasattr(self, 'capture_thread_active'):
                self.capture_thread_active = False
                
            # Cleanly terminate C++ usb_cam subprocess
            if self.usb_cam_proc is not None:
                self.get_logger().info("Terminating spawned usb_cam driver process...")
                self.usb_cam_proc.terminate()
                try:
                    self.usb_cam_proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    self.get_logger().warn("usb_cam process failed to exit. Force killing...")
                    self.usb_cam_proc.kill()
                    
            # Release physical camera
            if self.cap is not None:
                self.get_logger().info("Releasing camera capture device driver...")
                self.cap.release()
                
            # Close SQLite database
            if self.conn is not None:
                self.get_logger().info("Closing SQLite bag database...")
                self.conn.close()
                
            super().destroy_node()

    def main(args=None):
        rclpy.init(args=args)
        node = None
        try:
            node = SensorNode()
            rclpy.spin(node)
        except KeyboardInterrupt:
            pass
        except SystemExit:
            pass
        finally:
            if node is not None:
                node.destroy_node()
            rclpy.shutdown()

    if __name__ == '__main__':
        main()
