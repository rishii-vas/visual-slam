"""
tracking_loss_detector.py — Module D2, Visualization & AI
===========================================================
Owner:   Yashvardhan

Purpose:
  Trains and runs a machine learning classifier that predicts
  SLAM tracking loss BEFORE it happens. Subscribes to feature
  count, match ratio, keyframe rate, and pose change magnitude,
  maintains a rolling window of recent readings, and publishes
  a health score between 0.0 and 1.0.

  0.0 = tracking loss imminent
  1.0 = tracking perfectly healthy

  This turns a reactive problem (ORB-SLAM3 reports LOST after
  the fact) into a proactive one (we warn the operator 1-2
  seconds before loss occurs so they can slow down or improve
  lighting).

  The classifier is a Random Forest trained on synthetic data
  initially, then retrained on real session data as bag files
  accumulate. The model is saved to disk and reloaded on startup
  so it improves over time.

Subscribes to:
  /slam/feature_count    (std_msgs/Int32)    — ORB features per frame
  /slam/match_ratio      (std_msgs/Float32)  — feature match quality
  /slam/keyframe_count   (std_msgs/Int32)    — keyframe insertion rate
  /slam/tracking_state   (std_msgs/String)   — ground truth for training
  /slam/camera_pose      (geometry_msgs/PoseStamped) — pose change magnitude

Publishes:
  /slam/tracking_health  (std_msgs/Float32)  — health score 0.0 to 1.0
  /slam/health_status    (std_msgs/String)   — JSON with feature importances

Usage:
  ros2 run visualization_ai tracking_loss_detector
  ros2 run visualization_ai tracking_loss_detector --ros-args -p retrain:=true
"""

import os
import json
import time
import math
from collections import deque

import numpy as np
import rclpy
from rclpy.node import Node
from rcl_interfaces.msg import ParameterDescriptor

from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Int32, Float32, String

try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    import joblib
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEFAULT_WINDOW_SIZE       = 15      # frames in rolling feature window
DEFAULT_MODEL_PATH        = "config/tracking_model.pkl"
DEFAULT_SCALER_PATH       = "config/tracking_scaler.pkl"
DEFAULT_RETRAIN           = False   # retrain model on startup
DEFAULT_PUBLISH_RATE      = 10.0    # Hz
DEFAULT_WARN_THRESHOLD    = 0.35    # health below this triggers warning
DEFAULT_CRITICAL_THRESHOLD= 0.15   # health below this triggers critical alert

# Synthetic training data parameters
N_SYNTHETIC_SAMPLES       = 2000
SYNTHETIC_NOISE_STD       = 0.05


class TrackingLossDetector(Node):
    """
    ML-based SLAM tracking health predictor.

    Feature vector (per inference step):
      0. mean_feature_count      — avg features over window
      1. std_feature_count       — variance in features (dropping = bad)
      2. min_feature_count       — worst frame in window
      3. mean_match_ratio        — avg match quality over window
      4. std_match_ratio         — variance in match ratio
      5. min_match_ratio         — worst match in window
      6. feature_trend           — slope of feature count over window
      7. ratio_trend             — slope of match ratio over window
      8. mean_pose_change        — avg camera motion magnitude
      9. keyframe_rate           — keyframes per second

    Label:
      0 = healthy (no loss in next N frames)
      1 = loss imminent (loss occurs in next N frames)

    Classifier: RandomForestClassifier
      Robust to noisy features, fast inference, interpretable,
      no normalization required, works on small datasets.
    """

    def __init__(self):
        super().__init__("tracking_loss_detector")

        # ----------------------------------------------------------------
        # Declare parameters
        # ----------------------------------------------------------------
        self.declare_parameter(
            "window_size", DEFAULT_WINDOW_SIZE,
            ParameterDescriptor(description="Rolling window size for feature extraction"))
        self.declare_parameter(
            "model_path", DEFAULT_MODEL_PATH,
            ParameterDescriptor(description="Path to save/load trained model"))
        self.declare_parameter(
            "scaler_path", DEFAULT_SCALER_PATH,
            ParameterDescriptor(description="Path to save/load feature scaler"))
        self.declare_parameter(
            "retrain", DEFAULT_RETRAIN,
            ParameterDescriptor(description="Force retrain model on startup"))
        self.declare_parameter(
            "publish_rate", DEFAULT_PUBLISH_RATE,
            ParameterDescriptor(description="Health score publish rate in Hz"))
        self.declare_parameter(
            "warn_threshold", DEFAULT_WARN_THRESHOLD,
            ParameterDescriptor(description="Health score below which to warn"))
        self.declare_parameter(
            "critical_threshold", DEFAULT_CRITICAL_THRESHOLD,
            ParameterDescriptor(description="Health score below which to alert critically"))

        # ----------------------------------------------------------------
        # Read parameters
        # ----------------------------------------------------------------
        self.window_size       = self.get_parameter("window_size").value
        self.model_path        = self.get_parameter("model_path").value
        self.scaler_path       = self.get_parameter("scaler_path").value
        self.retrain           = self.get_parameter("retrain").value
        self.publish_rate      = self.get_parameter("publish_rate").value
        self.warn_threshold    = self.get_parameter("warn_threshold").value
        self.critical_threshold= self.get_parameter("critical_threshold").value

        # ----------------------------------------------------------------
        # ML model
        # ----------------------------------------------------------------
        self.model   = None
        self.scaler  = None
        self._model_ready = False

        if not SKLEARN_AVAILABLE:
            self.get_logger().warn(
                "scikit-learn not installed — running in rule-based fallback mode.\n"
                "Install with: pip install scikit-learn joblib"
            )
        else:
            self._initialize_model()

        # ----------------------------------------------------------------
        # Publishers
        # ----------------------------------------------------------------
        self.health_pub = self.create_publisher(
            Float32, "/slam/tracking_health", 10)
        self.status_pub = self.create_publisher(
            String,  "/slam/health_status",   10)

        # ----------------------------------------------------------------
        # Subscribers
        # ----------------------------------------------------------------
        self.feat_sub  = self.create_subscription(
            Int32,       "/slam/feature_count",  self._on_feature_count, 10)
        self.ratio_sub = self.create_subscription(
            Float32,     "/slam/match_ratio",    self._on_match_ratio,   10)
        self.kf_sub    = self.create_subscription(
            Int32,       "/slam/keyframe_count", self._on_keyframe_count,10)
        self.state_sub = self.create_subscription(
            String,      "/slam/tracking_state", self._on_tracking_state,10)
        self.pose_sub  = self.create_subscription(
            PoseStamped, "/slam/camera_pose",    self._on_pose,          10)

        # ----------------------------------------------------------------
        # Rolling data windows
        # ----------------------------------------------------------------
        self._feature_window   = deque(maxlen=self.window_size)
        self._ratio_window     = deque(maxlen=self.window_size)
        self._pose_change_window = deque(maxlen=self.window_size)

        # ----------------------------------------------------------------
        # Internal state
        # ----------------------------------------------------------------
        self._tracking_state   = "INITIALIZING"
        self._keyframe_count   = 0
        self._prev_kf_count    = 0
        self._prev_kf_time     = time.monotonic()
        self._keyframe_rate    = 0.0
        self._last_pose        = None
        self._inference_count  = 0
        self._warning_count    = 0

        # ----------------------------------------------------------------
        # Timer
        # ----------------------------------------------------------------
        period = 1.0 / self.publish_rate
        self.timer = self.create_timer(period, self._infer_and_publish)

        self.get_logger().info(
            f"\n========== TRACKING LOSS DETECTOR ==========\n"
            f"  Window size    : {self.window_size} frames\n"
            f"  ML available   : {SKLEARN_AVAILABLE}\n"
            f"  Model ready    : {self._model_ready}\n"
            f"  Warn threshold : {self.warn_threshold}\n"
            f"  Crit threshold : {self.critical_threshold}\n"
            f"=============================================\n"
        )

    # ====================================================================
    # Model initialization
    # ====================================================================

    def _initialize_model(self):
        """
        Loads model from disk if it exists and retrain is False.
        Otherwise trains a new model on synthetic data.
        """
        model_exists  = os.path.isfile(self.model_path)
        scaler_exists = os.path.isfile(self.scaler_path)

        if model_exists and scaler_exists and not self.retrain:
            try:
                self.model  = joblib.load(self.model_path)
                self.scaler = joblib.load(self.scaler_path)
                self._model_ready = True
                self.get_logger().info(
                    f"Model loaded from {self.model_path}"
                )
                return
            except Exception as e:
                self.get_logger().warn(f"Failed to load model: {e} — retraining.")

        self.get_logger().info(
            "Training model on synthetic data...\n"
            "This takes a few seconds on first run."
        )
        self._train_on_synthetic_data()

    def _train_on_synthetic_data(self):
        """
        Generates synthetic training data and trains a RandomForest.

        Synthetic data strategy:
          Healthy samples — high feature count, high match ratio,
          low variance, positive or stable trend.

          Pre-loss samples — dropping feature count, dropping match
          ratio, high variance, negative trend.

          Adds Gaussian noise to all samples for robustness.
        """
        if not SKLEARN_AVAILABLE:
            return

        np.random.seed(42)
        X, y = [], []

        # ---- Healthy samples ----
        for _ in range(N_SYNTHETIC_SAMPLES // 2):
            mean_feat   = np.random.uniform(400, 1200)
            std_feat    = np.random.uniform(10,  80)
            min_feat    = mean_feat - np.random.uniform(50, 150)
            mean_ratio  = np.random.uniform(0.6, 0.95)
            std_ratio   = np.random.uniform(0.01, 0.06)
            min_ratio   = mean_ratio - np.random.uniform(0.05, 0.15)
            feat_trend  = np.random.uniform(-20, 30)    # slight positive
            ratio_trend = np.random.uniform(-0.02, 0.03)
            pose_change = np.random.uniform(0.005, 0.08)
            kf_rate     = np.random.uniform(0.5, 3.0)

            sample = [
                mean_feat, std_feat, max(0, min_feat),
                mean_ratio, std_ratio, max(0, min_ratio),
                feat_trend, ratio_trend,
                pose_change, kf_rate,
            ]
            X.append(sample)
            y.append(0)   # healthy

        # ---- Pre-loss samples ----
        for _ in range(N_SYNTHETIC_SAMPLES // 2):
            # Simulate degradation — features and ratio dropping
            mean_feat   = np.random.uniform(30, 300)
            std_feat    = np.random.uniform(40, 200)
            min_feat    = max(0, mean_feat - np.random.uniform(100, 300))
            mean_ratio  = np.random.uniform(0.05, 0.40)
            std_ratio   = np.random.uniform(0.05, 0.20)
            min_ratio   = max(0, mean_ratio - np.random.uniform(0.1, 0.3))
            feat_trend  = np.random.uniform(-150, -10)  # dropping
            ratio_trend = np.random.uniform(-0.15, -0.02)
            pose_change = np.random.uniform(0.05, 0.5)  # fast motion
            kf_rate     = np.random.uniform(0.0, 0.5)   # low activity

            sample = [
                mean_feat, std_feat, min_feat,
                mean_ratio, std_ratio, min_ratio,
                feat_trend, ratio_trend,
                pose_change, kf_rate,
            ]
            X.append(sample)
            y.append(1)   # loss imminent

        X = np.array(X, dtype=np.float32)
        y = np.array(y, dtype=np.int32)

        # Add noise
        X += np.random.normal(0, SYNTHETIC_NOISE_STD, X.shape)
        X = np.clip(X, 0, None)

        # Scale features
        self.scaler = StandardScaler()
        X_scaled    = self.scaler.fit_transform(X)

        # Train RandomForest
        self.model = RandomForestClassifier(
            n_estimators   = 100,
            max_depth      = 8,
            min_samples_leaf = 5,
            random_state   = 42,
            n_jobs         = -1,
        )
        self.model.fit(X_scaled, y)
        self._model_ready = True

        # Save model
        os.makedirs(os.path.dirname(self.model_path)
                    if os.path.dirname(self.model_path) else ".", exist_ok=True)
        try:
            joblib.dump(self.model,  self.model_path)
            joblib.dump(self.scaler, self.scaler_path)
            self.get_logger().info(
                f"Model trained and saved:\n"
                f"  {self.model_path}\n"
                f"  {self.scaler_path}\n"
                f"  Samples: {len(X)} | "
                f"  Features: {X.shape[1]}"
            )
        except Exception as e:
            self.get_logger().warn(f"Could not save model: {e}")

    # ====================================================================
    # Subscriber callbacks
    # ====================================================================

    def _on_feature_count(self, msg: Int32):
        self._feature_window.append(float(msg.data))

    def _on_match_ratio(self, msg: Float32):
        self._ratio_window.append(float(msg.data))

    def _on_keyframe_count(self, msg: Int32):
        now = time.monotonic()
        if self._prev_kf_count < msg.data:
            elapsed = now - self._prev_kf_time
            if elapsed > 0:
                self._keyframe_rate = 1.0 / elapsed
            self._prev_kf_time  = now
        self._prev_kf_count = msg.data
        self._keyframe_count = msg.data

    def _on_tracking_state(self, msg: String):
        self._tracking_state = msg.data

    def _on_pose(self, msg: PoseStamped):
        """Computes pose change magnitude from previous pose."""
        if self._last_pose is not None:
            dx = msg.pose.position.x - self._last_pose.pose.position.x
            dy = msg.pose.position.y - self._last_pose.pose.position.y
            dz = msg.pose.position.z - self._last_pose.pose.position.z
            change = math.sqrt(dx*dx + dy*dy + dz*dz)
            self._pose_change_window.append(change)
        self._last_pose = msg

    # ====================================================================
    # Timer callback — inference
    # ====================================================================

    def _infer_and_publish(self):
        """
        Extracts feature vector from rolling windows,
        runs classifier inference, publishes health score.
        """
        if len(self._feature_window) < 3:
            self._publish_health(1.0)   # not enough data yet — assume healthy
            return

        # ---- Extract feature vector ----
        features = self._extract_features()

        # ---- Run inference ----
        health = self._compute_health(features)

        # ---- Publish ----
        self._publish_health(health)
        self._publish_status(health, features)

        # ---- Warn if needed ----
        self._check_thresholds(health)
        self._inference_count += 1

    # ====================================================================
    # Feature extraction
    # ====================================================================

    def _extract_features(self) -> np.ndarray:
        """
        Extracts 10-dimensional feature vector from rolling windows.

        Returns:
            numpy array of shape (10,)
        """
        feat_arr  = np.array(list(self._feature_window), dtype=np.float32)
        ratio_arr = np.array(list(self._ratio_window),   dtype=np.float32) \
                    if self._ratio_window else np.array([0.5])
        pose_arr  = np.array(list(self._pose_change_window), dtype=np.float32) \
                    if self._pose_change_window else np.array([0.01])

        # Trend — linear regression slope over window
        feat_trend  = self._compute_trend(feat_arr)
        ratio_trend = self._compute_trend(ratio_arr)

        features = np.array([
            feat_arr.mean(),
            feat_arr.std(),
            feat_arr.min(),
            ratio_arr.mean(),
            ratio_arr.std(),
            ratio_arr.min(),
            feat_trend,
            ratio_trend,
            pose_arr.mean(),
            self._keyframe_rate,
        ], dtype=np.float32)

        return features

    def _compute_trend(self, arr: np.ndarray) -> float:
        """
        Computes linear trend (slope) of a 1D array.
        Positive = increasing, negative = decreasing.

        Args:
            arr : 1D numpy array

        Returns:
            Slope as float
        """
        if len(arr) < 2:
            return 0.0
        x     = np.arange(len(arr), dtype=np.float32)
        slope = np.polyfit(x, arr, 1)[0]
        return float(slope)

    # ====================================================================
    # Health computation
    # ====================================================================

    def _compute_health(self, features: np.ndarray) -> float:
        """
        Computes health score using ML model if available,
        otherwise falls back to rule-based computation.

        ML output: probability of class 0 (healthy) = health score.
        Rule-based: weighted combination of feature thresholds.

        Args:
            features : 10-dimensional feature vector

        Returns:
            Health score 0.0 to 1.0
        """
        if self._model_ready and SKLEARN_AVAILABLE:
            try:
                X_scaled = self.scaler.transform(features.reshape(1, -1))
                proba    = self.model.predict_proba(X_scaled)[0]
                # proba[0] = P(healthy), proba[1] = P(loss imminent)
                return float(proba[0])
            except Exception as e:
                self.get_logger().warn(
                    f"Model inference failed: {e} — using rule-based fallback."
                )

        # ---- Rule-based fallback ----
        return self._rule_based_health(features)

    def _rule_based_health(self, features: np.ndarray) -> float:
        """
        Rule-based health score for when ML model is unavailable.
        Combines feature count and match ratio with weights.

        Args:
            features : feature vector (uses indices 0 and 3)

        Returns:
            Health score 0.0 to 1.0
        """
        mean_feat  = features[0]
        mean_ratio = features[3]
        feat_trend = features[6]

        # Normalize feature count to 0-1 (cap at 1000)
        feat_score  = min(1.0, mean_feat / 1000.0)

        # Match ratio is already 0-1
        ratio_score = max(0.0, min(1.0, mean_ratio))

        # Trend penalty — dropping features reduces health
        trend_penalty = max(0.0, -feat_trend / 500.0)
        trend_penalty = min(0.3, trend_penalty)

        health = 0.5 * feat_score + 0.5 * ratio_score - trend_penalty
        return max(0.0, min(1.0, health))

    # ====================================================================
    # Publishers
    # ====================================================================

    def _publish_health(self, health: float):
        """Publishes health score as Float32."""
        msg      = Float32()
        msg.data = float(health)
        self.health_pub.publish(msg)

    def _publish_status(self, health: float, features: np.ndarray):
        """Publishes detailed status as JSON every 5 seconds."""
        if self._inference_count % (int(self.publish_rate) * 5) != 0:
            return

        feature_names = [
            "mean_features", "std_features", "min_features",
            "mean_ratio",    "std_ratio",    "min_ratio",
            "feat_trend",    "ratio_trend",
            "pose_change",   "kf_rate",
        ]

        importances = {}
        if self._model_ready and SKLEARN_AVAILABLE:
            for name, imp in zip(feature_names, self.model.feature_importances_):
                importances[name] = round(float(imp), 4)

        status = {
            "health":           round(health, 3),
            "tracking_state":   self._tracking_state,
            "model_active":     self._model_ready,
            "features":         {
                name: round(float(val), 3)
                for name, val in zip(feature_names, features)
            },
            "feature_importances": importances,
            "inference_count":  self._inference_count,
            "warning_count":    self._warning_count,
        }

        msg      = String()
        msg.data = json.dumps(status)
        self.status_pub.publish(msg)

    # ====================================================================
    # Threshold warnings
    # ====================================================================

    def _check_thresholds(self, health: float):
        """Logs warnings when health drops below thresholds."""
        if health < self.critical_threshold:
            self._warning_count += 1
            self.get_logger().warn(
                f"CRITICAL tracking health: {health:.2f} — "
                "tracking loss imminent. Stop camera movement immediately."
            )
        elif health < self.warn_threshold:
            self._warning_count += 1
            self.get_logger().warn(
                f"Low tracking health: {health:.2f} — "
                "slow camera movement and improve lighting."
            )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(args=None):
    rclpy.init(args=args)
    node = TrackingLossDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Shutdown requested — stopping tracking_loss_detector.")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()