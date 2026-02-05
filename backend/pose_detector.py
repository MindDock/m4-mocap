"""MediaPipe Pose Detection for M4 Mac - New API (0.10.x)"""

import cv2
import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple, List

# Try new API first, fall back to legacy
try:
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    USE_NEW_API = True
except ImportError:
    import mediapipe as mp
    USE_NEW_API = False


@dataclass
class PoseResult:
    """Pose detection result"""
    landmarks_3d: np.ndarray      # (33, 3) normalized 3D landmarks
    landmarks_2d: np.ndarray      # (33, 2) pixel coordinates
    visibility: np.ndarray        # (33,) visibility scores
    world_landmarks: np.ndarray   # (33, 3) real-world 3D coordinates in meters


class PoseDetector:
    """MediaPipe Holistic pose detector optimized for M4"""

    # MediaPipe landmark indices mapping to body parts
    LANDMARK_NAMES = {
        0: 'nose',
        11: 'left_shoulder', 12: 'right_shoulder',
        13: 'left_elbow', 14: 'right_elbow',
        15: 'left_wrist', 16: 'right_wrist',
        23: 'left_hip', 24: 'right_hip',
        25: 'left_knee', 26: 'right_knee',
        27: 'left_ankle', 28: 'right_ankle',
    }

    # Mapping from MediaPipe to SMPL joint indices (approximate)
    MP_TO_SMPL = {
        0: 15,   # nose -> head
        11: 16,  # left_shoulder
        12: 17,  # right_shoulder
        13: 18,  # left_elbow
        14: 19,  # right_elbow
        15: 20,  # left_wrist
        16: 21,  # right_wrist
        23: 1,   # left_hip
        24: 2,   # right_hip
        25: 4,   # left_knee
        26: 5,   # right_knee
        27: 7,   # left_ankle
        28: 8,   # right_ankle
    }

    # Pose connections for drawing
    POSE_CONNECTIONS = [
        (0, 1), (1, 2), (2, 3), (3, 7),
        (0, 4), (4, 5), (5, 6), (6, 8),
        (9, 10), (11, 12),
        (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
        (12, 14), (14, 16), (16, 18), (16, 20), (16, 22),
        (11, 23), (12, 24), (23, 24),
        (23, 25), (25, 27), (27, 29), (27, 31),
        (24, 26), (26, 28), (28, 30), (28, 32),
    ]

    def __init__(
        self,
        model_complexity: int = 2,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        enable_segmentation: bool = False
    ):
        """
        Initialize MediaPipe Pose detector

        Args:
            model_complexity: 0, 1, or 2. Higher = more accurate but slower
            min_detection_confidence: Minimum confidence for detection
            min_tracking_confidence: Minimum confidence for tracking
            enable_segmentation: Whether to enable body segmentation
        """
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence

        if USE_NEW_API:
            self._init_new_api(model_complexity)
        else:
            self._init_legacy_api(model_complexity, enable_segmentation)

    def _init_new_api(self, model_complexity: int):
        """Initialize using new MediaPipe Tasks API"""
        # Download model if needed
        import urllib.request
        import os

        model_path = os.path.join(os.path.dirname(__file__), 'pose_landmarker.task')

        if not os.path.exists(model_path):
            print("Downloading MediaPipe pose model...")
            # Use lite model for faster performance
            model_url = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
            if model_complexity >= 2:
                model_url = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task"
            elif model_complexity == 1:
                model_url = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task"

            try:
                urllib.request.urlretrieve(model_url, model_path)
                print(f"Model downloaded to {model_path}")
            except Exception as e:
                print(f"Failed to download model: {e}")
                print("Will use fallback detection")
                self.pose = None
                return

        # Create pose landmarker
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=self.min_detection_confidence,
            min_tracking_confidence=self.min_tracking_confidence,
            output_segmentation_masks=False
        )
        self.pose = vision.PoseLandmarker.create_from_options(options)
        self.use_new_api = True
        print("Using MediaPipe Tasks API (new)")

    def _init_legacy_api(self, model_complexity: int, enable_segmentation: bool):
        """Initialize using legacy solutions API"""
        try:
            self.mp_pose = mp.solutions.pose
            self.mp_drawing = mp.solutions.drawing_utils
            self.pose = self.mp_pose.Pose(
                static_image_mode=False,
                model_complexity=model_complexity,
                enable_segmentation=enable_segmentation,
                min_detection_confidence=self.min_detection_confidence,
                min_tracking_confidence=self.min_tracking_confidence
            )
            self.use_new_api = False
            print("Using MediaPipe Solutions API (legacy)")
        except AttributeError:
            print("MediaPipe Solutions API not available")
            self.pose = None

    def detect(self, frame: np.ndarray) -> Optional[PoseResult]:
        """
        Detect pose in a single frame

        Args:
            frame: BGR image from OpenCV

        Returns:
            PoseResult or None if no pose detected
        """
        if self.pose is None:
            return self._fallback_detect(frame)

        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = frame.shape[:2]

        if USE_NEW_API and self.use_new_api:
            return self._detect_new_api(rgb_frame, w, h)
        else:
            return self._detect_legacy_api(rgb_frame, w, h)

    def _detect_new_api(self, rgb_frame: np.ndarray, w: int, h: int) -> Optional[PoseResult]:
        """Detection using new Tasks API"""
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        results = self.pose.detect(mp_image)

        if not results.pose_landmarks or len(results.pose_landmarks) == 0:
            return None

        landmarks = results.pose_landmarks[0]

        # Extract normalized 3D landmarks
        landmarks_3d = np.array([
            [lm.x, lm.y, lm.z] for lm in landmarks
        ])

        # Extract 2D pixel coordinates
        landmarks_2d = np.array([
            [lm.x * w, lm.y * h] for lm in landmarks
        ])

        # Extract visibility scores
        visibility = np.array([
            lm.visibility if hasattr(lm, 'visibility') else 1.0
            for lm in landmarks
        ])

        # World landmarks (if available)
        if results.pose_world_landmarks and len(results.pose_world_landmarks) > 0:
            world_lms = results.pose_world_landmarks[0]
            world_landmarks = np.array([
                [lm.x, lm.y, lm.z] for lm in world_lms
            ])
        else:
            world_landmarks = landmarks_3d.copy()

        return PoseResult(
            landmarks_3d=landmarks_3d,
            landmarks_2d=landmarks_2d,
            visibility=visibility,
            world_landmarks=world_landmarks
        )

    def _detect_legacy_api(self, rgb_frame: np.ndarray, w: int, h: int) -> Optional[PoseResult]:
        """Detection using legacy Solutions API"""
        results = self.pose.process(rgb_frame)

        if not results.pose_landmarks:
            return None

        # Extract normalized 3D landmarks
        landmarks_3d = np.array([
            [lm.x, lm.y, lm.z]
            for lm in results.pose_landmarks.landmark
        ])

        # Extract 2D pixel coordinates
        landmarks_2d = np.array([
            [lm.x * w, lm.y * h]
            for lm in results.pose_landmarks.landmark
        ])

        # Extract visibility scores
        visibility = np.array([
            lm.visibility
            for lm in results.pose_landmarks.landmark
        ])

        # Extract world landmarks
        if results.pose_world_landmarks:
            world_landmarks = np.array([
                [lm.x, lm.y, lm.z]
                for lm in results.pose_world_landmarks.landmark
            ])
        else:
            world_landmarks = landmarks_3d.copy()

        return PoseResult(
            landmarks_3d=landmarks_3d,
            landmarks_2d=landmarks_2d,
            visibility=visibility,
            world_landmarks=world_landmarks
        )

    def _fallback_detect(self, frame: np.ndarray) -> Optional[PoseResult]:
        """Fallback when MediaPipe is not available - returns dummy data"""
        # This is just a placeholder - returns None
        return None

    def get_smpl_keypoints(self, pose_result: PoseResult) -> Tuple[np.ndarray, np.ndarray]:
        """
        Convert MediaPipe landmarks to SMPL-compatible keypoints

        Args:
            pose_result: PoseResult from detect()

        Returns:
            Tuple of (keypoints_3d, confidence) arrays
        """
        # Use world landmarks for better 3D accuracy
        mp_landmarks = pose_result.world_landmarks.copy()

        # MediaPipe to Three.js coordinate conversion:
        # Flip Y (up/down) and Z (front/back)
        mp_landmarks[:, 1] *= -1  # Flip Y
        mp_landmarks[:, 2] *= -1  # Flip Z (front/back)

        visibility = pose_result.visibility

        # Initialize SMPL keypoints (24 joints for SMPL)
        smpl_keypoints = np.zeros((24, 3))
        smpl_confidence = np.zeros(24)

        for mp_idx, smpl_idx in self.MP_TO_SMPL.items():
            if mp_idx < len(mp_landmarks):
                smpl_keypoints[smpl_idx] = mp_landmarks[mp_idx]
                smpl_confidence[smpl_idx] = visibility[mp_idx] if mp_idx < len(visibility) else 1.0

        # Estimate pelvis (root) as midpoint of hips
        if len(mp_landmarks) > 24:
            smpl_keypoints[0] = (mp_landmarks[23] + mp_landmarks[24]) / 2
            smpl_confidence[0] = (visibility[23] + visibility[24]) / 2

            # Estimate spine joints by interpolation
            pelvis = smpl_keypoints[0]
            neck = (mp_landmarks[11] + mp_landmarks[12]) / 2

            smpl_keypoints[3] = pelvis + (neck - pelvis) * 0.33  # spine1
            smpl_keypoints[6] = pelvis + (neck - pelvis) * 0.66  # spine2
            smpl_keypoints[9] = neck  # spine3/neck
            smpl_keypoints[12] = neck + (mp_landmarks[0] - neck) * 0.5  # neck

        return smpl_keypoints, smpl_confidence

    def draw_landmarks(self, frame: np.ndarray, pose_result: PoseResult) -> np.ndarray:
        """Draw pose landmarks on frame for visualization"""
        annotated = frame.copy()

        # Draw connections
        for conn in self.POSE_CONNECTIONS:
            i, j = conn
            if i < len(pose_result.landmarks_2d) and j < len(pose_result.landmarks_2d):
                if pose_result.visibility[i] > 0.5 and pose_result.visibility[j] > 0.5:
                    pt1 = tuple(pose_result.landmarks_2d[i].astype(int))
                    pt2 = tuple(pose_result.landmarks_2d[j].astype(int))
                    cv2.line(annotated, pt1, pt2, (0, 255, 0), 2)

        # Draw landmarks
        for i, (pt, vis) in enumerate(zip(pose_result.landmarks_2d, pose_result.visibility)):
            if vis > 0.5:
                cv2.circle(annotated, tuple(pt.astype(int)), 4, (0, 0, 255), -1)

        return annotated

    def __del__(self):
        """Cleanup"""
        if hasattr(self, 'pose') and self.pose is not None:
            if hasattr(self.pose, 'close'):
                self.pose.close()


class HandDetector:
    """MediaPipe Hand detector for detailed hand tracking"""

    def __init__(self, max_num_hands: int = 2, min_detection_confidence: float = 0.5):
        self.max_num_hands = max_num_hands
        self.min_detection_confidence = min_detection_confidence
        self.hands = None

        if USE_NEW_API:
            self._init_new_api()
        else:
            self._init_legacy_api()

    def _init_new_api(self):
        """Initialize using new MediaPipe Tasks API"""
        import urllib.request
        import os

        model_path = os.path.join(os.path.dirname(__file__), 'hand_landmarker.task')

        if not os.path.exists(model_path):
            print("Downloading MediaPipe hand model...")
            model_url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
            try:
                urllib.request.urlretrieve(model_url, model_path)
            except Exception as e:
                print(f"Failed to download hand model: {e}")
                return

        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_hands=self.max_num_hands,
            min_hand_detection_confidence=self.min_detection_confidence
        )
        self.hands = vision.HandLandmarker.create_from_options(options)
        self.use_new_api = True

    def _init_legacy_api(self):
        """Initialize using legacy solutions API"""
        try:
            self.mp_hands = mp.solutions.hands
            self.hands = self.mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=self.max_num_hands,
                min_detection_confidence=self.min_detection_confidence
            )
            self.use_new_api = False
        except AttributeError:
            self.hands = None

    def detect(self, frame: np.ndarray) -> List[np.ndarray]:
        """Detect hands and return landmarks for each hand"""
        if self.hands is None:
            return []

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        if USE_NEW_API and self.use_new_api:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            results = self.hands.detect(mp_image)

            if not results.hand_landmarks:
                return []

            hand_landmarks = []
            for hand_lms in results.hand_landmarks:
                landmarks = np.array([
                    [lm.x, lm.y, lm.z] for lm in hand_lms
                ])
                hand_landmarks.append(landmarks)
            return hand_landmarks
        else:
            results = self.hands.process(rgb_frame)

            if not results.multi_hand_landmarks:
                return []

            hand_landmarks = []
            for hand_lms in results.multi_hand_landmarks:
                landmarks = np.array([
                    [lm.x, lm.y, lm.z]
                    for lm in hand_lms.landmark
                ])
                hand_landmarks.append(landmarks)
            return hand_landmarks

    def __del__(self):
        if hasattr(self, 'hands') and self.hands is not None:
            if hasattr(self.hands, 'close'):
                self.hands.close()
