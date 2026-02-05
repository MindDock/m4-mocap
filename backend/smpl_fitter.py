"""SMPL Model Fitting from MediaPipe Keypoints"""

import numpy as np
import torch
from typing import Optional, Dict, Any, Tuple
from dataclasses import dataclass
import json


@dataclass
class SMPLOutput:
    """SMPL model output"""
    vertices: np.ndarray      # (6890, 3) mesh vertices
    faces: np.ndarray         # (13776, 3) mesh faces
    joints: np.ndarray        # (24, 3) joint positions
    body_pose: np.ndarray     # (23, 3) body pose parameters (axis-angle)
    global_orient: np.ndarray # (1, 3) global orientation
    betas: np.ndarray         # (10,) shape parameters
    transl: np.ndarray        # (3,) translation


class SMPLFitter:
    """
    Fits SMPL model to MediaPipe keypoints using optimization
    Optimized for Apple M4 with MPS backend
    """

    # SMPL joint names
    JOINT_NAMES = [
        'pelvis', 'left_hip', 'right_hip', 'spine1', 'left_knee', 'right_knee',
        'spine2', 'left_ankle', 'right_ankle', 'spine3', 'left_foot', 'right_foot',
        'neck', 'left_collar', 'right_collar', 'head', 'left_shoulder', 'right_shoulder',
        'left_elbow', 'right_elbow', 'left_wrist', 'right_wrist', 'left_hand', 'right_hand'
    ]

    def __init__(
        self,
        model_path: str = 'models/smpl',
        gender: str = 'neutral',
        device: Optional[str] = None,
        use_hands: bool = False,
        use_face: bool = False
    ):
        """
        Initialize SMPL fitter

        Args:
            model_path: Path to SMPL model files
            gender: 'male', 'female', or 'neutral'
            device: 'mps', 'cpu', or None (auto-detect)
            use_hands: Use SMPL+H with hand articulation
            use_face: Use SMPL-X with face (requires smplx package)
        """
        self.model_path = model_path
        self.gender = gender
        self.use_hands = use_hands
        self.use_face = use_face

        # Auto-detect device for M4
        if device is None:
            if torch.backends.mps.is_available():
                self.device = torch.device('mps')
                print("Using Apple MPS (Metal) acceleration")
            else:
                self.device = torch.device('cpu')
                print("Using CPU")
        else:
            self.device = torch.device(device)

        # Model will be loaded lazily
        self._model = None
        self._faces = None

        # Optimization parameters
        self.lr = 0.01
        self.num_iters = 100

        # Current state for smooth animation
        self._prev_pose = None
        self._prev_betas = None

    def _load_model(self):
        """Lazy load SMPL model"""
        if self._model is not None:
            return

        # Try our custom SMPL loader first (no chumpy dependency)
        try:
            from .smpl_model import create_smpl
            self._model = create_smpl(
                model_path=self.model_path,
                gender=self.gender,
                device=self.device
            )
            self._faces = self._model.faces.cpu().numpy()
            print(f"Loaded SMPL model ({self.gender}) using custom loader")
            return
        except Exception as e:
            print(f"Custom SMPL loader failed: {e}")

        # Fallback to smplx if available
        try:
            import smplx
            model_type = 'smplx' if self.use_face else ('smplh' if self.use_hands else 'smpl')
            self._model = smplx.create(
                self.model_path,
                model_type=model_type,
                gender=self.gender,
                use_pca=False,
                batch_size=1
            ).to(self.device)
            self._faces = self._model.faces.copy()
            print(f"Loaded {model_type.upper()} model ({self.gender}) using smplx")
        except Exception as e:
            print(f"Warning: Could not load SMPL model: {e}")
            print("Using simplified skeleton model instead")
            self._model = None

    @property
    def faces(self) -> np.ndarray:
        """Get mesh faces"""
        if self._faces is None:
            self._load_model()
        if self._faces is not None:
            return self._faces
        # Return placeholder faces for simplified model
        return np.array([[0, 1, 2]])

    def fit(
        self,
        keypoints_3d: np.ndarray,
        confidence: np.ndarray,
        num_iters: Optional[int] = None,
        smooth: bool = True
    ) -> SMPLOutput:
        """
        Fit SMPL model to 3D keypoints

        Args:
            keypoints_3d: (24, 3) 3D keypoints
            confidence: (24,) confidence scores
            num_iters: Number of optimization iterations
            smooth: Apply temporal smoothing

        Returns:
            SMPLOutput with mesh vertices and parameters
        """
        self._load_model()

        if num_iters is None:
            num_iters = self.num_iters

        # If SMPL model not available, use simplified fitting
        if self._model is None:
            return self._simplified_fit(keypoints_3d, confidence)

        # Convert to torch tensors
        target_joints = torch.tensor(keypoints_3d, dtype=torch.float32, device=self.device)
        conf_weights = torch.tensor(confidence, dtype=torch.float32, device=self.device)

        # Initialize parameters
        if self._prev_pose is not None and smooth:
            body_pose = self._prev_pose.clone().requires_grad_(True)
            betas = self._prev_betas.clone().requires_grad_(True)
        else:
            body_pose = torch.zeros(1, 69, device=self.device, requires_grad=True)
            betas = torch.zeros(1, 10, device=self.device, requires_grad=True)

        global_orient = torch.zeros(1, 3, device=self.device, requires_grad=True)
        transl = torch.tensor(keypoints_3d[0:1], dtype=torch.float32, device=self.device, requires_grad=True)

        # Optimizer
        optimizer = torch.optim.Adam([body_pose, global_orient, transl, betas], lr=self.lr)

        # Helper to get output (handles both dict and object outputs)
        def get_output_field(output, field):
            if isinstance(output, dict):
                return output[field]
            return getattr(output, field)

        # Optimization loop
        for i in range(num_iters):
            optimizer.zero_grad()

            # Forward pass
            output = self._model(
                body_pose=body_pose,
                global_orient=global_orient,
                transl=transl,
                betas=betas
            )

            # Joint loss (weighted by confidence)
            pred_joints = get_output_field(output, 'joints')[:, :24]  # First 24 joints
            joint_loss = (conf_weights * ((pred_joints - target_joints) ** 2).sum(dim=-1)).mean()

            # Regularization
            pose_reg = (body_pose ** 2).mean() * 0.01
            shape_reg = (betas ** 2).mean() * 0.01

            # Temporal smoothing
            smooth_loss = 0
            if self._prev_pose is not None and smooth:
                smooth_loss = ((body_pose - self._prev_pose) ** 2).mean() * 0.1

            loss = joint_loss + pose_reg + shape_reg + smooth_loss
            loss.backward()
            optimizer.step()

        # Store for next frame
        self._prev_pose = body_pose.detach()
        self._prev_betas = betas.detach()

        # Get final output
        with torch.no_grad():
            final_output = self._model(
                body_pose=body_pose,
                global_orient=global_orient,
                transl=transl,
                betas=betas
            )

        vertices = get_output_field(final_output, 'vertices')
        joints = get_output_field(final_output, 'joints')

        return SMPLOutput(
            vertices=vertices[0].cpu().numpy(),
            faces=self._faces,
            joints=joints[0, :24].cpu().numpy(),
            body_pose=body_pose[0].reshape(23, 3).cpu().detach().numpy(),
            global_orient=global_orient[0].cpu().detach().numpy(),
            betas=betas[0].cpu().detach().numpy(),
            transl=transl[0].cpu().detach().numpy()
        )

    def _simplified_fit(self, keypoints_3d: np.ndarray, confidence: np.ndarray) -> SMPLOutput:
        """
        Simplified fitting when SMPL model is not available
        Creates a basic mesh from keypoints for visualization
        """
        # Flip Y axis: MediaPipe Y is down, Three.js Y is up
        keypoints_flipped = keypoints_3d.copy()
        keypoints_flipped[:, 1] *= -1

        # Create vertices from keypoints with some padding
        vertices = self._create_body_mesh_from_skeleton(keypoints_flipped)
        faces = self._create_body_faces(len(vertices))

        return SMPLOutput(
            vertices=vertices,
            faces=faces,
            joints=keypoints_flipped,
            body_pose=np.zeros((23, 3)),
            global_orient=np.zeros(3),
            betas=np.zeros(10),
            transl=keypoints_flipped[0]
        )

    def _create_body_mesh_from_skeleton(self, joints: np.ndarray, radius: float = 0.03) -> np.ndarray:
        """Create a simple mesh around skeleton joints"""
        vertices = []

        # Create spheres around each joint
        for joint in joints:
            # Simple sphere approximation with 8 vertices
            for dx in [-1, 1]:
                for dy in [-1, 1]:
                    for dz in [-1, 1]:
                        v = joint + np.array([dx, dy, dz]) * radius
                        vertices.append(v)

        # Add cylinders between connected joints (simplified as vertices)
        connections = [
            (0, 1), (0, 2), (1, 4), (2, 5), (4, 7), (5, 8),  # legs
            (0, 3), (3, 6), (6, 9), (9, 12),  # spine
            (12, 16), (12, 17), (16, 18), (17, 19), (18, 20), (19, 21)  # arms
        ]

        for i, j in connections:
            if i < len(joints) and j < len(joints):
                mid = (joints[i] + joints[j]) / 2
                for dx in [-1, 1]:
                    for dy in [-1, 1]:
                        v = mid + np.array([dx * radius, dy * radius, 0])
                        vertices.append(v)

        return np.array(vertices)

    def _create_body_faces(self, num_vertices: int) -> np.ndarray:
        """Create faces for the simplified body mesh"""
        faces = []
        # Create simple triangles connecting nearby vertices
        for i in range(0, min(num_vertices - 2, 192), 8):
            # Front face
            faces.append([i, i + 1, i + 2])
            faces.append([i + 1, i + 3, i + 2])
            # Back face
            faces.append([i + 4, i + 6, i + 5])
            faces.append([i + 5, i + 6, i + 7])
            # Connect front to back
            faces.append([i, i + 4, i + 1])
            faces.append([i + 1, i + 4, i + 5])

        return np.array(faces) if faces else np.array([[0, 1, 2]])

    def to_json(self, output: SMPLOutput) -> str:
        """Convert SMPL output to JSON for web transmission"""
        return json.dumps({
            'vertices': output.vertices.tolist(),
            'faces': output.faces.tolist(),
            'joints': output.joints.tolist(),
            'body_pose': output.body_pose.tolist(),
            'global_orient': output.global_orient.tolist(),
            'betas': output.betas.tolist(),
            'transl': output.transl.tolist()
        })

    def reset(self):
        """Reset temporal state"""
        self._prev_pose = None
        self._prev_betas = None


class SimplifiedBodyModel:
    """
    A simplified body model that works without SMPL model files
    Creates a basic humanoid mesh from skeleton keypoints
    """

    # Body part dimensions (approximate, in meters)
    BODY_DIMS = {
        'head_radius': 0.10,
        'torso_width': 0.35,
        'torso_depth': 0.20,
        'upper_arm_radius': 0.04,
        'lower_arm_radius': 0.035,
        'upper_leg_radius': 0.06,
        'lower_leg_radius': 0.045,
        'hand_size': 0.08,
        'foot_length': 0.25,
    }

    def __init__(self, resolution: int = 8):
        """
        Args:
            resolution: Number of vertices per body part circle
        """
        self.resolution = resolution

    def create_mesh(self, joints: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create a humanoid mesh from joint positions

        Args:
            joints: (24, 3) joint positions

        Returns:
            Tuple of (vertices, faces)
        """
        all_vertices = []
        all_faces = []
        vertex_offset = 0

        # Create body parts
        # Head
        head_center = joints[15] if len(joints) > 15 else joints[0] + np.array([0, -0.2, 0])
        v, f = self._create_sphere(head_center, self.BODY_DIMS['head_radius'])
        all_vertices.append(v)
        all_faces.append(f + vertex_offset)
        vertex_offset += len(v)

        # Torso (simplified as ellipsoid)
        torso_center = (joints[0] + joints[12]) / 2 if len(joints) > 12 else joints[0]
        v, f = self._create_ellipsoid(
            torso_center,
            self.BODY_DIMS['torso_width'] / 2,
            self.BODY_DIMS['torso_depth'] / 2,
            np.linalg.norm(joints[12] - joints[0]) / 2 if len(joints) > 12 else 0.3
        )
        all_vertices.append(v)
        all_faces.append(f + vertex_offset)
        vertex_offset += len(v)

        # Limbs
        limb_pairs = [
            # (start_joint, end_joint, radius)
            (16, 18, 'upper_arm_radius'),  # left upper arm
            (17, 19, 'upper_arm_radius'),  # right upper arm
            (18, 20, 'lower_arm_radius'),  # left lower arm
            (19, 21, 'lower_arm_radius'),  # right lower arm
            (1, 4, 'upper_leg_radius'),    # left upper leg
            (2, 5, 'upper_leg_radius'),    # right upper leg
            (4, 7, 'lower_leg_radius'),    # left lower leg
            (5, 8, 'lower_leg_radius'),    # right lower leg
        ]

        for start_idx, end_idx, radius_key in limb_pairs:
            if start_idx < len(joints) and end_idx < len(joints):
                v, f = self._create_cylinder(
                    joints[start_idx],
                    joints[end_idx],
                    self.BODY_DIMS[radius_key]
                )
                all_vertices.append(v)
                all_faces.append(f + vertex_offset)
                vertex_offset += len(v)

        vertices = np.vstack(all_vertices)
        faces = np.vstack(all_faces)

        return vertices, faces

    def _create_sphere(self, center: np.ndarray, radius: float) -> Tuple[np.ndarray, np.ndarray]:
        """Create a UV sphere"""
        vertices = []
        faces = []

        for i in range(self.resolution + 1):
            lat = np.pi * i / self.resolution - np.pi / 2
            for j in range(self.resolution):
                lon = 2 * np.pi * j / self.resolution
                x = radius * np.cos(lat) * np.cos(lon)
                y = radius * np.sin(lat)
                z = radius * np.cos(lat) * np.sin(lon)
                vertices.append(center + np.array([x, y, z]))

        # Create faces
        for i in range(self.resolution):
            for j in range(self.resolution):
                p1 = i * self.resolution + j
                p2 = i * self.resolution + (j + 1) % self.resolution
                p3 = (i + 1) * self.resolution + j
                p4 = (i + 1) * self.resolution + (j + 1) % self.resolution
                faces.append([p1, p2, p3])
                faces.append([p2, p4, p3])

        return np.array(vertices), np.array(faces)

    def _create_ellipsoid(
        self, center: np.ndarray, rx: float, ry: float, rz: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Create an ellipsoid"""
        vertices = []
        faces = []

        for i in range(self.resolution + 1):
            lat = np.pi * i / self.resolution - np.pi / 2
            for j in range(self.resolution):
                lon = 2 * np.pi * j / self.resolution
                x = rx * np.cos(lat) * np.cos(lon)
                y = rz * np.sin(lat)
                z = ry * np.cos(lat) * np.sin(lon)
                vertices.append(center + np.array([x, y, z]))

        for i in range(self.resolution):
            for j in range(self.resolution):
                p1 = i * self.resolution + j
                p2 = i * self.resolution + (j + 1) % self.resolution
                p3 = (i + 1) * self.resolution + j
                p4 = (i + 1) * self.resolution + (j + 1) % self.resolution
                faces.append([p1, p2, p3])
                faces.append([p2, p4, p3])

        return np.array(vertices), np.array(faces)

    def _create_cylinder(
        self, start: np.ndarray, end: np.ndarray, radius: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Create a cylinder between two points"""
        direction = end - start
        length = np.linalg.norm(direction)
        if length < 0.001:
            return np.array([[0, 0, 0]]), np.array([[0, 0, 0]])

        direction = direction / length

        # Find perpendicular vectors
        if abs(direction[0]) < 0.9:
            perp1 = np.cross(direction, np.array([1, 0, 0]))
        else:
            perp1 = np.cross(direction, np.array([0, 1, 0]))
        perp1 = perp1 / np.linalg.norm(perp1)
        perp2 = np.cross(direction, perp1)

        vertices = []
        faces = []

        # Create circles at both ends
        for t in [0, 1]:
            center = start + direction * length * t
            for i in range(self.resolution):
                angle = 2 * np.pi * i / self.resolution
                point = center + radius * (np.cos(angle) * perp1 + np.sin(angle) * perp2)
                vertices.append(point)

        # Create faces
        for i in range(self.resolution):
            p1 = i
            p2 = (i + 1) % self.resolution
            p3 = self.resolution + i
            p4 = self.resolution + (i + 1) % self.resolution
            faces.append([p1, p3, p2])
            faces.append([p2, p3, p4])

        return np.array(vertices), np.array(faces)
