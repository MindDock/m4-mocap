"""
Pure PyTorch SMPL Implementation
No dependency on chumpy or smplx
"""

import pickle
import sys
import numpy as np
import torch
import torch.nn as nn
from typing import Optional, Tuple, Any
from pathlib import Path


# ============================================
# Mock chumpy module to allow loading SMPL pkl files
# ============================================

class MockChumpyArray(np.ndarray):
    """Mock chumpy Ch array - inherits from numpy.ndarray"""

    def __new__(cls, input_array=None, *args, **kwargs):
        if input_array is None:
            input_array = np.array([])
        obj = np.asarray(input_array).view(cls)
        return obj

    def __array_finalize__(self, obj):
        pass

    @property
    def r(self):
        """Return self as numpy array (chumpy compatibility)"""
        return np.asarray(self)

    def __reduce__(self):
        # For pickling
        return (MockChumpyArray, (np.asarray(self),))


class MockCh:
    """Mock chumpy Ch class - extracts data from 'x' attribute"""
    def __init__(self, *args, **kwargs):
        if args:
            self._data = np.asarray(args[0])
        else:
            self._data = None

    def __setstate__(self, state):
        """Handle pickle deserialization - chumpy stores data in 'x' key"""
        if isinstance(state, dict):
            # Chumpy objects store the actual array in 'x'
            if 'x' in state:
                self._data = state['x']
            else:
                self.__dict__.update(state)
        else:
            self._data = state

    def __getstate__(self):
        return {'x': self._data}

    @property
    def r(self):
        """Return the underlying numpy array"""
        data = getattr(self, '_data', None)
        if data is None:
            # Try to get from 'x' attribute
            data = getattr(self, 'x', None)
        if data is None:
            return np.array([])
        return np.asarray(data)

    @property
    def shape(self):
        return self.r.shape

    def __array__(self, dtype=None):
        return np.asarray(self.r, dtype=dtype)


# Create mock chumpy module
class MockChumpyModule:
    Ch = MockCh
    array = MockChumpyArray

    def __getattr__(self, name):
        # Return MockCh for any unknown attribute
        return MockCh


# Install mock chumpy before any pickle loading
mock_chumpy = MockChumpyModule()
sys.modules['chumpy'] = mock_chumpy
sys.modules['chumpy.ch'] = mock_chumpy
sys.modules['chumpy.utils'] = mock_chumpy
sys.modules['chumpy.linalg'] = mock_chumpy


class SMPLUnpickler(pickle.Unpickler):
    """Custom unpickler that handles chumpy arrays"""

    def find_class(self, module, name):
        # Redirect all chumpy references
        if 'chumpy' in module:
            return MockCh
        try:
            return super().find_class(module, name)
        except (ModuleNotFoundError, AttributeError):
            return MockCh


def to_numpy(val: Any) -> np.ndarray:
    """Convert any value to numpy array"""
    if val is None:
        return np.array([])
    # Handle scipy sparse matrices first
    if hasattr(val, 'toarray'):
        return np.asarray(val.toarray())
    if hasattr(val, 'todense'):
        return np.asarray(val.todense())
    if isinstance(val, np.ndarray):
        return val
    if hasattr(val, 'r'):
        r = val.r
        if hasattr(r, 'toarray'):
            return np.asarray(r.toarray())
        return np.asarray(r)
    if hasattr(val, '__array__'):
        return np.asarray(val)
    return np.array(val)


# ============================================
# SMPL Math Functions
# ============================================

def rodrigues(rot_vecs: torch.Tensor) -> torch.Tensor:
    """
    Convert axis-angle to rotation matrix using Rodrigues formula

    Args:
        rot_vecs: (N, 3) axis-angle vectors

    Returns:
        (N, 3, 3) rotation matrices
    """
    batch_size = rot_vecs.shape[0]
    device = rot_vecs.device
    dtype = rot_vecs.dtype

    angle = torch.norm(rot_vecs + 1e-8, dim=1, keepdim=True)
    rot_dir = rot_vecs / angle

    cos = torch.cos(angle).unsqueeze(-1)
    sin = torch.sin(angle).unsqueeze(-1)

    rx, ry, rz = rot_dir[:, 0], rot_dir[:, 1], rot_dir[:, 2]
    zeros = torch.zeros(batch_size, device=device, dtype=dtype)
    K = torch.stack([
        zeros, -rz, ry,
        rz, zeros, -rx,
        -ry, rx, zeros
    ], dim=1).reshape(batch_size, 3, 3)

    eye = torch.eye(3, device=device, dtype=dtype).unsqueeze(0)
    rot_mat = eye + sin * K + (1 - cos) * torch.bmm(K, K)

    return rot_mat


def blend_shapes(betas: torch.Tensor, shapedirs: torch.Tensor) -> torch.Tensor:
    """Apply shape blend shapes"""
    # Debug
    if shapedirs.ndim != 3:
        print(f"ERROR: shapedirs should be 3D, got {shapedirs.ndim}D with shape {shapedirs.shape}")
        # Try to reshape
        if shapedirs.ndim == 2:
            shapedirs = shapedirs.view(-1, 3, shapedirs.shape[-1])
    return torch.einsum('vcd,bd->bvc', shapedirs, betas)


def vertices2joints(J_regressor: torch.Tensor, vertices: torch.Tensor) -> torch.Tensor:
    """Compute joint locations from vertices"""
    if J_regressor.ndim != 2:
        print(f"ERROR: J_regressor should be 2D, got {J_regressor.ndim}D with shape {J_regressor.shape}")
    return torch.einsum('jv,bvc->bjc', J_regressor, vertices)


def lbs(
    betas: torch.Tensor,
    pose: torch.Tensor,
    v_template: torch.Tensor,
    shapedirs: torch.Tensor,
    posedirs: torch.Tensor,
    J_regressor: torch.Tensor,
    parents: torch.Tensor,
    lbs_weights: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Linear Blend Skinning"""
    batch_size = betas.shape[0]
    device = betas.device
    dtype = betas.dtype

    # Shape blend shapes
    v_shaped = v_template + blend_shapes(betas, shapedirs)

    # Joint locations
    J = vertices2joints(J_regressor, v_shaped)

    # Rotation matrices
    num_joints = pose.shape[1] // 3
    rot_mats = rodrigues(pose.view(-1, 3)).view(batch_size, num_joints, 3, 3)

    # Pose blend shapes (exclude root)
    pose_feature = (rot_mats[:, 1:, :, :] - torch.eye(3, device=device, dtype=dtype)).view(batch_size, -1)

    # Handle posedirs shape - may be (V, 3, P) or (V*3, P)
    pose_offsets = torch.zeros(batch_size, v_shaped.shape[1], 3, device=device, dtype=dtype)
    try:
        if posedirs.ndim == 3 and posedirs.shape[1] == 3:
            # Shape: (V, 3, P)
            if posedirs.shape[-1] == pose_feature.shape[-1]:
                pose_offsets = torch.einsum('vcp,bp->bvc', posedirs, pose_feature)
        elif posedirs.ndim == 2:
            # Shape: (V*3, P) - reshape and apply
            if posedirs.shape[-1] == pose_feature.shape[-1]:
                pd = posedirs.view(-1, 3, posedirs.shape[-1])
                pose_offsets = torch.einsum('vcp,bp->bvc', pd, pose_feature)
    except Exception:
        pass  # Use zero offsets if posedirs don't work

    v_posed = v_shaped + pose_offsets

    # Forward kinematics
    rel_transforms = torch.zeros(batch_size, num_joints, 4, 4, device=device, dtype=dtype)

    for j in range(num_joints):
        if parents[j] < 0:
            rel_transforms[:, j, :3, :3] = rot_mats[:, j]
            rel_transforms[:, j, :3, 3] = J[:, j]
            rel_transforms[:, j, 3, 3] = 1
        else:
            parent_transform = rel_transforms[:, parents[j]].clone()
            joint_offset = J[:, j] - J[:, parents[j]]

            local_transform = torch.zeros(batch_size, 4, 4, device=device, dtype=dtype)
            local_transform[:, :3, :3] = rot_mats[:, j]
            local_transform[:, :3, 3] = joint_offset
            local_transform[:, 3, 3] = 1

            rel_transforms[:, j] = torch.bmm(parent_transform, local_transform)

    posed_joints = rel_transforms[:, :, :3, 3].clone()

    # Skinning transforms
    transforms = rel_transforms.clone()
    transforms[:, :, :3, 3] = transforms[:, :, :3, 3] - torch.einsum(
        'bjcd,bjd->bjc', transforms[:, :, :3, :3], J
    )

    # Blend skinning
    T = torch.einsum('vj,bjcd->bvcd', lbs_weights, transforms)

    # Apply transforms
    v_homo = torch.cat([v_posed, torch.ones(batch_size, v_posed.shape[1], 1, device=device, dtype=dtype)], dim=-1)
    v_posed = torch.einsum('bvcd,bvd->bvc', T, v_homo)[:, :, :3]

    return v_posed, posed_joints


# ============================================
# SMPL Model Class
# ============================================

class SMPL(nn.Module):
    """SMPL model - no chumpy dependency"""

    NUM_JOINTS = 24
    NUM_BETAS = 10

    def __init__(
        self,
        model_path: str,
        gender: str = 'neutral',
        device: Optional[torch.device] = None
    ):
        super().__init__()

        self.gender = gender
        self.device = device or torch.device('cpu')

        # Load model
        model_file = self._find_model_file(model_path, gender)
        model_data = self._load_model(model_file)

        # Debug: print shapes
        print(f"  v_template: {model_data['v_template'].shape}")
        print(f"  shapedirs: {model_data['shapedirs'].shape}")
        print(f"  posedirs: {model_data['posedirs'].shape}")
        print(f"  J_regressor: {model_data['J_regressor'].shape}")
        print(f"  weights: {model_data['weights'].shape}")
        print(f"  faces: {model_data['f'].shape}")

        # Register buffers
        self.register_buffer('v_template', torch.tensor(model_data['v_template'], dtype=torch.float32))
        self.register_buffer('shapedirs', torch.tensor(model_data['shapedirs'], dtype=torch.float32))
        self.register_buffer('posedirs', torch.tensor(model_data['posedirs'], dtype=torch.float32))
        self.register_buffer('J_regressor', torch.tensor(model_data['J_regressor'], dtype=torch.float32))
        self.register_buffer('lbs_weights', torch.tensor(model_data['weights'], dtype=torch.float32))
        self.register_buffer('faces', torch.tensor(model_data['f'].astype(np.int64), dtype=torch.long))

        parents = model_data['kintree_table'][0].astype(np.int64)
        parents[0] = -1
        self.register_buffer('parents', torch.tensor(parents, dtype=torch.long))

        self.to(self.device)

        print(f"Loaded SMPL model: {model_file}")
        print(f"  Vertices: {self.v_template.shape[0]}, Faces: {self.faces.shape[0]}")

    def _find_model_file(self, model_path: str, gender: str) -> Path:
        """Find model file"""
        model_path = Path(model_path)
        g = gender[0].lower()  # 'n', 'm', or 'f'

        candidates = [
            model_path / 'smpl' / f'SMPL_{gender.upper()}.pkl',
            model_path / f'SMPL_{gender.upper()}.pkl',
            model_path / f'basicmodel_{g}_lbs_10_207_0_v1.1.0.pkl',
            model_path / f'SMPL_{gender}.pkl',
        ]

        # Also check for 'neutral' -> 'n' mapping
        if gender == 'neutral':
            candidates.append(model_path / 'basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl')

        for candidate in candidates:
            if candidate.exists():
                return candidate

        raise FileNotFoundError(f"SMPL model not found in {model_path}")

    def _load_model(self, model_file: Path) -> dict:
        """Load pkl file"""
        with open(model_file, 'rb') as f:
            model_data = SMPLUnpickler(f, encoding='latin1').load()

        # Convert all values to numpy
        result = {}
        for key, val in model_data.items():
            result[key] = to_numpy(val)

        # Ensure shapes
        if result['v_template'].ndim == 1:
            result['v_template'] = result['v_template'].reshape(-1, 3)

        if result['shapedirs'].shape[-1] > self.NUM_BETAS:
            result['shapedirs'] = result['shapedirs'][:, :, :self.NUM_BETAS]

        # Fix posedirs shape: should be (V, 3, (J-1)*9) = (6890, 3, 207)
        posedirs = result['posedirs']
        if posedirs.ndim == 2:
            # Shape is (V*3, (J-1)*9), reshape to (V, 3, (J-1)*9)
            num_pose_basis = posedirs.shape[-1]
            result['posedirs'] = posedirs.reshape(-1, 3, num_pose_basis)
        elif posedirs.ndim == 1:
            # Flatten, need to reshape
            result['posedirs'] = posedirs.reshape(-1, 3, 207)

        return result

    def forward(
        self,
        betas: Optional[torch.Tensor] = None,
        body_pose: Optional[torch.Tensor] = None,
        global_orient: Optional[torch.Tensor] = None,
        transl: Optional[torch.Tensor] = None,
    ) -> dict:
        """Forward pass"""
        batch_size = 1
        device = self.v_template.device

        if betas is None:
            betas = torch.zeros(batch_size, self.NUM_BETAS, device=device)
        else:
            batch_size = betas.shape[0]

        if global_orient is None:
            global_orient = torch.zeros(batch_size, 3, device=device)

        if body_pose is None:
            body_pose = torch.zeros(batch_size, (self.NUM_JOINTS - 1) * 3, device=device)
        elif body_pose.ndim == 3:
            body_pose = body_pose.reshape(batch_size, -1)

        if transl is None:
            transl = torch.zeros(batch_size, 3, device=device)

        full_pose = torch.cat([global_orient, body_pose], dim=1)

        vertices, joints = lbs(
            betas=betas,
            pose=full_pose,
            v_template=self.v_template,
            shapedirs=self.shapedirs,
            posedirs=self.posedirs,
            J_regressor=self.J_regressor,
            parents=self.parents,
            lbs_weights=self.lbs_weights,
        )

        vertices = vertices + transl.unsqueeze(1)
        joints = joints + transl.unsqueeze(1)

        # Coordinate system is now handled in pose_detector

        return {
            'vertices': vertices,
            'joints': joints,
            'faces': self.faces,
        }


def create_smpl(model_path: str, gender: str = 'neutral', device: Optional[torch.device] = None) -> SMPL:
    """Create SMPL model"""
    return SMPL(model_path=model_path, gender=gender, device=device)
