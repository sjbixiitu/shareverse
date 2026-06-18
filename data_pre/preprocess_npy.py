import os
import json
import numpy as np
import glob
from math import radians, cos, sin
import torch
from einops import rearrange
import torch.nn.functional as F
from pathlib import Path


def euler_to_rotation_matrix(roll, pitch, yaw):
    """
    Convert Euler angles to rotation matrix (CARLA left-handed coordinate system)
    Z-up, X-forward, Y-right
    Rotation order: ZYX (yaw-pitch-roll)
    """
    # Convert angles to radians
    roll, pitch, yaw = radians(roll), radians(pitch), radians(yaw)
    
    # Calculate rotation matrix for left-handed coordinate system
    # Rotation around Z axis (yaw)
    Rz = np.array([
        [cos(yaw), -sin(yaw), 0],
        [sin(yaw), cos(yaw), 0],
        [0, 0, 1]
    ])
    
    # Rotation around Y axis (pitch)
    Ry = np.array([
        [cos(pitch), 0, -sin(pitch)],
        [0, 1, 0],
        [sin(pitch), 0, cos(pitch)]
    ])
    
    # Rotation around X axis (roll)
    Rx = np.array([
        [1, 0, 0],
        [0, cos(roll), sin(roll)],
        [0, -sin(roll), cos(roll)]
    ])
    
    # Combine rotation matrices: R = Rz * Ry * Rx
    R = Rz @ Ry @ Rx
    return R


def create_camera_pose(extrinsic_data):
    """
    Create 4x4 camera pose matrix
    """
    location = extrinsic_data['location']
    rotation = extrinsic_data['rotation']
    
    # Obtain rotation matrix
    R = euler_to_rotation_matrix(rotation['roll'], rotation['pitch'], rotation['yaw'])
    
    # Build 4x4 homogeneous transformation matrix
    pose_matrix = np.eye(4)
    pose_matrix[:3, :3] = R
    pose_matrix[0, 3] = location['x']
    pose_matrix[1, 3] = location['y']
    pose_matrix[2, 3] = location['z']
    
    return pose_matrix

def create_intrinsic_matrix(intrinsic_data):
    """
    Create 3x3 intrinsic matrix
    """
    intrinsic = np.eye(3)
    intrinsic[0, 0] = intrinsic_data['fx']  # fx
    intrinsic[1, 1] = intrinsic_data['fy']  # fy
    intrinsic[0, 2] = intrinsic_data['cx']  # cx
    intrinsic[1, 2] = intrinsic_data['cy']  # cy
    
    return intrinsic


def load_single_vehicle_json(json_path):
    """Read single vehicle json file, return cropped poses and intrinsics (in memory only, no intermediate file saved)"""
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    if isinstance(data, list):
        data.sort(key=lambda x: x['frame_id'])
        N = len(data)
    else:
        data = [data]
        N = 1

    camera_poses = np.zeros((N, 4, 4), dtype=np.float32)
    intrinsics = np.zeros((N, 3, 3), dtype=np.float32)

    for i, frame_data in enumerate(data):
        camera_poses[i] = create_camera_pose(frame_data['extrinsic'])
        intrinsics[i] = create_intrinsic_matrix(frame_data['intrinsic'])

    # Keep original step sampling [::4]
    camera_poses = camera_poses[::4]
    intrinsics = intrinsics[::4]
    return camera_poses, intrinsics


def get_raymap_from_camera_parameters(
    intrinsic,
    camera_pose,
    H,
    W,
    vae_downsample=8,
    align_corners=True,
):
    def get_raymap_from_trans2d(intrinsic, H, W):
        fu = intrinsic[:, 0, 0].unsqueeze(-1).unsqueeze(-1)
        fv = intrinsic[:, 1, 1].unsqueeze(-1).unsqueeze(-1)
        cu = intrinsic[:, 0, 2].unsqueeze(-1).unsqueeze(-1)
        cv = intrinsic[:, 1, 2].unsqueeze(-1).unsqueeze(-1)

        u, v = torch.meshgrid(torch.arange(W), torch.arange(H), indexing="xy")
        u = u.unsqueeze(0).repeat(intrinsic.shape[0], 1, 1).to(intrinsic.device)
        v = v.unsqueeze(0).repeat(intrinsic.shape[0], 1, 1).to(intrinsic.device)

        z_cam = torch.ones_like(u).to(intrinsic.device)
        x_cam = (u - cu) / fu
        y_cam = (v - cv) / fv
        addition_dim = torch.ones_like(u).to(intrinsic.device)
        return torch.stack((x_cam, y_cam, z_cam, addition_dim), dim=-1)

    raymap_cam = get_raymap_from_trans2d(intrinsic, H, W).to(camera_pose.device)

    T, raymap_cam_h, raymap_cam_w, _ = raymap_cam.shape
    raymap_cam = rearrange(raymap_cam, "t h w c -> t c (h w)")

    _camera_pose = camera_pose.clone()
    _camera_pose[:, :3, 3] = 0.0
    raymap_world = torch.bmm(_camera_pose, raymap_cam)
    raymap_world = rearrange(
        raymap_world, "t c (h w) -> t c h w", h=raymap_cam_h, w=raymap_cam_w
    )

    if vae_downsample != 1:
        raymap_world = F.interpolate(
            raymap_world,
            scale_factor=1 / vae_downsample,
            mode="bilinear",
            align_corners=align_corners,
        )
    raymap_world = raymap_world[:, :3]
    ray_o = torch.ones_like(raymap_world).to(raymap_world.device) * camera_pose[
        :, :3, 3
    ].unsqueeze(-1).unsqueeze(-1)

    raymap_world = torch.cat([raymap_world, ray_o], dim=1)
    return raymap_world


def camera_pose_to_raymap(
    camera_pose,
    intrinsic,
    ray_o_scale_factor: float = 10.0,
    dmax: float = 1.0,
    H: int = 480,
    W: int = 720,
    vae_downsample: int = 8,
    align_corners: bool = False,
) -> np.ndarray:
    """
    Convert camera pose to raymap.

    Args:
        camera_pose: (N, 4, 4) camera poses
        intrinsic: (N, 3, 3) intrinsics
        ray_o_scale_factor: A constant scale factor for ray_o to avoid too large translation values.
            Default to 10.0. If you use pre-trained AetherV1 model, you should always set it to 10.0.
        dmax: A constant scale factor for ray_d to avoid too large translation values.
            It should be equal to the maximum disparity value (before sqrt) of the sequence
            if you have ground truth disparity. Default to 1.0.
    Returns:
        (N, 6, H, W) raymap
    """
    is_numpy = isinstance(camera_pose, np.ndarray)
    if is_numpy:
        camera_pose = torch.from_numpy(camera_pose).float()
        intrinsic = torch.from_numpy(intrinsic).float()
    scale_factor = 1.0 / dmax
    camera_pose[:, :3, 3] = camera_pose[:, :3, 3] / scale_factor
    raymap = get_raymap_from_camera_parameters(
        intrinsic,
        camera_pose,
        H,
        W,
        vae_downsample,
        align_corners,
    )
    if is_numpy:
        raymap = raymap.cpu().numpy()
    return raymap


def main():
    # ========== Modify root directory here ==========
    root_dir = "/path/to/your/calibration_of_raw_dataset"
    root_dir = Path(root_dir)
    if not root_dir.is_dir():
        print(f"Directory does not exist: {root_dir}")
        return

    # Output cameras folder: parent directory of root_dir / cameras
    out_camera_dir = root_dir.parent / "cameras"
    out_camera_dir.mkdir(exist_ok=True, parents=True)
    print(f"Final raymap output directory: {out_camera_dir}")

    # Traverse all vehicle1 json files
    vehicle1_json_list = sorted(list(root_dir.glob("*_vehicle1.json")))
    if not vehicle1_json_list:
        print("No *_{vehicle1}.json files found under root_dir")
        return

    for v1_json_path in vehicle1_json_list:
        # Split prefix: Town01_Opt_clear_base1_layer1_offset1
        stem_full = v1_json_path.stem
        prefix = stem_full.rsplit("_vehicle1", 1)[0]
        v2_json_name = f"{prefix}_vehicle2.json"
        v2_json_path = root_dir / v2_json_name

        if not v2_json_path.exists():
            print(f"Missing paired file: {v2_json_name}, skip group {prefix}")
            continue

        print(f"\n===== Processing paired group: {prefix} =====")

        # 1. Load two groups of json, get poses & intrinsics in memory without saving intermediate npy
        v1_poses, v1_intri = load_single_vehicle_json(str(v1_json_path))
        v2_poses, v2_intri = load_single_vehicle_json(str(v2_json_path))
        print(f"vehicle1 poses shape: {v1_poses.shape}, vehicle2 poses shape: {v2_poses.shape}")

        # 2. Original logic: compute XY centroid + random offset centering (original code fully reserved)
        all_trans = np.concatenate([v1_poses[:, :3, 3], v2_poses[:, :3, 3]], axis=0)
        centroid = np.mean(all_trans[:, :2], axis=0)
        random_offset = np.random.uniform(-50, 50, size=2)
        new_centroid = centroid + random_offset
        print(f"Original centroid: {centroid}, random offset: {random_offset}, new centroid: {new_centroid}")

        def center_poses(poses, new_center):
            new_poses = poses.copy()
            new_poses[:, 0, 3] = (new_poses[:, 0, 3] - new_center[0]) / 10.0
            new_poses[:, 1, 3] = (new_poses[:, 1, 3] - new_center[1]) / 10.0
            new_poses[:, 2, 3] = np.where(new_poses[:, 2, 3] > 100, new_poses[:, 2, 3] / 100.0, new_poses[:, 2, 3])
            return new_poses

        v1_poses_cent = center_poses(v1_poses, new_centroid)
        v2_poses_cent = center_poses(v2_poses, new_centroid)

        # 3. Compute raymap (original parameters unchanged)
        print("Calculating vehicle1 raymap...")
        v1_raymap = camera_pose_to_raymap(
            v1_poses_cent, v1_intri,
            H=480, W=720, vae_downsample=8
        )
        print("Calculating vehicle2 raymap...")
        v2_raymap = camera_pose_to_raymap(
            v2_poses_cent, v2_intri,
            H=480, W=720, vae_downsample=8
        )

        # 4. Save final raymap npy to parent cameras folder, filename consistent with json
        save_v1 = out_camera_dir / f"{prefix}_vehicle1.npy"
        save_v2 = out_camera_dir / f"{prefix}_vehicle2.npy"
        np.save(save_v1, v1_raymap)
        np.save(save_v2, v2_raymap)

        print(f"Saved: {save_v1} | shape={v1_raymap.shape}")
        print(f"Saved: {save_v2} | shape={v2_raymap.shape}")

    print("\nAll paired groups processed!")


if __name__ == "__main__":
    main()