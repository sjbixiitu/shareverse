import cv2
import numpy as np
import os
from typing import Tuple, List, Optional, Dict
import math
from tqdm import tqdm
from scipy.ndimage import gaussian_filter
import glob

class PanoramaStitcher:
    def __init__(self, output_size: Tuple[int, int] = (2000, 1000)):
        """
        Initialize panorama stitcher
        
        Args:
            output_size: Output panorama size (width, height)
        """
        self.output_width, self.output_height = output_size
        
        # Camera parameters 【Fixed: Separate horizontal/vertical FOV】
        self.cameras = {
            'front': {'pos': np.array([1.0, 0.0, 1.8]), 'yaw': 180, 'hfov': 110, 'vfov': 87.19},
            'rear': {'pos': np.array([-1.0, 0.0, 1.8]), 'yaw': 0, 'hfov': 110, 'vfov': 87.19},
            'left': {'pos': np.array([0.0, -1.0, 1.8]), 'yaw': -90, 'hfov': 110, 'vfov': 87.19},
            'right': {'pos': np.array([0.0, 1.0, 1.8]), 'yaw': 90, 'hfov': 110, 'vfov': 87.19}
        }
        
        # Original view resolution
        self.original_view_size = (360, 240)  # Downsampled resolution
        
        # Precompute mapping tables
        self.maps = {}
        self.generate_mappings()
    
    def generate_mappings(self):
        """Generate spherical coordinate mapping relations"""
        print("Generating spherical coordinate mapping relations...")
        
        for cam_name, cam in self.cameras.items():
            # Create coordinate grid for panorama
            y_indices, x_indices = np.meshgrid(
                np.arange(self.output_height), 
                np.arange(self.output_width), 
                indexing='ij'
            )
            
            # Convert panorama pixel coordinates to spherical coordinates
            # Longitude: 0 to 2π (corresponds to panorama width)
            # Latitude: -π/2 to π/2 (corresponds to panorama height)
            u = x_indices.astype(np.float32) / self.output_width
            v = y_indices.astype(np.float32) / self.output_height
            
            # Convert to spherical coordinates (θ, φ)
            # θ: Longitude angle (0 to 2π)
            # φ: Latitude angle (-π/2 to π/2)
            theta = u * 2.0 * np.pi
            phi = (v - 0.5) * np.pi
            
            # Spherical coordinates to Cartesian coordinates (unit sphere)
            x_sphere = np.cos(phi) * np.cos(theta)
            y_sphere = np.cos(phi) * np.sin(theta)
            z_sphere = np.sin(phi)
            
            # Calculate camera rotation matrix
            yaw_rad = np.deg2rad(cam['yaw'])
            R = np.array([
                [np.cos(yaw_rad), -np.sin(yaw_rad), 0],
                [np.sin(yaw_rad), np.cos(yaw_rad), 0],
                [0, 0, 1]
            ])
            
            # Rotate points into camera coordinate system
            points_cam = np.stack([x_sphere, y_sphere, z_sphere], axis=-1)
            points_cam = points_cam @ R.T
            
            # Normalize
            norm = np.linalg.norm(points_cam, axis=-1, keepdims=True)
            points_cam = points_cam / (norm + 1e-6)
            
            # Extract coordinates under camera system
            x_cam = points_cam[..., 0]
            y_cam = points_cam[..., 1]
            z_cam = points_cam[..., 2]
            
            # Calculate view direction 【Fixed: Separate horizontal/vertical focal length】
            hfov_rad = np.deg2rad(cam['hfov'])
            vfov_rad = np.deg2rad(cam['vfov'])
            
            # Compute horizontal and vertical focal length separately
            fx = self.original_view_size[0] / (2 * np.tan(hfov_rad / 2))
            fy = self.original_view_size[1] / (2 * np.tan(vfov_rad / 2))
            
            # Convert camera coordinates to image pixel coordinates
            u_cam = fx * (y_cam / (x_cam + 1e-6)) + self.original_view_size[0] / 2
            v_cam = fy * (z_cam / (x_cam + 1e-6)) + self.original_view_size[1] / 2
            
            # Create mapping tables
            map_x = u_cam.astype(np.float32)
            map_y = v_cam.astype(np.float32)
            
            # Create mask (only keep points in front of camera)
            # In camera coordinate system, x_cam > 0 means point is in front
            valid_mask = (x_cam > 0).astype(np.float32)
            
            # Add FOV range limit 【Fixed: Separate horizontal/vertical angle limits】
            theta_cam = np.arctan2(y_cam, x_cam)
            phi_cam = np.arctan2(z_cam, x_cam)
            
            hfov_half = hfov_rad / 2
            vfov_half = vfov_rad / 2
            angle_mask = (np.abs(theta_cam) < hfov_half) & (np.abs(phi_cam) < vfov_half)
            valid_mask = valid_mask * angle_mask.astype(np.float32)
            
            # Boundary clipping
            map_x = np.clip(map_x, 0, self.original_view_size[0] - 1)
            map_y = np.clip(map_y, 0, self.original_view_size[1] - 1)
            
            self.maps[cam_name] = {
                'map_x': map_x,
                'map_y': map_y,
                'mask': valid_mask
            }
        
        print("Spherical coordinate mapping generation completed")
    
    def extract_views(self, frame: np.ndarray) -> dict:
        """
        Extract four perspective views from stitched frame
        
        Args:
            frame: Input stitched frame (480x720)
            
        Returns:
            dict: Dictionary containing images of four perspectives
        """
        h, w = frame.shape[:2]
        
        # Ensure input resolution matches requirement
        if w != 720 or h != 480:
            print(f"Warning: Input frame size should be 720x480, got {w}x{h}, will resize automatically")
            frame = cv2.resize(frame, (720, 480))
        
        # Extract four views
        views = {}
        
        # Top-left: front view
        views['front'] = frame[0:240, 0:360]
        # Top-right: rear view
        views['rear'] = frame[0:240, 360:720]
        # Bottom-left: left view
        views['left'] = frame[240:480, 0:360]
        # Bottom-right: right view
        views['right'] = frame[240:480, 360:720]
        
        return views

    def multi_band_blend(self, images, masks, num_levels=5):
        """
        Multi-band blending (core new function)
        :param images: List of projected images (H,W,3) float32
        :param masks: List of weight masks (H,W) float32
        :param num_levels: Number of pyramid levels
        :return: Blended image uint8
        """
        h, w = images[0].shape[:2]
        num_images = len(images)

        # Normalize weight
        weights = np.stack(masks, axis=0)
        total_weight = np.sum(weights, axis=0) + 1e-6
        weights = weights / total_weight[None, :, :]

        # Build Gaussian pyramids (weights)
        weight_pyramids = []
        for weight in weights:
            pyr = [weight]
            current = weight
            for _ in range(num_levels - 1):
                current = gaussian_filter(current, sigma=2)
                pyr.append(current)
            weight_pyramids.append(pyr)

        # Build Laplacian pyramids (images)
        laplacian_pyramids = []
        for img in images:
            pyr = []
            current = img
            for i in range(num_levels):
                if i < num_levels - 1:
                    blurred = gaussian_filter(current, sigma=2)
                    lap = current - blurred
                    pyr.append(lap)
                    current = blurred
                else:
                    pyr.append(current)
            laplacian_pyramids.append(pyr)

        # Blend each pyramid level
        fused_pyr = []
        for lvl in range(num_levels):
            fused = np.zeros_like(images[0])
            for i in range(num_images):
                weight = weight_pyramids[i][lvl][:, :, None]
                fused += laplacian_pyramids[i][lvl] * weight
            fused_pyr.append(fused)

        # Reconstruct final image
        result = fused_pyr[-1]
        for lvl in reversed(range(num_levels - 1)):
            result = result + fused_pyr[lvl]

        result = np.clip(result, 0, 255).astype(np.uint8)
        return result
    
    def stitch_panorama(self, views: dict) -> np.ndarray:
        """
        Stitch four perspective images into panorama (upgraded to multi-band blending)
        Only fill blank uncovered area with white, original black objects in scene remain unchanged
        """
        # Store warped images + weight masks
        warped_images = []
        weight_masks = []
        all_masks = []  # Collect valid masks of all cameras
        
        for cam_name, view in views.items():
            if cam_name not in self.maps:
                continue
            
            map_data = self.maps[cam_name]
            map_x = map_data['map_x']
            map_y = map_data['map_y']
            mask = map_data['mask']
            
            all_masks.append(mask)
            
            # Remap perspective image
            remapped = cv2.remap(view, map_x, map_y,
                            cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT,
                            borderValue=(0, 0, 0))
            
            # Gaussian weight distribution
            center_x, center_y = self.original_view_size[0] / 2, self.original_view_size[1] / 2
            dist_x = (map_x - center_x) / center_x
            dist_y = (map_y - center_y) / center_y
            dist = np.sqrt(dist_x**2 + dist_y**2)
            weight = np.exp(-dist**2 * 2)
            weight = weight * mask
            
            # Cache data
            warped_images.append(remapped.astype(np.float32))
            weight_masks.append(weight)
        
        # Multi-band blending
        panorama = self.multi_band_blend(warped_images, weight_masks)

        # ---------- Core logic: Only fill areas not covered by any camera with white ----------
        # Merge all camera valid regions: pixel is valid if covered by at least one camera
        total_valid_mask = np.zeros((self.output_height, self.output_width), dtype=np.bool_)
        for m in all_masks:
            total_valid_mask = np.logical_or(total_valid_mask, m > 0.01)
        
        # Blank area with zero camera coverage
        empty_mask = np.logical_not(total_valid_mask)
        # Fill blank area with pure white, original scene (including native black) untouched
        panorama[empty_mask] = [255, 255, 255]
        # -----------------------------------------------------------------------------------

        return panorama, total_valid_mask

    def crop_valid_area(self, image: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
        """
        Auto crop: Preserve maximum valid area, cut off pure white invalid regions
        """
        # Find minimum bounding rectangle of valid pixels
        coords = np.argwhere(valid_mask)
        if len(coords) == 0:
            return image  # No valid pixels, return original image
        
        y_min, x_min = coords.min(axis=0)
        y_max, x_max = coords.max(axis=0)
        
        # Perform cropping
        cropped = image[y_min:y_max+1, x_min:x_max+1]
        return cropped

    def process_single_video(self, video_path: str, save_root: str, 
                           frame_interval: int = 1, max_frames: Optional[int] = None):
        """
        Process single video file
        """
        # Parse filename to extract base and vehicle info
        filename = os.path.basename(video_path)
        name_part = os.path.splitext(filename)[0]
        
        # Extract base id string (e.g. base2150)
        base_str = [p for p in name_part.split("_") if p.startswith("base")][0]
        # Extract vehicle id string (e.g. vehicle1)
        vehicle_str = [p for p in name_part.split("_") if p.startswith("vehicle")][0]
        
        # Create output directory: ./sucai_quanjing/baseXXXX_vehicleX/
        save_dir = os.path.join(save_root, f"{base_str}_{vehicle_str}")
        os.makedirs(save_dir, exist_ok=True)

        # Open video capture
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Failed to open video: {video_path}")
            return

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if max_frames:
            total_frames = min(total_frames, max_frames)

        frame_count = 0
        save_count = 0

        with tqdm(total=total_frames, desc=f"Processing {vehicle_str}") as pbar:
            while frame_count < total_frames:
                ret, frame = cap.read()
                if not ret:
                    break

                if frame_count % frame_interval == 0:
                    try:
                        # Extract views + stitch panorama
                        views = self.extract_views(frame)
                        panorama, valid_mask = self.stitch_panorama(views)
                        
                        # Auto crop valid region
                        cropped_pano = self.crop_valid_area(panorama, valid_mask)
                        
                        # Save image: 00.png, 01.png...
                        save_name = f"{base_str}_{vehicle_str}_{save_count:02d}.png"
                        save_path = os.path.join(save_dir, save_name)
                        cv2.imwrite(save_path, cropped_pano)
                        
                        save_count += 1
                    except Exception as e:
                        print(f"Error processing frame {frame_count}: {e}")

                frame_count += 1
                pbar.update(1)

        cap.release()
        print(f"{vehicle_str} processing finished, total saved frames: {save_count}")

    def process_folder(self, input_folder: str, save_root: str = "./sucai_quanjing",
                      frame_interval: int = 1, max_frames: Optional[int] = None):
        """
        Batch process all vehicle1/vehicle2 video files under input folder
        """
        # Get all mp4 video files
        video_paths = sorted(glob.glob(os.path.join(input_folder, "*.mp4")))
        if not video_paths:
            print("No video files found!")
            return

        print(f"Found {len(video_paths)} videos, start batch processing...")
        
        # Process each video one by one
        for video_path in video_paths:
            self.process_single_video(
                video_path=video_path,
                save_root=save_root,
                frame_interval=frame_interval,
                max_frames=max_frames
            )
        
        print("✅ All videos processed successfully!")


def main():
    """Main function: Batch process all videos in target folder"""
    # Input video directory
    input_video_folder = "/your/path/to/your/generated_videos"
    
    # Initialize stitcher (keep original 1440x720 resolution)
    stitcher = PanoramaStitcher(output_size=(1440, 720))
    
    # Batch process entire folder
    stitcher.process_folder(
        input_folder=input_video_folder,
        save_root="/your/path/to/save/panoramas",
        frame_interval=1,    # Process every single frame
        max_frames=1      # Process all frames
    )


if __name__ == "__main__":
    main()