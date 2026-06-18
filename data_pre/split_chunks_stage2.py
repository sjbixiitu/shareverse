import os
import numpy as np
import cv2
from glob import glob
from tqdm import tqdm
import math

# Configuration Parameters
SRC_ROOT = "/path/to/your/raw_dataset"  # Root directory of raw dataset
DST_ROOT = "/path/to/your/training_dataset_stage2"  # Root directory of processed dataset
CAMERAS_SRC_DIR = f"{SRC_ROOT}/cameras"       # Source directory for npy files
VIDEOS_SRC_DIR = f"{SRC_ROOT}/videos"         # Source directory for videos
CAMERAS_OUT_DIR = f"{DST_ROOT}/cameras"      # Output directory for npy files
VIDEOS_OUT_DIR = f"{DST_ROOT}/videos"        # Output directory for videos
IMAGES_OUT_DIR = f"{DST_ROOT}/images"

SAMPLE_STEP = 3  # Sample one frame every 3 frames
SLICE_FRAMES = 29  # Base frame count per slice
TARGET_FRAMES = 33  # Target total frame count (29+4)
COORD_INDEX = slice(3, 6)  # Coordinate dimension index in npy data [3:,0,0]

def get_file_pairs(base_dir):
    """
    Get file list for all vehicle pairs
    Return format: {group_name: {"vehicle1": npy_path, "vehicle2": npy_path}}
    """
    npy_files = glob(os.path.join(base_dir, "*.npy"))
    file_groups = {}
    
    for npy_file in npy_files:
        # Extract base filename (remove vehicle suffix and extension)
        filename = os.path.basename(npy_file)
        base_name = "_".join(filename.split("_")[:-1])  # Remove vehicleX.npy suffix
        vehicle_num = filename.split("_")[-1].split(".")[0]  # vehicle1/vehicle2

        if base_name not in file_groups:
            file_groups[base_name] = {}
        file_groups[base_name][vehicle_num] = npy_file
    
    return file_groups

def load_video_frames(video_path, sample_step=3):
    """
    Load video and sample frames with specified step
    Return: sampled frame list, original total frame count
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Failed to open video file: {video_path}")
    
    frames = []
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Sample frames by step interval
    for idx in range(0, total_frames, sample_step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frames.append(frame)
        else:
            break
    
    cap.release()
    return np.array(frames), total_frames

def save_video_frames(frames, output_path, fps=8):
    """
    Save frame sequence as mp4 video
    """
    if len(frames) == 0:
        return
    
    height, width = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    for frame in frames:
        out.write(frame)
    
    out.release()

def save_video_first_frame(video_path, output_dir):
    """
    Extract the first frame of video and save as lossless PNG
    :param video_path: Path to source video file
    :param output_dir: Output directory for images
    """
    # Create output directory if not exists
    os.makedirs(output_dir, exist_ok=True)
    
    # Extract filename without extension
    filename = os.path.basename(video_path).replace(".mp4", "")
    img_path = os.path.join(output_dir, f"{filename}.png")
    
    # Skip if target image already exists
    if os.path.exists(img_path):
        return
    
    # Read first frame of video
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    if ret:
        # Save first frame as lossless PNG
        cv2.imwrite(img_path, frame, [cv2.IMWRITE_PNG_COMPRESSION, 0])
    cap.release()
    
def load_npy_data(npy_path, sample_step=3):
    """
    Load npy file and sample data by frame step
    Return: sampled npy array
    """
    npy_data = np.load(npy_path)
    # Sample along frame dimension
    sampled_data = npy_data[::sample_step]
    return sampled_data


def find_top1_nearest_frames(source_coord, target_npy, start_idx, end_idx):
    dists = []
    for idx in range(start_idx, min(end_idx, len(target_npy))):
        coord = target_npy[idx, COORD_INDEX, 0, 0]
        dist = np.linalg.norm(source_coord - coord)
        dists.append((dist, idx))
    
    # Sort by Euclidean distance ascending
    dists.sort()
    # Get index of closest frame
    nearest1_idx = dists[0][1]
  
    return nearest1_idx

def process_slice(
    source_frames, source_npy,
    target_video_frames, target_npy,
    slice_start, slice_end,
    search_start, search_end,
    is_first_slice=False
):
    """
    Process single data slice: extract base frames + append 4 supplement frames
    """
    # Extract base 29 frames
    base_frames = source_frames[slice_start:slice_end].copy()
    base_npy = source_npy[slice_start:slice_end].copy()
    
    # Prepare 4 supplement frames
    supplement_frames = []
    supplement_npy = []
    
    if is_first_slice:
        # For first slice: fill supplement with zero data
        if len(base_frames) > 0:
            # Video frames: pure black zero-filled frames
            h, w = base_frames[0].shape[:2]
            supplement_frames = [np.zeros((h, w, 3), dtype=np.uint8) for _ in range(4)]
        # Npy data: zero array
        supplement_npy = np.zeros((4,) + source_npy.shape[1:], dtype=source_npy.dtype)
    else:
        # For non-first slices: match nearest frames from paired vehicle data
        # Get coordinates of key frames in current source slice
        first_frame_idx = slice_start + 4
        mid1_frame_idx = slice_start + 12
        mid2_frame_idx = slice_start + 20
        last_frame_idx = slice_end - 1

        first_coord = source_npy[first_frame_idx, COORD_INDEX, 0, 0]
        mid1_coord = source_npy[mid1_frame_idx, COORD_INDEX, 0, 0]
        mid2_coord = source_npy[mid2_frame_idx, COORD_INDEX, 0, 0]
        last_coord = source_npy[last_frame_idx, COORD_INDEX, 0, 0]
        
        nearest1 = find_top1_nearest_frames(first_coord+1, target_npy, search_start, search_end)
        nearest2 = find_top1_nearest_frames(mid1_coord, target_npy, search_start, search_end)
        nearest3 = find_top1_nearest_frames(mid2_coord, target_npy, search_start, search_end)
        nearest4 = find_top1_nearest_frames(last_coord, target_npy, search_start, search_end)

        # Collect supplement frame indices
        supplement_indices = [nearest1, nearest2, nearest3, nearest4]
        supplement_frames = [target_video_frames[idx] for idx in supplement_indices]
        supplement_npy = target_npy[supplement_indices]
    
    # Concatenate to reach target frame count
    final_frames = np.concatenate([base_frames, supplement_frames], axis=0)[:TARGET_FRAMES]
    final_npy = np.concatenate([base_npy, supplement_npy], axis=0)[:TARGET_FRAMES]
    
    return final_frames, final_npy

def process_vehicle_pair(base_name, vehicle1_npy, vehicle2_npy):
    """
    Process one pair of vehicle data files
    """
    # 1. Locate corresponding video files
    vehicle1_video = os.path.join(VIDEOS_SRC_DIR, os.path.basename(vehicle1_npy).replace(".npy", ".mp4"))
    vehicle2_video = os.path.join(VIDEOS_SRC_DIR, os.path.basename(vehicle2_npy).replace(".npy", ".mp4"))
    
    # Check file existence
    for f in [vehicle1_npy, vehicle2_npy, vehicle1_video, vehicle2_video]:
        if not os.path.exists(f):
            print(f"Warning: File missing, skip {f}")
            return
    
    # 2. Load and sample video frames
    print(f"Processing {base_name}...")
    v1_frames, _ = load_video_frames(vehicle1_video, SAMPLE_STEP)
    v2_frames, _ = load_video_frames(vehicle2_video, SAMPLE_STEP)
    
    # 3. Load and sample npy motion data
    v1_npy = load_npy_data(vehicle1_npy, SAMPLE_STEP)
    v2_npy = load_npy_data(vehicle2_npy, SAMPLE_STEP)
    
    # Ensure frame counts match between video and npy
    assert len(v1_frames) == len(v1_npy), f"Frame count mismatch: vehicle1 video vs npy"
    assert len(v2_frames) == len(v2_npy), f"Frame count mismatch: vehicle2 video vs npy"
    
    # 4. Calculate total slice count
    total_frames = len(v1_frames)
    num_slices = (total_frames + SLICE_FRAMES - 1) // SLICE_FRAMES  # Ceiling division
    
    # 5. Process each data slice
    for slice_idx in tqdm(range(num_slices), desc=f"Processing slices of {base_name}"):
        # Calculate slice start and end index
        slice_start = slice_idx * SLICE_FRAMES
        slice_end = min((slice_idx + 1) * SLICE_FRAMES, total_frames)
        
        # Handle incomplete slice: pad backward to fill full SLICE_FRAMES length
        if slice_end - slice_start < SLICE_FRAMES:
            slice_start = max(0, total_frames - SLICE_FRAMES)
            slice_end = total_frames
        
        # Search range constraint for causality: only search frames before current slice
        search_end = slice_start  # Search interval [0, slice_start)
        search_start = 0
        
        # Process vehicle1 data slice
        is_first_slice = (slice_idx == 0)
        v1_final_frames, v1_final_npy = process_slice(
            v1_frames, v1_npy,
            v2_frames, v2_npy,
            slice_start, slice_end,
            search_start, search_end,
            is_first_slice
        )
        
        # Process vehicle2 data slice
        v2_final_frames, v2_final_npy = process_slice(
            v2_frames, v2_npy,
            v1_frames, v1_npy,
            slice_start, slice_end,
            search_start, search_end,
            is_first_slice
        )
        
        # 6. Export processed outputs
        # Build output filename suffix for slice
        slice_suffix = f"_chunk{slice_idx + 1}"
        
        # Export vehicle1 video
        v1_video_output = os.path.join(
            VIDEOS_OUT_DIR,
            os.path.basename(vehicle1_video).replace(".mp4", f"{slice_suffix}.mp4")
        )
        save_video_frames(v1_final_frames, v1_video_output)
        save_video_first_frame(v1_video_output, IMAGES_OUT_DIR)

        # Export vehicle1 npy data
        v1_npy_output = os.path.join(
            CAMERAS_OUT_DIR,
            os.path.basename(vehicle1_npy).replace(".npy", f"{slice_suffix}.npy")
        )
        np.save(v1_npy_output, v1_final_npy)
        
        # Export vehicle2 video
        v2_video_output = os.path.join(
            VIDEOS_OUT_DIR,
            os.path.basename(vehicle2_video).replace(".mp4", f"{slice_suffix}.mp4")
        )
        save_video_frames(v2_final_frames, v2_video_output)
        save_video_first_frame(v2_video_output, IMAGES_OUT_DIR)

        # Export vehicle2 npy data
        v2_npy_output = os.path.join(
            CAMERAS_OUT_DIR,
            os.path.basename(vehicle2_npy).replace(".npy", f"{slice_suffix}.npy")
        )
        np.save(v2_npy_output, v2_final_npy)

def main():
    """
    Main entry function of data processing pipeline
    """
    os.makedirs(CAMERAS_OUT_DIR, exist_ok=True)
    os.makedirs(VIDEOS_OUT_DIR, exist_ok=True)
    os.makedirs(IMAGES_OUT_DIR, exist_ok=True)

    # Retrieve all paired file groups
    file_groups = get_file_pairs(CAMERAS_SRC_DIR)
 
    group_list = list(file_groups.items())
    group = group_list[:]

    # Iterate and process each vehicle group
    for base_name, vehicle_files in group:
        # Validate complete vehicle1 + vehicle2 pair
        if "vehicle1" in vehicle_files and "vehicle2" in vehicle_files:
            process_vehicle_pair(
                base_name,
                vehicle_files["vehicle1"],
                vehicle_files["vehicle2"]
            )
        else:
            print(f"Warning: {base_name} missing matched vehicle file pair, skip")

if __name__ == "__main__":
    # Validate source directories existence
    for dir_path in [CAMERAS_SRC_DIR, VIDEOS_SRC_DIR]:
        if not os.path.exists(dir_path):
            print(f"Error: Target directory does not exist {dir_path}")
            exit(1)
    
    main()