import os
import cv2
import numpy as np
import ffmpeg
from pathlib import Path
import re
from PIL import Image
import glob

def get_total_frames(video_path):
    """Get total frames of video"""
    if video_path.endswith('.mp4'):
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        return total_frames
    else:  # .mov file
        probe = ffmpeg.probe(video_path)
        video_info = next(stream for stream in probe['streams'] if stream['codec_type'] == 'video')
        return int(video_info['nb_frames'])

def split_mp4_video(input_path, output_path, start_frame, end_frame):
    """Split MP4 video file (modified: extract frames with step=3, keep 49 frames)"""
    cap = cv2.VideoCapture(input_path)
    
    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    
    # Create output video
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    # Target: extract 49 frames (step=3)
    target_frames = 49
    frame_count = 0
    # Iterate original frame range with step 3
    for frame_idx in range(start_frame, end_frame, 3):
        if frame_count >= target_frames:
            break
        # Jump to target frame
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            break
        out.write(frame)
        frame_count += 1
    
    cap.release()
    out.release()

def split_npy_file(input_path, output_path, start_frame, end_frame):
    """Split npy file"""
    data = np.load(input_path)
    chunk = data[start_frame:end_frame:3]
    np.save(output_path, chunk)

def get_chunk_ranges(total_frames, chunk_size=49):
    """Calculate chunk ranges (modified: each chunk takes 147 raw frames, slide forward by 50 raw frames)"""
    chunks = []
    # Raw frames required per chunk (extract 49 frames with step=2)
    raw_frames_per_chunk = chunk_size * 3  # 147 raw frames
    # Slide step in raw frames: (49-24)*2=50, 24 is integer half of 49
    step = (chunk_size - (chunk_size // 2)) * 2  # 50 frames
    
    if total_frames <= raw_frames_per_chunk:
        return None
    else:
        current_start = 0
        while True:
            current_end = current_start + raw_frames_per_chunk
            if current_end <= total_frames:
                chunks.append((current_start, current_end))
                current_start += step
            else:
                # Last chunk less than 147 frames, take last 147 frames from end
                final_start = max(0, total_frames - raw_frames_per_chunk)
                chunks.append((final_start, total_frames))
                break
    return chunks

def extract_first_frame(video_path, output_path):
    """Extract first frame of video and save as image"""
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    if ret:
        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        # Save image
        Image.fromarray(frame_rgb).save(output_path)
    cap.release()
    return ret

def process_vehicle_files(root_path, save_path):
    """Process all vehicle files in subfolders"""
    
    # Create output directories (use new save_path)
    output_dirs = {
        'videos': os.path.join(save_path, 'videos'),
        'cameras': os.path.join(save_path, 'cameras'),
        'images': os.path.join(save_path, 'images')
    }
    
    for dir_path in output_dirs.values():
        os.makedirs(dir_path, exist_ok=True)
 
    try:
        # Source data directories
        videos_dir = os.path.join(root_path, 'videos')
        cameras_dir = os.path.join(root_path, 'cameras')
        
        if not (os.path.exists(videos_dir) and os.path.exists(cameras_dir)):
            print(f"Source directories incomplete, please check {videos_dir} and {cameras_dir}")
            return

        # Traverse all mp4 files under videos directory
        mp4_files = glob.glob(os.path.join(videos_dir, "*.mp4"))
        
        for mp4_path in mp4_files:
            # Get filename without extension
            base_filename = os.path.splitext(os.path.basename(mp4_path))[0]
            
            # Get npy path by replacing extension with same base name
            npy_path = os.path.join(cameras_dir, f"{base_filename}.npy")
            
            if not os.path.exists(npy_path):
                print(f"Skip {base_filename}, missing corresponding npy file")
                continue
            
            print(f"Processing file: {base_filename}")
            
            # Get total frames (refer to mp4 video)
            total_frames = get_total_frames(mp4_path)
            print(f"Total frames: {total_frames}")
            
            # Calculate chunk ranges
            chunks = get_chunk_ranges(total_frames)
            if chunks is None:
                print(f"Skip, cannot calculate chunks")
                continue
            print(f"Total chunks: {len(chunks)}")
            
            # Process each chunk
            for chunk_idx, (start, end) in enumerate(chunks, 1):
                print(f"Processing chunk {chunk_idx}: frame {start}-{end}")
                
                # Generate output filename
                out_name = f"{base_filename}_chunk{chunk_idx}"
                
                mp4_output = os.path.join(output_dirs['videos'], f"{out_name}.mp4")
                npy_output = os.path.join(output_dirs['cameras'], f"{out_name}.npy")
                
                # Split files
                try:
                    split_mp4_video(mp4_path, mp4_output, start, end)
                    split_npy_file(npy_path, npy_output, start, end)
                    
                    image_output = os.path.join(output_dirs['images'], f"{out_name}.png")
                    if extract_first_frame(mp4_output, image_output):
                        print(f"Successfully saved first frame: {out_name}.png")
                    else:
                        print(f"Warning: failed to extract first frame of {out_name}")
                    
                    print(f"Successfully processed chunk {chunk_idx}")
                    
                except Exception as e:
                    print(f"Error processing chunk {chunk_idx}: {e}")
                    # Delete incomplete files if created
                    for f in [mp4_output, npy_output, image_output]:
                        if os.path.exists(f):
                            os.remove(f)
    
    finally:
        pass

def main():
    root_path = "/path/to/your/raw_dataset"
    save_path = "/path/to/your/training_dataset_stage1" 
    
    if not os.path.exists(root_path):
        print(f"Root path does not exist: {root_path}")
        return
    
    print("Start splitting video chunks...")
    process_vehicle_files(root_path, save_path)
    print("Processing finished!")

if __name__ == "__main__":
    main()