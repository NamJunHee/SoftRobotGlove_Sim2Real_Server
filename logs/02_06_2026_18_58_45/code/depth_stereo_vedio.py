import os
import cv2
import numpy as np
from tqdm import tqdm

def create_depth_video(source_dir, output_name="depth_png_video.mp4"):
    depth_dir = os.path.join(source_dir, 'depth_png')
    if not os.path.exists(depth_dir):
        # print(f"Skipping {source_dir}: No depth_stereo folder found.")
        return

    files = sorted([f for f in os.listdir(depth_dir) if f.endswith('.png')], key=lambda x: int(x.split('.')[0]))
    if not files:
        print(f"No PNG files in {depth_dir}")
        return

    # Slice to take every 4th frame
    sampled_files = files[::4]
    if not sampled_files:
        print(f"No samples for {depth_dir}")
        return

    # Read first image to get dimensions
    first_img = cv2.imread(os.path.join(depth_dir, sampled_files[0]), cv2.IMREAD_ANYDEPTH)
    if first_img is None:
        print(f"Failed to read {sampled_files[0]} in {depth_dir}")
        return
    h, w = first_img.shape
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out_path = os.path.join(source_dir, output_name)
    writer = cv2.VideoWriter(out_path, fourcc, 30.0, (w, h))

    print(f"Processing video for: {os.path.basename(source_dir)} (1/4th sampling)")
    for f in tqdm(sampled_files, desc="Frames", leave=False):
        img = cv2.imread(os.path.join(depth_dir, f), cv2.IMREAD_ANYDEPTH)
        if img is None:
            continue
            
        # Normalize for visualization: 
        # Simulation depth is typically in mm. 1.0m = 1000mm.
        # Scale 0-1000 to 0-255 for visualization.
        vis = np.clip(img.astype(np.float32) / 1000.0 * 255.0, 0, 255).astype(np.uint8)
        
        # Apply JET colormap for better intuition
        color_vis = cv2.applyColorMap(vis, cv2.COLORMAP_JET)
        
        # Set invalid pixels (0) to black
        color_vis[img == 0] = [0, 0, 0]
        
        writer.write(color_vis)

    writer.release()
    print(f"Successfully saved video to: {out_path}")

if __name__ == "__main__":
    BASE_DIR = "/mnt/RobustIntentionData230511/intention_data_noisy_trials"
    
    target_dirs = [
        "1_trials", 
        # "2_trials", "3_trials", "4_trials", "6_trials", "7_trials", "8_trials_gloves", "9_trials_gloves", "10_trials_gloves",
        # "11_trials_gloves", "13_trials_gloves",
        # "2025-11-11_11-44-20", "2025-11-11_18-32-32", "2025-11-11_20-31-21",
        # "2025-11-12_02-12-25", "2025-11-12_09-07-34", "2025-11-12_23-56-48",
        # "2025-11-20_21-43-18_large4", "2025-11-21_15-08-46_large5",
        # "2025-11-22_00-14-49_large6",
        # "5_trials", "10_trials_gloves", "2025-11-12_16-11-09", "2025-11-13_12-32-44", "2025-11-19_20-58-53_large3", "2025-11-20_21-43-18_large4"
    ]
    
    # Deduplicate
    unique_dirs = list(dict.fromkeys(target_dirs))
    
    for relative_dir in unique_dirs:
        full_path = os.path.join(BASE_DIR, relative_dir)
        if os.path.exists(full_path):
            create_depth_video(full_path)
