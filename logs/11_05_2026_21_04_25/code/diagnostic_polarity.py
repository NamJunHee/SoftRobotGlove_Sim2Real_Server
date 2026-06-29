import cv2
import numpy as np
import os

# Paths to check
sim_depth_path = "/mnt/RobustIntentionData230511/intention_data_noisy_trials/1_trials/depth_png/31.png"
real_depth_path = "/mnt/RobustIntentionData230511/real_intention_data/single_obj/jello/ego_view/HCL_unfilled/24_06_2024_12_01_58/depth_png/31.png"
new_ransac_path = "/mnt/RobustIntentionData230511/real_intention_data/single_obj/jello/ego_view/HCL_unfilled/24_06_2024_12_01_58/depth_recon_ransac_range_modify/31.png"

def analyze_depth(path, name):
    if not os.path.exists(path):
        print(f"[ERROR] {name} path not found: {path}")
        return
    img = cv2.imread(path, cv2.IMREAD_ANYDEPTH)
    if img is None:
        print(f"[ERROR] Failed to load {name}")
        return
    
    # Simple stats
    # Middle region is usually where objects/hands are
    H, W = img.shape
    roi = img[H//2-50:H//2+50, W//2-50:W//2+50]
    
    print(f"--- {name} ---")
    print(f"Path: {path}")
    print(f"Min: {np.min(img)}, Max: {np.max(img)}, Mean: {np.mean(img):.1f}")
    print(f"ROI Mean: {np.mean(roi):.1f}")
    
    # Save a heatmap for visual check
    vis = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    heatmap = cv2.applyColorMap(vis, cv2.COLORMAP_JET)
    out_name = f"diag_{name}.png"
    cv2.imwrite(out_name, heatmap)
    print(f"Saved visualization to {out_name}")

analyze_depth(sim_depth_path, "sim_raw")
analyze_depth(real_depth_path, "real_raw")
analyze_depth(new_ransac_path, "new_ransac")
