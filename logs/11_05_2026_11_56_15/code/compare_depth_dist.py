import cv2
import glob
import numpy as np
import os

def check_dist(folder):
    files = glob.glob(os.path.join(folder, "*.png"))
    if not files:
        print(f"No PNGs in {folder}")
        return
    # Check middle 100 frames to ensure objects are visible
    files = sorted(files)
    idx = len(files)//2
    files = files[idx:idx+100] 
    
    vals = []
    for f in files:
        img = cv2.imread(f, cv2.IMREAD_ANYDEPTH)
        if img is not None:
            # 0 is usually invalid or removed table
            valid = img[img > 0]
            if len(valid) > 0:
                vals.append(valid)
    if not vals:
        print(f"No valid depth in {folder}")
        return
    vals = np.concatenate(vals)
    vals_m = vals / 1000.0 # Convert to meters as used in logic
    print(f"Folder: {folder.split('/')[-1]}")
    print(f"Min: {np.min(vals_m):.4f}m, Max: {np.max(vals_m):.4f}m")
    print(f"Mean: {np.mean(vals_m):.4f}m, Std: {np.std(vals_m):.4f}m")
    pcts = np.percentile(vals_m, [1, 5, 25, 50, 75, 95, 99])
    print(f"Percentiles (1, 5, 25, 50, 75, 95, 99):")
    print(f"  [{', '.join([f'{p:.4f}' for p in pcts])}]")
    print("-" * 50)

base = "/mnt/RobustIntentionData230511/intention_data_noisy_trials/1_trials"
print(f"Sequence: {base}")
check_dist(os.path.join(base, "depth_stereo_recon_ransac"))
check_dist(os.path.join(base, "depth_stereo_recon_ransac_range_modify"))
