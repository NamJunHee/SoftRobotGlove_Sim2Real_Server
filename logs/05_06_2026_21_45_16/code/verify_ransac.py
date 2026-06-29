import cv2
import numpy as np
import os
import sys

# Add current dir to path
sys.path.append(os.getcwd())
try:
    from RANSAC import table_relative_normalization
except ImportError:
    # If not in the same dir, we'll manually define or find it
    pass

def test_normalization():
    # Use any depth_stereo frame from sim data
    depth_path = "/mnt/RobustIntentionData230511/intention_data_noisy_trials/5_trials/images/1000.png" # Just a placeholder
    # Wait, images/ folder has RGB in simulation? 
    # Let me check the structure again.
    
    # Actually, RANSAC_0-14_sim.py says:
    # depth_dir = os.path.join(source_dir, 'depth_stereo')
    depth_path = "/mnt/RobustIntentionData230511/intention_data_noisy_trials/5_trials/depth_stereo/1000.png"
    
    if not os.path.exists(depth_path):
        print(f"File {depth_path} not found")
        return

    depth = cv2.imread(depth_path, cv2.IMREAD_ANYDEPTH)
    if depth is None:
        print("Failed to load depth")
        return
    
    # Scale: sim depth is usually in mm? or scaled?
    # RANSAC logic expects meters.
    depth_m = depth.astype(np.float32) / 1000.0
    
    # Simulation intrinsic parameters
    fx = 605.8304443359375 
    fy = 605.884521484375 
    cx = 316.8913269042969
    cy = 236.4164276123047

    norm, mask, center, dist = table_relative_normalization(depth_m, fx, fy, cx, cy)
    
    print(f"Normalized range: [{norm.min():.4f}, {norm.max():.4f}]")
    print(f"Mask non-zero count: {np.count_nonzero(mask)}")
    
    # Visualize
    vis = (norm * 255).astype(np.uint8)
    cv2.imwrite("test_ransac_refinement.png", vis)
    print("Saved test_ransac_refinement.png")

if __name__ == "__main__":
    from RANSAC import table_relative_normalization
    test_normalization()
