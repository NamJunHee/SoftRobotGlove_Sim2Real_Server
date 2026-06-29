import os
import sys
import cv2
import numpy as np
import torch
from sklearn.linear_model import RANSACRegressor
from tqdm import tqdm
from torchvision import transforms

# Add modules to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from models import *
from data_process.data_process_utils import array_to_tensor

# =====================================================================
# 1. RANSAC Normalization
# =====================================================================
def table_relative_normalization(depth_map, fx, fy, cx, cy,
                                 max_depth=1.0,
                                 plane_threshold=0.01,
                                 above_plane_min=0.02,
                                 physical_range=0.15):
    valid_mask = (depth_map > 0) & (depth_map <= max_depth)
    ys, xs = np.where(valid_mask)
    depths = depth_map[valid_mask]

    if len(depths) < 100:
        return np.zeros_like(depth_map, dtype=np.float32), \
               np.zeros_like(depth_map, dtype=np.uint8), None, None

    # Deproject to 3D point cloud
    Z = depths
    X = (xs - cx) * Z / fx
    Y = (ys - cy) * Z / fy

    # RANSAC plane fit in 3D: aX + bY + cZ + d = 0
    XY = np.column_stack([X, Y])
    ransac = RANSACRegressor(residual_threshold=plane_threshold, random_state=42)
    ransac.fit(XY, Z)

    a_coef = ransac.estimator_.coef_[0]
    b_coef = ransac.estimator_.coef_[1]
    c_coef = ransac.estimator_.intercept_
    normal = np.array([a_coef, b_coef, -1.0])
    norm_len = np.linalg.norm(normal)

    signed_dist = (a_coef * X + b_coef * Y - Z + c_coef) / norm_len
    
    normal_dist_map = np.zeros_like(depth_map, dtype=np.float32)
    normal_dist_map[ys, xs] = signed_dist

    normal_dist_map = np.clip(normal_dist_map, -above_plane_min, physical_range)
    # Clip and normalize to [0, 1]
    normalized = (normal_dist_map + above_plane_min) / (physical_range + above_plane_min)
    normalized[depth_map <= 0] = 0

    return normalized, None, None, None

def load_recon_model(weight_path, device='cuda', tcn_blocks=[1,1,2,3,3], tcn_kernels=[3,3,3,3,3]):
    print(f"Loading Depth Reconstruction Model from {weight_path}")
    model = UNetTCN_Full_Depth_UNetTCN(tcn_blocks=tcn_blocks, tcn_kernel=tcn_kernels)
    ckpt = torch.load(weight_path, map_location=device)
    state = ckpt.get('state_dict', ckpt)
    
    cleaned = {}
    for k, v in state.items():
        if k.startswith('module.'):
            k = k[len('module.'):]
        cleaned[k] = v
        
    model.load_state_dict(cleaned, strict=False)
    model.to(device)
    model.eval()
    return model

def process_sequence(source_dir, model, device, intrinsics, img_size=(224, 224), lstm_len=16):
    img_dir = os.path.join(source_dir, 'images')
    # Detect depth directory
    if os.path.exists(os.path.join(source_dir, 'depth_stereo')):
        depth_dir = os.path.join(source_dir, 'depth_stereo')
    elif os.path.exists(os.path.join(source_dir, 'depth_png')):
        depth_dir = os.path.join(source_dir, 'depth_png')
    else:
        print(f"Skipping {source_dir}: No depth directory found")
        return

    ransac_dir = os.path.join(source_dir, "depth_ransac_only")
    os.makedirs(ransac_dir, exist_ok=True)
    
    # Get all frames
    valid_files = sorted([f for f in os.listdir(img_dir) if f.endswith('.png')], key=lambda x: int(x.split('.')[0]))
    if not valid_files:
        return

    num_frames = len(valid_files)
    print(f"Processing {source_dir}: {num_frames} frames")
    
    fx, fy, cx, cy = intrinsics
    scale_x, scale_y = img_size[1] / 640.0, img_size[0] / 480.0
    fx_s, fy_s, cx_s, cy_s = fx*scale_x, fy*scale_y, cx*scale_x, cy*scale_y
    
    to_tensor = transforms.ToTensor()

    # Pre-calculate frames to process
    # We want to process EVERY frame from 0 to num_frames - 1.
    
    # Cache for model inputs to avoid redundant loading? 
    # For simplicity and robustness, I'll follow the logical sliding window.
    
    for target_idx in tqdm(range(num_frames), desc=os.path.basename(source_dir), disable=False):
        # 1. Determine window
        if target_idx < 15:
            # First 15 frames: use window [0:16]
            window_start = 0
            window_end = 16
            output_idx_in_window = target_idx
        else:
            # Remaining frames: use sliding window ending at target_idx
            window_start = target_idx - 15
            window_end = target_idx + 1
            output_idx_in_window = 15
            
        # Ensure window_end doesn't exceed num_frames if sequence is very short
        # (Though usually we have > 16 frames)
        if window_end > num_frames:
            window_end = num_frames
            # Adjustment for very short sequences might be needed but usually trials are long enough.

        seq_rgb = []
        seq_depth = []
        
        for k in range(window_start, window_end):
            # Load RGB
            p_rgb = os.path.join(img_dir, f"{k}.png")
            rgb_img = cv2.imread(p_rgb)
            if rgb_img is None:
                rgb_img = np.zeros((img_size[0], img_size[1], 3), dtype=np.uint8)
            else:
                rgb_img = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2RGB)
                rgb_img = cv2.resize(rgb_img, (img_size[1], img_size[0]))
            seq_rgb.append(to_tensor(rgb_img))
            
            # Load Depth
            p_depth = os.path.join(depth_dir, f"{k}.png")
            depth_img = cv2.imread(p_depth, cv2.IMREAD_ANYDEPTH)
            if depth_img is None:
                depth_img = np.zeros((img_size[0], img_size[1]), dtype=np.uint16)
            else:
                depth_img = (depth_img / 1000.).astype(np.float32)
                depth_img = np.clip(depth_img, 0.0, 1.0)
                depth_img = cv2.resize(depth_img, (img_size[1], img_size[0]), interpolation=cv2.INTER_NEAREST)
            seq_depth.append(array_to_tensor(depth_img).unsqueeze(0))

        # Padding if sequence is shorter than 16 (for very short trials)
        while len(seq_rgb) < 16:
            seq_rgb.append(seq_rgb[-1])
            seq_depth.append(seq_depth[-1])
            
        rgb_in = torch.stack(seq_rgb).unsqueeze(0).to(device)
        depth_in = torch.stack(seq_depth).unsqueeze(0).to(device)
        
        with torch.no_grad():
            recon_depth = model(rgb_in, depth_in)[0]
            
        target_pred = recon_depth[0, output_idx_in_window, 0].cpu().numpy()
        normalized, _, _, _ = table_relative_normalization(target_pred, fx_s, fy_s, cx_s, cy_s)
        
        # Save RANSAC result
        val_uint16 = (normalized * 1000.0).astype(np.uint16)
        cv2.imwrite(os.path.join(ransac_dir, f"{target_idx}.png"), val_uint16)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="Limit number of directories to process for testing")
    args = parser.parse_args()

    BASE_DIR = "/mnt/RobustIntentionData230511/intention_data_noisy_trials"
    WEIGHT_PATH = "/home/junhee/Sim2Real_Intentions/logs/30_11_2025_17_58_07/weights/37.pt"
    INTRINSICS = (614.4547729492188, 614.424072265625, 320.8232421875, 238.2693634033203)
    
    target_dirs = [
        "1_trials", "2_trials", "3_trials", "4_trials", "6_trials", "7_trials", "8_trials_gloves", "9_trials_gloves", "10_trials_gloves",
        "11_trials_gloves", "13_trials_gloves",
        "2025-11-11_11-44-20", "2025-11-11_18-32-32", "2025-11-11_20-31-21",
        "2025-11-12_02-12-25", "2025-11-12_09-07-34", "2025-11-12_23-56-48",
        "2025-11-20_21-43-18_large4", "2025-11-21_15-08-46_large5",
        "2025-11-22_00-14-49_large6",
        "5_trials", "2025-11-12_16-11-09", "2025-11-13_12-32-44", "2025-11-19_20-58-53_large3"
    ]
    
    # Deduplicate (already done above but just in case)
    target_dirs = list(dict.fromkeys(target_dirs))
    
    if args.limit > 0:
        target_dirs = target_dirs[:args.limit]
        
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = load_recon_model(WEIGHT_PATH, device)
    
    for relative_dir in target_dirs:
        full_dir = os.path.join(BASE_DIR, relative_dir)
        if os.path.exists(full_dir):
            try:
                process_sequence(full_dir, model, device, INTRINSICS)
            except Exception as e:
                print(f"Error processing {full_dir}: {e}")
        else:
            print(f"Directory not found: {full_dir}")
