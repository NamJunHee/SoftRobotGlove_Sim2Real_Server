import os
import sys
import cv2
import numpy as np
import torch
from tqdm import tqdm
from sklearn.linear_model import RANSACRegressor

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
    points = np.column_stack([X, Y, Z])  

    # RANSAC plane fit in 3D: aX + bY + cZ + d = 0
    XY = np.column_stack([X, Y])
    ransac = RANSACRegressor(residual_threshold=plane_threshold, random_state=0)
    ransac.fit(XY, Z)

    a_coef = ransac.estimator_.coef_[0]
    b_coef = ransac.estimator_.coef_[1]
    c_coef = ransac.estimator_.intercept_
    normal = np.array([a_coef, b_coef, -1.0])
    norm_len = np.linalg.norm(normal)

    signed_dist = (a_coef * X + b_coef * Y - Z + c_coef) / norm_len
    above = signed_dist > above_plane_min
    above_mask = np.zeros_like(depth_map, dtype=np.uint8)
    above_mask[ys[above], xs[above]] = 255

    hand_center = None
    hand_normal_dist = None
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        above_mask, connectivity=8
    )
    normal_dist_map = np.zeros_like(depth_map, dtype=np.float32)
    normal_dist_map[ys, xs] = signed_dist

    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        valid = areas > 500
        if valid.any():
            largest = np.argmax(areas * valid) + 1
            hand_center = tuple(int(v) for v in centroids[largest])
            hand_mask = (labels == largest)
            hand_vals = normal_dist_map[hand_mask]
            hand_vals = hand_vals[hand_vals != 0]
            if len(hand_vals) > 0:
                hand_normal_dist = float(np.mean(hand_vals))

    normal_dist_map = np.clip(normal_dist_map, -above_plane_min, physical_range)
    # Clip and normalize to [0, 1]
    normalized = (normal_dist_map + above_plane_min) / (physical_range + above_plane_min)
    normalized[depth_map <= 0] = 0

    return normalized, above_mask, hand_center, hand_normal_dist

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

def generate_0_to_14_frames_sim(source_dir, model, device, intrinsics, img_size=(224, 224), lstm_len=16):
    depth_dir = os.path.join(source_dir, 'depth_stereo') # Sim data uses depth_stereo
    rgb_dir = os.path.join(source_dir, 'images')
    ransac_dir = os.path.join(source_dir, "depth_recon_ransac")
    
    if not os.path.exists(depth_dir) or not os.path.exists(rgb_dir):
        print(f"Skipping {source_dir}: Missing depth_stereo or images dir")
        return
        
    if not os.path.exists(ransac_dir):
        os.makedirs(ransac_dir, exist_ok=True)
        
    print(f"\nGenerating 0-14 padding frames for Sim directory: {source_dir}")
    
    fx, fy, cx, cy = intrinsics
    scale_x = img_size[1] / 640.0
    scale_y = img_size[0] / 480.0
    fx_scaled = fx * scale_x
    fy_scaled = fy * scale_y
    cx_scaled = cx * scale_x
    cy_scaled = cy * scale_y
    
    import torchvision.transforms as transforms
    
    seq_depth = []
    seq_rgb = []
    
    # Load 0 to 15 (16 frames) exactly as they are without zero padding, 
    # to form a full sequence for the model.
    for i in range(lstm_len):
        # 1. Depth load
        depth_path = os.path.join(depth_dir, f"{i}.png")
        depth_img = cv2.imread(depth_path, cv2.IMREAD_ANYDEPTH)
        if depth_img is None:
            depth_img = np.zeros((480, 640), dtype=np.uint16)
        elif depth_img.ndim == 3:
            depth_img = depth_img[:, :, 0]
            
        depth_img = (depth_img / 1000.).astype(np.float32)
        depth_img = np.clip(depth_img, 0.0, 1.0)
        
        if depth_img.shape != (img_size[0], img_size[1]):
            depth_img = cv2.resize(depth_img, (img_size[1], img_size[0]), interpolation=cv2.INTER_NEAREST)
            
        depth_tensor = array_to_tensor(depth_img)
        seq_depth.append(depth_tensor.unsqueeze(0))
        
        # 2. RGB load
        rgb_path = os.path.join(rgb_dir, f"{i}.png")
        rgb_img = cv2.imread(rgb_path)
        if rgb_img is None:
            rgb_tensor = torch.zeros(3, img_size[0], img_size[1], dtype=torch.float32)
        else:
            rgb_img = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2RGB)
            if rgb_img.shape[:2] != (img_size[0], img_size[1]):
                rgb_img = cv2.resize(rgb_img, (img_size[1], img_size[0]), interpolation=cv2.INTER_NEAREST)
            rgb_tensor = transforms.ToTensor()(rgb_img)
        seq_rgb.append(rgb_tensor)
        
    # Model input
    depth_input = torch.stack(seq_depth).unsqueeze(0).to(device)
    rgb_input = torch.stack(seq_rgb).unsqueeze(0).to(device)
    
    with torch.no_grad():
        recon_depth, _, _, _, _ = model(rgb_input, depth_input)
        
    for target_idx in tqdm(range(15), desc="0-14 RANSAC Output", leave=True):
        # We output from the target index specifically (0 to 14) 
        pred_frame = recon_depth[0, target_idx, 0].cpu().numpy()
        normalized, _, _, _ = table_relative_normalization(pred_frame, fx_scaled, fy_scaled, cx_scaled, cy_scaled)
        
        normalized_uint16 = (normalized * 65535.0).astype(np.uint16)
        cv2.imwrite(os.path.join(ransac_dir, f"{target_idx}.png"), normalized_uint16)

if __name__ == "__main__":
    BASE_DIR = "/mnt/RobustIntentionData230511/intention_data_noisy_trials"
    WEIGHT_PATH = "/home/junhee/Sim2Real_Intentions/logs/30_11_2025_17_58_07/weights/37.pt"
    
    target_dirs = [
        "1_trials", "2_trials", "3_trials", "4_trials", "6_trials", "7_trials", "8_trials_gloves", "9_trials_gloves", "10_trials_gloves",
        "11_trials_gloves", "13_trials_gloves",
        "2025-11-11_11-44-20", "2025-11-11_18-32-32", "2025-11-11_20-31-21",
        "2025-11-12_02-12-25", "2025-11-12_09-07-34", "2025-11-12_23-56-48",
        "2025-11-20_21-43-18_large4", "2025-11-21_15-08-46_large5",
        "2025-11-22_00-14-49_large6",
        "5_trials", "10_trials_gloves", "2025-11-12_16-11-09", "2025-11-13_12-32-44", "2025-11-19_20-58-53_large3", "2025-11-20_21-43-18_large4"
    ]

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    CAMERA_INTRINSICS = (614.4547729492188, 614.424072265625, 320.8232421875, 238.2693634033203)

    model = load_recon_model(WEIGHT_PATH, device, tcn_blocks=[1,1,2,3,3], tcn_kernels=[3,3,3,3,3])
    
    for relative_dir in target_dirs:
        full_dir = os.path.join(BASE_DIR, relative_dir)
        if os.path.exists(full_dir):
            try:
                generate_0_to_14_frames_sim(
                    source_dir=full_dir, 
                    model=model, 
                    device=device,
                    intrinsics=CAMERA_INTRINSICS,
                    img_size=(224, 224),
                    lstm_len=16
                )
            except Exception as e:
                print(f"Failed on {full_dir}: {e}")
        else:
            print(f"Directory not found: {full_dir}")
