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
# 1. 선배님의 3D 공간 RANSAC 정규화 함수 (수정 없이 그대로 사용)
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

def get_all_sequence_dirs(base_dir):
    seq_dirs = []
    for root, dirs, files in os.walk(base_dir):
        if 'images' in dirs and 'depth_png' in dirs:
            seq_dirs.append(root)
    return seq_dirs

def generate_0_to_14_frames(source_dir, model, device, intrinsics, img_size=(224, 224), lstm_len=16):
    depth_dir = os.path.join(source_dir, 'depth_png')
    rgb_dir = os.path.join(source_dir, 'images')
    ransac_dir = os.path.join(source_dir, "depth_recon_ransac")
    
    if not os.path.exists(depth_dir):
        return
        
    if not os.path.exists(ransac_dir):
        os.makedirs(ransac_dir, exist_ok=True)
        
    print(f"\nGenerating 0-14 padding frames for {source_dir}")
    
    fx, fy, cx, cy = intrinsics
    scale_x = img_size[1] / 640.0
    scale_y = img_size[0] / 480.0
    fx_scaled = fx * scale_x
    fy_scaled = fy * scale_y
    cx_scaled = cx * scale_x
    cy_scaled = cy * scale_y
    
    seq_depth = []
    seq_rgb = []
    
    import torchvision.transforms as transforms
    
    # 0번부터 15번까지 총 16장의 실제 프레임을 한 번에 로드합니다 (Zero padding 제거)
    for i in range(lstm_len):
        # 1. Depth 로드
        depth_path = os.path.join(depth_dir, f"{i}.png")
        depth_img = cv2.imread(depth_path, cv2.IMREAD_ANYDEPTH)
        if depth_img is None:
            depth_img = np.zeros((480, 640), dtype=np.uint16)
            
        depth_img = (depth_img / 1000.).astype(np.float32)
        depth_img = np.clip(depth_img, 0.0, 1.0)
        
        if depth_img.shape != (img_size[0], img_size[1]):
            depth_img = cv2.resize(depth_img, (img_size[1], img_size[0]), interpolation=cv2.INTER_NEAREST)
            
        depth_tensor = array_to_tensor(depth_img)
        seq_depth.append(depth_tensor.unsqueeze(0))
        
        # 2. RGB 로드 (모델에 함께 넣어주기 위함)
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
            
    # [1, 16, 1, 224, 224] 와 [1, 16, 3, 224, 224] 형태로 변환
    depth_input = torch.stack(seq_depth).unsqueeze(0).to(device)
    rgb_input = torch.stack(seq_rgb).unsqueeze(0).to(device)
    
    with torch.no_grad():
        # 모델은 16장의 입력에 대해 16장의 결과를 한 번에 출력 (T=0 ~ 15)
        recon_depth, _, _, _, _ = model(rgb_input, depth_input)
        
    for target_idx in tqdm(range(15), desc="0-14 RANSAC Output", leave=True):
        # 이미 0~15번까지 시퀀스가 들어갔으므로, 모델 출력도 0~15번입니다.
        # 해당하는 시간축(target_idx)의 프레임 포지션 그대로 뽑아서 사용
        pred_frame = recon_depth[0, target_idx, 0].cpu().numpy()
        normalized, _, _, _ = table_relative_normalization(pred_frame, fx_scaled, fy_scaled, cx_scaled, cy_scaled)
        
        normalized_uint16 = (normalized * 65535.0).astype(np.uint16)
        cv2.imwrite(os.path.join(ransac_dir, f"{target_idx}.png"), normalized_uint16)

if __name__ == "__main__":
    # =========================================================================
    # 하드코딩 설정값
    # =========================================================================
    # BASE_DIR = "/mnt/RobustIntentionData230511/real_intention_data/intention_data_noisy_trials/1_trials"
    # BASE_DIR = "/mnt/RobustIntentionData230511/real_intention_data/0219_train_data/2026_02_19_12_23_21"
    BASE_DIR = "/mnt/RobustIntentionData230511/real_intention_data/0219_train_data/2026_02_19_16_45_18"
    
    WEIGHT_PATH = "/home/junhee/Sim2Real_Intentions/logs/30_11_2025_17_58_07/weights/37.pt"
    # =========================================================================

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    CAMERA_INTRINSICS = (614.4547729492188, 614.424072265625, 320.8232421875, 238.2693634033203)

    model = load_recon_model(WEIGHT_PATH, device, tcn_blocks=[1,1,2,3,3], tcn_kernels=[3,3,3,3,3])
    
    seq_dirs = get_all_sequence_dirs(BASE_DIR)
    print(f"Found {len(seq_dirs)} sequence directories in {BASE_DIR}")
    
    for seq_dir in seq_dirs:
        generate_0_to_14_frames(
            source_dir=seq_dir, 
            model=model, 
            device=device,
            intrinsics=CAMERA_INTRINSICS,
            img_size=(224, 224),
            lstm_len=16
        )
