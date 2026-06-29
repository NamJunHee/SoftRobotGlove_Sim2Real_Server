import os
import sys
import argparse
import shutil
import cv2
import numpy as np
import torch
from sklearn.linear_model import RANSACRegressor
from tqdm import tqdm
from torch.utils.data import DataLoader

# Add modules to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from models import *
from data_process.data_process_recon import Depth_Recon_Hard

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
    import torch.nn as nn
    model = UNetTCN_Full_Depth_UNetTCN(tcn_blocks=tcn_blocks, tcn_kernel=tcn_kernels)
    ckpt = torch.load(weight_path, map_location=device)
    state = ckpt.get('state_dict', ckpt)
    
    cleaned = {}
    for k, v in state.items():
        if k.startswith('module.'):
            k = k[len('module.'):]
        cleaned[k] = v
        
    model.load_state_dict(cleaned, strict=False)
    
    if torch.cuda.device_count() > 1:
        print(f"Using {torch.cuda.device_count()} GPUs for Inference!")
        model = nn.DataParallel(model)
        
    model.to(device)
    model.eval()
    return model

def get_all_sequence_dirs(base_dir, exclude_dirs=None):
    if exclude_dirs is None:
        exclude_dirs = []
    
    seq_dirs = []
    for root, dirs, files in os.walk(base_dir):
        # 제외할 폴더가 경로에 포함되어 있으면 건너뜀
        skip = False
        for ex_dir in exclude_dirs:
            if ex_dir in root:
                skip = True
                break
        if skip:
            continue
            
        if 'images' in dirs and 'depth_png' in dirs:
            seq_dirs.append(root)
    return seq_dirs

def extract_and_convert_dataset_recon(source_dir, model, device, intrinsics, img_size=(224, 224), lstm_len=16, slow_len=128, slow_stride=8, batch_size=32):
    print("=" * 60)
    print(f"▶ 타겟 시퀀스: {source_dir}")
    print("=" * 60)
    
    img_dir = os.path.join(source_dir, 'images')
    if not os.path.exists(img_dir):
        print(f"Images folder not found in {source_dir}")
        return

    valid_files = [f for f in os.listdir(img_dir) if f.endswith('.png')]
    if len(valid_files) == 0:
        print(f"No PNG files in {img_dir}")
        return
        
    valid_files.sort(key=lambda x: int(x.split('.')[0]))
    
    x_dic = {}
    for f in valid_files:
        p = os.path.join(img_dir, f).replace('\\', '/')
        x_dic[p] = {'cls_label': 0, 'on_off_label': 0}

    print(f"Total frames found: {len(valid_files)}")
    dataset = Depth_Recon_Hard(x_dic, img_size=img_size, lstm_len=lstm_len, data_aug=False, static=False, drop_ellipses=False, train_test='test', cam_type='cam2', slow_len=slow_len, slow_stride=slow_stride)
    
    if len(dataset) <= 0:
        print(f"Skipping {source_dir} (Sequence too short for required length)")
        return
        
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=8, pin_memory=True, drop_last=False)
    
    ransac_dir = os.path.join(source_dir, "depth_recon_ransac")
    os.makedirs(ransac_dir, exist_ok=True)
    
    # RANSAC 결과 동영상 설정
    ransac_video_path = os.path.join(source_dir, "depth_recon_ransac.mp4")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    ransac_writer = cv2.VideoWriter(ransac_video_path, fourcc, 30.0, (img_size[1], img_size[0]))
    
    fx, fy, cx, cy = intrinsics
    # Dataloader outputs depth maps scaled to img_size. Therefore we must scale intrinsic parameters by target size over original camera sizes. 
    # RealSense parameters logic are scaled:
    scale_x = img_size[1] / 640.0
    scale_y = img_size[0] / 480.0
    fx_scaled = fx * scale_x
    fy_scaled = fy * scale_y
    cx_scaled = cx * scale_x
    cy_scaled = cy * scale_y
    
    print("\nStarting Depth Reconstruction and RANSAC pipeline (using Recon DataLoader) ...")
    
    for batch_idx, batch_data in enumerate(tqdm(dataloader, desc="Dataloader Inference")):
        rgb_input = batch_data['rgb_input'].to(device)
        depth_input = batch_data['depth_input'].to(device)
        # Note: We do not need depth_slow for this specific model forward
        cur_files = batch_data['cur_file']  # e.g., /.../images/15.png
        
        with torch.no_grad():
            recon_depth, pred_depth_flat, confidence_depth, confidence_initial, cls_logits = model(rgb_input, depth_input)
            
        # Extract the last frame of the recon_depth
        # recon_depth is shape [B, T, 1, H, W]
        for b in range(recon_depth.shape[0]):
            cur_file = list(cur_files)[b] # Ensure it's correctly indexed
            filename = os.path.basename(cur_file)
            
            last_pred_frame = recon_depth[b, -1, 0].cpu().numpy()  # [H, W] float
            
            # Application of RANSAC
            normalized, _, _, _ = table_relative_normalization(last_pred_frame, fx_scaled, fy_scaled, cx_scaled, cy_scaled)
            
            # Save RANSAC output mapped to uint16
            normalized_uint16 = (normalized * 1000.0).astype(np.uint16)
            dst_ransac_file = os.path.join(ransac_dir, filename)
            cv2.imwrite(dst_ransac_file, normalized_uint16)

            # 시각화 프레임 기록 (0~1을 0~255로 매핑하여 컬러화)
            vis_frame = (normalized * 255).astype(np.uint8)
            color_vis = cv2.applyColorMap(vis_frame, cv2.COLORMAP_JET)
            color_vis[last_pred_frame == 0] = [0, 0, 0] # 허공은 검은색
            ransac_writer.write(color_vis)

    if ransac_writer:
        ransac_writer.release()
    print(f"✔️ Depth Reconstruction and RANSAC completed for {source_dir}. Saved in {ransac_dir}.")

# ==========================================
# 실행 부분
# ==========================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Depth Recon and RANSAC sequentially")
    parser.add_argument('--base_dir', type=str, default='/mnt/RobustIntentionData230511/real_intention_data/0219_train_data', help="Base directory containing multiple sequences")
    parser.add_argument('--exclude', type=str, nargs='*', default=['2025-11-11_11-44-20',
                                                                    '7_trials',
                                                                    '2025-11-19_20-58-53_large3',
                                                                    '8_trials_gloves',
                                                                    '2025-11-12_09-07-34',
                                                                    ], 
                                                                    help="Subdirectories to exclude")
    parser.add_argument('--weight_path', type=str, default='/home/junhee/Sim2Real_Intentions/logs/30_11_2025_17_58_07/weights/37.pt', help='Recon model weight path')
    parser.add_argument('--tcn_blocks', type=int, nargs='+', default=[1,1,2,3,3], help='TCN blocks for model')
    parser.add_argument('--tcn_kernels', type=int, nargs='+', default=[3,3,3,3,3], help='TCN kernels for model')
    parser.add_argument('--lstm_len', type=int, default=16, help='Length of fast branch')
    parser.add_argument('--slow_len', type=int, default=0, help='Length of slow branch sampling. Set 0 to avoid skipping first 120 frames in missing data scenarios')
    parser.add_argument('--slow_stride', type=int, default=8, help='Stride for slow branch')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size for Inference')
    
    args = parser.parse_args()
    
    BASE_DIR = args.base_dir
    WEIGHT_PATH = args.weight_path
    EXCLUDE_DIRS = args.exclude
    
    TARGET_SEQUENCES = [
        # "1_trials",
        "2_trials",
        "3_trials",
        "4_trials",
        "6_trials",
        "7_trials",
        "11_trials_gloves",
        "13_trials_gloves",
        "2025-11-11_11-44-20",
        "2025-11-11_18-32-32",
        "2025-11-11_20-31-21",
        "2025-11-12_02-12-25",
        "2025-11-12_09-07-34",
        "2025-11-12_23-56-48",
        "2025-11-20_21-43-18_large4",
        "2025-11-21_15-08-46_large5",
        "2025-11-22_00-14-49_large6",
    ]

    # 🚨 중요: RealSense D435의 카메라 내부 파라미터 (Intrinsics)
    # 현재는 640x480 해상도의 표준적인 근사값을 넣어두었습니다. 
    CAMERA_INTRINSICS = (614.4547729492188, 614.424072265625, 320.8232421875, 238.2693634033203) # (fx, fy, cx, cy) (cam2)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # 1. Load Model
    model = load_recon_model(WEIGHT_PATH, device, tcn_blocks=args.tcn_blocks, tcn_kernels=args.tcn_kernels)
    
    # 2. Get all sequence directories
    seq_dirs = []
    for seq_name in TARGET_SEQUENCES:
        full_path = os.path.join(BASE_DIR, seq_name)
        if not os.path.exists(full_path):
            print(f"Warning: {full_path} not found")
            continue
        found = get_all_sequence_dirs(full_path, exclude_dirs=EXCLUDE_DIRS)
        seq_dirs.extend(found)

    print(f"Found {len(seq_dirs)} sequence directories in {BASE_DIR}")
    
    # 3. Process each sequence directory
    for seq_dir in seq_dirs:
        extract_and_convert_dataset_recon(
            source_dir=seq_dir, 
            model=model, 
            device=device, 
            intrinsics=CAMERA_INTRINSICS,
            img_size=(224, 224),
            lstm_len=args.lstm_len,
            slow_len=args.slow_len,
            slow_stride=args.slow_stride,
            batch_size=args.batch_size
        )