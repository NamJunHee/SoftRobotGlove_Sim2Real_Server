"""
Offline test for 6 models simultaneously in a 2x3 grid using recorded data:
1. Q1: VideoNet + Recon + RANSAC
2. Q2: DIR-NET + Recon + RANSAC
3. Q3: SlowFast + Recon + RANSAC
4. Q4: VideoNet + Recon (No RANSAC)
5. Q5: DIR-NET + Recon (No RANSAC)
6. Q6: SlowFast + Recon (No RANSAC)

Usage:
    python offline_test_all_4models.py --dataset_path ./data_out_slowfast/YYYY_MM_DD_HH_MM_SS
"""
import torch
import torch.nn as nn
import cv2
import numpy as np
import argparse
import torchvision.transforms as transforms
from collections import deque
from datetime import datetime
import time
import os
from sklearn.linear_model import RANSACRegressor

# Models
from models.dirnet_with_slow import UNetTCN_SlowFast_Cls
from models.unet_tcn import UNetTCN_Full_Depth, UNetTCN_Last_Depth_Cls_V3_Only
from models.videonet import VIDEONet

# ─── Settings ────────────────────────────────────────────────────────────────
RANSAC_SAMPLES = 500  # Number of points for RANSAC speed optimization
# DATASET_PATH = '/home/nmail-njh/Sim2Real_Intentions/live_test_code/data_out_slowfast/2026_05_16_18_43_09'  # 분석할 데이터 폴더 경로를 여기에 직접 입력하세요
DATASET_PATH = '/home/nmail-njh/Sim2Real_Intentions/live_test_code/save_video/data_out_slowfast/2026_05_16_20_20_03'

# DATASET_PATH = '/home/nmail-njh/Sim2Real_Intentions/00_Seoul_Data/0219_train_data/2026_02_19_12_23_21'
# DATASET_PATH = '/home/nmail-njh/Sim2Real_Intentions/00_Seoul_Data/0219_train_data/2026_02_19_16_45_18'

# ─── RANSAC table-relative normalization ──────────────────────────────────────
RANSAC_ABOVE_PLANE_MIN = 0.02
MIN_AREA               = 200

def table_relative_normalization(depth_map, fx, fy, cx, cy,
                                  max_depth=1.0,
                                  plane_threshold=0.01,
                                  above_plane_min=RANSAC_ABOVE_PLANE_MIN,
                                  physical_range=0.45,
                                  min_area=MIN_AREA):
    valid_mask = (depth_map > 0) & (depth_map <= max_depth)
    ys, xs = np.where(valid_mask)
    Z = depth_map[valid_mask]
    if len(Z) < 100:
        return np.zeros_like(depth_map), np.zeros_like(depth_map, dtype=np.uint8)

    X = (xs - cx) * Z / fx
    Y = (ys - cy) * Z / fy
    XY = np.column_stack([X, Y])
    ransac = RANSACRegressor(residual_threshold=plane_threshold, random_state=0)
    
    if len(Z) > RANSAC_SAMPLES:
        sample_idx = np.random.choice(len(Z), RANSAC_SAMPLES, replace=False)
        ransac.fit(XY[sample_idx], Z[sample_idx])
    else:
        ransac.fit(XY, Z)

    a, b = ransac.estimator_.coef_
    c = ransac.estimator_.intercept_
    norm_len = np.linalg.norm([a, b, -1.0])
    signed_dist = (a * X + b * Y - Z + c) / norm_len

    above = signed_dist > above_plane_min
    raw_mask = np.zeros_like(depth_map, dtype=np.uint8)
    raw_mask[ys[above], xs[above]] = 255

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(raw_mask, connectivity=8)
    clean_mask = np.zeros_like(depth_map, dtype=np.bool_)
    if num_labels > 1:
        valid_labels = np.where(stats[1:, cv2.CC_STAT_AREA] > min_area)[0] + 1
        for label in valid_labels:
            clean_mask[labels == label] = True

    normal_dist_map = np.zeros_like(depth_map, dtype=np.float32)
    normal_dist_map[ys, xs] = signed_dist
    corrected = np.zeros_like(depth_map, dtype=np.float32)
    corrected[clean_mask] = normal_dist_map[clean_mask]
    
    clipped = np.clip(corrected, above_plane_min, physical_range)
    normalized = (clipped - above_plane_min) / (physical_range - above_plane_min)
    normalized[~clean_mask] = 0.0
    return normalized, (clean_mask * 255).astype(np.uint8)

# ─── Constants ───────────────────────────────────────────────────────────────
LABEL_NAMES  = ['None', 'Grasp', 'Release']
LABEL_COLORS = [(200, 200, 200), (0, 255, 0), (0, 0, 255)]
IMG_SIZE     = (224, 224)
VIS_SIZE     = (480, 480)

def load_model(cls, path, device, **kwargs):
    print(f"Loading weights: {path}")
    model = cls(**kwargs)
    ckpt = torch.load(path, map_location=device)
    state = ckpt.get('state_dict', ckpt)
    state = {k.replace('module.', ''): v for k, v in state.items()}
    model.load_state_dict(state, strict=False)
    return model.to(device).half().eval()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_path', type=str, default=DATASET_PATH, help='Path to recorded data folder')
    parser.add_argument('--gpu', type=str, default='0')
    parser.add_argument('--physical_range', type=float, default=0.45)
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    device = torch.device('cuda')

    # Paths
    base_path = '/home/nmail-njh/Sim2Real_Intentions/live_test_code'
    w_recon = os.path.join(base_path, 'weights/depth_recon.pt')
    w_dirnet_ransac = os.path.join(base_path, 'weights/dirnet_ransac.pt')
    w_dirnet_recon  = os.path.join(base_path, 'weights/dirnet_recon.pt')
    w_sf_ransac     = os.path.join(base_path, 'weights/slowfast_ransac.pt')
    w_sf_recon      = os.path.join(base_path, 'weights/slowfast_recon.pt')
    w_vn_ransac     = os.path.join(base_path, 'weights/videonet_ransac.pt')
    w_vn_recon      = os.path.join(base_path, 'weights/videonet_recon.pt')

    # Load Models
    recon_m = load_model(UNetTCN_Full_Depth, w_recon, device, tcn_blocks=[1,1,2,3,3], tcn_kernel=[3,3,3,3,3])
    dn_ransac_m = load_model(UNetTCN_Last_Depth_Cls_V3_Only, w_dirnet_ransac, device, tcn_blocks=[1,1,2,3,3], tcn_kernel=[3,3,3])
    dn_recon_m  = load_model(UNetTCN_Last_Depth_Cls_V3_Only, w_dirnet_recon,  device, tcn_blocks=[1,1,2,3,3], tcn_kernel=[3,3,3])
    sf_ransac_m = load_model(UNetTCN_SlowFast_Cls, w_sf_ransac, device, tcn_blocks=[1,1,2,3,3], tcn_kernel=[3,3,3], slow_seq_len=8)
    sf_recon_m  = load_model(UNetTCN_SlowFast_Cls, w_sf_recon,  device, tcn_blocks=[1,1,2,3,3], tcn_kernel=[3,3,3], slow_seq_len=8)
    vn_ransac_m = load_model(VIDEONet, w_vn_ransac, device, in_channel_num=1)
    vn_recon_m  = load_model(VIDEONet, w_vn_recon,  device, in_channel_num=1)

    # Input sources
    rgb_path = os.path.join(args.dataset_path, 't_cam2_rgb.mp4')
    depth_dir = os.path.join(args.dataset_path, 't_cam2_depth')
    if not os.path.exists(rgb_path):
        print(f"Error: {rgb_path} not found.")
        return
    
    cap = cv2.VideoCapture(rgb_path)
    # Realsense default scale is usually 0.001 unless changed
    d_scale = 0.001 
    # Scaled intrinsics (224x224) from D435i default
    fx, fy, cx, cy = 211.2, 281.4, 115.1, 115.0

    # Output Setup
    run_ts = datetime.now().strftime('%Y_%m_%d_%H_%M_%S')
    session_name = os.path.basename(args.dataset_path.rstrip('/'))
    data_out_root = '/home/nmail-njh/Sim2Real_Intentions/live_test_code/save_video/data_out_offline_test'
    data_out_dir = os.path.join(data_out_root, f'{session_name}_{run_ts}')
    os.makedirs(data_out_dir, exist_ok=True)
    video_out_path = os.path.join(data_out_dir, f'compare_6models_{run_ts}.mp4')
    writer = None

    # Buffers
    rgb_ring = deque(maxlen=16); depth_ring = deque(maxlen=16)
    ring_ransac = deque(maxlen=64); ring_recon = deque(maxlen=64)
    
    frame_idx = 0
    print("Processing frames...")

    try:
        while True:
            ret, rgb_bgr = cap.read()
            if not ret: break

            # Load depth frame
            depth_file = os.path.join(depth_dir, f'{frame_idx}.png')
            if os.path.exists(depth_file):
                depth_raw = cv2.imread(depth_file, cv2.IMREAD_UNCHANGED)
            else:
                # If depth file is missing, skip or use zeros
                depth_raw = np.zeros(rgb_bgr.shape[:2], dtype=np.uint16)

            # Preprocess
            rgb_resized = cv2.resize(cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB), (224, 224))
            rgb_t = transforms.ToTensor()(rgb_resized)
            depth_m = np.clip(cv2.resize(depth_raw.astype(np.float32)*d_scale, (224, 224), interpolation=cv2.INTER_NEAREST), 0, 1)
            depth_t = torch.from_numpy(depth_m).unsqueeze(0)

            rgb_ring.append(rgb_t); depth_ring.append(depth_t)
            
            if len(rgb_ring) >= 16:
                # Recon (Shared)
                rgb_in = torch.stack(list(rgb_ring)).unsqueeze(0).to(device).half()
                depth_in = torch.stack(list(depth_ring)).unsqueeze(0).to(device).half()
                with torch.no_grad():
                    recon_out = recon_m(rgb_in, depth_in)
                    recon_depth_full = (recon_out[0] if isinstance(recon_out, (list, tuple)) else recon_out)
                    recon_depth = recon_depth_full[0, -1, 0].cpu().numpy()
                recon_depth = np.clip(recon_depth, 0, 1)

                # Branches
                norm_ransac, _ = table_relative_normalization(recon_depth, fx, fy, cx, cy, physical_range=args.physical_range)
                ring_ransac.append(torch.from_numpy(norm_ransac).unsqueeze(0))
                ring_recon.append(torch.from_numpy(recon_depth).unsqueeze(0))

                if len(ring_ransac) >= 64:
                    # Inference
                    with torch.no_grad():
                        d_ransac_16 = torch.stack(list(ring_ransac)[-16:]).unsqueeze(0).to(device).half()
                        d_ransac_slow = torch.stack([list(ring_ransac)[i*8] for i in range(8)]).unsqueeze(0).to(device).half()
                        pred_dn_ransac = dn_ransac_m(d_ransac_16).argmax(1).item()
                        pred_sf_ransac = sf_ransac_m(d_ransac_16, d_ransac_slow).argmax(1).item()
                        pred_vn_ransac = vn_ransac_m(d_ransac_16).argmax(1).item()
                        
                        d_recon_16 = torch.stack(list(ring_recon)[-16:]).unsqueeze(0).to(device).half()
                        d_recon_slow = torch.stack([list(ring_recon)[i*8] for i in range(8)]).unsqueeze(0).to(device).half()
                        pred_dn_recon = dn_recon_m(d_recon_16).argmax(1).item()
                        pred_sf_recon = sf_recon_m(d_recon_16, d_recon_slow).argmax(1).item()
                        pred_vn_recon = vn_recon_m(d_recon_16).argmax(1).item()

                    # Visualization
                    def get_vis(label_idx, title):
                        img = cv2.resize(rgb_bgr, (480, 480))
                        color = LABEL_COLORS[label_idx]
                        cv2.putText(img, title, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
                        cv2.putText(img, f"PRED: {LABEL_NAMES[label_idx]}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)
                        return img

                    v1 = get_vis(pred_dn_ransac, "DIR-NET + RANSAC")
                    v2 = get_vis(pred_sf_ransac, "SlowFast + RANSAC")
                    v5 = get_vis(pred_vn_ransac, "VideoNet + RANSAC")
                    v3 = get_vis(pred_dn_recon,  "DIR-NET (Recon Only)")
                    v4 = get_vis(pred_sf_recon,  "SlowFast (Recon Only)")
                    v6 = get_vis(pred_vn_recon,  "VideoNet (Recon Only)")

                    combined = np.vstack([np.hstack([v5, v1, v2]), np.hstack([v6, v3, v4])])
                    cv2.imshow("Offline Comparison", combined)
                    
                    if writer is None:
                        h, w = combined.shape[:2]
                        writer = cv2.VideoWriter(video_out_path, cv2.VideoWriter_fourcc(*'mp4v'), 18, (w, h))
                    writer.write(combined)

            frame_idx += 1
            if cv2.waitKey(1) & 0xFF == ord('q'): break

    finally:
        if writer: writer.release()
        cap.release(); cv2.destroyAllWindows()
        print(f"Finished. Results saved in: {data_out_dir}")

if __name__ == "__main__": main()
