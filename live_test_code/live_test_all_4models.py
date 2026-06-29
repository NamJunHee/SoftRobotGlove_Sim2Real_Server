"""
Live test for 4 models simultaneously in a 2x2 grid:
1. Q1: DIR-NET + Recon + RANSAC
2. Q2: SlowFast + Recon + RANSAC
3. Q3: DIR-NET + Recon (No RANSAC)
4. Q4: SlowFast + Recon (No RANSAC)

All models run in FP16 for maximum performance.
"""
import torch
import torch.nn as nn
import cv2
import numpy as np
import pyrealsense2 as rs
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

# ─── Settings ────────────────────────────────────────────────────────────────
SAVE_VIDEO = True  # 실시간 4분할 결과 영상을 저장합니다.
RANSAC_SAMPLES = 500  # Number of points for RANSAC speed optimization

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
SERIAL_NUMBER = '243722073684'

def build_realsense_pipeline():
    pipeline = rs.pipeline(); config = rs.config()
    config.enable_device(SERIAL_NUMBER)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16,  30)
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    profile = pipeline.start(config)
    align = rs.align(rs.stream.color)
    intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    scale = profile.get_device().first_depth_sensor().get_depth_scale()
    return pipeline, align, scale, intr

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
    parser.add_argument('--gpu', type=str, default='0')
    parser.add_argument('--physical_range', type=float, default=0.45)
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    device = torch.device('cuda')

    # Paths
    base_path = '/home/nmail-njh/Sim2Real_Intentions/live_test_code'
    w_recon = os.path.join(base_path, 'depth_recon_weights/6.pt')
    w_dirnet_ransac = os.path.join(base_path, 'dirnet_ransac_weights/dirnet_ransac.pt')
    w_dirnet_recon  = os.path.join(base_path, 'dirnet_depth_recon_weights/4.pt')
    w_sf_ransac     = os.path.join(base_path, 'slowfast_ransac_weights/3.pt')
    w_sf_recon      = os.path.join(base_path, 'slowfast_depth_recon_weights/slowfast_depth_recon.pt')

    # Load Models
    recon_m = load_model(UNetTCN_Full_Depth, w_recon, device, tcn_blocks=[1,1,2,3,3], tcn_kernel=[3,3,3,3,3])
    dn_ransac_m = load_model(UNetTCN_Last_Depth_Cls_V3_Only, w_dirnet_ransac, device, tcn_blocks=[1,1,2,3,3], tcn_kernel=[3,3,3])
    dn_recon_m  = load_model(UNetTCN_Last_Depth_Cls_V3_Only, w_dirnet_recon,  device, tcn_blocks=[1,1,2,3,3], tcn_kernel=[3,3,3])
    sf_ransac_m = load_model(UNetTCN_SlowFast_Cls, w_sf_ransac, device, tcn_blocks=[1,1,2,3,3], tcn_kernel=[3,3,3], slow_seq_len=8)
    sf_recon_m  = load_model(UNetTCN_SlowFast_Cls, w_sf_recon,  device, tcn_blocks=[1,1,2,3,3], tcn_kernel=[3,3,3], slow_seq_len=8)

    pipeline, align, d_scale, intr = build_realsense_pipeline()
    fx, fy, cx, cy = intr.fx * (224/640), intr.fy * (224/480), intr.ppx * (224/640), intr.ppy * (224/480)

    # ── Output Setup ─────────────────────────────────────────────────────────
    run_ts = datetime.now().strftime('%Y_%m_%d_%H_%M_%S')
    data_out_dir = os.path.join('./data_out_all_models', run_ts)
    if SAVE_VIDEO:
        os.makedirs(data_out_dir, exist_ok=True)
        print(f"Video will be saved to: {data_out_dir}")

    # Buffers
    rgb_ring = deque(maxlen=16); depth_ring = deque(maxlen=16)
    ring_ransac = deque(maxlen=64); ring_recon = deque(maxlen=64)
    
    fps_time, fps_count, fps_val = time.time(), 0, 0.0
    writer = None

    try:
        while True:
            frames = pipeline.wait_for_frames()
            aligned = align.process(frames)
            c_f = aligned.get_color_frame(); d_f = aligned.get_depth_frame()
            if not c_f or not d_f: continue

            rgb_bgr = np.asanyarray(c_f.get_data())
            depth_raw = np.asanyarray(d_f.get_data())

            # Preprocess
            rgb_resized = cv2.resize(cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB), (224, 224))
            rgb_t = transforms.ToTensor()(rgb_resized)
            depth_m = np.clip(cv2.resize(depth_raw.astype(np.float32)*d_scale, (224, 224), interpolation=cv2.INTER_NEAREST), 0, 1)
            depth_t = torch.from_numpy(depth_m).unsqueeze(0)

            rgb_ring.append(rgb_t); depth_ring.append(depth_t)
            if len(rgb_ring) < 16: continue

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

            if len(ring_ransac) < 64: continue

            # Inference
            with torch.no_grad():
                # RANSAC Branch
                d_ransac_16 = torch.stack(list(ring_ransac)[-16:]).unsqueeze(0).to(device).half()
                d_ransac_slow = torch.stack([list(ring_ransac)[i*8] for i in range(8)]).unsqueeze(0).to(device).half()
                pred_dn_ransac = dn_ransac_m(d_ransac_16).argmax(1).item()
                pred_sf_ransac = sf_ransac_m(d_ransac_16, d_ransac_slow).argmax(1).item()
                
                # Recon Branch
                d_recon_16 = torch.stack(list(ring_recon)[-16:]).unsqueeze(0).to(device).half()
                d_recon_slow = torch.stack([list(ring_recon)[i*8] for i in range(8)]).unsqueeze(0).to(device).half()
                pred_dn_recon = dn_recon_m(d_recon_16).argmax(1).item()
                pred_sf_recon = sf_recon_m(d_recon_16, d_recon_slow).argmax(1).item()

            # Visualization
            fps_count += 1
            if time.time() - fps_time >= 1.0:
                fps_val = fps_count / (time.time() - fps_time)
                fps_count = 0; fps_time = time.time()

            def get_vis(label_idx, title):
                img = cv2.resize(rgb_bgr, (VIS_SIZE[1], VIS_SIZE[0]))
                color = LABEL_COLORS[label_idx]
                cv2.putText(img, title, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
                cv2.putText(img, f"PRED: {LABEL_NAMES[label_idx]}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)
                return img

            v1 = get_vis(pred_dn_ransac, "DIR-NET + RANSAC")
            v2 = get_vis(pred_sf_ransac, "SlowFast + RANSAC")
            v3 = get_vis(pred_dn_recon,  "DIR-NET (Recon Only)")
            v4 = get_vis(pred_sf_recon,  "SlowFast (Recon Only)")

            combined = np.vstack([np.hstack([v1, v2]), np.hstack([v3, v4])])
            cv2.putText(combined, f"FPS: {fps_val:.1f}", (combined.shape[1]-150, combined.shape[0]-20), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,255), 2)
            
            cv2.imshow("4-Model Comparison", combined)
            
            if SAVE_VIDEO:
                if writer is None:
                    h, w = combined.shape[:2]
                    video_path = os.path.join(data_out_dir, 'compare_4models.mp4')
                    writer = cv2.VideoWriter(video_path, 
                                             cv2.VideoWriter_fourcc(*'mp4v'), 15, (w, h))
                writer.write(combined)

            if cv2.waitKey(1) & 0xFF == ord('q'): break
    finally:
        if writer: 
            writer.release()
            print(f"Saved video to: {os.path.join(data_out_dir, 'compare_4models.mp4')}")
        pipeline.stop(); cv2.destroyAllWindows()

if __name__ == "__main__": main()
