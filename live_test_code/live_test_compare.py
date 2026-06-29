import torch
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
from models.unet_tcn import UNetTCN_Last_Depth_Cls_V3_Only, UNetTCN_Full_Depth

# ─── Constants ───────────────────────────────────────────────────────────────
LABEL_NAMES  = ['None', 'Grasp', 'Release']
LABEL_COLORS = [(200, 200, 200), (0, 255, 0), (0, 0, 255)]   # BGR
IMG_SIZE     = (224, 224)
VIS_SIZE     = (480, 480)
SERIAL_NUMBER = '243722073684'

# ─── RANSAC table-relative normalization (For SlowFast) ──────────────────────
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

    Z = depths
    X = (xs - cx) * Z / fx
    Y = (ys - cy) * Z / fy

    XY = np.column_stack([X, Y])
    ransac = RANSACRegressor(residual_threshold=plane_threshold, random_state=0)
    ransac.fit(XY, Z)

    a_coef = ransac.estimator_.coef_[0]
    b_coef = ransac.estimator_.coef_[1]
    c_coef = ransac.estimator_.intercept_
    norm_len = np.linalg.norm([a_coef, b_coef, -1.0])

    signed_dist = (a_coef * X + b_coef * Y - Z + c_coef) / norm_len

    above = signed_dist > above_plane_min
    above_mask = np.zeros_like(depth_map, dtype=np.uint8)
    above_mask[ys[above], xs[above]] = 255

    normal_dist_map = np.zeros_like(depth_map, dtype=np.float32)
    normal_dist_map[ys, xs] = signed_dist

    hand_center = hand_normal_dist = None
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(above_mask, connectivity=8)
    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        valid = areas > 500
        if valid.any():
            largest = np.argmax(areas * valid) + 1
            hand_center = tuple(int(v) for v in centroids[largest])
            hand_vals = normal_dist_map[labels == largest]
            hand_vals = hand_vals[hand_vals != 0]
            if len(hand_vals) > 0:
                hand_normal_dist = float(np.mean(hand_vals))

    normal_dist_map = np.clip(normal_dist_map, -above_plane_min, physical_range)
    normalized = (normal_dist_map + above_plane_min) / (physical_range + above_plane_min)
    normalized[depth_map <= 0] = 0

    return normalized, above_mask, hand_center, hand_normal_dist


# ─── RealSense setup ─────────────────────────────────────────────────────────
def build_realsense_pipeline():
    pipeline = rs.pipeline()
    config   = rs.config()
    config.enable_device(SERIAL_NUMBER)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16,  30)
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    profile  = pipeline.start(config)
    align    = rs.align(rs.stream.color)

    depth_sensor = profile.get_device().first_depth_sensor()
    depth_scale  = depth_sensor.get_depth_scale()
    
    intrinsics = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    return pipeline, align, depth_scale, intrinsics


# ─── Main ────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Compare SlowFast vs DIR-NET")
    parser.add_argument('--gpu', type=str, default='0')
    parser.add_argument('--sf_weight', type=str, default='/home/nmail-njh/Sim2Real_Intentions/live_test_code/slowfast_weights/3.pt')
    parser.add_argument('--dirnet_weight', type=str, default='/home/nmail-njh/Sim2Real_Intentions/live_test_code/dir-net_weights/4.pt')
    parser.add_argument('--recon_weight', type=str, default='/home/nmail-njh/Sim2Real_Intentions/live_test_code/depth_recon_weights/6.pt')
    parser.add_argument('--seq_len', type=int, default=16)
    parser.add_argument('--slow_seq_len', type=int, default=8)
    parser.add_argument('--slow_stride', type=int, default=8)
    parser.add_argument('--physical_range', type=float, default=0.15)
    parser.add_argument('--mv_window', type=int, default=5)
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    run_ts = datetime.now().strftime('%Y_%m_%d_%H_%M_%S')
    data_out_dir = os.path.join('./data_out_compare', run_ts)
    os.makedirs(data_out_dir, exist_ok=True)

    # 1. Load SlowFast Model
    print(f"Loading SlowFast from {args.sf_weight}...")
    sf_model = UNetTCN_SlowFast_Cls(tcn_blocks=[1, 1, 2, 3, 3], tcn_kernel=[3, 3, 3], slow_seq_len=args.slow_seq_len)
    sf_ckpt = torch.load(args.sf_weight, map_location=device)
    sf_model.load_state_dict({k.replace('module.', ''): v for k, v in sf_ckpt.items()})
    sf_model.to(device)
    sf_model.eval()

    # 2. Load DIR-NET Recon Model
    print(f"Loading Recon from {args.recon_weight}...")
    recon_model = UNetTCN_Full_Depth(tcn_blocks=[1,1,2,3,3], tcn_kernel=[3,3,3,3,3])
    recon_ckpt = torch.load(args.recon_weight, map_location=device)
    recon_state = recon_ckpt.get('state_dict', recon_ckpt)
    recon_model.load_state_dict({k.replace('module.', ''): v for k, v in recon_state.items()}, strict=False)
    recon_model.to(device)
    recon_model.eval()

    # 3. Load DIR-NET Classifier Model
    print(f"Loading DIR-NET from {args.dirnet_weight}...")
    dirnet_model = UNetTCN_Last_Depth_Cls_V3_Only(tcn_blocks=[1, 1, 2, 3, 3], tcn_kernel=[3, 3, 3])
    dirnet_ckpt = torch.load(args.dirnet_weight, map_location=device)
    dirnet_model.load_state_dict({k.replace('module.', ''): v for k, v in dirnet_ckpt.items()})
    dirnet_model.to(device)
    dirnet_model.eval()

    # RealSense setup
    pipeline, align, depth_scale, intrinsics = build_realsense_pipeline()
    scale_x = IMG_SIZE[1] / 640.0; scale_y = IMG_SIZE[0] / 480.0
    fx = intrinsics.fx * scale_x; fy = intrinsics.fy * scale_y
    cx = intrinsics.ppx * scale_x; cy = intrinsics.ppy * scale_y

    slow_window = args.slow_seq_len * args.slow_stride
    ring_len = max(args.seq_len, slow_window)

    # Buffers (SlowFast)
    depth_ring_sf = deque(maxlen=ring_len)
    mv_window_sf = deque(maxlen=args.mv_window)
    prev_final_sf = None

    # Buffers (DIR-NET)
    rgb_raw_ring_dn = deque(maxlen=args.seq_len)
    depth_raw_ring_dn = deque(maxlen=args.seq_len)
    depth_recon_ring_dn = deque(maxlen=args.seq_len)

    frame_idx = 0
    fps_time, fps_count, fps_display = time.time(), 0, 0.0

    marked_writer = None
    marked_video_path = os.path.join(data_out_dir, 'compare_marked.mp4')
    log_file = open(os.path.join(data_out_dir, 'compare_log.txt'), 'w')
    log_file.write("Timestamp\tFrame\tSlowFast_Pred\tDIRNET_Pred\n")

    print("Pipeline started. Press 'q' to quit.")

    try:
        while True:
            frames = pipeline.wait_for_frames()
            aligned = align.process(frames)
            color_frame = aligned.get_color_frame()
            depth_frame = aligned.get_depth_frame()
            if not color_frame or not depth_frame: continue

            # Shared Raw Data
            rgb_bgr = np.asanyarray(color_frame.get_data())
            depth_raw = np.asanyarray(depth_frame.get_data())
            depth_meters = depth_raw.astype(np.float32) * depth_scale

            # --- Preprocess for SlowFast (RANSAC) ---
            depth_resized_sf = cv2.resize(depth_meters, (IMG_SIZE[1], IMG_SIZE[0]), interpolation=cv2.INTER_NEAREST)
            norm_depth, above_mask, hc, hz = table_relative_normalization(depth_resized_sf, fx, fy, cx, cy, physical_range=args.physical_range)
            depth_t_sf = torch.from_numpy(norm_depth).float().unsqueeze(0)
            depth_ring_sf.append(depth_t_sf)

            # --- Preprocess for DIR-NET ---
            rgb_rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
            rgb_resized_dn = cv2.resize(rgb_rgb, (IMG_SIZE[1], IMG_SIZE[0]), interpolation=cv2.INTER_LINEAR)
            rgb_t_dn = transforms.ToTensor()(rgb_resized_dn)
            
            depth_clip_dn = np.clip(depth_resized_sf, 0.0, 1.0)
            depth_t_dn = torch.from_numpy(depth_clip_dn).float().unsqueeze(0)

            rgb_raw_ring_dn.append(rgb_t_dn)
            depth_raw_ring_dn.append(depth_t_dn)

            # Check if buffers are ready
            if len(depth_ring_sf) < ring_len or len(rgb_raw_ring_dn) < args.seq_len:
                vis = cv2.resize(rgb_bgr, VIS_SIZE)
                cv2.putText(vis, f"Buffering... {len(depth_ring_sf)}/{ring_len}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
                cv2.imshow("Live Compare", vis)
                if cv2.waitKey(1) & 0xFF == ord('q'): break
                continue

            # --- SlowFast Inference ---
            ring_list_sf = list(depth_ring_sf)
            depth_fast = torch.stack(ring_list_sf[-args.seq_len:]).unsqueeze(0).to(device)
            slow_frames = [ring_list_sf[-slow_window:][i * args.slow_stride] for i in range(args.slow_seq_len)]
            depth_slow = torch.stack(slow_frames).unsqueeze(0).to(device)

            with torch.no_grad():
                sf_logits = sf_model(depth_fast, depth_slow)
            sf_probs = torch.softmax(sf_logits, dim=1)[0].cpu().numpy()
            sf_raw_pred = int(sf_logits.argmax(dim=1).item())

            mv_window_sf.append(sf_raw_pred)
            sf_mv_label = int(np.bincount(list(mv_window_sf), minlength=3).argmax())
            if prev_final_sf is None: sf_final = sf_mv_label
            elif prev_final_sf == 1 and sf_mv_label == 2: sf_final = 1
            elif prev_final_sf == 2 and sf_mv_label == 1: sf_final = 2
            else: sf_final = sf_mv_label
            prev_final_sf = sf_final

            # --- DIR-NET Inference ---
            rgb_in = torch.stack(list(rgb_raw_ring_dn)).unsqueeze(0).to(device)
            depth_in = torch.stack(list(depth_raw_ring_dn)).unsqueeze(0).to(device)

            with torch.no_grad():
                recon_out = recon_model(rgb_in, depth_in)
                recon_depth = recon_out[0] if isinstance(recon_out, (list, tuple)) else recon_out

            if recon_depth.dim() == 5: recon_last = recon_depth[0, -1, 0].cpu().numpy()
            else: recon_last = recon_depth[0, 0].cpu().numpy()
            recon_last = np.clip(recon_last, 0.0, 1.0)
            
            depth_recon_ring_dn.append(torch.from_numpy(recon_last).float().unsqueeze(0))

            if len(depth_recon_ring_dn) == args.seq_len:
                depth_input_dn = torch.stack(list(depth_recon_ring_dn)).unsqueeze(0).to(device)
                with torch.no_grad():
                    dn_logits = dirnet_model(depth_input_dn)
                dn_probs = torch.softmax(dn_logits, dim=1)[0].cpu().numpy()
                dn_final = int(dn_logits.argmax(dim=1).item())
            else:
                dn_final = 0; dn_probs = [0,0,0]

            # --- Visualizations ---
            # 1. RGB
            rgb_vis = cv2.resize(rgb_bgr, VIS_SIZE)
            cv2.putText(rgb_vis, f"SlowFast: {LABEL_NAMES[sf_final]}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, LABEL_COLORS[sf_final], 3)
            cv2.putText(rgb_vis, f"DIR-NET : {LABEL_NAMES[dn_final]}", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.0, LABEL_COLORS[dn_final], 3)

            fps_count += 1
            if time.time() - fps_time >= 1.0:
                fps_display = fps_count / (time.time() - fps_time)
                fps_count = 0; fps_time = time.time()
            cv2.putText(rgb_vis, f"FPS: {fps_display:.1f}", (10, VIS_SIZE[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            # 2. SlowFast Input (RANSAC)
            sf_vis = cv2.applyColorMap((norm_depth * 255).astype(np.uint8), cv2.COLORMAP_JET)
            sf_vis = cv2.resize(sf_vis, VIS_SIZE)
            cv2.putText(sf_vis, "SlowFast Input (RANSAC)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(sf_vis, f"{sf_probs[sf_final]:.2f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            # 3. DIR-NET Input (Recon)
            dn_vis = cv2.applyColorMap((recon_last * 255).astype(np.uint8), cv2.COLORMAP_JET)
            dn_vis = cv2.resize(dn_vis, VIS_SIZE)
            cv2.putText(dn_vis, "DIR-NET Input (Recon)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(dn_vis, f"{dn_probs[dn_final]:.2f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            combined = np.hstack([rgb_vis, sf_vis, dn_vis])

            if marked_writer is None:
                marked_writer = cv2.VideoWriter(marked_video_path, cv2.VideoWriter_fourcc(*'mp4v'), 5, (combined.shape[1], combined.shape[0]))
            marked_writer.write(combined)

            log_file.write(f"{time.time()}\t{frame_idx}\t{LABEL_NAMES[sf_final]}\t{LABEL_NAMES[dn_final]}\n")
            log_file.flush()
            frame_idx += 1

            cv2.imshow("Live Compare", combined)
            if cv2.waitKey(1) & 0xFF == ord('q'): break

    finally:
        if marked_writer: marked_writer.release()
        log_file.close()
        pipeline.stop()
        cv2.destroyAllWindows()
        print(f"Comparison saved to {data_out_dir}")

if __name__ == "__main__":
    main()
