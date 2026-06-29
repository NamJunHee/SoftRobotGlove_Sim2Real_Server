"""
Live test for SlowFast model (UNetTCN_SlowFast_Cls from dirnet_with_slow.py).

Pipeline per frame:
  1. Raw depth + RGB   -> UNetTCN_Full_Depth (recon model) -> reconstructed depth [0,1]
  2. Reconstructed depth -> RANSAC table-relative normalization -> normalized depth
  3. Normalized depth (ring buffer) -> UNetTCN_SlowFast_Cls -> intention label

Fast path : [B, T,      1, 224, 224]  (depth-only, T=16)
Slow path : [B, T_slow, 1, 224, 224]  (T_slow=8, stride=8 => 64-frame window)

Usage:
    python live_test_slowfast.py \\
        --weight      ./logs/<run>/weights/3.pt \\
        --recon_weight ./best_model_log/depth_recon_weight/6.pt \\
        --gpu 0 \\
        --seq_len 16 \\
        --slow_seq_len 8 \\
        --slow_stride 8 \\
        --physical_range 0.15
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

# SlowFast classifier (dirnet_with_slow version: depth-only, fast_branch submodule)
from models.dirnet_with_slow import UNetTCN_SlowFast_Cls
# Depth reconstruction model
from models.unet_tcn import UNetTCN_Full_Depth


# ─── RANSAC table-relative normalization (identical to DepthRecon_Ransac_camera_table_based.py) ──
# Constants matching training data generation
RANSAC_ABOVE_PLANE_MIN = 0.02    # 테이블 위 최소 높이 (m)
MIN_AREA               = 200     # CC 필터 최소 픽셀 수

def table_relative_normalization(depth_map, fx, fy, cx, cy,
                                  max_depth=1.0,
                                  plane_threshold=0.01,
                                  above_plane_min=RANSAC_ABOVE_PLANE_MIN,
                                  physical_range=0.45,
                                  min_area=MIN_AREA,
                                  base_mode="table",
                                  apply_normalization=True):
    """
    Exact same logic as DepthRecon_Ransac_camera_table_based.py.
    base_mode='table': signed normal distance from RANSAC plane.
    Normalization: (clip(x, above_min, PR) - above_min) / (PR - above_min)
    All blobs < min_area are removed as noise (NOT just largest blob).
    """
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

    norm_len    = np.linalg.norm([a_coef, b_coef, -1.0])
    signed_dist = (a_coef * X + b_coef * Y - Z + c_coef) / norm_len

    # 1차 마스크: above_plane_min 이상만 물체로 판정
    above    = signed_dist > above_plane_min
    raw_mask = np.zeros_like(depth_map, dtype=np.uint8)
    raw_mask[ys[above], xs[above]] = 255

    hand_center      = None
    hand_normal_dist = None

    # Connected Components: min_area 이상인 모든 덩어리 살리기 (노이즈 제거)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(raw_mask, connectivity=8)
    clean_mask = np.zeros_like(depth_map, dtype=np.bool_)

    if num_labels > 1:
        areas        = stats[1:, cv2.CC_STAT_AREA]
        valid_labels = np.where(areas > min_area)[0] + 1
        for label in valid_labels:
            clean_mask[labels == label] = True

        if len(valid_labels) > 0:
            largest    = np.argmax(areas) + 1
            hand_center = tuple(int(v) for v in centroids[largest])
            hand_mask  = (labels == largest)
            dist_tmp   = np.zeros_like(depth_map, dtype=np.float32)
            dist_tmp[ys, xs] = signed_dist
            hand_vals  = dist_tmp[hand_mask]
            hand_vals  = hand_vals[hand_vals != 0]
            if len(hand_vals) > 0:
                hand_normal_dist = float(np.mean(hand_vals))

    # base_mode == "table": RANSAC 평면 법선 방향 수직 거리 사용
    normal_dist_map = np.zeros_like(depth_map, dtype=np.float32)
    normal_dist_map[ys, xs] = signed_dist
    corrected = np.zeros_like(depth_map, dtype=np.float32)
    corrected[clean_mask]  = normal_dist_map[clean_mask]
    corrected[~clean_mask] = 0.0

    # 정규화: (clip(x, above_min, PR) - above_min) / (PR - above_min)
    if apply_normalization:
        clipped    = np.clip(corrected, above_plane_min, physical_range)
        normalized = (clipped - above_plane_min) / (physical_range - above_plane_min)
        normalized[~clean_mask] = 0.0
    else:
        normalized = corrected

    return normalized, (clean_mask * 255).astype(np.uint8), hand_center, hand_normal_dist



# ─── Constants ───────────────────────────────────────────────────────────────
LABEL_NAMES  = ['None', 'Grasp', 'Release']
LABEL_COLORS = [(200, 200, 200), (0, 255, 0), (0, 0, 255)]   # BGR
IMG_SIZE      = (224, 224)
VIS_SIZE      = (480, 480)
SERIAL_NUMBER = '243722073684'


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
    print(f"Depth scale: {depth_scale}")

    intrinsics = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    print(f"Intrinsics: fx={intrinsics.fx:.1f}, fy={intrinsics.fy:.1f}, "
          f"cx={intrinsics.ppx:.1f}, cy={intrinsics.ppy:.1f}")
    return pipeline, align, depth_scale, intrinsics


# ─── Load depth recon model ──────────────────────────────────────────────────
def load_recon_model(weight_path, device, tcn_blocks, tcn_kernels):
    print(f"Loading Depth Recon Model from {weight_path}")
    model = UNetTCN_Full_Depth(tcn_blocks=tcn_blocks, tcn_kernel=tcn_kernels)
    ckpt  = torch.load(weight_path, map_location=device)
    state = ckpt.get('state_dict', ckpt)
    cleaned = {k.replace('module.', ''): v for k, v in state.items()}
    model.load_state_dict(cleaned, strict=False)
    model.to(device)
    model.eval()
    return model


# ─── Info panel ──────────────────────────────────────────────────────────────
def draw_info_panel(hand_z, physical_range, vis_size):
    panel = np.zeros((*vis_size, 3), dtype=np.uint8)
    cv2.putText(panel, "Hand Z (RANSAC)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
    if hand_z is not None:
        z_cm   = hand_z * 100
        z_norm = np.clip(hand_z / physical_range, 0.0, 1.0)
        cv2.putText(panel, f"{z_cm:.1f} cm",  (30, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0,255,255), 3)
        cv2.putText(panel, f"norm: {z_norm:.3f}", (30, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200,200,200), 2)
        bar_x, bar_w, bar_top, bar_bot = 400, 40, 60, 440
        bar_h = bar_bot - bar_top
        cv2.rectangle(panel, (bar_x, bar_top), (bar_x+bar_w, bar_bot), (60,60,60), -1)
        fill_h   = int(bar_h * z_norm)
        fill_top = bar_bot - fill_h
        bar_color = (255, int(255*z_norm*2), 0) if z_norm < 0.5 else (0, int(255*(1-z_norm)*2), 255)
        cv2.rectangle(panel, (bar_x, fill_top), (bar_x+bar_w, bar_bot), bar_color, -1)
        cv2.line(panel, (bar_x-5, fill_top), (bar_x+bar_w+5, fill_top), (255,255,255), 2)
        cv2.putText(panel, f"{physical_range*100:.0f}cm", (bar_x-5, bar_top-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150,150,150), 1)
        cv2.putText(panel, "0cm", (bar_x-5, bar_bot+15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150,150,150), 1)
    else:
        cv2.putText(panel, "No hand detected", (30,100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100,100,100), 2)
    return panel


# ─── Main ────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="SlowFast Live Test (Recon + RANSAC)")
    parser.add_argument('--gpu',            type=str,   default='0')
    parser.add_argument('--weight',         type=str,   required=False,
                        default='/home/nmail-njh/Sim2Real_Intentions/live_test_code/weights/slowfast_ransac.pt',
                        help='SlowFast classifier weight (.pt)')
    parser.add_argument('--recon_weight',   type=str,   required=False,
                        default='/home/nmail-njh/Sim2Real_Intentions/live_test_code/weights/depth_recon.pt',
                        help='Depth reconstruction model weight (.pt)')
    parser.add_argument('--seq_len',        type=int,   default=16)
    parser.add_argument('--slow_seq_len',   type=int,   default=8)
    parser.add_argument('--slow_stride',    type=int,   default=8)
    parser.add_argument('--physical_range', type=float, default=0.45)
    parser.add_argument('--mv_window',      type=int,   default=5)
    args = parser.parse_args()

    os.environ["CUDA_DEVICE_ORDER"]    = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    slow_window = args.slow_seq_len * args.slow_stride
    ring_len    = max(args.seq_len, slow_window)
    print(f"Ring buffer: {ring_len} frames  "
          f"(fast={args.seq_len}, slow={args.slow_seq_len}x{args.slow_stride}={slow_window})")

    run_ts       = datetime.now().strftime('%Y_%m_%d_%H_%M_%S')
    data_out_dir = os.path.join('./data_out_slowfast', run_ts)
    os.makedirs(os.path.join(data_out_dir, 't_cam2_depth'), exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # ── Load Depth Recon Model (UNetTCN_Full_Depth) ──────────────────────────
    # tcn_kernels for recon model uses 5-element list [3,3,3,3,3]
    recon_model = load_recon_model(
        args.recon_weight, device,
        tcn_blocks=[1,1,2,3,3],
        tcn_kernels=[3,3,3,3,3]
    )
    print(f"[Recon] Model loaded from {args.recon_weight}")

    # ── Load SlowFast Classifier ──────────────────────────────────────────────
    cls_model = UNetTCN_SlowFast_Cls(
        tcn_blocks=[1,1,2,3,3],
        tcn_kernel=[3,3,3],
        slow_seq_len=args.slow_seq_len,
    )
    ckpt  = torch.load(args.weight, map_location=device)
    state = {k.replace('module.', ''): v for k, v in ckpt.items()}
    cls_model.load_state_dict(state)
    cls_model.to(device)
    cls_model.eval()
    print(f"[SlowFast] Model loaded from {args.weight}")

    # ── RealSense ────────────────────────────────────────────────────────────
    pipeline, align, depth_scale, intrinsics = build_realsense_pipeline()
    scale_x = IMG_SIZE[1] / 640.0
    scale_y = IMG_SIZE[0] / 480.0
    fx = intrinsics.fx * scale_x;  fy = intrinsics.fy * scale_y
    cx = intrinsics.ppx * scale_x; cy = intrinsics.ppy * scale_y
    print(f"Scaled intrinsics (224x224): fx={fx:.1f}, fy={fy:.1f}, cx={cx:.1f}, cy={cy:.1f}")
    print(f"Physical range: {args.physical_range:.3f} m  |  Press 'q' to quit.")

    # ── Buffers ───────────────────────────────────────────────────────────────
    # Recon input ring (raw data for feeding to recon model in sliding window)
    rgb_raw_ring   = deque(maxlen=args.seq_len)   # torch [3, H, W]
    depth_raw_ring = deque(maxlen=args.seq_len)   # torch [1, H, W]  raw, clipped [0,1]

    # RANSAC-normalized recon output ring (for SlowFast classifier)
    depth_norm_ring = deque(maxlen=ring_len)      # torch [1, H, W]

    mv_window  = deque(maxlen=args.mv_window)
    prev_final = None
    frame_idx  = 0

    fps_time, fps_count, fps_display = time.time(), 0, 0.0

    rgb_writer = marked_writer = None
    rgb_video_path    = os.path.join(data_out_dir, 't_cam2_rgb.mp4')
    marked_video_path = os.path.join(data_out_dir, 't_cam2_marked.mp4')
    log_file = open(os.path.join(data_out_dir, 'log.txt'), 'w')

    try:
        while True:
            frames  = pipeline.wait_for_frames()
            aligned = align.process(frames)
            color_frame = aligned.get_color_frame()
            depth_frame = aligned.get_depth_frame()
            if not color_frame or not depth_frame:
                continue

            # ── Raw data ─────────────────────────────────────────────────────
            rgb_bgr   = np.asanyarray(color_frame.get_data())          # [H,W,3] BGR uint8
            depth_raw = np.asanyarray(depth_frame.get_data())          # uint16 mm

            # Save raw files
            cv2.imwrite(os.path.join(data_out_dir, 't_cam2_depth', f'{frame_idx}.png'), depth_raw)
            if rgb_writer is None:
                rh, rw = rgb_bgr.shape[:2]
                rgb_writer = cv2.VideoWriter(rgb_video_path,
                                             cv2.VideoWriter_fourcc(*'mp4v'), 30, (rw, rh))
            rgb_writer.write(rgb_bgr)
            frame_idx += 1

            # ── Preprocess: resize to 224x224, normalize ──────────────────────
            # RGB tensor [3, 224, 224]
            rgb_rgb    = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
            rgb_resized = cv2.resize(rgb_rgb, (IMG_SIZE[1], IMG_SIZE[0]), interpolation=cv2.INTER_LINEAR)
            rgb_t       = transforms.ToTensor()(rgb_resized)   # [3, 224, 224]  in [0,1]

            # Raw depth tensor [1, 224, 224]  clipped [0,1] m
            depth_m     = depth_raw.astype(np.float32) * depth_scale   # meters
            depth_resize = cv2.resize(depth_m, (IMG_SIZE[1], IMG_SIZE[0]), interpolation=cv2.INTER_NEAREST)
            depth_raw_vis = depth_resize.copy()   # keep for visualization (meters)
            depth_clip  = np.clip(depth_resize, 0.0, 1.0)
            depth_t     = torch.from_numpy(depth_clip).float().unsqueeze(0)  # [1, 224, 224]

            rgb_raw_ring.append(rgb_t)
            depth_raw_ring.append(depth_t)

            # ── Wait until recon input buffer is full ─────────────────────────
            if len(rgb_raw_ring) < args.seq_len:
                log_file.write(f"{time.time()}\t{frame_idx-1}\tNone\n")
                log_file.flush()
                vis = cv2.resize(rgb_bgr, VIS_SIZE, interpolation=cv2.INTER_LINEAR)
                cv2.putText(vis, f"Recon buf: {len(rgb_raw_ring)}/{args.seq_len}",
                            (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 200, 0), 2)
                cv2.imshow("Live Test - SlowFast (Recon + RANSAC)", vis)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                continue

            # ── Step 1: Depth Reconstruction ─────────────────────────────────
            # Input: [1, T, 3, H, W]  and  [1, T, 1, H, W]
            rgb_in   = torch.stack(list(rgb_raw_ring)).unsqueeze(0).to(device)     # [1,T,3,224,224]
            depth_in = torch.stack(list(depth_raw_ring)).unsqueeze(0).to(device)  # [1,T,1,224,224]

            with torch.no_grad():
                recon_out = recon_model(rgb_in, depth_in)
                # UNetTCN_Full_Depth returns tuple; first element is recon depth [1,T,1,H,W] or [1,1,H,W]
                recon_depth = recon_out[0] if isinstance(recon_out, (list, tuple)) else recon_out

            # Grab the last reconstructed frame
            if recon_depth.dim() == 5:
                recon_last = recon_depth[0, -1, 0].cpu().numpy()   # [H, W]
            else:
                recon_last = recon_depth[0, 0].cpu().numpy()       # [H, W]
            recon_last = np.clip(recon_last, 0.0, 1.0)             # [0,1]

            # ── Step 2: RANSAC normalization on recon depth ───────────────────
            norm_depth, above_mask, hand_center, hand_z = table_relative_normalization(
                recon_last, fx, fy, cx, cy, physical_range=args.physical_range
            )
            depth_norm_t = torch.from_numpy(norm_depth).float().unsqueeze(0)  # [1,224,224]
            depth_norm_ring.append(depth_norm_t)

            # ── Wait until SlowFast ring buffer is full ────────────────────────
            if len(depth_norm_ring) < ring_len:
                log_file.write(f"{time.time()}\t{frame_idx-1}\tNone\n")
                log_file.flush()
                vis = cv2.resize(rgb_bgr, VIS_SIZE, interpolation=cv2.INTER_LINEAR)
                cv2.putText(vis, f"SlowFast buf: {len(depth_norm_ring)}/{ring_len}",
                            (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 255), 2)
                cv2.imshow("Live Test - SlowFast (Recon + RANSAC)", vis)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                continue

            # ── Step 3: SlowFast Inference ────────────────────────────────────
            ring_list = list(depth_norm_ring)

            # Fast: last seq_len frames  [1, T, 1, 224, 224]
            depth_fast = torch.stack(ring_list[-args.seq_len:]).unsqueeze(0).to(device)

            # Slow: T_slow frames sampled every slow_stride from the slow_window
            slow_frames_list = ring_list[-slow_window:]
            slow_frames = [slow_frames_list[i * args.slow_stride]
                           for i in range(args.slow_seq_len)]
            depth_slow = torch.stack(slow_frames).unsqueeze(0).to(device)  # [1,T_slow,1,224,224]

            with torch.no_grad():
                cls_logits = cls_model(depth_fast, depth_slow)

            probs    = torch.softmax(cls_logits, dim=1)[0].cpu().numpy()
            raw_pred = int(cls_logits.argmax(dim=1).item())

            # Majority voting
            mv_window.append(raw_pred)
            counts   = np.bincount(list(mv_window), minlength=3)
            mv_label = int(counts.argmax())

            # Transition rule: Grasp(1) <-> Release(2) direct jump forbidden
            if prev_final is None:
                final_label = mv_label
            elif prev_final == 1 and mv_label == 2:
                final_label = 1
            elif prev_final == 2 and mv_label == 1:
                final_label = 2
            else:
                final_label = mv_label
            prev_final  = final_label

            pred_label = LABEL_NAMES[final_label]
            pred_conf  = probs[raw_pred]

            # ── Visualization ─────────────────────────────────────────────────
            rgb_vis = cv2.resize(rgb_bgr, VIS_SIZE, interpolation=cv2.INTER_LINEAR)
            cv2.putText(rgb_vis, f"Raw: {LABEL_NAMES[raw_pred]} ({pred_conf:.2f})",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, LABEL_COLORS[raw_pred], 2)
            cv2.putText(rgb_vis, f"Final: {pred_label}",
                        (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.2, LABEL_COLORS[final_label], 3)

            # Raw depth
            depth_u8  = np.clip(depth_raw_vis / 1.5, 0, 1)
            depth_vis = cv2.applyColorMap((depth_u8*255).astype(np.uint8), cv2.COLORMAP_JET)
            depth_vis = cv2.resize(depth_vis, VIS_SIZE, interpolation=cv2.INTER_LINEAR)
            cv2.putText(depth_vis, "Raw Depth", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

            # Reconstructed depth (before RANSAC)
            recon_vis = cv2.applyColorMap((recon_last*255).astype(np.uint8), cv2.COLORMAP_JET)
            recon_vis = cv2.resize(recon_vis, VIS_SIZE, interpolation=cv2.INTER_LINEAR)
            cv2.putText(recon_vis, "Recon Depth", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

            # RANSAC normalized depth (model input)
            norm_vis = cv2.applyColorMap((norm_depth*255).astype(np.uint8), cv2.COLORMAP_JET)
            norm_vis = cv2.resize(norm_vis, VIS_SIZE, interpolation=cv2.INTER_LINEAR)
            cv2.putText(norm_vis, f"RANSAC Norm (PR={args.physical_range*100:.0f}cm)",
                        (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

            # Above-plane mask
            mask_r   = cv2.resize(above_mask, VIS_SIZE, interpolation=cv2.INTER_NEAREST)
            norm_g   = cv2.resize((norm_depth*255).astype(np.uint8), VIS_SIZE)
            mask_vis = np.stack([norm_g, norm_g, norm_g], axis=-1)
            mask_vis[mask_r > 0] = [0, 255, 0]
            if hand_center is not None:
                hx = int(hand_center[0] * VIS_SIZE[1] / IMG_SIZE[1])
                hy = int(hand_center[1] * VIS_SIZE[0] / IMG_SIZE[0])
                cv2.circle(mask_vis, (hx, hy), 10, (0,0,255), -1)
                cv2.putText(mask_vis, "Hand", (hx+15, hy+5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
            cv2.putText(mask_vis, "Above-Plane Mask", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

            # Info panel
            info_panel = draw_info_panel(hand_z, args.physical_range, VIS_SIZE)

            # FPS
            fps_count += 1
            elapsed = time.time() - fps_time
            if elapsed >= 1.0:
                fps_display = fps_count / elapsed
                fps_count   = 0
                fps_time    = time.time()
            cv2.putText(rgb_vis, f"FPS: {fps_display:.1f}",
                        (10, VIS_SIZE[0]-15), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)

            # 2x3 grid: [RGB | Raw Depth | Recon Depth] / [RANSAC Norm | Mask | Info]
            row1     = np.hstack([rgb_vis,  depth_vis, recon_vis])
            row2     = np.hstack([norm_vis, mask_vis,  info_panel])
            combined = np.vstack([row1, row2])

            if marked_writer is None:
                ch, cw, _ = combined.shape
                marked_writer = cv2.VideoWriter(marked_video_path,
                                                cv2.VideoWriter_fourcc(*'mp4v'), 30, (cw, ch))
            marked_writer.write(combined)

            log_file.write(f"{time.time()}\t{frame_idx-1}\t{pred_label}\n")
            log_file.flush()

            cv2.imshow("Live Test - SlowFast (Recon + RANSAC)", combined)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        if rgb_writer:    rgb_writer.release();    print(f"Saved RGB: {rgb_video_path}")
        if marked_writer: marked_writer.release(); print(f"Saved marked: {marked_video_path}")
        log_file.close()
        print(f"Saved log: {os.path.join(data_out_dir, 'log.txt')}")
        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
