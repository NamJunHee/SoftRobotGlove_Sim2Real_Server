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

# SlowFast classifier (dirnet_with_slow version: depth-only, fast_branch submodule)
from models.dirnet_with_slow import UNetTCN_SlowFast_Cls
# Depth reconstruction model
from models.unet_tcn import UNetTCN_Full_Depth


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
    model.to(device).half()
    model.eval()
    return model


# ─── Main ────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="SlowFast Live Test (Recon Only)")
    parser.add_argument('--gpu',            type=str,   default='0')
    parser.add_argument('--weight',         type=str,   required=False,
                        default='/home/nmail-njh/Sim2Real_Intentions/live_test_code/weights/slowfast_recon.pt',
                        help='SlowFast classifier weight (.pt)')
    parser.add_argument('--recon_weight',   type=str,   required=False,
                        default='/home/nmail-njh/Sim2Real_Intentions/live_test_code/weights/depth_recon.pt',
                        help='Depth reconstruction model weight (.pt)')
    parser.add_argument('--seq_len',        type=int,   default=16)
    parser.add_argument('--slow_seq_len',   type=int,   default=8)
    parser.add_argument('--slow_stride',    type=int,   default=8)
    parser.add_argument('--physical_range', type=float, default=0.45)
    args = parser.parse_args()

    # ── Settings ─────────────────────────────────────────────────────────────
    RECORD = True  # Set to True to save depth images and videos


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
    cls_model.to(device).half()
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

            # 매 프레임 이미지/비디오 저장 (RECORD=True일 때만)
            if RECORD:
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
                cv2.imshow("Live Test - SlowFast (Recon Only)", vis)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                continue

            # ── Step 1: Depth Reconstruction ─────────────────────────────────
            # Input: [1, T, 3, H, W]  and  [1, T, 1, H, W]
            rgb_in   = torch.stack(list(rgb_raw_ring)).unsqueeze(0).to(device).half()     # [1,T,3,224,224]
            depth_in = torch.stack(list(depth_raw_ring)).unsqueeze(0).to(device).half()  # [1,T,1,224,224]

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

            # ── Step 2: Directly use reconstructed depth ───────────────────
            depth_norm_t = torch.from_numpy(recon_last).float().unsqueeze(0)  # [1,224,224]
            depth_norm_ring.append(depth_norm_t)

            # ── Wait until SlowFast ring buffer is full ────────────────────────
            if len(depth_norm_ring) < ring_len:
                log_file.write(f"{time.time()}\t{frame_idx-1}\tNone\n")
                log_file.flush()
                vis = cv2.resize(rgb_bgr, VIS_SIZE, interpolation=cv2.INTER_LINEAR)
                cv2.putText(vis, f"SlowFast buf: {len(depth_norm_ring)}/{ring_len}",
                            (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 255), 2)
                cv2.imshow("Live Test - SlowFast (Recon Only)", vis)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                continue

            # ── Step 3: SlowFast Inference ────────────────────────────────────
            ring_list = list(depth_norm_ring)

            # Fast: last seq_len frames  [1, T, 1, 224, 224]
            depth_fast = torch.stack(ring_list[-args.seq_len:]).unsqueeze(0).to(device).half()

            # Slow: T_slow frames sampled every slow_stride from the slow_window
            slow_frames_list = ring_list[-slow_window:]
            slow_frames = [slow_frames_list[i * args.slow_stride]
                           for i in range(args.slow_seq_len)]
            depth_slow = torch.stack(slow_frames).unsqueeze(0).to(device).half()  # [1,T_slow,1,224,224]

            with torch.no_grad():
                cls_logits = cls_model(depth_fast, depth_slow)

            probs    = torch.softmax(cls_logits, dim=1)[0].cpu().numpy()
            raw_pred = int(cls_logits.argmax(dim=1).item())

            # Raw prediction -> directly used as final
            final_label = raw_pred
            pred_label  = LABEL_NAMES[final_label]
            pred_conf   = probs[raw_pred]

            # ── Visualization ─────────────────────────────────────────────────
            rgb_vis = cv2.resize(rgb_bgr, VIS_SIZE, interpolation=cv2.INTER_LINEAR)
            cv2.putText(rgb_vis, f"{pred_label} ({pred_conf:.2f})",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, LABEL_COLORS[final_label], 3)

            # Raw depth
            depth_u8  = np.clip(depth_raw_vis / 1.5, 0, 1)
            depth_vis = cv2.applyColorMap((depth_u8*255).astype(np.uint8), cv2.COLORMAP_JET)
            depth_vis = cv2.resize(depth_vis, VIS_SIZE, interpolation=cv2.INTER_LINEAR)
            cv2.putText(depth_vis, "Raw Depth", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

            # Reconstructed depth (before RANSAC)
            recon_vis = cv2.applyColorMap((recon_last*255).astype(np.uint8), cv2.COLORMAP_JET)
            recon_vis = cv2.resize(recon_vis, VIS_SIZE, interpolation=cv2.INTER_LINEAR)
            cv2.putText(recon_vis, "Recon Depth", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

            # FPS 계산
            fps_count += 1
            elapsed = time.time() - fps_time
            if elapsed >= 1.0:
                fps_display = fps_count / elapsed
                fps_count   = 0
                fps_time    = time.time()
            cv2.putText(rgb_vis, f"FPS: {fps_display:.1f}",
                        (10, VIS_SIZE[0]-15), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)

            # 1x3 grid: [RGB | Raw Depth | Recon Depth]
            combined = np.hstack([rgb_vis,  depth_vis, recon_vis])

            if RECORD:
                if marked_writer is None:
                    ch, cw, _ = combined.shape
                    marked_writer = cv2.VideoWriter(marked_video_path,
                                                    cv2.VideoWriter_fourcc(*'mp4v'), 30, (cw, ch))
                marked_writer.write(combined)

            log_file.write(f"{time.time()}\t{frame_idx-1}\t{pred_label}\n")
            log_file.flush()

            cv2.imshow("Live Test - SlowFast (Recon Only)", combined)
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
