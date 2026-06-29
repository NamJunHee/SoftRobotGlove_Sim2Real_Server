import torch
import cv2
import numpy as np
import pyrealsense2 as rs
import argparse
import torchvision.transforms as transforms
from collections import deque
from datetime import datetime
import time
from sklearn.linear_model import RANSACRegressor

from models.unet_tcn import UNetTCN_Full_Depth_UNetTCN


def table_relative_normalization(depth_map, fx, fy, cx, cy,
                                  max_depth=1.0,
                                  plane_threshold=0.01,
                                  above_plane_min=0.02,
                                  physical_range=0.15):
    """
    Depth (meters) -> table-relative normal distance [0,1].
    Uses camera intrinsics to compute 3D points, fits a plane via RANSAC,
    then computes true perpendicular distance from each point to the plane.

    Returns (normalized, above_mask, hand_center, hand_normal_dist).
    hand_normal_dist: normal distance (meters) at hand center, None if no hand.
    """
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
    points = np.column_stack([X, Y, Z])  # (N, 3)

    # RANSAC plane fit in 3D: aX + bY + cZ + d = 0
    # Use SVD on inlier selection via RANSAC
    # First, fit z = f(X, Y) with RANSAC, then convert to plane normal
    XY = np.column_stack([X, Y])
    ransac = RANSACRegressor(residual_threshold=plane_threshold,
                             random_state=0)
    ransac.fit(XY, Z)

    # Plane: Z = a*X + b*Y + c  =>  a*X + b*Y - Z + c = 0
    # Normal = (a, b, -1) / ||(a, b, -1)||
    a_coef = ransac.estimator_.coef_[0]
    b_coef = ransac.estimator_.coef_[1]
    c_coef = ransac.estimator_.intercept_
    normal = np.array([a_coef, b_coef, -1.0])
    norm_len = np.linalg.norm(normal)
    normal_unit = normal / norm_len  # unit normal

    # Signed normal distance: positive = above table (closer to camera)
    # dist = (a*X + b*Y - Z + c) / ||(a, b, -1)||
    # Since normal points away from camera (Z component is -1),
    # points above table have Z < plane_Z, so dist > 0
    signed_dist = (a_coef * X + b_coef * Y - Z + c_coef) / norm_len
    # Flip sign: we want above-table = positive
    # If camera looks down, points above table have smaller Z -> signed_dist > 0
    # Check: table inliers should have dist ≈ 0

    # Above-plane extraction using normal distance
    above = signed_dist > above_plane_min
    above_mask = np.zeros_like(depth_map, dtype=np.uint8)
    above_mask[ys[above], xs[above]] = 255

    # Connected component -> hand center
    hand_center = None
    hand_normal_dist = None
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        above_mask, connectivity=8
    )
    # Build full signed distance map first (vectorized)
    normal_dist_map = np.zeros_like(depth_map, dtype=np.float32)
    normal_dist_map[ys, xs] = signed_dist

    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        valid = areas > 500
        if valid.any():
            largest = np.argmax(areas * valid) + 1
            hand_center = tuple(int(v) for v in centroids[largest])
            # Mean normal distance from the pre-built map (vectorized)
            hand_mask = (labels == largest)
            hand_vals = normal_dist_map[hand_mask]
            hand_vals = hand_vals[hand_vals != 0]
            if len(hand_vals) > 0:
                hand_normal_dist = float(np.mean(hand_vals))

    # Clip and normalize to [0, 1]
    normal_dist_map = np.clip(normal_dist_map, -above_plane_min, physical_range)
    normalized = (normal_dist_map + above_plane_min) / (physical_range + above_plane_min)
    normalized[depth_map <= 0] = 0

    return normalized, above_mask, hand_center, hand_normal_dist


LABEL_NAMES = ['None', 'Grasp', 'Release']
LABEL_COLORS = [(200, 200, 200), (0, 255, 0), (0, 0, 255)]  # BGR
IMG_SIZE = (224, 224)
VIS_SIZE = (480, 480)  # Display size per panel
SEQ_LEN = 16


SERIAL_NUMBER = '745412070814'


def build_realsense_pipeline():
    """Configure RealSense D435: RGB + Depth aligned, no hole filling."""
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_device(SERIAL_NUMBER)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    profile = pipeline.start(config)

    # Align depth to color frame
    align = rs.align(rs.stream.color)

    # Get depth scale (meters per unit)
    depth_sensor = profile.get_device().first_depth_sensor()
    depth_scale = depth_sensor.get_depth_scale()
    print(f"Depth scale: {depth_scale}")

    # Get color intrinsics (depth is aligned to color)
    color_profile = profile.get_stream(rs.stream.color)
    intrinsics = color_profile.as_video_stream_profile().get_intrinsics()
    print(f"Intrinsics: fx={intrinsics.fx:.1f}, fy={intrinsics.fy:.1f}, "
          f"cx={intrinsics.ppx:.1f}, cy={intrinsics.ppy:.1f}")

    return pipeline, align, depth_scale, intrinsics


def process_frame(color_frame, depth_frame, depth_scale):
    """Convert RealSense frames to preprocessed tensors."""
    # Color: BGR -> RGB, resize, ToTensor (scales to [0,1])
    rgb_img = np.asanyarray(color_frame.get_data())
    rgb_img = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2RGB)
    if rgb_img.shape[:2] != IMG_SIZE:
        rgb_img = cv2.resize(rgb_img, (IMG_SIZE[1], IMG_SIZE[0]), interpolation=cv2.INTER_NEAREST)
    rgb_tensor = transforms.ToTensor()(rgb_img)  # [3, H, W]

    # Depth: raw uint16 -> meters, clip to [0, 1]
    depth_img = np.asanyarray(depth_frame.get_data()).astype(np.float32)
    depth_img = depth_img * depth_scale  # to meters
    depth_img = np.clip(depth_img, 0.0, 1.0)
    if depth_img.shape[:2] != IMG_SIZE:
        depth_img = cv2.resize(depth_img, (IMG_SIZE[1], IMG_SIZE[0]), interpolation=cv2.INTER_NEAREST)
    depth_tensor = torch.from_numpy(depth_img).float().unsqueeze(0)  # [1, H, W]

    return rgb_tensor, depth_tensor, rgb_img, depth_img


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', type=str, default='0')
    parser.add_argument('--weight', type=str, default='./weight/37.pt')
    parser.add_argument('--seq_len', type=int, default=SEQ_LEN)
    args = parser.parse_args()

    import os
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    # Create date-based output directory for this run
    run_timestamp = datetime.now().strftime('%Y_%m_%d_%H_%M_%S')
    data_out_dir = os.path.join('./data_out', run_timestamp)
    os.makedirs(os.path.join(data_out_dir, 't_cam2_depth'), exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load model
    tcn_blocks = [1, 1, 2, 3, 3]
    tcn_kernel = [3, 3, 3]
    model = UNetTCN_Full_Depth_UNetTCN(tcn_blocks=tcn_blocks, tcn_kernel=tcn_kernel)
    model.load_state_dict(torch.load(args.weight, map_location=device))
    model.to(device)
    model.eval()
    print(f"Model loaded from {args.weight}")

    # Start RealSense
    pipeline, align, depth_scale, intrinsics = build_realsense_pipeline()
    # Scale intrinsics from 640x480 to IMG_SIZE (224x224)
    scale_x = IMG_SIZE[1] / 640.0
    scale_y = IMG_SIZE[0] / 480.0
    fx = intrinsics.fx * scale_x
    fy = intrinsics.fy * scale_y
    cx = intrinsics.ppx * scale_x
    cy = intrinsics.ppy * scale_y
    print(f"Scaled intrinsics: fx={fx:.1f}, fy={fy:.1f}, cx={cx:.1f}, cy={cy:.1f}")
    print("RealSense D435 started. Press 'q' to quit.")

    # Frame buffers
    rgb_buffer = deque(maxlen=args.seq_len)
    depth_buffer = deque(maxlen=args.seq_len)
    frame_idx = 0

    # Majority voting window + transition rule
    mv_window = deque(maxlen=5)
    prev_final_label = None

    # FPS counter
    fps_time = time.time()
    fps_count = 0
    fps_display = 0.0

    # Video writers (lazy init)
    rgb_writer = None
    marked_writer = None
    rgb_video_path = os.path.join(data_out_dir, 't_cam2_rgb.mp4')
    marked_video_path = os.path.join(data_out_dir, 't_cam2_rgb_marked.mp4')

    # Log file
    log_file = open(os.path.join(data_out_dir, 'log.txt'), 'w')

    try:
        while True:
            frames = pipeline.wait_for_frames()
            aligned = align.process(frames)

            color_frame = aligned.get_color_frame()
            depth_frame = aligned.get_depth_frame()
            if not color_frame or not depth_frame:
                continue

            # Save raw frames
            rgb_raw = np.asanyarray(color_frame.get_data())  # BGR uint8
            depth_raw = np.asanyarray(depth_frame.get_data())  # uint16 (mm)

            # Depth: save as PNG
            cv2.imwrite(os.path.join(data_out_dir, 't_cam2_depth', f'{frame_idx}.png'), depth_raw)

            # RGB: write to mp4 video
            if rgb_writer is None:
                rh, rw = rgb_raw.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                rgb_writer = cv2.VideoWriter(rgb_video_path, fourcc, 30, (rw, rh))
            rgb_writer.write(rgb_raw)

            frame_idx += 1

            rgb_tensor, depth_tensor, rgb_vis, depth_vis = process_frame(
                color_frame, depth_frame, depth_scale
            )

            rgb_buffer.append(rgb_tensor)
            depth_buffer.append(depth_tensor)

            # Log every frame (None while buffering)
            if len(rgb_buffer) < args.seq_len:
                log_file.write(f"{time.time()}\t{frame_idx - 1}\tNone\n")
                log_file.flush()

            # Need full sequence to run inference
            if len(rgb_buffer) < args.seq_len:
                vis = cv2.cvtColor(rgb_vis, cv2.COLOR_RGB2BGR)
                vis = cv2.resize(vis, VIS_SIZE, interpolation=cv2.INTER_LINEAR)
                cv2.putText(vis, f"Buffering... {len(rgb_buffer)}/{args.seq_len}",
                            (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
                cv2.imshow("Live Test (RANSAC)", vis)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                continue

            # Build input tensors: [1, T, C, H, W]
            rgb_input = torch.stack(list(rgb_buffer)).unsqueeze(0).to(device)
            depth_input = torch.stack(list(depth_buffer)).unsqueeze(0).to(device)

            with torch.no_grad():
                recon_depth, _, _, _, cls_logits = model(rgb_input, depth_input)

            # Parse prediction with majority voting + transition rule
            probs = torch.softmax(cls_logits, dim=1)[0].cpu().numpy()
            raw_pred = int(cls_logits.argmax(dim=1).item())

            # Majority voting (window size = 5)
            mv_window.append(raw_pred)
            counts = np.bincount(list(mv_window), minlength=3)
            mv_label = int(counts.argmax())

            # Transition rule: Grasp(1) <-> Release(2) direct jump forbidden
            if prev_final_label is None:
                final_label = mv_label
            elif prev_final_label == 1 and mv_label == 2:
                final_label = 1  # must go through None first
            elif prev_final_label == 2 and mv_label == 1:
                final_label = 2  # must go through None first
            else:
                final_label = mv_label
            prev_final_label = final_label

            pred_label = LABEL_NAMES[final_label]
            pred_conf = probs[raw_pred]

            # --- Reconstructed depth (last frame, meters [0,1]) ---
            if recon_depth.dim() == 5:
                recon_last = recon_depth[0, -1, 0].cpu().numpy()
            else:
                recon_last = recon_depth[0, 0].cpu().numpy()
            recon_last = np.clip(recon_last, 0.0, 1.0)

            # --- Table-relative normalization on reconstructed depth ---
            norm_depth, above_mask, hand_center, hand_z = table_relative_normalization(
                recon_last, fx, fy, cx, cy
            )

            # === Visualization ===
            # Row 1: RGB (with pred) | Input Depth | Recon Depth
            # Row 2: Normalized Depth | Above-plane Mask | (info panel)

            # Recon depth colormap
            recon_vis = (recon_last * 255).astype(np.uint8)
            recon_vis = cv2.applyColorMap(recon_vis, cv2.COLORMAP_JET)
            recon_vis = cv2.resize(recon_vis, VIS_SIZE, interpolation=cv2.INTER_LINEAR)

            # Input depth colormap
            depth_vis_frame = (depth_vis * 255).astype(np.uint8)
            depth_vis_frame = cv2.applyColorMap(depth_vis_frame, cv2.COLORMAP_JET)
            depth_vis_frame = cv2.resize(depth_vis_frame, VIS_SIZE, interpolation=cv2.INTER_LINEAR)

            # RGB with predictions
            rgb_vis_bgr = cv2.cvtColor(rgb_vis, cv2.COLOR_RGB2BGR)
            rgb_vis_bgr = cv2.resize(rgb_vis_bgr, VIS_SIZE, interpolation=cv2.INTER_LINEAR)
            raw_label_name = LABEL_NAMES[raw_pred]
            cv2.putText(rgb_vis_bgr, f"Raw: {raw_label_name} ({pred_conf:.2f})",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, LABEL_COLORS[raw_pred], 2)
            color = LABEL_COLORS[final_label]
            cv2.putText(rgb_vis_bgr, f"Final: {pred_label}",
                        (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)

            # Normalized depth colormap
            norm_vis = (norm_depth * 255).astype(np.uint8)
            norm_vis = cv2.applyColorMap(norm_vis, cv2.COLORMAP_JET)
            norm_vis = cv2.resize(norm_vis, VIS_SIZE, interpolation=cv2.INTER_LINEAR)
            cv2.putText(norm_vis, "Table-Relative",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            # Above-plane mask (green overlay on grayscale recon)
            mask_resized = cv2.resize(above_mask, VIS_SIZE, interpolation=cv2.INTER_NEAREST)
            mask_vis = np.zeros((*VIS_SIZE, 3), dtype=np.uint8)
            # Show recon as grayscale background
            recon_gray = cv2.resize((recon_last * 255).astype(np.uint8), VIS_SIZE, interpolation=cv2.INTER_LINEAR)
            mask_vis[:, :, 0] = recon_gray
            mask_vis[:, :, 1] = recon_gray
            mask_vis[:, :, 2] = recon_gray
            # Green overlay for above-plane
            mask_vis[mask_resized > 0] = [0, 255, 0]
            # Draw hand center
            if hand_center is not None:
                # Scale hand_center from IMG_SIZE to VIS_SIZE
                hx = int(hand_center[0] * VIS_SIZE[1] / IMG_SIZE[1])
                hy = int(hand_center[1] * VIS_SIZE[0] / IMG_SIZE[0])
                cv2.circle(mask_vis, (hx, hy), 10, (0, 0, 255), -1)
                cv2.putText(mask_vis, "Hand", (hx + 15, hy + 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            cv2.putText(mask_vis, "Above-Plane Mask",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            # Info panel: hand center z normal distance
            info_panel = np.zeros((*VIS_SIZE, 3), dtype=np.uint8)
            cv2.putText(info_panel, "Hand Z (Normal Dist)",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            if hand_z is not None:
                z_cm = hand_z * 100  # meters -> cm
                # Normalized value [0,1] for bar
                z_norm = np.clip(hand_z / 0.15, 0.0, 1.0)

                # Numeric values
                cv2.putText(info_panel, f"{z_cm:.1f} cm",
                            (30, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0, 255, 255), 3)
                cv2.putText(info_panel, f"norm: {z_norm:.3f}",
                            (30, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)

                # Vertical bar gauge
                bar_x = 400
                bar_w = 40
                bar_top = 60
                bar_bot = 440
                bar_h = bar_bot - bar_top
                # Background bar
                cv2.rectangle(info_panel, (bar_x, bar_top), (bar_x + bar_w, bar_bot),
                              (60, 60, 60), -1)
                # Fill bar (bottom to top)
                fill_h = int(bar_h * z_norm)
                fill_top = bar_bot - fill_h
                # Color: blue(low) -> green(mid) -> red(high)
                if z_norm < 0.5:
                    bar_color = (255, int(255 * z_norm * 2), 0)  # blue->green
                else:
                    bar_color = (0, int(255 * (1 - z_norm) * 2), 255)  # green->red
                cv2.rectangle(info_panel, (bar_x, fill_top), (bar_x + bar_w, bar_bot),
                              bar_color, -1)
                # Scale labels
                cv2.putText(info_panel, "15cm", (bar_x - 5, bar_top - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
                cv2.putText(info_panel, "0cm", (bar_x - 5, bar_bot + 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
                # Marker line at current value
                cv2.line(info_panel, (bar_x - 5, fill_top), (bar_x + bar_w + 5, fill_top),
                         (255, 255, 255), 2)
            else:
                cv2.putText(info_panel, "No hand detected",
                            (30, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 100, 100), 2)

            # FPS calculation
            fps_count += 1
            elapsed = time.time() - fps_time
            if elapsed >= 1.0:
                fps_display = fps_count / elapsed
                fps_count = 0
                fps_time = time.time()
            cv2.putText(rgb_vis_bgr, f"FPS: {fps_display:.1f}",
                        (10, VIS_SIZE[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            # Combine: 2 rows x 3 cols
            row1 = np.hstack([rgb_vis_bgr, depth_vis_frame, recon_vis])
            row2 = np.hstack([norm_vis, mask_vis, info_panel])
            combined = np.vstack([row1, row2])

            # Save marked RGB to mp4
            if marked_writer is None:
                ch, cw, _ = combined.shape
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                marked_writer = cv2.VideoWriter(marked_video_path, fourcc, 30, (cw, ch))
            marked_writer.write(combined)

            # Write log
            log_file.write(f"{time.time()}\t{frame_idx - 1}\t{pred_label}\n")
            log_file.flush()

            cv2.imshow("Live Test (RANSAC)", combined)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        if rgb_writer is not None:
            rgb_writer.release()
            print(f"Saved raw RGB video to: {rgb_video_path}")
        if marked_writer is not None:
            marked_writer.release()
            print(f"Saved marked video to: {marked_video_path}")
        log_file.close()
        print(f"Saved log to: {os.path.join(data_out_dir, 'log.txt')}")
        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
