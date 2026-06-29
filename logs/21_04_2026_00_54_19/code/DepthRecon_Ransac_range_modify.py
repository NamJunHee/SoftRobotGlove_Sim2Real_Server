import os
os.environ["CUDA_VISIBLE_DEVICES"] = "3"
import sys
import argparse
import cv2
import numpy as np
import torch
from sklearn.linear_model import RANSACRegressor
from tqdm import tqdm
import torchvision.transforms as transforms

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from models import *
from data_process.data_process_utils import array_to_tensor

# =====================================================================
# 1. RANSAC 전용 정규화 함수 (Original)
# =====================================================================
def table_relative_normalization(depth_map, fx, fy, cx, cy,
                                 max_depth=1.5,
                                 plane_threshold=0.015,
                                 above_plane_min=0.015):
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

    normal = np.array([a_coef, b_coef, -1.0])
    norm_len = np.linalg.norm(normal)

    # Calculate signed distance from the plane. Positive means closer to camera (higher from table)
    signed_dist = (a_coef * X + b_coef * Y - Z + c_coef) / norm_len

    # Adjust threshold to be very tight to the table to preserve thin objects
    above_plane_min = 0.005
    above = signed_dist > above_plane_min
    near_table = (signed_dist >= -0.05) & (signed_dist <= above_plane_min)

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

    
    # User Request: Keep table at a constant value, objects take relative values but with wider range
    table_constant_depth = 0.1 # Typical depth_recon table distance
    scale_factor = 3.6 # Optimal: Maps 25cm max object height to 1.0 boundary cleanly
    
    clean_depth_map = np.zeros_like(depth_map, dtype=np.float32)
    
    # 1. Objects: table_constant_depth + (relative_height * scale_factor)
    obj_depths = table_constant_depth + (signed_dist[above] * scale_factor)
    clean_depth_map[ys[above], xs[above]] = np.clip(obj_depths, 0.0, 1.0)
    
    # 2. Table: use fixed constant depth
    clean_depth_map[ys[near_table], xs[near_table]] = table_constant_depth

    # 3. Everything else (too far below table or noise) stays 0
    return clean_depth_map, above_mask, hand_center, hand_normal_dist


def load_recon_model(weight_path, device='cuda', tcn_blocks=[1,1,2,3,3], tcn_kernels=[3,3,3,3,3]):
    print(f"Loading Depth Reconstruction Model from {weight_path}")
    import torch.nn as nn

    model = UNetTCN_Full_Depth(tcn_blocks=tcn_blocks, tcn_kernel=tcn_kernels)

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
        skip = False
        for ex_dir in exclude_dirs:
            if ex_dir in root:
                skip = True
                break
        if skip:
            continue

        if 'images' in dirs and ('depth_stereo' in dirs or 'depth_png' in dirs):
            seq_dirs.append(root)
        elif 'rgb' in dirs and 'depth' in dirs:
            seq_dirs.append(root)

    if not seq_dirs:
        if os.path.isdir(os.path.join(base_dir, 'images')):
            seq_dirs.append(base_dir)

    return seq_dirs


# =====================================================================
# 2. Unified RANSAC Dataset: 모든 프레임을 개별적으로 처리하기 위한 데이터셋
# =====================================================================
class UnifiedRansacDataset(torch.utils.data.Dataset):
    def __init__(self, img_dir, depth_dir, valid_files, lstm_len=16, img_size=(224, 224)):
        self.img_dir = img_dir
        self.depth_dir = depth_dir
        self.valid_files = valid_files
        self.lstm_len = lstm_len
        self.img_size = img_size
        self.to_tensor = transforms.ToTensor()

    def __len__(self):
        return len(self.valid_files)

    def __getitem__(self, i):
        if i < self.lstm_len - 1:
            window_start = 0
            window_end = self.lstm_len
            output_idx_in_window = i
        else:
            window_start = i - (self.lstm_len - 1)
            window_end = i + 1
            output_idx_in_window = self.lstm_len - 1

        seq_rgb = []
        seq_depth = []

        for k in range(window_start, window_end):
            # Load RGB
            p_rgb = os.path.join(self.img_dir, self.valid_files[k])
            rgb_img = cv2.imread(p_rgb)
            if rgb_img is None:
                rgb_img = np.zeros((self.img_size[0], self.img_size[1], 3), dtype=np.uint8)
            else:
                rgb_img = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2RGB)
                rgb_img = cv2.resize(rgb_img, (self.img_size[1], self.img_size[0]))
            seq_rgb.append(self.to_tensor(rgb_img))

            # Load Depth
            name_only = os.path.splitext(self.valid_files[k])[0]
            p_depth = os.path.join(self.depth_dir, f"{name_only}.png")
            depth_img = cv2.imread(p_depth, cv2.IMREAD_ANYDEPTH)
            if depth_img is None:
                depth_img = np.zeros((self.img_size[1], self.img_size[0]), dtype=np.uint16)
            
            depth_normalized = (depth_img / 1000.0).astype(np.float32)
            depth_normalized = np.clip(depth_normalized, 0.0, 1.0)
            if depth_normalized.shape != (self.img_size[0], self.img_size[1]):
                depth_normalized = cv2.resize(depth_normalized, (self.img_size[1], self.img_size[0]), interpolation=cv2.INTER_NEAREST)
            seq_depth.append(array_to_tensor(depth_normalized).unsqueeze(0))

        # Pad if needed
        while len(seq_rgb) < self.lstm_len:
            seq_rgb.append(seq_rgb[-1])
            seq_depth.append(seq_depth[-1])

        return {
            'rgb_input': torch.stack(seq_rgb),
            'depth_input': torch.stack(seq_depth),
            'output_idx': output_idx_in_window,
            'frame_idx': i,
            'filename': os.path.splitext(self.valid_files[i])[0] + ".png"
        }


def extract_and_convert_dataset_recon(source_dir, model, device, intrinsics, save_base_dir=None, source_base_dir=None, img_size=(224, 224), lstm_len=16, batch_size=64):
    print("=" * 60)
    print(f"▶ 타겟 시퀀스: {source_dir} (Batch Size: {batch_size})")
    print("=" * 60)

    img_dir = os.path.join(source_dir, 'images')
    if not os.path.exists(img_dir):
        img_dir = os.path.join(source_dir, 'rgb')
        if not os.path.exists(img_dir):
            print(f"Images/rgb folder not found in {source_dir}")
            return

    # Detect depth directory
    depth_src_dir = os.path.join(source_dir, 'depth_stereo')
    if not os.path.exists(depth_src_dir):
        depth_src_dir = os.path.join(source_dir, 'depth_png')
        if not os.path.exists(depth_src_dir):
            print(f"No depth directory found in {source_dir}")
            return

    valid_files = sorted([f for f in os.listdir(img_dir) if f.endswith('.png') or f.endswith('.jpg')], key=lambda x: int(os.path.splitext(x)[0]))
    if not valid_files:
        return

    # Determine prefix dynamically based on the source depth directory
    prefix = "depth_stereo" if "depth_stereo" in depth_src_dir else "depth"

    # 저장 경로 설정: 각 시퀀스 폴더 내부의 동적 이름
    target_save_dir = os.path.join(source_dir, f"{prefix}_recon_ransac_range_modify")
    os.makedirs(target_save_dir, exist_ok=True)
    
    ransac_png_dir = target_save_dir
    recon_png_dir = os.path.join(target_save_dir, "recon_only")
    os.makedirs(recon_png_dir, exist_ok=True)

    # Dataloader 준비
    dataset = UnifiedRansacDataset(img_dir, depth_src_dir, valid_files, lstm_len, img_size)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=8, pin_memory=True)

    fx, fy, cx, cy = intrinsics
    scale_x, scale_y = img_size[1] / 640.0, img_size[0] / 480.0
    fx_s, fy_s, cx_s, cy_s = fx*scale_x, fy*scale_y, cx*scale_x, cy*scale_y
    
    print("\nStarting Reconstruction and RANSAC pipeline (Batched Pass)...")

    for batch in tqdm(dataloader, desc=os.path.basename(source_dir)):
        rgb_in = batch['rgb_input'].to(device)
        depth_in = batch['depth_input'].to(device)
        output_indices = batch['output_idx']
        filenames = batch['filename']

        with torch.no_grad():
            outputs = model(rgb_in, depth_in)
            recon_depth = outputs[0] if isinstance(outputs, (list, tuple)) else outputs

        # Batch 내의 각 결과를 순차적으로 처리
        for b in range(recon_depth.shape[0]):
            target_out_idx = output_indices[b]
            target_pred = recon_depth[b, target_out_idx, 0].cpu().numpy()
            fname_final = filenames[b]

            # 1. Save Recon PNG
            recon_uint16 = (np.clip(target_pred, 0.0, 1.0) * 1000.0).astype(np.uint16)
            cv2.imwrite(os.path.join(recon_png_dir, fname_final), recon_uint16)

            # 2. Save RANSAC PNG
            normalized, _, _, _ = table_relative_normalization(target_pred, fx_s, fy_s, cx_s, cy_s)
            normalized_uint16 = (normalized * 1000.0).astype(np.uint16)
            cv2.imwrite(os.path.join(ransac_png_dir, fname_final), normalized_uint16)

    # ── 전체 데이터 완료 후 비디오 생성 ──
    generate_videos(source_dir, img_dir, depth_src_dir, recon_png_dir, ransac_png_dir, img_size)


def generate_videos(video_save_dir, img_dir, depth_src_dir, recon_dir, ransac_dir, img_size):
    all_pngs = sorted([f for f in os.listdir(ransac_dir) if f.endswith('.png')], key=lambda x: int(os.path.splitext(x)[0]))
    if not all_pngs:
        return

    # Determine prefix dynamically to match the images
    prefix = "depth_stereo" if "depth_stereo" in depth_src_dir else "depth"

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    all_depth_path = os.path.join(video_save_dir, f"{prefix}.mp4")
    all_recon_path = os.path.join(video_save_dir, f"{prefix}_recon.mp4")
    all_ransac_path = os.path.join(video_save_dir, f"{prefix}_recon_ransac_range_modify.mp4")

    depth_writer = cv2.VideoWriter(all_depth_path, fourcc, 30.0, (img_size[1], img_size[0]))
    recon_writer = cv2.VideoWriter(all_recon_path, fourcc, 30.0, (img_size[1], img_size[0]))
    ransac_writer = cv2.VideoWriter(all_ransac_path, fourcc, 30.0, (img_size[1], img_size[0]))

    for png_name in tqdm(all_pngs, desc="Generating videos"):
        name_only = os.path.splitext(png_name)[0]

        # ── Raw Depth ──
        depth_file = os.path.join(depth_src_dir, f"{name_only}.png")
        if os.path.exists(depth_file):
            raw = cv2.imread(depth_file, cv2.IMREAD_ANYDEPTH)
            raw_float = (raw / 1000.0).astype(np.float32)
            raw_resized = cv2.resize(raw_float, (img_size[1], img_size[0]), interpolation=cv2.INTER_NEAREST)
            raw_vis = (np.clip(raw_resized, 0.0, 1.0) * 255).astype(np.uint8)
            raw_color = cv2.applyColorMap(raw_vis, cv2.COLORMAP_JET)
            raw_color[raw_resized <= 0] = [0, 0, 0]
            depth_writer.write(raw_color)
        else:
            depth_writer.write(np.zeros((img_size[0], img_size[1], 3), dtype=np.uint8))

        # ── Depth Recon ──
        recon_file = os.path.join(recon_dir, png_name)
        if os.path.exists(recon_file):
            recon_img = cv2.imread(recon_file, cv2.IMREAD_ANYDEPTH)
            recon_float = (recon_img / 1000.0).astype(np.float32)
            recon_vis = (np.clip(recon_float, 0.0, 1.0) * 255).astype(np.uint8)
            recon_color = cv2.applyColorMap(recon_vis, cv2.COLORMAP_JET)
            recon_color[recon_img == 0] = [0, 0, 0]
            recon_writer.write(recon_color)
        else:
            recon_writer.write(np.zeros((img_size[0], img_size[1], 3), dtype=np.uint8))

        # ── RANSAC ──
        ransac_img = cv2.imread(os.path.join(ransac_dir, png_name), cv2.IMREAD_ANYDEPTH)
        if ransac_img is not None:
            ransac_float = (ransac_img / 1000.0).astype(np.float32)
            ransac_vis = (np.clip(ransac_float, 0.0, 1.0) * 255).astype(np.uint8)
            ransac_color = cv2.applyColorMap(ransac_vis, cv2.COLORMAP_JET)
            ransac_color[ransac_img == 0] = [0, 0, 0]
            ransac_writer.write(ransac_color)
        else:
            ransac_writer.write(np.zeros((img_size[0], img_size[1], 3), dtype=np.uint8))

    depth_writer.release()
    recon_writer.release()
    ransac_writer.release()
    print(f"✔️ Videos generated in {video_save_dir}")


def extract_raw_ransac_only(source_dir, intrinsics, img_size=(224, 224)):
    print("=" * 60)
    print(f"▶ 타겟 시퀀스 (Raw RANSAC): {source_dir}")
    print("=" * 60)

    # depth_png 폴더에서 원본 데이터 로드
    depth_src_dir = os.path.join(source_dir, 'depth_png')
    if not os.path.exists(depth_src_dir):
        print(f"No depth_png directory found in {source_dir}")
        return

    valid_files = sorted([f for f in os.listdir(depth_src_dir) if f.endswith('.png')], key=lambda x: int(os.path.splitext(x)[0]))
    if not valid_files:
        print(f"No PNG files found in {depth_src_dir}")
        return

    # 저장 경로 설정
    target_save_dir = os.path.join(source_dir, "depth_png_ransac")
    os.makedirs(target_save_dir, exist_ok=True)

    fx, fy, cx, cy = intrinsics
    scale_x, scale_y = img_size[1] / 640.0, img_size[0] / 480.0
    fx_s, fy_s, cx_s, cy_s = fx*scale_x, fy*scale_y, cx*scale_x, cy*scale_y

    # Video creation
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_path = os.path.join(source_dir, "depth_png_ransac.mp4")
    video_writer = cv2.VideoWriter(video_path, fourcc, 30.0, (img_size[1], img_size[0]))

    for fname in tqdm(valid_files, desc="Raw RANSAC Process"):
        p_depth = os.path.join(depth_src_dir, fname)
        depth_img = cv2.imread(p_depth, cv2.IMREAD_ANYDEPTH)
        if depth_img is None:
            continue
        
        # 16비트 데이터를 0.0 ~ 1.0 (미터)로 변환
        depth_float = (depth_img / 1000.0).astype(np.float32)
        if depth_float.shape != (img_size[0], img_size[1]):
             depth_float = cv2.resize(depth_float, (img_size[1], img_size[0]), interpolation=cv2.INTER_NEAREST)

        # RANSAC 정규화 적용
        normalized, _, _, _ = table_relative_normalization(depth_float, fx_s, fy_s, cx_s, cy_s)
        
        # uint16으로 변환하여 저장
        normalized_uint16 = (normalized * 1000.0).astype(np.uint16)
        cv2.imwrite(os.path.join(target_save_dir, fname), normalized_uint16)

        # 시각화 프레임 기록
        vis_frame = (np.clip(normalized, 0, 1) * 255).astype(np.uint8)
        color_vis = cv2.applyColorMap(vis_frame, cv2.COLORMAP_JET)
        color_vis[depth_float == 0] = [0, 0, 0] # 허공은 검은색
        video_writer.write(color_vis)

    video_writer.release()
    print(f"✔️ Raw RANSAC completed. Files: {target_save_dir}, Video: {video_path}")


def extract_raw_recon_only(source_dir, model, device, img_size=(224, 224), lstm_len=16, batch_size=32):
    """
    Recon 모델만 적용 (RANSAC 없음).
    depth_stereo (없으면 depth_png) + images 로 RGB+Depth를 불러와 재구성한 뒤
    depth_stereo_recon 폴더에 uint16 PNG로 저장합니다.
    """
    print("=" * 60)
    print(f"▶ 타겟 시퀀스 (Raw Recon): {source_dir}")
    print("=" * 60)

    img_dir = os.path.join(source_dir, 'images')
    if not os.path.exists(img_dir):
        img_dir = os.path.join(source_dir, 'rgb')
        if not os.path.exists(img_dir):
            print(f"No images/rgb directory found in {source_dir}")
            return

    depth_src_dir = os.path.join(source_dir, 'depth_stereo')
    if not os.path.exists(depth_src_dir):
        depth_src_dir = os.path.join(source_dir, 'depth_png')
        if not os.path.exists(depth_src_dir):
            print(f"No depth directory found in {source_dir}")
            return

    valid_files = sorted(
        [f for f in os.listdir(img_dir) if f.endswith('.png') or f.endswith('.jpg')],
        key=lambda x: int(os.path.splitext(x)[0])
    )
    if not valid_files:
        print(f"No image files found in {img_dir}")
        return

    # 저장 경로
    target_save_dir = os.path.join(source_dir, "depth_recon")
    os.makedirs(target_save_dir, exist_ok=True)

    # DataLoader
    dataset = UnifiedRansacDataset(img_dir, depth_src_dir, valid_files, lstm_len, img_size)
    dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=8, pin_memory=True
    )

    # Video
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_path = os.path.join(source_dir, "depth_recon.mp4")
    video_writer = cv2.VideoWriter(video_path, fourcc, 30.0, (img_size[1], img_size[0]))

    print("\nStarting Reconstruction pipeline (Batched Pass, no RANSAC)...")
    for batch in tqdm(dataloader, desc=os.path.basename(source_dir)):
        rgb_in = batch['rgb_input'].to(device)
        depth_in = batch['depth_input'].to(device)
        output_indices = batch['output_idx']
        filenames = batch['filename']

        with torch.no_grad():
            outputs = model(rgb_in, depth_in)
            recon_depth = outputs[0] if isinstance(outputs, (list, tuple)) else outputs

        for b in range(recon_depth.shape[0]):
            target_out_idx = output_indices[b]
            target_pred = recon_depth[b, target_out_idx, 0].cpu().numpy()  # [H, W]
            fname_final = filenames[b]

            # uint16 PNG 저장 (1000 scale = mm 단위처럼 처리)
            recon_uint16 = (np.clip(target_pred, 0.0, 1.0) * 1000.0).astype(np.uint16)
            cv2.imwrite(os.path.join(target_save_dir, fname_final), recon_uint16)

            # 시각화 프레임 기록
            vis_frame = (np.clip(target_pred, 0.0, 1.0) * 255).astype(np.uint8)
            color_vis = cv2.applyColorMap(vis_frame, cv2.COLORMAP_JET)
            color_vis[recon_uint16 == 0] = [0, 0, 0]
            video_writer.write(color_vis)

    video_writer.release()
    print(f"✔️ Raw Recon completed. Files: {target_save_dir}, Video: {video_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Unified Depth Recon and RANSAC pipeline")

    # parser.add_argument('--base_dir', type=str, default='/mnt/RobustIntentionData230511/intention_data_noisy_trials', help="Base directory containing multiple sequences")
    # parser.add_argument('--save_dir', type=str, default='/mnt/RobustIntentionData230511/intention_data_noisy_trials', help="Directory to save reconstructed results")
    
    # TARGET_SEQUENCES = [
    #     # "1_trials",
    #     "2_trials",
    #     "3_trials",
    #     "4_trials",
    #     "5_trials",
    #     "6_trials",
    #     "7_trials",
    #     "8_trials",
    #     "9_trials",
    #     "10_trials",
    #     "11_trials_gloves",
    #     "12_trials_gloves",
    #     "13_trials_gloves",
    #     "2025-11-11_11-44-20",
    #     "2025-11-11_18-32-32",
    #     "2025-11-11_20-31-21",
    #     "2025-11-12_02-12-25",
    #     "2025-11-12_09-07-34",
    #     "2025-11-12_23-56-48",
    #     "2025-11-20_21-43-18_large4",
    #     "2025-11-21_15-08-46_large5",
    #     "2025-11-22_00-14-49_large6",
    # ]

    # parser.add_argument('--base_dir', type=str, default='/mnt/RobustIntentionData230511/real_intention_data', help="Base directory containing multiple sequences")
    # parser.add_argument('--save_dir', type=str, default='/mnt/RobustIntentionData230511/real_intention_data', help="Directory to save reconstructed results")
    
    # TARGET_SEQUENCES = [
    #     "gloves",
    #     "multi_objs",
    #     "single_obj"
    # ]

    parser.add_argument('--base_dir', type=str, default='/mnt/RobustIntentionData230511/real_intention_data/0219_train_data', help="Base directory containing multiple sequences")
    parser.add_argument('--save_dir', type=str, default='/mnt/RobustIntentionData230511/real_intention_data/0219_train_data', help="Directory to save reconstructed results")
    
    TARGET_SEQUENCES = [
        "2026_02_19_12_23_21",
        "2026_02_19_16_45_18",
    ]

    parser.add_argument('--raw_ransac', action='store_true', help="Perform RANSAC only on original depth_png without Recon model")
    parser.add_argument('--raw_recon', action='store_true', help="Perform Recon model only (no RANSAC) on depth_stereo/depth_png + images")

    parser.add_argument('--exclude', type=str, nargs='*', default=[], help="Subdirectories to exclude")
    parser.add_argument('--weight_path', type=str, default='/home/junhee/Sim2Real_Intentions/best_model_log/depth_recon_weight/6.pt', help='Recon model weight path')
    parser.add_argument('--tcn_blocks', type=int, nargs='+', default=[1,1,2,3,3], help='TCN blocks for model')
    parser.add_argument('--tcn_kernels', type=int, nargs='+', default=[3,3,3,3,3], help='TCN kernels for model')
    parser.add_argument('--lstm_len', type=int, default=16, help='Length of sequence window')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size (usually 1 for unified windowing)')
    
    args = parser.parse_args()

    BASE_DIR = args.base_dir
    WEIGHT_PATH = args.weight_path
    CAMERA_INTRINSICS = (614.4547729492188, 614.424072265625, 320.8232421875, 238.2693634033203)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    if not args.raw_ransac:
        model = load_recon_model(WEIGHT_PATH, device, tcn_blocks=args.tcn_blocks, tcn_kernels=args.tcn_kernels)

    seq_dirs = []
    for seq in TARGET_SEQUENCES:
        full_path = os.path.join(BASE_DIR, seq)
        if not os.path.exists(full_path):
            print(f"Warning: {full_path} does not exist, skipping.")
            continue
        found = get_all_sequence_dirs(full_path, exclude_dirs=args.exclude)
        seq_dirs.extend(found)

    print(f"Found {len(seq_dirs)} sequence directories to process")

    for seq_dir in seq_dirs:
        if args.raw_ransac:
            extract_raw_ransac_only(
                source_dir=seq_dir,
                intrinsics=CAMERA_INTRINSICS,
                img_size=(224, 224)
            )
        elif args.raw_recon:
            extract_raw_recon_only(
                source_dir=seq_dir,
                model=model,
                device=device,
                img_size=(224, 224),
                lstm_len=args.lstm_len,
                batch_size=args.batch_size
            )
        else:
            extract_and_convert_dataset_recon(
                source_dir=seq_dir,
                model=model,
                device=device,
                intrinsics=CAMERA_INTRINSICS,
                save_base_dir=args.save_dir,
                source_base_dir=BASE_DIR,
                img_size=(224, 224),
                lstm_len=args.lstm_len,
                batch_size=args.batch_size
            )