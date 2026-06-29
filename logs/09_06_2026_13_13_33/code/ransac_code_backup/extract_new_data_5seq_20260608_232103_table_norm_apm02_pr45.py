import os
import multiprocessing as mp
import sys
import argparse
import cv2
import numpy as np
import torch
from sklearn.linear_model import RANSACRegressor
from tqdm import tqdm
import torchvision.transforms as transforms
from datetime import datetime

SESSION_TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from models import *
from data_process.data_process_utils import array_to_tensor

# =====================================================================
# RANSAC 파라미터 (값을 바꾸려면 여기서만 수정)
# =====================================================================
RANSAC_ABOVE_PLANE_MIN = 0.02   # 테이블 위 최소 높이 (m): 이하는 테이블 노이즈로 제거
RANSAC_PHYSICAL_RANGE  = 0.45   # 정규화 상한 높이 (m): 이 높이 = 정규화값 1.0
MIN_AREA               = 200    # CC 필터 최소 픽셀 수. 이 미만 덩어리는 노이즈로 제거
RANSAC_BASE_MODE       = "table" # "camera" or "table"
RANSAC_APPLY_NORM      = True   # 비례 정규화(0~1) 적용 여부: True or False

def table_relative_normalization(depth_map, fx, fy, cx, cy,
                                 max_depth=1.0,
                                 plane_threshold=0.01,
                                 above_plane_min=RANSAC_ABOVE_PLANE_MIN,
                                 physical_range=RANSAC_PHYSICAL_RANGE,
                                 min_area=MIN_AREA,
                                 base_mode=RANSAC_BASE_MODE,           # "camera" or "table"
                                 apply_normalization=RANSAC_APPLY_NORM):   # True or False
    """
    above_plane_min: 테이블 면 기준 이 높이 이상만 물체로 판정 (CC 1차 필터 기준)
                     낮을수록 테이블 면 노이즈가 많이 남음, 높을수록 낮은 물체가 잘릴 수 있음
                     권장 탐색 범위: 0.01 ~ 0.03
    physical_range:  정규화 상한 높이. 이 높이 = 정규화값 1.0
                     낮을수록 손/물체 높이 분해능 증가, 높을수록 높은 물체도 포함
                     권장 탐색 범위: 0.10 ~ 0.30
    min_area:        CC 필터 최소 픽셀 수. 이 미만 덩어리는 노이즈로 제거
                     낮을수록 작은 물체 보존, 높을수록 노이즈 제거 강도 증가
                     권장 탐색 범위: 100 ~ 500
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
 
    normal = np.array([a_coef, b_coef, -1.0])
    norm_len = np.linalg.norm(normal)
 
    signed_dist = (a_coef * X + b_coef * Y - Z + c_coef) / norm_len
 
    # 2. above_plane_min 기준으로 1차 마스크
    above = signed_dist > above_plane_min
    raw_mask = np.zeros_like(depth_map, dtype=np.uint8)
    raw_mask[ys[above], xs[above]] = 255
 
    hand_center = None
    hand_normal_dist = None
 
    # 3. Connected Components로 테이블 잔여 노이즈(파란 점들) 공간적 제거
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        raw_mask, connectivity=8
    )
 
    clean_mask = np.zeros_like(depth_map, dtype=np.bool_)
 
    # 500 픽셀 이상인 덩어리(손, 큰 물체 등)만 다 살리기
    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        valid_labels = np.where(areas > min_area)[0] + 1
        for label in valid_labels:
            clean_mask[labels == label] = True
 
        if len(valid_labels) > 0:
            largest = np.argmax(areas) + 1
            hand_center = tuple(int(v) for v in centroids[largest])
            hand_mask = (labels == largest)
            normal_dist_map_tmp = np.zeros_like(depth_map, dtype=np.float32)
            normal_dist_map_tmp[ys, xs] = signed_dist
            hand_vals = normal_dist_map_tmp[hand_mask]
            hand_vals = hand_vals[hand_vals != 0]
            if len(hand_vals) > 0:
                hand_normal_dist = float(np.mean(hand_vals))
    
    # === 도메인 변환 방식 선택 (Camera vs Table) ===
    h, w = depth_map.shape
    u_grid, v_grid = np.meshgrid(np.arange(w), np.arange(h))
    denom_actual = 1.0 - a_coef * (u_grid - cx) / fx - b_coef * (v_grid - cy) / fy
    denom_actual = np.where(np.abs(denom_actual) < 1e-6, 1e-6, denom_actual)
    Z_actual_map = c_coef / denom_actual
    
    # ====================================================================
    # 3. 텐서 합성 (Mode Selection)
    # ====================================================================
    corrected = np.zeros_like(depth_map, dtype=np.float32)

    if base_mode == "camera":
        # === Simple Masking : 보라색 그래프 방식 (보정 없음) ===
        # RANSAC으로 배경만 찾아내서 0으로 지우고, 물체는 원본 Depth값 유지
        corrected[clean_mask] = depth_map[clean_mask]
        corrected[~clean_mask] = 0.0
            
    elif base_mode == "table":
        # === 테이블 기준 수직 높이 측정 (RANSAC 평면 법선 방향 수직 거리) ===
        # signed_dist: RANSAC 평면에서 각 3D점까지의 수직(법선) 방향 거리
        # Z_actual_map - depth_map(Z축 방향 차이)보다 기하학적으로 정확한 "순수 높이"
        normal_dist_map = np.zeros_like(depth_map, dtype=np.float32)
        normal_dist_map[ys, xs] = signed_dist
        corrected[clean_mask] = normal_dist_map[clean_mask]
        corrected[~clean_mask] = 0.0
    else:
        raise ValueError("Invalid base_mode. Please use 'camera' or 'table'.")

    # === 비례 정규화 설정 (0~1 Scaling) ===
    if apply_normalization:
        if base_mode == "table":
            # 테이블 모드: above_plane_min → 0, physical_range → 1.0 (PR값에 무관하게 시작값 고정)
            # (x - above_plane_min) / (physical_range - above_plane_min)
            # → 최소 검출 픽셀(signed_dist ≈ above_plane_min)이 항상 0에 매핑됨
            clipped = np.clip(corrected, above_plane_min, physical_range)
            normalized = (clipped - above_plane_min) / (physical_range - above_plane_min)
            normalized[~clean_mask] = 0.0
        elif base_mode == "camera":
            # 단순 마스킹 모드: 0.0 ~ physical_range 사이를 0~1로 매핑
            normalized = corrected / physical_range
            normalized = np.clip(normalized, 0.0, 1.0)
            normalized[~clean_mask] = 0.0
    else:
        # 정규화를 안 할 때는 순수 미터(m) 단위를 유지하며 상한선까지만 자름
        if base_mode == "table":
            # Table mode: ABOVE_PLANE_MIN을 0으로 shift → 테이블 표면=0, 물체 높이=양수
            shifted = np.clip(corrected, -above_plane_min, physical_range) + above_plane_min
            normalized = shifted
            normalized[~clean_mask] = 0.0
        else:
            normalized = np.clip(corrected, 0.0, physical_range)
 
    return normalized, (clean_mask * 255).astype(np.uint8), hand_center, hand_normal_dist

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
        elif 't_cam2_rgb' in dirs and 't_cam2_depth' in dirs:
            seq_dirs.append(root)

    if not seq_dirs:
        if os.path.isdir(os.path.join(base_dir, 'images')) or os.path.isdir(os.path.join(base_dir, 't_cam2_rgb')):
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


def extract_and_convert_dataset_recon(source_dir, model, device, intrinsics,
                                      save_base_dir=None, source_base_dir=None,
                                      img_size=(224, 224), lstm_len=16, batch_size=64,
                                      physical_ranges=None):
    """
    physical_ranges: PR 값 리스트. None이면 글로븐 RANSAC_PHYSICAL_RANGE 단일 사용.
                     예: [0.15, 0.30, 0.45] 로 지정하면 Recon 1회 + RANSAC 3회 실행.
    """
    if physical_ranges is None:
        physical_ranges = [RANSAC_PHYSICAL_RANGE]

    print("=" * 60)
    print(f"▶ 타겟 시퀀스: {source_dir} (Batch Size: {batch_size})")
    print(f"   PR값 목록: {physical_ranges}")
    print("=" * 60)

    img_dir = os.path.join(source_dir, 'images')
    if not os.path.exists(img_dir):
        img_dir = os.path.join(source_dir, 'rgb')
        if not os.path.exists(img_dir):
            img_dir = os.path.join(source_dir, 't_cam2_rgb')
            if not os.path.exists(img_dir):
                print(f"Images/rgb/t_cam2_rgb folder not found in {source_dir}")
                return

    depth_src_dir = os.path.join(source_dir, 'depth_stereo')
    if not os.path.exists(depth_src_dir):
        depth_src_dir = os.path.join(source_dir, 'depth_png')
        if not os.path.exists(depth_src_dir):
            depth_src_dir = os.path.join(source_dir, 't_cam2_depth')
            if not os.path.exists(depth_src_dir):
                print(f"No depth directory found in {source_dir}")
                return

    valid_files = sorted([f for f in os.listdir(img_dir) if f.endswith('.png') or f.endswith('.jpg')], key=lambda x: int(os.path.splitext(x)[0]))
    if not valid_files:
        return

    depth_prefix = "depth_stereo" if "depth_stereo" in depth_src_dir else "depth"
    prefix_mode = "table" if RANSAC_BASE_MODE == "table" else "camera"
    norm_suffix = "norm" if RANSAC_APPLY_NORM else "nonorm"
    apm_val = str(RANSAC_ABOVE_PLANE_MIN).replace('.', '')

    # PR별 저장 폴더 및 recon 폴더 생성
    pr_save_dirs = {}
    # 독립된 depth_recon 폴더 생성
    recon_png_dir = os.path.join(source_dir, f"depth_recon_{SESSION_TIMESTAMP}")
    os.makedirs(recon_png_dir, exist_ok=True)
    
    for pr in physical_ranges:
        pr_val = f"{pr:.2f}".replace('.', '')
        folder_name = f"{prefix_mode}_{norm_suffix}_apm{apm_val}_pr{pr_val}"
        save_dir = os.path.join(source_dir, f"depth_recon_ransac_{SESSION_TIMESTAMP}_{folder_name}")
        os.makedirs(save_dir, exist_ok=True)
        pr_save_dirs[pr] = save_dir

    dataset = UnifiedRansacDataset(img_dir, depth_src_dir, valid_files, lstm_len, img_size)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=8, pin_memory=True)

    fx, fy, cx, cy = intrinsics
    scale_x, scale_y = img_size[1] / 640.0, img_size[0] / 480.0
    fx_s, fy_s, cx_s, cy_s = fx*scale_x, fy*scale_y, cx*scale_x, cy*scale_y

    print(f"\nStarting Recon+RANSAC pipeline (above_plane_min={RANSAC_ABOVE_PLANE_MIN})...")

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
            target_pred = recon_depth[b, target_out_idx, 0].cpu().numpy()
            fname_final = filenames[b]

            # Recon 저장 (첨 번째 PR 폴더에만)
            recon_uint16 = (np.clip(target_pred, 0.0, 1.0) * 1000.0).astype(np.uint16)
            cv2.imwrite(os.path.join(recon_png_dir, fname_final), recon_uint16)

            # PR별 RANSAC 정규화 저장 (같은 recon 결과에 다른 PR 적용)
            for pr, save_dir in pr_save_dirs.items():
                normalized, _, _, _ = table_relative_normalization(
                    target_pred, fx_s, fy_s, cx_s, cy_s,
                    physical_range=pr
                )
                normalized_uint16 = (normalized * 1000.0).astype(np.uint16)
                cv2.imwrite(os.path.join(save_dir, fname_final), normalized_uint16)

    # PR별 비디오 생성
    for pr, save_dir in pr_save_dirs.items():
        pr_val = f"{pr:.2f}".replace('.', '')
        ransac_suffix = f"{prefix_mode}_{norm_suffix}_apm{apm_val}_pr{pr_val}"
        generate_videos(source_dir, img_dir, depth_src_dir, recon_png_dir, save_dir, img_size, ransac_suffix)


def generate_videos(video_save_dir, img_dir, depth_src_dir, recon_dir, ransac_dir, img_size, ransac_suffix=""):
    all_pngs = sorted([f for f in os.listdir(ransac_dir) if f.endswith('.png')], key=lambda x: int(os.path.splitext(x)[0]))
    if not all_pngs:
        return

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    prefix = "depth_stereo" if "depth_stereo" in depth_src_dir else "depth"

    suffix_part = f"_{ransac_suffix}" if ransac_suffix else ""
    all_depth_path = os.path.join(video_save_dir, f"{prefix}.mp4")
    all_recon_path = os.path.join(video_save_dir, f"{prefix}_recon.mp4")
    all_ransac_path = os.path.join(video_save_dir, f"{prefix}_recon_ransac_{SESSION_TIMESTAMP}{suffix_part}.mp4")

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

    depth_src_dir = os.path.join(source_dir, 'depth_png')
    if not os.path.exists(depth_src_dir):
        print(f"No depth_png directory found in {source_dir}")
        return

    valid_files = sorted([f for f in os.listdir(depth_src_dir) if f.endswith('.png')], key=lambda x: int(os.path.splitext(x)[0]))
    if not valid_files:
        print(f"No PNG files found in {depth_src_dir}")
        return

    # 저장디렉토리명에 글로벌 상수 값 포함
    apm_str = str(RANSAC_ABOVE_PLANE_MIN).replace("0.", "").replace(".", "p")
    pr_str  = str(RANSAC_PHYSICAL_RANGE).replace("0.", "").replace(".", "p")
    norm_str = "norm" if RANSAC_APPLY_NORM else "nonorm"
    ransac_suffix = f"{RANSAC_BASE_MODE}_{norm_str}_apm{apm_str}_pr{pr_str}"
    target_save_dir = os.path.join(source_dir, f"depth_png_ransac_{SESSION_TIMESTAMP}_{ransac_suffix}")
    os.makedirs(target_save_dir, exist_ok=True)

    fx, fy, cx, cy = intrinsics
    scale_x, scale_y = img_size[1] / 640.0, img_size[0] / 480.0
    fx_s, fy_s, cx_s, cy_s = fx*scale_x, fy*scale_y, cx*scale_x, cy*scale_y

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_path = os.path.join(source_dir, f"depth_png_ransac_{SESSION_TIMESTAMP}_{ransac_suffix}.mp4")
    video_writer = cv2.VideoWriter(video_path, fourcc, 30.0, (img_size[1], img_size[0]))

    for fname in tqdm(valid_files, desc="Raw RANSAC Process"):
        p_depth = os.path.join(depth_src_dir, fname)
        depth_img = cv2.imread(p_depth, cv2.IMREAD_ANYDEPTH)
        if depth_img is None:
            continue

        depth_float = (depth_img / 1000.0).astype(np.float32)
        if depth_float.shape != (img_size[0], img_size[1]):
            depth_float = cv2.resize(depth_float, (img_size[1], img_size[0]), interpolation=cv2.INTER_NEAREST)

        normalized, _, _, _ = table_relative_normalization(depth_float, fx_s, fy_s, cx_s, cy_s)

        normalized_uint16 = (normalized * 1000.0).astype(np.uint16)
        cv2.imwrite(os.path.join(target_save_dir, fname), normalized_uint16)

        vis_frame = (np.clip(normalized, 0, 1) * 255).astype(np.uint8)
        color_vis = cv2.applyColorMap(vis_frame, cv2.COLORMAP_JET)
        color_vis[depth_float == 0] = [0, 0, 0]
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
            img_dir = os.path.join(source_dir, 't_cam2_rgb')
            if not os.path.exists(img_dir):
                print(f"No images/rgb/t_cam2_rgb directory found in {source_dir}")
                return
            return

    depth_src_dir = os.path.join(source_dir, 'depth_stereo')
    if not os.path.exists(depth_src_dir):
        depth_src_dir = os.path.join(source_dir, 'depth_png')
        if not os.path.exists(depth_src_dir):
            depth_src_dir = os.path.join(source_dir, 't_cam2_depth')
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

    # 저장 경로 (타임스탬프 추가)
    target_save_dir = os.path.join(source_dir, f"depth_recon_{SESSION_TIMESTAMP}")
    os.makedirs(target_save_dir, exist_ok=True)

    # DataLoader
    dataset = UnifiedRansacDataset(img_dir, depth_src_dir, valid_files, lstm_len, img_size)
    dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=8, pin_memory=True
    )

    # Video
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_path = os.path.join(source_dir, f"depth_recon_{SESSION_TIMESTAMP}.mp4")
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


def _worker(gpu_id, seq_dirs_chunk, jobs_meta, args):
    """
    멀티프로세스 워커: 지정된 GPU에서 seq_dirs_chunk를 처리.
    gpu_id: 실제 CUDA 디바이스 번호 (예: 2 또는 3)
    seq_dirs_chunk: 이 워커가 처리할 시퀀스 디렉토리 리스트
    jobs_meta: [(bdir, sdir, path_filter), ...] — seq_dir별 메타 정보
    """
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    CAMERA_INTRINSICS = (614.4547729492188, 614.424072265625, 320.8232421875, 238.2693634033203)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[GPU {gpu_id}] Worker started. {len(seq_dirs_chunk)} sequences to process.")

    model = None
    if not args.raw_ransac:
        model = load_recon_model(
            args.weight_path,
            device,
            tcn_blocks=args.tcn_blocks,
            tcn_kernels=args.tcn_kernels
        )

    for seq_dir, (bdir, sdir, path_filter) in tqdm(
            zip(seq_dirs_chunk, jobs_meta),
            desc=f"GPU {gpu_id}",
            total=len(seq_dirs_chunk)):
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
                save_base_dir=sdir,
                source_base_dir=bdir,
                img_size=(224, 224),
                lstm_len=args.lstm_len,
                batch_size=args.batch_size,
                physical_ranges=args.physical_ranges
            )
    print(f"[GPU {gpu_id}] Worker finished.")


def run_batch_jobs(jobs_to_run, args):
    """
    High-level runner: 전체 시퀀스를 GPU 수만큼 분할하여 병렬 처리.
    """
    # 전체 (seq_dir, meta) 목록 수집
    all_seq_dirs = []
    all_meta = []  # (bdir, sdir, path_filter)

    for bdir, sdir, seqs, path_filter in jobs_to_run:
        print(f"\n" + "="*80)
        print(f">>> JOB: {bdir}")
        print("="*80)

        seq_dirs = []
        for seq in seqs:
            full_path = os.path.join(bdir, seq)
            if not os.path.exists(full_path):
                print(f"Warning: {full_path} does not exist, skipping.")
                continue
            found = get_all_sequence_dirs(full_path, exclude_dirs=args.exclude)
            seq_dirs.extend(found)

        if path_filter:
            seq_dirs = [d for d in seq_dirs if path_filter in d]

        print(f"Found {len(seq_dirs)} sub-sequences.")
        all_seq_dirs.extend(seq_dirs)
        all_meta.extend([(bdir, sdir, path_filter)] * len(seq_dirs))

    gpu_ids = args.gpu_ids  # e.g. [2, 3]
    n_gpu = len(gpu_ids)
    total = len(all_seq_dirs)
    print(f"\nTotal sequences: {total}  |  GPUs: {gpu_ids}")

    if n_gpu == 1 or total == 0:
        # 단일 GPU 또는 시퀀스 없음 → 기존 방식으로 처리
        _worker(gpu_ids[0], all_seq_dirs, all_meta, args)
        return

    # 시퀀스를 GPU 수만큼 균등 분할
    chunks = [all_seq_dirs[i::n_gpu] for i in range(n_gpu)]
    meta_chunks = [all_meta[i::n_gpu] for i in range(n_gpu)]

    processes = []
    for i, gpu_id in enumerate(gpu_ids):
        p = mp.Process(
            target=_worker,
            args=(gpu_id, chunks[i], meta_chunks[i], args)
        )
        p.start()
        processes.append(p)
        print(f"Spawned worker on GPU {gpu_id} with {len(chunks[i])} sequences.")

    for p in processes:
        p.join()

    print("\n✅ All GPU workers finished.")


def backup_current_script():
    import shutil
    backup_dir = "/home/junhee/Sim2Real_Intentions/ransac_code_backup"
    os.makedirs(backup_dir, exist_ok=True)
    
    script_path = os.path.abspath(__file__)
    script_name = os.path.basename(script_path)
    base_name, ext = os.path.splitext(script_name)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # 글로벌 설정값 문자열화
    apm_str = str(RANSAC_ABOVE_PLANE_MIN).replace("0.", "").replace(".", "p")
    pr_str  = str(RANSAC_PHYSICAL_RANGE).replace("0.", "").replace(".", "p")
    norm_str = "norm" if RANSAC_APPLY_NORM else "nonorm"
    config_suffix = f"{RANSAC_BASE_MODE}_{norm_str}_apm{apm_str}_pr{pr_str}"
    
    backup_filename = f"{base_name}_{timestamp}_{config_suffix}{ext}"
    backup_path = os.path.join(backup_dir, backup_filename)
    
    shutil.copy2(script_path, backup_path)
    print(f"Code backup saved to: {backup_path}")


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)  # CUDA multiprocessing 안전 시작
    backup_current_script()
    parser = argparse.ArgumentParser(description="Run Unified Depth Recon and RANSAC pipeline")

    # Defined Jobs for batch processing
    # JOBS = [
    #     ("Sim_Noisy", "/mnt/RobustIntentionData230511/intention_data_noisy_trials", 
    #     [
    #         "1_trials", 
    #         "2_trials", 
    #         "3_trials", 
    #         "4_trials", 
    #         "5_trials",
    #         "6_trials", 
    #         "7_trials", 
    #         "11_trials_gloves", 
    #         "13_trials_gloves",
    #         "2025-11-11_11-44-20", 
    #         "2025-11-11_18-32-32", 
    #         "2025-11-11_20-31-21",
    #         "2025-11-12_02-12-25", 
    #         "2025-11-12_09-07-34", 
    #         "2025-11-12_23-56-48",
    #         "2025-11-20_21-43-18_large4", 
    #         "2025-11-21_15-08-46_large5", 
    #         "2025-11-22_00-14-49_large6",
    #     ], None),
    #     ("Real_General", "/mnt/RobustIntentionData230511/real_intention_data", 
    #     [
    #         "gloves", 
    #         "multi_objs", 
    #         "single_obj"
    #     ], "HCL_unfilled"),
    #     ("Real_0219", "/mnt/RobustIntentionData230511/real_intention_data/0219_train_data", 
    #     [
    #         "2026_02_19_12_23_21", 
    #         "2026_02_19_16_45_18"
    #     ], None)
    # ]

    parser.add_argument("--base_dir", type=str, default="/mnt/RobustIntentionData230511/real_intention_data/0219_train_data")
    parser.add_argument("--save_dir", type=str, default=None)
    parser.add_argument("--target_sequences", type=str, nargs="*", default=[])
    parser.add_argument("--batch_all", action="store_true", help="Run all pre-defined JOBS sequentially")
    
    parser.add_argument("--raw_ransac", action="store_true", help="Perform RANSAC only on original depth_png without Recon model")
    parser.add_argument("--raw_recon", action="store_true", help="Perform Recon model only (no RANSAC) on depth_stereo/depth_png + images")

    parser.add_argument("--exclude", type=str, nargs="*", default=[], help="Subdirectories to exclude")
    parser.add_argument("--weight_path", type=str, default="/home/junhee/Sim2Real_Intentions/best_model_log/depth_recon_weight/depth_recon.pt", help="Recon model weight path")
    parser.add_argument("--tcn_blocks", type=int, nargs="+", default=[1,1,2,3,3], help="TCN blocks for model")
    parser.add_argument("--tcn_kernels", type=int, nargs="+", default=[3,3,3,3,3], help="TCN kernels for model")
    parser.add_argument("--lstm_len", type=int, default=16, help="Length of sequence window")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--gpu_ids", type=int, nargs="+", default=[3,4],
                        help="사용할 GPU ID 목록. 예: --gpu_ids 2 3  (기본: [3])")
    parser.add_argument("--physical_ranges", type=float, nargs="+", default=[0.15, 0.30, 0.45],
                        help="적용할 RANSAC_PHYSICAL_RANGE 값 목록. Recon은 1회만 실행 후 RANSAC만 반복. "
                             "예: --physical_ranges 0.15 0.30 0.45  (기본: [0.15, 0.30, 0.45])")
    
    args = parser.parse_args()

    tasks_to_run = [
        ("/mnt/RobustIntentionData230511/28_11_2025_13_39_38-20251202T114356Z-1-001", "/mnt/RobustIntentionData230511/28_11_2025_13_39_38-20251202T114356Z-1-001", ["28_11_2025_13_39_38"], None),
        # ("/mnt/RobustIntentionData230511/28_11_2025_14_21_27-20251130T070223Z-1-001", "/mnt/RobustIntentionData230511/28_11_2025_14_21_27-20251130T070223Z-1-001", ["28_11_2025_14_21_27"], None),
        # ("/mnt/RobustIntentionData230511/28_11_2025_14_44_57-20251130T090255Z-1-001", "/mnt/RobustIntentionData230511/28_11_2025_14_44_57-20251130T090255Z-1-001", ["28_11_2025_14_44_57"], None),
        # ("/mnt/RobustIntentionData230511/28_11_2025_15_44_36-20251202T025356Z-1-001", "/mnt/RobustIntentionData230511/28_11_2025_15_44_36-20251202T025356Z-1-001", ["28_11_2025_15_44_36"], None),
        # ("/mnt/RobustIntentionData230511/28_11_2025_15_58_10-20251202T025416Z-1-001", "/mnt/RobustIntentionData230511/28_11_2025_15_58_10-20251202T025416Z-1-001", ["28_11_2025_15_58_10"], None)
    ]
    
    # Force physical ranges to 0.45 only
    args.physical_ranges = [0.45]

    print("Running batch jobs for 5 specific sequences...")
    run_batch_jobs(tasks_to_run, args)

