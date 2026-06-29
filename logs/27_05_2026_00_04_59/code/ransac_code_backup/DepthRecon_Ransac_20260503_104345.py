import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2"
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
RANSAC_PHYSICAL_RANGE  = 0.80  # 정규화 상한 높이 (m): 이 높이 = 정규화값 1.0

# =====================================================================
# 1. RANSAC 전용 정규화 함수 (Original)
# =====================================================================
# def table_relative_normalization(depth_map, fx, fy, cx, cy,
#                                  max_depth=1.0,
#                                  plane_threshold=0.01,
#                                  noise_thresh=0.005,
#                                  physical_range=0.45):
#     valid_mask = (depth_map > 0) & (depth_map <= max_depth)
#     ys, xs = np.where(valid_mask)
#     depths = depth_map[valid_mask]

#     if len(depths) < 100:
#         return np.zeros_like(depth_map, dtype=np.float32), \
#                np.zeros_like(depth_map, dtype=np.uint8), None, None

#     Z = depths
#     X = (xs - cx) * Z / fx
#     Y = (ys - cy) * Z / fy

#     XY = np.column_stack([X, Y])
#     ransac = RANSACRegressor(residual_threshold=plane_threshold, random_state=0)
#     ransac.fit(XY, Z)

#     a_coef = ransac.estimator_.coef_[0]
#     b_coef = ransac.estimator_.coef_[1]
#     c_coef = ransac.estimator_.intercept_

#     normal = np.array([a_coef, b_coef, -1.0])
#     norm_len = np.linalg.norm(normal)

#     signed_dist = (a_coef * X + b_coef * Y - Z + c_coef) / norm_len

#     # 2. 노이즈 제거용 Threshold (0.5cm)
#     above = signed_dist > noise_thresh
#     raw_mask = np.zeros_like(depth_map, dtype=np.uint8)
#     raw_mask[ys[above], xs[above]] = 255

#     hand_center = None
#     hand_normal_dist = None

#     # 3. Connected Components로 테이블 잔여 노이즈(파란 점들) 공간적 제거
#     num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
#         raw_mask, connectivity=8
#     )

#     clean_mask = np.zeros_like(depth_map, dtype=np.bool_)
    
#     # 500 픽셀 이상인 덩어리(손, 큰 물체 등)만 다 살리기
#     if num_labels > 1:
#         areas = stats[1:, cv2.CC_STAT_AREA]
#         valid_labels = np.where(areas > 500)[0] + 1
#         for label in valid_labels:
#             clean_mask[labels == label] = True
            
#         # 가장 큰 특징적 덩어리 중심 (기존 코드 유지)
#         if len(valid_labels) > 0:
#             largest = np.argmax(areas) + 1
#             hand_center = tuple(int(v) for v in centroids[largest])

#     # 4. Clean Mask가 적용된 부드러운 깊이 계산 (0cm부터 시작)
#     normal_dist_map = np.zeros_like(depth_map, dtype=np.float32)
#     # clean_mask에 해당하는 진짜 물체 픽셀만 원래 높이 그대로 넣음
#     normal_dist_map[ys, xs] = np.where(clean_mask[ys, xs], signed_dist, 0.0)

#     # 5. 0.0 부터 physical_range 까지만 정규화
#     normal_dist_map = np.clip(normal_dist_map, 0.0, physical_range)
#     # 이제 밑동이 날아가지 않고 (normal_dist_map / physical_range)로 훌륭한 0~1 정규화 가능
#     normalized = normal_dist_map / physical_range
#     normalized[~clean_mask] = 0.0

#     return normalized, (clean_mask * 255).astype(np.uint8), hand_center, hand_normal_dist

def table_relative_normalization(depth_map, fx, fy, cx, cy,
                                 max_depth=1.0,
                                 plane_threshold=0.01,
                                 above_plane_min=RANSAC_ABOVE_PLANE_MIN,
                                 physical_range=RANSAC_PHYSICAL_RANGE,
                                 min_area=200):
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
    
    # === Plane Swap 방식을 응용한 완벽한 도메인 적응 (테이블 기준 높이 변환) ===
    # 삐뚤어진 실제 테이블 평면을 수학적으로 정의 (백업 코드와 동일)
    h, w = depth_map.shape
    u_grid, v_grid = np.meshgrid(np.arange(w), np.arange(h))
    denom_actual = 1.0 - a_coef * (u_grid - cx) / fx - b_coef * (v_grid - cy) / fy
    denom_actual = np.where(np.abs(denom_actual) < 1e-6, 1e-6, denom_actual)
    Z_actual_map = c_coef / denom_actual

    # Z-Shift 연산: "카메라 광선(Ray)을 따라 측정된 책상면으로부터의 순수 높이"
    # 카메라의 거리, 기울기 왜곡이 완벽히 제거되며 물체의 3D 형상과 원근감만 보존됨
    height_map = Z_actual_map - depth_map

    # 4. clean_mask(물체) 픽셀에만 보정된 높이값 채우기 (배경/테이블은 0.0)
    normal_dist_map = np.zeros_like(depth_map, dtype=np.float32)
    normal_dist_map[ys, xs] = np.where(clean_mask[ys, xs], height_map[ys, xs], 0.0)

    # 5. 정규화(0~1 스케일링) 제거: 테이블 기준 순수 높이(m) 유지
    # 음수값이 uint16 변환 시 오버플로우를 일으키지 않도록 하한선은 0.0으로 고정
    normalized = np.clip(normal_dist_map, 0.0, physical_range)
 
    #### z 높이 테이블 기준으로 변환 안하는거
    #    0.0 ~ 1.0 (0~1000mm) 범위로 정규화 유지
    # masked = np.zeros_like(depth_map, dtype=np.float32)
    # masked[ys, xs] = np.where(clean_mask[ys, xs], np.clip(Z, 0.0, physical_range), 0.0)
    # normalized = masked

    normalized[~clean_mask] = 0.0
 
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

    prefix = "depth_stereo" if "depth_stereo" in depth_src_dir else "depth"

    # 저장업 폴더명에 글로벌 상수 값 포함
    apm_str = str(RANSAC_ABOVE_PLANE_MIN).replace("0.", "").replace(".", "p")
    pr_str  = str(RANSAC_PHYSICAL_RANGE).replace("0.", "").replace(".", "p")
    ransac_suffix = f"apm{apm_str}_pr{pr_str}"
    target_save_dir = os.path.join(source_dir, f"{prefix}_recon_ransac_{SESSION_TIMESTAMP}_{ransac_suffix}")
    os.makedirs(target_save_dir, exist_ok=True)

    ransac_png_dir = target_save_dir
    recon_png_dir = os.path.join(target_save_dir, "recon_only")
    os.makedirs(recon_png_dir, exist_ok=True)

    dataset = UnifiedRansacDataset(img_dir, depth_src_dir, valid_files, lstm_len, img_size)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=8, pin_memory=True)

    fx, fy, cx, cy = intrinsics
    scale_x, scale_y = img_size[1] / 640.0, img_size[0] / 480.0
    fx_s, fy_s, cx_s, cy_s = fx*scale_x, fy*scale_y, cx*scale_x, cy*scale_y

    print(f"\nStarting Recon+RANSAC pipeline (above_plane_min={RANSAC_ABOVE_PLANE_MIN}, physical_range={RANSAC_PHYSICAL_RANGE})...")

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

            recon_uint16 = (np.clip(target_pred, 0.0, 1.0) * 1000.0).astype(np.uint16)
            cv2.imwrite(os.path.join(recon_png_dir, fname_final), recon_uint16)

            normalized, _, _, _ = table_relative_normalization(target_pred, fx_s, fy_s, cx_s, cy_s)
            normalized_uint16 = (normalized * 1000.0).astype(np.uint16)
            cv2.imwrite(os.path.join(ransac_png_dir, fname_final), normalized_uint16)

    generate_videos(source_dir, img_dir, depth_src_dir, recon_png_dir, ransac_png_dir, img_size, ransac_suffix)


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
    ransac_suffix = f"apm{apm_str}_pr{pr_str}"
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


def run_batch_jobs(jobs_to_run, args):
    """
    High-level runner that handles model loading and processes multiple jobs.
    """
    CAMERA_INTRINSICS = (614.4547729492188, 614.424072265625, 320.8232421875, 238.2693634033203)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    model = None
    if not args.raw_ransac:
        # Load weight and model once for all jobs
        model = load_recon_model(
            args.weight_path, 
            device, 
            tcn_blocks=args.tcn_blocks, 
            tcn_kernels=args.tcn_kernels
        )

    for bdir, sdir, seqs, path_filter in jobs_to_run:
        print(f"\n" + "="*80)
        print(f">>> JOB START: {bdir}")
        print("="*80)
        
        # Expand target sequences into actual directories
        seq_dirs = []
        for seq in seqs:
            full_path = os.path.join(bdir, seq)
            if not os.path.exists(full_path):
                print(f"Warning: {full_path} does not exist, skipping.")
                continue
            # Some folders are directly sequences, some have trials/ inside.
            # get_all_sequence_dirs should handle this.
            found = get_all_sequence_dirs(full_path, exclude_dirs=args.exclude)
            seq_dirs.extend(found)

        # Apply path filter if specified (e.g., only keep paths containing "HCL_unfilled")
        if path_filter:
            seq_dirs = [d for d in seq_dirs if path_filter in d]

        print(f"Found {len(seq_dirs)} sub-sequences to process.")
        
        for seq_dir in tqdm(seq_dirs, desc=f"Job [{os.path.basename(bdir)}]"):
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
                    batch_size=args.batch_size
                )


def backup_current_script():
    import shutil
    backup_dir = "/home/junhee/Sim2Real_Intentions/ransac_code_backup"
    os.makedirs(backup_dir, exist_ok=True)
    
    script_path = os.path.abspath(__file__)
    script_name = os.path.basename(script_path)
    base_name, ext = os.path.splitext(script_name)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_filename = f"{base_name}_{timestamp}{ext}"
    backup_path = os.path.join(backup_dir, backup_filename)
    
    shutil.copy2(script_path, backup_path)
    print(f"Code backup saved to: {backup_path}")


if __name__ == "__main__":
    backup_current_script()
    parser = argparse.ArgumentParser(description="Run Unified Depth Recon and RANSAC pipeline")

    # Defined Jobs for batch processing
    JOBS = [
        ("Sim_Noisy", "/mnt/RobustIntentionData230511/intention_data_noisy_trials", 
        [
            "1_trials", 
            # "2_trials", 
            # "3_trials", 
            # "4_trials", 
            # "5_trials",
            # "6_trials", 
            # "7_trials", 
            # "11_trials_gloves", 
            # "13_trials_gloves",
            # "2025-11-11_11-44-20", 
            # "2025-11-11_18-32-32", 
            # "2025-11-11_20-31-21",
            # "2025-11-12_02-12-25", 
            # "2025-11-12_09-07-34", 
            # "2025-11-12_23-56-48",
            # "2025-11-20_21-43-18_large4", 
            # "2025-11-21_15-08-46_large5", 
            # "2025-11-22_00-14-49_large6",
        ], None),
        # ("Real_General", "/mnt/RobustIntentionData230511/real_intention_data", 
        # [
        #     "gloves", 
        #     "multi_objs", 
        #     "single_obj"
        # ], "HCL_unfilled"),
        # ("Real_0219", "/mnt/RobustIntentionData230511/real_intention_data/0219_train_data", 
        # [
        #     "2026_02_19_12_23_21", 
        #     "2026_02_19_16_45_18"
        # ], None)
    ]

    parser.add_argument("--base_dir", type=str, default="/mnt/RobustIntentionData230511/real_intention_data/0219_train_data")
    parser.add_argument("--save_dir", type=str, default=None)
    parser.add_argument("--target_sequences", type=str, nargs="*", default=[])
    parser.add_argument("--batch_all", action="store_true", help="Run all pre-defined JOBS sequentially")
    
    parser.add_argument("--raw_ransac", action="store_true", help="Perform RANSAC only on original depth_png without Recon model")
    parser.add_argument("--raw_recon", action="store_true", help="Perform Recon model only (no RANSAC) on depth_stereo/depth_png + images")

    parser.add_argument("--exclude", type=str, nargs="*", default=[], help="Subdirectories to exclude")
    parser.add_argument("--weight_path", type=str, default="/home/junhee/Sim2Real_Intentions/best_model_log/depth_recon_weight/6.pt", help="Recon model weight path")
    parser.add_argument("--tcn_blocks", type=int, nargs="+", default=[1,1,2,3,3], help="TCN blocks for model")
    parser.add_argument("--tcn_kernels", type=int, nargs="+", default=[3,3,3,3,3], help="TCN kernels for model")
    parser.add_argument("--lstm_len", type=int, default=16, help="Length of sequence window")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size (usually 1 for unified windowing)")
    
    args = parser.parse_args()

    tasks_to_run = []
    if args.batch_all:
        for name, bdir, seqs, pf in JOBS:
            tasks_to_run.append((bdir, bdir if args.save_dir is None else args.save_dir, seqs, pf))
    else:
        seqs = args.target_sequences if args.target_sequences else ["2026_02_19_12_23_21", "2026_02_19_16_45_18"]
        tasks_to_run.append((args.base_dir, args.base_dir if args.save_dir is None else args.save_dir, seqs, None))

    run_batch_jobs(tasks_to_run, args)

