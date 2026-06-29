import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2" # Remove hardcode to allow environment control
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
from datetime import datetime

# Global Session Timestamp
SESSION_TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
# def table_relative_normalization(depth_map, fx, fy, cx, cy,
#                                  max_depth=1.5,
#                                  plane_threshold=0.015,
#                                  d_nominal=0.5,
#                                  a_canon=0.0,
#                                  b_canon=0.15,
#                                  last_coefs=None):
#     """
#     Plane Swap Normalization (환경 불변 + 기울기 통일 + 원근감 보존)
    
#     1) RANSAC으로 실제 테이블 평면(Z_actual)을 구함
#     2) 고정된 표준 평면(Z_canon)을 정의 (항상 같은 거리 + 같은 기울기)
#     3) output = depth - Z_actual + Z_canon  (실제 평면을 표준 평면으로 교체)
    
#     효과:
#     - 거리 보정: 테이블 중심이 항상 d_nominal(0.5)에 위치
#     - 기울기 보정: 테이블 기울기가 항상 표준 기울기(b_canon)로 통일
#     - 원근감 보존: 표준 평면의 gradient가 살아있어 테이블이 평탄화되지 않음
#     """
#     valid_mask = (depth_map > 0) & (depth_map <= max_depth)
#     ys, xs = np.where(valid_mask)
#     depths = depth_map[valid_mask]

#     # ROI 필터링: 화면 상단 40%는 RANSAC 평면 탐색에서 제외(벽/배경 오인 방지)
#     h_full, w_full = depth_map.shape
#     roi_mask = valid_mask.copy()
#     roi_mask[:int(h_full * 0.4), :] = False
    
#     ys_fit, xs_fit = np.where(roi_mask)
#     depths_fit = depth_map[roi_mask]

#     if len(depths_fit) < 100:
#         if last_coefs is not None:
#             a_coef, b_coef, c_coef = last_coefs
#         else:
#             fallback = np.clip(depth_map, 0.0, 1.0).astype(np.float32)
#             return fallback, np.zeros_like(depth_map, dtype=np.uint8), None, None, None
#     else:
#         Z_fit = depths_fit
#         X_fit = (xs_fit - cx) * Z_fit / fx
#         Y_fit = (ys_fit - cy) * Z_fit / fy

#         XY_fit = np.column_stack([X_fit, Y_fit])
#         ransac = RANSACRegressor(residual_threshold=plane_threshold, random_state=0)
#         ransac.fit(XY_fit, Z_fit)

#         a_coef = ransac.estimator_.coef_[0]
#         b_coef = ransac.estimator_.coef_[1]
#         c_coef = ransac.estimator_.intercept_

#         # 시간적 연속성(Temporal Fallback): 기울기가 너무 가파르거나 유효하지 않으면 이전 프레임 재활용
#         if abs(a_coef) > 0.4 or abs(b_coef) > 0.4 or c_coef < 0:
#             if last_coefs is not None:
#                 a_coef, b_coef, c_coef = last_coefs

#     current_coefs = (a_coef, b_coef, c_coef)

#     # ============================================================
#     # 핵심: Plane Swap (실제 평면 → 표준 평면 교체)
#     # ============================================================
#     # 전체 이미지에 대한 pixel 좌표 그리드 생성
#     h, w = depth_map.shape
#     u_grid, v_grid = np.meshgrid(np.arange(w), np.arange(h))

#     # 각 픽셀의 3D 좌표 근사 (depth_map 값을 Z로 사용)
#     # RANSAC 평면 모델: Z = a*X + b*Y + c, 여기서 X=(u-cx)*Z/fx, Y=(v-cy)*Z/fy
#     # => Z = a*(u-cx)*Z/fx + b*(v-cy)*Z/fy + c
#     # => Z * (1 - a*(u-cx)/fx - b*(v-cy)/fy) = c
#     # => Z_plane = c / (1 - a*(u-cx)/fx - b*(v-cy)/fy)
    
#     # 실제 RANSAC 평면의 depth at each pixel
#     denom_actual = 1.0 - a_coef * (u_grid - cx) / fx - b_coef * (v_grid - cy) / fy
#     denom_actual = np.where(np.abs(denom_actual) < 1e-6, 1e-6, denom_actual)  # 0 나눗셈 방지
#     Z_actual_map = c_coef / denom_actual

#     # 표준(canonical) 평면의 depth at each pixel
#     denom_canon = 1.0 - a_canon * (u_grid - cx) / fx - b_canon * (v_grid - cy) / fy
#     denom_canon = np.where(np.abs(denom_canon) < 1e-6, 1e-6, denom_canon)
#     Z_canon_map = d_nominal / denom_canon

#     # Plane Swap: 실제 평면을 빼고, 표준 평면을 더한다
#     corrected = depth_map - Z_actual_map + Z_canon_map
#     corrected = np.clip(corrected, 0.0, 1.0).astype(np.float32)
    
#     # -------------------------------------------------------------
#     # 배경 제거 로직: 측정된 책상 깊이(Z_actual_map)를 기준으로 확실하게 자르기
#     # -------------------------------------------------------------
#     # 기존 코드처럼 원래 0이던 픽셀은 0 유지
#     corrected[depth_map <= 0] = 0  
    
#     # 1. 책상 표면보다 2cm(0.02m) 이상 멀리 찍힌 값은 
#     # 허공, 바닥, 혹은 뒷배경이므로 0으로 확실하게 마스킹 (책상 및 그 위만 남김)
#     corrected[depth_map > Z_actual_map + 0.02] = 0
    
#     # 2. 책상보다 60cm 이상 앞(카메라 쪽)으로 허공에 떠 있는 비정상 노이즈 마스킹
#     corrected[depth_map < Z_actual_map - 0.60] = 0

#     # ============================================================
#     # 시각화용: 물체 마스크 (above_mask)
#     # ============================================================
#     above_plane_min = 0.005
#     normal = np.array([a_coef, b_coef, -1.0])
#     norm_len = np.linalg.norm(normal)
    
#     # 전체 물체 판단을 위해 ROI 뿐만 아니라 valid_mask 전체의 좌표 사용
#     Z = depths
#     X = (xs - cx) * Z / fx
#     Y = (ys - cy) * Z / fy
    
#     signed_dist = (a_coef * X + b_coef * Y - Z + c_coef) / norm_len
#     above = signed_dist > above_plane_min

#     above_mask = np.zeros_like(depth_map, dtype=np.uint8)
#     above_mask[ys[above], xs[above]] = 255

#     hand_center = None
#     hand_normal_dist = None
#     num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
#         above_mask, connectivity=8
#     )
#     if num_labels > 1:
#         areas = stats[1:, cv2.CC_STAT_AREA]
#         valid = areas > 500
#         if valid.any():
#             largest = np.argmax(areas * valid) + 1
#             hand_center = tuple(int(v) for v in centroids[largest])
#             hand_mask = (labels == largest)
#             normal_dist_map = np.zeros_like(depth_map, dtype=np.float32)
#             normal_dist_map[ys, xs] = signed_dist
#             hand_vals = normal_dist_map[hand_mask]
#             hand_vals = hand_vals[hand_vals != 0]
#             if len(hand_vals) > 0:
#                 hand_normal_dist = float(np.mean(hand_vals))

#     return corrected, above_mask, hand_center, hand_normal_dist, current_coefs

def table_relative_normalization(depth_map, fx, fy, cx, cy,
                                 max_depth=1.5,
                                 plane_threshold=0.015,
                                 d_nominal=0.5,
                                 a_canon=0.0,
                                 b_canon=0.15,
                                 last_coefs=None):
    """
    Plane Swap Normalization + 다중 객체 형상 보존 및 배경 평탄화
    """
    valid_mask = (depth_map > 0) & (depth_map <= max_depth)
    ys, xs = np.where(valid_mask)
    depths = depth_map[valid_mask]

    # ROI 필터링: 화면 상단 40%는 RANSAC 평면 탐색에서 제외
    h_full, w_full = depth_map.shape
    roi_mask = valid_mask.copy()
    roi_mask[:int(h_full * 0.4), :] = False
    
    ys_fit, xs_fit = np.where(roi_mask)
    depths_fit = depth_map[roi_mask]

    # 유효 데이터 부족 시 Fallback 처리
    if len(depths_fit) < 100:
        if last_coefs is not None:
            a_coef, b_coef, c_coef = last_coefs
        else:
            fallback = np.clip(depth_map, 0.0, 1.0).astype(np.float32)
            return fallback, np.zeros_like(depth_map, dtype=np.uint8), None, None, None
    else:
        # RANSAC 평면 추정
        Z_fit = depths_fit
        X_fit = (xs_fit - cx) * Z_fit / fx
        Y_fit = (ys_fit - cy) * Z_fit / fy

        XY_fit = np.column_stack([X_fit, Y_fit])
        ransac = RANSACRegressor(residual_threshold=plane_threshold, random_state=0)
        ransac.fit(XY_fit, Z_fit)

        a_coef = ransac.estimator_.coef_[0]
        b_coef = ransac.estimator_.coef_[1]
        c_coef = ransac.estimator_.intercept_

        # 비정상적 평면 계수 검출 시 시간적 연속성(Temporal Fallback) 적용
        if abs(a_coef) > 0.4 or abs(b_coef) > 0.4 or c_coef < 0:
            if last_coefs is not None:
                a_coef, b_coef, c_coef = last_coefs

    current_coefs = (a_coef, b_coef, c_coef)

    h, w = depth_map.shape
    u_grid, v_grid = np.meshgrid(np.arange(w), np.arange(h))

    # 실제 측정 평면(Z_actual_map) 및 이상적 표준 평면(Z_canon_map) 생성
    denom_actual = 1.0 - a_coef * (u_grid - cx) / fx - b_coef * (v_grid - cy) / fy
    denom_actual = np.where(np.abs(denom_actual) < 1e-6, 1e-6, denom_actual)
    Z_actual_map = c_coef / denom_actual

    denom_canon = 1.0 - a_canon * (u_grid - cx) / fx - b_canon * (v_grid - cy) / fy
    denom_canon = np.where(np.abs(denom_canon) < 1e-6, 1e-6, denom_canon)
    Z_canon_map = d_nominal / denom_canon

    # ====================================================================
    # ### 수정 및 통합된 핵심 로직: Z-Shift, 직교 마스킹, 평탄화 결합 ###
    # ====================================================================
    
    # 1. Z-Shift 연산 (객체의 3D 곡률 및 깊이 구배 보존)
    shifted_depth = depth_map - Z_actual_map + Z_canon_map

    # 2. 평면 기준 수직 직교 거리 연산
    normal = np.array([a_coef, b_coef, -1.0])
    norm_len = np.linalg.norm(normal)
    
    X_all = (u_grid - cx) * depth_map / fx
    Y_all = (v_grid - cy) * depth_map / fy
    signed_dist = (a_coef * X_all + b_coef * Y_all - depth_map + c_coef) / norm_len

    valid_depth = depth_map > 0
    above_plane_min = 0.005 # 평면 위 5mm 이상을 전경 객체로 정의
    table_tolerance = 0.02  # 평면 아래 2cm까지 테이블 잔여 노이즈로 허용

    # 3. 공간 분할 마스킹 (다중 객체 보존)
    object_mask = valid_depth & (signed_dist > above_plane_min)
    table_mask = valid_depth & (signed_dist >= -table_tolerance) & (signed_dist <= above_plane_min)

    # 4. 이원화 텐서 합성 (Dual Normalization Composition)
    corrected = np.zeros_like(depth_map, dtype=np.float32)
    corrected[object_mask] = shifted_depth[object_mask] # 전경: 형상 보존
    corrected[table_mask] = Z_canon_map[table_mask]     # 배경: 평탄화(노이즈 제거)
    corrected = np.clip(corrected, 0.0, 1.0).astype(np.float32)

    # ====================================================================
    # 시각화 마스크 및 로봇 팔(Hand) 추적 데이터 추출
    # ====================================================================
    above_mask_uint8 = np.zeros_like(depth_map, dtype=np.uint8)
    above_mask_uint8[object_mask] = 255

    hand_center = None
    hand_normal_dist = None

    # 객체 마스크 소실 없이 손(Hand) 중심점 탐색에만 Connected Components 활용
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        above_mask_uint8, connectivity=8
    )
    
    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        valid = areas > 200
        if valid.any():
            largest_label = np.argmax(areas * valid) + 1
            hand_center = tuple(int(v) for v in centroids[largest_label])
            
            hand_mask = (labels == largest_label)
            hand_vals = signed_dist[hand_mask]
            if len(hand_vals) > 0:
                hand_normal_dist = float(np.mean(hand_vals))

    return corrected, above_mask_uint8, hand_center, hand_normal_dist, current_coefs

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

    # 저장 경로 설정: 각 시퀀스 폴더 내부의 동적 이름 (타임스탬프 추가)
    target_save_dir = os.path.join(source_dir, f"{prefix}_recon_ransac_range_modify_{SESSION_TIMESTAMP}")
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

    last_coefs_seq = None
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
            normalized, _, _, _, last_coefs_seq = table_relative_normalization(
                target_pred, fx_s, fy_s, cx_s, cy_s, last_coefs=last_coefs_seq
            )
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
    all_ransac_path = os.path.join(video_save_dir, f"{prefix}_recon_ransac_range_modify_{SESSION_TIMESTAMP}.mp4")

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

    # 저장 경로 설정 (타임스탬프 추가)
    target_save_dir = os.path.join(source_dir, f"depth_png_ransac_{SESSION_TIMESTAMP}")
    os.makedirs(target_save_dir, exist_ok=True)

    fx, fy, cx, cy = intrinsics
    scale_x, scale_y = img_size[1] / 640.0, img_size[0] / 480.0
    fx_s, fy_s, cx_s, cy_s = fx*scale_x, fy*scale_y, cx*scale_x, cy*scale_y

    # Video creation
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_path = os.path.join(source_dir, f"depth_png_ransac_{SESSION_TIMESTAMP}.mp4")
    video_writer = cv2.VideoWriter(video_path, fourcc, 30.0, (img_size[1], img_size[0]))

    last_coefs_seq = None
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
        normalized, _, _, _, last_coefs_seq = table_relative_normalization(
            depth_float, fx_s, fy_s, cx_s, cy_s, last_coefs=last_coefs_seq
        )
        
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
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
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
                extract_raw_ransac_only(seq_dir, CAMERA_INTRINSICS)
            elif args.raw_recon:
                extract_raw_recon_only(seq_dir, model, device, lstm_len=args.lstm_len, batch_size=args.batch_size)
            else:
                extract_and_convert_dataset_recon(
                    source_dir=seq_dir,
                    model=model,
                    device=device,
                    intrinsics=CAMERA_INTRINSICS,
                    save_base_dir=sdir,
                    source_base_dir=bdir,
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

    parser.add_argument('--base_dir', type=str, default='/mnt/RobustIntentionData230511/real_intention_data/0219_train_data')
    parser.add_argument('--save_dir', type=str, default=None)
    parser.add_argument('--target_sequences', type=str, nargs='*', default=[])
    parser.add_argument('--batch_all', action='store_true', help="Run all pre-defined JOBS sequentially")
    
    parser.add_argument('--raw_ransac', action='store_true', help="Perform RANSAC only (no Recon)")
    parser.add_argument('--raw_recon', action='store_true', help="Perform Recon only (no RANSAC)")
    parser.add_argument('--weight_path', type=str, default='/home/junhee/Sim2Real_Intentions/best_model_log/depth_recon_weight/6.pt')
    parser.add_argument('--tcn_blocks', type=int, nargs='+', default=[1,1,2,3,3])
    parser.add_argument('--tcn_kernels', type=int, nargs='+', default=[3,3,3,3,3])
    parser.add_argument('--exclude', type=str, nargs='*', default=[])
    parser.add_argument('--lstm_len', type=int, default=16)
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size (set lower if OOM occurs)')
    
    args = parser.parse_args()

    tasks_to_run = []
    if args.batch_all:
        for name, bdir, seqs, pf in JOBS:
            tasks_to_run.append((bdir, bdir if args.save_dir is None else args.save_dir, seqs, pf))
    else:
        seqs = args.target_sequences if args.target_sequences else ["2026_02_19_12_23_21", "2026_02_19_16_45_18"]
        tasks_to_run.append((args.base_dir, args.base_dir if args.save_dir is None else args.save_dir, seqs, None))

    run_batch_jobs(tasks_to_run, args)