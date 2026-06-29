import os
import sys
import argparse
import shutil
import cv2
import numpy as np
import torch
from sklearn.linear_model import RANSACRegressor
from tqdm import tqdm
from torch.utils.data import DataLoader, Dataset

# Add modules to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from models import *
from data_process.data_process_recon import Depth_Recon_Hard, find_str, array_to_tensor
from torchvision import transforms

# =====================================================================
# 1. RANSAC 전용 데이터로더: 마지막 2개 프레임까지 누락 없이 처리
# =====================================================================
class Depth_Recon_RANSAC(Depth_Recon_Hard):
    """
    RANSAC용 커스텀 데이터셋.
    기존 Depth_Recon_Hard가 마지막 2개 프레임을 버리는 현상을 수정하고,
    lstm_len에 상관없이 파일 인덱스(k.png)가 해당 프레임의 예측값과 일치하도록 정렬합니다.
    """
    def __len__(self):
        # 전체 프레임 개수만큼 리턴하여 누락을 방지
        return len(self.x_path)

    def __getitem__(self, idx):
        # 1. 현재 인덱스에 해당하는 이미지 경로
        img_path = self.x_path[idx]
        mother, child = find_str(img_path)
        
        # 2. SEQUENCE의 마지막 프레임이 현재 인덱스(idx)가 되도록 설정
        # 이렇게 해야 recon_depth의 마지막 결과값이 k.png에 대한 예측값이 됩니다.
        end_frame_num = int(child)
        
        # 3. 모델에 입력할 시퀀스 길이 설정
        max_req_len = self.lstm_len
        if self.slow_len > 0:
            max_req_len = max(self.lstm_len, self.slow_len * self.slow_stride)

        fast_start = end_frame_num - self.lstm_len + 1
        
        out_rgb = []
        out_depth = []
        
        # Fast branch 시퀀스 구성
        for i in range(0, self.lstm_len):
            target_frame = fast_start + i
            
            # RGB 로드
            rgb_path = os.path.join(mother, f"{target_frame}.png").replace("\\", "/")
            rgb_img = cv2.imread(rgb_path)
            if rgb_img is None:
                rgb_img = np.zeros((self.img_size[1], self.img_size[0], 3), dtype=np.uint8)
            else:
                rgb_img = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2RGB)
            
            # Depth 로드 (Recon 모델 입력용은 depth_png 사용)
            if "images" in mother:
                # RANSAC 생성 루틴이므로 RAW depth를 가져와야 함
                depth_mother = mother.replace("images", "depth_png")
            elif "t_cam2_rgb" in mother:
                depth_mother = mother.replace("t_cam2_rgb", "t_cam2_depth")
            else:
                depth_mother = mother
                
            depth_path = os.path.join(depth_mother, f"{target_frame}.png").replace("\\", "/")
            depth_raw = cv2.imread(depth_path, cv2.IMREAD_ANYDEPTH)
            
            if depth_raw is None:
                depth_img = np.zeros((self.img_size[1], self.img_size[0]), dtype=np.uint16)
            else:
                depth_img = depth_raw
            
            # 정규화 (Recon 모델은 mm 단위 raw를 /1000하여 입력받음)
            depth_processed = (depth_img / 1000.).astype(np.float32)
            depth_processed = np.clip(depth_processed, 0.0, 1.0)

            # 리사이즈
            if rgb_img.shape[0:2] != (self.img_size[0], self.img_size[1]):
                rgb_img = cv2.resize(rgb_img, (self.img_size[1], self.img_size[0]))
            if depth_processed.shape != (self.img_size[0], self.img_size[1]):
                depth_processed = cv2.resize(depth_processed, (self.img_size[1], self.img_size[0]), interpolation=cv2.INTER_NEAREST)

            rgb_tensor = transforms.ToTensor()(rgb_img)
            depth_tensor = array_to_tensor(depth_processed)
            depth_tensor = torch.unsqueeze(depth_tensor, 0)
            
            out_rgb.append(rgb_tensor)
            out_depth.append(depth_tensor)

        out_rgb = torch.stack(out_rgb)
        out_depth = torch.stack(out_depth)
        
        # Slow branch (RANSAC 생성 시 slow branch를 쓰지 않는 경우가 많지만 호환성을 위해 유지)
        out_depth_slow = out_depth
        if self.slow_len > 0:
            out_depth_slow = []
            # ... (필요 시 구현 가능하나 RANSAC에서는 대개 lstm_len=16 또는 1 사용)
            pass

        return {'rgb_input': out_rgb, 'depth_input': out_depth, 'cur_file': img_path}

# =====================================================================
# 2. RANSAC 정규화 함수 (원본 유지)
# =====================================================================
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
    points = np.column_stack([X, Y, Z])  

    XY = np.column_stack([X, Y])
    ransac = RANSACRegressor(residual_threshold=plane_threshold, random_state=42)
    ransac.fit(XY, Z)

    a_coef = ransac.estimator_.coef_[0]
    b_coef = ransac.estimator_.coef_[1]
    c_coef = ransac.estimator_.intercept_
    normal = np.array([a_coef, b_coef, -1.0])
    norm_len = np.linalg.norm(normal)

    signed_dist = (a_coef * X + b_coef * Y - Z + c_coef) / norm_len
    normal_dist_map = np.zeros_like(depth_map, dtype=np.float32)
    normal_dist_map[ys, xs] = signed_dist

    normal_dist_map = np.clip(normal_dist_map, -above_plane_min, physical_range)
    normalized = (normal_dist_map + above_plane_min) / (physical_range + above_plane_min)
    normalized[depth_map <= 0] = 0

    return normalized, None, None, None

def load_recon_model(weight_path, device='cuda', tcn_blocks=[1,1,2,3,3], tcn_kernels=[3,3,3,3,3]):
    print(f"Loading Depth Reconstruction Model from {weight_path}")
    import torch.nn as nn
    model = UNetTCN_Full_Depth_UNetTCN(tcn_blocks=tcn_blocks, tcn_kernel=tcn_kernels)
    ckpt = torch.load(weight_path, map_location=device)
    state = ckpt.get('state_dict', ckpt)
    cleaned = {}
    for k, v in state.items():
        if k.startswith('module.'): k = k[len('module.'):]
        cleaned[k] = v
    model.load_state_dict(cleaned, strict=False)
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
    model.to(device)
    model.eval()
    return model

def get_all_sequence_dirs(base_dir, exclude_dirs=None):
    if exclude_dirs is None: exclude_dirs = []
    seq_dirs = []
    for root, dirs, files in os.walk(base_dir):
        skip = False
        for ex_dir in exclude_dirs:
            if ex_dir in root:
                skip = True; break
        if skip: continue
        if 'images' in dirs and ('depth_png' in dirs or 't_cam2_depth' in dirs):
            seq_dirs.append(root)
    return seq_dirs

def extract_and_convert_dataset_recon(source_dir, model, device, intrinsics, img_size=(224, 224), lstm_len=16, batch_size=32):
    print("=" * 60)
    print(f"▶ 타겟 시퀀스: {source_dir}")
    print("=" * 60)
    
    img_dir = os.path.join(source_dir, 'images')
    if not os.path.exists(img_dir):
        img_dir = os.path.join(source_dir, 't_cam2_rgb') # Ego-view support
        
    if not os.path.exists(img_dir):
        print(f"Images folder not found in {source_dir}")
        return

    valid_files = sorted([f for f in os.listdir(img_dir) if f.endswith('.png')], key=lambda x: int(x.split('.')[0]))
    
    if len(valid_files) >= 2:
        valid_files = valid_files[-2:]

    x_dic = {os.path.join(img_dir, f).replace('\\', '/'): {'cls_label': 0} for f in valid_files}
    print(f"Total frames found: {len(valid_files)}")

    # Fixed Dataset 사용
    dataset = Depth_Recon_RANSAC(x_dic, img_size=img_size, lstm_len=lstm_len, data_aug=False, static=False, drop_ellipses=False, train_test='test', cam_type='cam2')
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=8, pin_memory=True, drop_last=False)
    
    ransac_dir = os.path.join(source_dir, "depth_recon_ransac")
    os.makedirs(ransac_dir, exist_ok=True)
    
    fx, fy, cx, cy = intrinsics
    scale_x, scale_y = img_size[1] / 640.0, img_size[0] / 480.0
    fx_s, fy_s, cx_s, cy_s = fx*scale_x, fy*scale_y, cx*scale_x, cy*scale_y
    
    for batch_data in tqdm(dataloader, desc="RANSAC Processing"):
        rgb_in = batch_data['rgb_input'].to(device)
        depth_in = batch_data['depth_input'].to(device)
        cur_files = batch_data['cur_file']
        
        with torch.no_grad():
            outputs = model(rgb_in, depth_in)
            recon_depth = outputs[0] # [B, T, 1, H, W]
            
        for b in range(recon_depth.shape[0]):
            filename = os.path.basename(cur_files[b])
            last_pred = recon_depth[b, -1, 0].cpu().numpy()
            
            normalized, _, _, _ = table_relative_normalization(last_pred, fx_s, fy_s, cx_s, cy_s)
            
            # 16-bit 저장
            normalized_uint16 = (normalized * 65535.0).astype(np.uint16)
            cv2.imwrite(os.path.join(ransac_dir, filename), normalized_uint16)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # parser.add_argument('--base_dir', type=str, default='/mnt/RobustIntentionData230511/intention_data_noisy_trials')
    # parser.add_argument('--base_dir', type=str, default='/mnt/RobustIntentionData230511/real_intention_data/0219_train_data/2026_02_19_12_23_21')
    parser.add_argument('--base_dir', type=str, default='/mnt/RobustIntentionData230511/real_intention_data/0219_train_data/2026_02_19_16_45_18')
    parser.add_argument('--weight_path', type=str, default='/home/junhee/Sim2Real_Intentions/logs/30_11_2025_17_58_07/weights/37.pt')
    parser.add_argument('--exclude', type=str, nargs='*', default=[])
    # '2025-11-11_11-44-20',
    #                                                                 '7_trials',
    #                                                                 '2025-11-19_20-58-53_large3',
    #                                                                 '8_trials_gloves',
    #                                                                 '2025-11-12_09-07-34',
    #                                                                 ])
    parser.add_argument('--lstm_len', type=int, default=16)
    parser.add_argument('--batch_size', type=int, default=4)
    args = parser.parse_args()
    
    # D435 Intrinsics (cam2)
    INTRINSICS = (614.4547729492188, 614.424072265625, 320.8232421875, 238.2693634033203)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    model = load_recon_model(args.weight_path, device)
    seq_dirs = get_all_sequence_dirs(args.base_dir, exclude_dirs=args.exclude)
    
    for seq_dir in seq_dirs:
        extract_and_convert_dataset_recon(seq_dir, model, device, INTRINSICS, lstm_len=args.lstm_len, batch_size=args.batch_size)
