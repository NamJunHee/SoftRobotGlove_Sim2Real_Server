import os
import sys
import argparse
import shutil
import cv2
import numpy as np
import torch
from tqdm import tqdm
from torch.utils.data import DataLoader

# Add modules to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from models import *
from data_process.data_process_recon import Depth_Recon_Hard

def load_recon_model(weight_path, device='cuda', tcn_blocks=[1,1,2,3,3], tcn_kernels=[3,3,3,3,3]):
    print(f"Loading Depth Reconstruction Model from {weight_path}")
    model = UNetTCN_Full_Depth_UNetTCN(tcn_blocks=tcn_blocks, tcn_kernel=tcn_kernels)
    ckpt = torch.load(weight_path, map_location=device)
    state = ckpt.get('state_dict', ckpt)
    
    cleaned = {}
    for k, v in state.items():
        if k.startswith('module.'):
            k = k[len('module.'):]
        cleaned[k] = v
        
    model.load_state_dict(cleaned, strict=False)
    model.to(device)
    model.eval()
    return model

def get_all_sequence_dirs(base_dir):
    seq_dirs = []
    for root, dirs, files in os.walk(base_dir):
        if 'images' in dirs and 'depth_png' in dirs:
            seq_dirs.append(root)
    return seq_dirs

def extract_and_convert_dataset_recon_only(source_dir, model, device, img_size=(224, 224), lstm_len=16, slow_len=128, slow_stride=8):
    print("=" * 60)
    print(f"▶ 타겟 시퀀스: {source_dir}")
    print("=" * 60)
    
    img_dir = os.path.join(source_dir, 'images')
    if not os.path.exists(img_dir):
        print(f"Images folder not found in {source_dir}")
        return

    valid_files = [f for f in os.listdir(img_dir) if f.endswith('.png')]
    if len(valid_files) == 0:
        print(f"No PNG files in {img_dir}")
        return
        
    valid_files.sort(key=lambda x: int(x.split('.')[0]))
    
    x_dic = {}
    for f in valid_files:
        p = os.path.join(img_dir, f).replace('\\', '/')
        x_dic[p] = {'cls_label': 0, 'on_off_label': 0}

    print(f"Total frames found: {len(valid_files)}")
    dataset = Depth_Recon_Hard(x_dic, img_size=img_size, lstm_len=lstm_len, data_aug=False, static=False, drop_ellipses=False, train_test='test', cam_type='cam2', slow_len=slow_len, slow_stride=slow_stride)
    
    if len(dataset) <= 0:
        print(f"Skipping {source_dir} (Sequence too short for required length)")
        return
        
    dataloader = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=4, pin_memory=True, drop_last=False)
    
    recon_dir = os.path.join(source_dir, "depth_recon_png")
    os.makedirs(recon_dir, exist_ok=True)
    
    # ----------------------------------------------------
    # 비디오 라이터 준비: 원본 Depth Video & Recon Depth Video
    # ----------------------------------------------------
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    
    recon_video_path = os.path.join(source_dir, "depth_recon.mp4")
    recon_writer = cv2.VideoWriter(recon_video_path, fourcc, 30.0, (img_size[1], img_size[0]))

    orig_video_path = os.path.join(source_dir, "depth_original.mp4")
    orig_writer = cv2.VideoWriter(orig_video_path, fourcc, 30.0, (img_size[1], img_size[0]))
    
    print("\nStarting Depth Reconstruction pipeline ...")
    
    for batch_idx, batch_data in enumerate(tqdm(dataloader, desc="Dataloader Inference")):
        rgb_input = batch_data['rgb_input'].to(device)
        depth_input = batch_data['depth_input'].to(device)
        cur_files = batch_data['cur_file']
        
        with torch.no_grad():
            recon_depth, pred_depth_flat, confidence_depth, confidence_initial, cls_logits = model(rgb_input, depth_input)
            
        for b in range(recon_depth.shape[0]):
            cur_file = list(cur_files)[b]
            filename = os.path.basename(cur_file)
            
            # Recon Depth in [0, 1.0] meters 
            last_pred_frame = recon_depth[b, -1, 0].cpu().numpy()  
            # 원본 Depth in [0, 1.0] meters
            last_orig_frame = depth_input[b, -1, 0].cpu().numpy()
            
            # 1. 파일 저장 (Recon 데이터) - 미터(m) 단위의 결과를 밀리미터(mm) 스케일로 돌려놓고 uint16로 저장
            recon_uint16 = (last_pred_frame * 1000.0).astype(np.uint16)
            dst_recon_file = os.path.join(recon_dir, filename)
            cv2.imwrite(dst_recon_file, recon_uint16)
            
            # 2. Recon 시각화 프레임 기록 ([0, 1.0] m 범위를 [0, 255]로 매핑)
            vis_pred = np.clip(last_pred_frame, 0.0, 1.0)
            vis_pred_8u = (vis_pred * 255).astype(np.uint8)
            color_pred = cv2.applyColorMap(vis_pred_8u, cv2.COLORMAP_JET)
            color_pred[last_pred_frame == 0] = [0, 0, 0] # 허공은 검은색
            recon_writer.write(color_pred)

            # 3. 원본 시각화 프레임 기록
            vis_orig = np.clip(last_orig_frame, 0.0, 1.0)
            vis_orig_8u = (vis_orig * 255).astype(np.uint8)
            color_orig = cv2.applyColorMap(vis_orig_8u, cv2.COLORMAP_JET)
            color_orig[last_orig_frame == 0] = [0, 0, 0] # 허공은 검은색
            orig_writer.write(color_orig)

    recon_writer.release()
    orig_writer.release()
    print(f"✔️ Depth Reconstruction (NO RANSAC) completed for {source_dir}.")
    print(f"   - Saved PNGs to {recon_dir}")
    print(f"   - Saved Original Video to {orig_video_path}")
    print(f"   - Saved Recon Video to {recon_video_path}")

# ==========================================
# 실행 부분
# ==========================================
if __name__ == "__main__":
    # =========================================================================
    # 하드코딩 설정값 (이곳에 원하는 경로와 파라미터를 직접 입력해서 돌리세요)
    # =========================================================================
    # BASE_DIR = "/mnt/RobustIntentionData230511/real_intention_data/single_obj/jello/ego_view/HCL_unfilled/24_06_2024_12_01_58"
    BASE_DIR = "/mnt/RobustIntentionData230511/real_intention_data/0219_train_data/2026_02_19_12_23_21"
    WEIGHT_PATH = "/home/junhee/Sim2Real_Intentions/logs/30_11_2025_17_58_07/weights/37.pt"
    
    TCN_BLOCKS = [1,1,2,3,3]
    TCN_KERNELS = [3,3,3,3,3]
    LSTM_LEN = 16
    SLOW_LEN = 0
    SLOW_STRIDE = 8
    # =========================================================================

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # 1. Load Model
    model = load_recon_model(WEIGHT_PATH, device, tcn_blocks=TCN_BLOCKS, tcn_kernels=TCN_KERNELS)
    
    # 2. Get all sequence directories
    seq_dirs = get_all_sequence_dirs(BASE_DIR)
    print(f"Found {len(seq_dirs)} sequence directories in {BASE_DIR}")
    
    # 3. Process each sequence directory
    for seq_dir in seq_dirs:
        extract_and_convert_dataset_recon_only(
            source_dir=seq_dir, 
            model=model, 
            device=device, 
            img_size=(224, 224),
            lstm_len=LSTM_LEN,
            slow_len=SLOW_LEN,
            slow_stride=SLOW_STRIDE
        )
