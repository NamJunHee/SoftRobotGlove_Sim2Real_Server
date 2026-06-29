import os
import cv2
import argparse
import numpy as np
from tqdm import tqdm

def create_video_from_frames(base_dir, fps=30.0):
    """
    Finds 'depth_recon_ransac' folders within base_dir and 
    creates an mp4 video out of their uint16 png files.
    """
    
    # 1. 시퀀스 폴더들 찾기 (depth_recon_ransac이 있는 곳만)
    seq_dirs = []
    for root, dirs, files in os.walk(base_dir):
        if 'depth_recon_ransac' in dirs:
            seq_dirs.append(os.path.join(root, 'depth_recon_ransac'))
            
    if not seq_dirs:
        print(f"No 'depth_recon_ransac' folders found in {base_dir}")
        return
        
    for ransac_dir in seq_dirs:
        print(f"\nProcessing directory: {ransac_dir}")
        
        # 2. png 파일들 모아서 정렬
        valid_files = [f for f in os.listdir(ransac_dir) if f.endswith('.png')]
        if not valid_files:
            print("No png files found. Skipping.")
            continue
            
        valid_files.sort(key=lambda x: int(x.split('.')[0]))
        
        # 3. 라벨 파일 로드 (parent_dir/label.txt)
        parent_dir = os.path.dirname(ransac_dir)
        label_path = os.path.join(parent_dir, "label.txt")
        labels_dict = {}
        if os.path.exists(label_path):
            try:
                # delimiter='\t' 또는 공백 대응
                data = np.loadtxt(label_path, dtype=int)
                if data.ndim == 2:
                    for row in data:
                        labels_dict[row[0]] = row[1]
                else:
                    for i, val in enumerate(data):
                        labels_dict[i] = val
            except Exception as e:
                print(f"Warning: Failed to load label.txt from {label_path}: {e}")

        # 4. 비디오 스펙 설정용 첫 프레임 로드
        first_frame_path = os.path.join(ransac_dir, valid_files[0])
        first_frame = cv2.imread(first_frame_path, cv2.IMREAD_ANYDEPTH)
        if first_frame is None:
            print(f"Failed to read image {first_frame_path}")
            continue
            
        h, w = first_frame.shape
        video_path = os.path.join(parent_dir, "depth_recon_ransac.mp4")
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(video_path, fourcc, fps, (w, h))
        
        # 5. 프레임 순회하며 비디오 작성
        for f in tqdm(valid_files, desc=f"Writing Video for {os.path.basename(parent_dir)}"):
            frame_idx = int(f.split('.')[0])
            file_path = os.path.join(ransac_dir, f)
            depth_raw = cv2.imread(file_path, cv2.IMREAD_ANYDEPTH) # uint16
            
            if depth_raw is None:
                continue
                
            # [0~65535] 범위의 uint16를 [0~1] float으로 변환
            normalized = depth_raw.astype(np.float32) / 65535.0
            
            # [0~255] 로 다시 매핑하여 JET ColorMap 적용
            vis_frame = (normalized * 255).astype(np.uint8)
            color_vis = cv2.applyColorMap(vis_frame, cv2.COLORMAP_JET)
            
            # Depth가 없는 부분(0)은 검정색으로 마스킹
            color_vis[depth_raw == 0] = [0, 0, 0]
            
            # --- 라벨 표시 추가 ---
            label_idx = labels_dict.get(frame_idx, 0) # 기본값 None(0)
            
            if label_idx == 1:
                label_text = "Grasp"
                text_color = (0, 0, 255) # Red (BGR)
            elif label_idx == 2:
                label_text = "Release"
                text_color = (0, 255, 0) # Green (BGR)
            else:
                label_text = "None"
                text_color = (0, 0, 0)   # Black (BGR)

            # 배경 박스 (텍스트 가독성을 위해 흰색 박스 추가)
            cv2.rectangle(color_vis, (5, 5), (80, 30), (255, 255, 255), -1)
            cv2.putText(color_vis, label_text, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 1, cv2.LINE_AA)
            
            writer.write(color_vis)
            
        writer.release()
        print(f"Saved video to: {video_path}")

if __name__ == "__main__":
    # 여기에 변환하려는 시퀀스 폴더의 상위 폴더(혹은 직접 폴더) 경로를 입력하세요.
    # BASE_DIR = "/mnt/RobustIntentionData230511/real_intention_data/0219_train_data/2026_02_19_12_23_21"
    # BASE_DIR = "/mnt/RobustIntentionData230511/real_intention_data/0219_train_data/2026_02_19_16_45_18"
    BASE_DIR = "/mnt/RobustIntentionData230511/real_intention_data/single_obj/jello/ego_view/HCL_unfilled/24_06_2024_12_01_58"
    # BASE_DIR = "/mnt/RobustIntentionData230511/real_intention_data/gloves/exo_poly/ego_view/HCL_unfilled/24_06_2024_12_44_21"
    # BASE_DIR = "/mnt/RobustIntentionData230511/real_intention_data/gloves/exo_poly/ego_view/HCL_unfilled/24_06_2024_12_45_38"
    FPS = 30.0
    
    create_video_from_frames(BASE_DIR, FPS)
