import os
import cv2
import numpy as np
import argparse

def convert_depth_to_rgb(folder_path, idx, save_dir="/home/junhee/Sim2Real_Intentions/depth2rgb_imags"):
    if not os.path.exists(folder_path):
        print(f"Error: The folder '{folder_path}' does not exist.")
        return
        
    # 저장할 폴더가 없으면 자동 생성
    os.makedirs(save_dir, exist_ok=True)
        
    # PNG 파일들을 숫자 오름차순으로 정렬
    pngs = sorted([f for f in os.listdir(folder_path) if f.endswith('.png')], 
                  key=lambda x: int(os.path.splitext(x)[0]))
    
    if not pngs:
        print(f"No PNG files found in {folder_path}")
        return
        
    if idx < 0 or idx >= len(pngs):
        print(f"Error: Index {idx} is out of bounds. The folder has {len(pngs)} PNG files (0 ~ {len(pngs)-1}).")
        return
    
    target_file = pngs[idx]
    depth_path = os.path.join(folder_path, target_file)
    print(f"Loading '{target_file}' from index {idx}...")
    
    ransac_img = cv2.imread(depth_path, cv2.IMREAD_ANYDEPTH)
    if ransac_img is None:
        print(f"Failed to read {depth_path}")
        return
        
    # Depth_Recon 코드의 시각화 로직과 동일하게 스케일링
    ransac_float = (ransac_img / 1000.0).astype(np.float32)
    ransac_vis = (np.clip(ransac_float, 0.0, 1.0) * 255).astype(np.uint8)
    
    # JET 컬러맵 적용 (파란색=낮음, 빨간색=높음)
    ransac_color = cv2.applyColorMap(ransac_vis, cv2.COLORMAP_JET)
    
    # 원본 값이 0(배경 등 제거된 영역)인 부분은 검은색(0, 0, 0)으로 처리
    ransac_color[ransac_img == 0] = [0, 0, 0]
    
    # 원본 폴더의 가장 하위 이름(가장 마지막 폴더명) 추출
    parent_folder_name = os.path.basename(os.path.normpath(folder_path))
    
    # 원본 파일명에 폴더 이름과 _rgb를 붙여서 지정된 폴더에 저장
    save_name = os.path.join(save_dir, f"{parent_folder_name}_{os.path.splitext(target_file)[0]}_rgb.png")
    cv2.imwrite(save_name, ransac_color)
    print(f"✔️ Successfully converted and saved RGB image to '{save_name}'")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert specific Depth PNG to colored RGB Image")
    parser.add_argument("--idx", type=int, required=True, help="Index of the PNG file to convert (0-based)")
    parser.add_argument("--folder", type=str, default="/mnt/RobustIntentionData230511/intention_data_noisy_trials/1_trials/depth_stereo_recon_ransac_20260511_003819_table_norm_apm002_pr045", help="Target depth directory")
    parser.add_argument("--out_dir", type=str, default="/home/junhee/Sim2Real_Intentions/depth2rgb_imags", help="Directory to save the RGB image")
    
    args = parser.parse_args()
    
    convert_depth_to_rgb(args.folder, args.idx, args.out_dir)
