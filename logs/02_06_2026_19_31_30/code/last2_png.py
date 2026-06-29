"""
last2_png.py
============
DepthRecon_Ransac.py의 메인 파이프라인(extract_and_convert_dataset_recon)은
Depth_Recon_Hard 데이터셋의 __len__이 N - lstm_len - 1 을 반환하므로,
마지막 2개 프레임(N-2, N-1)의 depth_recon_ransac PNG가 누락됨.

이 스크립트는 해당 마지막 2개 프레임만 추가로 생성하고,
전체 데이터로 real_all_depth_recon_ransac.mp4를 생성합니다.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "3,4"
import sys
import argparse
import cv2
import numpy as np
import torch
import torchvision.transforms as transforms
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from models import *

# DepthRecon_Ransac.py에서 그대로 가져온 함수들
from DepthRecon_Ransac import (
    table_relative_normalization,
    load_recon_model,
    get_all_sequence_dirs,
)


def process_depth_for_inference(depth_img):
    """Depth_Recon_Hard.process_depth와 동일 (test, cam2, static=False, data_aug=False)"""
    depth_img = (depth_img / 1000.0).astype(np.float32)
    depth_img = np.clip(depth_img, 0.0, 1.0)
    return depth_img


def build_input_window(img_dir, frame_names, img_size=(224, 224)):
    """
    주어진 프레임 이름 리스트에 대해 모델 입력 텐서를 직접 구성.
    Depth_Recon_Hard.__getitem__의 test 모드 전처리와 동일.
    """
    out_rgb = []
    out_depth = []

    # img_dir에서 depth_png 폴더 경로 결정
    if "images" in img_dir:
        depth_dir = img_dir.replace("images", "depth_png")
    elif "rgb" in img_dir:
        depth_dir = img_dir.replace("rgb", "depth")
    else:
        depth_dir = img_dir

    for fname in frame_names:
        # RGB 읽기
        rgb_path = os.path.join(img_dir, f"{fname}.png")
        rgb_img = cv2.imread(rgb_path)
        if rgb_img is None:
            rgb_path = os.path.join(img_dir, f"{fname}.jpg")
            rgb_img = cv2.imread(rgb_path)
        if rgb_img is None:
            rgb_img = np.zeros((img_size[0], img_size[1], 3), dtype=np.uint8)
        else:
            rgb_img = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2RGB)

        # Depth 읽기
        depth_path = os.path.join(depth_dir, f"{fname}.png")
        depth_img = cv2.imread(depth_path, cv2.IMREAD_ANYDEPTH)
        if depth_img is None:
            depth_img = np.zeros((img_size[0], img_size[1]), dtype=np.uint16)
        elif depth_img.ndim == 3:
            depth_img = depth_img[:, :, 0]

        # Depth 전처리
        depth_img = process_depth_for_inference(depth_img)

        # Resize
        if rgb_img.shape[0:2] != (img_size[0], img_size[1]):
            rgb_img = cv2.resize(rgb_img, (img_size[1], img_size[0]), interpolation=cv2.INTER_NEAREST)
        if depth_img.shape != (img_size[0], img_size[1]):
            depth_img = cv2.resize(depth_img, (img_size[1], img_size[0]), interpolation=cv2.INTER_NEAREST)

        # Tensor 변환
        rgb_tensor = transforms.ToTensor()(rgb_img)
        depth_tensor = torch.from_numpy(depth_img.astype(np.float32)).unsqueeze(0)

        out_rgb.append(rgb_tensor)
        out_depth.append(depth_tensor)

    rgb_input = torch.stack(out_rgb).unsqueeze(0)
    depth_input = torch.stack(out_depth).unsqueeze(0)

    return rgb_input, depth_input


def generate_video_from_all_pngs(ransac_dir, target_save_dir, img_size=(224, 224)):
    """
    ransac_dir 내 모든 PNG를 번호 순으로 읽어 real_all_depth_recon_ransac.mp4 생성.
    """
    all_pngs = sorted(
        [f for f in os.listdir(ransac_dir) if f.endswith('.png')],
        key=lambda x: int(os.path.splitext(x)[0])
    )
    if len(all_pngs) == 0:
        print(f"  ⚠️ No PNG files in {ransac_dir}, skipping video generation")
        return

    video_path = os.path.join(target_save_dir, "real_all_depth_recon_ransac.mp4")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(video_path, fourcc, 30.0, (img_size[1], img_size[0]))

    for png_name in tqdm(all_pngs, desc="Generating real_all video"):
        ransac_img = cv2.imread(os.path.join(ransac_dir, png_name), cv2.IMREAD_ANYDEPTH)
        if ransac_img is None:
            writer.write(np.zeros((img_size[0], img_size[1], 3), dtype=np.uint8))
            continue
        ransac_float = (ransac_img / 1000.0).astype(np.float32)
        ransac_vis = (np.clip(ransac_float, 0.0, 1.0) * 255).astype(np.uint8)
        ransac_color = cv2.applyColorMap(ransac_vis, cv2.COLORMAP_JET)
        ransac_color[ransac_img == 0] = [0, 0, 0]
        writer.write(ransac_color)

    writer.release()
    print(f"  ✔️ Video saved: {video_path} ({len(all_pngs)} frames)")


def generate_last2_frames(source_dir, model, device, intrinsics,
                           save_base_dir=None, source_base_dir=None,
                           img_size=(224, 224), lstm_len=16):
    """
    각 시퀀스에 대해 마지막 2개 프레임의 depth_recon_ransac PNG를 생성하고,
    전체 데이터로 real_all_depth_recon_ransac.mp4를 생성.
    """
    print("=" * 60)
    print(f"▶ [LAST 2 FRAMES] 타겟 시퀀스: {source_dir}")
    print("=" * 60)

    img_dir = os.path.join(source_dir, 'images')
    if not os.path.exists(img_dir):
        img_dir = os.path.join(source_dir, 'rgb')
        if not os.path.exists(img_dir):
            print(f"Images/rgb folder not found in {source_dir}")
            return

    valid_files = [f for f in os.listdir(img_dir) if f.endswith('.png') or f.endswith('.jpg')]
    if len(valid_files) < lstm_len + 1:
        print(f"Skipping {source_dir} (Not enough frames: {len(valid_files)} < {lstm_len + 1})")
        return
    valid_files.sort(key=lambda x: int(os.path.splitext(x)[0]))

    total_frames = len(valid_files)

    # 누락된 프레임: N-2, N-1
    missing_frame_names = []
    for offset in [2, 1]:
        file_idx = total_frames - offset
        fname = os.path.splitext(valid_files[file_idx])[0]
        missing_frame_names.append(fname)

    print(f"  총 프레임 수: {total_frames}")
    print(f"  누락 프레임: {missing_frame_names}")

    # 저장 경로 설정 (원본 파이프라인과 동일한 구조)
    if save_base_dir and source_base_dir:
        rel_path = os.path.relpath(source_dir, source_base_dir)
        target_save_dir = os.path.join(save_base_dir, rel_path)
    else:
        target_save_dir = os.path.join(source_dir, "depth_recon_ransac")

    # depth_recon_ransac 하위 폴더에 PNG 저장
    ransac_dir = os.path.join(target_save_dir, "depth_recon_ransac")
    os.makedirs(ransac_dir, exist_ok=True)

    fx, fy, cx, cy = intrinsics
    scale_x = img_size[1] / 640.0
    scale_y = img_size[0] / 480.0
    fx_scaled = fx * scale_x
    fy_scaled = fy * scale_y
    cx_scaled = cx * scale_x
    cy_scaled = cy * scale_y

    # 파일명 → valid_files 인덱스 매핑
    file_name_to_idx = {os.path.splitext(f)[0]: i for i, f in enumerate(valid_files)}

    generated_count = 0
    for missing_name in missing_frame_names:
        dst_file = os.path.join(ransac_dir, f"{missing_name}.png")
        if os.path.exists(dst_file):
            print(f"  ⏭️ Already exists: {dst_file}")
            continue

        missing_num = int(missing_name)

        # 입력 윈도우: [missing_num - (lstm_len-1), ..., missing_num]
        window_frame_names = []
        for i in range(lstm_len):
            frame_num = missing_num - (lstm_len - 1) + i
            window_frame_names.append(str(frame_num))

        # 모든 윈도우 프레임이 존재하는지 확인
        all_exist = all(fn in file_name_to_idx for fn in window_frame_names)
        if not all_exist:
            print(f"  ⚠️ Some window frames missing for {missing_name}, skipping")
            continue

        # 입력 텐서 직접 구성
        rgb_input, depth_input = build_input_window(img_dir, window_frame_names, img_size)
        rgb_input = rgb_input.to(device)
        depth_input = depth_input.to(device)

        with torch.no_grad():
            recon_depth, _, _, _ = model(rgb_input, depth_input)

        # 모델 출력의 마지막 프레임이 missing_num에 해당
        last_pred_frame = recon_depth[0, -1, 0].cpu().numpy()

        # RANSAC 정규화 + 저장
        normalized, _, _, _ = table_relative_normalization(
            last_pred_frame, fx_scaled, fy_scaled, cx_scaled, cy_scaled
        )
        normalized_uint16 = (normalized * 1000.0).astype(np.uint16)
        cv2.imwrite(dst_file, normalized_uint16)
        print(f"  ✔️ Saved: {dst_file}")
        generated_count += 1

    print(f"  ✔️ [LAST 2] {generated_count} new PNGs generated for {source_dir}")

    # 전체 데이터로 real_all_depth_recon_ransac.mp4 생성
    print(f"\n  ▶ Generating real_all_depth_recon_ransac.mp4...")
    generate_video_from_all_pngs(ransac_dir, target_save_dir, img_size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate the last 2 missing depth_recon_ransac PNGs + real_all video"
    )

    # parser.add_argument('--base_dir', type=str,
    #                     default='/mnt/RobustIntentionData230511/intention_data_noisy_trials',
    #                     help="Base directory containing multiple sequences")
    # parser.add_argument('--save_dir', type=str,
    #                     default='/mnt/RobustIntentionData230511/DepthRecon_SimData',
    #                     help="Directory to save reconstructed results")

    # TARGET_SEQUENCES = [
    #     # "1_trials",
    #     # "2_trials",
    #     "3_trials",
    #     "4_trials",
    #     "6_trials",
    #     "7_trials",
    #     "11_trials_gloves",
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
    # parser.add_argument('--save_dir', type=str, default='/mnt/RobustIntentionData230511/DepthRecon_KaistRealData', help="Directory to save reconstructed results")

    # TARGET_SEQUENCES = [
    #     "background",
    #     "gloves",
    #     "multi_objs",
    #     "single_obj",
    # ]

    parser.add_argument('--base_dir', type=str, default='/mnt/RobustIntentionData230511/real_intention_data/0219_train_data', help="Base directory containing multiple sequences")
    parser.add_argument('--save_dir', type=str, default='/mnt/RobustIntentionData230511/DepthReconRansac_SeoulRealData', help="Directory to save reconstructed results")

    TARGET_SEQUENCES = [
        "2026_02_19_12_23_21",
        "2026_02_19_16_45_18",
    ]

    parser.add_argument('--exclude', type=str, nargs='*', default=[],
                        help="Subdirectories to exclude")
    parser.add_argument('--weight_path', type=str,
                        default='/home/junhee/Sim2Real_Intentions/best_model_log/depth_recon_weight/6.pt',
                        help='Recon model weight path')
    parser.add_argument('--tcn_blocks', type=int, nargs='+', default=[1,1,2,3,3])
    parser.add_argument('--tcn_kernels', type=int, nargs='+', default=[3,3,3,3,3])
    parser.add_argument('--lstm_len', type=int, default=16)

    args = parser.parse_args()

    BASE_DIR = args.base_dir
    WEIGHT_PATH = args.weight_path

    CAMERA_INTRINSICS = (614.4547729492188, 614.424072265625, 320.8232421875, 238.2693634033203)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    model = load_recon_model(WEIGHT_PATH, device,
                              tcn_blocks=args.tcn_blocks,
                              tcn_kernels=args.tcn_kernels)

    seq_dirs = []
    for seq in TARGET_SEQUENCES:
        full_path = os.path.join(BASE_DIR, seq)
        if not os.path.exists(full_path):
            print(f"Warning: {full_path} does not exist, skipping.")
            continue
        found = get_all_sequence_dirs(full_path)
        seq_dirs.extend(found)

    print(f"Found {len(seq_dirs)} sequence directories to process")

    for seq_dir in tqdm(seq_dirs, desc="Processing last 2 frames"):
        generate_last2_frames(
            source_dir=seq_dir,
            model=model,
            device=device,
            intrinsics=CAMERA_INTRINSICS,
            save_base_dir=args.save_dir,
            source_base_dir=BASE_DIR,
            img_size=(224, 224),
            lstm_len=args.lstm_len,
        )

    print("\n✔️ All sequences processed. Last 2 missing PNGs + real_all video generated.")
