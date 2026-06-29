"""
두 RANSAC 스크립트로 생성된 depth 데이터를 비교합니다.

- backup: DepthRecon_Ransac_20260430_005438.py  (physical_range=0.15, 공식A)
- current: DepthRecon_Ransac_camera_table_based.py (physical_range=0.15, base_mode=table, 공식B)

사용법:
  python compare_ransac_outputs.py \
    --dir_a  <backup으로 생성된 depth 폴더> \
    --dir_b  <current로 생성된 depth 폴더> \
    --n_samples 200
"""

import os
import argparse
import cv2
import numpy as np
from tqdm import tqdm


def load_png_as_float(path):
    img = cv2.imread(path, cv2.IMREAD_ANYDEPTH)
    if img is None:
        return None
    return (img / 1000.0).astype(np.float32)


def compare_dirs(dir_a, dir_b, n_samples=None):
    files_a = set(f for f in os.listdir(dir_a) if f.endswith('.png'))
    files_b = set(f for f in os.listdir(dir_b) if f.endswith('.png'))
    common = sorted(files_a & files_b, key=lambda x: int(os.path.splitext(x)[0]))

    print(f"Dir A: {dir_a}  ({len(files_a)} PNGs)")
    print(f"Dir B: {dir_b}  ({len(files_b)} PNGs)")
    print(f"공통 파일 수: {len(common)}")

    if not common:
        print("공통 파일이 없습니다. 폴더 경로를 확인하세요.")
        return

    if n_samples and n_samples < len(common):
        step = len(common) // n_samples
        common = common[::step][:n_samples]

    mae_list, mse_list, max_diff_list = [], [], []
    nonzero_overlap_list = []
    mean_a_list, mean_b_list = [], []

    for fname in tqdm(common, desc="비교 중"):
        fa = load_png_as_float(os.path.join(dir_a, fname))
        fb = load_png_as_float(os.path.join(dir_b, fname))
        if fa is None or fb is None:
            continue

        # 둘 다 유효한(nonzero) 픽셀만
        mask_a = fa > 0
        mask_b = fb > 0
        overlap = mask_a & mask_b

        if overlap.sum() == 0:
            continue

        diff = np.abs(fa[overlap] - fb[overlap])
        mae_list.append(diff.mean())
        mse_list.append((diff ** 2).mean())
        max_diff_list.append(diff.max())
        mean_a_list.append(fa[mask_a].mean())
        mean_b_list.append(fb[mask_b].mean())

        # IoU-like overlap ratio
        union = mask_a | mask_b
        nonzero_overlap_list.append(overlap.sum() / union.sum())

    print("\n" + "=" * 55)
    print("       픽셀 수준 통계 (nonzero 픽셀 기준)")
    print("=" * 55)
    print(f"  샘플 수            : {len(mae_list)}")
    print(f"  평균 MAE           : {np.mean(mae_list):.5f}  (정규화 0~1 기준)")
    print(f"  평균 RMSE          : {np.sqrt(np.mean(mse_list)):.5f}")
    print(f"  평균 Max Diff      : {np.mean(max_diff_list):.5f}")
    print(f"  마스크 IoU (평균)  : {np.mean(nonzero_overlap_list):.4f}")
    print(f"  Dir A 평균값       : {np.mean(mean_a_list):.5f}")
    print(f"  Dir B 평균값       : {np.mean(mean_b_list):.5f}")
    print("=" * 55)

    # 판단
    mean_mae = np.mean(mae_list)
    mean_iou = np.mean(nonzero_overlap_list)
    if mean_mae < 0.005 and mean_iou > 0.95:
        print("\n✅ 결론: 두 데이터는 실질적으로 동일합니다.")
    elif mean_mae < 0.02 and mean_iou > 0.85:
        print("\n⚠️  결론: 매우 유사하지만 완전히 동일하지는 않습니다.")
    else:
        print("\n❌ 결론: 두 데이터는 유의미하게 다릅니다.")

    print(f"\n[참고] 정규화 공식 비교:")
    print("  Backup (20260430) : (x + 0.02) / (0.15 + 0.02) = (x + 0.02) / 0.17")
    print("  Current (table)   : (x - 0.02) / (0.15 - 0.02) = (x - 0.02) / 0.13")
    print("  → 공식이 다르므로 데이터도 다를 것으로 예상됩니다.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir_a", required=True, help="Backup 스크립트로 생성된 depth 폴더")
    parser.add_argument("--dir_b", required=True, help="Current 스크립트(PR=0.15)로 생성된 depth 폴더")
    parser.add_argument("--n_samples", type=int, default=300, help="비교할 최대 샘플 수")
    args = parser.parse_args()

    compare_dirs(args.dir_a, args.dir_b, args.n_samples)
