import os
import shutil

# 베이스 디렉토리 목록
base_dirs = [
    # "/mnt/RobustIntentionData230511/intention_data_noisy_trials/13_trials",
    "/mnt/RobustIntentionData230511/intention_data_noisy_trials/2025-11-11_11-44-20",
    "/mnt/RobustIntentionData230511/intention_data_noisy_trials/2025-11-11_18-32-32",
    "/mnt/RobustIntentionData230511/intention_data_noisy_trials/2025-11-11_20-31-21",
    "/mnt/RobustIntentionData230511/intention_data_noisy_trials/2025-11-12_02-12-25",
    "/mnt/RobustIntentionData230511/intention_data_noisy_trials/2025-11-12_09-07-34",
    "/mnt/RobustIntentionData230511/intention_data_noisy_trials/2025-11-12_16-11-09",
    "/mnt/RobustIntentionData230511/intention_data_noisy_trials/2025-11-12_23-56-48",
    "/mnt/RobustIntentionData230511/intention_data_noisy_trials/2025-11-13_12-32-44",
    "/mnt/RobustIntentionData230511/intention_data_noisy_trials/2025-11-18_20-03-58_large1",
    "/mnt/RobustIntentionData230511/intention_data_noisy_trials/2025-11-19_12-24-24_large2",
    "/mnt/RobustIntentionData230511/intention_data_noisy_trials/2025-11-19_20-58-53_large3",
    "/mnt/RobustIntentionData230511/intention_data_noisy_trials/2025-11-20_21-43-18_large4",
    "/mnt/RobustIntentionData230511/intention_data_noisy_trials/2025-11-21_15-08-46_large5",
    "/mnt/RobustIntentionData230511/intention_data_noisy_trials/2025-11-22_00-14-49_large6"
]

# 삭제할 대상 목록 (base_dir 기준 상대 경로)
targets = [
    "depth_stereo_recon_masked_20260425_223104",
    "depth_stereo_recon_masked_20260425_225011",
    "depth_stereo_recon_masked_20260425_225847",
    "depth_stereo_recon_masked_20260425_231032",
    "depth_stereo_recon_masked_20260425_231813",
    "depth_stereo_recon_ransac_20260422_220654/recon_only",
    "depth_stereo_recon_ransac_20260422_220713",
    "depth_stereo_recon_ransac_20260423_032720",
    "depth_stereo_recon_ransac_20260423_112131",
    "depth_stereo_recon_ransac_20260424_141239",
    "depth_stereo_recon_ransac_20260425_214219",
    "depth_stereo_recon_ransac_20260430_002457",
    "depth_stereo_recon_ransac_20260430_004109",
    "depth_stereo_recon_ransac_20260430_005437",
    "depth_stereo_recon_ransac_20260430_111117_apm02_pr45",
    "depth_stereo_recon_ransac_20260430_112035_apm02_pr45",
    "depth_stereo_recon_ransac_20260501_150059_apm02_pr3",
    "depth_stereo_recon_ransac_20260501_151229_apm02_pr3",
    "depth_stereo_recon_ransac_20260502_133142_apm02_pr8",
    "depth_stereo_recon_ransac_20260503_104344_apm02_pr8",
    "depth_stereo_recon_ransac_20260503_105951_apm02_pr8",
    "depth_stereo_recon_ransac_20260503_113723_apm02_pr8",
    "depth_stereo_recon_ransac_20260503_193438_table_norm_apm02_pr45",
    "depth_stereo_recon_ransac_20260503_203643_table_norm_apm02_pr45",
    "depth_stereo_recon_ransac_20260503_210336_camera_nonorm_apm02_pr45",
    "depth_stereo_recon_ransac_20260504_001110_table_noswap_norm_apm002_pr045",
    "depth_stereo_recon_ransac_20260504_002102_camera_noswap_nonorm_apm001_pr045",
    "depth_stereo_recon_ransac_20260504_012712_camera_nonorm_apm002_pr10",
    "depth_stereo_recon_ransac_20260504_012846_camera_nonorm_apm002_pr10",
    "depth_stereo_recon_ransac_20260505_150259_table_nonorm_apm002_pr10",
    "depth_stereo_recon_ransac_20260505_152310_table_nonorm_apm002_pr10",
    "depth_stereo_recon_ransac_20260505_153453_table_nonorm_apm002_pr10",
    "depth_stereo_recon_ransac_20260506_230018",
    "depth_stereo_recon_ransac_20260506_232920_table_norm_apm002_pr04",
    "depth_stereo_recon_ransac_20260506_234229_table_norm_apm002_pr04",
    "depth_stereo_recon_ransac_20260509_150117_table_norm_apm002_pr03",
    "depth_stereo_recon_ransac_20260509_150856_table_norm_apm002_pr03",
    "depth_stereo_recon_ransac_20260510_200409_table_norm_apm002_pr03",
    "depth_stereo_recon_ransac_20260510_200916_table_norm_apm002_pr03",
    "depth_stereo_recon_ransac_20260510_201150_table_norm_apm002_pr03",
    "depth_stereo_recon_ransac_20260510_220041_table_norm_apm002_pr045",
    "depth_stereo_recon_ransac_20260510_235937_table_norm_apm002_pr015",
    "depth_stereo_recon_ransac_20260511_001935_table_norm_apm002_pr015",
    "depth_stereo_recon_ransac_20260511_001935_table_norm_apm002_pr030",
    "depth_stereo_recon_ransac_20260511_001935_table_norm_apm002_pr045",
    "depth_stereo_recon_ransac_20260510_201151_table_norm_apm002_pr03",
    "depth_stereo_recon_ransac_20260510_220040_table_norm_apm002_pr045",
    "depth_stereo_recon_ransac_20260510_235936_table_norm_apm002_pr015",
    
    # "depth_stereo_recon_ransac_range_modify_20260421_212515",
    # "depth_stereo_recon_ransac_range_modify_20260422_161614",
    # "depth_stereo_recon_ransac_range_modify_20260422_164502",
    # "depth_stereo_recon_ransac_range_modify_20260424_115641",
    # "depth_stereo_recon_ransac_range_modify_20260424_151059",
    # "depth_stereo_recon_ransac_range_modify_20260425_180349",
    # "depth_stereo_recon_masked_20260425_231813.mp4",
    # "depth_stereo_recon_ransac_20260422_220713.mp4",
    # "depth_stereo_recon_ransac_20260423_032720.mp4",
    # "depth_stereo_recon_ransac_20260423_112131.mp4",
    # "depth_stereo_recon_ransac_20260424_141239.mp4",
    # "depth_stereo_recon_ransac_20260430_005437.mp4",
    # "depth_stereo_recon_ransac_20260430_112035_apm02_pr45.mp4",
    # "depth_stereo_recon_ransac_20260501_151229_apm02_pr3.mp4",
    # "depth_stereo_recon_ransac_20260502_133142_apm02_pr8.mp4",
    # "depth_stereo_recon_ransac_20260503_105951_apm02_pr8.mp4",
    # "depth_stereo_recon_ransac_20260503_113723_apm02_pr8.mp4",
    # "depth_stereo_recon_ransac_20260504_012846_camera_nonorm_apm002_pr10.mp4",
    # "depth_stereo_recon_ransac_20260505_153453_table_nonorm_apm002_pr10.mp4",
    # "depth_stereo_recon_ransac_20260506_234229_table_norm_apm002_pr04.mp4",
    # "depth_stereo_recon_ransac_20260509_150856_table_norm_apm002_pr03.mp4",
    # "depth_stereo_recon_ransac_20260510_201151_table_norm_apm002_pr03.mp4",
    # "depth_stereo_recon_ransac_20260510_220040_table_norm_apm002_pr045.mp4",
    # "depth_stereo_recon_ransac_range_modify_20260421_212515.mp4",
    # "depth_stereo_recon_ransac_range_modify_20260422_164502.mp4",
    # "depth_stereo_recon_ransac_range_modify_20260424_115641.mp4",
    # "depth_stereo_recon_ransac_range_modify_20260424_151059.mp4",
    # "depth_stereo_recon_ransac_range_modify_20260425_180349.mp4",
    # "depth_stereo_recon_ransac_range_modify.mp4"
]

def delete_target(target_path):
    if not os.path.exists(target_path):
        print(f"[SKIP] 존재하지 않거나 이미 삭제됨: {target_path}")
        return
        
    try:
        if os.path.isfile(target_path) or os.path.islink(target_path):
            os.remove(target_path)
        elif os.path.isdir(target_path):
            shutil.rmtree(target_path)
        print(f"[SUCCESS] 삭제 완료: {target_path}")
    except Exception as e:
        print(f"[ERROR] 삭제 실패 {target_path}: {e}")

if __name__ == "__main__":
    print(f"총 {len(targets) * len(base_dirs)}개의 파일/폴더 삭제 프로세스를 시작합니다...\n")
    
    deleted_count = 0
    error_count = 0
    skip_count = 0
    
    for base_dir in base_dirs:
        for item in targets:
            # 주석 처리된(삭제 대상이 아닌) 빈 항목 등은 건너뛰기
            if item.startswith("#") or not item.strip():
                continue
                
            full_path = os.path.join(base_dir, item)
            if not os.path.exists(full_path):
                skip_count += 1
            else:
                try:
                    delete_target(full_path)
                    deleted_count += 1
                except:
                    error_count += 1
        
    print("\n--- 삭제 프로세스 종료 ---")
    print(f"삭제 성공: {deleted_count} 개")
    print(f"건너뜀 (이미 없음): {skip_count} 개")
    print(f"에러 발생: {error_count} 개")
