import cv2
import glob
import numpy as np
import os
import matplotlib.pyplot as plt
from datetime import datetime
from tqdm import tqdm

# ======================================================
# ▼▼▼  여기에 직접 설정  ▼▼▼
# ======================================================

# 분석할 폴더 목록
# 형식: {"label": "라벨", "path": "폴더 경로", "color": "색상"}
FOLDER_CONFIGS = [
    # {
    #     "label": "OLD (pr=0.15)",
    #     "path": "/mnt/RobustIntentionData230511/intention_data_noisy_trials/1_trials/depth_stereo_recon_ransac",
    #     "color": "blue",
    # },
    {
        "label": "Seoul",
        "path": "/mnt/RobustIntentionData230511/real_intention_data/0219_train_data/2026_02_19_12_23_21/depth_recon",
        "color": "red",
    },
    {
        "label": "old-max-height1 (glove_hand_mixed)",
        "path": "/mnt/RobustIntentionData230511/intention_data_noisy_trials/old-max-height1 (glove_hand_mixed)/depth_png",
        "color": "green",
    },
]

NUM_FRAMES = 500   # 폴더 전체에서 균등 샘플링할 프레임 수 (None이면 전체 사용)


# ======================================================
# ▲▲▲  설정 끝  ▲▲▲
# ======================================================


# =====================================================================
# 이하 plot_depth_comparison.py와 동일한 함수
# =====================================================================

def get_depth_distribution(folder):
    files = sorted(glob.glob(os.path.join(folder, "*.png")))
    if not files:
        print(f"No PNGs in {folder}")
        return None

    # 균등 샘플링
    if NUM_FRAMES is not None and len(files) > NUM_FRAMES:
        indices = np.linspace(0, len(files) - 1, NUM_FRAMES, dtype=int)
        files = [files[i] for i in indices]
    print(f"  {len(files)}개 프레임 읽는 중...")

    vals = []
    for f in tqdm(files, desc=f"Processing {os.path.basename(folder)}"):
        img = cv2.imread(f, cv2.IMREAD_ANYDEPTH)
        if img is not None:
            # Exclude 0 (background/removed table)
            valid = img[img > 0]
            if len(valid) > 0:
                vals.append(valid)
    
    if not vals:
        return None
    
    print(f"  {len(vals)}개 배열 병합 중 (시간이 다소 걸릴 수 있습니다)...")
    concatenated = np.concatenate(vals) / 1000.0  # Convert to meters/scale (0-1.0)
    print("  병합 완료!")
    return concatenated

def plot_single_dist(vals, label, color, save_path, y_limit, use_log=False, title_prefix=""):
    plt.figure(figsize=(10, 6))
    bins = np.linspace(0, 1.0, 51)
    scale_label = "(Log Scale)" if use_log else "(Linear Scale)"
    plt.hist(vals, bins=bins, alpha=0.7, label=label, color=color, density=True, log=use_log)
    
    plt.title(f"{title_prefix} Depth Distribution {scale_label}", fontsize=14)
    plt.xlabel("Depth Value (0.0 - 1.0)", fontsize=12)
    plt.ylabel(f"Density {scale_label}", fontsize=12)
    
    if use_log:
        plt.ylim(10**-4, y_limit)
    else:
        plt.ylim(0, y_limit)
        
    plt.legend()
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    stats_text = (f"Mean: {np.mean(vals):.3f}\n"
                  f"Std: {np.std(vals):.3f}\n"
                  f"Min: {np.min(vals):.3f}\n"
                  f"Max: {np.max(vals):.3f}")
    plt.text(0.05, 0.95, stats_text, transform=plt.gca().transAxes, 
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    plt.savefig(save_path)
    plt.close()

def plot_comparison_all(folder_configs):
    """
    folder_configs: List of dicts e.g. [{"label": "Old", "path": "...", "color": "blue"}]
    """
    base_plot_dir = "ransac_plot"
    os.makedirs(base_plot_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    target_dir = os.path.join(base_plot_dir, timestamp)
    os.makedirs(target_dir, exist_ok=True)

    print(f"Collecting data from {len(folder_configs)} folders...")
    
    all_data = []
    for config in folder_configs:
        vals = get_depth_distribution(config["path"])
        if vals is not None:
            all_data.append({
                "label": config["label"],
                "vals": vals,
                "color": config.get("color", "blue")
            })
    
    if not all_data:
        print("No data to plot.")
        return
        
    bins = np.linspace(0, 1.0, 51)
    
    densities = []
    for entry in all_data:
        hist, _ = np.histogram(entry["vals"], bins=bins, density=True)
        densities.append(np.max(hist))
    
    max_density = max(densities) * 1.2

    # Individual plots (Linear & Log)
    print("개별 그래프 그리는 중...")
    for entry in tqdm(all_data, desc="Individual Plots"):
        label = entry["label"]
        vals = entry["vals"]
        color = entry["color"]
        
        plot_single_dist(vals, label, color, 
                         os.path.join(target_dir, f"{label.lower().replace(' ', '_')}_linear.png"), 
                         max_density, use_log=False, title_prefix=label)
        plot_single_dist(vals, label, color, 
                         os.path.join(target_dir, f"{label.lower().replace(' ', '_')}_log.png"), 
                         max_density, use_log=True, title_prefix=label)

    # Overlaid Comparison (both scales)
    print("비교 그래프 그리는 중...")
    for scale in [False, True]:
        scale_suffix = "log" if scale else "linear"
        plt.figure(figsize=(12, 6))
        for entry in all_data:
            min_val = np.min(entry["vals"])
            max_val = np.max(entry["vals"])
            # 라벨에 Min, Max 정보 추가
            legend_label = f'{entry["label"]} (Min: {min_val:.3f}, Max: {max_val:.3f})'
            plt.hist(entry["vals"], bins=bins, alpha=0.3, label=legend_label, color=entry["color"], density=True, log=scale)
        
        plt.title(f"Depth Distribution Comparison ({scale_suffix.capitalize()} Scale)", fontsize=15)
        plt.xlabel("Depth Value (0.0 - 1.0)")
        plt.ylabel(f"Density ({scale_suffix.capitalize()})")
        
        if scale:
            plt.ylim(10**-4, max_density)
        else:
            plt.ylim(0, max_density)
            
        plt.legend()
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        plt.savefig(os.path.join(target_dir, f"comparison_all_{scale_suffix}.png"))
        plt.close()

    print(f"\nAll plots saved in: {target_dir}")


if __name__ == "__main__":
    plot_comparison_all(FOLDER_CONFIGS)
