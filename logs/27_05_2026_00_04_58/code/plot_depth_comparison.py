import cv2
import glob
import numpy as np
import os
import matplotlib.pyplot as plt
from datetime import datetime

def get_depth_distribution(folder, num_frames=100):
    files = sorted(glob.glob(os.path.join(folder, "*.png")))
    if not files:
        print(f"No PNGs in {folder}")
        return None
    
    # Take middle frames
    idx = len(files) // 2
    files = files[idx : idx + num_frames]
    
    vals = []
    for f in files:
        img = cv2.imread(f, cv2.IMREAD_ANYDEPTH)
        if img is not None:
            # Exclude 0 (background/removed table)
            valid = img[img > 0]
            if len(valid) > 0:
                vals.append(valid)
    
    if not vals:
        return None
    
    return np.concatenate(vals) / 1000.0  # Convert to meters/scale (0-1.0)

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
    for entry in all_data:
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
    for scale in [False, True]:
        scale_suffix = "log" if scale else "linear"
        plt.figure(figsize=(12, 6))
        for entry in all_data:
            min_val = np.min(entry["vals"])
            max_val = np.max(entry["vals"])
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


# =====================================================================
# Aggregation helpers
# =====================================================================
def collect_all_depth_values(seq_dirs, folder_name, num_frames_per_seq=50):
    """Aggregate depth values across multiple sequence directories."""
    all_vals = []
    found_count = 0
    for seq_dir in seq_dirs:
        target = os.path.join(seq_dir, folder_name)
        if not os.path.isdir(target):
            continue
        found_count += 1
        vals = get_depth_distribution(target, num_frames=num_frames_per_seq)
        if vals is not None:
            all_vals.append(vals)
    
    if found_count > 0:
        print(f"    [{folder_name}] Found in {found_count}/{len(seq_dirs)} sequences")
    if all_vals:
        return np.concatenate(all_vals)
    return None


def find_sequence_dirs(base_dir, sub_dirs, path_filter=None):
    """Find all leaf sequence directories (containing images + depth)."""
    seq_dirs = []
    for sub in sub_dirs:
        full_path = os.path.join(base_dir, sub)
        if not os.path.exists(full_path):
            continue
        for root, dirs, files in os.walk(full_path):
            if 'images' in dirs and ('depth_stereo' in dirs or 'depth_png' in dirs):
                seq_dirs.append(root)
            elif 'rgb' in dirs and 'depth' in dirs:
                seq_dirs.append(root)
    
    if path_filter:
        seq_dirs = [d for d in seq_dirs if path_filter in d]
    
    return seq_dirs


if __name__ == "__main__":
    # ========== Define all JOBS to aggregate ==========
    JOBS = [
        ("/mnt/RobustIntentionData230511/intention_data_noisy_trials", 
         ["1_trials",
          "2_trials",
          "3_trials",
          "4_trials",
          "6_trials",
          "7_trials",
          "11_trials_gloves",
          "13_trials_gloves",
          "2025-11-11_11-44-20",
          "2025-11-11_18-32-32",
          "2025-11-11_20-31-21",
          "2025-11-12_02-12-25",
          "2025-11-12_09-07-34",
          "2025-11-12_23-56-48",
          "2025-11-20_21-43-18_large4",
          "2025-11-21_15-08-46_large5",
          "2025-11-22_00-14-49_large6"
          ],
         None),
        # ("/mnt/RobustIntentionData230511/real_intention_data", 
        #  ["gloves", "multi_objs", "single_obj"],
        #  "HCL_unfilled"),
        # ("/mnt/RobustIntentionData230511/real_intention_data/0219_train_data", 
        #  ["2026_02_19_12_23_21", "2026_02_19_16_45_18"],
        #  None),
        # ("/mnt/RobustIntentionData230511/intention_data_noisy_trials/",
        #  ["new-height1"],
        #  None)
    ]

    # ========== Collect sequences PER JOB ==========
    job_datasets = []
    for base_dir, sub_dirs, pf in JOBS:
        found = find_sequence_dirs(base_dir, sub_dirs, path_filter=pf)
        # Use base_dir name as the job label (e.g., 'intention_data_noisy_trials' or '0219_train_data')
        job_label = os.path.basename(base_dir.rstrip('/'))
        job_datasets.append({
            "job_label": job_label,
            "seq_dirs": found
        })
        print(f"[{job_label}] Found {len(found)} sequences")

    # ==========================================================
    # ▼▼▼ 비교할 폴더를 여기에 추가/수정 ▼▼▼
    # 형식: ("라벨", ["sim폴더명", "real폴더명"], "색상")
    # ==========================================================
    FOLDER_GROUPS = [
        ("Depth Recon_RANSAC_01",  ["depth_stereo_recon_ransac_20260511_003819_table_norm_apm002_pr015", "depth_recon_ransac_20260511_003819_table_norm_apm002_pr015"],  "green"),
        ("Depth Recon RANSAC_02",  ["depth_stereo_recon_ransac_20260511_003819_table_norm_apm002_pr030", "depth_recon_ransac_20260511_003819_table_norm_apm002_pr030"],   "blue"),
        ("Depth Recon RANSAC_03",  ["depth_stereo_recon_ransac_20260511_003819_table_norm_apm002_pr045", "depth_recon_ransac_20260511_003819_table_norm_apm002_pr045"],   "red"),
        # ("Plane Swap", ["depth_stereo_recon_ransac_range_modify_20260424_151059", "depth_recon_ransac_range_modify_20260424_151059"], "red"),
        # ("Depth Stereo (New Height)", ["depth_png"], "purple"), 
    ]

    # ========== Aggregate values per job and folder group ==========
    print("\nCollecting depth values...")
    plot_data = []
    
    # We will assign different colors for each (JOB, FOLDER_GROUP) combination
    # Or use the folder color but with different line styles/shades. Let's just generate distinct labels.
    job_colors = {"intention_data_noisy_trials": "blue", "real_intention_data": "green", "0219_train_data": "red"}

    for job in job_datasets:
        job_label = job["job_label"]
        for group_label, folder_names, base_color in FOLDER_GROUPS:
            combined_vals = []
            for fname in folder_names:
                vals = collect_all_depth_values(job["seq_dirs"], fname)
                if vals is not None:
                    combined_vals.append(vals)
            
            if combined_vals:
                merged = np.concatenate(combined_vals)
                display_label = f"{group_label} ({job_label})"
                folder_str = " & ".join(folder_names)
                title_prefix = f"{display_label}\n[{folder_str}]"
                # Try to use a base color mapped to Job, or fallback to something distinct
                plot_color = job_colors.get(job_label, base_color)
                
                # if there is more than 1 folder group, we might want to vary colors differently, but this works for now.
                plot_data.append({
                    "job_label": job_label,
                    "group_label": group_label,
                    "label": display_label, 
                    "title": title_prefix,
                    "color": plot_color, 
                    "_vals": merged
                })
                print(f"  ✔ {display_label}: {len(merged):,} pixels collected")
            else:
                print(f"  ✘ {group_label} ({job_label}): No data found")

    if not plot_data:
        print("No data to plot.")
        exit()

    # ========== Plot ==========
    base_plot_dir = "ransac_plot"
    os.makedirs(base_plot_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    target_dir = os.path.join(base_plot_dir, timestamp)
    os.makedirs(target_dir, exist_ok=True)

    bins = np.linspace(0, 1.0, 51)
    densities = []
    for c in plot_data:
        hist, _ = np.histogram(c["_vals"], bins=bins, density=True)
        densities.append(np.max(hist))
    max_density = max(densities) * 1.2

    # Individual plots
    for entry in plot_data:
        label = entry["label"]
        title = entry.get("title", label)
        vals = entry["_vals"]
        color = entry["color"]
        
        plot_single_dist(vals, label, color, 
                         os.path.join(target_dir, f"{label.replace(' ', '_').replace('(', '').replace(')', '')}_linear.png"), 
                         max_density, use_log=False, title_prefix=title)
        plot_single_dist(vals, label, color, 
                         os.path.join(target_dir, f"{label.replace(' ', '_').replace('(', '').replace(')', '')}_log.png"), 
                         max_density, use_log=True, title_prefix=title)

    # Overlaid Comparison (both scales)
    for scale in [False, True]:
        scale_suffix = "log" if scale else "linear"
        plt.figure(figsize=(14, 8))
        
        # Color palette for multiple overlays
        cmap = plt.get_cmap('tab10')
        for idx, entry in enumerate(plot_data):
            # Using tab10 colors for distinct visualization of multiple overlays
            color = cmap(idx % 10)
            plt.hist(entry["_vals"], bins=bins, alpha=0.4, label=entry["label"], color=color, density=True, log=scale)
        
        # Collect all unique folder names for the overall title
        active_folders = []
        for _, fnames, _ in FOLDER_GROUPS:
            for fname in fnames:
                if fname not in active_folders:
                    active_folders.append(fname)
        folders_str = "\n".join(active_folders)
        
        plt.title(f"Depth Distribution Comparison per JOB ({scale_suffix.capitalize()} Scale)\nFolders: {folders_str}", fontsize=14)
        plt.xlabel("Depth Value (0.0 - 1.0)", fontsize=14)
        plt.ylabel(f"Density ({scale_suffix.capitalize()})", fontsize=14)
        
        if scale:
            plt.ylim(10**-4, max_density)
        else:
            plt.ylim(0, max_density)
            
        plt.legend(fontsize=12, loc='upper right')
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        plt.tight_layout()
        plt.savefig(os.path.join(target_dir, f"comparison_all_jobs_{scale_suffix}.png"))
        plt.close()

    print(f"\nAll individual and overlaid plots saved in: {target_dir}")
