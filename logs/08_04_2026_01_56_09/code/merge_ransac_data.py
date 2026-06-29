import os
import shutil
from tqdm import tqdm

def merge_folders(src_base, dst_base):
    if not os.path.exists(src_base):
        print(f"Source base {src_base} does not exist. Skipping.")
        return
    
    # Walk through the source base to find depth_recon_ransac folders
    for root, dirs, files in os.walk(src_base):
        if "depth_recon_ransac" in dirs or "depth_recon_png" in dirs:
            rel_path = os.path.relpath(root, src_base)
            dst_root = os.path.join(dst_base, rel_path)
            
            # Ensure destination trial directory exists
            if not os.path.exists(dst_root):
                print(f"Warning: Destination {dst_root} does not exist. Skipping merge for this sequence.")
                continue

            print(f"Merging: {rel_path}")
            
            # Merge depth_recon_ransac
            if "depth_recon_ransac" in dirs:
                src_ransac = os.path.join(root, "depth_recon_ransac")
                dst_ransac = os.path.join(dst_root, "depth_recon_ransac")
                if os.path.exists(dst_ransac):
                    print(f"  Removing existing {dst_ransac}")
                    shutil.rmtree(dst_ransac)
                shutil.copytree(src_ransac, dst_ransac)
                print(f"  Copied depth_recon_ransac to {dst_ransac}")

            # Merge depth_recon_png
            if "depth_recon_png" in dirs:
                src_png = os.path.join(root, "depth_recon_png")
                dst_png = os.path.join(dst_root, "depth_recon_png")
                if os.path.exists(dst_png):
                    print(f"  Removing existing {dst_png}")
                    shutil.rmtree(dst_png)
                shutil.copytree(src_png, dst_png)
                print(f"  Copied depth_recon_png to {dst_png}")

            # Also copy .mp4 files if they exist in the root
            for f in files:
                if f.endswith(".mp4") and "depth_recon" in f:
                    src_file = os.path.join(root, f)
                    dst_file = os.path.join(dst_root, f)
                    shutil.copy2(src_file, dst_file)
                    print(f"  Copied video: {f}")

if __name__ == "__main__":
    # 1. Sim Data
    print("=== Merging Simulation Data ===")
    merge_folders(
        src_base="/mnt/RobustIntentionData230511/DepthReconRansac_SimData",
        dst_base="/mnt/RobustIntentionData230511/intention_data_noisy_trials"
    )

    # 2. Kaist Real Data
    print("\n=== Merging Kaist Real Data ===")
    merge_folders(
        src_base="/mnt/RobustIntentionData230511/DepthReconRansac_KaistRealData",
        dst_base="/mnt/RobustIntentionData230511/real_intention_data"
    )

    # 3. Seoul Real Data
    print("\n=== Merging Seoul Real Data ===")
    merge_folders(
        src_base="/mnt/RobustIntentionData230511/DepthReconRansac_SeoulRealData",
        dst_base="/mnt/RobustIntentionData230511/real_intention_data/0219_train_data"
    )

    print("\nMerge complete.")
