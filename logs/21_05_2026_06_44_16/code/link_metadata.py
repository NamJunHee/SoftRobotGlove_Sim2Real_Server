import os

def create_symlinks(source_base, target_base, subdirs=None):
    if subdirs is None:
        subdirs = [d for d in os.listdir(target_base) if os.path.isdir(os.path.join(target_base, d))]
    
    files_to_link = ["label.txt", "trials.txt", "off_table.txt"]
    folders_to_link = ["images", "t_cam2_rgb"]

    for subdir in subdirs:
        src_dir = os.path.join(source_base, subdir)
        dst_dir = os.path.join(target_base, subdir)
        
        if not os.path.exists(src_dir):
            print(f"Skipping {subdir}: Source directory {src_dir} not found")
            continue
        
        print(f"Processing sequence: {subdir}")
        
        # Link files
        for f in files_to_link:
            src_file = os.path.join(src_dir, f)
            dst_file = os.path.join(dst_dir, f)
            if os.path.exists(src_file) and not os.path.exists(dst_file):
                os.symlink(src_file, dst_file)
                print(f"  Linked file: {f}")
        
        # Link folders
        for folder in folders_to_link:
            src_folder = os.path.join(src_dir, folder)
            dst_folder = os.path.join(dst_dir, folder)
            if os.path.exists(src_folder) and not os.path.exists(dst_folder):
                os.symlink(src_folder, dst_folder)
                print(f"  Linked folder: {folder}")

if __name__ == "__main__":
    # Simulation Data
    print("--- Processing Simulation Data ---")
    sim_source = "/mnt/RobustIntentionData230511/intention_data_noisy_trials"
    sim_target = "/mnt/RobustIntentionData230511/DepthReconRansac_SimData"
    if os.path.exists(sim_target):
        create_symlinks(sim_source, sim_target)
    
    # Seoul Real Data
    print("\n--- Processing Seoul Real Data ---")
    seoul_source = "/mnt/RobustIntentionData230511/real_intention_data/0219_train_data"
    seoul_target = "/mnt/RobustIntentionData230511/DepthReconRansac_SeoulRealData"
    if os.path.exists(seoul_target):
        create_symlinks(seoul_source, seoul_target)

    print("\nDone.")
