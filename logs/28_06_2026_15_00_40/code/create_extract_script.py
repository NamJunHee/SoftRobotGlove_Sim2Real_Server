import re

with open("/home/junhee/Sim2Real_Intentions/DepthRecon_Ransac_camera_table_based.py", "r") as f:
    code = f.read()

# 1. Modify the folder creation logic
old_folder_logic = """    pr_save_dirs = {}
    recon_png_dir = None
    for pr in physical_ranges:
        pr_val = f"{pr:.2f}".replace('.', '')
        folder_name = f"{prefix_mode}_{norm_suffix}_apm{apm_val}_pr{pr_val}"
        save_dir = os.path.join(source_dir, f"{depth_prefix}_recon_ransac_{SESSION_TIMESTAMP}_{folder_name}")
        os.makedirs(save_dir, exist_ok=True)
        pr_save_dirs[pr] = save_dir
        # recon_only는 첫 번째 PR 폴더에만 저장 (공통)
        if recon_png_dir is None:
            recon_png_dir = os.path.join(save_dir, "recon_only")
            os.makedirs(recon_png_dir, exist_ok=True)"""

new_folder_logic = """    pr_save_dirs = {}
    # 독립된 depth_recon 폴더 생성
    recon_png_dir = os.path.join(source_dir, f"depth_recon_{SESSION_TIMESTAMP}")
    os.makedirs(recon_png_dir, exist_ok=True)
    
    for pr in physical_ranges:
        pr_val = f"{pr:.2f}".replace('.', '')
        folder_name = f"{prefix_mode}_{norm_suffix}_apm{apm_val}_pr{pr_val}"
        save_dir = os.path.join(source_dir, f"depth_recon_ransac_{SESSION_TIMESTAMP}_{folder_name}")
        os.makedirs(save_dir, exist_ok=True)
        pr_save_dirs[pr] = save_dir"""

code = code.replace(old_folder_logic, new_folder_logic)

# 2. Modify the tasks_to_run logic at the bottom
old_jobs_logic = """    tasks_to_run = []
    if args.batch_all:
        for name, bdir, seqs, pf in JOBS:
            tasks_to_run.append((bdir, bdir if args.save_dir is None else args.save_dir, seqs, pf))
    else:
        seqs = args.target_sequences if args.target_sequences else ["2026_02_19_12_23_21", "2026_02_19_16_45_18"]
        tasks_to_run.append((args.base_dir, args.base_dir if args.save_dir is None else args.save_dir, seqs, None))

    run_batch_jobs(tasks_to_run, args)"""

new_jobs_logic = """    tasks_to_run = [
        ("/mnt/RobustIntentionData230511/28_11_2025_13_39_38-20251202T114356Z-1-001", "/mnt/RobustIntentionData230511/28_11_2025_13_39_38-20251202T114356Z-1-001", ["28_11_2025_13_39_38"], None),
        ("/mnt/RobustIntentionData230511/28_11_2025_14_21_27-20251130T070223Z-1-001", "/mnt/RobustIntentionData230511/28_11_2025_14_21_27-20251130T070223Z-1-001", ["28_11_2025_14_21_27"], None),
        ("/mnt/RobustIntentionData230511/28_11_2025_14_44_57-20251130T090255Z-1-001", "/mnt/RobustIntentionData230511/28_11_2025_14_44_57-20251130T090255Z-1-001", ["28_11_2025_14_44_57"], None),
        ("/mnt/RobustIntentionData230511/28_11_2025_15_44_36-20251202T025356Z-1-001", "/mnt/RobustIntentionData230511/28_11_2025_15_44_36-20251202T025356Z-1-001", ["28_11_2025_15_44_36"], None),
        ("/mnt/RobustIntentionData230511/28_11_2025_15_58_10-20251202T025416Z-1-001", "/mnt/RobustIntentionData230511/28_11_2025_15_58_10-20251202T025416Z-1-001", ["28_11_2025_15_58_10"], None)
    ]
    
    # Force physical ranges to 0.45 only
    args.physical_ranges = [0.45]

    print("Running batch jobs for 5 specific sequences...")
    run_batch_jobs(tasks_to_run, args)"""

code = code.replace(old_jobs_logic, new_jobs_logic)

with open("/home/junhee/Sim2Real_Intentions/extract_new_data_5seq.py", "w") as f:
    f.write(code)

print("Created extract_new_data_5seq.py successfully.")
