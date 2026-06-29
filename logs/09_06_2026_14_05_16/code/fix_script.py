with open("/home/junhee/Sim2Real_Intentions/extract_new_data_5seq.py", "r") as f:
    code = f.read()

# 1. Fix get_all_sequence_dirs
code = code.replace(
    "elif 'rgb' in dirs and 'depth' in dirs:\n            seq_dirs.append(root)",
    "elif 'rgb' in dirs and 'depth' in dirs:\n            seq_dirs.append(root)\n        elif 't_cam2_rgb' in dirs and 't_cam2_depth' in dirs:\n            seq_dirs.append(root)"
)
code = code.replace(
    "if os.path.isdir(os.path.join(base_dir, 'images')):",
    "if os.path.isdir(os.path.join(base_dir, 'images')) or os.path.isdir(os.path.join(base_dir, 't_cam2_rgb')):"
)

# 2. Fix extract_and_convert_dataset_recon
old_img_dir = """    img_dir = os.path.join(source_dir, 'images')
    if not os.path.exists(img_dir):
        img_dir = os.path.join(source_dir, 'rgb')
        if not os.path.exists(img_dir):
            print(f"Images/rgb folder not found in {source_dir}")
            return"""
new_img_dir = """    img_dir = os.path.join(source_dir, 'images')
    if not os.path.exists(img_dir):
        img_dir = os.path.join(source_dir, 'rgb')
        if not os.path.exists(img_dir):
            img_dir = os.path.join(source_dir, 't_cam2_rgb')
            if not os.path.exists(img_dir):
                print(f"Images/rgb/t_cam2_rgb folder not found in {source_dir}")
                return"""
code = code.replace(old_img_dir, new_img_dir)

old_depth_dir = """    depth_src_dir = os.path.join(source_dir, 'depth_stereo')
    if not os.path.exists(depth_src_dir):
        depth_src_dir = os.path.join(source_dir, 'depth_png')
        if not os.path.exists(depth_src_dir):
            print(f"No depth directory found in {source_dir}")
            return"""
new_depth_dir = """    depth_src_dir = os.path.join(source_dir, 'depth_stereo')
    if not os.path.exists(depth_src_dir):
        depth_src_dir = os.path.join(source_dir, 'depth_png')
        if not os.path.exists(depth_src_dir):
            depth_src_dir = os.path.join(source_dir, 't_cam2_depth')
            if not os.path.exists(depth_src_dir):
                print(f"No depth directory found in {source_dir}")
                return"""
code = code.replace(old_depth_dir, new_depth_dir)

# 3. Same for extract_raw_recon_only
code = code.replace("print(f\"No images/rgb directory found in {source_dir}\")", 
                    "img_dir = os.path.join(source_dir, 't_cam2_rgb')\n            if not os.path.exists(img_dir):\n                print(f\"No images/rgb/t_cam2_rgb directory found in {source_dir}\")\n                return")
# Wait, extract_raw_recon_only is just backup, we only care about extract_and_convert_dataset_recon right now. Let's just fix it properly.

with open("/home/junhee/Sim2Real_Intentions/extract_new_data_5seq.py", "w") as f:
    f.write(code)

print("Fixed extract_new_data_5seq.py")
