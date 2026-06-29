import os
import shutil
import argparse
from collections import defaultdict

def move_pngs(base_dir, dry_run=False):
    # .png 파일이 있는 디렉토리별로 파일 수집
    dir_to_pngs = defaultdict(list)
    
    for root, dirs, files in os.walk(base_dir):
        # 이미 depth_recon_ransac 폴더 안에 있으면 skip
        if 'depth_recon_ransac' in root.split(os.sep):
            continue
        
        png_files = [f for f in files if f.endswith('.png')]
        if png_files:
            dir_to_pngs[root].extend(png_files)

    if not dir_to_pngs:
        print("No .png files found.")
        return

    total_moved = 0
    for dir_path, png_files in dir_to_pngs.items():
        target_dir = os.path.join(dir_path, 'depth_recon_ransac')
        
        print(f"\n{dir_path}")
        print(f"  → {target_dir}  ({len(png_files)} files)")

        if not dry_run:
            os.makedirs(target_dir, exist_ok=True)
            for f in png_files:
                src = os.path.join(dir_path, f)
                dst = os.path.join(target_dir, f)
                shutil.move(src, dst)
            total_moved += len(png_files)

    if dry_run:
        print(f"\n[DRY RUN] Would move {sum(len(v) for v in dir_to_pngs.values())} files in {len(dir_to_pngs)} directories")
    else:
        print(f"\nDone. Moved {total_moved} files in {len(dir_to_pngs)} directories")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--base_dir', type=str, required=True, help='Top-level directory to process')
    parser.add_argument('--dry_run', action='store_true', help='Preview without moving files')
    args = parser.parse_args()

    move_pngs(args.base_dir, dry_run=args.dry_run)