import cv2
import os
import argparse
import re

def images_to_mp4(image_dir, output_path, fps=30):
    # Get all png files
    files = [f for f in os.listdir(image_dir) if f.endswith('.png')]
    
    # Sort files numerically (0.png, 1.png, 2.png...)
    def get_num(name):
        nums = re.findall(r'\d+', name)
        return int(nums[0]) if nums else 0
    
    files.sort(key=get_num)
    
    if not files:
        print(f"No PNG files found in {image_dir}")
        return

    # If output_path is a directory, add a default filename
    if os.path.isdir(output_path):
        output_path = os.path.join(output_path, "reconstructed_rgb.mp4")
    elif not output_path.lower().endswith('.mp4'):
        output_path += ".mp4"

    # Read first image to get dimensions
    first_image = cv2.imread(os.path.join(image_dir, files[0]))
    if first_image is None:
        print(f"Error: Could not read {files[0]}")
        return
    height, width, layers = first_image.shape

    # Define codec and create VideoWriter
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    if not video.isOpened():
        print(f"Error: Could not open VideoWriter for {output_path}")
        return

    print(f"Creating video: {output_path}")
    print(f"Total frames: {len(files)}")

    for i, file in enumerate(files):
        img_path = os.path.join(image_dir, file)
        img = cv2.imread(img_path)
        video.write(img)
        
        if (i+1) % 100 == 0:
            print(f"Processed {i+1}/{len(files)} frames...")

    video.release()
    print("Video creation finished successfully.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--image_dir', type=str, required=True, help='Directory containing .png images')
    parser.add_argument('--output', type=str, required=True, help='Output .mp4 file path')
    parser.add_argument('--fps', type=int, default=30, help='Frames per second (default: 30)')
    args = parser.parse_args()

    images_to_mp4(args.image_dir, args.output, args.fps)
