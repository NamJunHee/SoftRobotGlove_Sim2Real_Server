import os
import cv2

def main():
    rgb_dir = "/mnt/RobustIntentionData230511/28_11_2025_14_44_57-20251130T090255Z-1-001/28_11_2025_14_44_57/t_cam2_rgb"
    out_txt = "/mnt/RobustIntentionData230511/28_11_2025_14_44_57-20251130T090255Z-1-001/label.txt"
    
    print(f"Loading images from: {rgb_dir}")
    files = sorted([f for f in os.listdir(rgb_dir) if f.endswith('.png')], key=lambda x: int(os.path.splitext(x)[0]))
    print(f"Total {len(files)} images found.")
    
    labels = {}
    if os.path.exists(out_txt):
        with open(out_txt, 'r') as f:
            for line in f:
                line = line.strip()
                if not line: continue
                parts = line.split()
                if len(parts) >= 2:
                    labels[parts[0]] = parts[1]
        print(f"Loaded {len(labels)} existing labels from {out_txt}")
                    
    # Find the first unlabeled frame index to resume easily
    start_idx = 0
    for i, fname in enumerate(files):
        frame_num = os.path.splitext(fname)[0]
        if frame_num not in labels:
            start_idx = i
            break
            
    idx = start_idx
    print(f"Starting from frame index {idx}...")
    
    cv2.namedWindow("Manual Labeling", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Manual Labeling", 800, 600)
    
    while idx < len(files):
        fname = files[idx]
        frame_num = os.path.splitext(fname)[0]
        
        img_path = os.path.join(rgb_dir, fname)
        img = cv2.imread(img_path)
        
        if img is None:
            idx += 1
            continue
            
        disp = img.copy()
        
        # Add informative text overlay
        cv2.putText(disp, f"Frame: {frame_num} ({idx+1}/{len(files)})", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(disp, "Press [0, 1, 2] to label.", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(disp, "Press [b] to go back, [q] to quit.", (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        
        # Show existing label if it was already labeled
        if frame_num in labels:
            cv2.putText(disp, f"Current Label: {labels[frame_num]}", (20, 160), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
            
        cv2.imshow("Manual Labeling", disp)
        key = cv2.waitKey(0) & 0xFF
        
        if key == ord('q') or key == 27: # 'q' or ESC
            print("Quitting labeling...")
            break
        elif key == ord('b'): # 'b' to go backwards
            if idx > 0:
                idx -= 1
        elif chr(key) in ['0', '1', '2']: # valid labels
            labels[frame_num] = chr(key)
            
            # Save immediately to ensure no data loss
            with open(out_txt, 'w') as f:
                for fn in sorted(labels.keys(), key=lambda x: int(x)):
                    f.write(f"{fn} {labels[fn]}\n")
            
            idx += 1
            
    cv2.destroyAllWindows()
    print(f"Finished. Total labeled: {len(labels)}")

if __name__ == '__main__':
    main()
