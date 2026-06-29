import os
import torch
import torch.utils.data as data
import cv2
import numpy as np

class FrameDataset(data.Dataset):
    def __init__(self, rgb_files, rgb_dir, depth_dir, ransac_dir):
        self.rgb_files = rgb_files
        self.rgb_dir = rgb_dir
        self.depth_dir = depth_dir
        self.ransac_dir = ransac_dir
        
    def __len__(self):
        return len(self.rgb_files)
        
    def __getitem__(self, idx):
        cv2.setNumThreads(0)
        fname = self.rgb_files[idx]
        rgb_path = os.path.join(self.rgb_dir, fname)
        depth_path = os.path.join(self.depth_dir, fname) if self.depth_dir else None
        ransac_path = os.path.join(self.ransac_dir, fname) if self.ransac_dir else None
        
        rgb_img = cv2.imread(rgb_path)
        if rgb_img is None:
            return None
            
        if depth_path and os.path.exists(depth_path):
            depth_raw = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
        else:
            depth_raw = np.zeros(rgb_img.shape[:2], dtype=np.uint16)
            
        depth_f = (depth_raw / 1000.0).astype(np.float32)
        depth_f = np.clip(depth_f, 0.0, 1.0)
        depth_r = cv2.resize(depth_f, (224, 224), interpolation=cv2.INTER_NEAREST)
        depth_t = torch.from_numpy(depth_r).unsqueeze(0)
        
        rgb_resized = cv2.resize(cv2.cvtColor(rgb_img, cv2.COLOR_BGR2RGB), (224, 224))
        rgb_t = torch.from_numpy(rgb_resized).permute(2, 0, 1).float() / 255.0
        
        if ransac_path and os.path.exists(ransac_path):
            ransac_raw = cv2.imread(ransac_path, cv2.IMREAD_UNCHANGED)
        else:
            ransac_raw = np.zeros(rgb_img.shape[:2], dtype=np.uint16)
        
        ransac_disp = (np.clip(ransac_raw / 1000.0, 0, 1) * 255).astype(np.uint8)
        ransac_color = cv2.applyColorMap(ransac_disp, cv2.COLORMAP_JET)
        ransac_color[ransac_raw == 0] = [0, 0, 0]
        
        return rgb_t, depth_t, rgb_img, ransac_color, idx

def safe_collate(batch):
    batch = list(filter(lambda x: x is not None, batch))
    if not batch:
        return None
    return data.default_collate(batch)

def process_model(info, seq_dir, seq_idx, total_seqs, base_out_dir, timestamp, gpu_id):
    import cv2
    import glob
    import torch
    import numpy as np
    from collections import deque
    import time
    from tqdm import tqdm
    
    cv2.setNumThreads(0)
    
    from models.videonet import VIDEONet
    from models.unet_tcn import UNetTCN_Last_Depth_Cls_V3_Only
    from models.dirnet_with_slow import SlowBranch_3DResNet
    from models.slowfast_lateral import SlowFast_FastBranchOnly_TrueOriginal, SlowFast_DualDepth_TrueOriginal
    
    device = torch.device('cuda')
    
    print(f"[GPU {gpu_id}] Loading {info['name']}...")
    if info['model_name'] == "VIDEONet":
        model = VIDEONet(in_channel_num=1)
    elif info['model_name'] == "UNetTCN_Last_Depth_Cls_V3_Only":
        model = UNetTCN_Last_Depth_Cls_V3_Only(tcn_blocks=[1,1,2,3,3], tcn_kernel=[3,3,3])
    elif info['model_name'] == "SlowBranch_3DResNet":
        model = SlowBranch_3DResNet()
    elif info['model_name'] == "SlowFast_FastBranchOnly_TrueOriginal":
        model = SlowFast_FastBranchOnly_TrueOriginal(in_channels=1, beta_inv=8, num_classes=3)
    elif info['model_name'] == "SlowFast_DualDepth_TrueOriginal":
        model = SlowFast_DualDepth_TrueOriginal(in_channels=1, beta_inv=8, num_classes=3)
    
    try:
        ckpt = torch.load(info['weight'], map_location='cpu')
        state = ckpt.get('state_dict', ckpt.get('model', ckpt))
        state = {k.replace('module.', ''): v for k, v in state.items()}
        model.load_state_dict(state, strict=False)
    except Exception as e:
        print(f"[GPU {gpu_id}] Failed to load weight for {info['name']}: {e}")
        return
        
    model.to(device)
    model.eval()
    model.half()

    if torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)

    model_out_dir = os.path.join(base_out_dir, info['name'])
    dataset_name = os.path.basename(seq_dir.rstrip('/'))
    
    dataset_out_dir = os.path.join(model_out_dir, dataset_name)
    os.makedirs(dataset_out_dir, exist_ok=True)
    
    video_out_path = os.path.join(dataset_out_dir, f"{info['name']}_{dataset_name}_{timestamp}.mp4")
    writer = None
    
    rgb_dir = os.path.join(seq_dir, 't_cam2_rgb')
    
    ransac_dirs = sorted([d for d in glob.glob(os.path.join(seq_dir, 'depth_recon_ransac_2026*')) if os.path.isdir(d)])
    ransac_dir = ransac_dirs[-1] if ransac_dirs else None

    if info['depth_type'] == 'recon':
        depth_dirs = sorted([d for d in glob.glob(os.path.join(seq_dir, 'depth_recon_2026*')) if os.path.isdir(d)])
        depth_dir = depth_dirs[-1] if depth_dirs else None
    else:
        depth_dir = ransac_dir
    
    if not depth_dir or not os.path.exists(rgb_dir):
        return
        
    rgb_files = sorted([f for f in os.listdir(rgb_dir) if f.endswith('.png')], key=lambda x: int(os.path.splitext(x)[0]))
    
    depth_buf = deque(maxlen=64)
    rgb_buf = deque(maxlen=64)
    
    if info['model_name'] in ["UNetTCN_Last_Depth_Cls_V3_Only", "VIDEONet"]:
        BATCH_SIZE = 64
    else:
        BATCH_SIZE = 256
    batch_fast_inputs = []
    batch_slow_inputs = []
    batch_rgb_inputs = []
    batch_rgb_imgs = []
    batch_ransac_imgs = []
    batch_fi = []
    
    import threading
    from queue import Queue
    write_queue = Queue(maxsize=512)
    def writer_worker(w):
        while True:
            frame = write_queue.get()
            if frame is None:
                break
            w.write(frame)
    writer_thread = None
    
    desc = f"{info['name']} Seq {seq_idx+1}/{total_seqs}"
    total_frames = len(rgb_files)
    
    dataset = FrameDataset(rgb_files, rgb_dir, depth_dir, ransac_dir)
    loader = data.DataLoader(dataset, batch_size=1, num_workers=8, prefetch_factor=4, shuffle=False, collate_fn=safe_collate)
    
    for batch_data in tqdm(loader, desc=desc, total=total_frames, leave=True):
        if batch_data is None:
            continue
            
        rgb_t_batch, depth_t_batch, rgb_img_batch, ransac_color_batch, fi_batch = batch_data
        rgb_t = rgb_t_batch[0]
        depth_t = depth_t_batch[0]
        rgb_img = rgb_img_batch[0].numpy()
        ransac_color = ransac_color_batch[0].numpy()
        fi = fi_batch[0].item()
        
        depth_buf.append(depth_t)
        rgb_buf.append(rgb_t)
        
        if len(depth_buf) >= 16:
            buf_list = list(depth_buf)
            rgb_buf_list = list(rgb_buf)
            fast_input = torch.stack(buf_list[-16:], dim=0) 
            batch_fast_inputs.append(fast_input)
            
            rgb_fast = torch.stack(rgb_buf_list[-16:], dim=0)
            batch_rgb_inputs.append(rgb_fast)
            
            slow_seq = []
            max_req = 8 * 8
            for j in range(8):
                offset = max_req - 1 - j * 8
                if len(buf_list) <= offset:
                    slow_seq.append(buf_list[0])
                else:
                    slow_seq.append(buf_list[-(offset + 1)])
            slow_input = torch.stack(slow_seq, dim=0) 
            batch_slow_inputs.append(slow_input)
            
            batch_rgb_imgs.append(rgb_img)
            batch_ransac_imgs.append(ransac_color)
            batch_fi.append(fi)
        
        is_last = (fi == len(rgb_files) - 1)
        
        if len(batch_fast_inputs) >= BATCH_SIZE or (is_last and len(batch_fast_inputs) > 0):
            fast_tensor = torch.stack(batch_fast_inputs, dim=0).to(device).half()
            slow_tensor = torch.stack(batch_slow_inputs, dim=0).to(device).half()
            rgb_fast_tensor = torch.stack(batch_rgb_inputs, dim=0).to(device).half()
            
            with torch.no_grad():
                attention_maps = None
                if info['model_name'] == "SlowBranch_3DResNet":
                    logits = model(slow_tensor)
                elif info['model_name'] == "SlowFast_DualDepth_TrueOriginal":
                    logits, x_slow, x_fast = model(fast_tensor, slow_tensor, get_all=True)
                    att = x_slow.mean(dim=(1, 2)).cpu().numpy()
                    att = np.clip(att, 0, None)
                    max_vals = att.max(axis=(1, 2), keepdims=True)
                    max_vals[max_vals == 0] = 1.0
                    att = att / max_vals
                    attention_maps = (att * 255).astype(np.uint8)
                elif info['model_name'] == "UNetTCN_Last_Depth_Cls_V3_Only":
                    logits = model(fast_tensor)
                else:
                    logits = model(fast_tensor)
                    
                pred_labels = logits.argmax(dim=1).cpu().numpy()
        
            for b_idx in range(len(batch_rgb_imgs)):
                disp_rgb = cv2.resize(batch_rgb_imgs[b_idx].copy(), (640, 480))
                disp_ransac = cv2.resize(batch_ransac_imgs[b_idx], (640, 480))
                
                if attention_maps is not None:
                    att_map = cv2.resize(attention_maps[b_idx], (640, 480))
                    heatmap = cv2.applyColorMap(att_map, cv2.COLORMAP_JET)
                    heatmap_panel = cv2.addWeighted(disp_rgb, 0.6, heatmap, 0.4, 0)
                    final_frame = np.hstack((disp_rgb, disp_ransac, heatmap_panel))
                else:
                    final_frame = np.hstack((disp_rgb, disp_ransac))
                
                pred_label = int(pred_labels[b_idx])
                
                LABEL_NAMES = ['None', 'Grasp', 'Release']
                LABEL_COLORS = [(200, 200, 200), (0, 255, 0), (0, 0, 255)]
                
                name = LABEL_NAMES[pred_label] if 0 <= pred_label < len(LABEL_NAMES) else str(pred_label)
                color = LABEL_COLORS[pred_label] if 0 <= pred_label < len(LABEL_COLORS) else (255, 255, 255)
                
                text = f"Intention: {name}"
                cv2.putText(final_frame, text, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 3)
                
                if writer is None:
                    h, w = final_frame.shape[:2]
                    writer = cv2.VideoWriter(video_out_path, cv2.VideoWriter_fourcc(*'mp4v'), 30, (w, h))
                    writer_thread = threading.Thread(target=writer_worker, args=(writer,))
                    writer_thread.start()
                
                write_queue.put(final_frame)
            
            batch_fast_inputs.clear()
            batch_slow_inputs.clear()
            batch_rgb_inputs.clear()
            batch_rgb_imgs.clear()
            batch_ransac_imgs.clear()
            batch_fi.clear()
        
    if writer:
        write_queue.put(None)
        if writer_thread:
            writer_thread.join()
        writer.release()
    print(f"[GPU {gpu_id}] Finished {info['name']} for Seq {seq_idx+1}")

def main():
    from datetime import datetime
    models_info = [
        {"name": "SlowFast_TrueOriginal_Ransac", "model_name": "SlowFast_DualDepth_TrueOriginal", "weight": "/home/junhee/Sim2Real_Intentions/logs/05_06_2026_03_37_30/weights/4.pt", "depth_type": "ransac"},
        # {"name": "3D-ResNet_Slowdata_Ransac", "model_name": "SlowBranch_3DResNet", "weight": "/home/junhee/Sim2Real_Intentions/logs/21_05_2026_13_18_11/weights/2.pt", "depth_type": "ransac"},
        # {"name": "FastBranchOnly_TrueOriginal_Ransac", "model_name": "SlowFast_FastBranchOnly_TrueOriginal", "weight": "/home/junhee/Sim2Real_Intentions/logs/09_06_2026_03_05_44/weights/6.pt", "depth_type": "ransac"},
        # {"name": "DIR-NET_DepthRecon", "model_name": "UNetTCN_Last_Depth_Cls_V3_Only", "weight": "/home/junhee/sim2real_original/Sim2Real_Intentions/logs/04_04_2026_23_48_21/weights/4.pt", "depth_type": "recon"},
        # {"name": "VedioNet_DepthRecon", "model_name": "VIDEONet", "weight": "/home/junhee/Sim2Real_Intentions/logs/14_04_2026_23_05_38/weights/4.pt", "depth_type": "recon"}
    ]

    sequences = [
        # "/mnt/RobustIntentionData230511/28_11_2025_13_39_38-20251202T114356Z-1-001/28_11_2025_13_39_38",
        # "/mnt/RobustIntentionData230511/28_11_2025_14_21_27-20251130T070223Z-1-001/28_11_2025_14_21_27",
        "/mnt/RobustIntentionData230511/28_11_2025_14_44_57-20251130T090255Z-1-001/28_11_2025_14_44_57",
        # "/mnt/RobustIntentionData230511/28_11_2025_15_44_36-20251202T025356Z-1-001/28_11_2025_15_44_36",
        # "/mnt/RobustIntentionData230511/28_11_2025_15_58_10-20251202T025416Z-1-001/28_11_2025_15_58_10"
    ]
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_out_dir = "/home/junhee/Sim2Real_Intentions/patient_intention_video"
    os.makedirs(base_out_dir, exist_ok=True)
    
    # We run sequentially to avoid disk thrashing!
    gpu_id = "2,3"
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id
    
    for seq_idx, seq_dir in enumerate(sequences):
        print(f"\n{'='*50}\nStarting Sequence {seq_idx+1}/{len(sequences)}: {os.path.basename(seq_dir)}\n{'='*50}")
        for info in models_info:
            process_model(info, seq_dir, seq_idx, len(sequences), base_out_dir, timestamp, gpu_id)
        
    print("All sequences finished processing sequentially!")

if __name__ == '__main__':
    main()
