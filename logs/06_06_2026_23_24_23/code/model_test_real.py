"""
Real-world data evaluation script for UNetTCN_SlowFast_Cls model.
Data structure:
  {root}/{session}/t_cam2_depth/*.png  -- depth images
  {root}/{session}/log.txt             -- timestamp, frame_num, label('None'/'Grasp'/'Release')
"""

import torch
import cv2
import os
import numpy as np
from tqdm import tqdm
from models.dirnet_with_slow import UNetTCN_SlowFast_Cls
from data_process.data_process_utils import array_to_tensor

device = torch.device('cuda')

# ── Label mapping ──────────────────────────────────────────────
LABEL_MAP = {'None': 0, 'Grasp': 1, 'Release': 2}
CLASS_NAMES = ['None(0)', 'Grasp(1)', 'Release(2)']

# ── Depth preprocessing (real sensor: mm → m, clip) ────────────
def process_real_depth(depth_uint16):
    depth = (depth_uint16 / 1000.0).astype(np.float32)
    depth = np.clip(depth, 0.0, 1.0)
    return depth

# ── Load log.txt → list of (frame_idx, label_int) ──────────────
def load_log(log_path):
    frame_labels = {}
    with open(log_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            frame_idx = int(parts[1])
            lbl_str   = parts[2]
            frame_labels[frame_idx] = LABEL_MAP.get(lbl_str, 0)
    return frame_labels

# ── Main inference over a session folder ───────────────────────
def eval_session(model, session_path, seq_len=16, slow_seq_len=16, slow_downsample=4):
    depth_dir = os.path.join(session_path, 't_cam2_depth')
    log_path  = os.path.join(session_path, 'log.txt')

    if not os.path.isdir(depth_dir) or not os.path.isfile(log_path):
        print(f"[SKIP] {session_path} — missing depth dir or log.txt")
        return None

    frame_labels = load_log(log_path)

    # Sort depth images by frame number
    depth_files = sorted(
        [f for f in os.listdir(depth_dir) if f.endswith('.png')],
        key=lambda x: int(os.path.splitext(x)[0])
    )

    out_depth   = []
    confusion   = torch.zeros(3, 3, device=device)
    evaluated   = 0

    for fname in tqdm(depth_files, desc=f"  {os.path.basename(session_path)}", leave=False):
        frame_idx  = int(os.path.splitext(fname)[0])
        depth_raw  = cv2.imread(os.path.join(depth_dir, fname), cv2.IMREAD_ANYDEPTH)
        if depth_raw is None:
            continue

        depth_f = process_real_depth(depth_raw)
        # Resize to model input size
        depth_f = cv2.resize(depth_f, (224, 224))
        depth_t = torch.from_numpy(depth_f).unsqueeze(0)  # [1, H, W]
        out_depth.append(depth_t)

        if len(out_depth) < seq_len:
            continue

        # ── Fast branch: last seq_len frames ───────────────────
        depth_input = torch.stack(out_depth[-seq_len:]).unsqueeze(0).to(device)  # [1,16,1,H,W]

        # ── Slow branch: last slow_seq_len*slow_downsample frames, downsampled ─
        max_req = slow_seq_len * slow_downsample
        if len(out_depth) >= max_req:
            slow_seq = [out_depth[-max_req + j * slow_downsample] for j in range(slow_seq_len)]
        else:
            pad = max_req - len(out_depth)
            padded = [out_depth[0]] * pad + out_depth[:]
            slow_seq = [padded[j * slow_downsample] for j in range(slow_seq_len)]
        depth_slow_input = torch.stack(slow_seq).unsqueeze(0).to(device)  # [1,16,1,H,W]

        gt_label = frame_labels.get(frame_idx, 0)
        gt_tensor = torch.tensor(gt_label, device=device)

        with torch.no_grad():
            logits = model(depth_input, depth_slow_input)
        pred = logits.argmax(dim=1)

        confusion[gt_tensor.long(), pred.long()] += 1
        evaluated += 1

    if evaluated == 0:
        return None

    return confusion

# ── Entry point ────────────────────────────────────────────────
if __name__ == '__main__':
    # ── 최신 가중치 설정 ────────────────────────────────────────
    LATEST_LOG  = sorted(os.listdir('/home/nmail-njh/Sim2Real_Intentions/logs'))[-1]
    WEIGHTS_DIR = f'/home/nmail-njh/Sim2Real_Intentions/logs/{LATEST_LOG}/weights'
    LATEST_PT   = sorted(os.listdir(WEIGHTS_DIR), key=lambda x: int(x.replace('.pt','')))[-1]
    weight_path = os.path.join(WEIGHTS_DIR, LATEST_PT)

    REAL_DATA_ROOT = '/home/nmail-njh/Sim2Real_Intentions/2026_02_19_1'
    seq_len        = 16
    slow_seq_len   = 16
    slow_downsample= 4

    print(f"Weight: {weight_path}")
    print(f"Data  : {REAL_DATA_ROOT}")
    print("=" * 60)

    # ── 모델 로드 ────────────────────────────────────────────────
    model = UNetTCN_SlowFast_Cls(num_classes=3).cuda()
    ckpt = torch.load(weight_path, map_location='cuda')
    sd = ckpt.get('state_dict', ckpt.get('model', ckpt))
    cleaned = {k[len('module.'):] if k.startswith('module.') else k: v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    if missing:
        print(f"Missing keys (first 5): {missing[:5]}")
    model.eval()
    print("Model loaded.\n")

    # ── 모든 세션 평가 ───────────────────────────────────────────
    sessions = sorted(os.listdir(REAL_DATA_ROOT))
    total_confusion = torch.zeros(3, 3, device=device)

    for sess in sessions:
        sess_path = os.path.join(REAL_DATA_ROOT, sess)
        if not os.path.isdir(sess_path):
            continue
        conf = eval_session(model, sess_path, seq_len, slow_seq_len, slow_downsample)
        if conf is not None:
            total_confusion += conf

    # ── 최종 결과 출력 ──────────────────────────────────────────
    print("\n" + "=" * 60)
    print("[ Real-World Evaluation Results - All Sessions ]")
    print("=" * 60)
    recall    = total_confusion.diag() / total_confusion.sum(1).clamp_min(1e-9)
    precision = total_confusion.diag() / total_confusion.sum(0).clamp_min(1e-9)
    f1        = 2 * precision * recall / (precision + recall).clamp_min(1e-9)

    for i, name in enumerate(CLASS_NAMES):
        total_gt = int(total_confusion[i].sum().item())
        print(f"  {name:15s} | Recall={recall[i]:.3f}  Prec={precision[i]:.3f}  F1={f1[i]:.3f}  (GT count={total_gt})")

    print(f"\nMacro F-1 : {f1.mean():.4f}")
    print(f"Confusion Matrix:\n{total_confusion.cpu().int().numpy()}")
