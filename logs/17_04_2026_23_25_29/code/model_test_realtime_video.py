"""
Real-time Intention Recognition Demo Video Generator
-----------------------------------------------------
- 30fps 슬라이딩 윈도우(16프레임)로 매 프레임마다 의도 추론
- Depth 이미지 위에 GT 라벨 + 예측 라벨 + 신뢰도 바를 오버레이
- 결과를 mp4 영상으로 저장

Usage:
  python model_test_realtime_video.py [--session SESSION_NAME] [--out OUTPUT.mp4]
"""

import os, sys, argparse
os.environ["CUDA_VISIBLE_DEVICES"] = "3"

import numpy as np
import cv2
import torch
from collections import deque
from models.dirnet_with_slow import UNetTCN_SlowFast_Cls

# ─── Config ────────────────────────────────────────────────────────────────────
LABEL_MAP   = {'None': 0, 'Grasp': 1, 'Release': 2}
CLASS_NAMES = ['None', 'Grasp', 'Release']
COLORS = [
    (180, 180, 180),   # None    – 회색
    (50,  220,  50),   # Grasp   – 녹색
    (50,  100, 230),   # Release – 파란색
]
import yaml
with open('configs/default.yml') as f:
    yaml_cfg = yaml.safe_load(f).get('Sim2Real_SlowFast_Train', {})

FPS        = 30
IMG_SIZE   = (224, 224)
SEQ_LEN    = yaml_cfg.get('Seq_Len', 16)
SLOW_LEN   = yaml_cfg.get('Slow_Seq_Len', 16)
SLOW_DS    = yaml_cfg.get('Slow_Stride', 8)
# ───────────────────────────────────────────────────────────────────────────────


def load_log(log_path):
    """log.txt → {frame_idx: label_int}"""
    mapping = {}
    with open(log_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            mapping[int(parts[1])] = LABEL_MAP.get(parts[2], 0)
    return mapping


def draw_overlay(frame_bgr, gt_label, pred_label, probs, frame_idx, total):
    """Depth 영상 위에 GT / Pred / 확률 바를 그립니다."""
    h, w = frame_bgr.shape[:2]

    # ── 상단 반투명 배경 ──────────────────────────────────────────
    overlay = frame_bgr.copy()
    cv2.rectangle(overlay, (0, 0), (w, 120), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.6, frame_bgr, 0.4, 0, frame_bgr)

    # ── 프레임 카운터 ────────────────────────────────────────────
    cv2.putText(frame_bgr, f"Frame {frame_idx}/{total}", (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)

    # ── GT 라벨 ─────────────────────────────────────────────────
    gt_color = COLORS[gt_label]
    cv2.putText(frame_bgr, f"GT  : {CLASS_NAMES[gt_label]}", (10, 48),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, gt_color, 2, cv2.LINE_AA)

    # ── 예측 라벨 ───────────────────────────────────────────────
    pred_color = COLORS[pred_label]
    match_marker = "✓" if pred_label == gt_label else "✗"
    cv2.putText(frame_bgr, f"Pred: {CLASS_NAMES[pred_label]}  {match_marker}", (10, 78),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, pred_color, 2, cv2.LINE_AA)

    # ── 확률 바 (하단) ────────────────────────────────────────────
    bar_y0, bar_h, bar_max_w = h - 50, 20, w - 20
    for i, (name, prob) in enumerate(zip(CLASS_NAMES, probs)):
        y = bar_y0 + i * (bar_h + 6)
        bar_w = int(prob * bar_max_w)
        cv2.rectangle(frame_bgr, (10, y), (10 + bar_max_w, y + bar_h), (50, 50, 50), -1)
        cv2.rectangle(frame_bgr, (10, y), (10 + bar_w,     y + bar_h), COLORS[i],    -1)
        cv2.putText(frame_bgr, f"{name} {prob*100:4.1f}%", (15, y + bar_h - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

    return frame_bgr


def depth_to_bgr(depth_uint16):
    """16-bit depth → 컬러 시각화용 BGR (COLORMAP_JET)"""
    d = (depth_uint16 / 1000.0).astype(np.float32)
    d = np.clip(d, 0.0, 1.5)
    d_norm = (d / 1.5 * 255).astype(np.uint8)
    return cv2.applyColorMap(d_norm, cv2.COLORMAP_JET)


def run(session_path, weight_path, out_path):
    depth_dir = os.path.join(session_path, 'depth_png')
    log_path  = os.path.join(session_path, 'label.txt')

    frame_labels = load_log(log_path)
    depth_files  = sorted(
        [f for f in os.listdir(depth_dir) if f.endswith('.png')],
        key=lambda x: int(os.path.splitext(x)[0])
    )

    # 전체 비디오 길이에서 후반부 50%(Test 영역)만 사용하도록 슬라이싱 절반 분할
    half_idx = len(depth_files) // 2
    depth_files = depth_files[half_idx:]
    
    total = len(depth_files)
    print(f"Session : {os.path.basename(session_path)}")
    print(f"Frames  : {total}")
    print(f"Weight  : {weight_path}")
    print(f"Output  : {out_path}\n")

    # ── 모델 로드 ──────────────────────────────────────────────────
    tcn_blocks = (1, 1, 2, 3, 3)
    tcn_kernel = (3, 3, 3)
    
    model = UNetTCN_SlowFast_Cls(num_classes=3, tcn_blocks=tcn_blocks, tcn_kernel=tcn_kernel).cuda()
    ckpt  = torch.load(weight_path, map_location='cuda')
    sd    = ckpt.get('state_dict', ckpt.get('model', ckpt))
    sd    = {(k[len('module.'):] if k.startswith('module.') else k): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=False)
    model.eval()
    print("Model loaded.\n")

    # ── VideoWriter 설정 ───────────────────────────────────────────
    sample_raw  = cv2.imread(os.path.join(depth_dir, depth_files[0]), cv2.IMREAD_ANYDEPTH)
    disp_h, disp_w = sample_raw.shape[:2]
    # 상단 오버레이 120px + 원본 depth + 하단 확률 바 90px  
    HEADER_H  = 120
    FOOTER_H  = 90
    out_w = disp_w
    out_h = HEADER_H + disp_h + FOOTER_H
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(out_path, fourcc, FPS, (out_w, out_h))

    # ── 슬라이딩 버퍼 ─────────────────────────────────────────────
    depth_buf   = deque()                    # 원본 tensor 버퍼
    confusion   = np.zeros((3, 3), dtype=np.int32)

    for fi, fname in enumerate(depth_files):
        frame_idx  = int(os.path.splitext(fname)[0])
        raw        = cv2.imread(os.path.join(depth_dir, fname), cv2.IMREAD_ANYDEPTH)
        if raw is None:
            continue

        # ── Depth → model tensor ────────────────────────────────
        depth_f = (raw / 1000.0).astype(np.float32)
        depth_f = np.clip(depth_f, 0.0, 1.0)
        depth_r = cv2.resize(depth_f, IMG_SIZE, interpolation=cv2.INTER_NEAREST)
        depth_t = torch.from_numpy(depth_r).unsqueeze(0)   # [1, H, W]
        depth_buf.append(depth_t)

        # GT 라벨
        gt_label   = frame_labels.get(frame_idx, 0)
        pred_label = 0
        probs      = [1.0, 0.0, 0.0]

        if len(depth_buf) >= SEQ_LEN:
            buf_list = list(depth_buf)

            # Fast : 최근 SEQ_LEN 프레임
            fast_input = torch.stack(buf_list[-SEQ_LEN:]).unsqueeze(0).cuda()  # [1,16,1,H,W]

            # Slow : 최근 프레임(마지막)을 기준으로 시간 역순으로 SLOW_DS 간격 샘플링
            max_req = SLOW_LEN * SLOW_DS
            slow_seq = []
            
            for j in range(SLOW_LEN):
                # 역순으로 필요한 프레임의 상대적 인덱스 (마지막 프레임 = -1)
                offset = max_req - 1 - j * SLOW_DS
                
                # 버퍼 크기가 작아서 필요한 프레임이 밖에 있는 경우 0번째 첫 프레임을 반복(Padding)
                if len(buf_list) <= offset:
                    slow_seq.append(buf_list[0])
                else:
                    slow_seq.append(buf_list[-(offset + 1)])
                    
            slow_seq.reverse()
            slow_input = torch.stack(slow_seq).unsqueeze(0).cuda()   # [1,16,1,H,W]

            with torch.no_grad():
                logits = model(fast_input, slow_input)
                probs_t = torch.softmax(logits, dim=1)[0].cpu().numpy()
            pred_label = int(probs_t.argmax())
            probs      = probs_t.tolist()

        confusion[gt_label, pred_label] += 1

        # ── 시각화 프레임 생성 ─────────────────────────────────────
        # 1) depth → BGR 컬러맵
        vis = depth_to_bgr(raw)

        # 2) 고정 캔버스 : HEADER_H(상단 텍스트) + depth 원본 + FOOTER_H(확률 바)
        canvas = np.zeros((out_h, out_w, 3), dtype=np.uint8)
        canvas[HEADER_H:HEADER_H + disp_h] = vis

        # 3) 상단 오버레이 텍스트
        cv2.rectangle(canvas, (0, 0), (out_w, HEADER_H - 1), (20, 20, 20), -1)
        cv2.putText(canvas, f"Frame {fi+1}/{total}", (10, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)
        gt_color = COLORS[gt_label]
        pred_color = COLORS[pred_label]
        match_m = "O" if pred_label == gt_label else "X"
        cv2.putText(canvas, f"GT  : {CLASS_NAMES[gt_label]}", (10, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, gt_color, 2, cv2.LINE_AA)
        cv2.putText(canvas, f"Pred: {CLASS_NAMES[pred_label]}  [{match_m}]", (10, 95),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, pred_color, 2, cv2.LINE_AA)

        # 4) 하단 확률 바
        bar_y0 = HEADER_H + disp_h + 5
        bar_max_w = out_w - 20
        bar_h = 20
        for ci, (cname, cprob) in enumerate(zip(CLASS_NAMES, probs)):
            by = bar_y0 + ci * (bar_h + 4)
            bw = int(cprob * bar_max_w)
            cv2.rectangle(canvas, (10, by),     (10 + bar_max_w, by + bar_h), (50, 50, 50), -1)
            cv2.rectangle(canvas, (10, by),     (10 + bw,        by + bar_h), COLORS[ci],   -1)
            cv2.putText(canvas, f"{cname} {cprob*100:4.1f}%",
                        (15, by + bar_h - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

        writer.write(canvas)

        # 실시간 화면 팝업 출력 (Headless 환경에서 X11 에러 방지를 위해 비활성화)
        # cv2.imshow('Real-time Intention Recognition Demo', canvas)
        # 33ms 대기 (약 30fps 속도 조절, esc 키 누르면 중단)
        # if cv2.waitKey(33) == 27:
        #     print("사용자에 의해 중단되었습니다.")
        #     break

        if (fi + 1) % 200 == 0:
            pct = (fi+1)/total*100
            print(f"  [{fi+1:5d}/{total}]  {pct:5.1f}%  pred={CLASS_NAMES[pred_label]}  gt={CLASS_NAMES[gt_label]}")

    writer.release()
    cv2.destroyAllWindows()

    # ── 최종 지표 ──────────────────────────────────────────────────
    print(f"\n{'='*55}")
    print(f"[ Results : {os.path.basename(session_path)} ]")
    print(f"{'='*55}")
    conf_t = torch.tensor(confusion, dtype=torch.float)
    recall    = conf_t.diag() / conf_t.sum(1).clamp_min(1e-9)
    precision = conf_t.diag() / conf_t.sum(0).clamp_min(1e-9)
    f1        = 2*precision*recall / (precision+recall).clamp_min(1e-9)
    for i, name in enumerate(CLASS_NAMES):
        gt_cnt = int(confusion[i].sum())
        print(f"  {name:8s} | Recall={recall[i]:.3f}  Prec={precision[i]:.3f}  F1={f1[i]:.3f}  (GT={gt_cnt})")
    print(f"\nMacro F-1 : {f1.mean():.4f}")
    print(f"Video saved → {out_path}")
    print(f"Confusion:\n{confusion}")


# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root',    default='/mnt/RobustIntentionData230511/real_intention_data/0219_train_data')
    parser.add_argument('--session', default='2026_02_19_12_23_21',
                        help='세션 폴더 이름 (--root 아래)')
    parser.add_argument('--out',     default='realtime_demo_target.mp4')
    args = parser.parse_args()

    # 최신 가중치 자동 탐색 (weights/ 폴더가 존재하는 것만 선택)
    # log_root   = '/home/junhee/Sim2Real_Intentions/logs'
    # candidates = [d for d in sorted(os.listdir(log_root), reverse=True)
    #               if os.path.isdir(os.path.join(log_root, d, 'weights'))
    #               and len(os.listdir(os.path.join(log_root, d, 'weights'))) > 0]
    # assert candidates, "No weight files found in any log folder!"
    
    # # 07_03_2026_23_44_07 (SlowFast 모델) 폴더 강제 지정
    # w_dir       = os.path.join(log_root, '09_03_2026_03_25_31', 'weights')
    
    # # 숫자로 이름이 된 pt 파일들 중 가장 높은 숫자를 찾음
    # pt_files = [f for f in os.listdir(w_dir) if f.endswith('.pt')]
    # latest_pt = sorted(pt_files, key=lambda x: int(os.path.splitext(x)[0]))[-1]
    
    weight_path = '/home/junhee/Sim2Real_Intentions/logs/18_03_2026_00_43_49/weights/17.pt'

    session_path = os.path.join(args.root, args.session)
    run(session_path, weight_path, args.out)
