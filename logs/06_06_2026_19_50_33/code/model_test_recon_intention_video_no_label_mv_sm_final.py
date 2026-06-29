import torch
import torch.nn as nn
import cv2
import os
from collections import deque  # Majority Voting용
from models.resnet_transformer_recon import ResNet_Transformer_Recon
from models.unet_conv_lstm import UNetConvLSTM, UNetConvLSTM_Cls_V5
from models.unet_tcn import (
    UNetTCN_Last_Depth_Cls,
    UNetTCN_Last_Depth_Cls_V2,
    UNetTCN_Last_Depth_Cls_V3,
    UNetTCN_Full_Depth_UNetTCN,
)
from data_process.data_process_utils import *
import torchvision.transforms as transforms
from torchvision.transforms.functional import normalize
from time import time
import numpy as np
import pandas as pd

device = torch.device("cuda")

INTENTION_NAMES = {
    0: "None",
    1: "Grasp",
    2: "Release",
}

# OpenCV는 BGR!
INTENTION_COLORS = {
    "None":    (0, 255, 0),   # 초록 (Green)
    "Grasp":   (0, 0, 255),   # 빨강 (Red)
    "Release": (255, 0, 0),   # 파랑 (Blue)
}

IMNET_MEAN = [0.485, 0.456, 0.406]
IMNET_STD = [0.229, 0.224, 0.225]

IMG_SIZE = (224, 224)

config = {
    "img_width": 640,
    "img_height": 480,
}

config["near"] = 0.01
config["far"] = 1.5
config["fov"] = 43.21853
config["use_data_augmentation"] = True

# Multiplicative noise
config["gamma_shape"] = 1000.0
config["gamma_scale"] = 0.001

# Additive noise
config["gaussian_scale_range"] = [0.003, 0.006]
config["gp_rescale_factor_range"] = [15, 20]  # [low, high (exclusive)]

# Random ellipse dropout
config["ellipse_dropout_mean"] = 10
config["ellipse_gamma_shape"] = 5.0
config["ellipse_gamma_scale"] = 1.0

# Random high gradient dropout
config["gradient_dropout_left_mean"] = 15
config["gradient_dropout_alpha"] = 2.0
config["gradient_dropout_beta"] = 5.0

# Random pixel dropout
config["pixel_dropout_alpha"] = 0.2
config["pixel_dropout_beta"] = 10.0


def process_depth(depth_img, config):
    # millimeters -> meters
    depth_img = (depth_img / 1000.0).astype(np.float32)

    depth_img = dropout_random_ellipses(depth_img, config)
    depth_img = add_noise_to_depth_z(depth_img, config)

    # clip depth image such that maximum observable range is 1.0m
    depth_img = np.clip(depth_img, 0.0, 1.0)

    return depth_img


def inference(
    model,
    weight_path,
    dataset_path,
    is_real,
    label,  # DataFrame or None
    rgb_path_list,
    depth_stereo_path_list,
    depth_gt_path_list,
    img_size,
    seq_len,
    test_len=None,
):

    has_label = label is not None

    if test_len is None:
        test_len = len(rgb_path_list)

    out_rgb = []
    out_depth = []
    out_depth_gt = []
    out_names = []

    # confusion matrix는 label이 있을 때만 의미 있음
    if has_label:
        confusion = torch.zeros(3, 3, device=device)
    else:
        confusion = None

    # ---- NEW: make output dir & prepare video writer (lazy init) ----
    w_parts = weight_path.split("/")
    log_folder = w_parts[-3]  # "17_11_2025_02_26_03"
    weight_file = w_parts[-1]  # "9.pt"
    weight_id = weight_file.split(".")[0]  # "9"
    exp_root = f"results_{log_folder}_weight_{weight_id}"
    os.makedirs(exp_root, exist_ok=True)

    print("root: ", exp_root)

    p = dataset_path
    parts = p.split("/")
    if is_real:
        obj_name = "patient"  # jello, small_jello, campbell, our_glove, ...
        date_str = parts[-1]  # 24_06_2024_12_01_58, ...
    else:
        obj_name = parts[-2]  # noisy_trials
        date_str = parts[-1]  # 5_trials ...

    out_dir = os.path.join(exp_root, f"{obj_name}/{date_str}")
    os.makedirs(out_dir, exist_ok=True)
    print("Output being saved to : ", out_dir)

    video_writer = None
    fps = 30  # change if you want

    font = cv2.FONT_HERSHEY_SIMPLEX

    # --- Majority Voting window (size 5) ---
    mv_window = deque(maxlen=5)   # 최근 5개의 pred_label 저장
    prev_final_label = None       # 규칙 적용 후 최종 레이블의 이전값

    with torch.no_grad():
        for i in range(test_len):
            img_name = rgb_path_list[i].split("/")[-1]
            rgb_img = cv2.imread(rgb_path_list[i])
            depth_img = cv2.imread(depth_stereo_path_list[i], cv2.IMREAD_ANYDEPTH)
            depth_gt_img = cv2.imread(depth_gt_path_list[i], cv2.IMREAD_ANYDEPTH)

            rgb_img = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2RGB)

            if is_real:
                depth_img = (depth_img / 1000.0).astype(np.float32)
                depth_img = np.clip(depth_img, 0.0, 1.0)
            else:
                depth_img = process_depth(depth_img, config)

            depth_gt_img = (depth_gt_img / 1000.0).astype(np.float32)
            depth_gt_img = np.clip(depth_gt_img, 0.0, 1.0)

            if rgb_img.shape != (img_size[0], img_size[1], 3):
                rgb_img = cv2.resize(
                    rgb_img, (img_size[1], img_size[0]), interpolation=cv2.INTER_NEAREST
                )
            if depth_img.shape != (img_size[0], img_size[1]):
                depth_img = cv2.resize(
                    depth_img,
                    (img_size[1], img_size[0]),
                    interpolation=cv2.INTER_NEAREST,
                )
            if depth_gt_img.shape != (img_size[0], img_size[1]):
                depth_gt_img = cv2.resize(
                    depth_gt_img,
                    (img_size[1], img_size[0]),
                    interpolation=cv2.INTER_NEAREST,
                )

            rgb_tensor = transforms.ToTensor()(rgb_img)
            out_rgb.append(rgb_tensor)

            depth_tensor = array_to_tensor(depth_img)
            depth_tensor = torch.unsqueeze(depth_tensor, 0)  # [1 x H x W]
            out_depth.append(depth_tensor)

            depth_gt_tensor = array_to_tensor(depth_gt_img)
            depth_gt_tensor = torch.unsqueeze(depth_gt_tensor, 0)  # [1 x H x W]
            out_depth_gt.append(depth_gt_tensor)

            out_names.append(img_name)

            if len(out_names) >= seq_len:
                out_names = out_names[-seq_len:]
                rgb_input = (
                    torch.stack(out_rgb[-seq_len:]).unsqueeze(0).cuda()
                )  # [1 x Seq_Len x 3 x H x W]
                depth_input = (
                    torch.stack(out_depth[-seq_len:]).unsqueeze(0).cuda()
                )  # [1 x Seq_Len x 1 x H x W]
                depth_gt_compare = (
                    torch.stack(out_depth_gt[-seq_len:]).unsqueeze(0).cuda()
                )

                with torch.no_grad():
                    (
                        pred_depth,
                        pred_depth_initial,
                        confidence_depth,
                        confidence_initial,
                        pred_cls_logits,
                    ) = model(rgb_input, depth_input)
                    # pred_depth shape :  [1, 16, 1, 224, 224]

                # ----- Pred intention (raw) -----
                preds = pred_cls_logits.argmax(dim=1)  # shape [B]
                pred_label = int(preds[0].item())      # 0/1/2 ...

                # ----- Majority Voting (window size = 5) -----
                mv_window.append(pred_label)
                window_vals = list(mv_window)
                # 클래스 수 3개 (0,1,2) 라고 가정
                counts = np.bincount(window_vals, minlength=3)
                mv_label = int(counts.argmax())

                # ----- 추가 규칙: 1↔2 바로 점프 금지 -----
                if prev_final_label is None:
                    final_label = mv_label
                else:
                    if prev_final_label == 1 and mv_label == 2:
                        # 1 → 2 점프 금지 → 계속 1 유지
                        final_label = 1
                    elif prev_final_label == 2 and mv_label == 1:
                        # 2 → 1 점프 금지 → 계속 2 유지
                        final_label = 2
                    else:
                        final_label = mv_label

                # 다음 프레임을 위해 저장
                prev_final_label = final_label

                # ----- (optional) GT intention & confusion matrix -----
                if has_label:
                    gt_label = int(
                        label.loc[label["img_num"] == i, "intention"].values[0]
                    )
                    gt_label_tensor = torch.tensor(gt_label, device=device)

                    # 규칙 적용 후 최종 레이블 기준으로 confusion 업데이트
                    p_final = torch.tensor(final_label, device=device)
                    confusion[gt_label_tensor.long(), p_final.long()] += 1

                # ----- Build visualization frames -----
                rgb_input_frame = rgb_input[-1, -1, :, :, :].cpu().numpy()
                rgb_input_frame = np.transpose(rgb_input_frame, (1, 2, 0))
                rgb_input_frame = np.clip(
                    rgb_input_frame * 255.0, 0, 255
                ).astype(np.uint8)
                rgb_input_frame = cv2.cvtColor(rgb_input_frame, cv2.COLOR_RGB2BGR)

                # ---- draw texts on FIRST image (rgb_input_frame) ----
                h, w, _ = rgb_input_frame.shape
                
                final_name = INTENTION_NAMES.get(final_label, str(pred_label))

                if has_label:
                    gt_name   = INTENTION_NAMES.get(gt_label,   str(gt_label))
                    cv2.putText(
                        rgb_input_frame,
                        f"GT: {gt_name}",
                        (10, 20),
                        font,
                        0.5,
                        (0, 255, 0),
                        1,
                        cv2.LINE_AA,
                    )

                # ---- Pred: 를 검정색, 의도 단어를 색깔별로 출력 ----
                base_x, base_y = 10, 40

                pred_prefix = "Pred:"
                # 1) Pred: (검정색)
                cv2.putText(
                    rgb_input_frame,
                    pred_prefix,
                    (base_x, base_y),
                    font,
                    0.5,
                    (0, 0, 0),    # 검정
                    1,
                    cv2.LINE_AA,
                )

                # Pred: 텍스트의 폭 계산해서 그 뒤에 의도 단어 붙이기
                (text_w, text_h), baseline = cv2.getTextSize(pred_prefix, font, 0.5, 1)

                intent_text  = f" {final_name}"  # 앞에 공백 하나 넣어서 간격 확보
                intent_color = INTENTION_COLORS.get(final_name, (0, 0, 0))  # 혹시 몰라 기본은 검정

                cv2.putText(
                    rgb_input_frame,
                    intent_text,
                    (base_x + text_w, base_y),
                    font,
                    0.5,
                    intent_color,
                    1,
                    cv2.LINE_AA,
                )
                # bottom-left: img number
                cv2.putText(
                    rgb_input_frame,
                    f"img: {i}",
                    (10, h - 10),
                    font,
                    0.5,
                    (255, 255, 0),
                    1,
                    cv2.LINE_AA,
                )

                # depth input
                depth_input_frame = depth_input[-1, -1, 0, :, :].cpu().numpy()
                depth_input_frame = (depth_input_frame * 255).astype(np.uint8)
                depth_input_frame = cv2.cvtColor(
                    depth_input_frame, cv2.COLOR_GRAY2BGR
                )

                # gt depth
                gt_depth_frame = depth_gt_compare[-1, -1, 0, :, :].cpu().numpy()
                gt_depth_frame = (gt_depth_frame * 255).astype(np.uint8)
                gt_depth_frame = cv2.cvtColor(gt_depth_frame, cv2.COLOR_GRAY2BGR)

                # pred depth
                if pred_depth.shape != depth_input.shape:
                    pred_depth_frame = pred_depth[-1, 0, :, :].cpu().numpy()
                else:
                    pred_depth_frame = pred_depth[-1, -1, 0, :, :].cpu().numpy()
                pred_depth_frame = np.clip(pred_depth_frame, 0.0, 1.0)
                pred_depth_frame = (pred_depth_frame * 255).astype(np.uint8)
                pred_depth_frame = cv2.cvtColor(
                    pred_depth_frame, cv2.COLOR_GRAY2BGR
                )

                combined = np.hstack(
                    [rgb_input_frame, depth_input_frame, pred_depth_frame, gt_depth_frame]
                )

                # ---- save frame as image ----
                cv2.imwrite(os.path.join(out_dir, f"combined_{out_names[-1]}"), combined)

                # ---- write to video ----
                if video_writer is None:
                    ch, cw, _ = combined.shape
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    video_path = os.path.join(out_dir, "combined_video.mp4")
                    video_writer = cv2.VideoWriter(video_path, fourcc, fps, (cw, ch))
                video_writer.write(combined)

    # ---- release video writer ----
    if video_writer is not None:
        video_writer.release()
        print(f"Saved video to: {os.path.join(out_dir, 'combined_video.mp4')}")

    # ---- confusion matrix & metrics (only if we have labels) ----
    if has_label:
        recall = confusion.diag() / confusion.sum(1).clamp_min(1e-9)
        precision = confusion.diag() / confusion.sum(0).clamp_min(1e-9)
        f1 = 2 * (precision * recall) / (precision + recall).clamp_min(1e-9)

        print(f"Recall per class : {recall.cpu().numpy()}")
        print(f"Precision per class : {precision.cpu().numpy()}")
        print(f"F-1 Score per class : {f1.cpu().numpy()}")

        # ---- SAVE CONFUSION MATRIX TO TEXT FILE ----
        conf_np = confusion.cpu().numpy()
        recall_np = recall.cpu().numpy()
        precision_np = precision.cpu().numpy()
        f1_np = f1.cpu().numpy()

        txt_path = os.path.join(out_dir, "confusion_matrix.txt")
        with open(txt_path, "w") as f:
            f.write("Confusion Matrix (rows=GT, cols=Final label):\n")
            f.write(str(conf_np) + "\n\n")

            f.write("Recall per class:\n")
            f.write(str(recall_np) + "\n\n")

            f.write("Precision per class:\n")
            f.write(str(precision_np) + "\n\n")

            f.write("F1 Score per class:\n")
            f.write(str(f1_np) + "\n\n")

        print(f"Saved confusion matrix to: {txt_path}")
    else:
        print("No label file provided -> skipped confusion matrix & metrics.")


if __name__ == "__main__":
    weight_path = "/home/hochang/workspace/Sim2Real_Intentions/logs/30_11_2025_17_58_07/weights/37.pt"

    dataset_paths = [
        "/mnt/RobustIntentionData230511/28_11_2025_15_44_36-20251202T025356Z-1-001/28_11_2025_15_44_36",
        "/mnt/RobustIntentionData230511/28_11_2025_13_39_38-20251202T114356Z-1-001/28_11_2025_13_39_38"
    
    ]

    is_real = True

    for dataset_path in dataset_paths:
        print("Processing dataset: ", dataset_path)
        label_path = os.path.join(dataset_path, "label.txt")

        seq_len = 16

        rgb_path = os.path.join(dataset_path, "t_cam2_rgb")

        if is_real:
            depth_stereo_path = os.path.join(dataset_path, "t_cam2_depth")
        else:
            depth_stereo_path = os.path.join(dataset_path, "depth_stereo")

        depth_gt_path = os.path.join(dataset_path, "t_cam2_depth")

        rgb_file_list = sorted(os.listdir(rgb_path), key=lambda x: int(x.split(".")[0]))
        depth_stereo_file_list = sorted(
            os.listdir(depth_stereo_path), key=lambda x: int(x.split(".")[0])
        )
        depth_gt_file_list = sorted(
            os.listdir(depth_gt_path), key=lambda x: int(x.split(".")[0])
        )

        rgb_path_list = [os.path.join(rgb_path, f) for f in rgb_file_list]
        depth_stereo_path_list = [
            os.path.join(depth_stereo_path, f) for f in depth_stereo_file_list
        ]
        depth_gt_path_list = [
            os.path.join(depth_gt_path, f) for f in depth_gt_file_list
        ]

        # ---- label.txt 이 없으면 None 으로 처리 ----
        if os.path.exists(label_path):
            label = pd.read_csv(label_path, delimiter="\t", header=None)
            headers = ["img_num", "intention"]
            label.columns = headers
            print("Loaded label file:", label_path)
        else:
            label = None
            print("label.txt not found, running without labels.")

        model = UNetTCN_Full_Depth_UNetTCN(
            tcn_blocks=(1, 1, 2, 3, 3), tcn_kernel=(3, 3, 3)
        ).cuda()
        model.load_state_dict(torch.load(weight_path))
        model.eval()
        print("Model Loaded")

        # rgb_path_list = rgb_path_list[:3000]
        # depth_stereo_path_list = depth_stereo_path_list[:3000]
        # depth_gt_path_list = depth_gt_path_list[:3000]

        inference(
            model,
            weight_path,
            dataset_path,
            is_real,
            label,
            rgb_path_list,
            depth_stereo_path_list,
            depth_gt_path_list,
            IMG_SIZE,
            seq_len,
        )
        print(f"Finished inference for dataset: {dataset_path}")
