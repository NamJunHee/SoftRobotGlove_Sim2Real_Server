import torch
import torch.nn as nn
import cv2
import os
from models.resnet_transformer_recon import ResNet_Transformer_Recon
from models.unet_conv_lstm import UNetConvLSTM, UNetConvLSTM_Cls_V5
from models.unet_tcn import (
    UNetTCN_Full_Depth,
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
import torch.nn.functional as F

device = torch.device("cuda")

INTENTION_NAMES = {
    0: "None",
    1: "Grasp",
    2: "Release",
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
    label,
    rgb_path_list,
    depth_stereo_path_list,
    depth_gt_path_list,
    img_size,
    seq_len,
    test_len=None,
):

    if test_len is None:
        test_len = len(rgb_path_list)

    out_rgb = []
    out_depth = []
    out_depth_gt = []
    out_names = []

    # ---- make output dir & prepare video writer (lazy init) ----
    w_parts = weight_path.split("/")
    log_folder = w_parts[-3]  # "22_11_2025_01_34_04"
    weight_file = w_parts[-1]  # "6.pt"
    weight_id = weight_file.split(".")[0]  # "6"
    exp_root = f"results_{log_folder}_weight_{weight_id}"
    os.makedirs(exp_root, exist_ok=True)

    p = dataset_path
    parts = p.split("/")
    if is_real:
        obj_name = parts[-4]  # jello, small_jello, campbell, our_glove, ...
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

    # t-SNE용 feature / domain / intention 라벨
    tsne_feats = []
    tsne_domains = []
    tsne_intentions = []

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
                    depth_img, (img_size[1], img_size[0]), interpolation=cv2.INTER_NEAREST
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
            depth_tensor = torch.unsqueeze(depth_tensor, 0)  # [1, H, W]
            out_depth.append(depth_tensor)

            depth_gt_tensor = array_to_tensor(depth_gt_img)
            depth_gt_tensor = torch.unsqueeze(depth_gt_tensor, 0)  # [1, H, W]
            out_depth_gt.append(depth_gt_tensor)

            out_names.append(img_name)

            if len(out_names) >= seq_len:
                out_names = out_names[-seq_len:]
                rgb_input = (
                    torch.stack(out_rgb[-seq_len:]).unsqueeze(0).cuda()
                )  # [1, T, 3, H, W]
                depth_input = (
                    torch.stack(out_depth[-seq_len:]).unsqueeze(0).cuda()
                )  # [1, T, 1, H, W]
                depth_gt_compare = (
                    torch.stack(out_depth_gt[-seq_len:]).unsqueeze(0).cuda()
                )

                # --- Reconstruction model only ---
                # UNetTCN_Full_Depth returns: recon_depth, pred_depth_flat, confidence_depth, confidence_initial
                recon_depth, pred_depth_flat, confidence_depth, confidence_initial = model(
                    rgb_input, depth_input
                )
                # recon_depth shape: [B=1, T, 1, H, W]

                # ----- GT intention label (0/1/2) -----
                gt_label = int(
                    label.loc[label["img_num"] == i, "intention"].values[0]
                )

                # ----- t-SNE feature 추출 (전체 시퀀스 [T,14,14] 사용) -----
                # recon_depth: [1, T, 1, H, W]
                seq = recon_depth[0]  # [T, 1, H, W]

                # spatial pooling: [T, 1, 224,224] -> [T, 1, 14,14]
                seq = F.adaptive_avg_pool2d(seq, (14, 14))  # [T, 1, 14, 14]

                # 채널 차원 제거: [T, 14, 14]
                seq = seq[:, 0, :, :]  # [T, 14, 14]

                # flatten: [T*14*14] = [16*14*14] = 3136
                feat_vec = seq.reshape(-1).cpu().numpy()

                # 도메인 라벨: 0 = Sim, 1 = Real
                domain_label = 1 if is_real else 0

                tsne_feats.append(feat_vec)
                tsne_domains.append(domain_label)
                tsne_intentions.append(gt_label)

                # ----- Build visualization frames (원래 코드 유지) -----
                rgb_input_frame = rgb_input[-1, -1, :, :, :].cpu().numpy()
                rgb_input_frame = np.transpose(rgb_input_frame, (1, 2, 0))
                rgb_input_frame = np.clip(
                    rgb_input_frame * 255.0, 0, 255
                ).astype(np.uint8)
                rgb_input_frame = cv2.cvtColor(rgb_input_frame, cv2.COLOR_RGB2BGR)

                h, w, _ = rgb_input_frame.shape

                gt_name = INTENTION_NAMES.get(gt_label, str(gt_label))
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

                # recon depth (마지막 프레임)
                recon_frame = recon_depth[0, -1, 0, :, :].cpu().numpy()
                recon_frame = np.clip(recon_frame, 0.0, 1.0)
                recon_frame = (recon_frame * 255).astype(np.uint8)
                recon_frame = cv2.cvtColor(recon_frame, cv2.COLOR_GRAY2BGR)

                combined = np.hstack(
                    [rgb_input_frame, depth_input_frame, recon_frame, gt_depth_frame]
                )

                # save frame as image
                cv2.imwrite(os.path.join(out_dir, f"combined_{out_names[-1]}"), combined)

                # write to video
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

    # ---- SAVE t-SNE FEATURES ----
    tsne_feats_np = np.array(tsne_feats)  # [N, 3136]
    tsne_domains_np = np.array(tsne_domains)  # [N]
    tsne_intentions_np = np.array(tsne_intentions)  # [N]

    tsne_path = os.path.join(out_dir, "tsne_depth_recon_all_features.npz")
    np.savez(
        tsne_path,
        feats=tsne_feats_np,
        domains=tsne_domains_np,
        intentions=tsne_intentions_np,
    )
    print(f"Saved t-SNE features to: {tsne_path}")

    return tsne_feats_np, tsne_domains_np, tsne_intentions_np


if __name__ == "__main__":
    weight_path = "/home/hochang/workspace/Sim2Real_Intentions/logs/22_11_2025_01_34_04/weights/6.pt"

    # dataset_paths = [
    #     "/mnt/RobustIntentionData230511/real_intention_data/single_obj/pringles/ego_view/HCL_unfilled/24_06_2024_12_24_22",
    # ]

    dataset_paths = ["/mnt/RobustIntentionData230511/intention_data_noisy_trials/5_trials"]

    is_real = False

    for dataset_path in dataset_paths:
        print("Processing dataset: ", dataset_path)
        label_path = os.path.join(dataset_path, "label.txt")

        seq_len = 16

        rgb_path = os.path.join(dataset_path, "images")
        if is_real:
            depth_stereo_path = os.path.join(dataset_path, "depth_png")
        else:
            depth_stereo_path = os.path.join(dataset_path, "depth_stereo")
        depth_gt_path = os.path.join(dataset_path, "depth_png")

        rgb_file_list = sorted(
            os.listdir(rgb_path), key=lambda x: int(x.split(".")[0])
        )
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

        rgb_path_list = rgb_path_list[:3000]
        depth_stereo_path_list = depth_stereo_path_list[:3000]
        depth_gt_path_list = depth_gt_path_list[:3000]

        label = pd.read_csv(label_path, delimiter="\t", header=None)
        headers = ["img_num", "intention"]
        label.columns = headers

        model = UNetTCN_Full_Depth(tcn_blocks=(1, 1, 2, 3, 3), tcn_kernel=(3, 3, 3)).cuda()
        model.load_state_dict(torch.load(weight_path))
        model.eval()

        print("Successful Load")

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
