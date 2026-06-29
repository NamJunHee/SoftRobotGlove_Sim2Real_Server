import torch
import torch.nn as nn
import cv2
import os
from models.resnet_transformer_recon import ResNet_Transformer_Recon
from models.unet_conv_lstm import UNetConvLSTM, UNetConvLSTM_Cls_V5
from models.unet_tcn import UNetTCN_Last_Depth_Cls, UNetTCN_Last_Depth_Cls_Table
from data_process.data_process_utils import *
import torchvision.transforms as transforms
from torchvision.transforms.functional import normalize
from time import time
import numpy as np
import pandas as pd

device = torch.device('cuda')


IMNET_MEAN = [0.485, 0.456, 0.406]
IMNET_STD  = [0.229, 0.224, 0.225]

IMG_SIZE = (224, 224)

config = {
    'img_width': 640,
    'img_height': 480,
}

config['near'] = 0.01
config['far'] = 1.5
config['fov'] = 43.21853
config['use_data_augmentation'] = True

# Multiplicative noise
config['gamma_shape'] = 1000.
config['gamma_scale'] = 0.001

# Additive noise
config['gaussian_scale_range'] = [0.003, 0.006]
config['gp_rescale_factor_range'] = [15, 20]  # [low, high (exclusive)]

# Random ellipse dropout
config['ellipse_dropout_mean'] = 10
config['ellipse_gamma_shape'] = 5.0
config['ellipse_gamma_scale'] = 1.0

# Random high gradient dropout
config['gradient_dropout_left_mean'] = 15
config['gradient_dropout_alpha'] = 2.
config['gradient_dropout_beta'] = 5.

# Random pixel dropout
config['pixel_dropout_alpha'] = 0.2
config['pixel_dropout_beta'] = 10.     

def process_depth(depth_img, config):
    # millimeters -> meters
    depth_img = (depth_img / 1000.).astype(np.float32)

    depth_img = dropout_random_ellipses(depth_img, config)
    depth_img = add_noise_to_depth_z(depth_img, config) 

    # clip depth image such that maximum observable range is 1.0m
    depth_img = np.clip(depth_img, 0.0, 1.0)
    
    return depth_img

def inference(model, is_real, label, rgb_path_list, depth_stereo_path_list, depth_gt_path_list, img_size, seq_len, test_len=None):
    
    if test_len is None:
        test_len = len(rgb_path_list)

    out_rgb = []
    out_depth = []
    out_depth_gt = []
    out_names = []

    total_test = 0
    total_test_loss = 0.0
    
    confusion = torch.zeros(3, 3, device=device)

    # ---- NEW: make output dir & prepare video writer (lazy init) ----
    out_dir = './samples_glove'
    os.makedirs(out_dir, exist_ok=True)
    video_writer = None
    fps = 15  # change if you want

    font = cv2.FONT_HERSHEY_SIMPLEX

    with torch.no_grad():
        for i in range(test_len) : 
            img_name = rgb_path_list[i].split('/')[-1]
            rgb_img = cv2.imread(rgb_path_list[i])
            depth_img = cv2.imread(depth_stereo_path_list[i], cv2.IMREAD_ANYDEPTH)
            depth_gt_img = cv2.imread(depth_gt_path_list[i], cv2.IMREAD_ANYDEPTH)

            rgb_img = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2RGB)

            if is_real :
                # depth_img = process_depth(depth_img, config)
                depth_img = (depth_img / 1000.0).astype(np.float32)
                depth_img = np.clip(depth_img, 0.0, 1.0)
            else : 
                depth_img = process_depth(depth_img, config)

            depth_gt_img = (depth_gt_img / 1000.).astype(np.float32)
            depth_gt_img = np.clip(depth_gt_img, 0.0, 1.0)  

            if rgb_img.shape != (img_size[0], img_size[1], 3) :
                rgb_img = cv2.resize(rgb_img, (img_size[1], img_size[0]), interpolation=cv2.INTER_NEAREST)
            if depth_img.shape != (img_size[0], img_size[1]) :
                depth_img = cv2.resize(depth_img, (img_size[1], img_size[0]), interpolation=cv2.INTER_NEAREST)
            if depth_gt_img.shape != (img_size[0], img_size[1]) :
                depth_gt_img = cv2.resize(depth_gt_img, (img_size[1], img_size[0]), interpolation=cv2.INTER_NEAREST)
            
            rgb_tensor = transforms.ToTensor()(rgb_img)
            # rgb_tensor = normalize(rgb_tensor, IMNET_MEAN, IMNET_STD)
            out_rgb.append(rgb_tensor)

            depth_tensor = array_to_tensor(depth_img)
            depth_tensor = torch.unsqueeze(depth_tensor, 0) # Shape: [1 x H x W]  
            out_depth.append(depth_tensor)

            depth_gt_tensor = array_to_tensor(depth_gt_img)
            depth_gt_tensor = torch.unsqueeze(depth_gt_tensor, 0) # Shape: [1 x H x W]
            out_depth_gt.append(depth_gt_tensor)

            out_names.append(img_name)
        
            if len(out_names) >= seq_len :
                out_names = out_names[-seq_len:]
                rgb_input = torch.stack(out_rgb[-seq_len:]).unsqueeze(0).cuda()          # Shape: [1 x Seq_Len x 3 x H x W]
                depth_input = torch.stack(out_depth[-seq_len:]).unsqueeze(0).cuda()      # Shape: [1 x Seq_Len x 1 x H x W]
                depth_gt_compare = torch.stack(out_depth_gt[-seq_len:]).unsqueeze(0).cuda()

                with torch.no_grad():
                    pred_depth, pred_depth_initial, confidence_depth, confidence_initial, pred_cls_logits, table_out = model(rgb_input, depth_input)
                    # pred_depth shape :  [1, 16, 1, 224, 224]

                # ----- GT & Pred intention -----
                gt_label = int(label.loc[label['img_num'] == i, 'intention'].values[0])
                gt_label_tensor = torch.tensor(gt_label).to(device)
                preds = pred_cls_logits.argmax(dim=1)  # shape [B]
                pred_label = int(preds[0].item())

                for t, p in zip([gt_label_tensor], preds.view(-1)):
                    confusion[t.long(), p.long()] += 1
                
                # ----- Build visualization frames -----
                rgb_input_frame = rgb_input[-1, -1, :, :, :].cpu().numpy()
                rgb_input_frame = np.transpose(rgb_input_frame, (1,2,0))
                # rgb_input_frame = rgb_input_frame * IMNET_STD + IMNET_MEAN
                rgb_input_frame = np.clip(rgb_input_frame * 255.0, 0, 255).astype(np.uint8)
                rgb_input_frame = cv2.cvtColor(rgb_input_frame, cv2.COLOR_RGB2BGR)

                # ---- NEW: draw texts on FIRST image (rgb_input_frame) ----
                h, w, _ = rgb_input_frame.shape
                # top-left: GT / Pred
                cv2.putText(
                    rgb_input_frame, f"GT: {gt_label}", 
                    (10, 20), font, 0.5, (0, 255, 0), 1, cv2.LINE_AA
                )
                cv2.putText(
                    rgb_input_frame, f"Pred: {pred_label}", 
                    (10, 40), font, 0.5, (0, 0, 255), 1, cv2.LINE_AA
                )
                # bottom-left: img number
                cv2.putText(
                    rgb_input_frame, f"img: {i}", 
                    (10, h - 10), font, 0.5, (255, 255, 0), 1, cv2.LINE_AA
                )

                # depth input
                depth_input_frame = depth_input[-1, -1, 0, :, :].cpu().numpy()
                depth_input_frame = (depth_input_frame*255).astype(np.uint8)
                depth_input_frame = cv2.cvtColor(depth_input_frame, cv2.COLOR_GRAY2BGR)

                # gt depth
                gt_depth_frame = depth_gt_compare[-1, -1, 0, :, :].cpu().numpy()
                gt_depth_frame = (gt_depth_frame*255).astype(np.uint8)
                gt_depth_frame = cv2.cvtColor(gt_depth_frame, cv2.COLOR_GRAY2BGR)

                # pred depth
                if pred_depth.shape != depth_input.shape :
                    pred_depth_frame = pred_depth[-1, 0, :, :].cpu().numpy()  # Shape: [H x W]
                else :
                    pred_depth_frame = pred_depth[-1, -1, 0, :, :].cpu().numpy()  # Shape: [H x W]
                pred_depth_frame = np.clip(pred_depth_frame, 0.0, 1.0)
                pred_depth_frame = (pred_depth_frame*255).astype(np.uint8)
                pred_depth_frame = cv2.cvtColor(pred_depth_frame, cv2.COLOR_GRAY2BGR)

                combined = np.hstack([rgb_input_frame, depth_input_frame, pred_depth_frame, gt_depth_frame])

                # ---- save frame as image (like before) ----
                cv2.imwrite(os.path.join(out_dir, f'combined_{out_names[-1]}'), combined)

                # ---- NEW: write to video ----
                if video_writer is None:
                    ch, cw, _ = combined.shape
                    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                    video_path = os.path.join(out_dir, 'combined_video.mp4')
                    video_writer = cv2.VideoWriter(video_path, fourcc, fps, (cw, ch))
                video_writer.write(combined)

    # ---- release video writer ----
    if video_writer is not None:
        video_writer.release()
        print(f"Saved video to: {os.path.join(out_dir, 'combined_video.mp4')}")

    recall    = confusion.diag() / confusion.sum(1).clamp_min(1e-9)
    precision = confusion.diag() / confusion.sum(0).clamp_min(1e-9)
    f1        = 2 * (precision * recall) / (precision + recall).clamp_min(1e-9)

    print(f"Recall per class : {recall.cpu().numpy()}")
    print(f"Precision per class : {precision.cpu().numpy()}")
    print(f"F-1 Score per class : {f1.cpu().numpy()}")

if __name__ == "__main__":
    weight_path = "/home/hochang/workspace/Sim2Real_Intentions/logs/15_11_2025_01_04_47/weights/17.pt"
    
    # dataset_path = '/mnt/RobustIntentionData230511/intention_data_noisy_trials/5_trials'
    # dataset_path = "/mnt/RobustIntentionData230511/real_intention_data/multi_objs/multi_objs/ego_view/HCL_unfilled/24_06_2024_12_34_24"
    # dataset_path = "/mnt/RobustIntentionData230511/real_intention_data/single_obj/jello/ego_view/HCL_unfilled/24_06_2024_12_01_58"
    dataset_path = "/mnt/RobustIntentionData230511/real_intention_data/gloves/our_glove/ego_view/HCL_unfilled/24_06_2024_12_57_04"

    dataset_paths = ['']
    is_real = True
    
    label_path = os.path.join(dataset_path, 'label.txt')

    seq_len = 16
    
    rgb_path = os.path.join(dataset_path, 'images')
    if is_real :
        depth_stereo_path = os.path.join(dataset_path, 'depth_png')
    else : 
        depth_stereo_path = os.path.join(dataset_path, 'depth_stereo')
    depth_gt_path = os.path.join(dataset_path, 'depth_png')

    rgb_file_list = sorted(os.listdir(rgb_path), key=lambda x: int(x.split('.')[0]))
    depth_stereo_file_list = sorted(os.listdir(depth_stereo_path), key=lambda x: int(x.split('.')[0]))
    depth_gt_file_list = sorted(os.listdir(depth_gt_path), key=lambda x: int(x.split('.')[0]))
    
    rgb_path_list = [os.path.join(rgb_path, f) for f in rgb_file_list]
    depth_stereo_path_list = [os.path.join(depth_stereo_path, f) for f in depth_stereo_file_list]
    depth_gt_path_list = [os.path.join(depth_gt_path, f) for f in depth_gt_file_list]  
    
    # print(rgb_path_list[:200])
    # print(depth_stereo_path_list[:200])
    # print(depth_gt_path_list[:200])
    # rgb_path_list = rgb_path_list[:500]
    # depth_stereo_path_list = depth_stereo_path_list[:500]
    # depth_gt_path_list = depth_gt_path_list[:500]

    label = pd.read_csv(label_path, delimiter='\t', header=None)
    headers = ['img_num', 'intention']
    label.columns = headers

    # print(label)
    # gt_label = label.loc[label['img_num'] == 91, 'intention'].values[0]
    # print('gt_label : ', gt_label)
    # assert False

    # model = ResNet_Transformer_Recon(num_frames=16,pretrained=True).cuda()
    model = UNetTCN_Last_Depth_Cls_Table(tcn_blocks=(1,1,2,3,3), tcn_kernel=(3,3,3)).cuda()
    model.load_state_dict(torch.load(weight_path))
    model.eval()

    inference(model, is_real, label, rgb_path_list, depth_stereo_path_list, depth_gt_path_list, IMG_SIZE, seq_len)
    
