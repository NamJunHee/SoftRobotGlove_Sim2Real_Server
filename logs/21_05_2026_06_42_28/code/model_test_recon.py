import torch
import torch.nn as nn
import cv2
import os
from models.resnet_transformer_recon import ResNet_Transformer_Recon
from models.unet_conv_lstm import UNetConvLSTM
from data_process.data_process_utils import *
import torchvision.transforms as transforms
from torchvision.transforms.functional import normalize
from time import time
import numpy as np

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

def inference(model, rgb_path_list, depth_stereo_path_list, depth_gt_path_list, img_size, seq_len, test_len=None):
    
    if test_len is None:
        test_len = len(rgb_path_list)

    out_rgb = []
    out_depth = []
    out_depth_gt = []
    out_names = []

    for i in range(test_len) : 
        img_name = rgb_path_list[i].split('/')[-1]
        rgb_img = cv2.imread(rgb_path_list[i])
        depth_img = cv2.imread(depth_stereo_path_list[i], cv2.IMREAD_ANYDEPTH)
        depth_gt_img = cv2.imread(depth_gt_path_list[i], cv2.IMREAD_ANYDEPTH)

        # depth_img = process_depth(depth_img, config)
        depth_img = (depth_img / 1000.0).astype(np.float32)
        depth_img = np.clip(depth_img, 0.0, 1.0)
        depth_gt_img = (depth_gt_img / 1000.).astype(np.float32)
        depth_gt_img = np.clip(depth_gt_img, 0.0, 1.0)  

        if rgb_img.shape != (img_size[0], img_size[1], 3) :
            rgb_img = cv2.resize(rgb_img, (img_size[1], img_size[0]), interpolation=cv2.INTER_NEAREST)
        if depth_img.shape != (img_size[0], img_size[1]) :
            depth_img = cv2.resize(depth_img, (img_size[1], img_size[0]), interpolation=cv2.INTER_NEAREST)
        if depth_gt_img.shape != (img_size[0], img_size[1]) :
            depth_gt_img = cv2.resize(depth_gt_img, (img_size[1], img_size[0]), interpolation=cv2.INTER_NEAREST)
        
        rgb_img = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2RGB)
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
                pred_depth, pred_depth_initial, confidence_depth, confidence_initial = model(rgb_input, depth_input)
                # pred_depth shape :  [1, 16, 1, 224, 224]

            rgb_input_frame = rgb_input[-1, -1, :, :, :].cpu().numpy()
            rgb_input_frame = np.transpose(rgb_input_frame, (1,2,0))
            # rgb_input_frame = rgb_input_frame * IMNET_STD + IMNET_MEAN
            rgb_input_frame = np.clip(rgb_input_frame * 255.0, 0, 255).astype(np.uint8)
            rgb_input_frame = cv2.cvtColor(rgb_input_frame, cv2.COLOR_RGB2BGR)
            # For visualization, take the last frame's prediction
            depth_input_frame = depth_input[-1, -1, 0, :, :].cpu().numpy()
            depth_input_frame = (depth_input_frame*255).astype(np.uint8)
            depth_input_frame = cv2.cvtColor(depth_input_frame, cv2.COLOR_GRAY2BGR)
            # print(f'depth_in min : {np.min(depth_input_frame)}')
            # print(f'depth_in max : {np.max(depth_input_frame)}')  
            # cv2.imwrite(f'depth_in_{out_names[-1]}', depth_input_frame)

            gt_depth_frame = depth_gt_compare[-1, -1, 0, :, :].cpu().numpy()
            gt_depth_frame = (gt_depth_frame*255).astype(np.uint8)
            gt_depth_frame = cv2.cvtColor(gt_depth_frame, cv2.COLOR_GRAY2BGR)
            # print(f'gt min : {np.min(gt_depth_frame)}')
            # print(f'gt max : {np.max(gt_depth_frame)}')  
            # cv2.imwrite(f'gt_{out_names[-1]}', gt_depth_frame)

            # Some moedels accept a sequence of images only to reconstruct the last one.
            if pred_depth.shape != depth_input.shape :
                pred_depth_frame = pred_depth[-1, 0, :, :].cpu().numpy()  # Shape: [H x W]
            else :
                pred_depth_frame = pred_depth[-1, -1, 0, :, :].cpu().numpy()  # Shape: [H x W]
            pred_depth_frame = np.clip(pred_depth_frame, 0.0, 1.0)

            pred_depth_frame = (pred_depth_frame*255).astype(np.uint8)   # meters -> millimeters
            pred_depth_frame = cv2.cvtColor(pred_depth_frame, cv2.COLOR_GRAY2BGR)

            # print(f'pred min : {np.min(pred_depth_frame)}')
            # print(f'pred max : {np.max(pred_depth_frame)}')    
            # cv2.imwrite(f'recon_out_{out_names[-1]}', pred_depth_frame)
            
            combined = np.hstack([rgb_input_frame, depth_input_frame, pred_depth_frame, gt_depth_frame])
            cv2.imwrite(f'./samples_multi_objs/combined_{out_names[-1]}', combined)
    
    # out_rgb = torch.stack(out_rgb).cuda()          # Shape: [N x 3 x H x W]
    # out_depth = torch.stack(out_depth).cuda()      # Shape: [N x 1 x H x W]
    # out_depth_gt = torch.stack(out_depth_gt).cuda()  # Shape: [N x 1 x H x W
    
    # print(out_rgb.shape)
    # print(out_depth.shape)
    # print(out_depth_gt.shape)
    # return

if __name__ == "__main__":
    # weight_path = "/home/hochang/workspace/Sim2Real_Intentions/logs/24_10_2025_07_51_17/weights/0.pt"
    weight_path = "/home/hochang/workspace/Sim2Real_Intentions/logs/30_10_2025_01_42_50/weights/12.pt"
    # dataset_path = "/mnt/RobustIntentionData230511/intention_data_stereo_height_15_noisy_moves/52"
    dataset_path = "/mnt/RobustIntentionData230511/real_intention_data/multi_objs/multi_objs/ego_view/HCL_unfilled/24_06_2024_12_34_24"

    seq_len = 16

    # rgb_path = os.path.join(dataset_path, 'images')
    # depth_stereo_path = os.path.join(dataset_path, 'depth_stereo')
    # depth_gt_path = os.path.join(dataset_path, 'depth_png')
    
    rgb_path = os.path.join(dataset_path, 'images')
    depth_stereo_path = os.path.join(dataset_path, 'depth_png')
    depth_gt_path = os.path.join(dataset_path, 'depth_png')

    rgb_file_list = sorted(os.listdir(rgb_path), key=lambda x: int(x.split('.')[0]))
    depth_stereo_file_list = sorted(os.listdir(depth_stereo_path), key=lambda x: int(x.split('.')[0]))
    depth_gt_file_list = sorted(os.listdir(depth_gt_path), key=lambda x: int(x.split('.')[0]))
    
    rgb_path_list = [os.path.join(rgb_path, f) for f in rgb_file_list]
    depth_stereo_path_list = [os.path.join(depth_stereo_path, f) for f in depth_stereo_file_list]
    depth_gt_path_list = [os.path.join(depth_gt_path, f) for f in depth_gt_file_list]  
    
    # print(rgb_path_list[:5])
    # print(depth_stereo_path_list[:5])
    # print(depth_gt_path_list[:5])

    # model = ResNet_Transformer_Recon(num_frames=16,pretrained=True).cuda()
    model = UNetConvLSTM().cuda()
    model.load_state_dict(torch.load(weight_path))
    model.eval()

    inference(model, rgb_path_list, depth_stereo_path_list, depth_gt_path_list, IMG_SIZE, seq_len)
    
