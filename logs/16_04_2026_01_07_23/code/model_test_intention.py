import torch
import torch.nn as nn
import cv2
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2"

from models.resnet_transformer_recon import ResNet_Transformer_Recon
from models.unet_conv_lstm import UNetConvLSTM, UNetConvLSTM_Cls_V5
from models.unet_tcn import UNetTCN_Last_Depth_Cls_Only
from models.dirnet_with_slow import UNetTCN_SlowFast_Cls
from data_process.data_process_utils import *
import torchvision.transforms as transforms
from torchvision.transforms.functional import normalize
from time import time
import numpy as np
import pandas as pd
from tqdm import tqdm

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

    # 테스트 환경에서는 랜덤 노이즈 증강(Augmentation)이 들어가면 안 되므로 주석 처리
    # depth_img = dropout_random_ellipses(depth_img, config)
    # depth_img = add_noise_to_depth_z(depth_img, config) 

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
    
    for i in range(test_len) : 
        img_name = rgb_path_list[i].split('/')[-1]
        rgb_img = cv2.imread(rgb_path_list[i])
        depth_img = cv2.imread(depth_stereo_path_list[i], cv2.IMREAD_ANYDEPTH)
        depth_gt_img = cv2.imread(depth_gt_path_list[i], cv2.IMREAD_ANYDEPTH)

        if is_real :
            # depth_img = process_depth(depth_img, config)
            depth_img = (depth_img / 65535.0).astype(np.float32)
            depth_img = np.clip(depth_img, 0.0, 1.0)
        else : 
            depth_img = process_depth(depth_img, config)

        depth_gt_img = (depth_gt_img / 65535.).astype(np.float32)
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
                # pred_depth, pred_depth_initial, confidence_depth, confidence_initial, pred_cls_logits = model(rgb_input, depth_input)
                pred_cls_logits = model(rgb_input, depth_input)

                # pred_depth shape :  [1, 16, 1, 224, 224]

            gt_label = label.loc[label['img_num'] == i, 'intention'].values[0]
            gt_label_tensor = torch.tensor(gt_label).to(device)
            preds = pred_cls_logits.argmax(dim=1)
            for t, p in zip([gt_label_tensor], preds.view(-1)):
                confusion[t.long(), p.long()] += 1
            '''
            rgb_input_frame = rgb_input[-1, -1, :, :, :].cpu().numpy()
            rgb_input_frame = np.transpose(rgb_input_frame, (1,2,0))
            # rgb_input_frame = rgb_input_frame * IMNET_STD + IMNET_MEAN
            rgb_input_frame = np.clip(rgb_input_frame * 255.0, 0, 255).astype(np.uint8)
            rgb_input_frame = cv2.cvtColor(rgb_input_frame, cv2.COLOR_RGB2BGR)
            # For visualization, take the last frame's prediction
            depth_input_frame = depth_input[-1, -1, 0, :, :].cpu().numpy()
            depth_input_frame = (depth_input_frame*255).astype(np.uint8)
            depth_input_frame = cv2.cvtColor(depth_input_frame, cv2.COLOR_GRAY2BGR)

            gt_depth_frame = depth_gt_compare[-1, -1, 0, :, :].cpu().numpy()
            gt_depth_frame = (gt_depth_frame*255).astype(np.uint8)
            gt_depth_frame = cv2.cvtColor(gt_depth_frame, cv2.COLOR_GRAY2BGR)

            # Some moedels accept a sequence of images only to reconstruct the last one.
            if pred_depth.shape != depth_input.shape :
                pred_depth_frame = pred_depth[-1, 0, :, :].cpu().numpy()  # Shape: [H x W]
            else :
                pred_depth_frame = pred_depth[-1, -1, 0, :, :].cpu().numpy()  # Shape: [H x W]
            pred_depth_frame = np.clip(pred_depth_frame, 0.0, 1.0)

            pred_depth_frame = (pred_depth_frame*255).astype(np.uint8)   # meters -> millimeters
            pred_depth_frame = cv2.cvtColor(pred_depth_frame, cv2.COLOR_GRAY2BGR)

            combined = np.hstack([rgb_input_frame, depth_input_frame, pred_depth_frame, gt_depth_frame])
            cv2.imwrite(f'./sample_multi_objs_recon_cls/combined_{out_names[-1]}', combined)
            '''
    recall    = confusion.diag() / confusion.sum(1).clamp_min(1e-9)
    precision = confusion.diag() / confusion.sum(0).clamp_min(1e-9)
    f1        = 2 * (precision * recall) / (precision + recall).clamp_min(1e-9)

    print(f"Recall per class : {recall.cpu().numpy()}")
    print(f"Precision per class : {precision.cpu().numpy()}")
    print(f"F-1 Score per class : {f1.cpu().numpy()}")

def inference_slowfast(model, is_real, label, rgb_path_list, depth_stereo_path_list, depth_gt_path_list, img_size, seq_len=16, slow_seq_len=8, slow_downsample=4, test_len=None):
    """
    SlowFast 구조 기반 추론: short(16) RGB/Depth + long(64) Depth 시퀀스 동시 입력
    slow_seq_len: long window 프레임 수 (예: 64)
    slow_downsample: slow branch 프레임 샘플링 간격 (예: 4)
    """
    if test_len is None:
        test_len = len(rgb_path_list)

    out_rgb = []
    out_depth = []
    out_depth_gt = []
    out_names = []

    confusion = torch.zeros(3, 3, device=device)

    for i in tqdm(range(test_len), desc="Testing Images"):
        img_name = rgb_path_list[i].split('/')[-1]
        # RGB 1장씩 불러오는 작업은 더 이상 필요 없으므로 주석 처리
        # rgb_img = cv2.imread(rgb_path_list[i])
        depth_img = cv2.imread(depth_stereo_path_list[i], cv2.IMREAD_ANYDEPTH)
        depth_gt_img = cv2.imread(depth_gt_path_list[i], cv2.IMREAD_ANYDEPTH)

        if is_real:
            depth_img = (depth_img / 1000.0).astype(np.float32)
            depth_img = np.clip(depth_img, 0.0, 1.0)
        else:
            depth_img = process_depth(depth_img, config)

        depth_gt_img = (depth_gt_img / 1000.).astype(np.float32)
        depth_gt_img = np.clip(depth_gt_img, 0.0, 1.0)

        # Resize to match model training resolution
        if depth_img.shape != (img_size[0], img_size[1]):
            depth_img = cv2.resize(depth_img, (img_size[1], img_size[0]), interpolation=cv2.INTER_NEAREST)
        if depth_gt_img.shape != (img_size[0], img_size[1]):
            depth_gt_img = cv2.resize(depth_gt_img, (img_size[1], img_size[0]), interpolation=cv2.INTER_NEAREST)

        # rgb_img = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2RGB)
        # rgb_tensor = transforms.ToTensor()(rgb_img)
        # out_rgb.append(rgb_tensor)

        depth_tensor = array_to_tensor(depth_img)
        depth_tensor = torch.unsqueeze(depth_tensor, 0)
        out_depth.append(depth_tensor)

        depth_gt_tensor = array_to_tensor(depth_gt_img)
        depth_gt_tensor = torch.unsqueeze(depth_gt_tensor, 0)
        out_depth_gt.append(depth_gt_tensor)

        out_names.append(img_name)

        if len(out_names) >= seq_len:
            # short window (DIR-Net): 마지막 16프레임
            # rgb_input = torch.stack(out_rgb[-seq_len:]).unsqueeze(0).cuda()
            depth_input = torch.stack(out_depth[-seq_len:]).unsqueeze(0).cuda()      # [1, 16, 1, H, W]
            # long window (Slow): 마지막 128프레임(8프레임마다 샘플링) => 총 16프레임
            slow_depth_seq = []
            zero_tensor = torch.zeros_like(out_depth[0])
            for j in range(slow_seq_len):
                idx = len(out_depth) - 1 - (slow_seq_len - 1 - j) * slow_downsample
                if idx < 0:
                    slow_depth_seq.append(zero_tensor)
                else:
                    slow_depth_seq.append(out_depth[idx])
            
            depth_slow_input = torch.stack(slow_depth_seq).unsqueeze(0).cuda()  # [1, 16, 1, H, W]

            with torch.no_grad():
                pred_cls_logits = model(depth_input, depth_slow_input)

            gt_label = label.loc[label['img_num'] == i, 'intention'].values[0]
            gt_label_tensor = torch.tensor(gt_label).to(device)
            preds = pred_cls_logits.argmax(dim=1)
            for t, p in zip([gt_label_tensor], preds.view(-1)):
                confusion[t.long(), p.long()] += 1

    recall    = confusion.diag() / confusion.sum(1).clamp_min(1e-9)
    precision = confusion.diag() / confusion.sum(0).clamp_min(1e-9)
    f1        = 2 * (precision * recall) / (precision + recall).clamp_min(1e-9)

    print(f"Recall per class : {recall.cpu().numpy()}")
    print(f"Precision per class : {precision.cpu().numpy()}")
    print(f"F-1 Score per class : {f1.cpu().numpy()}")

if __name__ == "__main__":
    print("Testing script started")
    # weight_path = "/home/junhee/Sim2Real_Intentions/logs/18_03_2026_00_43_49/weights/17.pt"
    # weight_path = "/home/junhee/Sim2Real_Intentions/logs/19_03_2026_00_01_45/weights/19.pt"
    # weight_path = "/home/junhee/Sim2Real_Intentions/logs/16_03_2026_17_29_32/weights/46.pt"

    # weight_path = "/home/junhee/Sim2Real_Intentions/logs/22_03_2026_21_40_31/weights/1.pt" # AllReconRansac
    # weight_path = "/home/junhee/Sim2Real_Intentions/logs/23_03_2026_17_17_03/weights/8.pt" # TrainRansac_TestReconRansac
    weight_path = "/home/junhee/Sim2Real_Intentions/logs/25_03_2026_01_14_40/weights/5.pt" # Only_Ransac

    weight_path = "/home/junhee/Sim2Real_Intentions/logs/06_04_2026_03_37_15/weights/4.pt"

    # dataset_path = "/mnt/RobustIntentionData230511/real_intention_data/single_obj/jello/ego_view/HCL_unfilled/24_06_2024_12_15_02"
    # dataset_path = "/mnt/RobustIntentionData230511/real_intention_data/single_obj/jello/ego_view/HCL_unfilled/24_06_2024_12_15_02"

    # dataset_path = "/mnt/RobustIntentionData230511/real_intention_data/multi_objs/multi_objs/ego_view/HCL_unfilled/24_06_2024_12_34_24"
    # dataset_path = "/mnt/RobustIntentionData230511/real_intention_data/single_obj/pringles/ego_view/HCL_unfilled/24_06_2024_12_24_22"
    # dataset_path = "/mnt/RobustIntentionData230511/real_intention_data/single_obj/campbell/ego_view/HCL_unfilled/24_06_2024_12_20_10"
    dataset_path = "/mnt/RobustIntentionData230511/real_intention_data/0219_train_data/2026_02_19_12_23_21"

    is_real = True
    label_path = os.path.join(dataset_path, 'label.txt')
    
    import yaml
    with open('configs/default.yml') as f:
        yaml_cfg = yaml.safe_load(f).get('Sim2Real_SlowFast_Train', {})
    
    seq_len = yaml_cfg.get('Seq_Len', 16)
    slow_seq_len = yaml_cfg.get('Slow_Seq_Len', 8) 
    slow_downsample = yaml_cfg.get('Slow_Stride', 8)
    
    depth_stereo_path = os.path.join(dataset_path, 't_cam2_depth')
    depth_gt_path = os.path.join(dataset_path, 't_cam2_depth')

    depth_stereo_path = os.path.join(dataset_path, 'depth_png_ransac')
    depth_gt_path = os.path.join(dataset_path, 'depth_png_ransac')

    print("depth_stereo_path :", depth_stereo_path)
    print("depth_gt_path :", depth_gt_path)

    
    depth_stereo_file_list = sorted([f for f in os.listdir(depth_stereo_path) if f.endswith('.png')], key=lambda x: int(x.split('.')[0]))
    depth_gt_file_list = sorted([f for f in os.listdir(depth_gt_path) if f.endswith('.png')], key=lambda x: int(x.split('.')[0]))
    
    depth_stereo_path_list = [os.path.join(depth_stereo_path, f) for f in depth_stereo_file_list]
    depth_gt_path_list = [os.path.join(depth_gt_path, f) for f in depth_gt_file_list]
    rgb_path_list = depth_stereo_path_list # Dummy list equivalent in length
    # rgb_path_list = rgb_path_list[:500]
    # depth_stereo_path_list = depth_stereo_path_list[:500]
    # depth_gt_path_list = depth_gt_path_list[:500]
    label = pd.read_csv(label_path, delimiter='\t', header=None)
    headers = ['img_num', 'intention']
    label.columns = headers
    model = UNetTCN_SlowFast_Cls(tcn_blocks=(1,1,2,3,3), tcn_kernel=(3,3,3), slow_seq_len=slow_seq_len, slow_feat_dim=512).cuda()
    # 🚨 체크포인트 로딩 버그 수정 (사용자 제보)
    ckpt = torch.load(weight_path, map_location='cuda')
    # 보통 모델 가중치는 'state_dict'나 'model' 이라는 이름의 키 안에 들어있음
    if 'state_dict' in ckpt:
        state_dict = ckpt['state_dict']
    elif 'model' in ckpt:
        state_dict = ckpt['model']
    else:
        state_dict = ckpt

    # 완벽한 호환을 위해 'module.' 접두사 제거 (DataParallel 환경 저장본 대응)
    cleaned_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith('module.'):
            k = k[len('module.'):]
        cleaned_state_dict[k] = v

    missing, unexpected = model.load_state_dict(cleaned_state_dict, strict=False)
    print(f"Loaded weights from: {weight_path}")
    if missing:
        print(f"Missing keys: {missing[:5]} ...")
    if unexpected:
        print(f"Unexpected keys: {unexpected[:5]} ...")

    if torch.cuda.device_count() > 1:
        print(f"🔥 {torch.cuda.device_count()}대의 GPU를 병렬로 사용합니다!")
        model = nn.DataParallel(model)
        
    model.cuda() # 모델을 GPU 메모리에 올림

    model.eval()
    inference_slowfast(model, is_real, label, rgb_path_list, depth_stereo_path_list, depth_gt_path_list, IMG_SIZE, seq_len, slow_seq_len, slow_downsample)

