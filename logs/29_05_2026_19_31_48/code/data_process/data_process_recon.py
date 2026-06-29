import os, sys
os.environ["OPENCV_LOG_LEVEL"] = "FATAL"
import cv2
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from .data_process_utils import *
import matplotlib.pyplot as plt
import time
import numpy as np
from torchvision.transforms.functional import normalize

IMNET_MEAN = [0.485, 0.456, 0.406]
IMNET_STD  = [0.229, 0.224, 0.225]

color_code = {'hand': [255, 0, 255], # Includes both hand & arm
              'obj': [0, 0, 255],
              'env_obj' : [0, 255, 0],
              'table': [0, 0, 0],
              'background':[255, 0, 0]}

class Depth_Recon(Dataset):
    def __init__(self, x_dic, img_size, lstm_len, data_aug, static=True, drop_ellipses=True, train_test='train', cam_type='sim', slow_len=128, slow_stride=8, use_ransac_depth=False, train_depth_folder=None, test_depth_folder=None):
        print("Dataset with RGB and Stereo Depth (with Slow branch support)")
        cv2.setNumThreads(0)
        self.x_path = list(x_dic.keys())
        self.x_labels = list(x_dic.values())
        self.x_dic = x_dic
        self.img_size = img_size # (H,W)
        self.lstm_len = lstm_len
        self.slow_len = slow_len
        self.slow_stride = slow_stride
        self.train_test = train_test
        self.data_aug = data_aug
        self.static = static
        self.drop_ellipses = drop_ellipses
        self.cam_type = cam_type
        self.false_prev_ratio = 0.08
        self.use_ransac_depth = use_ransac_depth
        self.train_depth_folder = train_depth_folder
        self.test_depth_folder = test_depth_folder
        
        config = {
            'img_width': 640,
            'img_height': 480,
        }
        
        if self.cam_type == 'cam0' :
            print("Utilizing CAM0 Parameters")
            config['fx'] = 605.8304443359375 
            config['fy'] = 605.884521484375 
            config['x_offset'] = 316.8913269042969
            config['y_offset'] = 236.4164276123047
        elif self.cam_type == 'cam1' :
            print("Utilizing CAM1 Parameters")
            config['fx'] = 614.8499755859375 
            config['fy'] = 614.924072265625 
            config['x_offset'] = 318.40301513671875
            config['y_offset'] = 241.8255615234375
        elif self.cam_type == 'cam2' :
            print("Utilizing CAM2 Parameters")
            config['fx'] = 614.4547729492188 
            config['fy'] = 614.424072265625 
            config['x_offset'] = 320.8232421875
            config['y_offset'] = 238.2693634033203
        elif self.cam_type == 'sim' :
            print("Utilizing Simulation Parameters")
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
                
        self.config = config

        print(self.config)
        
        unique_mothers = set()
        for p in self.x_path:
            mother, _ = find_str(p)
            unique_mothers.add(mother)
            
        used_depth_paths = set()
        for m in unique_mothers:
            used_depth_paths.add(self.get_depth_mother(m))
            
        if used_depth_paths:
            print(f"\n[{self.train_test.upper()} DATASET] Depth Paths Used:")
            for path in sorted(list(used_depth_paths)):
                print(f"  -> {path}")
            print("-" * 50 + "\n")
        
    def get_label(self, idx):
        # print("check")
        label_out = self.x_labels[idx]['cls_label']
        pairset = {'label': label_out}
        return pairset

    def process_depth(self, depth_img):
        # millimeters -> meters
        # Auto-detect scale: if max > 1500, assume 65535 (old scale), else 1000 (new scale)
        max_val = np.max(depth_img)
        # if max_val > 1500:
        #     divisor = 65535.
        # else:
        
        divisor = 1000.
            
        depth_img = (depth_img / divisor).astype(np.float32)

        # add random noise to depth
        if self.cam_type == 'sim' and self.data_aug:
            if self.drop_ellipses:
                depth_img = dropout_random_ellipses(depth_img, self.config)
        
            depth_img = add_noise_to_depth_z(depth_img, self.config) 

        # clip depth image such that maximum observable range is 1.0m
        depth_img = np.clip(depth_img, 0.0, 1.0)
        
        return depth_img

    def process_depth_static(self, depth_img, multiplicative_noise, gp_rescale_factor, gp_scale):
        # millimeters -> meters
        max_val = np.max(depth_img)
        # if max_val > 1500:
        #     divisor = 65535.
        # else:
        divisor = 1000.
            
        depth_img = (depth_img / divisor).astype(np.float32)
            
        # add random noise to depth
        if self.cam_type == 'sim' and self.data_aug:
            if self.drop_ellipses:
                depth_img = dropout_random_ellipses(depth_img, self.config)
            
            depth_img = add_noise_to_depth_static_z(depth_img, gp_rescale_factor, gp_scale) 
        
        # clip depth image such that maximum observable range is 1.0m
        depth_img = np.clip(depth_img, 0.0, 1.0)

        return depth_img
    
    def create_specific_color_mask(self, image, color_code_name):
        color = np.array(color_code[color_code_name])
        mask_val = np.all((image == color), axis=-1)
        raw_mask_val = mask_val.astype(np.float32)
        return raw_mask_val
    
    def __len__(self):
        return (len(self.x_path) - max(self.lstm_len, self.slow_len) - 1)

    def get_depth_mother(self, mother):
        is_exception = "intention_data_noisy_trials" in mother

        # 🚨 사용자 요청 중앙화: --train_depth_folder 또는 --test_depth_folder가 지정되어 있으면 우선적으로 사용
        if "images" in mother:
            if self.train_test == 'train' and self.train_depth_folder:
                return mother.replace("images", self.train_depth_folder)
            elif self.train_test == 'test' and self.test_depth_folder:
                return mother.replace("images", self.test_depth_folder)
            
            # 기존 로직 (Fallback)
            if self.use_ransac_depth or not is_exception:
                stereo_depth_mother = mother.replace("images", "depth_stereo_recon_ransac")
                if not os.path.exists(stereo_depth_mother):
                    stereo_depth_mother = mother.replace("images", "depth_recon_ransac")
            else:
                stereo_depth_mother = mother.replace("images", "depth_png_ransac")
            return stereo_depth_mother

        elif "t_cam2_rgb" in mother:
            if self.train_test == 'train' and self.train_depth_folder:
                return mother.replace("t_cam2_rgb", self.train_depth_folder)
            elif self.train_test == 'test' and self.test_depth_folder:
                return mother.replace("t_cam2_rgb", self.test_depth_folder)

            # 기존 로직 (Fallback)
            if self.use_ransac_depth or not is_exception:
                stereo_depth_mother = mother.replace("t_cam2_rgb", "depth_stereo_recon_ransac")
                if not os.path.exists(stereo_depth_mother):
                    stereo_depth_mother = mother.replace("t_cam2_rgb", "depth_recon_ransac")
            else:
                stereo_depth_mother = mother.replace("t_cam2_rgb", "t_cam2_depth")
            return stereo_depth_mother

        return mother

    def __getitem__(self, idx):
        img_path = self.x_path[idx]
        out_rgb = []
        out_depth = []
        out_depth_slow = []
        out_depth_gt = []
        out_id = []

        if self.cam_type == 'sim' and self.static :
            multiplicative_noise = np.random.gamma(self.config['gamma_shape'], self.config['gamma_scale'])
            gp_rescale_factor = np.random.randint(self.config['gp_rescale_factor_range'][0],
                                                self.config['gp_rescale_factor_range'][1])
            gp_scale = np.random.uniform(self.config['gaussian_scale_range'][0],
                                        self.config['gaussian_scale_range'][1])
        else :
            multiplicative_noise = None
            gp_rescale_factor = None
            gp_scale = None
                 
        max_req_len = max(self.lstm_len, self.slow_len)
        for i in range(0, max_req_len):
            mother, child = find_str(img_path)
            rgb_path = "/".join([mother, str(int(child) + i) + '.png'])
            rgb_path = rgb_path.replace("\\\\", "/")
            rgb_img = cv2.imread(rgb_path)
            rgb_img = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2RGB)

            # Grabbing Depth Data
            if "images" in mother or "t_cam2_rgb" in mother:
                stereo_depth_mother = self.get_depth_mother(mother)
                
                if "images" in mother:
                    gt_depth_mother = mother.replace("images", "depth_png")
                    id_mother = mother.replace("images", "id")
                else: # t_cam2_rgb
                    gt_depth_mother = mother.replace("t_cam2_rgb", "t_cam2_depth")
                    id_mother = mother.replace("t_cam2_rgb", "id_sam2")
            else:
                stereo_depth_mother = mother
                gt_depth_mother = mother
                id_mother = mother

            stereo_depth_path = "/".join([stereo_depth_mother, str(int(child) + i) + '.png']) #always check + i
            depth_img = cv2.imread(stereo_depth_path, cv2.IMREAD_ANYDEPTH)
            if depth_img is None:
                depth_img = np.zeros((self.img_size[1], self.img_size[0]), dtype=np.uint16)
            elif depth_img.ndim == 3:
                depth_img = depth_img[:, :, 0]
            
            gt_depth_path = "/".join([gt_depth_mother, str(int(child) + i) + '.png']) 
            depth_gt_img = cv2.imread(gt_depth_path, cv2.IMREAD_ANYDEPTH)
            if depth_gt_img is None:
                depth_gt_img = np.zeros((self.img_size[1], self.img_size[0]), dtype=np.uint16)
            elif depth_gt_img.ndim == 3:
                depth_gt_img = depth_gt_img[:, :, 0]
            
            if self.cam_type == 'sim' :
                id_path = "/".join([id_mother, str(int(child) + i) + '.png']) 
                id_img = cv2.imread(id_path)
            else : 
                id_img = np.zeros((self.img_size[0], self.img_size[1], 3), dtype=np.uint8)

            if self.static :
                depth_img = self.process_depth_static(depth_img, multiplicative_noise, gp_rescale_factor, gp_scale)    
            else :
                depth_img = self.process_depth(depth_img)
            
            depth_gt_img = (depth_gt_img / 1000.).astype(np.float32)
            depth_gt_img = np.clip(depth_gt_img, 0.0, 1.0)

            if rgb_img.shape[0:2] != (self.img_size[0], self.img_size[1]) :
                rgb_img = cv2.resize(rgb_img, (self.img_size[1], self.img_size[0]), interpolation=cv2.INTER_NEAREST)
            if depth_img.shape != (self.img_size[0], self.img_size[1]) :
                depth_img = cv2.resize(depth_img, (self.img_size[1], self.img_size[0]), interpolation=cv2.INTER_NEAREST)
            if depth_gt_img.shape != (self.img_size[0], self.img_size[1]) :
                depth_gt_img = cv2.resize(depth_gt_img, (self.img_size[1], self.img_size[0]), interpolation=cv2.INTER_NEAREST)
            if id_img.shape[0:2] != (self.img_size[0], self.img_size[1]) :
                id_img = cv2.resize(id_img, (self.img_size[1], self.img_size[0]), interpolation=cv2.INTER_NEAREST)

            rgb_tensor = transforms.ToTensor()(rgb_img)
            
            depth_tensor = array_to_tensor(depth_img)
            depth_tensor = torch.unsqueeze(depth_tensor, 0) # Shape: [1 x H x W]  

            depth_gt_tensor = array_to_tensor(depth_gt_img)
            depth_gt_tensor = torch.unsqueeze(depth_gt_tensor, 0) # Shape: [1 x H x W]
            
            if self.cam_type == 'sim' :
                hand_mask = self.create_specific_color_mask(id_img, 'hand')
                obj_mask = self.create_specific_color_mask(id_img, 'obj')
                mask_in = np.zeros((self.img_size[0], self.img_size[1]), dtype=np.float32)
                mask_in = hand_mask * 1.0 + obj_mask * 1.0
                mask_in = mask_in[..., np.newaxis]
                mask_in = mask_in.astype(np.float32)
                mask_in = transforms.ToTensor()(mask_in)
            else :
                mask_in = id_img.astype(np.float32)
                mask_in = transforms.ToTensor()(mask_in)

            # Fast branch (last lstm_len frames)
            if i >= max_req_len - self.lstm_len:
                out_rgb.append(rgb_tensor)
                out_depth.append(depth_tensor)
                out_depth_gt.append(depth_gt_tensor)
                out_id.append(mask_in)
                
            # Slow branch (sample uniformly from last slow_len frames)
            if i >= max_req_len - self.slow_len:
                offset_in_slow = i - (max_req_len - self.slow_len)
                if offset_in_slow % self.slow_stride == 0:
                    out_depth_slow.append(depth_tensor)

        # Model Input
        out_rgb = torch.stack(out_rgb)    
        out_depth = torch.stack(out_depth)
        out_depth_gt = torch.stack(out_depth_gt)
        out_id = torch.stack(out_id)
        if len(out_depth_slow) > 0:
            out_depth_slow = torch.stack(out_depth_slow)
        else:
            out_depth_slow = out_depth # fallback if somehow empty
        
        if self.lstm_len == 1:
            out_rgb = out_rgb.squeeze(0)
            out_depth = out_depth.squeeze(0)
            out_depth_gt = out_depth_gt.squeeze(0)
            out_id = out_id.squeeze(0)
        
        label_out = self.x_labels[idx]['cls_label']
        table_off_out = self.x_labels[idx].get('on_off_label', -1)

        if self.train_test == 'train':
            if idx == 0 :
                prev_label_out = self.x_labels[idx]['cls_label']
            else :
                prev_label_out = self.x_labels[idx - 1]['cls_label']
                
            p = np.random.rand() # 0 ~ 1
            if p < self.false_prev_ratio and idx != 0 :
                if label_out == 0 : # Select between 1 or 2
                    prev_label_out = np.random.randint(1, 3)
                elif label_out == 1: # Select between 0 or 2
                    prev_label_out = np.random.randint(0, 3-1) *2
                elif label_out == 2: # Select between 0 or 1 
                    prev_label_out = np.random.randint(0, 3-1)
        else:
            if idx == 0:
                prev_label_out = self.x_labels[idx]['cls_label']
            else:
                prev_label_out = self.x_labels[idx - 1]['cls_label']

        pairset = {'rgb_input' : out_rgb, 'depth_input': out_depth, 'depth_gt' : out_depth_gt, 'id' : out_id, 'depth_slow': out_depth_slow, 'label': label_out, 'prev_label': prev_label_out, 'table_off' : table_off_out, 'idx': idx, 'cur_file': rgb_path}
        return pairset

class Depth_Recon_Hard(Dataset):
    def __init__(self, x_dic, img_size, lstm_len, data_aug, static=True, drop_ellipses=True, train_test='train', cam_type='sim', slow_len=128, slow_stride=8, train_depth_folder=None, test_depth_folder=None, train_slow_depth_folder=None, test_slow_depth_folder=None):
        print("Dataset with RGB and Stereo Depth (with Slow branch support)")
        cv2.setNumThreads(0)
        self.x_path = list(x_dic.keys())
        self.x_labels = list(x_dic.values())
        self.x_dic = x_dic
        self.img_size = img_size # (H,W)
        self.lstm_len = lstm_len
        self.slow_len = slow_len if slow_len is not None else 0
        self.slow_stride = slow_stride if slow_stride is not None else 1
        self.train_test = train_test
        self.data_aug = data_aug
        self.static = static
        self.drop_ellipses = drop_ellipses
        self.cam_type = cam_type
        self.false_prev_ratio = 0.08
        self.train_depth_folder = train_depth_folder
        self.test_depth_folder = test_depth_folder
        self.train_slow_depth_folder = train_slow_depth_folder
        self.test_slow_depth_folder = test_slow_depth_folder


        config = {
            'img_width': 640,
            'img_height': 480,
        }
        
        if self.cam_type == 'cam0' :
            print("Utilizing CAM0 Parameters")
            config['fx'] = 605.8304443359375 
            config['fy'] = 605.884521484375 
            config['x_offset'] = 316.8913269042969
            config['y_offset'] = 236.4164276123047
        elif self.cam_type == 'cam1' :
            print("Utilizing CAM1 Parameters")
            config['fx'] = 614.8499755859375 
            config['fy'] = 614.924072265625 
            config['x_offset'] = 318.40301513671875
            config['y_offset'] = 241.8255615234375
        elif self.cam_type == 'cam2' :
            print("Utilizing CAM2 Parameters")
            config['fx'] = 614.4547729492188 
            config['fy'] = 614.424072265625 
            config['x_offset'] = 320.8232421875
            config['y_offset'] = 238.2693634033203
        elif self.cam_type == 'sim' :
            print("Utilizing Simulation Parameters")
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
                
        self.config = config
        
        unique_mothers = set()
        for p in self.x_path:
            mother, _ = find_str(p)
            unique_mothers.add(mother)
            
        used_depth_paths = set()
        for m in unique_mothers:
            used_depth_paths.add(self.get_depth_mother(m))
            
        if used_depth_paths:
            print(f"\n[{self.train_test.upper()} DATASET] Depth Paths Used:")
            for path in sorted(list(used_depth_paths)):
                print(f"  -> {path}")
            print("-" * 50 + "\n")
        
    def get_label(self, idx):
        # print("check")
        label_out = self.x_labels[idx]['cls_label']
        pairset = {'label': label_out}
        return pairset
    
    def widen_zero_regions_top_and_bottom(self, depth, direction='right', r=3):
        depth_aug = depth.copy()
        invalid = (depth == 0).astype(np.uint8)
        H, W = invalid.shape
        r = np.random.randint(3, 6)

        seeds = np.zeros_like(invalid)
        seeds[:H//2, :] = invalid[:H//2, :]
        seeds[int(H*0.75):, :] = invalid[int(H*0.75):, :]

        kernel = np.zeros((2*r+1, 2*r+1), np.uint8)

        if direction == 'down':
            kernel[r:, r-1:r+2] = 1
        elif direction == 'up':
            kernel[:r+1, r-1:r+2] = 1
        elif direction == 'left':
            kernel[r-1:r+2, :r+1] = 1
        elif direction == 'right':
            kernel[r-1:r+2, r:] = 1
        else:
            raise ValueError("direction must be 'up', 'down', 'left', or 'right'")

        dilated = cv2.dilate(seeds, kernel)
        final_invalid = ((invalid == 1) | (dilated == 1)).astype(np.uint8)
        depth_aug[final_invalid == 1] = 0
        return depth_aug

    def process_depth(self, depth_img):
        max_val = np.max(depth_img)
        # if max_val > 1500:
        #     divisor = 65535.
        # else:
        divisor = 1000.

        depth_img = (depth_img / divisor).astype(np.float32)
        if self.cam_type == 'sim' and self.data_aug:
            if self.drop_ellipses:
                depth_img = dropout_random_ellipses(depth_img, self.config)
            depth_img = add_noise_to_depth_z(depth_img, self.config) 
        depth_img = np.clip(depth_img, 0.0, 1.0)
        return depth_img

    def process_depth_static(self, depth_img, multiplicative_noise, gp_rescale_factor, gp_scale):
        max_val = np.max(depth_img)
        # if max_val > 1500:
        #     divisor = 65535.
        # else:
        divisor = 1000.
        
        depth_img = (depth_img / divisor).astype(np.float32)
        if self.cam_type == 'sim' and self.data_aug:
            if self.drop_ellipses:
                depth_img = dropout_random_ellipses(depth_img, self.config)
            depth_img = add_noise_to_depth_static_z(depth_img, gp_rescale_factor, gp_scale) 
        depth_img = np.clip(depth_img, 0.0, 1.0)
        return depth_img
    
    def create_specific_color_mask(self, image, color_code_name):
        color = np.array(color_code[color_code_name])
        mask_val = np.all((image == color), axis=-1)
        raw_mask_val = mask_val.astype(np.float32)
        return raw_mask_val
    
    def __len__(self):
        return (len(self.x_path) - self.lstm_len - 1) #// 10
        # max_req = max(self.lstm_len, self.slow_len * self.slow_stride) if self.slow_len > 0 else self.lstm_len
        # return (len(self.x_path) - max_req - 1)

    def get_depth_mother(self, mother):
        is_exception = "intention_data_noisy_trials" in mother

        depth_mother = mother
        if self.train_test == 'train' and self.train_depth_folder:
            depth_mother = mother.replace("images", self.train_depth_folder)
        elif self.train_test == 'test' and self.test_depth_folder:
            if is_exception:
                depth_mother = mother.replace("images", self.train_depth_folder)
            else:
                depth_mother = mother.replace("images", self.test_depth_folder)

        return depth_mother

    def get_slow_depth_mother(self, mother):
        is_exception = "intention_data_noisy_trials" in mother

        # Fallback to normal depth folder if slow depth folder is not provided
        train_slow = getattr(self, 'train_slow_depth_folder', None)
        test_slow = getattr(self, 'test_slow_depth_folder', None)

        train_folder = train_slow if train_slow else self.train_depth_folder
        test_folder = test_slow if test_slow else self.test_depth_folder

        depth_mother = mother
        if self.train_test == 'train' and train_folder:
            depth_mother = mother.replace("images", train_folder)
        elif self.train_test == 'test' and test_folder:
            if is_exception:
                depth_mother = mother.replace("images", train_folder)
            else:
                depth_mother = mother.replace("images", test_folder)

        return depth_mother

    def __getitem__(self, idx):
        img_path = self.x_path[idx]
        out_rgb = []
        out_depth = []
        out_depth_slow = []
        out_depth_gt = []
        out_id = []

        if self.cam_type == 'sim' and self.static :
            multiplicative_noise = np.random.gamma(self.config['gamma_shape'], self.config['gamma_scale'])
            gp_rescale_factor = np.random.randint(self.config['gp_rescale_factor_range'][0],
                                                self.config['gp_rescale_factor_range'][1])
            gp_scale = np.random.uniform(self.config['gaussian_scale_range'][0],
                                        self.config['gaussian_scale_range'][1])
        else :
            multiplicative_noise = None
            gp_rescale_factor = None
            gp_scale = None
                 
        max_req_len = self.lstm_len
        if self.slow_len > 0:
            max_req_len = max(self.lstm_len, self.slow_len * self.slow_stride)

        mother, child = find_str(img_path)
        end_frame_num = int(child) + max_req_len - 1
        fast_start = end_frame_num - self.lstm_len + 1

        for i in range(0, self.lstm_len):
            target_child = str(fast_start + i)
            
            rgb_path = "/".join([mother, target_child + '.png'])
            rgb_path = rgb_path.replace("\\", "/")
            rgb_img = cv2.imread(rgb_path)
            if rgb_img is None:
                rgb_img = np.zeros((self.img_size[1], self.img_size[0], 3), dtype=np.uint8)
            else:
                rgb_img = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2RGB)

            if "images" in mother:
                stereo_depth_mother = self.get_depth_mother(mother)
                gt_depth_mother = mother.replace("images", "depth_png")
                id_mother = mother.replace("images", "id_sam2")
            elif "t_cam2_rgb" in mother:
                stereo_depth_mother = self.get_depth_mother(mother)
                gt_depth_mother = mother.replace("t_cam2_rgb", "t_cam2_depth")
                id_mother = mother.replace("t_cam2_rgb", "id_sam2")
            else:
                stereo_depth_mother = mother
                gt_depth_mother = mother
                id_mother = mother

            stereo_depth_path = "/".join([stereo_depth_mother, target_child + '.png']) 
            depth_img = cv2.imread(stereo_depth_path, cv2.IMREAD_ANYDEPTH)
            if depth_img is None:
                print(f"[WARNING] depth missing: {stereo_depth_path}")
                depth_img = np.zeros((self.img_size[1], self.img_size[0]), dtype=np.uint16)
            elif depth_img.ndim == 3:
                print(f"[WARNING] depth_img.ndim: {depth_img.ndim}")
                # Video/RGB saved RANSAC depths might load as 3-channel
                depth_img = depth_img[:, :, 0]
            
            gt_depth_path = "/".join([gt_depth_mother, target_child + '.png']) 
            depth_gt_img = cv2.imread(gt_depth_path, cv2.IMREAD_ANYDEPTH)
            if depth_gt_img is None:
                depth_gt_img = np.zeros((self.img_size[1], self.img_size[0]), dtype=np.uint16)
            elif depth_gt_img.ndim == 3:
                depth_gt_img = depth_gt_img[:, :, 0]
            
            if self.cam_type == 'sim' :
                id_path = "/".join([id_mother, target_child + '.png']) 
                id_img = cv2.imread(id_path)
                if id_img is None:
                    id_img = np.zeros((self.img_size[1], self.img_size[0], 3), dtype=np.uint8)
            else : 
                id_img = np.zeros((self.img_size[0], self.img_size[1]), dtype=np.uint8)

            if self.static :
                depth_img = self.process_depth_static(depth_img, multiplicative_noise, gp_rescale_factor, gp_scale)    
            else :
                depth_img = self.process_depth(depth_img)

            depth_gt_img = (depth_gt_img / 1000.).astype(np.float32)
            depth_gt_img = np.clip(depth_gt_img, 0.0, 1.0)

            if depth_img.shape != (self.img_size[0], self.img_size[1]) :
                depth_img = cv2.resize(depth_img, (self.img_size[1], self.img_size[0]), interpolation=cv2.INTER_NEAREST)
            if depth_gt_img.shape != (self.img_size[0], self.img_size[1]) :
                depth_gt_img = cv2.resize(depth_gt_img, (self.img_size[1], self.img_size[0]), interpolation=cv2.INTER_NEAREST)
            if id_img.shape[0:2] != (self.img_size[0], self.img_size[1]) :
                id_img = cv2.resize(id_img, (self.img_size[1], self.img_size[0]), interpolation=cv2.INTER_NEAREST)
            
            # if np.random.rand() < 0.7:
            #     if self.cam_type == 'sim':
            #         depth_img = self.widen_zero_regions_top_and_bottom(depth_img, direction='right', r=3)

            if rgb_img.shape[0:2] != (self.img_size[0], self.img_size[1]) :
                rgb_img = cv2.resize(rgb_img, (self.img_size[1], self.img_size[0]), interpolation=cv2.INTER_NEAREST)
            rgb_tensor = transforms.ToTensor()(rgb_img)
            depth_tensor = array_to_tensor(depth_img)
            depth_tensor = torch.unsqueeze(depth_tensor, 0)

            depth_gt_tensor = array_to_tensor(depth_gt_img)
            depth_gt_tensor = torch.unsqueeze(depth_gt_tensor, 0)
            
            if self.cam_type == 'sim' :
                hand_mask = self.create_specific_color_mask(id_img, 'hand')
                obj_mask = self.create_specific_color_mask(id_img, 'obj')
                mask_in = np.zeros((self.img_size[0], self.img_size[1]), dtype=np.float32)
                mask_in = hand_mask * 1.0 + obj_mask * 1.0
                mask_in = mask_in[..., np.newaxis]
                mask_in = mask_in.astype(np.float32)
                mask_in = transforms.ToTensor()(mask_in)
            else :
                mask_in = id_img.astype(np.float32)
                mask_in = transforms.ToTensor()(mask_in)

            out_rgb.append(rgb_tensor)
            out_depth.append(depth_tensor)
            out_depth_gt.append(depth_gt_tensor)
            out_id.append(mask_in)

        out_rgb = torch.stack(out_rgb)    
        out_depth = torch.stack(out_depth)
        out_depth_gt = torch.stack(out_depth_gt)
        out_id = torch.stack(out_id)
        
        if self.lstm_len == 1:
            out_rgb = out_rgb.squeeze(0)
            out_depth = out_depth.squeeze(0)
            out_depth_gt = out_depth_gt.squeeze(0)
            out_id = out_id.squeeze(0)

        # ---- Slow path: T_slow depth frames sparsely sampled over a longer window ----
        if self.slow_len > 0:
            mother, child = find_str(img_path)
            if "images" in mother or "t_cam2_rgb" in mother:
                mother_depth_slow = self.get_slow_depth_mother(mother)
            else:
                mother_depth_slow = mother

            last_fast_frame_num = fast_start + self.lstm_len - 1
            out_depth_slow = []
            for k in range(self.slow_len):
                slow_frame_num = last_fast_frame_num - (self.slow_len - 1 - k) * self.slow_stride
                slow_file = "/".join([mother_depth_slow, str(slow_frame_num) + '.png'])
                slow_depth_raw = cv2.imread(slow_file, cv2.IMREAD_ANYDEPTH)

                if slow_depth_raw is None:
                    slow_depth_img = np.zeros((self.img_size[0], self.img_size[1]), dtype=np.uint16)
                else:
                    if self.static:
                        slow_depth_img = self.process_depth_static(slow_depth_raw, multiplicative_noise, gp_rescale_factor, gp_scale)
                    else:
                        slow_depth_img = self.process_depth(slow_depth_raw)
                    
                    if slow_depth_img.shape != (self.img_size[0], self.img_size[1]):
                        slow_depth_img = cv2.resize(slow_depth_img, (self.img_size[1], self.img_size[0]), interpolation=cv2.INTER_NEAREST)

                slow_depth_tensor = array_to_tensor(slow_depth_img)
                slow_depth_tensor = torch.unsqueeze(slow_depth_tensor, 0)
                out_depth_slow.append(slow_depth_tensor)

            out_depth_slow = torch.stack(out_depth_slow)
        else:
            out_depth_slow = out_depth

        label_out = self.x_labels[idx]['cls_label']
        table_off_out = self.x_labels[idx].get('on_off_label', -1)

        # [DEBUG] 사용자 요청: Fast, Slow에 들어가는 정확한 프레임 인덱스와 라벨 확인
        # debug_fast_frames = [str(fast_start + i) for i in range(self.lstm_len)]
        # debug_slow_frames = []
        # if self.slow_len > 0:
        #     debug_slow_frames = [str(end_frame_num - (self.slow_len - 1 - k) * self.slow_stride) for k in range(self.slow_len)]
        # print(f"\n[DEBUG Dataloader Index {idx}]")
        # print(f"  └─ Fast ({len(debug_fast_frames)}장): {debug_fast_frames}")
        # print(f"  └─ Slow ({len(debug_slow_frames)}장): {debug_slow_frames}")
        # print(f"  └─ Label (정답값): {label_out} (마지막 프레임 {debug_fast_frames[-1]}의 라벨)")

        if self.train_test == 'train':
            if idx == 0 :
                prev_label_out = self.x_labels[idx]['cls_label']
            else :
                prev_label_out = self.x_labels[idx - 1]['cls_label']
                
            p = np.random.rand() # 0 ~ 1
            if p < self.false_prev_ratio and idx != 0 :
                if label_out == 0 :
                    prev_label_out = np.random.randint(1, 3)
                elif label_out == 1:
                    prev_label_out = np.random.randint(0, 3-1) *2
                elif label_out == 2:
                    prev_label_out = np.random.randint(0, 3-1)
        else:
            if idx == 0 :
                prev_label_out = self.x_labels[idx]['cls_label']
            else :
                prev_label_out = self.x_labels[idx - 1]['cls_label']

        pairset = {'rgb_input' : out_rgb, 'depth_input': out_depth, 'depth_gt' : out_depth_gt, 'id' : out_id, 'depth_slow': out_depth_slow, 'label': label_out, 'prev_label': prev_label_out, 'table_off' : table_off_out, 'idx': idx, 'cur_file': rgb_path}
        return pairset

class Depth_Recon_SwinDRNet_Style(Dataset):
    def __init__(self, x_dic, img_size, lstm_len, data_aug, static=True, drop_ellipses=True, train_test='train', cam_type='sim'):
        print("Dataset with RGB and Stereo Depth")
        cv2.setNumThreads(0)
        self.x_path = list(x_dic.keys())
        self.x_labels = list(x_dic.values())
        self.x_dic = x_dic
        self.img_size = img_size # (H,W)
        self.lstm_len = lstm_len
        self.train_test = train_test
        self.data_aug = data_aug
        self.static = static
        self.drop_ellipses = drop_ellipses
        self.cam_type = cam_type
        
        config = {
            'img_width': 640,
            'img_height': 480,
        }
        
        if self.cam_type == 'cam0' :
            print("Utilizing CAM0 Parameters")
            config['fx'] = 605.8304443359375 
            config['fy'] = 605.884521484375 
            config['x_offset'] = 316.8913269042969
            config['y_offset'] = 236.4164276123047
        elif self.cam_type == 'cam1' :
            print("Utilizing CAM1 Parameters")
            config['fx'] = 614.8499755859375 
            config['fy'] = 614.924072265625 
            config['x_offset'] = 318.40301513671875
            config['y_offset'] = 241.8255615234375
        elif self.cam_type == 'cam2' :
            print("Utilizing CAM2 Parameters")
            config['fx'] = 614.4547729492188 
            config['fy'] = 614.424072265625 
            config['x_offset'] = 320.8232421875
            config['y_offset'] = 238.2693634033203
        elif self.cam_type == 'sim' :
            print("Utilizing Simulation Parameters")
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
                
        self.config = config

        print(self.config)
        
    def get_label(self, idx):
        # print("check")
        label_out = self.x_labels[idx]['cls_label']
        pairset = {'label': label_out}
        return pairset

    def process_depth(self, depth_img):
        # millimeters -> meters
        depth_img = (depth_img / 1000.).astype(np.float32)

        # add random noise to depth
        if self.cam_type == 'sim' and self.data_aug:
            # depth_img = add_noise_to_depth(depth_img, self.config)
            # if self.drop_ellipses:
            #     depth_img = dropout_random_ellipses(depth_img, self.config)
        
            depth_img = add_noise_to_depth_z(depth_img, self.config) 

        # clip depth image such that maximum observable range is 1.0m
        depth_img = np.clip(depth_img, 0.0, 1.0)
        
        return depth_img

    def process_depth_static(self, depth_img, multiplicative_noise, gp_rescale_factor, gp_scale):
        # millimeters -> meters
        depth_img = (depth_img / 1000.).astype(np.float32)
            
        # add random noise to depth
        if self.cam_type == 'sim' and self.data_aug:
            # depth_img = add_noise_to_depth_static(depth_img, multiplicative_noise)
            # if self.drop_ellipses:
            #     depth_img = dropout_random_ellipses(depth_img, self.config)
            
            depth_img = add_noise_to_depth_static_z(depth_img, gp_rescale_factor, gp_scale) 
        
        # clip depth image such that maximum observable range is 1.0m
        depth_img = np.clip(depth_img, 0.0, 1.0)

        return depth_img
    
    def create_specific_color_mask(self, image, color_code_name):
        color = np.array(color_code[color_code_name])
        mask_val = np.all((image == color), axis=-1)
        raw_mask_val = mask_val.astype(np.float32)
        return raw_mask_val
    
    def __len__(self):
        return len(self.x_path) - self.lstm_len - 1

    def __getitem__(self, idx):
        img_path = self.x_path[idx]
        out_rgb = []
        out_depth = []
        out_depth_gt = []
        out_id = []

        if self.cam_type == 'sim' and self.static :
            multiplicative_noise = np.random.gamma(self.config['gamma_shape'], self.config['gamma_scale'])
            gp_rescale_factor = np.random.randint(self.config['gp_rescale_factor_range'][0],
                                                self.config['gp_rescale_factor_range'][1])
            gp_scale = np.random.uniform(self.config['gaussian_scale_range'][0],
                                        self.config['gaussian_scale_range'][1])
        else :
            multiplicative_noise = None
            gp_rescale_factor = None
            gp_scale = None
                 
        for i in range(0, self.lstm_len):
            mother, child = find_str(img_path)
            target_idx = int(child) + i - (max_req_len - 1)
            target_idx = max(target_idx, 0)
            target_child = str(target_idx)
            rgb_path = "/".join([mother, target_child + '.png'])
            rgb_path = rgb_path.replace("\\", "/")
            rgb_img = cv2.imread(rgb_path)
            if rgb_img is None:
                rgb_img = np.zeros((self.img_size[1], self.img_size[0], 3), dtype=np.uint8)
            else:
                rgb_img = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2RGB)

            # Grabbing Depth Data
            if self.cam_type == 'sim' :
                stereo_depth_mother = mother.replace("images", "depth_png")
                gt_depth_mother = mother.replace("images", "depth_png")
                id_mother = mother.replace("images", "id_sam2")
            else : 
                print("This Dataset only supports sim depth data.")
                assert False

            stereo_depth_path = "/".join([stereo_depth_mother, target_child + '.png']) #always check target_child
            depth_img = cv2.imread(stereo_depth_path, cv2.IMREAD_ANYDEPTH)
            if depth_img is None:
                depth_img = np.zeros((self.img_size[1], self.img_size[0]), dtype=np.uint16)
            
            gt_depth_path = "/".join([gt_depth_mother, target_child + '.png']) 
            depth_gt_img = cv2.imread(gt_depth_path, cv2.IMREAD_ANYDEPTH)
            if depth_gt_img is None:
                depth_gt_img = np.zeros((self.img_size[1], self.img_size[0]), dtype=np.uint16)
            
            id_path = "/".join([id_mother, target_child + '.png']) 
            id_img = cv2.imread(id_path)
            if id_img is None:
                id_img = np.zeros((self.img_size[1], self.img_size[0], 3), dtype=np.uint8)

            if self.static :
                depth_img = self.process_depth_static(depth_img, multiplicative_noise, gp_rescale_factor, gp_scale)    
            else :
                depth_img = self.process_depth(depth_img)
            
            depth_gt_img = (depth_gt_img / 1000.).astype(np.float32)
            depth_gt_img = np.clip(depth_gt_img, 0.0, 1.0)

            if rgb_img.shape != (self.img_size[0], self.img_size[1], 3) :
                print('MUST UNComment the codes above to use!')
                assert False
                # if self.train_test == 'train' : 
                #     det_tf = augs_train.to_deterministic()
                # else : 
                #     det_tf = augs_test.to_deterministic()
                # rgb_img = det_tf.augment_image(rgb_img)

            if depth_img.shape != (self.img_size[0], self.img_size[1]) :
                depth_img = cv2.resize(depth_img, (self.img_size[1], self.img_size[0]), interpolation=cv2.INTER_NEAREST)
            if depth_gt_img.shape != (self.img_size[0], self.img_size[1]) :
                depth_gt_img = cv2.resize(depth_gt_img, (self.img_size[1], self.img_size[0]), interpolation=cv2.INTER_NEAREST)
            if id_img.shape != (self.img_size[0], self.img_size[1], 3) :
                id_img = cv2.resize(id_img, (self.img_size[1], self.img_size[0]), interpolation=cv2.INTER_NEAREST)

            rgb_tensor = transforms.ToTensor()(rgb_img)
            out_rgb.append(rgb_tensor)

            depth_tensor = array_to_tensor(depth_img)
            depth_tensor = torch.unsqueeze(depth_tensor, 0) # Shape: [1 x H x W]  
            out_depth.append(depth_tensor)

            depth_gt_tensor = array_to_tensor(depth_gt_img)
            depth_gt_tensor = torch.unsqueeze(depth_gt_tensor, 0) # Shape: [1 x H x W]
            out_depth_gt.append(depth_gt_tensor)    
            
            hand_mask = self.create_specific_color_mask(id_img, 'hand')
            obj_mask = self.create_specific_color_mask(id_img, 'obj')
            mask_in = np.zeros((self.img_size[0], self.img_size[1]), dtype=np.float32)
            mask_in = hand_mask * 1.0 + obj_mask * 1.0
            mask_in = mask_in[..., np.newaxis]
            mask_in = mask_in.astype(np.float32)
            mask_in = transforms.ToTensor()(mask_in)
            out_id.append(mask_in)

        # Model Input
        out_rgb = torch.stack(out_rgb)    
        out_depth = torch.stack(out_depth)
        out_depth_gt = torch.stack(out_depth_gt)
        out_id = torch.stack(out_id)
        
        if self.lstm_len == 1:
            out_rgb = out_rgb.squeeze(0)
            out_depth = out_depth.squeeze(0)
            out_depth_gt = out_depth_gt.squeeze(0)
            out_id = out_id.squeeze(0)
        
        label_out = self.x_labels[idx]['cls_label']
        
        pairset = {'rgb_input' : out_rgb, 'depth_input': out_depth, 'depth_gt' : out_depth_gt, 'id' : out_id, 'label': label_out, 'idx': idx, 'cur_file': rgb_path}
        return pairset
