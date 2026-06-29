import os, sys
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

class RGB_Depth(Dataset):
    def __init__(self, x_dic, img_size, lstm_len, data_aug, static=True, drop_ellipses=True, train_test='train', cam_type='sim'):
        print("Dataset with RGB and Depth")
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
            # config['gaussian_scale_range'] = [0., 0.006]
            # config['gp_rescale_factor_range'] = [12, 20]  # [low, high (exclusive)]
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
            if self.drop_ellipses:
                depth_img = dropout_random_ellipses(depth_img, self.config)
        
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
            if self.drop_ellipses:
                depth_img = dropout_random_ellipses(depth_img, self.config)
            
            depth_img = add_noise_to_depth_static_z(depth_img, gp_rescale_factor, gp_scale) 
        
        # clip depth image such that maximum observable range is 1.0m
        depth_img = np.clip(depth_img, 0.0, 1.0)

        return depth_img
    
    def __len__(self):
        return len(self.x_path) - self.lstm_len - 1

    def __getitem__(self, idx):
        img_path = self.x_path[idx]
        out_rgb = []
        out_depth = []
        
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
            cur_file = "/".join([mother, str(int(child) + i) + '.png'])
            cur_file = cur_file.replace("\\", "/")
            cur_img = cv2.imread(cur_file)
            
            # Grabbing Depth Data
            mother_depth = mother.replace("images", "depth_png")
            cur_file_depth = "/".join([mother_depth, str(int(child) + i) + '.png']) #always check + i
            cur_depth = cv2.imread(cur_file_depth, cv2.IMREAD_ANYDEPTH)
            
            if self.static :
                depth_img = self.process_depth_static(cur_depth, multiplicative_noise, gp_rescale_factor, gp_scale)
            else :
                depth_img = self.process_depth(cur_depth)

            if cur_img.shape != (self.img_size[0], self.img_size[1], 3) :
                cur_img = cv2.resize(cur_img, (self.img_size[1], self.img_size[0]), interpolation=cv2.INTER_NEAREST)
            if depth_img.shape != (self.img_size[0], self.img_size[1]) :
                depth_img = cv2.resize(depth_img, (self.img_size[1], self.img_size[0]), interpolation=cv2.INTER_NEAREST)

            cur_img = cv2.cvtColor(cur_img, cv2.COLOR_BGR2RGB)
            cur_img = transforms.ToTensor()(cur_img)
            # rgb_img = normalize(cur_img, IMNET_MEAN, IMNET_STD)
            rgb_img = cur_img
            out_rgb.append(rgb_img)

            depth_img = array_to_tensor(depth_img)
            depth_img = torch.unsqueeze(depth_img, 0) # Shape: [1 x H x W]  
            out_depth.append(depth_img)

        # Model Input
        out_rgb = torch.stack(out_rgb)    
        out_depth = torch.stack(out_depth)
        
        label_out = self.x_labels[idx]['cls_label']
        
        pairset = {'rgb_input' : out_rgb, 'depth_input': out_depth, 'label': label_out, 'idx': idx, 'cur_file': cur_file}
        return pairset

class RGB_DepthStereo(Dataset):
    def __init__(self, x_dic, img_size,lstm_len, data_aug, static=True, drop_ellipses=True, train_test='train', cam_type='sim'):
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
            # config['gaussian_scale_range'] = [0., 0.006]
            # config['gp_rescale_factor_range'] = [12, 20]  # [low, high (exclusive)]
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
            if self.drop_ellipses:
                depth_img = dropout_random_ellipses(depth_img, self.config)
        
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
            if self.drop_ellipses:
                depth_img = dropout_random_ellipses(depth_img, self.config)
            
            depth_img = add_noise_to_depth_static_z(depth_img, gp_rescale_factor, gp_scale) 
        
        # clip depth image such that maximum observable range is 1.0m
        depth_img = np.clip(depth_img, 0.0, 1.0)

        return depth_img
    
    def __len__(self):
        return len(self.x_path) - self.lstm_len - 1

    def __getitem__(self, idx):
        img_path = self.x_path[idx]
        out_rgb = []
        out_depth = []
        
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
            cur_file = "/".join([mother, str(int(child) + i) + '.png'])
            cur_file = cur_file.replace("\\", "/")
            cur_img = cv2.imread(cur_file)
            
            # Grabbing Depth Data
            if self.cam_type == 'sim' :
                mother_depth = mother.replace("images", "depth_stereo")
            else :
                mother_depth = mother.replace("images", "depth_png")
            cur_file_depth = "/".join([mother_depth, str(int(child) + i) + '.png']) #always check + i
            cur_depth = cv2.imread(cur_file_depth, cv2.IMREAD_ANYDEPTH)
            
            if self.static :
                depth_img = self.process_depth_static(cur_depth, multiplicative_noise, gp_rescale_factor, gp_scale)
            else :
                depth_img = self.process_depth(cur_depth)

            if cur_img.shape != (self.img_size[0], self.img_size[1], 3) :
                cur_img = cv2.resize(cur_img, (self.img_size[1], self.img_size[0]), interpolation=cv2.INTER_NEAREST)
            if depth_img.shape != (self.img_size[0], self.img_size[1]) :
                depth_img = cv2.resize(depth_img, (self.img_size[1], self.img_size[0]), interpolation=cv2.INTER_NEAREST)
            
            cur_img = cv2.cvtColor(cur_img, cv2.COLOR_BGR2RGB)
            cur_img = transforms.ToTensor()(cur_img)
            rgb_img = cur_img
            # rgb_img = normalize(cur_img, IMNET_MEAN, IMNET_STD)
            out_rgb.append(rgb_img)

            depth_img = array_to_tensor(depth_img)
            depth_img = torch.unsqueeze(depth_img, 0) # Shape: [1 x H x W]  
            out_depth.append(depth_img)
            
        # Model Input
        out_rgb = torch.stack(out_rgb)    
        out_depth = torch.stack(out_depth)
        
        label_out = self.x_labels[idx]['cls_label']
        
        pairset = {'rgb_input' : out_rgb, 'depth_input': out_depth, 'label': label_out, 'idx': idx, 'cur_file': cur_file}
        return pairset
