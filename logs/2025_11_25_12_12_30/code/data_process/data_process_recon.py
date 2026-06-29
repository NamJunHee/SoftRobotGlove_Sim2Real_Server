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
# from imgaug import augmenters as iaa
# import imgaug as ia




IMNET_MEAN = [0.485, 0.456, 0.406]
IMNET_STD  = [0.229, 0.224, 0.225]

color_code = {'hand': [255, 0, 255], # Includes both hand & arm
              'obj': [0, 0, 255],
              'env_obj' : [0, 255, 0],
              'table': [0, 0, 0],
              'background':[255, 0, 0]}

# augs_train = iaa.Sequential([
#     # Geometric Augs
#     iaa.Resize({
#         "height": 224,
#         "width": 224
#     }, interpolation='cubic'),

#     # iaa.Resize({
#     #     "height": 224,
#     #     "width": 224
#     # }, interpolation='nearest'),
#     # iaa.Fliplr(0.5),
#     # iaa.Flipud(0.5),
#     # iaa.Rot90((0, 4)),

#     # Bright Patches
#     iaa.Sometimes(
#         0.1,
#         iaa.blend.Alpha(factor=(0.2, 0.7),
#                         first=iaa.blend.SimplexNoiseAlpha(first=iaa.Multiply((1.5, 3.0), per_channel=False),
#                                                           upscale_method='cubic',
#                                                           iterations=(1, 2)),
#                         name="simplex-blend")),

#     # Color Space Mods
#     iaa.Sometimes(
#         0.3,
#         iaa.OneOf([
#             iaa.Add((20, 20), per_channel=0.7, name="add"),
#             iaa.Multiply((1.3, 1.3), per_channel=0.7, name="mul"),
#             iaa.WithColorspace(to_colorspace="HSV",
#                                from_colorspace="RGB",
#                                children=iaa.WithChannels(0, iaa.Add((-200, 200))),
#                                name="hue"),
#             iaa.WithColorspace(to_colorspace="HSV",
#                                from_colorspace="RGB",
#                                children=iaa.WithChannels(1, iaa.Add((-20, 20))),
#                                name="sat"),
#             iaa.ContrastNormalization((0.5, 1.5), per_channel=0.2, name="norm"),
#             iaa.Grayscale(alpha=(0.0, 1.0), name="gray"),
#         ])),

#     # Blur and Noise
#     iaa.Sometimes(
#         0.2,
#         iaa.SomeOf((1, None), [
#             iaa.OneOf([iaa.MotionBlur(k=3, name="motion-blur"),
#                        iaa.GaussianBlur(sigma=(0.5, 1.0), name="gaus-blur")]),
#             iaa.OneOf([
#                 iaa.AddElementwise((-5, 5), per_channel=0.5, name="add-element"),
#                 iaa.MultiplyElementwise((0.95, 1.05), per_channel=0.5, name="mul-element"),
#                 iaa.AdditiveGaussianNoise(scale=0.01 * 255, per_channel=0.5, name="guas-noise"),
#                 iaa.AdditiveLaplaceNoise(scale=(0, 0.01 * 255), per_channel=True, name="lap-noise"),
#                 iaa.Sometimes(1.0, iaa.Dropout(p=(0.003, 0.01), per_channel=0.5, name="dropout")),
#             ]),
#         ],
#                    random_order=True)),

#     # Colored Blocks
#     iaa.Sometimes(0.2, iaa.CoarseDropout(0.02, size_px=(4, 16), per_channel=0.5, name="cdropout")),
# ])

# augs_test = iaa.Sequential([
#     iaa.Resize({
#         "height": 224,
#         "width": 224
#     }, interpolation='nearest'),
# ])

class Depth_Recon(Dataset):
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
        self.false_prev_ratio = 0.08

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
            rgb_path = "/".join([mother, str(int(child) + i) + '.png'])
            rgb_path = rgb_path.replace("\\", "/")
            rgb_img = cv2.imread(rgb_path)
            rgb_img = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2RGB)

            # Grabbing Depth Data
            if self.cam_type == 'sim' :
                stereo_depth_mother = mother.replace("images", "depth_stereo")
                gt_depth_mother = mother.replace("images", "depth_png")
                id_mother = mother.replace("images", "id")
            else : 
                stereo_depth_mother = mother.replace("images", "depth_png")
                gt_depth_mother = mother.replace("images", "depth_png")
                id_mother = mother

            stereo_depth_path = "/".join([stereo_depth_mother, str(int(child) + i) + '.png']) #always check + i
            depth_img = cv2.imread(stereo_depth_path, cv2.IMREAD_ANYDEPTH)
            
            gt_depth_path = "/".join([gt_depth_mother, str(int(child) + i) + '.png']) 
            depth_gt_img = cv2.imread(gt_depth_path, cv2.IMREAD_ANYDEPTH)
            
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

            if rgb_img.shape != (self.img_size[0], self.img_size[1], 3) :
                rgb_img = cv2.resize(rgb_img, (self.img_size[1], self.img_size[0]), interpolation=cv2.INTER_NEAREST)
            if depth_img.shape != (self.img_size[0], self.img_size[1]) :
                depth_img = cv2.resize(depth_img, (self.img_size[1], self.img_size[0]), interpolation=cv2.INTER_NEAREST)
            if depth_gt_img.shape != (self.img_size[0], self.img_size[1]) :
                depth_gt_img = cv2.resize(depth_gt_img, (self.img_size[1], self.img_size[0]), interpolation=cv2.INTER_NEAREST)
            if id_img.shape != (self.img_size[0], self.img_size[1], 3) :
                id_img = cv2.resize(id_img, (self.img_size[1], self.img_size[0]), interpolation=cv2.INTER_NEAREST)

            rgb_tensor = transforms.ToTensor()(rgb_img)
            # rgb_tensor = normalize(rgb_tensor, IMNET_MEAN, IMNET_STD)
            out_rgb.append(rgb_tensor)

            depth_tensor = array_to_tensor(depth_img)
            depth_tensor = torch.unsqueeze(depth_tensor, 0) # Shape: [1 x H x W]  
            out_depth.append(depth_tensor)

            depth_gt_tensor = array_to_tensor(depth_gt_img)
            depth_gt_tensor = torch.unsqueeze(depth_gt_tensor, 0) # Shape: [1 x H x W]
            out_depth_gt.append(depth_gt_tensor)    
            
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
        
        '''
        print('out_rgb shape : ', out_rgb.shape)
        print('out_depth shape : ', out_depth.shape)
        print('out_depth_gt shape : ', out_depth_gt.shape)
        print('out_id shape : ', out_id.shape)

        rgb_last = out_rgb[-1, :, : , :]
        depth_last = out_depth[-1, :, :, :]
        depth_gt_last = out_depth_gt[-1, :, :, :]
        out_id_last = out_id[-1, :, :, :]

        # --- Extract RGB [H,W,3] in uint8 ---
        rgb_np = rgb_last.detach().cpu().numpy()  # [3,H,W]
        rgb_np = np.transpose(rgb_np, (1, 2, 0))   # [H,W,3], float
        rgb_np = rgb_np * IMNET_STD + IMNET_MEAN
        rgb_vis = np.clip(rgb_np * 255.0, 0, 255).astype(np.uint8)
        rgb_vis = cv2.cvtColor(rgb_vis, cv2.COLOR_RGB2BGR)

        depth_in = depth_last.detach().cpu().squeeze().numpy()
        depth_in_vis_u8 = np.clip(depth_in * 255.0, 0, 255).astype(np.uint8)
        depth_in_vis_u8 = cv2.cvtColor(depth_in_vis_u8, cv2.COLOR_GRAY2BGR)
        
        # --- Extract GT depth [H,W] in 0..1 (assumed) ---
        gt = depth_gt_last.detach().cpu().squeeze().numpy()   # [H,W] or [1,H,W] -> [H,W]
        gt_vis_u8 = np.clip(gt * 255.0, 0, 255).astype(np.uint8)
        gt_vis_u8 = cv2.cvtColor(gt_vis_u8, cv2.COLOR_GRAY2BGR)
                
        id = out_id_last.detach().cpu().squeeze().numpy()
        id_vis_u8 = np.clip(id * 255.0, 0, 255).astype(np.uint8)
        id_vis_u8 = cv2.cvtColor(id_vis_u8, cv2.COLOR_GRAY2BGR)
        
        combined = np.hstack([rgb_vis, depth_in_vis_u8, gt_vis_u8, id_vis_u8])
        base = f"{child}"
        cv2.imwrite(f"{base}_combined.png", combined)
        '''
        label_out = self.x_labels[idx]['cls_label']
        table_off_out = self.x_labels[idx]['on_off_label']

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

        # table_off_out = self.x_labels[idx].get('on_off_label', None)
        
        pairset = {'rgb_input' : out_rgb, 'depth_input': out_depth, 'depth_gt' : out_depth_gt, 'id' : out_id, 'label': label_out, 'prev_label': prev_label_out, 'table_off' : table_off_out, 'idx': idx, 'cur_file': rgb_path}
        return pairset

class Depth_Recon_Hard(Dataset):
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
        self.false_prev_ratio = 0.08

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
    
    def widen_zero_regions_top_and_bottom(self, depth, direction='right', r=3):
        """
        Expand zero regions only if they originate from:
        1) the TOP HALF of the image
        2) the BOTTOM QUARTER of the image

        Middle 25%–75% region remains unexpanded.
        """
        depth_aug = depth.copy()
        invalid = (depth == 0).astype(np.uint8)
        H, W = invalid.shape
        r = np.random.randint(3, 6)

        # ------------------------------
        # 1) Build seed mask: top half + bottom quarter
        # ------------------------------
        seeds = np.zeros_like(invalid)

        # top half region (0 → H/2)
        seeds[:H//2, :] = invalid[:H//2, :]

        # bottom quarter (last 25% of image)
        seeds[int(H*0.75):, :] = invalid[int(H*0.75):, :]

        # ------------------------------
        # 2) Create directional dilation kernel
        # ------------------------------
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

        # ------------------------------
        # 3) Dilate top-half + bottom-quarter seeds
        # ------------------------------
        dilated = cv2.dilate(seeds, kernel)

        # ------------------------------
        # 4) Combine with original invalids
        # ------------------------------
        final_invalid = ((invalid == 1) | (dilated == 1)).astype(np.uint8)

        depth_aug[final_invalid == 1] = 0
        return depth_aug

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
            rgb_path = "/".join([mother, str(int(child) + i) + '.png'])
            rgb_path = rgb_path.replace("\\", "/")
            rgb_img = cv2.imread(rgb_path)
            rgb_img = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2RGB)

            # Grabbing Depth Data
            if self.cam_type == 'sim' :
                stereo_depth_mother = mother.replace("images", "depth_stereo")
                gt_depth_mother = mother.replace("images", "depth_png")
                id_mother = mother.replace("images", "id")
            else : 
                stereo_depth_mother = mother.replace("images", "depth_png")
                gt_depth_mother = mother.replace("images", "depth_png")
                id_mother = mother

            stereo_depth_path = "/".join([stereo_depth_mother, str(int(child) + i) + '.png']) #always check + i
            depth_img = cv2.imread(stereo_depth_path, cv2.IMREAD_ANYDEPTH)
            
            gt_depth_path = "/".join([gt_depth_mother, str(int(child) + i) + '.png']) 
            depth_gt_img = cv2.imread(gt_depth_path, cv2.IMREAD_ANYDEPTH)
            
            if self.cam_type == 'sim' :
                id_path = "/".join([id_mother, str(int(child) + i) + '.png']) 
                id_img = cv2.imread(id_path)
            else : 
                id_img = np.zeros((self.img_size[0], self.img_size[1]), dtype=np.uint8)

            if self.static :
                depth_img = self.process_depth_static(depth_img, multiplicative_noise, gp_rescale_factor, gp_scale)    
            else :
                depth_img = self.process_depth(depth_img)

            depth_gt_img = (depth_gt_img / 1000.).astype(np.float32)
            depth_gt_img = np.clip(depth_gt_img, 0.0, 1.0)

            if rgb_img.shape != (self.img_size[0], self.img_size[1], 3) :
                rgb_img = cv2.resize(rgb_img, (self.img_size[1], self.img_size[0]), interpolation=cv2.INTER_NEAREST)
            if depth_img.shape != (self.img_size[0], self.img_size[1]) :
                depth_img = cv2.resize(depth_img, (self.img_size[1], self.img_size[0]), interpolation=cv2.INTER_NEAREST)
            if depth_gt_img.shape != (self.img_size[0], self.img_size[1]) :
                depth_gt_img = cv2.resize(depth_gt_img, (self.img_size[1], self.img_size[0]), interpolation=cv2.INTER_NEAREST)
            if id_img.shape != (self.img_size[0], self.img_size[1], 3) :
                id_img = cv2.resize(id_img, (self.img_size[1], self.img_size[0]), interpolation=cv2.INTER_NEAREST)
            
            if np.random.rand() < 0.7:     # 70% chance
                if self.cam_type == 'sim':
                    depth_img = self.widen_zero_regions_top_and_bottom(depth_img, direction='right', r=3)

            rgb_tensor = transforms.ToTensor()(rgb_img)
            # rgb_tensor = normalize(rgb_tensor, IMNET_MEAN, IMNET_STD)
            out_rgb.append(rgb_tensor)

            depth_tensor = array_to_tensor(depth_img)
            depth_tensor = torch.unsqueeze(depth_tensor, 0) # Shape: [1 x H x W]  
            out_depth.append(depth_tensor)

            depth_gt_tensor = array_to_tensor(depth_gt_img)
            depth_gt_tensor = torch.unsqueeze(depth_gt_tensor, 0) # Shape: [1 x H x W]
            out_depth_gt.append(depth_gt_tensor)    
            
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
        
        '''
        print('out_rgb shape : ', out_rgb.shape)
        print('out_depth shape : ', out_depth.shape)
        print('out_depth_gt shape : ', out_depth_gt.shape)
        print('out_id shape : ', out_id.shape)

        rgb_last = out_rgb[-1, :, : , :]
        depth_last = out_depth[-1, :, :, :]
        depth_gt_last = out_depth_gt[-1, :, :, :]
        out_id_last = out_id[-1, :, :, :]

        # --- Extract RGB [H,W,3] in uint8 ---
        rgb_np = rgb_last.detach().cpu().numpy()  # [3,H,W]
        rgb_np = np.transpose(rgb_np, (1, 2, 0))   # [H,W,3], float
        # rgb_np = rgb_np * IMNET_STD + IMNET_MEAN
        rgb_vis = np.clip(rgb_np * 255.0, 0, 255).astype(np.uint8)
        rgb_vis = cv2.cvtColor(rgb_vis, cv2.COLOR_RGB2BGR)

        depth_in = depth_last.detach().cpu().squeeze().numpy()
        depth_in_vis_u8 = np.clip(depth_in * 255.0, 0, 255).astype(np.uint8)
        depth_in_vis_u8 = cv2.cvtColor(depth_in_vis_u8, cv2.COLOR_GRAY2BGR)
        
        # --- Extract GT depth [H,W] in 0..1 (assumed) ---
        gt = depth_gt_last.detach().cpu().squeeze().numpy()   # [H,W] or [1,H,W] -> [H,W]
        gt_vis_u8 = np.clip(gt * 255.0, 0, 255).astype(np.uint8)
        gt_vis_u8 = cv2.cvtColor(gt_vis_u8, cv2.COLOR_GRAY2BGR)
                
        id = out_id_last.detach().cpu().squeeze().numpy()
        id_vis_u8 = np.clip(id * 255.0, 0, 255).astype(np.uint8)
        id_vis_u8 = cv2.cvtColor(id_vis_u8, cv2.COLOR_GRAY2BGR)
        
        combined = np.hstack([rgb_vis, depth_in_vis_u8, gt_vis_u8, id_vis_u8])
        base = f"{child}"
        cv2.imwrite(f"{base}_combined.png", combined)
        
        assert False
        '''
        label_out = self.x_labels[idx]['cls_label']
        table_off_out = self.x_labels[idx]['on_off_label']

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

        # table_off_out = self.x_labels[idx].get('on_off_label', None)
        
        pairset = {'rgb_input' : out_rgb, 'depth_input': out_depth, 'depth_gt' : out_depth_gt, 'id' : out_id, 'label': label_out, 'prev_label': prev_label_out, 'table_off' : table_off_out, 'idx': idx, 'cur_file': rgb_path}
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
            rgb_path = "/".join([mother, str(int(child) + i) + '.png'])
            rgb_path = rgb_path.replace("\\", "/")
            rgb_img = cv2.imread(rgb_path)
            rgb_img = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2RGB)

            # Grabbing Depth Data
            if self.cam_type == 'sim' :
                stereo_depth_mother = mother.replace("images", "depth_stereo")
                gt_depth_mother = mother.replace("images", "depth_png")
                id_mother = mother.replace("images", "id")
            else : 
                print("This Dataset only supports sim depth data.")
                assert False

            stereo_depth_path = "/".join([stereo_depth_mother, str(int(child) + i) + '.png']) #always check + i
            depth_img = cv2.imread(stereo_depth_path, cv2.IMREAD_ANYDEPTH)
            
            gt_depth_path = "/".join([gt_depth_mother, str(int(child) + i) + '.png']) 
            depth_gt_img = cv2.imread(gt_depth_path, cv2.IMREAD_ANYDEPTH)
            
            id_path = "/".join([id_mother, str(int(child) + i) + '.png']) 
            id_img = cv2.imread(id_path)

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
