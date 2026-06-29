import sys

file_path = "data_process/data_process_recon.py"
with open(file_path, "r") as f:
    text = f.read()

import re

new_depth_recon_hard = """class Depth_Recon_Hard(Dataset):
    def __init__(self, x_dic, img_size, lstm_len, data_aug, static=True, drop_ellipses=True, train_test='train', cam_type='sim', slow_len=64, slow_stride=4):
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
        depth_img = (depth_img / 1000.).astype(np.float32)
        if self.cam_type == 'sim' and self.data_aug:
            if self.drop_ellipses:
                depth_img = dropout_random_ellipses(depth_img, self.config)
            depth_img = add_noise_to_depth_z(depth_img, self.config) 
        depth_img = np.clip(depth_img, 0.0, 1.0)
        return depth_img

    def process_depth_static(self, depth_img, multiplicative_noise, gp_rescale_factor, gp_scale):
        depth_img = (depth_img / 1000.).astype(np.float32)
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
        return len(self.x_path) - max(self.lstm_len, self.slow_len) - 1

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
            rgb_path = rgb_path.replace("\\", "/")
            rgb_img = cv2.imread(rgb_path)
            rgb_img = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2RGB)

            if self.cam_type == 'sim' :
                stereo_depth_mother = mother.replace("images", "depth_stereo")
                gt_depth_mother = mother.replace("images", "depth_png")
                id_mother = mother.replace("images", "id")
            else : 
                stereo_depth_mother = mother.replace("images", "depth_png")
                gt_depth_mother = mother.replace("images", "depth_png")
                id_mother = mother

            stereo_depth_path = "/".join([stereo_depth_mother, str(int(child) + i) + '.png']) 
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

            if rgb_img.shape[0:2] != (self.img_size[0], self.img_size[1]) :
                rgb_img = cv2.resize(rgb_img, (self.img_size[1], self.img_size[0]), interpolation=cv2.INTER_NEAREST)
            if depth_img.shape != (self.img_size[0], self.img_size[1]) :
                depth_img = cv2.resize(depth_img, (self.img_size[1], self.img_size[0]), interpolation=cv2.INTER_NEAREST)
            if depth_gt_img.shape != (self.img_size[0], self.img_size[1]) :
                depth_gt_img = cv2.resize(depth_gt_img, (self.img_size[1], self.img_size[0]), interpolation=cv2.INTER_NEAREST)
            if id_img.shape[0:2] != (self.img_size[0], self.img_size[1]) :
                id_img = cv2.resize(id_img, (self.img_size[1], self.img_size[0]), interpolation=cv2.INTER_NEAREST)
            
            if np.random.rand() < 0.7:
                if self.cam_type == 'sim':
                    depth_img = self.widen_zero_regions_top_and_bottom(depth_img, direction='right', r=3)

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

            # Fast branch features (last lstm_len frames)
            if i >= max_req_len - self.lstm_len:
                out_rgb.append(rgb_tensor)
                out_depth.append(depth_tensor)
                out_depth_gt.append(depth_gt_tensor)
                out_id.append(mask_in)

            # Slow branch features (uniformly sampled from slow_len frames)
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
            out_depth_slow = out_depth
        
        if self.lstm_len == 1:
            out_rgb = out_rgb.squeeze(0)
            out_depth = out_depth.squeeze(0)
            out_depth_gt = out_depth_gt.squeeze(0)
            out_id = out_id.squeeze(0)

        label_out = self.x_labels[idx]['cls_label']
        table_off_out = self.x_labels[idx]['on_off_label']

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
            if idx == 0:
                prev_label_out = self.x_labels[idx]['cls_label']
            else:
                prev_label_out = self.x_labels[idx - 1]['cls_label']

        pairset = {'rgb_input' : out_rgb, 'depth_input': out_depth, 'depth_gt' : out_depth_gt, 'id' : out_id, 'depth_slow': out_depth_slow, 'label': label_out, 'prev_label': prev_label_out, 'table_off' : table_off_out, 'idx': idx, 'cur_file': rgb_path}
        return pairset"""

matches = list(re.finditer(r"class Depth_Recon_Hard\(Dataset\):.+?class Depth_Recon_SwinDRNet_Style", text, re.DOTALL))
if matches:
    new_text = text[:matches[0].start()] + new_depth_recon_hard + "\n\nclass Depth_Recon_SwinDRNet_Style" + text[matches[0].end():]
    with open(file_path, "w") as f:
        f.write(new_text)
    print("Replace Depth_Recon_Hard OK")
else:
    print("Could not find bounds")
