import torch
import numpy as np
import cv2
import os
from data_process.data_process_utils import *
from time import time

IMG_SIZE = (224, 224) # (width, height)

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

    # depth_img = dropout_random_ellipses(depth_img, config)
    depth_img = add_noise_to_depth_z(depth_img, config) 

    # clip depth image such that maximum observable range is 1.0m
    depth_img = np.clip(depth_img, 0.0, 1.0)
    
    return depth_img


def irregular_widen_zero_regions(depth,
                                 min_r=1,
                                 max_r=1,
                                 p_apply=1.0):
    """
    depth: HxW float or uint16, zeros = invalid
    This creates irregularly-shaped expansion of existing zero patches.
    """
    if np.random.rand() > p_apply:
        return depth

    depth_aug = depth.copy()

    # initial zero mask
    z0 = (depth_aug == 0).astype(np.uint8)

    # choose radius (small!)
    r = np.random.randint(min_r, max_r+1)

    # build irregular kernel
    # random ellipse shape
    k_h = np.random.randint(r, r*3)
    k_w = np.random.randint(r, r*3)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_w*2+1, k_h*2+1))

    # random extra noise mask (blobs)
    noise = np.random.rand(*z0.shape)
    noise_mask = (noise < 0.01).astype(np.uint8)  # 1% random blobs

    # combine
    z = np.clip(z0 + noise_mask, 0, 1).astype(np.uint8)

    # dilate once (makes blobs bigger)
    z = cv2.dilate(z, kernel, iterations=1)

    # optionally erode slightly to add jagged edges
    if np.random.rand() < 0.7:
        e_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                             (r, r))
        z = cv2.erode(z, e_kernel, iterations=1)

    # apply back
    depth_aug[z > 0] = 0
    return depth_aug

def irregular_widen_zero(depth, r=3):
    depth_aug = depth.copy()
    
    invalid = (depth == 0).astype(np.uint8)

    # RANDOM irregular kernel shape
    k_h = np.random.randint(r, r*3)   
    k_w = np.random.randint(r, r*3)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2*k_w+1, 2*k_h+1)
    )

    # ONE dilation only → simple, predictable
    invalid_wide = cv2.dilate(invalid, kernel, iterations=1)

    # apply
    depth_aug[invalid_wide == 1] = 0
    return depth_aug

def add_border_invalid_band(depth, max_frac=0.05):
    """
    Zero out a random band along the top (and optionally bottom).
    max_frac: max fraction of image height for the band
    """
    depth_aug = depth.copy()
    H, W = depth_aug.shape

    # random band at top
    band_top = np.random.randint(0, int(H * max_frac) + 1)
    depth_aug[:band_top, :] = 0

    # (optional) random band at bottom
    if np.random.rand() < 0.5:
        band_bot = np.random.randint(0, int(H * max_frac) + 1)
        depth_aug[H-band_bot:, :] = 0

    return depth_aug

def widen_zero_regions(depth, max_radius=3):
    """
    depth: HxW float or uint16 (0 = invalid)
    returns: augmented depth with thicker zero regions
    """
    depth_aug = depth.copy()

    # 1) current invalid mask
    invalid = (depth_aug == 0).astype(np.uint8)

    # 2) random dilation radius (to add variety)
    # r = np.random.randint(1, max_radius + 1)
    r = 2
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*r+1, 2*r+1))

    # 3) dilate mask
    invalid_wide = cv2.dilate(invalid, kernel)

    # 4) apply back to depth
    depth_aug[invalid_wide > 0] = 0

    return depth_aug

def widen_zero_regions_directional(depth, direction='down', r=3):
    depth_aug = depth.copy()

    invalid = (depth == 0).astype(np.uint8)
    H, W = invalid.shape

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
        raise ValueError("direction must be up/down/left/right")

    invalid_wide = cv2.dilate(invalid, kernel)
    depth_aug[invalid_wide > 0] = 0

    return depth_aug

import numpy as np
import cv2

def widen_zero_regions_directional_tophalf(depth, direction='down', r=3):
    """
    Only expand zero regions whose original pixels lie in the TOP HALF of the image.
    Zeros in the bottom half stay the same size.
    """
    depth_aug = depth.copy()
    invalid = (depth == 0).astype(np.uint8)
    H, W = invalid.shape

    # --- 1) Keep only top-half zeros as seeds ---
    seeds = invalid.copy()
    seeds[H // 2:, :] = 0   # zero out bottom half as seeds

    # --- 2) Build directional kernel ---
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

    # --- 3) Dilate only the top-half seeds ---
    dilated_top = cv2.dilate(seeds, kernel)

    # --- 4) Final invalid mask: original zeros + new dilated zeros ---
    final_invalid = ((invalid == 1) | (dilated_top == 1)).astype(np.uint8)

    depth_aug[final_invalid == 1] = 0
    return depth_aug

def widen_zero_regions_top_and_bottom(depth, direction='down', r=3):
    """
    Expand zero regions only if they originate from:
      1) the TOP HALF of the image
      2) the BOTTOM QUARTER of the image

    Middle 25%–75% region remains unexpanded.
    """
    depth_aug = depth.copy()
    invalid = (depth == 0).astype(np.uint8)
    H, W = invalid.shape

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

def add_border_invalid_band(depth, max_frac=0.05):
    """
    Zero out a random band along the top (and optionally bottom).
    max_frac: max fraction of image height for the band
    """
    depth_aug = depth.copy()
    H, W = depth_aug.shape

    # random band at top
    band_top = np.random.randint(0, int(H * max_frac) + 1)
    depth_aug[:band_top, :] = 0

    # (optional) random band at bottom
    if np.random.rand() < 0.5:
        band_bot = np.random.randint(0, int(H * max_frac) + 1)
        depth_aug[H-band_bot:, :] = 0

    return depth_aug

if __name__ == '__main__' :
    main_dir = '/mnt/RobustIntentionData230511/intention_data_noisy_trials/5_trials'
    image_dir = os.path.join(main_dir, 'images')
    depth_dir = os.path.join(main_dir, 'depth_stereo')
    depth_gt_dir = os.path.join(main_dir, 'depth_png')

    pic = '79.png'
    start_time = time()
    reps = 100
    for i in range(0,reps):
        img = cv2.imread(os.path.join(image_dir, pic))
        img = cv2.resize(img, (IMG_SIZE[1], IMG_SIZE[0]), interpolation=cv2.INTER_AREA)

        depth_stereo = cv2.imread(os.path.join(depth_dir, pic), cv2.IMREAD_ANYDEPTH)
        depth_stereo = cv2.resize(depth_stereo, (IMG_SIZE[1], IMG_SIZE[0]), interpolation=cv2.INTER_NEAREST)
        depth_stereo_aug = process_depth(depth_stereo, config)
        depth_stereo_aug = (depth_stereo_aug*255).astype(np.uint8)
        depth_stereo_widen = widen_zero_regions_top_and_bottom(depth_stereo_aug, direction='right', r=5)
        depth_stereo_aug = cv2.cvtColor(depth_stereo_aug, cv2.COLOR_GRAY2BGR)
        depth_stereo_widen = cv2.cvtColor(depth_stereo_widen, cv2.COLOR_GRAY2BGR)
        
        depth_gt = cv2.imread(os.path.join(depth_gt_dir, pic), cv2.IMREAD_ANYDEPTH)
        depth_gt = depth_gt / 1000.0
        depth_gt = cv2.resize(depth_gt, (224, 224), interpolation=cv2.INTER_NEAREST)
        depth_gt = np.clip(depth_gt, 0, 1)    
        depth_gt = (depth_gt*255).astype(np.uint8)
        depth_gt = cv2.cvtColor(depth_gt, cv2.COLOR_GRAY2BGR)


        combined = np.hstack([img, depth_stereo_aug, depth_stereo_widen, depth_gt])
    
    end_time = time()

    print('avg time : ', (end_time - start_time)/reps)
    
    cv2.imwrite(f'combined_{pic}', combined)