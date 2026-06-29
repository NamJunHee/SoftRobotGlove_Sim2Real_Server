import torch
import numpy as np
import cv2
import os

if __name__ == '__main__' :
    # main_dir = '/mnt/RobustIntentionData230511/intention_data_stereo_height_15_noisy_moves/43'
    main_dir = '/mnt/RobustIntentionData230511/real_intention_data/single_obj/jello/ego_view/HCL_unfilled/24_06_2024_12_15_02'
    image_dir = os.path.join(main_dir, 'images')
    depth_dir = os.path.join(main_dir, 'depth_png')
    depth_gt_dir = os.path.join(main_dir, 'depth_png')
    depth_pred_dir = os.path.join(main_dir, 'depth_png_dreds_noisy_moves_add_gaussian_only')

    pic = '1098.png'
    
    img = cv2.imread(os.path.join(image_dir, pic))
    img = cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA)

    depth_stereo = cv2.imread(os.path.join(depth_dir, pic), cv2.IMREAD_ANYDEPTH)
    depth_stereo = depth_stereo / 1000.0
    depth_stereo = cv2.resize(depth_stereo, (224, 224), interpolation=cv2.INTER_NEAREST)
    depth_stereo = np.clip(depth_stereo, 0, 1)
    depth_stereo = (depth_stereo*255).astype(np.uint8)
    depth_stereo = cv2.cvtColor(depth_stereo, cv2.COLOR_GRAY2BGR)

    depth_pred = cv2.imread(os.path.join(depth_pred_dir, pic), cv2.IMREAD_ANYDEPTH)
    depth_pred = depth_pred / 1000.0
    depth_pred = np.clip(depth_pred, 0, 1)    
    depth_pred = (depth_pred*255).astype(np.uint8)
    depth_pred = cv2.cvtColor(depth_pred, cv2.COLOR_GRAY2BGR)
    
    depth_gt = cv2.imread(os.path.join(depth_gt_dir, pic), cv2.IMREAD_ANYDEPTH)
    depth_gt = depth_gt / 1000.0
    depth_gt = cv2.resize(depth_gt, (224, 224), interpolation=cv2.INTER_NEAREST)
    depth_gt = np.clip(depth_gt, 0, 1)    
    depth_gt = (depth_gt*255).astype(np.uint8)
    depth_gt = cv2.cvtColor(depth_gt, cv2.COLOR_GRAY2BGR)


    combined = np.hstack([img, depth_stereo, depth_pred, depth_gt])

    cv2.imwrite(f'combined_{pic}', combined)