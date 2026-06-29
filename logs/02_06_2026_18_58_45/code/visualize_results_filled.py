import torch
import numpy as np
import cv2
import os

if __name__ == '__main__' :
    main_dir = '/mnt/RobustIntentionData230511/real_intention_data/background/patterned/ego_view/HCL_filled/07_06_2024_21_59_13'
    image_dir = os.path.join(main_dir, 'images')
    depth_unfilled_dir = os.path.join(main_dir, 'depth_png')
    # depth_filled_dir = depth_unfilled_dir.replace('HCL_unfilled', 'HCL_filled')   

    pic = '55.png'
    
    img = cv2.imread(os.path.join(image_dir, pic))
    img = cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA)

    depth_stereo = cv2.imread(os.path.join(depth_unfilled_dir, pic), cv2.IMREAD_ANYDEPTH)
    depth_stereo = depth_stereo / 1000.0
    depth_stereo = cv2.resize(depth_stereo, (224, 224), interpolation=cv2.INTER_NEAREST)
    depth_stereo = np.clip(depth_stereo, 0, 1)
    depth_stereo = (depth_stereo*255).astype(np.uint8)
    depth_stereo = cv2.cvtColor(depth_stereo, cv2.COLOR_GRAY2BGR)
    
    # depth_gt = cv2.imread(os.path.join(depth_filled_dir, pic), cv2.IMREAD_ANYDEPTH)
    # depth_gt = depth_gt / 1000.0
    # depth_gt = cv2.resize(depth_gt, (224, 224), interpolation=cv2.INTER_NEAREST)
    # depth_gt = np.clip(depth_gt, 0, 1)    
    # depth_gt = (depth_gt*255).astype(np.uint8)
    # depth_gt = cv2.cvtColor(depth_gt, cv2.COLOR_GRAY2BGR)


    # combined = np.hstack([img, depth_stereo, depth_gt])
    combined = np.hstack([img, depth_stereo])


    cv2.imwrite(f'combined_{pic}', combined)