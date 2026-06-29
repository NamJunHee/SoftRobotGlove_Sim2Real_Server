import numpy as np
import os
import cv2

root_dir = '/mnt/RobustIntentionData230511'
folder_list = ["intention_data_stereo_height_15_noisy_moves/41",
                 "intention_data_stereo_height_15_noisy_moves/42",
                 "intention_data_stereo_height_15_noisy_moves/43",
                 "intention_data_stereo_height_15_noisy_moves/44",
                 "intention_data_stereo_height_15_noisy_moves/45",
                 "intention_data_stereo_height_15_noisy_moves/46",
                 "intention_data_stereo_height_15_noisy_moves/47",
                 "intention_data_stereo_height_15_noisy_moves/48",
                 "intention_data_stereo_height_15_noisy_moves/49",
                 "intention_data_stereo_height_15_noisy_moves/50",
                 "intention_data_stereo_height_15_noisy_moves/51",
                 "intention_data_stereo_height_15_noisy_moves/54_pringles",
                 "intention_data_stereo_height_15_noisy_moves/55_pringles",
                 "intention_data_stereo_height_15_noisy_moves/56_pringles",
                 "intention_data_ejr_stereo_height_15_noisy_moves/2025-08-18_02-59-33",
                 "intention_data_ejr_stereo_height_15_noisy_moves/2025-08-18_23-55-46",
                 "intention_data_ejr_stereo_height_15_noisy_moves/2025-08-19_09-20-46",
                 "intention_data_ejr_stereo_height_15_noisy_moves/2025-08-19_16-34-46",
                 "intention_data_ejr_stereo_height_15_noisy_moves/2025-08-20_00-47-09",
                 "intention_data_ejr_stereo_height_15_noisy_moves/2025-08-20_10-31-55",
                 "intention_data_ejr_stereo_height_15_noisy_moves/2025-08-21_14-19-29",
                 "intention_data_ejr_stereo_height_15_noisy_moves/2025-08-22_17-16-53",
                 "intention_data_ejr_stereo_height_15_noisy_moves/2025-08-23_00-25-20",
                 "intention_data_ejr_stereo_height_15_noisy_moves/2025-08-25_00-04-47",
                 "intention_data_ejr_stereo_height_15_noisy_moves/2025-08-26_10-53-10"]

for folder in folder_list : 
    folder_path = os.path.join(root_dir, folder)
    img_folder_path = os.path.join(folder_path, 'images')
    ds_folder_path = os.path.join(folder_path, 'depth_stereo')
    d_folder_path = os.path.join(folder_path, 'depth_png')

    img_list = sorted(os.listdir(img_folder_path), key=lambda x: int(x.split('.')[0]))
    ds_list = sorted(os.listdir(ds_folder_path), key=lambda x: int(x.split('.')[0]))
    d_list = sorted(os.listdir(d_folder_path), key=lambda x: int(x.split('.')[0]))
    
    img_array = np.array(img_list)
    ds_array = np.array(ds_list)
    d_array = np.array(d_list)

    if not np.array_equal(img_array, ds_array) : 
        print("Condition 1 Something off in folder : ", folder_path)

    if not np.array_equal(d_array, ds_array) :
        print("Condition 2 Something off in folder : ", folder_path)
    
    ds_trouble = []
    for i in ds_array : 
        ds = cv2.imread(os.path.join(ds_folder_path, i), cv2.IMREAD_ANYDEPTH)
        if ds is None or ds.size == 0 :
            print('Found Wrong at : ', folder_path)
            print('ds name : ', i)
            ds_trouble.append(os.path.join(ds_folder_path, i))


    for trouble in ds_trouble :
        print(trouble)