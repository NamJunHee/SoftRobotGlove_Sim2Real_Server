from sklearn.utils import shuffle
import time
import os, sys
import matplotlib
from tqdm import tqdm
import re
import matplotlib.pyplot as plt
import random
from datetime import datetime
import platform
import shutil
from torch.utils.data import Dataset, DataLoader
import cv2

from utils import *
from data_process import *
from models import *
from run_epoch import *
import torch.multiprocessing as mp
import torch.nn as nn
import torch

def create_generator(args, configs, test_data_name):
    # Create train and test generator
    required_data = configs['RequiredDataKeys']

    test_configs = import_test_data_configs(test_data_name)
 
    train_data_path_list = []
    test_data_path_list = []
    for train_fold_name in test_configs['TrainPath']:
        train_data_path_list.append(os.path.join(args.default_data_path, train_fold_name))
    for test_fold_name in test_configs['TestPath']:
        test_data_path_list.append(os.path.join(args.default_data_path, test_fold_name))

    # SlowFast 모델일 경우 레이블을 맵핑할 때, 전체 필요한 프레임(예: 8*8=64) 만큼 뒤의 레이블을 정답으로 삼아야 함.
    max_req_len = args.lstm_len
    if configs['ModelName'] in ['UNetTCN_SlowFast_Cls', 'UNetTCN_SlowFast_Cls_old', 'VIDEONet_SlowData', 'VIDEONet_TemporalTF', 'SlowBranch_3DResNet',
                                 'UNetTCN_SlowFast_Cls_V3Fast', 'UNetTCN_SlowFast_Cls_Concat', 'SlowFast_DualDepth', 'SlowFast_DualDepth_A4', 'SlowFast_DualDepth_A1', 'SlowFast_DualDepth_Concat', 'SlowFast_DualDepth_TrueOriginal', 'SlowFast_ResNet50_TrueOriginal', 'SlowFast_DualDepth_TrueOriginal_A1', 'SlowFast_DualDepth_TrueOriginal_A4', 'SlowFast_DualDepth_TrueOriginal_A8', 'SlowFast_DualDepth_TrueOriginal_A16', 'SlowFast_DualDepth_TrueOriginal_U4', 'SlowFast_DualDepth_TrueOriginal_U16', 'SlowFast_SlowBranchOnly_TrueOriginal', 'SlowFast_FastBranchOnly_TrueOriginal']:
        slow_len = configs.get('Slow_Seq_Len', 8)
        slow_stride = configs.get('Slow_Stride', 8)
        max_req_len = max(args.lstm_len, slow_len * slow_stride)
    elif configs['ModelName'] == 'UNetTCN_Last_Depth_Cls_Only':
        # Depth-only model: no slow branch, max_req_len = lstm_len (already set above)
        # Explicitly pass lstm_len so import_cls_file_new trims sequence ends correctly
        max_req_len = args.lstm_len

    if not list_same(train_data_path_list, test_data_path_list):
        train_cam_dic = import_cls_file_new(train_data_path_list, max_req_len, train=True, train_test_split=False)
        test_cam_dic = import_cls_file_new(test_data_path_list, max_req_len, train=False, train_test_split=False)
    else:
        train_cam_dic, test_cam_dic = import_cls_file_new(train_data_path_list, max_req_len, train=True, train_test_split=True)
        print('--------------------------------------')


    dataset_name = configs['DataSetName']
    model_name = configs['ModelName']
    img_size = configs['ImageSize'] # H, W

    if dataset_name == 'RGB_DepthStereo' :
        print(f"RGB and Stereo Depth are size of (H : {img_size[0]}, W: {img_size[1]})")
        assert 'rgb' in required_data, "rgb is required for RGB_DepthStereo"
        assert 'depth' in required_data, "depth is required for RGB_DepthStereo"
        assert 'label' in required_data, "label is required for RGB_DepthStereo"
        
        print(test_data_name)
        if 'real' in test_data_name.lower():
            if 'angled' in test_data_name.lower():
                cam_type = 'cam1'
            elif 'top' in test_data_name.lower():
                cam_type = 'cam0'
            elif 'ego' in test_data_name.lower():
                cam_type = 'cam2'
            else : 
                print('Cam Type is not Properly Defined')
                assert False
            training_set = RGB_DepthStereo(train_cam_dic, img_size, args.lstm_len, data_aug=False, static=False, drop_ellipses=False, train_test = 'train', cam_type = cam_type)
            test_set = RGB_DepthStereo(test_cam_dic, img_size, args.lstm_len, data_aug=False, static=False, drop_ellipses=False, train_test = 'test', cam_type = cam_type)                  
        else :
            cam_type = 'sim'
            training_set = RGB_DepthStereo(train_cam_dic, img_size, args.lstm_len, data_aug=configs['DataAugmentation'], static=configs['Static'], drop_ellipses=configs['DropEllipses'], train_test = 'train', cam_type = cam_type)
            test_set = RGB_DepthStereo(test_cam_dic, img_size, args.lstm_len, data_aug=configs['DataAugmentation'], static=configs['Static'], drop_ellipses=configs['DropEllipses'], train_test = 'test', cam_type = cam_type)        

    elif dataset_name == 'RGB_Depth' :
        print(f"RGB and Depth are size of (H : {img_size[0]}, W: {img_size[1]})")
        assert 'rgb' in required_data, "rgb is required for RGB_Depth"
        assert 'depth' in required_data, "depth is required for RGB_Depth"
        assert 'label' in required_data, "label is required for RGB_Depth"
        
        print(test_data_name)
        if 'real' in test_data_name.lower():
            if 'angled' in test_data_name.lower():
                cam_type = 'cam1'
            elif 'top' in test_data_name.lower():
                cam_type = 'cam0'
            elif 'ego' in test_data_name.lower():
                cam_type = 'cam2'
            else : 
                print('Cam Type is not Properly Defined')
                assert False
            training_set = RGB_Depth(train_cam_dic, img_size, args.lstm_len, data_aug=False, static=False, drop_ellipses=False, train_test = 'train', cam_type = cam_type)
            test_set = RGB_Depth(test_cam_dic, img_size, args.lstm_len, data_aug=False, static=False, drop_ellipses=False, train_test = 'test', cam_type = cam_type)                
        else :
            cam_type = 'sim'
            training_set = RGB_Depth(train_cam_dic, img_size, args.lstm_len, data_aug=configs['DataAugmentation'], static=configs['Static'], drop_ellipses=configs['DropEllipses'], train_test = 'train', cam_type = cam_type)
            test_set = RGB_Depth(test_cam_dic, img_size, args.lstm_len, data_aug=configs['DataAugmentation'], static=configs['Static'], drop_ellipses=configs['DropEllipses'], train_test = 'test', cam_type = cam_type)        

    elif dataset_name == 'DepthStereo' :
        print(f"Stereo Depth are size of (H : {img_size[0]}, W: {img_size[1]})")
        assert 'label' in required_data, "label is required for DepthStereo"
        assert 'depth' in required_data, "depth is required for DepthStereo"
        
        print(test_data_name)
        if 'real' in test_data_name.lower():
            if 'angled' in test_data_name.lower():
                cam_type = 'cam1'
            elif 'top' in test_data_name.lower():
                cam_type = 'cam0'
            elif 'ego' in test_data_name.lower():
                cam_type = 'cam2'
            else : 
                print('Cam Type is not Properly Defined')
                assert False
            training_set = DepthStereo(train_cam_dic, img_size, args.lstm_len, data_aug=False, static=False, drop_ellipses=False, train_test = 'train', cam_type = cam_type)
            test_set = DepthStereo(test_cam_dic, img_size, args.lstm_len, data_aug=False, static=False, drop_ellipses=False, train_test = 'test', cam_type = cam_type)                
        else :
            cam_type = 'sim'
            training_set = DepthStereo(train_cam_dic, img_size, args.lstm_len, data_aug=configs['DataAugmentation'], static=configs['Static'], drop_ellipses=configs['DropEllipses'], train_test = 'train', cam_type = cam_type)
            test_set = DepthStereo(test_cam_dic, img_size, args.lstm_len, data_aug=configs['DataAugmentation'], static=configs['Static'], drop_ellipses=configs['DropEllipses'], train_test = 'test', cam_type = cam_type)        

    elif dataset_name == 'Depth' :
        print(f"Depth are size of (H : {img_size[0]}, W: {img_size[1]})")
        assert 'label' in required_data, "label is required for Depth"
        assert 'depth' in required_data, "depth is required for Depth"
        
        print(test_data_name)
        if 'real' in test_data_name.lower():
            if 'angled' in test_data_name.lower():
                cam_type = 'cam1'
            elif 'top' in test_data_name.lower():
                cam_type = 'cam0'
            elif 'ego' in test_data_name.lower():
                cam_type = 'cam2'
            else : 
                print('Cam Type is not Properly Defined')
                assert False
            training_set = Depth(train_cam_dic, img_size, args.lstm_len, data_aug=False, static=False, drop_ellipses=False, train_test = 'train', cam_type = cam_type)
            test_set = Depth(test_cam_dic, img_size, args.lstm_len, data_aug=False, static=False, drop_ellipses=False, train_test = 'test', cam_type = cam_type)                
        else :
            cam_type = 'sim'
            training_set = Depth(train_cam_dic, img_size, args.lstm_len, data_aug=configs['DataAugmentation'], static=configs['Static'], drop_ellipses=configs['DropEllipses'], train_test = 'train', cam_type = cam_type)
            test_set = Depth(test_cam_dic, img_size, args.lstm_len, data_aug=configs['DataAugmentation'], static=configs['Static'], drop_ellipses=configs['DropEllipses'], train_test = 'test', cam_type = cam_type)        

    elif dataset_name == 'Depth_Recon' :
        print(f"Depth are size of (H : {img_size[0]}, W: {img_size[1]})")
        assert 'rgb' in required_data, "label is required for Depth_Recon"
        assert 'depth' in required_data, "depth is required for Depth_Recon"
        assert 'depth_gt' in required_data, "depth is required for Depth_Recon"
        assert 'id' in required_data, "depth is required for Depth_Recon"
        
        print(test_data_name)
        if 'real' in test_data_name.lower():
            if 'angled' in test_data_name.lower():
                cam_type = 'cam1'
            elif 'top' in test_data_name.lower():
                cam_type = 'cam0'
            elif 'ego' in test_data_name.lower():
                cam_type = 'cam2'
            else : 
                print('Cam Type is not Properly Defined')
                assert False
            training_set = Depth_Recon(train_cam_dic, img_size, args.lstm_len, data_aug=False, static=False, drop_ellipses=False, train_test = 'train', cam_type = cam_type, use_ransac_depth=args.use_ransac_depth)
            test_set = Depth_Recon(test_cam_dic, img_size, args.lstm_len, data_aug=False, static=False, drop_ellipses=False, train_test = 'test', cam_type = cam_type, use_ransac_depth=args.use_ransac_depth)                
        else :
            cam_type = 'sim'
            training_set = Depth_Recon(train_cam_dic, img_size, args.lstm_len, data_aug=configs['DataAugmentation'], static=configs['Static'], drop_ellipses=configs['DropEllipses'], train_test = 'train', cam_type = cam_type, use_ransac_depth=args.use_ransac_depth, train_depth_folder=args.train_depth_folder, test_depth_folder=args.test_depth_folder)
            test_set = Depth_Recon(test_cam_dic, img_size, args.lstm_len, data_aug=configs['DataAugmentation'], static=configs['Static'], drop_ellipses=configs['DropEllipses'], train_test = 'test', cam_type = cam_type, use_ransac_depth=args.use_ransac_depth, train_depth_folder=args.train_depth_folder, test_depth_folder=args.test_depth_folder)        

    elif dataset_name == 'Depth_Recon_Hard' :
        print(f"Depth are size of (H : {img_size[0]}, W: {img_size[1]})")
        # assert 'rgb' in required_data, "label is required for Depth_Recon_Hard"
        assert 'depth' in required_data, "depth is required for Depth_Recon_Hard"
        assert 'depth_gt' in required_data, "depth is required for Depth_Recon_Hard"
        assert 'id' in required_data, "depth is required for Depth_Recon_Hard"
        
        print(test_data_name)
        if 'real' in test_data_name.lower():
            if 'angled' in test_data_name.lower():
                cam_type = 'cam1'
            elif 'top' in test_data_name.lower():
                cam_type = 'cam0'
            elif 'ego' in test_data_name.lower() or 'local' in test_data_name.lower():
                cam_type = 'cam2'
            else : 
                print('Cam Type is not Properly Defined')
                assert False
            # 실데이터도 config 설정을 따라 DataAugmentation 여부를 결정하도록 변경
            slow_len = configs.get('Slow_Seq_Len')
            slow_stride = configs.get('Slow_Stride')
            training_set = Depth_Recon_Hard(train_cam_dic, img_size, args.lstm_len, data_aug=configs['DataAugmentation'], static=configs['Static'], drop_ellipses=configs['DropEllipses'], train_test = 'train', cam_type = cam_type, slow_len=slow_len, slow_stride=slow_stride, train_depth_folder=args.train_depth_folder, test_depth_folder=args.test_depth_folder, train_slow_depth_folder=args.train_slow_depth_folder, test_slow_depth_folder=args.test_slow_depth_folder)
            test_set = Depth_Recon_Hard(test_cam_dic, img_size, args.lstm_len, data_aug=False, static=configs['Static'], drop_ellipses=False, train_test = 'test', cam_type = cam_type, slow_len=slow_len, slow_stride=slow_stride, train_depth_folder=args.train_depth_folder, test_depth_folder=args.test_depth_folder, train_slow_depth_folder=args.train_slow_depth_folder, test_slow_depth_folder=args.test_slow_depth_folder)                
        else :
            cam_type = 'sim'
            slow_len = configs.get('Slow_Seq_Len')
            slow_stride = configs.get('Slow_Stride')
            training_set = Depth_Recon_Hard(train_cam_dic, img_size, args.lstm_len, data_aug=configs['DataAugmentation'], static=configs['Static'], drop_ellipses=configs['DropEllipses'], train_test = 'train', cam_type = cam_type, slow_len=slow_len, slow_stride=slow_stride, train_depth_folder=args.train_depth_folder, test_depth_folder=args.test_depth_folder, train_slow_depth_folder=args.train_slow_depth_folder, test_slow_depth_folder=args.test_slow_depth_folder)
            test_set = Depth_Recon_Hard(test_cam_dic, img_size, args.lstm_len, data_aug=configs['DataAugmentation'], static=configs['Static'], drop_ellipses=configs['DropEllipses'], train_test = 'test', cam_type = cam_type, slow_len=slow_len, slow_stride=slow_stride, train_depth_folder=args.train_depth_folder, test_depth_folder=args.test_depth_folder, train_slow_depth_folder=args.train_slow_depth_folder, test_slow_depth_folder=args.test_slow_depth_folder)        


    elif dataset_name == 'Depth_Recon_SwinDRNet_Style' :
        print(f"Depth are size of (H : {img_size[0]}, W: {img_size[1]})")
        assert 'rgb' in required_data, "label is required for Depth_Recon_SwinDRNet_Style"
        assert 'depth' in required_data, "depth is required for Depth_Recon_SwinDRNet_Style"
        assert 'depth_gt' in required_data, "depth is required for Depth_Recon_SwinDRNet_Style"
        assert 'id' in required_data, "depth is required for Depth_Recon_SwinDRNet_Style"
        
        print(test_data_name)
        if 'real' in test_data_name.lower():
            if 'angled' in test_data_name.lower():
                cam_type = 'cam1'
            elif 'top' in test_data_name.lower():
                cam_type = 'cam0'
            elif 'ego' in test_data_name.lower():
                cam_type = 'cam2'
            else : 
                print('Cam Type is not Properly Defined')
                assert False
            training_set = Depth_Recon_SwinDRNet_Style(train_cam_dic, img_size, args.lstm_len, data_aug=False, static=False, drop_ellipses=False, train_test = 'train', cam_type = cam_type)
            test_set = Depth_Recon_SwinDRNet_Style(test_cam_dic, img_size, args.lstm_len, data_aug=False, static=False, drop_ellipses=False, train_test = 'test', cam_type = cam_type)                
        else :
            cam_type = 'sim'
            training_set = Depth_Recon_SwinDRNet_Style(train_cam_dic, img_size, args.lstm_len, data_aug=configs['DataAugmentation'], static=configs['Static'], drop_ellipses=configs['DropEllipses'], train_test = 'train', cam_type = cam_type)
            test_set = Depth_Recon_SwinDRNet_Style(test_cam_dic, img_size, args.lstm_len, data_aug=configs['DataAugmentation'], static=configs['Static'], drop_ellipses=configs['DropEllipses'], train_test = 'test', cam_type = cam_type)        

    else:
        assert False, "No such dataset"


    train_generator = None

    # 수정: persistent_workers 옵션을 추가하여 매 에포크마다 워커가 죽고 다시 켜지는 딜레이를 방지합니다.
    # use_persistent = True if args.num_workers > 0 else False
    
    if len(train_data_path_list)>0:
        train_generator = DataLoader(training_set, sampler=ImbalancedDatasetSampler(training_set), batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True, drop_last=True)
    test_generator = DataLoader(test_set, batch_size=args.test_batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True, drop_last=True)
    plot_generator = DataLoader(test_set, batch_size=1, shuffle=False, num_workers=args.num_workers, pin_memory=True, drop_last=True)
    # test_generator = DataLoader(test_set, batch_size=args.test_batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True, drop_last=True, persistent_workers=use_persistent) # <--- 여기 수정
    # plot_generator = DataLoader(test_set, batch_size=1, shuffle=False, num_workers=args.num_workers, pin_memory=True, drop_last=True, persistent_workers=use_persistent)
    
    return train_generator, test_generator, plot_generator

def create_model(args, configs):
    # Create model
    print('--------------------------------------------------------------------')
    model_name = configs['ModelName']
    if model_name in ["ResNet_Transformer"]:
        print("Using ResNetTransformer")
        model = ResNet_Transformer(num_frames=args.lstm_len)
    elif model_name in ["VIDEONet"]:
        print("Using VideoNet")
        model = VIDEONet(in_channel_num=1)
    elif model_name in ["VIDEONet_SlowData"]:
        # 구조는 VIDEONet 동일, 입력을 depth_slow(slow stride 샘플링된 프레임)로 사용
        print("Using VIDEONet with slow-stride data (depth_slow from data_process)")
        model = VIDEONet(in_channel_num=1)
    elif model_name in ["VIDEONet_TemporalTF"]:
        # ResNet18 + Temporal Transformer (MHSA) — 장거리 temporal 분석용
        print("Using VIDEONet_TemporalTF (ResNet18 + Temporal Transformer Encoder)")
        model = VIDEONet_TemporalTF(in_channel_num=1)
    elif model_name in ["SlowBranch_3DResNet"]:
        # SlowFast Slow Branch 단독 — 3D 시공간 인코딩으로 RANSAC 효과 검증
        slow_len = configs.get('Slow_Seq_Len', 8)
        print(f"Using SlowBranch_3DResNet (3D ResNet-18 + TCN, slow_seq_len={slow_len})")
        model = SlowBranch_3DResNet(slow_seq_len=slow_len)
    elif model_name in ["VIDEONet_Table"]:
        print("USing VIDEONet_Table")
        model = VIDEONet_Table(in_channel_num=1)
    elif model_name in ["VIDEONet_RGB_Depth"]:
        print("Using VIDEONet with RGB and Depth Input")
        model = VIDEONet_RGB_Depth(in_channel_num=32)
    elif model_name in ["ResNet_Transformer_Recon"] :
        print("Using ResNetTransformer for Reconstruction")
        model = ResNet_Transformer_Recon(num_frames=args.lstm_len)
    elif model_name in ["ResNet_Transformer_Recon_No_Confidence"] :
        print("Using Transformer_Recon_No_Confidence for Reconstruction")
        model = ResNet_Transformer_Recon_No_Confidence(num_frames=args.lstm_len)
    elif model_name in ["SwinDRNet"] :
        print("Using SwinDRNet for Reconstruction")
        model = SwinDRNet()
    elif model_name in ["UNetConvLSTM"]:
        print("Using UNetConvLSTM for Reconstruction")
        model = UNetConvLSTM()
    elif model_name in ["UNetConvLSTM_Cls"] :
        print("Using UNetConvLSTM_Cls for Intention Prediction")
        model = UNetConvLSTM_Cls()
    elif model_name in ["UNetConvLSTM_Cls_V2"] :
        print("Using UNetConvLSTM_Cls_V2 for Intention Prediction")
        model = UNetConvLSTM_Cls_V2()
    elif model_name in ["UNetConvLSTM_Cls_V3"] :
        print("Using UNetConvLSTM_Cls_V3 for Intention Prediction")
        model = UNetConvLSTM_Cls_V3()
    elif model_name in ["UNetConvLSTM_Cls_V4"] :
        print("Using UNetConvLSTM_Cls_V4 for Intention Prediction")
        model = UNetConvLSTM_Cls_V4()
    elif model_name in ["UNetConvLSTM_Cls_V5"] :
        print("Using UNetConvLSTM_Cls_V5 for Intention Prediction")
        model = UNetConvLSTM_Cls_V5()
    elif model_name in ["UNetConvLSTM_Cls_Only"] :
        print("Using UNetConvLSTM_Cls_Only for Intention Prediction")
        model = UNetConvLSTM_Cls_Only()
    elif model_name in ["UNetConvLSTM_Cls_Only_V4"] :
        print("Using UNetConvLSTM_Cls_Only_V4 for Intention Prediction")
        model = UNetConvLSTM_Cls_Only_V4()
    elif model_name in ["UNetConvLSTM_Cls_Only_V5"] :
        print("Using UNetConvLSTM_Cls_Only_V5 for Intention Prediction")
        model = UNetConvLSTM_Cls_Only_V5()
    elif model_name in ["UNetTCN_Last_Depth"] :
        print("Using UNetTCN_Last_Depth for Reconstruction")
        tcn_blocks = configs['TCN_Blocks']
        tcn_kernel = configs['TCN_Kernels']
        model = UNetTCN_Last_Depth(tcn_blocks=tcn_blocks, tcn_kernel=tcn_kernel)
    elif model_name in ["UNetTCN_Full_Depth"] :
        print("Using UNetTCN_Full_Depth for Reconstruction")
        tcn_blocks = configs['TCN_Blocks']
        tcn_kernel = configs['TCN_Kernels']
        model = UNetTCN_Full_Depth(tcn_blocks=tcn_blocks, tcn_kernel=tcn_kernel)
    elif model_name in ["UNetTCN_Full_Depth_VIDEONet"] :
        print("Using UNetTCN_Full_Depth_VIDEONet for Intention Prediction")
        tcn_blocks = configs['TCN_Blocks']
        tcn_kernel = configs['TCN_Kernels']
        model = UNetTCN_Full_Depth_VIDEONet(tcn_blocks=tcn_blocks, tcn_kernel=tcn_kernel)
    elif model_name in ["UNetTCN_Full_Depth_UNetTCN"] :
        print("Using UNetTCN_Full_Depth_UNetTCN for Intention Prediction")
        tcn_blocks = configs['TCN_Blocks']
        tcn_kernel = configs['TCN_Kernels']
        model = UNetTCN_Full_Depth_UNetTCN(tcn_blocks=tcn_blocks, tcn_kernel=tcn_kernel)
    elif model_name in ["UNetTCN_Last_Depth_CA_Swin"] :
        print("Using UNetTCN_Last_Depth_CA_Swin for Reconstruction")
        tcn_blocks = configs['TCN_Blocks']
        tcn_kernel = configs['TCN_Kernels']
        model = UNetTCN_Last_Depth_CA_Swin(tcn_blocks=tcn_blocks, tcn_kernel=tcn_kernel)
    elif model_name in ["UNetTCN_Last_Depth_Cls"] :
        print("Using UNetTCN_Last_Depth_Cls_Only for Intention Prediction")
        tcn_blocks = configs['TCN_Blocks']
        tcn_kernel = configs['TCN_Kernels']
        model = UNetTCN_Last_Depth_Cls(tcn_blocks=tcn_blocks, tcn_kernel=tcn_kernel)
    elif model_name in ["UNetTCN_Last_Depth_Cls_V2"] :
        print("Using UNetTCN_Last_Depth_Cls_Only for Intention Prediction")
        tcn_blocks = configs['TCN_Blocks']
        tcn_kernel = configs['TCN_Kernels']
        model = UNetTCN_Last_Depth_Cls_V2(tcn_blocks=tcn_blocks, tcn_kernel=tcn_kernel)
    elif model_name in ["UNetTCN_Last_Depth_Cls_V3"] :
        print("Using UNetTCN_Last_Depth_Cls_Only for Intention Prediction")
        tcn_blocks = configs['TCN_Blocks']
        tcn_kernel = configs['TCN_Kernels']
        model = UNetTCN_Last_Depth_Cls_V3(tcn_blocks=tcn_blocks, tcn_kernel=tcn_kernel)
    elif model_name in ["UNetTCN_Last_Depth_Cls_PrevInt"] :
        print("Using UNetTCN_Last_Depth_Cls_PrevInt for Intention Prediction")
        tcn_blocks = configs['TCN_Blocks']
        tcn_kernel = configs['TCN_Kernels']
        model = UNetTCN_Last_Depth_Cls_PrevInt(tcn_blocks=tcn_blocks, tcn_kernel=tcn_kernel)
    elif model_name in ["UNetTCN_Last_Depth_Cls_V2_PrevInt"] :
        print("Using UNetTCN_Last_Depth_Cls_V2_PrevInt for Intention Prediction")
        tcn_blocks = configs['TCN_Blocks']
        tcn_kernel = configs['TCN_Kernels']
        model = UNetTCN_Last_Depth_Cls_V2_PrevInt(tcn_blocks=tcn_blocks, tcn_kernel=tcn_kernel)
    elif model_name in ["UNetTCN_Last_Depth_Cls_Table"] :
        print("Using UNetTCN_Last_Depth_Cls_Table for Intention Prediction")
        tcn_blocks = configs['TCN_Blocks']
        tcn_kernel = configs['TCN_Kernels']
        model = UNetTCN_Last_Depth_Cls_Table(tcn_blocks=tcn_blocks, tcn_kernel=tcn_kernel)
    elif model_name in ["UNetTCN_SlowFast_Cls"]:
        print("Using UNetTCN_SlowFast_Cls for Intention Prediction with Slow branch")
        tcn_blocks = configs['TCN_Blocks']
        tcn_kernel = configs['TCN_Kernels']
        slow_seq_len = configs.get('Slow_Seq_Len')
        slow_feat_dim = configs.get('Slow_Feat_Dim', 512)
        from models.dirnet_with_slow import UNetTCN_SlowFast_Cls
        model = UNetTCN_SlowFast_Cls(tcn_blocks=tcn_blocks, tcn_kernel=tcn_kernel, slow_seq_len=slow_seq_len, slow_feat_dim=slow_feat_dim)
    elif model_name in ["UNetTCN_SlowFast_Cls_new_01"]:
        print("Using UNetTCN_SlowFast_Cls_new_01 for Intention Prediction with Slow branch")
        tcn_blocks = configs['TCN_Blocks']
        tcn_kernel = configs['TCN_Kernels']
        slow_seq_len = configs.get('Slow_Seq_Len')
        slow_feat_dim = configs.get('Slow_Feat_Dim', 512)
        from models.dirnet_with_slow import UNetTCN_SlowFast_Cls_new_01
        model = UNetTCN_SlowFast_Cls_new_01(tcn_blocks=tcn_blocks, tcn_kernel=tcn_kernel, slow_seq_len=slow_seq_len, slow_feat_dim=slow_feat_dim)
    elif model_name in ["UNetTCN_SlowFast_Cls_V3Fast"]:
        print("Using UNetTCN_SlowFast_Cls_V3Fast (SE-Attention Fast branch) for Intention Prediction")
        tcn_blocks = configs['TCN_Blocks']
        tcn_kernel = configs['TCN_Kernels']
        slow_seq_len = configs.get('Slow_Seq_Len')
        slow_feat_dim = configs.get('Slow_Feat_Dim', 512)
        from models.dirnet_with_slow_v3fast import UNetTCN_SlowFast_Cls_V3Fast
        model = UNetTCN_SlowFast_Cls_V3Fast(tcn_blocks=tcn_blocks, tcn_kernel=tcn_kernel, slow_seq_len=slow_seq_len, slow_feat_dim=slow_feat_dim)
    elif model_name in ["UNetTCN_SlowFast_Cls_Concat"]:
        print("Using UNetTCN_SlowFast_Cls_Concat (simple concat fusion, no gating) for Intention Prediction")
        tcn_blocks = configs['TCN_Blocks']
        tcn_kernel = configs['TCN_Kernels']
        slow_seq_len = configs.get('Slow_Seq_Len')
        slow_feat_dim = configs.get('Slow_Feat_Dim', 512)
        from models.dirnet_with_slow_concat import UNetTCN_SlowFast_Cls_Concat
        model = UNetTCN_SlowFast_Cls_Concat(tcn_blocks=tcn_blocks, tcn_kernel=tcn_kernel, slow_seq_len=slow_seq_len, slow_feat_dim=slow_feat_dim)
    elif model_name in ["UNetTCN_Last_Depth_Cls_Only"] :
        print("Using UNetTCN_Last_Depth_Cls_Only for Intention Prediction")
        tcn_blocks = configs['TCN_Blocks']
        tcn_kernel = configs['TCN_Kernels']
        model = UNetTCN_Last_Depth_Cls_Only(tcn_blocks=tcn_blocks, tcn_kernel=tcn_kernel)
    elif model_name in ["SlowFast_DualDepth"]:
        print("Using SlowFast_DualDepth (Original SlowFast with Lateral Connections, Fast=16 Slow=8) for Intention Prediction")
        from models.slowfast_lateral import SlowFast_DualDepth
        model = SlowFast_DualDepth(in_channels=1, alpha=2, beta_inv=8, num_classes=3)
    elif model_name in ["SlowFast_DualDepth_A4"]:
        print("Using SlowFast_DualDepth_A4 (Paper-faithful SlowFast, alpha=4, Fast=16 Slow=4, same 16-frame window) for Intention Prediction")
        from models.slowfast_lateral import SlowFast_DualDepth_A4
        model = SlowFast_DualDepth_A4(in_channels=1, beta_inv=8, num_classes=3)
    elif model_name in ["SlowFast_DualDepth_A1"]:
        print("Using SlowFast_DualDepth_A1 (alpha=1, Fast=16 Slow=16) for Intention Prediction")
        from models.slowfast_lateral import SlowFast_DualDepth_A1
        model = SlowFast_DualDepth_A1(in_channels=1, beta_inv=8, num_classes=3)
    elif model_name in ["SlowFast_DualDepth_Concat"]:
        print("Using SlowFast_DualDepth_Concat (Late-Fusion, No Lateral Connections) for Intention Prediction")
        from models.slowfast_lateral import SlowFast_DualDepth_Concat
        model = SlowFast_DualDepth_Concat(in_channels=1, beta_inv=8, num_classes=3)
    elif model_name in ["SlowFast_DualDepth_TrueOriginal"]:
        print("Using SlowFast_DualDepth_TrueOriginal (Facebook ICCV 2019 exact structure) for Intention Prediction")
        from models.slowfast_lateral import SlowFast_DualDepth_TrueOriginal
        model = SlowFast_DualDepth_TrueOriginal(in_channels=1, beta_inv=8, num_classes=3)
    elif model_name in ["SlowFast_DualDepth_TrueOriginal_A1"]:
        print("Using SlowFast_DualDepth_TrueOriginal_A1 (alpha=1, Fast=16 Slow=16) for Intention Prediction")
        from models.slowfast_lateral import SlowFast_DualDepth_TrueOriginal_A1
        model = SlowFast_DualDepth_TrueOriginal_A1(in_channels=1, beta_inv=8, num_classes=3)
    elif model_name in ["SlowFast_DualDepth_TrueOriginal_A4"]:
        print("Using SlowFast_DualDepth_TrueOriginal_A4 (alpha=4, Fast=16 Slow=4) for Intention Prediction")
        from models.slowfast_lateral import SlowFast_DualDepth_TrueOriginal_A4
        model = SlowFast_DualDepth_TrueOriginal_A4(in_channels=1, beta_inv=8, num_classes=3)
    elif model_name in ["SlowFast_DualDepth_TrueOriginal_A8"]:
        print("Using SlowFast_DualDepth_TrueOriginal_A8 (alpha=8, Fast=32 Slow=4) for Intention Prediction")
        from models.slowfast_lateral import SlowFast_DualDepth_TrueOriginal_A8
        model = SlowFast_DualDepth_TrueOriginal_A8(in_channels=1, beta_inv=8, num_classes=3)
    elif model_name in ["SlowFast_DualDepth_TrueOriginal_A16"]:
        print("Using SlowFast_DualDepth_TrueOriginal_A16 (alpha=16, Fast=32 Slow=2) for Intention Prediction")
        from models.slowfast_lateral import SlowFast_DualDepth_TrueOriginal_A16
        model = SlowFast_DualDepth_TrueOriginal_A16(in_channels=1, beta_inv=8, num_classes=3)
    elif model_name in ["SlowFast_DualDepth_TrueOriginal_U4"]:
        print("Using SlowFast_DualDepth_TrueOriginal_U4 (alpha=0.25, Fast=4 Slow=16) for Intention Prediction")
        from models.slowfast_lateral import SlowFast_DualDepth_TrueOriginal_U4
        model = SlowFast_DualDepth_TrueOriginal_U4(in_channels=1, beta_inv=8, num_classes=3)
    elif model_name in ["SlowFast_DualDepth_TrueOriginal_U16"]:
        print("Using SlowFast_DualDepth_TrueOriginal_U16 (alpha=0.0625, Fast=2 Slow=32) for Intention Prediction")
        from models.slowfast_lateral import SlowFast_DualDepth_TrueOriginal_U16
        model = SlowFast_DualDepth_TrueOriginal_U16(in_channels=1, beta_inv=8, num_classes=3)
    elif model_name in ["SlowFast_SlowBranchOnly_TrueOriginal"]:
        print("Using SlowFast_SlowBranchOnly_TrueOriginal (Ablation: Slow branch only without TCN) for Intention Prediction")
        from models.slowfast_lateral import SlowFast_SlowBranchOnly_TrueOriginal
        model = SlowFast_SlowBranchOnly_TrueOriginal(in_channels=1, num_classes=3)
    elif model_name in ["SlowFast_FastBranchOnly_TrueOriginal"]:
        print("Using SlowFast_FastBranchOnly_TrueOriginal (Ablation: Fast branch only) for Intention Prediction")
        from models.slowfast_lateral import SlowFast_FastBranchOnly_TrueOriginal
        model = SlowFast_FastBranchOnly_TrueOriginal(in_channels=1, beta_inv=8, num_classes=3)
    elif model_name in ["SlowFast_ResNet50_TrueOriginal"]:
        print("Using SlowFast_ResNet50_TrueOriginal (Facebook ICCV 2019 Exact ResNet-50) for Intention Prediction")
        from models.slowfast_lateral import SlowFast_ResNet50_TrueOriginal
        model = SlowFast_ResNet50_TrueOriginal(in_channels=1, alpha=2, beta_inv=8, num_classes=3)
    else :
        assert False, "No such model"
    return model

def create_epoch(args, configs, model):
    # Create epoch
    model_name = configs['ModelName']
    optimizer = configs['Optimizer']

    if model_name in ["ResNet_Transformer", "VIDEONet_RGB_Depth", 
                      "UNetConvLSTM_Cls_Only", "UNetConvLSTM_Cls_Only_V4", 
                      "UNetConvLSTM_Cls_Only_V5", 
                      "UNetTCN_Last_Depth_Cls_Only", "UNetTCN_SlowFast_Cls",
                      "UNetTCN_SlowFast_Cls_V3Fast", "UNetTCN_SlowFast_Cls_Concat",
                      "UNetTCN_SlowFast_Cls_old", "SlowFast_DualDepth", "SlowFast_DualDepth_A4", "SlowFast_DualDepth_A1", "SlowFast_DualDepth_Concat", "SlowFast_DualDepth_TrueOriginal", "SlowFast_ResNet50_TrueOriginal", "SlowFast_DualDepth_TrueOriginal_A1", "SlowFast_DualDepth_TrueOriginal_A4", "SlowFast_DualDepth_TrueOriginal_A8", "SlowFast_DualDepth_TrueOriginal_A16", "SlowFast_DualDepth_TrueOriginal_U4", "SlowFast_DualDepth_TrueOriginal_U16", "SlowFast_SlowBranchOnly_TrueOriginal", "SlowFast_FastBranchOnly_TrueOriginal"]:
        if optimizer == "AdamW" :        
            return ClsResNetTransformerEpoch(args, configs, model)
        elif optimizer == "SGD" :
            return ClsResNetTransformerEpoch_SGD(args, configs, model)
        else :
            assert False, "No matching optimizer for ResNet_Transformer"
    elif model_name in ["VIDEONet"]:
        if optimizer == "AdamW" :   
            return ClsVideoNetEpoch(args, configs, model)
        elif optimizer == "SGD" :
            return ClsVideoNetEpoch_SGD(args, configs, model)
        assert False, "No matching Training Epoch"
    elif model_name in ["VIDEONet_SlowData"]:
        # depth_slow 텐서(slow stride 샘플링)를 VIDEONet에 입력하는 epoch
        if optimizer == "AdamW" :
            return ClsVideoNetSlowDataEpoch(args, configs, model)
        else:
            assert False, "No matching optimizer for VIDEONet_SlowData"
    elif model_name in ["VIDEONet_TemporalTF"]:
        # Temporal Transformer: depth_slow를 입력으로 사용 (SlowData와 동일한 데이터 파이프라인)
        if optimizer == "AdamW" :
            return ClsVideoNetSlowDataEpoch(args, configs, model)
        else:
            assert False, "No matching optimizer for VIDEONet_TemporalTF"
    elif model_name in ["SlowBranch_3DResNet"]:
        # 3D ResNet Slow Branch 단독: depth_slow 입력, SlowData와 동일한 epoch 클래스 사용
        if optimizer == "AdamW":
            return ClsVideoNetSlowDataEpoch(args, configs, model)
        else:
            assert False, "No matching optimizer for SlowBranch_3DResNet"
    elif model_name in ["VIDEONet_Table"]:
        if optimizer == "AdamW" :   
            return ClsVideoNetTableEpoch(args, configs, model)
        elif optimizer == "SGD" :
            return ClsVideoNetTableEpoch_SGD(args, configs, model)
        assert False, "No matching Training Epoch"
    elif model_name in ["UNetTCN_Last_Depth_Cls_Table"]:
        if optimizer == "AdamW" :   
            return ReconClsTableEpoch(args, configs, model)
        else :
            assert False, "No matching Training Epoch"
    elif model_name in ["ResNet_Transformer_Recon"] :
        if optimizer == "AdamW" :        
            return ReconResNetTransformerEpoch(args, configs, model)
        else :
            assert False, "No matching optimizer for ResNet_Transformer_Recon"
    elif model_name in ["ResNet_Transformer_Recon_No_Confidence"] :
        if optimizer == "AdamW" :        
            return ReconResNetTransformerEpoch(args, configs, model)
        else :
            assert False, "No matching optimizer for ResNet_Transformer_Recon"
    elif model_name in ["SwinDRNet"] :
        if optimizer == "AdamW" :        
            return ReconResNetTransformerEpoch(args, configs, model)
        else :
            assert False, "No matching optimizer for SwinDRNet"
    elif model_name in ["UNetConvLSTM", "UNetTCN_Last_Depth", "UNetTCN_Full_Depth", "UNetTCN_Last_Depth_CA_Swin"] :
        if optimizer == "AdamW" :        
            return ReconResNetTransformerEpoch(args, configs, model)
        else :
            assert False, "No matching optimizer"
    elif model_name in ["UNetConvLSTM_Cls", "UNetConvLSTM_Cls_V2", "UNetConvLSTM_Cls_V3", 
                        "UNetConvLSTM_Cls_V4", "UNetConvLSTM_Cls_V5",
                        "UNetTCN_Full_Depth_VIDEONet", "UNetTCN_Full_Depth_UNetTCN"] :
        if optimizer == "AdamW" :
            return ReconClsEpoch(args, configs, model)
        elif optimizer == "SGD" :
            return ReconClsEpoch_SGD(args, configs, model)
        else :
            assert False, "No Matching optimizer"
    elif model_name in ["UNetTCN_Last_Depth_Cls_PrevInt", "UNetTCN_Last_Depth_Cls_V2_PrevInt"] :
        if optimizer == "AdamW" :
            return ReconClsEpoch_PrevInt(args, configs, model)
        else :
            assert False, "No Matching optimizer"
    else : 
        assert False, "No such model"

def load_backbone_only(model: nn.Module, ckpt_path: str, device='cuda'):
    ckpt = torch.load(ckpt_path, map_location=device)
    state = ckpt.get('state_dict', ckpt)
    # strip "module." prefix
    cleaned = {}
    for k, v in state.items():
        if k.startswith('module.'):
            k = k[len('module.'):]
        cleaned[k] = v

    model_state = model.state_dict()
    to_load = {}
    skipped = []

    for k, v in cleaned.items():
        # always skip the old classifier (and anything else you want)
        if k.startswith('cls'):
            skipped.append((k, 'classifier head'))
            continue
        # drop by-shape mismatch (e.g., old widths)
        if k in model_state and model_state[k].shape == v.shape:
            to_load[k] = v
        else:
            if k in model_state:
                skipped.append((k, f"shape {v.shape} -> {model_state[k].shape}"))
            else:
                skipped.append((k, "unexpected key"))

    missing, unexpected = model.load_state_dict(to_load, strict=False)
    print("[load_backbone_only] loaded:", len(to_load), "tensors")
    if skipped:
        print("[load_backbone_only] skipped:")
        for k, why in skipped:
            print(f"  - {k}: {why}")
    if missing:
        print("[load_backbone_only] missing keys after load:", missing)
    if unexpected:
        print("[load_backbone_only] unexpected keys after load:", unexpected)

    return model

def freeze_all_but_cls(model: nn.Module):
    # 1) Freeze everything
    for p in model.parameters():
        p.requires_grad = False
     # 2) Unfreeze *all* params whose name starts with 'cls'
    for name, p in model.named_parameters():
        if name.startswith('cls'):
            p.requires_grad = True

    # Keep norm layers static (no running-stat updates)
    for name, m in model.named_modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)):
            if name.startswith('cls'):
                m.train()
            else :
                m.eval()

    # (Optional) re-init the new head cleanly
    for m in model.cls.modules():
        if isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
            if m.bias is not None:
                nn.init.zeros_(m.bias)

if __name__ == "__main__":

    mp.set_start_method('spawn')
    dir_path = os.path.dirname(os.path.realpath(__file__))
    args = parse_args()
    print(args.default_data_path)
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    
    rand_seed = init_random_seed(args.rand_seed)

    if "Linux" in platform.system():
        print("Detected Linux OS")
        cv2.setNumThreads(0)

    now = datetime.now().strftime("%d_%m_%Y_%H_%M_%S")
    log_path = args.log_location + now
    print(log_path)
    if not os.path.exists(log_path):
        os.makedirs(log_path)

    code_path = log_path + "/code"
    shutil.copytree(dir_path, code_path, ignore=shutil.ignore_patterns('.git', '__pycache__', 'logs', 'tmp', 'results*', '*_results', '*.pt', '*.pth', '.ipynb_checkpoints', 'weights', 'data', '.vscode', '2024_*', '2025_*', '2026_*', '24_06_*', '24_*'))

    plot_path = log_path + "/plot"
    if not os.path.exists(plot_path):
        os.makedirs(plot_path)

    weight_path = log_path + "/weights"
    if not os.path.exists(weight_path):
        os.makedirs(weight_path)

    with open(log_path + "/args.txt", "w") as f:
        args_dict = vars(args)
        for key in args_dict.keys():
            f.write("{} : {}\n".format(key, args_dict[key]))
        f.write("{} : {}\n".format("rand_seed", rand_seed))

    batch_size = args.batch_size
    test_batch_size = args.test_batch_size
    num_workers = args.num_workers
    epochs = args.epochs
    test_plot_epoch = args.test_plot_epoch
    lstm_len = args.lstm_len
    test_name = args.test_name
    configs_path = args.configs_path

    configs = import_configs(test_name, configs_path, log_path)

    # 🚨 사용자 요청 중앙화: yaml 파일의 Seq_Len이 존재할 경우 args.lstm_len을 완전히 덮어씌워서 전역으로 반영.
    if 'Seq_Len' in configs:
        args.lstm_len = configs['Seq_Len']

    with open(log_path + "/configs.txt", "w") as f:
        for key in configs.keys():
            f.write("{} : {}\n".format(key, configs[key]))

    # First dataset in the 'TestDataList' is going to be used for training and testing
    train_generator, test_genarator, plot_generator = create_generator(args, configs, configs["TestDataList"][0])
    sep_test_list = []
    sep_test_gen_list = []

    for sep_test_name in configs["ExtraTestList"]:
        _, sep_test_genarator, _ = create_generator(args, configs, sep_test_name)
        sep_test_list.append(sep_test_name)
        sep_test_gen_list.append(sep_test_genarator)
        
    continue_train = args.train_continue
    pretrained_state = args.load_pretrained_path
    
    model = create_model(args, configs)
    
    if torch.cuda.device_count() > 1:
        print(f"🔥 {torch.cuda.device_count()}대의 GPU를 병렬로 사용합니다!")
        model = nn.DataParallel(model)
    
    model.cuda()

    print('--------------------------------------------------------------------')
    print('model created!')
    print('continue_train : ', continue_train)
    print('Train loader : ', len(train_generator))
    print('Test loader : ', len(test_genarator))

    skip_rest = False
    # Note : Need to further fix this to account for regular 
    # Pretrained models, not just for the backbone
    if continue_train :
        PATH = pretrained_state
        freeze_backbone = configs['Freeze_Backbone']
        # print("Continue training from {}".format(PATH))
        # model.load_state_dict(torch.load(PATH))
        if 'Load_Intention' in configs : 
            print("--> Loading Intention Prediction Weights as well")
            load_intention = configs['Load_Intention']
            if load_intention :
                model.load_state_dict(torch.load(PATH))
                print("Loaded Full Model including Intention Prediction Weights")
                if freeze_backbone : 
                    if configs['ModelName'] in ["UNetTCN_Full_Depth_VIDEONet", "UNetTCN_Full_Depth_UNetTCN"] : 
                        print("Loaded Full Model and Freezing Backgone only")
                        model.freeze_reconstruction()
                    else :
                        freeze_all_but_cls(model)
                model.train()
                skip_rest = True
        if not skip_rest :
            if freeze_backbone : 
                print("Continue Training from the frozen Depth Reconstruction Model")
                print("From {}".format(PATH))
                if configs['ModelName'] in ["UNetTCN_Full_Depth_VIDEONet", "UNetTCN_Full_Depth_UNetTCN"] :
                    print("Freeze Depth Reconstruction Part Only for UNetTCN_Full_Depth_VIDEONet/UNetTCN_Full_Depth_UNetTCN")
                    model.recon_model = load_backbone_only(model.recon_model, PATH)
                    model.freeze_reconstruction()
                else :
                    model = load_backbone_only(model, PATH)    
                    freeze_all_but_cls(model)
            else : 
                print("Continue Training from the Freed Depth Reconstruction Model")
                print("From {}".format(PATH))
                if configs['ModelName'] in ["UNetTCN_Full_Depth_VIDEONet", "UNetTCN_Full_Depth_UNetTCN"] :
                    print("Freed Depth Reconstruction Part Only for UNetTCN_Full_Depth_VIDEONet/UNetTCN_Full_Depth_UNetTCN")
                    model.recon_model = load_backbone_only(model.recon_model, PATH)
                else :
                    model = load_backbone_only(model, PATH)
            model.train()

    print('--------------------------------------------------------------------')

    run_epoch = create_epoch(args, configs, model)

    best_epoch = 0
    curr_acc = 0.0
    best_acc = 0.0
    for epoch in range(epochs):
        run_epoch.train(train_generator, epoch, debug=False)
        run_epoch.test(test_genarator, epoch, configs["TestDataList"][0], debug=False)
        torch.save(model.state_dict(), weight_path + "/{}.pt".format(epoch))
        # torch.save(model.videonet_feature.state_dict(), weight_path + "/videonet_feature_{}.pt".format(epoch))
        # torch.save(model.hand_vel_prediction.state_dict(), weight_path + "/hand_vel_prediction_{}.pt".format(epoch))
        
        for idx, sep_test_name in enumerate(sep_test_list):
            run_epoch.test(sep_test_gen_list[idx], epoch, sep_test_name, debug=False)
