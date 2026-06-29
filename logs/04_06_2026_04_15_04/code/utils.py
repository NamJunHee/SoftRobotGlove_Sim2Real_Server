import random
import torch
import numpy as np
import argparse
import socket
import os
import yaml
import socket

def init_random_seed(manual_seed):
    """Init random seed."""
    seed = None
    if manual_seed is None:
        seed = random.randint(1, 10000)
    else:
        seed = manual_seed
    print("use random seed: {}".format(seed))
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    return seed

def str2bool(v):
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')

def list_same(list1, list2):
    if len(list1) != len(list2):
        return False
    return set(list1) == set(list2)

def check_list_include(list1, file_name):
    for i in list1:
         if i in file_name:
             return True
    return False

def ignore_folders(dir, files):
    ignore_folders_list = ["logs", "check_imgs", "__pycache__", "ImplicitPCDA", "interpretation_new", "interpretation_old",
                           "ObjsDepthRender", "pointlstm_sample_imgs", "SIRA_Pytorch", "SLA", "SSDA_MME", "LiveTestCode", 
                           "uois-hand-2", "uois-hand-2_gpu", "uois", "misc", "main_rrn", "results_17_11_2025_02_26_03_weight_9", "results_18_11_2025_18_30_12_weight_2",
                           "24_06_2024_12_01_58", "tmp", ".git", "data"]
    return [f for f in files if check_list_include(ignore_folders_list, os.path.join(dir, f))]

def get_local_ip_address():
    try:
        hostname = socket.gethostname()
        local_ip = socket.gethostbyname(hostname)
        return local_ip
    except Exception as e:
        print(f"Error: {e}")
        return None

def parse_args():
    parser = argparse.ArgumentParser(usage=argparse.SUPPRESS)
    parser.add_argument('--gpu', action='store',
                        dest='gpu',
                        help='gpu',
                        default='0', type=str, required=True)
    parser.add_argument('--batch_size', action='store',
                        dest='batch_size',
                        help='batch size number',
                        default='4', type=int, required=False)
    
    # Check IP address and depending on the IP, change the directories for importing, exporting data & saving results
    local_ip = get_local_ip_address()
    # print('local_ip : ', local_ip)
    # assert False
    if local_ip == "192.168.10.15":
        default_log_loc = "./logs/"
        default_data_loc = "E:/lightrobust_ver2/"
    elif local_ip == "192.168.0.82": # local ip of 143.248.135.111
        default_log_loc = "/DATA/eojin/logs/"
        #default_data_loc = "/DATA/eojin/lightrobust_ver2/"
        default_data_loc = "/DATA/eojin/RobustIntentionData230511/"
        #default_data_loc = "/DATA/eojin/"
    elif local_ip == "127.0.1.1": # local ip of 143.248.136.94
        default_log_loc = "./logs/"
        default_data_loc = "/home/hochang/data/RobustIntentionData230511"
    elif local_ip == "192.168.10.28":
        default_log_loc = "E:/RobustIntentionLogs/"
        default_data_loc = "C:/RobustIntentionData230511/"
    else :
        default_log_loc = "./logs/"
        default_data_loc = "/home/nmail-njh/Sim2Real_Intentions"
    parser.add_argument('--log_location', action='store',
                        dest='log_location',
                        help='log location',
                        default=default_log_loc, type=str, required=False)
    parser.add_argument('--test_batch_size', action='store',
                        dest='test_batch_size',
                        help='test batch size number',
                        default='4', type=int, required=False)
    parser.add_argument('--num_workers', action='store',
                        dest='num_workers',
                        help='num_workers',
                        default='4', type=int, required=False)
    parser.add_argument('--configs_path', action='store',
                        dest='configs_path',
                        help='configs_path',
                        default='default.yml', type=str, required=False)
    parser.add_argument('--epochs', action='store',
                        dest='epochs',
                        help='epochs',
                        default='100', type=int, required=False)
    parser.add_argument('--seed', action='store',
                        dest='rand_seed',
                        help='random seed',
                        default='101', type=int, required=False)
    parser.add_argument('--test_plot', action='store',
                        dest='test_plot',
                        help='test_plot',
                        default='True', type=str2bool, required=False)
    parser.add_argument('--test_plot_epoch', action='store',
                        dest='test_plot_epoch',
                        help='test_plot_epoch',
                        default='1', type=int, required=False)
    parser.add_argument('--test_name', action='store',
                        dest='test_name',
                        help='test_name',
                        default='TestRGBDepthCls', type=str, required=False)
    parser.add_argument('--lstm_len', action='store',
                        dest='lstm_len',
                        help='lstm_len',
                        default='8', type=int, required=False)
    parser.add_argument('--default_data_path', action='store',
                        dest='default_data_path',
                        help='default_data_path',
                        default=default_data_loc, type=str, required=False)
    parser.add_argument('--train_continue', action='store',
                        dest='train_continue',
                        help='train_continue',
                        default=False, type=str2bool, required=False)
    parser.add_argument('--load_pretrained_path', action='store',
                        dest='load_pretrained_path',
                        help='load_pretrained_path',
                        default='', type=str, required=False)
    parser.add_argument('--interpret', action='store',
                        dest='interpret',
                        help='define whether to interpret model',
                        default=False, type=bool, required=False)
    parser.add_argument('--interpret_type', action='store',
                        dest='interpret_type',
                        help='what type to interpret model',
                        default='lime', type=str, required=False)
    parser.add_argument('--use_ransac_depth', action='store_true',
                        dest='use_ransac_depth',
                        help='Use depth_recon_ransac instead of depth_png',
                        default=False, required=False)
    parser.add_argument('--train_depth_folder', action='store',
                        dest='train_depth_folder',
                        help='Specific folder name for training depth data (e.g., depth_png_ransac)',
                        default=None, type=str, required=False)
    parser.add_argument('--test_depth_folder', action='store',
                        dest='test_depth_folder',
                        help='Specific folder name for testing depth data (e.g., depth_recon_ransac)',
                        default=None, type=str, required=False)
    parser.add_argument('--train_slow_depth_folder', action='store',
                        dest='train_slow_depth_folder',
                        help='Specific folder name for training slow depth data (e.g., depth_stereo_recon_ransac)',
                        default=None, type=str, required=False)
    parser.add_argument('--test_slow_depth_folder', action='store',
                        dest='test_slow_depth_folder',
                        help='Specific folder name for testing slow depth data (e.g., depth_recon_ransac)',
                        default=None, type=str, required=False)
    args = parser.parse_args()
    return args

def merge_cfg(new_cfg, default_cfg):
    if new_cfg is None:
        return default_cfg

    if isinstance(new_cfg, dict) and isinstance(default_cfg, dict):
        for k, v in default_cfg.items():
            if k not in new_cfg:
                new_cfg[k] = v
            else:
                new_cfg[k] = merge_cfg(new_cfg[k], v)

    return new_cfg

def import_configs(test_name, config_file_name, log_path):
    cfg_folder = "./configs/"
    default_cfg_path = os.path.join(cfg_folder,"default.yml")

    with open(default_cfg_path, 'r') as f:
        default_cfg = yaml.load(f, Loader=yaml.FullLoader)
    new_cfg_path = os.path.join(cfg_folder,config_file_name)

    with open(new_cfg_path, 'r') as new_f:
        new_cfg = yaml.load(new_f, Loader=yaml.FullLoader)

    cfg = merge_cfg(new_cfg, default_cfg)

    out_cfg = cfg["TestName"][test_name]
    out_cfg["log_path"] = log_path

    return out_cfg

def import_test_data_configs(test_name):
    cfg_folder = "./configs/"
    test_data_cfg_path = os.path.join(cfg_folder,"test_data.yml")

    with open(test_data_cfg_path, 'r') as f:
        test_data_cfg = yaml.load(f, Loader=yaml.FullLoader)

    return test_data_cfg[test_name]