import sys

file_path = "main.py"
with open(file_path, "r") as f:
    text = f.read()

import re
if "UNetTCN_SlowFast_Cls" not in text:
    new_branch = """    elif model_name in ["UNetTCN_SlowFast_Cls"]:
        print("Using UNetTCN_SlowFast_Cls for Intention Prediction with Slow branch")
        tcn_blocks = configs['TCN_Blocks']
        tcn_kernel = configs['TCN_Kernels']
        slow_seq_len = configs.get('Slow_Seq_Len', 16)
        slow_feat_dim = configs.get('Slow_Feat_Dim', 512)
        from models.dirnet_with_slow import UNetTCN_SlowFast_Cls
        model = UNetTCN_SlowFast_Cls(tcn_blocks=tcn_blocks, tcn_kernel=tcn_kernel, slow_seq_len=slow_seq_len, slow_feat_dim=slow_feat_dim)
"""
    
    text = text.replace('elif model_name in ["UNetTCN_Last_Depth_Cls_Only"] :',
                        new_branch + '    elif model_name in ["UNetTCN_Last_Depth_Cls_Only"] :')
    
    with open(file_path, "w") as f:
        f.write(text)
    print("Modified main.py")
else:
    print("main.py already modified")
