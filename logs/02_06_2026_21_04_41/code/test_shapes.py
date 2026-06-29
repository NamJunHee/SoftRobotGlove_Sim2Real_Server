import sys
sys.path.insert(0, '.')
import torch
from data_process.data_process_recon import Depth_Recon_Hard
from models.dirnet_with_slow import SlowBranch_3DResNet

print("="*50)
print("1. DATASET TENSOR SHAPE VERIFICATION")
print("="*50)

# Create a mock dictionary with a sequence of frames
x_dic = {}
# Let's say we have a sequence of 100 frames
# The dataset looks at x_path[idx] to find the starting point.
base_path = '/mnt/RobustIntentionData230511/sim/t_cam2_rgb'
# We only need one key to test __getitem__(0)
x_dic[f"{base_path}/1.png"] = {'cls_label': 0}

for slow_len in [8, 16, 64]:
    print(f"\n--- Testing with slow_len={slow_len}, slow_stride=1 ---")
    dataset = Depth_Recon_Hard(x_dic, img_size=(224, 224), lstm_len=16, data_aug=False, 
                               train_test='test', cam_type='sim', 
                               slow_len=slow_len, slow_stride=1)
    
    try:
        sample = dataset[0]
        print(f"depth_input shape (Fast): {sample['depth_input'].shape}")
        print(f"depth_slow shape (Slow):  {sample['depth_slow'].shape}")
    except Exception as e:
        print(f"Error getting item: {e}")

print("\n"+"="*50)
print("2. MODEL INTERNAL SHAPE VERIFICATION")
print("="*50)

for slow_len in [8, 64]:
    print(f"\n--- Model with slow_seq_len={slow_len} ---")
    model = SlowBranch_3DResNet(slow_seq_len=slow_len)
    
    # Create a dummy batch of 2
    dummy_input = torch.zeros(2, slow_len, 1, 224, 224)
    print(f"Input shape: {dummy_input.shape} -> [B, T_slow, C, H, W]")
    
    # Trace through model layers manually to show exactly what happens
    x = dummy_input.transpose(1, 2).contiguous()
    print(f"After transpose: {x.shape} -> [B, C, T_slow, H, W] (Ready for 3D Conv)")
    
    x = model.slow_stem(x)
    print(f"After stem: {x.shape}")
    
    x = model.slow_res1(x)
    print(f"After res1: {x.shape}")
    
    x = model.slow_res2(x)
    x = model.slow_res3(x)
    x = model.slow_res4(x)
    print(f"After res4: {x.shape}")
    
    x = model.slow_spatial_pool(x)
    print(f"After spatial_pool: {x.shape} (Note: T_slow dimension {x.shape[2]} is PRESERVED!)")
    
    x = x.squeeze(-1).squeeze(-1)
    print(f"After squeeze: {x.shape} -> [B, C, T_slow] (Ready for 1D TCN)")
    
    x = model.slow_tcn(x)
    print(f"After 1D TCN: {x.shape}")
    
    x = x.flatten(1)
    out = model.cls_head(x)
    print(f"Final output: {out.shape}")

