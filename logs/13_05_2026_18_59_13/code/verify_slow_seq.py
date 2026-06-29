import torch
import sys
import os

# Add current directory to path to import models
sys.path.append(os.getcwd())

from models.dirnet_with_slow import UNetTCN_SlowFast_Cls

def test_model(slow_len):
    print(f"\nTesting model with slow_seq_len={slow_len}...")
    try:
        model = UNetTCN_SlowFast_Cls(slow_seq_len=slow_len)
        model.eval()
        
        # Fast: [B, T=16, C=1, H=224, W=224]
        depth_fast = torch.randn(1, 16, 1, 224, 224)
        # Slow: [B, T=slow_len, C=1, H=224, W=224]
        depth_slow = torch.randn(1, slow_len, 1, 224, 224)
        
        with torch.no_grad():
            output = model(depth_fast, depth_slow)
        
        print(f"Success! Output shape: {output.shape}")
        return True
    except Exception as e:
        print(f"Failed with slow_seq_len={slow_len}: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    s8 = test_model(8)
    s16 = test_model(16)
    
    if s8 and s16:
        print("\nAll tests passed!")
    else:
        print("\nSome tests failed.")
        sys.exit(1)
