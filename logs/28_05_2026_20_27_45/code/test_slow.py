import torch
from models.slow_branch import SlowBranch
model = SlowBranch(in_channels=1, slow_feat_dim=512)
dummy_input = torch.randn(2, 16, 1, 224, 224) 
out = model(dummy_input)
print("Output shape:", out.shape)
