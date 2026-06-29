import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models.video as video_models

class SlowBranch(nn.Module):
    def __init__(self, in_channels=1, slow_feat_dim=512, seq_len=16, pretrained=True):
        """
        slow branch using ResNet3D (r3d_18)
        """
        super().__init__()
        self.seq_len = seq_len
        
        # Load pre-trained ResNet3D 18
        # r3d_18 normally expects 3 channels (RGB)
        self.backbone = video_models.r3d_18(pretrained=pretrained)
        
        # Modify the first convolutional layer if in_channels != 3 (e.g. Depth=1)
        if in_channels != 3:
            original_conv1 = self.backbone.stem[0]
            self.backbone.stem[0] = nn.Conv3d(in_channels, original_conv1.out_channels, 
                                              kernel_size=original_conv1.kernel_size, 
                                              stride=original_conv1.stride, 
                                              padding=original_conv1.padding, 
                                              bias=False)
            # You can optionally copy weights for the single channel from the mean of RGB
            if pretrained:
                with torch.no_grad():
                    self.backbone.stem[0].weight.data = original_conv1.weight.data.mean(dim=1, keepdim=True)
            
        # The output of r3d_18 just before the fc layer is 512 dimensions.
        # We replace the original fully connected layer to output `slow_feat_dim`.
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(num_features, slow_feat_dim)

    def forward(self, x):
        # r3d_18 expects input shape: [B, C, T, H, W]
        # Our DataLoader provides: [B, T, C, H, W]
        x = x.permute(0, 2, 1, 3, 4)
        
        # Forward pass through the backbone
        x = self.backbone(x) # Shape: [B, slow_feat_dim]
        return x

if __name__ == "__main__":
    # Test forward pass
    model = SlowBranch(in_channels=1, slow_feat_dim=512)
    dummy_input = torch.randn(2, 16, 1, 224, 224) # [B, T, C, H, W]
    out = model(dummy_input)
    print("Output shape:", out.shape)
