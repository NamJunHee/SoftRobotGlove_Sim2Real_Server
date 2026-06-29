import torch
import torch.nn as nn

class BasicBlock3D(nn.Module):
    """3D ResNet-18 basic block: two 3x3x3 convolutions with residual connection."""
    expansion = 1

    def __init__(self, in_planes, planes, spatial_stride=1, temporal_stride=1, downsample=None):
        super(BasicBlock3D, self).__init__()
        self.conv1 = nn.Conv3d(
            in_planes, planes,
            kernel_size=3,
            stride=(temporal_stride, spatial_stride, spatial_stride),
            padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm3d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv3d(
            planes, planes,
            kernel_size=3,
            stride=1,
            padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm3d(planes)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        out = self.relu(out)
        return out


class ResStage(nn.Module):
    """A stack of BasicBlock3D blocks for one pathway."""

    def __init__(self, in_planes, planes, num_blocks, spatial_stride=1, temporal_stride=1):
        super(ResStage, self).__init__()
        downsample = None
        if spatial_stride != 1 or temporal_stride != 1 or in_planes != planes:
            downsample = nn.Sequential(
                nn.Conv3d(in_planes, planes, kernel_size=1,
                          stride=(temporal_stride, spatial_stride, spatial_stride), bias=False),
                nn.BatchNorm3d(planes)
            )
        layers = [BasicBlock3D(in_planes, planes, spatial_stride, temporal_stride, downsample)]
        for _ in range(1, num_blocks):
            layers.append(BasicBlock3D(planes, planes))
        self.blocks = nn.Sequential(*layers)

    def forward(self, x):
        return self.blocks(x)


class FastOnlyNet(nn.Module):
    """
    Stand-alone Fast Branch extracted from SlowFast.
    It takes dense continuous frames (e.g., 16 frames) and processes them
    using lightweight channels (fast_w = 8 by default) and 3D spatio-temporal convolutions.
    
    Args:
        in_channels  : depth image channels (=1 for grayscale depth)
        beta_inv     : channel width inverse ratio (default 8 -> fast_w = 64 // 8 = 8)
        num_classes  : output classes (default 3: none/grasp/release)
        dropout_rate : dropout before final FC
    """
    def __init__(
        self,
        in_channels: int = 1,
        beta_inv: int = 8,
        num_classes: int = 3,
        dropout_rate: float = 0.5,
        **kwargs,
    ):
        super(FastOnlyNet, self).__init__()
        
        slow_w = 64
        fast_w = slow_w // beta_inv   # 8

        # ── Fast pathway stem ──────────────────────────────────────
        # Temporal kernel=5: captures fast motion from dense frames (motion-sensitive)
        self.fast_stem = nn.Sequential(
            nn.Conv3d(in_channels, fast_w, kernel_size=(5, 7, 7),
                      stride=(1, 2, 2), padding=(2, 3, 3), bias=False),
            nn.BatchNorm3d(fast_w),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
        )

        # ── Fast pathway stages ────────────────────────────────────
        self.fast_s2 = ResStage(fast_w,              fast_w,     num_blocks=2, spatial_stride=1)
        self.fast_s3 = ResStage(fast_w,              fast_w * 2, num_blocks=2, spatial_stride=2)  # 8  -> 16
        self.fast_s4 = ResStage(fast_w * 2,          fast_w * 4, num_blocks=2, spatial_stride=2)  # 16 -> 32
        self.fast_s5 = ResStage(fast_w * 4,          fast_w * 8, num_blocks=2, spatial_stride=2)  # 32 -> 64

        # ── Classification head ────────────────────────────────────
        self.gap = nn.AdaptiveAvgPool3d(1)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(fast_w * 8, num_classes) # 64 -> 3

    def forward(self, x):
        """
        Input:
            x: [B, T, C, H, W] -> typically [B, 16, 1, 224, 224]
        Output:
            logits: [B, num_classes]
        """
        # PyTorch 3D Conv expects [B, C, T, H, W]
        if x.dim() == 5 and x.shape[2] == 1:
            # Change from [B, T, C, H, W] to [B, C, T, H, W]
            x = x.permute(0, 2, 1, 3, 4)
            
        x = self.fast_stem(x)
        x = self.fast_s2(x)
        x = self.fast_s3(x)
        x = self.fast_s4(x)
        x = self.fast_s5(x)

        x = self.gap(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.fc(x)

        return x

if __name__ == "__main__":
    # 간단한 테스트 스크립트
    model = FastOnlyNet(in_channels=1, num_classes=3)
    
    # Batch=2, Time=16, Channels=1, Height=224, Width=224
    dummy_input = torch.randn(2, 16, 1, 224, 224)
    out = model(dummy_input)
    
    print("Input shape :", dummy_input.shape)
    print("Output shape:", out.shape)
    
    # 파라미터 수 확인
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total Parameters: {total_params:,}")
