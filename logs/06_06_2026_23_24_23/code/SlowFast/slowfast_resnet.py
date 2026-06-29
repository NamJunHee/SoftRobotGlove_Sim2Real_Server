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
        # First block may downsample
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


class FuseFastToSlow(nn.Module):
    """Lateral connection: temporally downsample Fast features and concatenate to Slow."""

    def __init__(self, fast_channels, alpha, fusion_kernel_t=5):
        super(FuseFastToSlow, self).__init__()
        self.conv = nn.Conv3d(
            fast_channels, fast_channels,
            kernel_size=(fusion_kernel_t, 1, 1),
            stride=(alpha, 1, 1),
            padding=(fusion_kernel_t // 2, 0, 0),
            bias=False
        )
        self.bn = nn.BatchNorm3d(fast_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, slow, fast):
        fused = self.relu(self.bn(self.conv(fast)))
        return torch.cat([slow, fused], dim=1)


class SlowFast3DResNet(nn.Module):
    """
    Standalone SlowFast 3D ResNet-18 for video classification.

    Input:  [B, T, C, H, W] (e.g. T=16, C=1, H=W=224)
    Output: [B, num_classes] logits

    Slow pathway: temporal subsampling by alpha (T//alpha frames)
    Fast pathway: all T frames, channel width reduced by beta_inv
    """

    def __init__(self, num_classes=3, alpha=4, beta_inv=8,
                 in_channels=1, dropout_rate=0.5):
        super(SlowFast3DResNet, self).__init__()
        self.alpha = alpha
        self.beta_inv = beta_inv

        slow_w = 64
        fast_w = slow_w // beta_inv  # 8

        # ---- Slow pathway stem ----
        # Temporal kernel=1: no temporal conv for sparse frames
        self.slow_stem = nn.Sequential(
            nn.Conv3d(in_channels, slow_w, kernel_size=(1, 7, 7),
                      stride=(1, 2, 2), padding=(0, 3, 3), bias=False),
            nn.BatchNorm3d(slow_w),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
        )

        # ---- Fast pathway stem ----
        # Temporal kernel=5: capture fast motion from dense frames
        self.fast_stem = nn.Sequential(
            nn.Conv3d(in_channels, fast_w, kernel_size=(5, 7, 7),
                      stride=(1, 2, 2), padding=(2, 3, 3), bias=False),
            nn.BatchNorm3d(fast_w),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
        )

        # ---- Lateral fusions (Fast -> Slow) ----
        self.fuse1 = FuseFastToSlow(fast_w, alpha)       # 8ch
        self.fuse2 = FuseFastToSlow(fast_w * 2, alpha)   # 16ch
        self.fuse3 = FuseFastToSlow(fast_w * 4, alpha)   # 32ch
        self.fuse4 = FuseFastToSlow(fast_w * 8, alpha)   # 64ch

        # ---- Slow pathway stages ----
        self.slow_s2 = ResStage(slow_w, 64, num_blocks=2, spatial_stride=1)
        self.slow_s3 = ResStage(64 + fast_w, 128, num_blocks=2, spatial_stride=2)       # 72 -> 128
        self.slow_s4 = ResStage(128 + fast_w * 2, 256, num_blocks=2, spatial_stride=2)  # 144 -> 256
        self.slow_s5 = ResStage(256 + fast_w * 4, 512, num_blocks=2, spatial_stride=2)  # 288 -> 512

        # ---- Fast pathway stages ----
        self.fast_s2 = ResStage(fast_w, fast_w, num_blocks=2, spatial_stride=1)
        self.fast_s3 = ResStage(fast_w, fast_w * 2, num_blocks=2, spatial_stride=2)      # 8 -> 16
        self.fast_s4 = ResStage(fast_w * 2, fast_w * 4, num_blocks=2, spatial_stride=2)  # 16 -> 32
        self.fast_s5 = ResStage(fast_w * 4, fast_w * 8, num_blocks=2, spatial_stride=2)  # 32 -> 64

        # ---- Classification head ----
        # After fuse4: slow has 512+64=576 channels
        head_dim = 512 + fast_w * 8  # 576
        self.gap = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(head_dim, num_classes)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, depth):
        """
        depth: [B, T, C, H, W]  (T=16, C=1, H=W=224)
        Returns: [B, num_classes] logits
        """
        # Reshape to [B, C, T, H, W] for 3D conv
        x = depth.permute(0, 2, 1, 3, 4).contiguous()

        # Temporal subsampling for Slow pathway
        x_slow = x[:, :, ::self.alpha, :, :]  # [B, 1, T//α, H, W]
        x_fast = x                              # [B, 1, T, H, W]

        # Stems
        x_slow = self.slow_stem(x_slow)  # [B, 64, T//α, 56, 56]
        x_fast = self.fast_stem(x_fast)  # [B, 8,  T,    56, 56]

        # Stage 2
        x_slow = self.slow_s2(x_slow)
        x_fast = self.fast_s2(x_fast)
        x_slow = self.fuse1(x_slow, x_fast)

        # Stage 3
        x_slow = self.slow_s3(x_slow)
        x_fast = self.fast_s3(x_fast)
        x_slow = self.fuse2(x_slow, x_fast)

        # Stage 4
        x_slow = self.slow_s4(x_slow)
        x_fast = self.fast_s4(x_fast)
        x_slow = self.fuse3(x_slow, x_fast)

        # Stage 5
        x_slow = self.slow_s5(x_slow)
        x_fast = self.fast_s5(x_fast)
        x_slow = self.fuse4(x_slow, x_fast)

        # Head: GAP over fused slow features
        out = self.gap(x_slow).flatten(1)  # [B, 576]
        out = self.dropout(out)
        out = self.fc(out)  # [B, num_classes]

        return out
