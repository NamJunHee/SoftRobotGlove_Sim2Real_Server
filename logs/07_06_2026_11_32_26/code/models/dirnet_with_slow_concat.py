import torch
import torch.nn as nn
from .unet_tcn import UNetTCN_Last_Depth_Cls_Only

# ---------------------------------------------------------------
# Facebook SlowFast Paper - ResNet3D Blocks (copied from dirnet_with_slow.py)
# ---------------------------------------------------------------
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


# ---------------------------------------------------------------
# UNetTCN_SlowFast_Cls_Concat
# — Fast branch : UNetTCN_Last_Depth_Cls_Only  (identical to DIP-NET)
# — Slow branch : Facebook ResNet3D + 1D-TCN   (identical to DIP-NET)
# — Fusion      : Simple concat, NO gating
#
# Difference from UNetTCN_SlowFast_Cls (dirnet_with_slow.py):
#   - context_gate 제거
#   - gated_fast 제거
#   - feat_fast + feat_slow 를 그대로 concat → 분류기에 넘김
#
# 이 구조는 "두 시간 스케일 feature를 분류기가 직접 학습으로 가중치 결정"이라는
# 가장 단순하고 논리적으로 명확한 fusion 방식입니다.
# ---------------------------------------------------------------
class UNetTCN_SlowFast_Cls_Concat(nn.Module):
    """
    Hybrid Two-stream architecture — Concat-only variant:
      Fast Branch : UNetTCN_Last_Depth_Cls_Only  (micro-motion, 16 frames)
      Slow Branch : Facebook ResNet3D + 1D-TCN    (macro-trajectory, slow_seq_len frames)
      Fusion      : Direct concatenation [feat_fast | feat_slow] → MLP classifier

    No gating mechanism. The classification head directly learns to weight
    and integrate the two temporal-scale representations.
    """

    def __init__(
        self,
        bilinear: bool = False,
        tcn_blocks: tuple = (1, 1, 2, 3, 3),
        tcn_kernel: tuple = (3, 1, 1),
        tcn_causal: bool = True,
        slow_seq_len: int = 16,
        slow_feat_dim: int = 512,
        **kwargs,
    ):
        super(UNetTCN_SlowFast_Cls_Concat, self).__init__()

        # 1. FAST BRANCH: UNetTCN (micro-motion, short window)
        self.fast_branch = UNetTCN_Last_Depth_Cls_Only(
            bilinear=bilinear,
            tcn_blocks=tcn_blocks,
            tcn_kernel=tcn_kernel,
            tcn_causal=tcn_causal,
        )

        # 2. SLOW BRANCH: ResNet3D + 1D-TCN (macro-trajectory, long window)
        in_channels = 1
        slow_w = 64

        self.slow_stem = nn.Sequential(
            nn.Conv3d(in_channels, slow_w, kernel_size=(1, 7, 7),
                      stride=(1, 2, 2), padding=(0, 3, 3), bias=False),
            nn.BatchNorm3d(slow_w),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
        )
        self.slow_res1 = ResStage(64,  64,  num_blocks=2, spatial_stride=1, temporal_stride=1)
        self.slow_res2 = ResStage(64,  128, num_blocks=2, spatial_stride=2, temporal_stride=1)
        self.slow_res3 = ResStage(128, 256, num_blocks=2, spatial_stride=2, temporal_stride=1)
        self.slow_res4 = ResStage(256, 512, num_blocks=2, spatial_stride=2, temporal_stride=1)

        self.slow_spatial_pool = nn.AdaptiveAvgPool3d((slow_seq_len, 1, 1))

        self.slow_tcn = nn.Sequential(
            nn.Conv1d(512, 512, kernel_size=3, padding=2, dilation=2),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Conv1d(512, 512, kernel_size=3, padding=2, dilation=2),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1)   # [B, 512, 1]
        )

        # 3. FUSION: Simple concat → MLP (NO gating)
        # context_gate 없음. 분류기가 두 feature를 직접 통합.
        fuse_dim = 1024  # 512 (fast) + 512 (slow)
        self.fusion_cls = nn.Sequential(
            nn.Linear(fuse_dim, 256),
            nn.Dropout(0.5),
            nn.ReLU(),
            nn.Linear(256, 3)
        )

    def forward(self, depth, depth_slow=None, get_all=False):
        """
        depth      : [B, T, 1, 224, 224]       Fast frames  (B, T, C, H, W)
        depth_slow : [B, T_slow, 1, 224, 224]  Slow frames  (B, T, C, H, W)
        """
        if depth_slow is None:
            depth_slow = depth

        # 1. Fast branch
        feat_fast = self.fast_branch(depth, return_features=True)       # [B, 512]

        # 2. Slow branch
        x_slow = depth_slow.transpose(1, 2).contiguous()               # [B, 1, T_slow, H, W]
        x_slow = self.slow_stem(x_slow)
        x_slow = self.slow_res1(x_slow)
        x_slow = self.slow_res2(x_slow)
        x_slow = self.slow_res3(x_slow)
        x_slow = self.slow_res4(x_slow)
        x_slow = self.slow_spatial_pool(x_slow)                        # [B, 512, T_slow, 1, 1]
        x_slow = x_slow.squeeze(-1).squeeze(-1)                        # [B, 512, T_slow]
        x_slow = self.slow_tcn(x_slow)                                 # [B, 512, 1]
        feat_slow = x_slow.flatten(1)                                  # [B, 512]

        # 3. Direct concat (no gating)
        feat_fused = torch.cat([feat_fast, feat_slow], dim=1)          # [B, 1024]
        return self.fusion_cls(feat_fused)

    def freeze_reconstruction(self):
        pass  # Compatibility stub
