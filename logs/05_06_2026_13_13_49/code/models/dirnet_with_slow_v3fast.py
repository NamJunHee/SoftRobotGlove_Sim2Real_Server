import torch
import torch.nn as nn
from .unet_tcn import UNetTCN_Last_Depth_Cls_V3_Only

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
# UNetTCN_SlowFast_Cls_V3Fast
# — Fast branch : UNetTCN_Last_Depth_Cls_V3_Only (SE-Attention, DIR-NET variant)
# — Slow branch : Facebook ResNet3D + 1D-TCN (identical to UNetTCN_SlowFast_Cls)
# ---------------------------------------------------------------
class UNetTCN_SlowFast_Cls_V3Fast(nn.Module):
    """
    Hybrid Two-stream architecture — V3Fast variant:
      Fast Branch : UNetTCN_Last_Depth_Cls_V3_Only  (SE-Attention, depth-only UNet+TCN)
      Slow Branch : Facebook SlowFast ResNet3D + 1D-TCN  (macro trajectory)

    The only difference from UNetTCN_SlowFast_Cls (dirnet_with_slow.py) is that
    the fast branch uses V3_Only (with SE channel attention on the classification head)
    instead of the plain Cls_Only.  All other architecture and fusion logic are identical.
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
        super(UNetTCN_SlowFast_Cls_V3Fast, self).__init__()

        # 1. FAST BRANCH: DIR-NET V3 model (SE-Attention enhanced)
        #    Expects depth [B, 16, 1, 224, 224] → returns 512-dim feature
        self.fast_branch = UNetTCN_Last_Depth_Cls_V3_Only(
            bilinear=bilinear,
            tcn_blocks=tcn_blocks,
            tcn_kernel=tcn_kernel,
            tcn_causal=tcn_causal,
        )

        # 2. SLOW BRANCH: Meta(Facebook) SlowFast ResNet3D Architecture
        #    Input: [B, 1, slow_seq_len, 224, 224]  (B, C, T, H, W)
        in_channels = 1
        slow_w = 64

        self.slow_stem = nn.Sequential(
            nn.Conv3d(in_channels, slow_w, kernel_size=(1, 7, 7),
                      stride=(1, 2, 2), padding=(0, 3, 3), bias=False),
            nn.BatchNorm3d(slow_w),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
        )
        # ResNet-18 3D stages
        self.slow_res1 = ResStage(64,  64,  num_blocks=2, spatial_stride=1, temporal_stride=1)
        self.slow_res2 = ResStage(64,  128, num_blocks=2, spatial_stride=2, temporal_stride=1)
        self.slow_res3 = ResStage(128, 256, num_blocks=2, spatial_stride=2, temporal_stride=1)
        self.slow_res4 = ResStage(256, 512, num_blocks=2, spatial_stride=2, temporal_stride=1)

        # Spatial pool (keep temporal dim alive): [B, 512, T_slow, H, W] → [B, 512, T_slow, 1, 1]
        self.slow_spatial_pool = nn.AdaptiveAvgPool3d((slow_seq_len, 1, 1))

        # 1D TCN for macro-trajectory
        self.slow_tcn = nn.Sequential(
            nn.Conv1d(512, 512, kernel_size=3, padding=2, dilation=2),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Conv1d(512, 512, kernel_size=3, padding=2, dilation=2),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1)   # [B, 512, 1]
        )

        # 3. CAUSAL CONTEXT GATING & FUSION (identical to UNetTCN_SlowFast_Cls)
        fuse_dim = 1024
        self.context_gate = nn.Linear(512, 512)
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

        # 1. Fast branch (V3_Only with SE attention)
        feat_fast = self.fast_branch(depth, return_features=True)   # [B, 512]

        # 2. Slow branch (ResNet3D + TCN)
        x_slow = depth_slow.transpose(1, 2).contiguous()           # [B, 1, T_slow, H, W]
        x_slow = self.slow_stem(x_slow)
        x_slow = self.slow_res1(x_slow)
        x_slow = self.slow_res2(x_slow)
        x_slow = self.slow_res3(x_slow)
        x_slow = self.slow_res4(x_slow)
        x_slow = self.slow_spatial_pool(x_slow)                    # [B, 512, T_slow, 1, 1]
        x_slow = x_slow.squeeze(-1).squeeze(-1)                    # [B, 512, T_slow]
        x_slow = self.slow_tcn(x_slow)                             # [B, 512, 1]
        feat_slow = x_slow.flatten(1)                              # [B, 512]

        # 3. Causal gating (Slow context gates Fast features)
        gate_logits = self.context_gate(feat_slow)                 # [B, 512]
        gate        = torch.sigmoid(gate_logits)
        gated_fast  = feat_fast * (gate * 0.9 + 0.1)

        # 4. Late fusion & classification
        feat_fused = torch.cat([gated_fast, feat_slow], dim=1)     # [B, 1024]
        return self.fusion_cls(feat_fused)

    def freeze_reconstruction(self):
        pass  # Kept for compatibility with training scripts
