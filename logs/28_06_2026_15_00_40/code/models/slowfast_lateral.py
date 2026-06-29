import torch
import torch.nn as nn

# ---------------------------------------------------------------
# SlowFast_DualDepth
# Original SlowFast (Feichtenhofer et al., 2019) architecture
# adapted for dual-input depth data (Fast=Recon, Slow=Ransac).
#
# Key differences from dirnet_with_slow.py:
#   - Both Fast and Slow branches are built as 3D ResNets (no UNetTCN)
#   - Per-stage Lateral connections: Fast -> Slow (FuseFastToSlow)
#   - Fast stem uses temporal kernel=5 (motion-sensitive)
#   - Slow stem uses temporal kernel=1 (spatial-sensitive)
#   - Final head: GAP on fused Slow features -> Dropout -> FC(576, 3)
#
# Input:
#   depth      : [B, T, 1, 224, 224]       Fast frames  (T=16, Recon)
#   depth_slow : [B, T_slow, 1, 224, 224]  Slow frames  (T_slow=8, Ransac, stride=8)
# Output:
#   [B, 3] logits (none / grasp / release)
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


class FuseFastToSlow(nn.Module):
    """
    Lateral connection from Fast to Slow pathway.
    Temporally downsamples Fast features via stride-alpha Conv3d,
    then concatenates to Slow features (channel-wise).

    alpha: temporal stride ratio between Slow and Fast (T_slow = T_fast / alpha)
           For Fast=16, Slow=8 -> alpha=2
    fusion_kernel_t: temporal kernel size for the lateral conv
    """

    def __init__(self, fast_channels, alpha, fusion_kernel_t=5):
        super(FuseFastToSlow, self).__init__()
        self.alpha = float(alpha)
        
        stride_t = int(alpha) if alpha >= 1 else 1
        
        self.conv = nn.Conv3d(
            fast_channels, fast_channels,
            kernel_size=(fusion_kernel_t, 1, 1),
            stride=(stride_t, 1, 1),
            padding=(fusion_kernel_t // 2, 0, 0),
            bias=False
        )
        self.bn = nn.BatchNorm3d(fast_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, slow, fast):
        """
        slow: [B, C_slow, T_slow, H, W]
        fast: [B, C_fast, T_fast, H, W]
        returns: [B, C_slow + C_fast, T_slow, H, W]
        """
        import torch.nn.functional as F
        if self.alpha < 1:
            upsample_factor = int(1.0 / self.alpha)
            fast = F.interpolate(
                fast, 
                scale_factor=(upsample_factor, 1.0, 1.0), 
                mode='trilinear', 
                align_corners=False
            )
            
        fused = self.relu(self.bn(self.conv(fast)))   # [B, C_fast, T_slow, H, W]
        return torch.cat([slow, fused], dim=1)


class SlowFast_DualDepth(nn.Module):
    """
    SlowFast 3D ResNet for dual-depth intention classification.

    Architecture follows Feichtenhofer et al. (ICCV 2019) SlowFast Networks.
    Both pathways are 3D ResNet-18 style.

    Fast pathway (Recon): dense frames, thin channels (fast_w = slow_w // beta_inv)
    Slow pathway (Ransac): sparse frames, wide channels (slow_w = 64)
    Lateral connections: Fast -> Slow at every stage

    Args:
        in_channels  : depth image channels (=1 for grayscale depth)
        alpha        : temporal ratio T_fast / T_slow (T_fast=16, T_slow=8 -> alpha=2)
        beta_inv     : channel width inverse ratio slow/fast (default 8 -> fast_w = 8)
        num_classes  : output classes (default 3: none/grasp/release)
        dropout_rate : dropout before final FC
    """

    def __init__(
        self,
        in_channels: int = 1,
        alpha: int = 2,          # T_fast=16, T_slow=8 → alpha=2
        beta_inv: int = 8,       # fast_w = 64 // 8 = 8
        num_classes: int = 3,
        dropout_rate: float = 0.5,
        **kwargs,                # absorb unused config keys gracefully
    ):
        super(SlowFast_DualDepth, self).__init__()
        self.alpha = alpha

        slow_w = 64
        fast_w = slow_w // beta_inv   # 8

        # ── Slow pathway stem ──────────────────────────────────────
        # Temporal kernel=1: no temporal conv for sparse frames (spatial-sensitive)
        self.slow_stem = nn.Sequential(
            nn.Conv3d(in_channels, slow_w, kernel_size=(1, 7, 7),
                      stride=(1, 2, 2), padding=(0, 3, 3), bias=False),
            nn.BatchNorm3d(slow_w),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
        )

        # ── Fast pathway stem ──────────────────────────────────────
        # Temporal kernel=5: captures fast motion from dense frames (motion-sensitive)
        self.fast_stem = nn.Sequential(
            nn.Conv3d(in_channels, fast_w, kernel_size=(5, 7, 7),
                      stride=(1, 2, 2), padding=(2, 3, 3), bias=False),
            nn.BatchNorm3d(fast_w),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
        )

        # ── Lateral connections (Fast -> Slow) ─────────────────────
        # alpha=2: each lateral conv downsamples Fast time dim by 2
        self.fuse1 = FuseFastToSlow(fast_w,       alpha)   # 8ch   -> 8ch added to slow
        self.fuse2 = FuseFastToSlow(fast_w * 2,   alpha)   # 16ch  -> 16ch added
        self.fuse3 = FuseFastToSlow(fast_w * 4,   alpha)   # 32ch  -> 32ch added
        self.fuse4 = FuseFastToSlow(fast_w * 8,   alpha)   # 64ch  -> 64ch added

        # ── Slow pathway stages ────────────────────────────────────
        # After each lateral fusion, slow input channels increase by fast_w*multiplier
        self.slow_s2 = ResStage(slow_w,              64,  num_blocks=2, spatial_stride=1)
        self.slow_s3 = ResStage(64  + fast_w,        128, num_blocks=2, spatial_stride=2)   # 72  -> 128
        self.slow_s4 = ResStage(128 + fast_w * 2,    256, num_blocks=2, spatial_stride=2)   # 144 -> 256
        self.slow_s5 = ResStage(256 + fast_w * 4,    512, num_blocks=2, spatial_stride=2)   # 288 -> 512

        # ── Fast pathway stages ────────────────────────────────────
        self.fast_s2 = ResStage(fast_w,              fast_w,     num_blocks=2, spatial_stride=1)
        self.fast_s3 = ResStage(fast_w,              fast_w * 2, num_blocks=2, spatial_stride=2)  # 8  -> 16
        self.fast_s4 = ResStage(fast_w * 2,          fast_w * 4, num_blocks=2, spatial_stride=2)  # 16 -> 32
        self.fast_s5 = ResStage(fast_w * 4,          fast_w * 8, num_blocks=2, spatial_stride=2)  # 32 -> 64

        # ── Classification head ────────────────────────────────────
        # After fuse4: slow has 512 + fast_w*8 = 512 + 64 = 576 channels
        head_dim = 512 + fast_w * 8   # 576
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

    def forward(self, depth, depth_slow=None, get_all=False):
        """
        depth      : [B, T,      1, 224, 224]  Fast frames (T=16, Recon)
        depth_slow : [B, T_slow, 1, 224, 224]  Slow frames (T_slow=8, Ransac)

        If depth_slow is None, falls back to using depth for both pathways.
        """
        if depth_slow is None:
            depth_slow = depth

        # Reshape to [B, C, T, H, W] for 3D convolutions
        x_fast = depth.transpose(1, 2).contiguous()            # [B, 1, T,      H, W]
        x_slow = depth_slow.transpose(1, 2).contiguous()       # [B, 1, T_slow, H, W]

        # ── Stems ──────────────────────────────────────────────────
        x_slow = self.slow_stem(x_slow)   # [B, 64, T_slow, 56, 56]
        x_fast = self.fast_stem(x_fast)   # [B,  8, T,      56, 56]

        # ── Stage 2 ────────────────────────────────────────────────
        x_slow = self.slow_s2(x_slow)     # [B, 64, T_slow, 56, 56]
        x_fast = self.fast_s2(x_fast)     # [B,  8, T,      56, 56]
        x_slow = self.fuse1(x_slow, x_fast)  # [B, 72, T_slow, 56, 56]

        # ── Stage 3 ────────────────────────────────────────────────
        x_slow = self.slow_s3(x_slow)     # [B, 128, T_slow, 28, 28]
        x_fast = self.fast_s3(x_fast)     # [B,  16, T,      28, 28]
        x_slow = self.fuse2(x_slow, x_fast)  # [B, 144, T_slow, 28, 28]

        # ── Stage 4 ────────────────────────────────────────────────
        x_slow = self.slow_s4(x_slow)     # [B, 256, T_slow, 14, 14]
        x_fast = self.fast_s4(x_fast)     # [B,  32, T,      14, 14]
        x_slow = self.fuse3(x_slow, x_fast)  # [B, 288, T_slow, 14, 14]

        # ── Stage 5 ────────────────────────────────────────────────
        x_slow = self.slow_s5(x_slow)     # [B, 512, T_slow, 7, 7]
        x_fast = self.fast_s5(x_fast)     # [B,  64, T,      7, 7]
        x_slow = self.fuse4(x_slow, x_fast)  # [B, 576, T_slow, 7, 7]

        # ── Head: GAP -> Dropout -> FC ─────────────────────────────
        out = self.gap(x_slow).flatten(1)  # [B, 576]
        out = self.dropout(out)
        out = self.fc(out)                 # [B, 3]

        if get_all:
            return out, x_slow
        return out

    def freeze_reconstruction(self):
        pass   # Compatibility stub (no separate recon module)


class SlowFast_DualDepth_A4(SlowFast_DualDepth):
    """
    Original SlowFast (Feichtenhofer et al., ICCV 2019) faithful reproduction.

    alpha=4 strictly matches the paper's design principle:
      - Fast: T=16 frames, stride=1  → 16-frame temporal window
      - Slow: T=4  frames, stride=4  → 4×4=16-frame temporal window  (SAME window!)
      - alpha = T_fast / T_slow = 16 / 4 = 4  (same as paper recommendation)

    This is structurally identical to SlowFast_DualDepth except alpha=4 instead of 2.
    The key difference in the data pipeline:
      Slow_Seq_Len: 4
      Slow_Stride:  4   (so Slow covers the same 16-frame window as Fast)
    """

    def __init__(
        self,
        in_channels: int = 1,
        beta_inv: int = 8,
        num_classes: int = 3,
        dropout_rate: float = 0.5,
        **kwargs,
    ):
        # alpha=4 hardcoded to enforce the paper-faithful design
        super(SlowFast_DualDepth_A4, self).__init__(
            in_channels=in_channels,
            alpha=4,              # T_fast / T_slow = 16 / 4
            beta_inv=beta_inv,
            num_classes=num_classes,
            dropout_rate=dropout_rate,
            **kwargs,
        )

class SlowFast_DualDepth_A1(SlowFast_DualDepth):
    """
    Original SlowFast with alpha=1.
    For experimental setup where T_fast = 16, T_slow = 16 (e.g. L16S4).
    T_fast / T_slow = 16 / 16 = 1.
    """

    def __init__(
        self,
        in_channels: int = 1,
        beta_inv: int = 8,
        num_classes: int = 3,
        dropout_rate: float = 0.5,
        **kwargs,
    ):
        super(SlowFast_DualDepth_A1, self).__init__(
            in_channels=in_channels,
            alpha=1,              # T_fast / T_slow = 16 / 16
            beta_inv=beta_inv,
            num_classes=num_classes,
            dropout_rate=dropout_rate,
            **kwargs,
        )

class SlowFast_DualDepth_Concat(nn.Module):
    """
    Original SlowFast architecture modified for Late-Fusion (No Lateral Connections).
    Both Fast and Slow branches are ResNet3D, but they execute completely independently.
    They are concatenated at the very end (Late-Fusion).
    This structural design allows perfect asynchronous execution (Fast branch doesn't wait for Slow branch).
    """
    def __init__(
        self,
        in_channels: int = 1,
        beta_inv: int = 8,
        num_classes: int = 3,
        dropout_rate: float = 0.5,
        **kwargs,
    ):
        super(SlowFast_DualDepth_Concat, self).__init__()

        fast_w = 64 // beta_inv  # e.g., 64 // 8 = 8
        slow_w = 64

        self.slow_stem = nn.Sequential(
            nn.Conv3d(in_channels, slow_w, kernel_size=(1, 7, 7),
                      stride=(1, 2, 2), padding=(0, 3, 3), bias=False),
            nn.BatchNorm3d(slow_w),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
        )

        self.fast_stem = nn.Sequential(
            nn.Conv3d(in_channels, fast_w, kernel_size=(5, 7, 7),
                      stride=(1, 2, 2), padding=(2, 3, 3), bias=False),
            nn.BatchNorm3d(fast_w),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
        )

        # Slow pathway stages (No lateral connections)
        self.slow_s2 = ResStage(slow_w, 64,  num_blocks=2, spatial_stride=1)
        self.slow_s3 = ResStage(64,     128, num_blocks=2, spatial_stride=2)
        self.slow_s4 = ResStage(128,    256, num_blocks=2, spatial_stride=2)
        self.slow_s5 = ResStage(256,    512, num_blocks=2, spatial_stride=2)

        # Fast pathway stages
        self.fast_s2 = ResStage(fast_w,     fast_w,     num_blocks=2, spatial_stride=1)
        self.fast_s3 = ResStage(fast_w,     fast_w * 2, num_blocks=2, spatial_stride=2)
        self.fast_s4 = ResStage(fast_w * 2, fast_w * 4, num_blocks=2, spatial_stride=2)
        self.fast_s5 = ResStage(fast_w * 4, fast_w * 8, num_blocks=2, spatial_stride=2)

        head_dim = 512 + fast_w * 8  # 512 + 64 = 576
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

    def forward(self, depth, depth_slow=None, get_all=False):
        if depth_slow is None:
            depth_slow = depth

        x_fast = depth.transpose(1, 2).contiguous()
        x_slow = depth_slow.transpose(1, 2).contiguous()

        x_slow = self.slow_stem(x_slow)
        x_fast = self.fast_stem(x_fast)

        x_slow = self.slow_s2(x_slow)
        x_fast = self.fast_s2(x_fast)

        x_slow = self.slow_s3(x_slow)
        x_fast = self.fast_s3(x_fast)

        x_slow = self.slow_s4(x_slow)
        x_fast = self.fast_s4(x_fast)

        x_slow = self.slow_s5(x_slow)
        x_fast = self.fast_s5(x_fast)

        out_slow = self.gap(x_slow).flatten(1)
        out_fast = self.gap(x_fast).flatten(1)

        # Late Fusion
        out = torch.cat([out_slow, out_fast], dim=1)
        out = self.dropout(out)
        out = self.fc(out)

        return out

    def freeze_reconstruction(self):
        pass

class SlowFast_DualDepth_TrueOriginal(nn.Module):
    """
    The True Original SlowFast architecture exactly as described in the Facebook ICCV 2019 paper.
    It includes both the intermediate lateral connections (Fast -> Slow) AND
    the final concatenation of the Global Average Pooled features from both branches.
    """
    def __init__(
        self,
        in_channels: int = 1,
        alpha: int = 2,
        beta_inv: int = 8,
        num_classes: int = 3,
        dropout_rate: float = 0.5,
        **kwargs,
    ):
        super(SlowFast_DualDepth_TrueOriginal, self).__init__()

        fast_w = 64 // beta_inv  # e.g., 64 // 8 = 8
        slow_w = 64

        self.slow_stem = nn.Sequential(
            nn.Conv3d(in_channels, slow_w, kernel_size=(1, 7, 7),
                      stride=(1, 2, 2), padding=(0, 3, 3), bias=False),
            nn.BatchNorm3d(slow_w),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
        )

        self.fast_stem = nn.Sequential(
            nn.Conv3d(in_channels, fast_w, kernel_size=(5, 7, 7),
                      stride=(1, 2, 2), padding=(2, 3, 3), bias=False),
            nn.BatchNorm3d(fast_w),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
        )

        # Lateral connections (Fast -> Slow)
        self.fuse1 = FuseFastToSlow(fast_w,       alpha)   # 8ch   -> 8ch added to slow
        self.fuse2 = FuseFastToSlow(fast_w * 2,   alpha)   # 16ch  -> 16ch added
        self.fuse3 = FuseFastToSlow(fast_w * 4,   alpha)   # 32ch  -> 32ch added
        self.fuse4 = FuseFastToSlow(fast_w * 8,   alpha)   # 64ch  -> 64ch added

        # Slow pathway stages
        self.slow_s2 = ResStage(slow_w,              64,  num_blocks=2, spatial_stride=1)
        self.slow_s3 = ResStage(64  + fast_w,        128, num_blocks=2, spatial_stride=2)
        self.slow_s4 = ResStage(128 + fast_w * 2,    256, num_blocks=2, spatial_stride=2)
        self.slow_s5 = ResStage(256 + fast_w * 4,    512, num_blocks=2, spatial_stride=2)

        # Fast pathway stages
        self.fast_s2 = ResStage(fast_w,              fast_w,     num_blocks=2, spatial_stride=1)
        self.fast_s3 = ResStage(fast_w,              fast_w * 2, num_blocks=2, spatial_stride=2)
        self.fast_s4 = ResStage(fast_w * 2,          fast_w * 4, num_blocks=2, spatial_stride=2)
        self.fast_s5 = ResStage(fast_w * 4,          fast_w * 8, num_blocks=2, spatial_stride=2)

        # Classification head: Concat GAP of both pathways
        # slow ends with 512 + fast_w*8 = 576 channels. fast ends with fast_w*8 = 64 channels.
        # Total head dim = 576 + 64 = 640
        head_dim = 512 + fast_w * 8 + fast_w * 8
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

    def forward(self, depth, depth_slow=None, get_all=False):
        if depth_slow is None:
            depth_slow = depth

        x_fast = depth.transpose(1, 2).contiguous()
        x_slow = depth_slow.transpose(1, 2).contiguous()

        x_slow = self.slow_stem(x_slow)
        x_fast = self.fast_stem(x_fast)

        x_slow = self.slow_s2(x_slow)
        x_fast = self.fast_s2(x_fast)
        x_slow = self.fuse1(x_slow, x_fast)

        x_slow = self.slow_s3(x_slow)
        x_fast = self.fast_s3(x_fast)
        x_slow = self.fuse2(x_slow, x_fast)

        x_slow = self.slow_s4(x_slow)
        x_fast = self.fast_s4(x_fast)
        x_slow = self.fuse3(x_slow, x_fast)

        x_slow = self.slow_s5(x_slow)
        x_fast = self.fast_s5(x_fast)
        x_slow = self.fuse4(x_slow, x_fast)

        out_slow = self.gap(x_slow).flatten(1)  # [B, 576]
        out_fast = self.gap(x_fast).flatten(1)  # [B, 64]

        # True Original: Concatenate the features of both branches
        out = torch.cat([out_slow, out_fast], dim=1)  # [B, 640]
        out = self.dropout(out)
        out = self.fc(out)

        if get_all:
            return out, x_slow, x_fast
        return out

    def freeze_reconstruction(self):
        pass

class SlowFast_DualDepth_TrueOriginal_A1(SlowFast_DualDepth_TrueOriginal):
    """
    TrueOriginal SlowFast architecture with alpha=1.
    For L16S4 configurations where T_fast=16 and T_slow=16.
    """
    def __init__(
        self,
        in_channels: int = 1,
        beta_inv: int = 8,
        num_classes: int = 3,
        dropout_rate: float = 0.5,
        **kwargs,
    ):
        super(SlowFast_DualDepth_TrueOriginal_A1, self).__init__(
            in_channels=in_channels,
            alpha=1,              # T_fast / T_slow = 16 / 16
            beta_inv=beta_inv,
            num_classes=num_classes,
            dropout_rate=dropout_rate,
            **kwargs,
        )

class SlowFast_DualDepth_TrueOriginal_A16(SlowFast_DualDepth_TrueOriginal):
    """
    TrueOriginal SlowFast architecture with alpha=16.
    For L2S32 configurations where T_fast=32 and T_slow=2.
    """
    def __init__(
        self,
        in_channels: int = 1,
        beta_inv: int = 8,
        num_classes: int = 3,
        dropout_rate: float = 0.5,
        **kwargs,
    ):
        super(SlowFast_DualDepth_TrueOriginal_A16, self).__init__(
            in_channels=in_channels,
            alpha=16,             # T_fast / T_slow = 32 / 2 = 16
            beta_inv=beta_inv,
            num_classes=num_classes,
            dropout_rate=dropout_rate,
            **kwargs,
        )

class SlowFast_DualDepth_TrueOriginal_A8(SlowFast_DualDepth_TrueOriginal):
    """
    TrueOriginal SlowFast architecture with alpha=8.
    For L4S32 configurations where T_fast=32 and T_slow=4.
    """
    def __init__(
        self,
        in_channels: int = 1,
        beta_inv: int = 8,
        num_classes: int = 3,
        dropout_rate: float = 0.5,
        **kwargs,
    ):
        super(SlowFast_DualDepth_TrueOriginal_A8, self).__init__(
            in_channels=in_channels,
            alpha=8,              # T_fast / T_slow = 32 / 4 = 8
            beta_inv=beta_inv,
            num_classes=num_classes,
            dropout_rate=dropout_rate,
            **kwargs,
        )

class SlowFast_DualDepth_TrueOriginal_A4(SlowFast_DualDepth_TrueOriginal):
    """
    TrueOriginal SlowFast architecture with alpha=4.
    For L4S32 configurations where T_fast=16 and T_slow=4.
    """
    def __init__(
        self,
        in_channels: int = 1,
        beta_inv: int = 8,
        num_classes: int = 3,
        dropout_rate: float = 0.5,
        **kwargs,
    ):
        super(SlowFast_DualDepth_TrueOriginal_A4, self).__init__(
            in_channels=in_channels,
            alpha=4,              # T_fast / T_slow = 16 / 4 = 4
            beta_inv=beta_inv,
            num_classes=num_classes,
            dropout_rate=dropout_rate,
            **kwargs,
        )

class SlowFast_DualDepth_TrueOriginal_U4(SlowFast_DualDepth_TrueOriginal):
    """
    Custom SlowFast architecture with alpha=0.25 (Upsampling by 4x).
    For L16S4 configurations where T_fast=4 and T_slow=16.
    """
    def __init__(
        self,
        in_channels: int = 1,
        beta_inv: int = 8,
        num_classes: int = 3,
        dropout_rate: float = 0.5,
        **kwargs,
    ):
        super(SlowFast_DualDepth_TrueOriginal_U4, self).__init__(
            in_channels=in_channels,
            alpha=0.25,           # T_fast / T_slow = 4 / 16 = 0.25
            beta_inv=beta_inv,
            num_classes=num_classes,
            dropout_rate=dropout_rate,
            **kwargs,
        )

class SlowFast_DualDepth_TrueOriginal_U16(SlowFast_DualDepth_TrueOriginal):
    """
    Custom SlowFast architecture with alpha=0.0625 (Upsampling by 16x).
    For L32S2 configurations where T_fast=2 and T_slow=32.
    """
    def __init__(
        self,
        in_channels: int = 1,
        beta_inv: int = 8,
        num_classes: int = 3,
        dropout_rate: float = 0.5,
        **kwargs,
    ):
        super(SlowFast_DualDepth_TrueOriginal_U16, self).__init__(
            in_channels=in_channels,
            alpha=0.0625,         # T_fast / T_slow = 2 / 32 = 0.0625
            beta_inv=beta_inv,
            num_classes=num_classes,
            dropout_rate=dropout_rate,
            **kwargs,
        )

class SlowFast_SlowBranchOnly_TrueOriginal(nn.Module):
    """
    TrueOriginal SlowFast architecture (Facebook ICCV 2019) BUT Slow branch ONLY.
    No lateral connections, no Fast branch.
    Input: depth_slow [B, T_slow, 1, 224, 224]
    """
    def __init__(self, in_channels: int = 1, num_classes: int = 3, dropout_rate: float = 0.5, **kwargs):
        super(SlowFast_SlowBranchOnly_TrueOriginal, self).__init__()
        slow_w = 64
        self.slow_stem = nn.Sequential(
            nn.Conv3d(in_channels, slow_w, kernel_size=(1, 7, 7),
                      stride=(1, 2, 2), padding=(0, 3, 3), bias=False),
            nn.BatchNorm3d(slow_w),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
        )
        self.slow_s2 = ResStage(slow_w, 64,  num_blocks=2, spatial_stride=1)
        self.slow_s3 = ResStage(64,     128, num_blocks=2, spatial_stride=2)
        self.slow_s4 = ResStage(128,    256, num_blocks=2, spatial_stride=2)
        self.slow_s5 = ResStage(256,    512, num_blocks=2, spatial_stride=2)

        self.gap = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(512, num_classes)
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

    def forward(self, depth, depth_slow=None, get_all=False):
        if depth_slow is None:
            depth_slow = depth
        x_slow = depth_slow.transpose(1, 2).contiguous()
        x_slow = self.slow_stem(x_slow)
        x_slow = self.slow_s2(x_slow)
        x_slow = self.slow_s3(x_slow)
        x_slow = self.slow_s4(x_slow)
        x_slow = self.slow_s5(x_slow)
        out = self.gap(x_slow).flatten(1)
        out = self.dropout(out)
        out = self.fc(out)
        return out

    def freeze_reconstruction(self):
        pass

class SlowFast_FastBranchOnly_TrueOriginal(nn.Module):
    """
    TrueOriginal SlowFast architecture (Facebook ICCV 2019) BUT Fast branch ONLY.
    No lateral connections, no Slow branch.
    Input: depth [B, T_fast, 1, 224, 224]
    """
    def __init__(self, in_channels: int = 1, beta_inv: int = 8, num_classes: int = 3, dropout_rate: float = 0.5, **kwargs):
        super(SlowFast_FastBranchOnly_TrueOriginal, self).__init__()
        fast_w = 64 // beta_inv
        
        self.fast_stem = nn.Sequential(
            nn.Conv3d(in_channels, fast_w, kernel_size=(5, 7, 7),
                      stride=(1, 2, 2), padding=(2, 3, 3), bias=False),
            nn.BatchNorm3d(fast_w),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
        )
        self.fast_s2 = ResStage(fast_w,     fast_w,     num_blocks=2, spatial_stride=1)
        self.fast_s3 = ResStage(fast_w,     fast_w * 2, num_blocks=2, spatial_stride=2)
        self.fast_s4 = ResStage(fast_w * 2, fast_w * 4, num_blocks=2, spatial_stride=2)
        self.fast_s5 = ResStage(fast_w * 4, fast_w * 8, num_blocks=2, spatial_stride=2)

        self.gap = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(fast_w * 8, num_classes)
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

    def forward(self, depth, depth_slow=None, get_all=False):
        x_fast = depth.transpose(1, 2).contiguous()
        x_fast = self.fast_stem(x_fast)
        x_fast = self.fast_s2(x_fast)
        x_fast = self.fast_s3(x_fast)
        x_fast = self.fast_s4(x_fast)
        x_fast = self.fast_s5(x_fast)
        out = self.gap(x_fast).flatten(1)
        out = self.dropout(out)
        out = self.fc(out)
        return out

    def freeze_reconstruction(self):
        pass

# ==============================================================================
# TRUE ORIGINAL RESNET-50 SLOWFAST (Facebook ICCV 2019 Exact Architecture)
# ==============================================================================

class Bottleneck3D(nn.Module):
    expansion = 4

    def __init__(self, in_planes, planes, spatial_stride=1, temporal_stride=1, downsample=None):
        super(Bottleneck3D, self).__init__()
        self.conv1 = nn.Conv3d(in_planes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm3d(planes)
        self.conv2 = nn.Conv3d(
            planes, planes, kernel_size=3,
            stride=(temporal_stride, spatial_stride, spatial_stride),
            padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm3d(planes)
        self.conv3 = nn.Conv3d(planes, planes * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm3d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        out = self.relu(out)
        return out


class ResStage_Bottleneck(nn.Module):
    def __init__(self, in_planes, planes, num_blocks, spatial_stride=1, temporal_stride=1):
        super(ResStage_Bottleneck, self).__init__()
        downsample = None
        if spatial_stride != 1 or temporal_stride != 1 or in_planes != planes * Bottleneck3D.expansion:
            downsample = nn.Sequential(
                nn.Conv3d(in_planes, planes * Bottleneck3D.expansion, kernel_size=1,
                          stride=(temporal_stride, spatial_stride, spatial_stride), bias=False),
                nn.BatchNorm3d(planes * Bottleneck3D.expansion)
            )
        layers = [Bottleneck3D(in_planes, planes, spatial_stride, temporal_stride, downsample)]
        in_planes = planes * Bottleneck3D.expansion
        for _ in range(1, num_blocks):
            layers.append(Bottleneck3D(in_planes, planes))
        self.blocks = nn.Sequential(*layers)

    def forward(self, x):
        return self.blocks(x)


class SlowFast_ResNet50_TrueOriginal(nn.Module):
    """
    100% Exact ResNet-50 SlowFast (Facebook ICCV 2019)
    - Uses Bottleneck blocks [3, 4, 6, 3]
    - Lateral fusion at Stem, res2, res3, res4 (Not res5!)
    - Final GAP and Concat of both pathways
    """
    def __init__(self, in_channels=1, alpha=2, beta_inv=8, num_classes=3, dropout_rate=0.5, **kwargs):
        super(SlowFast_ResNet50_TrueOriginal, self).__init__()

        fast_w = 64 // beta_inv  # 8
        slow_w = 64

        # Stems
        self.slow_stem = nn.Sequential(
            nn.Conv3d(in_channels, slow_w, kernel_size=(1, 7, 7),
                      stride=(1, 2, 2), padding=(0, 3, 3), bias=False),
            nn.BatchNorm3d(slow_w),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
        )
        self.fast_stem = nn.Sequential(
            nn.Conv3d(in_channels, fast_w, kernel_size=(5, 7, 7),
                      stride=(1, 2, 2), padding=(2, 3, 3), bias=False),
            nn.BatchNorm3d(fast_w),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
        )

        # Lateral connections (Facebook: after pool1, res2, res3, res4)
        self.fuse1 = FuseFastToSlow(fast_w,       alpha)  # stem -> slow_stem
        self.fuse2 = FuseFastToSlow(fast_w * 4,   alpha)  # fast_s2 -> slow_s2 (fast_w*expansion)
        self.fuse3 = FuseFastToSlow(fast_w * 8,   alpha)  # fast_s3 -> slow_s3
        self.fuse4 = FuseFastToSlow(fast_w * 16,  alpha)  # fast_s4 -> slow_s4

        # ResNet-50 Stages [3, 4, 6, 3]
        self.slow_s2 = ResStage_Bottleneck(slow_w + fast_w,       64,  3, spatial_stride=1)
        self.slow_s3 = ResStage_Bottleneck(256 + fast_w * 4,      128, 4, spatial_stride=2)
        self.slow_s4 = ResStage_Bottleneck(512 + fast_w * 8,      256, 6, spatial_stride=2)
        self.slow_s5 = ResStage_Bottleneck(1024 + fast_w * 16,    512, 3, spatial_stride=2)

        self.fast_s2 = ResStage_Bottleneck(fast_w,                fast_w,     3, spatial_stride=1)
        self.fast_s3 = ResStage_Bottleneck(fast_w * 4,            fast_w * 2, 4, spatial_stride=2)
        self.fast_s4 = ResStage_Bottleneck(fast_w * 8,            fast_w * 4, 6, spatial_stride=2)
        self.fast_s5 = ResStage_Bottleneck(fast_w * 16,           fast_w * 8, 3, spatial_stride=2)

        # Final Classifier
        # slow_s5 ends with 512 * 4 = 2048. fast_s5 ends with fast_w * 8 * 4 = 8 * 32 = 256.
        head_dim = 2048 + 256  # 2304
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

    def forward(self, depth, depth_slow=None, get_all=False):
        if depth_slow is None: depth_slow = depth

        x_fast = depth.transpose(1, 2).contiguous()
        x_slow = depth_slow.transpose(1, 2).contiguous()

        # Stem & Fuse 1
        x_slow = self.slow_stem(x_slow)
        x_fast = self.fast_stem(x_fast)
        x_slow = self.fuse1(x_slow, x_fast)

        # Stage 2 & Fuse 2
        x_slow = self.slow_s2(x_slow)
        x_fast = self.fast_s2(x_fast)
        x_slow = self.fuse2(x_slow, x_fast)

        # Stage 3 & Fuse 3
        x_slow = self.slow_s3(x_slow)
        x_fast = self.fast_s3(x_fast)
        x_slow = self.fuse3(x_slow, x_fast)

        # Stage 4 & Fuse 4
        x_slow = self.slow_s4(x_slow)
        x_fast = self.fast_s4(x_fast)
        x_slow = self.fuse4(x_slow, x_fast)

        # Stage 5 (NO fusion here in Facebook's original!)
        x_slow = self.slow_s5(x_slow)
        x_fast = self.fast_s5(x_fast)

        # Final GAP & Concat
        out_slow = self.gap(x_slow).flatten(1)  # [B, 2048]
        out_fast = self.gap(x_fast).flatten(1)  # [B, 256]

        out = torch.cat([out_slow, out_fast], dim=1)  # [B, 2304]
        out = self.dropout(out)
        out = self.fc(out)

        return out

    def freeze_reconstruction(self):
        pass
