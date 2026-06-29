import torch
import torch.nn as nn
from .unet_tcn import UNetTCN_Last_Depth_Cls_Only

# -------------------------------------------------------------
# Facebook SlowFast Paper - ResNet3D Blocks for SLOW Branch
# -------------------------------------------------------------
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

# -------------------------------------------------------------
# Hybrid Fusion Model (Fast = V3, Slow = Facebook ResNet3D)
# -------------------------------------------------------------
class UNetTCN_SlowFast_Cls(nn.Module):
    """
    Hybrid Two-stream architecture:
    1) Fast Branch: Legacy V3 Model (UNet + 3D TCN) for fine-grained motion
    2) Slow Branch: Facebook SlowFast Paper ResNet3D for macroscopic temporal trajectories
    """
    def __init__(self, bilinear=False, tcn_blocks=(1,1,2,3,3), tcn_kernel=(3,1,1), tcn_causal=True, slow_seq_len=16, slow_feat_dim=512, **kwargs):
        super(UNetTCN_SlowFast_Cls, self).__init__()
        
        # 1. FAST BRANCH: The original V3 model (Preserved 100%)
        # It expects depth image [B, 16, 1, 224, 224] -> outputs 512-dim feature
        self.fast_branch = UNetTCN_Last_Depth_Cls_Only(
            bilinear=bilinear, tcn_blocks=tcn_blocks, tcn_kernel=tcn_kernel, tcn_causal=tcn_causal
        )
        
        # 2. SLOW BRANCH: Meta(Facebook) SlowFast ResNet3D Architecture
        # Input: [B, 1, slow_seq_len, 224, 224] (Notice the permutation required: B, C, T, H, W)
        in_channels = 1
        slow_w = 64
        
        self.slow_stem = nn.Sequential(
            nn.Conv3d(in_channels, slow_w, kernel_size=(1, 7, 7),
                      stride=(1, 2, 2), padding=(0, 3, 3), bias=False),
            nn.BatchNorm3d(slow_w),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
        )
        # ResNet-18 3D Architecture
        self.slow_res1 = ResStage(64, 64, num_blocks=2, spatial_stride=1, temporal_stride=1)
        self.slow_res2 = ResStage(64, 128, num_blocks=2, spatial_stride=2, temporal_stride=1)
        self.slow_res3 = ResStage(128, 256, num_blocks=2, spatial_stride=2, temporal_stride=1)
        self.slow_res4 = ResStage(256, 512, num_blocks=2, spatial_stride=2, temporal_stride=1)
        
        # Spatial Average Pool to keep temporal dimension alive: [B, 512, slow_seq_len, 1, 1]
        self.slow_spatial_pool = nn.AdaptiveAvgPool3d((slow_seq_len, 1, 1))
        
        # -------------------------------------------------------------
        # TCN Block (Slow) for Macro-trajectories detection
        # -------------------------------------------------------------
        self.slow_tcn = nn.Sequential(
            nn.Conv1d(512, 512, kernel_size=3, padding=2, dilation=2),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Conv1d(512, 512, kernel_size=3, padding=2, dilation=2),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1) # Final temporal pooling -> [B, 512, 1]
        )

        # 3. CAUSAL CONTEXT GATING & FUSION
        fuse_dim = 1024
        
        # Causal Reasoning Gate: Linear layer only, Sigmoid is applied in forward with temperature scaling
        self.context_gate = nn.Linear(512, 512)
        
        # Final classification head
        self.fusion_cls = nn.Sequential(
            nn.Linear(fuse_dim, 256),
            nn.Dropout(0.5),
            nn.ReLU(),
            nn.Linear(256, 3)
        )

    def forward(self, depth, depth_slow=None, get_all=False):
        """
        depth: [B, 16, 1, 224, 224] (Fast frames, Dim: B, T, C, H, W)
        depth_slow: [B, slow_seq_len, 1, 224, 224] (Slow frames, Dim: B, T, C, H, W)
        """
        if depth_slow is None:
            depth_slow = depth
            
        # 1. Fast Branch Forward (Original v3 model)
        # Fast branch expects [B, T, C, H, W]
        feat_fast = self.fast_branch(depth, return_features=True) # -> [B, 512]
        
        # 2. Slow Branch Forward (Facebook ResNet3D + TCN)
        # 3D Convs expect [B, C, T, H, W]
        x_slow = depth_slow.transpose(1, 2).contiguous() # -> [B, 1, T_slow, 224, 224]
        x_slow = self.slow_stem(x_slow)
        x_slow = self.slow_res1(x_slow)
        x_slow = self.slow_res2(x_slow)
        x_slow = self.slow_res3(x_slow)
        x_slow = self.slow_res4(x_slow)
        
        # Spatial pooling only: [B, 512, T_slow, H, W] -> [B, 512, T_slow, 1, 1]
        x_slow = self.slow_spatial_pool(x_slow)
        # Squeeze spatial dims to feed into 1D TCN: [B, 512, T_slow]
        x_slow = x_slow.squeeze(-1).squeeze(-1)
        
        # TCN processing for macro-trajectory
        x_slow = self.slow_tcn(x_slow)                   # -> [B, 512, 1]
        feat_slow = x_slow.flatten(1)                    # -> [B, 512]
        
        # 3. Causal Reasoning Logic (Removed Gating - Simple Concat)
        # Slow branch (temporal history) decides which Fast motion features are valid
        gate_logits = self.context_gate(feat_slow)                 # [B, 512]
        gate = torch.sigmoid(gate_logits)                          # Soft Sigmoid for stable gradient flow (No temperature scaling)
        # Residual Gating: Give Fast branch minimum 50% strength to survive Slow branch suppression

        # gated_fast = feat_fast * (gate + 0.5) # Element-wise soft gating
        gated_fast = feat_fast * (gate * 0.9 + 0.1)
        # gated_fast = feat_fast * gate
        
        # 4. Late Fusion & Classification (Direct Concat)
        feat_fused = torch.cat([gated_fast, feat_slow], dim=1) # [B, 1024]
        out = self.fusion_cls(feat_fused)
        
        return out

    def freeze_reconstruction(self):
        # Kept for compatibility with training scripts
        pass


class UNetTCN_SlowFast_Cls_new_01(nn.Module):
    """
    Hybrid Two-stream architecture:
    1) Fast Branch: Legacy V3 Model (UNet + 3D TCN) for fine-grained motion
    2) Slow Branch: Facebook SlowFast Paper ResNet3D for macroscopic temporal trajectories
    """
    def __init__(self, bilinear=False, tcn_blocks=(1,1,2,3,3), tcn_kernel=(3,1,1), tcn_causal=True, slow_seq_len=16, slow_feat_dim=512, **kwargs):
        super(UNetTCN_SlowFast_Cls_new_01, self).__init__()
        
        # 1. FAST BRANCH: The original V3 model (Preserved 100%)
        # It expects depth image [B, 16, 1, 224, 224] -> outputs 512-dim feature
        self.fast_branch = UNetTCN_Last_Depth_Cls_V3_Only(
            bilinear=bilinear, tcn_blocks=tcn_blocks, tcn_kernel=tcn_kernel, tcn_causal=tcn_causal
        )
        
        # 2. SLOW BRANCH: Meta(Facebook) SlowFast ResNet3D Architecture
        # Input: [B, 1, slow_seq_len, 224, 224] (Notice the permutation required: B, C, T, H, W)
        in_channels = 1
        slow_w = 64
        
        self.slow_stem = nn.Sequential(
            nn.Conv3d(in_channels, slow_w, kernel_size=(1, 7, 7),
                      stride=(1, 2, 2), padding=(0, 3, 3), bias=False),
            nn.BatchNorm3d(slow_w),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
        )
        # ResNet-18 3D Architecture
        self.slow_res1 = ResStage(64, 64, num_blocks=2, spatial_stride=1, temporal_stride=1)
        self.slow_res2 = ResStage(64, 128, num_blocks=2, spatial_stride=2, temporal_stride=1)
        self.slow_res3 = ResStage(128, 256, num_blocks=2, spatial_stride=2, temporal_stride=1)
        self.slow_res4 = ResStage(256, 512, num_blocks=2, spatial_stride=2, temporal_stride=1)
        
        # Spatial Average Pool to keep temporal dimension alive: [B, 512, slow_seq_len, 1, 1]
        self.slow_spatial_pool = nn.AdaptiveAvgPool3d((slow_seq_len, 1, 1))
        
        # -------------------------------------------------------------
        # TCN Block (Slow) for Macro-trajectories detection
        # -------------------------------------------------------------
        self.slow_tcn = nn.Sequential(
            nn.Conv1d(512, 512, kernel_size=3, padding=2, dilation=2),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Conv1d(512, 512, kernel_size=3, padding=2, dilation=2),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1) # Final temporal pooling -> [B, 512, 1]
        )

        # 3. PREDICTION-LEVEL CORRECTION
        # Fast branch: fine-grained micro-movement prediction
        self.fast_cls = nn.Linear(512, 3)
        # Slow branch: macro-trajectory context prediction (auxiliary)
        self.slow_cls = nn.Linear(512, 3)
        # Correction gate: SLOW context decides how much to correct FAST prediction
        self.correction_gate = nn.Linear(512, 3)

    def forward(self, depth, depth_slow=None, get_all=False):
        """
        depth: [B, 16, 1, 224, 224] (Fast frames, Dim: B, T, C, H, W)
        depth_slow: [B, slow_seq_len, 1, 224, 224] (Slow frames, Dim: B, T, C, H, W)

        Returns:
            out: [B, 3] final corrected logits
            slow_logits: [B, 3] slow branch auxiliary logits (for auxiliary loss during training)
        """
        if depth_slow is None:
            depth_slow = depth

        # 1. Fast Branch Forward (Original v3 model)
        # Fast branch expects [B, T, C, H, W]
        feat_fast = self.fast_branch(depth, return_features=True) # -> [B, 512]

        # 2. Slow Branch Forward (Facebook ResNet3D + TCN)
        # 3D Convs expect [B, C, T, H, W]
        x_slow = depth_slow.transpose(1, 2).contiguous() # -> [B, 1, T_slow, 224, 224]
        x_slow = self.slow_stem(x_slow)
        x_slow = self.slow_res1(x_slow)
        x_slow = self.slow_res2(x_slow)
        x_slow = self.slow_res3(x_slow)
        x_slow = self.slow_res4(x_slow)

        # Spatial pooling only: [B, 512, T_slow, H, W] -> [B, 512, T_slow, 1, 1]
        x_slow = self.slow_spatial_pool(x_slow)
        # Squeeze spatial dims to feed into 1D TCN: [B, 512, T_slow]
        x_slow = x_slow.squeeze(-1).squeeze(-1)

        # TCN processing for macro-trajectory
        x_slow = self.slow_tcn(x_slow)                   # -> [B, 512, 1]
        feat_slow = x_slow.flatten(1)                    # -> [B, 512]

        # 3. Prediction-level Correction
        # Fast: fine-grained micro-movement prediction
        fast_logits = self.fast_cls(feat_fast)                         # [B, 3]
        # Slow: macro-trajectory context prediction (auxiliary)
        slow_logits = self.slow_cls(feat_slow)                         # [B, 3]
        # Correction gate: how much SLOW context should correct FAST prediction (per class)
        correction_weight = torch.sigmoid(self.correction_gate(feat_slow))  # [B, 3]
        # SLOW context additively corrects FAST logits
        out = fast_logits + correction_weight * slow_logits            # [B, 3]

        return out, slow_logits

    def freeze_reconstruction(self):
        # Kept for compatibility with training scripts
        pass


# ---------------------------------------------------------------
# SlowBranch_3DResNet — Slow Branch Only (Standalone Classifier)
# ---------------------------------------------------------------
class SlowBranch_3DResNet(nn.Module):
    """
    SlowFast 모델의 Slow Branch만 단독으로 분리한 standalone 분류기.

    목적: "3D 시공간 인코딩 + RANSAC = 성능 향상" 가설 검증
      - Fast Branch 없이 Slow Branch (3D ResNet-18 + 1D TCN)만 사용
      - 입력: depth_slow [B, T_slow, 1, 224, 224] (8프레임, 8stride = 64프레임 윈도우)
      - 데이터 파이프라인: VIDEONet_SlowData와 동일 (depth_slow key 사용)
      
    비교 대상:
      - VIDEONet_TemporalTF: 2D ResNet18 + Temporal Transformer (프레임 독립 인코딩)
      - SlowBranch_3DResNet: 3D ResNet + TCN (공간+시간 동시 인코딩) ← 이 모델
      - SlowFast 전체: Fast + Slow (이미 RANSAC 효과 입증됨)

    예상: RANSAC > Recon (3D Conv가 RANSAC의 일관된 공간 기준을 직접 활용)
    """

    def __init__(self, slow_seq_len: int = 8):
        super().__init__()
        print(f"Using SlowBranch_3DResNet  (slow_seq_len={slow_seq_len}, 3D spatio-temporal encoding)")

        in_channels = 1
        slow_w = 64

        # ── Stem: temporal kernel=1 to keep all T frames ─────────────
        self.slow_stem = nn.Sequential(
            nn.Conv3d(in_channels, slow_w,
                      kernel_size=(1, 7, 7),
                      stride=(1, 2, 2),
                      padding=(0, 3, 3), bias=False),
            nn.BatchNorm3d(slow_w),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
        )

        # ── ResNet-18 3D stages (spatial downsampling only) ───────────
        self.slow_res1 = ResStage(64,  64,  num_blocks=2, spatial_stride=1, temporal_stride=1)
        self.slow_res2 = ResStage(64,  128, num_blocks=2, spatial_stride=2, temporal_stride=1)
        self.slow_res3 = ResStage(128, 256, num_blocks=2, spatial_stride=2, temporal_stride=1)
        self.slow_res4 = ResStage(256, 512, num_blocks=2, spatial_stride=2, temporal_stride=1)

        # ── Spatial pool: keep temporal dim alive ─────────────────────
        self.slow_spatial_pool = nn.AdaptiveAvgPool3d((slow_seq_len, 1, 1))

        # ── 1D TCN for macro-trajectory over slow frames ──────────────
        self.slow_tcn = nn.Sequential(
            nn.Conv1d(512, 512, kernel_size=3, padding=2, dilation=2),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Conv1d(512, 512, kernel_size=3, padding=2, dilation=2),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1)   # [B, 512, 1]
        )

        # ── Classification head ───────────────────────────────────────
        self.cls_head = nn.Sequential(
            nn.Linear(512, 256),
            nn.Dropout(0.3),
            nn.ReLU(inplace=True),
            nn.Linear(256, 3)
        )

    def forward(self, depth_slow: torch.Tensor) -> torch.Tensor:
        """
        depth_slow: [B, T_slow, 1, H, W]   e.g. [B, 8, 1, 224, 224]
        returns:    [B, 3]
        """
        # 3D Conv expects [B, C, T, H, W]
        x = depth_slow.transpose(1, 2).contiguous()   # [B, 1, T, H, W]

        x = self.slow_stem(x)
        x = self.slow_res1(x)
        x = self.slow_res2(x)
        x = self.slow_res3(x)
        x = self.slow_res4(x)

        x = self.slow_spatial_pool(x)          # [B, 512, T, 1, 1]
        x = x.squeeze(-1).squeeze(-1)          # [B, 512, T]

        x = self.slow_tcn(x)                   # [B, 512, 1]
        x = x.flatten(1)                       # [B, 512]

        return self.cls_head(x)                # [B, 3]

