import torch.nn as nn
import torch
import torch.nn.functional as F
from .unet_modules import *
from .TCN import TemporalTCN
from .CrossAttention import CrossAttention
from .videonet import VIDEONet

# Reconstructs Last Depth of the Sequence
class UNetTCN_Last_Depth(nn.Module):
    def __init__(self, bilinear=False, tcn_blocks=(1,1,2,3,3), tcn_kernel=(3,1,1), tcn_causal=True):
        super(UNetTCN_Last_Depth, self).__init__()
        self.bilinear = bilinear

        self.conv1_rgb = conv_bn_relu(3, 24, kernel=3, stride=1, padding=1,  bn=False)
        self.conv1_depth = conv_bn_relu(1, 8, kernel=3, stride=1, padding=1,  bn=False)
        self.inc = DoubleConv(32, 32)
        self.down1 = Down(32, 64)
        self.down2 = Down(64, 128)
        self.down3 = Down(128, 256)
        factor = 2 if bilinear else 1
        self.down4 = Down(256, 512 // factor)

        C1, C2, C3, C4, C5 = 32, 64, 128, 256, 512 // factor

        # Temporal TCN at bottleneck (time-only conv)
        self.tcn1 = TemporalTCN(C=C1, blocks=tcn_blocks[0], k_t=tcn_kernel[0], k_h=tcn_kernel[1], k_w=tcn_kernel[2], causal=tcn_causal)
        self.tcn2 = TemporalTCN(C=C2, blocks=tcn_blocks[1], k_t=tcn_kernel[0], k_h=tcn_kernel[1], k_w=tcn_kernel[2], causal=tcn_causal)
        self.tcn3 = TemporalTCN(C=C3, blocks=tcn_blocks[2], k_t=tcn_kernel[0], k_h=tcn_kernel[1], k_w=tcn_kernel[2], causal=tcn_causal)
        self.tcn4 = TemporalTCN(C=C4, blocks=tcn_blocks[3], k_t=tcn_kernel[0], k_h=tcn_kernel[1], k_w=tcn_kernel[2], causal=tcn_causal)
        self.tcn5 = TemporalTCN(C=C5, blocks=tcn_blocks[4], k_t=tcn_kernel[0], k_h=tcn_kernel[1], k_w=tcn_kernel[2], causal=tcn_causal)
        
        self.up1 = Up(512 // factor, 256 // factor, bilinear)
        self.up2 = Up(256 // factor, 128 // factor, bilinear)
        self.up3 = Up(128 // factor, 64 // factor, bilinear)
        self.up4 = Up(64 // factor, 32, bilinear)
        self.outc = OutConv(32, 1)

        self.gap = nn.AdaptiveAvgPool2d((1, 1))

        self.cls_down1_intention = Down_Add(32, 64)
        self.cls_down2_intention = Down_Add(64, 128)
        self.cls_down3_intention = Down_Add(128, 256)
        self.cls_down4_intention = Down_Add(256, 512)

        cls_in_dim = 512

        self.cls = nn.Sequential(nn.Linear(cls_in_dim, 256),
                                nn.Dropout(0.5),
                                nn.ReLU(),
                                nn.Linear(256, 3))

    def forward(self, rgb, depth):
        """
        rgb:   [B, T, 3, H, W]
        depth: [B, T, 1, H, W]
        """
        B, T, C_r, H, W = rgb.size()
        _, _, C_d, _, _ = depth.size()
        
        # flatten temporal dimension for each modality
        rgb_in   = rgb.view(B * T, C_r, H, W)
        depth_in = depth.view(B * T, C_d, H, W)

        rgb_feat = self.conv1_rgb(rgb_in)
        depth_feat = self.conv1_depth(depth_in)

        c_in = torch.cat((rgb_feat, depth_feat), dim=1)

        x1 = self.inc(c_in)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        # Reshape to sequences for temporal processing: [B, C, T, Hs, Ws]
        def to_seq(x, C, Hs, Ws):
            return x.view(B, T, C, Hs, Ws).permute(0, 2, 1, 3, 4).contiguous()
        
        C1, C2, C3, C4, C5 = x1.size(1), x2.size(1), x3.size(1), x4.size(1), x5.size(1)
        H1, W1 = x1.size(2), x1.size(3)
        H2, W2 = x2.size(2), x2.size(3)
        H3, W3 = x3.size(2), x3.size(3)
        H4, W4 = x4.size(2), x4.size(3)
        H5, W5 = x5.size(2), x5.size(3)

        # Only TCN on bottleneck (fast and sufficient); causal by default
        x1_seq = to_seq(x1, C1, H1, W1)     # [B, C1, T, 224, 224]
        x1_seq = self.tcn1(x1_seq)          # [B, C1, T, 224, 224]
        x2_seq = to_seq(x2, C2, H2, W2)     # [B, C2, T, 112, 112]
        x2_seq = self.tcn2(x2_seq)          # [B, C2, T, 112, 112]
        x3_seq = to_seq(x3, C3, H3, W3)     # [B, C3, T, 56, 56]
        x3_seq = self.tcn3(x3_seq)          # [B, C3, T, 56, 56]
        x4_seq = to_seq(x4, C4, H4, W4)     # [B, C4, T, 28, 28]
        x4_seq = self.tcn4(x4_seq)          # [B, C4, T, 28, 28]
        x5_seq = to_seq(x5, C5, H5, W5)     # [B, C5, T, 14, 14]
        x5_seq = self.tcn5(x5_seq)          # [B, C5, T, 14, 14]

        # Decode each time step independently (treat time as batch)
        def grab_last_feature(x):
            last_feature = x[:,:,-1,:,:]
            return last_feature
            
        x5_t = grab_last_feature(x5_seq)    # [B, C5, 14, 14]
        x4_t = grab_last_feature(x4_seq)    # [B, C4, 28, 28]
        x3_t = grab_last_feature(x3_seq)    # [B, C3, 56, 56]
        x2_t = grab_last_feature(x2_seq)    # [B, C2, 112, 112]
        x1_t = grab_last_feature(x1_seq)    # [B, C1, 224, 224]

        y = self.up1(x5_t, x4_t)
        y = self.up2(y,    x3_t)
        y = self.up3(y,    x2_t)
        y = self.up4(y,    x1_t)

        pred_initial = self.outc(y)                 # [B*T, 1, H, W]
        pred = pred_initial # full sequence output

        # keep your existing API (confidence placeholders)
        conf_depth    = torch.zeros_like(pred)
        conf_initial  = torch.ones_like(pred)

        return pred, pred_initial, conf_depth, conf_initial

# Utilizing Cross Attention For Early Fusion
class UNetTCN_Last_Depth_CA_Swin(nn.Module):
    def __init__(self, bilinear=False, tcn_blocks=(1,1,2,3,3), tcn_kernel=(3,1,1), tcn_causal=True):
        super(UNetTCN_Last_Depth_CA_Swin, self).__init__()
        self.bilinear = bilinear

        self.conv1_rgb = conv_bn_relu(3, 24, kernel=3, stride=1, padding=1,  bn=False)
        self.conv1_depth = conv_bn_relu(1, 8, kernel=3, stride=1, padding=1,  bn=False)

        self.inc_depth = DoubleConv(8, 32)
        self.down1_depth = Down(32, 64)
        self.down2_depth = Down(64, 128)
        self.down3_depth = Down(128, 256)
        factor = 2 if bilinear else 1
        self.down4_depth = Down(256, 512 // factor)

        self.inc_rgb = DoubleConv(24, 32)
        self.down1_rgb = Down(32, 64)
        self.down2_rgb = Down(64, 128)
        self.down3_rgb = Down(128, 256)
        factor = 2 if bilinear else 1
        self.down4_rgb = Down(256, 512 // factor)

        C1, C2, C3, C4, C5 = 32, 64, 128, 256, 512 // factor

        # ---- Swin-style cross-attention at each scale ----
        # choose num_heads reasonably small; e.g. C//16 (at least 1)
        def heads(C): return max(1, C // 16)

        # self.ca1 = CrossAttention(in_channel=C1, depth=1, num_heads=heads(C1))
        # self.ca2 = CrossAttention(in_channel=C2, depth=1, num_heads=heads(C2))
        # self.ca3 = CrossAttention(in_channel=C3, depth=1, num_heads=heads(C3))
        self.ca4 = CrossAttention(in_channel=C4, depth=1, num_heads=heads(C4))
        self.ca5 = CrossAttention(in_channel=C5, depth=1, num_heads=heads(C5))

        self.fuse1 = nn.Conv2d(C1*2, C1, kernel_size=1)
        self.fuse2 = nn.Conv2d(C2*2, C2, kernel_size=1)
        self.fuse3 = nn.Conv2d(C3*2, C3, kernel_size=1)

        # optional: init weights like SwinDRNet
        # for ca in [self.ca1, self.ca2, self.ca3, self.ca4, self.ca5]:
        #     ca.init_weights()
        for ca in [self.ca4, self.ca5]:
            ca.init_weights()

        # Temporal TCN at bottleneck (time-only conv)
        self.tcn1 = TemporalTCN(C=C1, blocks=tcn_blocks[0], k_t=tcn_kernel[0], k_h=tcn_kernel[1], k_w=tcn_kernel[2], causal=tcn_causal)
        self.tcn2 = TemporalTCN(C=C2, blocks=tcn_blocks[1], k_t=tcn_kernel[0], k_h=tcn_kernel[1], k_w=tcn_kernel[2], causal=tcn_causal)
        self.tcn3 = TemporalTCN(C=C3, blocks=tcn_blocks[2], k_t=tcn_kernel[0], k_h=tcn_kernel[1], k_w=tcn_kernel[2], causal=tcn_causal)
        self.tcn4 = TemporalTCN(C=C4, blocks=tcn_blocks[3], k_t=tcn_kernel[0], k_h=tcn_kernel[1], k_w=tcn_kernel[2], causal=tcn_causal)
        self.tcn5 = TemporalTCN(C=C5, blocks=tcn_blocks[4], k_t=tcn_kernel[0], k_h=tcn_kernel[1], k_w=tcn_kernel[2], causal=tcn_causal)
        
        self.up1 = Up(512 // factor, 256 // factor, bilinear)
        self.up2 = Up(256 // factor, 128 // factor, bilinear)
        self.up3 = Up(128 // factor, 64 // factor, bilinear)
        self.up4 = Up(64 // factor, 32, bilinear)
        self.outc = OutConv(32, 1)

        self.gap = nn.AdaptiveAvgPool2d((1, 1))

        self.cls_down1_intention = Down_Add(32, 64)
        self.cls_down2_intention = Down_Add(64, 128)
        self.cls_down3_intention = Down_Add(128, 256)
        self.cls_down4_intention = Down_Add(256, 512)

        cls_in_dim = 512

        self.cls = nn.Sequential(nn.Linear(cls_in_dim, 256),
                                nn.Dropout(0.5),
                                nn.ReLU(),
                                nn.Linear(256, 3))

    def forward(self, rgb, depth):
        """
        rgb:   [B, T, 3, H, W]
        depth: [B, T, 1, H, W]
        """
        B, T, C_r, H, W = rgb.size()
        _, _, C_d, _, _ = depth.size()
        
        # flatten temporal dimension for each modality
        rgb_in   = rgb.view(B * T, C_r, H, W)
        depth_in = depth.view(B * T, C_d, H, W)

        rgb0 = self.conv1_rgb(rgb_in)
        depth0 = self.conv1_depth(depth_in)

        # ---- Stage 1 ----
        rgb1   = self.inc_rgb(rgb0)          # [B*T, C1, H1, W1]
        depth1 = self.inc_depth(depth0)      # [B*T, C1, H1, W1]
        # x1     = self.ca1((rgb1, depth1))    # fused [B*T, C1, H1, W1]
        # x1     = 0.5 * (rgb1 + depth1)    # cheap fusion
        x1 = self.fuse1(torch.cat([rgb1, depth1], dim=1))
        # ---- Stage 2 ----
        rgb2   = self.down1_rgb(rgb1)        # [B*T, C2, H2, W2]
        depth2 = self.down1_depth(depth1)
        # x2     = self.ca2((rgb2, depth2))    # fused [B*T, C2, H2, W2]
        # x2     = 0.5 * (rgb2 + depth2)    # cheap fusion
        x2 = self.fuse2(torch.cat([rgb2, depth2], dim=1))
        # ---- Stage 3 ----
        rgb3   = self.down2_rgb(rgb2)
        depth3 = self.down2_depth(depth2)
        # x3     = self.ca3((rgb3, depth3))
        # x3     = 0.5 * (rgb3 + depth3)    # cheap fusion
        x3 = self.fuse3(torch.cat([rgb3, depth3], dim=1))

        # ---- Stage 4 ----
        rgb4   = self.down3_rgb(rgb3)
        depth4 = self.down3_depth(depth3)
        x4     = self.ca4((rgb4, depth4))

        # ---- Stage 5 (bottleneck) ----
        rgb5   = self.down4_rgb(rgb4)
        depth5 = self.down4_depth(depth4)
        x5     = self.ca5((rgb5, depth5))

        # helper: [B*T, C, H, W] → [B, C, T, H, W]
        def to_seq(x):
            C, Hs, Ws = x.size(1), x.size(2), x.size(3)
            return x.view(B, T, C, Hs, Ws).permute(0, 2, 1, 3, 4).contiguous()

        x1_seq = self.tcn1(to_seq(x1))
        x2_seq = self.tcn2(to_seq(x2))
        x3_seq = self.tcn3(to_seq(x3))
        x4_seq = self.tcn4(to_seq(x4))
        x5_seq = self.tcn5(to_seq(x5))

        # last time step
        def last_t(x): return x[:, :, -1, :, :]
        x1_t, x2_t, x3_t, x4_t, x5_t = map(last_t, (x1_seq, x2_seq, x3_seq, x4_seq, x5_seq))

        # decoder (unchanged)
        x_up1 = self.up1(x5_t, x4_t)
        x_up2 = self.up2(x_up1, x3_t)
        x_up3 = self.up3(x_up2, x2_t)
        x_up4 = self.up4(x_up3, x1_t)
        
        pred_initial = self.outc(x_up4)                 # [B, 1, H, W]
        pred = pred_initial # full sequence output

        # keep your existing API (confidence placeholders)
        conf_depth    = torch.zeros_like(pred)
        conf_initial  = torch.ones_like(pred)

        return pred, pred_initial, conf_depth, conf_initial

# Reconstructs a Full Sequence of Images
class UNetTCN_Full_Seq(nn.Module):
    def __init__(self, bilinear=False, tcn_blocks=3, tcn_kernel=3, tcn_causal=True):
        super(UNetTCN_Full_Seq, self).__init__()
        self.bilinear = bilinear

        self.conv1_rgb = conv_bn_relu(3, 24, kernel=3, stride=1, padding=1,  bn=False)
        self.conv1_depth = conv_bn_relu(1, 8, kernel=3, stride=1, padding=1,  bn=False)
        self.inc = DoubleConv(32, 32)
        self.down1 = Down(32, 64)
        self.down2 = Down(64, 128)
        self.down3 = Down(128, 256)
        factor = 2 if bilinear else 1
        self.down4 = Down(256, 512 // factor)

        C1, C2, C3, C4, C5 = 32, 64, 128, 256, 512 // factor

        # Temporal TCN at bottleneck (time-only conv)
        self.tcn5 = TemporalTCN(C=C5, blocks=tcn_blocks, k_t=tcn_kernel, causal=tcn_causal)
        
        self.up1 = Up(512 // factor, 256 // factor, bilinear)
        self.up2 = Up(256 // factor, 128 // factor, bilinear)
        self.up3 = Up(128 // factor, 64 // factor, bilinear)
        self.up4 = Up(64 // factor, 32, bilinear)
        self.outc = OutConv(32, 1)

        self.gap = nn.AdaptiveAvgPool2d((1, 1))

        self.cls_down1_intention = Down_Add(32, 64)
        self.cls_down2_intention = Down_Add(64, 128)
        self.cls_down3_intention = Down_Add(128, 256)
        self.cls_down4_intention = Down_Add(256, 512)

        cls_in_dim = 512

        self.cls = nn.Sequential(nn.Linear(cls_in_dim, 256),
                                nn.Dropout(0.5),
                                nn.ReLU(),
                                nn.Linear(256, 3))

    def forward(self, rgb, depth):
        """
        rgb:   [B, T, 3, H, W]
        depth: [B, T, 1, H, W]
        """
        B, T, C_r, H, W = rgb.size()
        _, _, C_d, _, _ = depth.size()
        
        # flatten temporal dimension for each modality
        rgb_in   = rgb.view(B * T, C_r, H, W)
        depth_in = depth.view(B * T, C_d, H, W)

        rgb_feat = self.conv1_rgb(rgb_in)
        depth_feat = self.conv1_depth(depth_in)

        c_in = torch.cat((rgb_feat, depth_feat), dim=1)

        x1 = self.inc(c_in)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        # Reshape to sequences for temporal processing: [B, C, T, Hs, Ws]
        def to_seq(x, C, Hs, Ws):
            return x.view(B, T, C, Hs, Ws).permute(0, 2, 1, 3, 4).contiguous()
        C1, C2, C3, C4, C5 = x1.size(1), x2.size(1), x3.size(1), x4.size(1), x5.size(1)
        H1, W1 = x1.size(2), x1.size(3)
        H2, W2 = x2.size(2), x2.size(3)
        H3, W3 = x3.size(2), x3.size(3)
        H4, W4 = x4.size(2), x4.size(3)
        H5, W5 = x5.size(2), x5.size(3)

        # Only TCN on bottleneck (fast and sufficient); causal by default
        x5_seq = to_seq(x5, C5, H5, W5)     # [B, C5, T, 14, 14]
        x5_seq = self.tcn5(x5_seq)          # [B, C5, T, 14, 14]

        # Decode each time step independently (treat time as batch)
        def to_time_batch(x, C, Hs, Ws):
            return x.permute(0, 2, 1, 3, 4).contiguous().view(B*T, C, Hs, Ws)
        x5_t = to_time_batch(x5_seq, C5, H5, W5)    # [B*T, C5, 14, 14]
        x4_t = x4.view(B*T, C4, H4, W4)
        x3_t = x3.view(B*T, C3, H3, W3)
        x2_t = x2.view(B*T, C2, H2, W2)
        x1_t = x1.view(B*T, C1, H1, W1)

        y = self.up1(x5_t, x4_t)
        y = self.up2(y,    x3_t)
        y = self.up3(y,    x2_t)
        y = self.up4(y,    x1_t)

        pred_seq_initial = self.outc(y)                 # [B*T, 1, H, W]
        pred_seq = pred_seq_initial.view(B, T, 1, H, W) # full sequence output

        # keep your existing API (confidence placeholders)
        conf_depth    = torch.zeros_like(pred_seq)
        conf_initial  = torch.ones_like(pred_seq)

        return pred_seq, pred_seq_initial, conf_depth, conf_initial

# =====================================================================
# UNetTCN_Full_Depth: Reconstructs Full Sequence of Depth (T frames)
# Input: Noisy depth [B, T, 1, H, W], RGB [B, T, 3, H, W]
# Output: Reconstructed depth [B, T, 1, H, W]
# =====================================================================
class UNetTCN_Full_Depth(nn.Module):
    """
    RGB + Depth reconstruction model that outputs T reconstructed depth frames.
    Early fusion: RGB and Depth are concatenated at input.
    This is Stage 1 of the two-stage architecture.
    """
    def __init__(self, bilinear=False, tcn_blocks=(1,1,2,3,3), tcn_kernel=(3,1,1), tcn_causal=True):
        super(UNetTCN_Full_Depth, self).__init__()
        self.bilinear = bilinear

        # Early fusion encoder (RGB + Depth concatenated)
        self.conv1_rgb = conv_bn_relu(3, 24, kernel=3, stride=1, padding=1, bn=False)
        self.conv1_depth = conv_bn_relu(1, 8, kernel=3, stride=1, padding=1, bn=False)
        self.inc = DoubleConv(32, 32)
        self.down1 = Down(32, 64)
        self.down2 = Down(64, 128)
        self.down3 = Down(128, 256)
        factor = 2 if bilinear else 1
        self.down4 = Down(256, 512 // factor)

        C1, C2, C3, C4, C5 = 32, 64, 128, 256, 512 // factor

        # Temporal TCN at all levels
        self.tcn1 = TemporalTCN(C=C1, blocks=tcn_blocks[0], k_t=tcn_kernel[0], k_h=tcn_kernel[1], k_w=tcn_kernel[2], causal=tcn_causal)
        self.tcn2 = TemporalTCN(C=C2, blocks=tcn_blocks[1], k_t=tcn_kernel[0], k_h=tcn_kernel[1], k_w=tcn_kernel[2], causal=tcn_causal)
        self.tcn3 = TemporalTCN(C=C3, blocks=tcn_blocks[2], k_t=tcn_kernel[0], k_h=tcn_kernel[1], k_w=tcn_kernel[2], causal=tcn_causal)
        self.tcn4 = TemporalTCN(C=C4, blocks=tcn_blocks[3], k_t=tcn_kernel[0], k_h=tcn_kernel[1], k_w=tcn_kernel[2], causal=tcn_causal)
        self.tcn5 = TemporalTCN(C=C5, blocks=tcn_blocks[4], k_t=tcn_kernel[0], k_h=tcn_kernel[1], k_w=tcn_kernel[2], causal=tcn_causal)

        # Decoder
        self.up1 = Up(512 // factor, 256 // factor, bilinear)
        self.up2 = Up(256 // factor, 128 // factor, bilinear)
        self.up3 = Up(128 // factor, 64 // factor, bilinear)
        self.up4 = Up(64 // factor, 32, bilinear)
        self.outc = OutConv(32, 1)

    def forward(self, rgb, depth):
        """
        rgb:   [B, T, 3, H, W]
        depth: [B, T, 1, H, W]
        Returns: pred_depth [B, T, 1, H, W]
        """
        B, T, C_r, H, W = rgb.size()
        _, _, C_d, _, _ = depth.size()

        # Flatten temporal dimension
        rgb_in = rgb.view(B * T, C_r, H, W)
        depth_in = depth.view(B * T, C_d, H, W)

        # Early fusion encoder
        rgb_feat = self.conv1_rgb(rgb_in)        # [B*T, 24, H, W]
        depth_feat = self.conv1_depth(depth_in)  # [B*T, 8, H, W]
        c_in = torch.cat((rgb_feat, depth_feat), dim=1)  # [B*T, 32, H, W]

        x1 = self.inc(c_in)                       # [B*T, 32, H, W]
        x2 = self.down1(x1)                       # [B*T, 64, H/2, W/2]
        x3 = self.down2(x2)                       # [B*T, 128, H/4, W/4]
        x4 = self.down3(x3)                       # [B*T, 256, H/8, W/8]
        x5 = self.down4(x4)                       # [B*T, 512//factor, H/16, W/16]

        # Reshape to sequences for temporal processing: [B, C, T, Hs, Ws]
        def to_seq(x, C, Hs, Ws):
            return x.view(B, T, C, Hs, Ws).permute(0, 2, 1, 3, 4).contiguous()

        C1, C2, C3, C4, C5 = x1.size(1), x2.size(1), x3.size(1), x4.size(1), x5.size(1)
        H1, W1 = x1.size(2), x1.size(3)
        H2, W2 = x2.size(2), x2.size(3)
        H3, W3 = x3.size(2), x3.size(3)
        H4, W4 = x4.size(2), x4.size(3)
        H5, W5 = x5.size(2), x5.size(3)

        # Apply TCN at all levels
        x1_seq = to_seq(x1, C1, H1, W1)     # [B, C1, T, H, W]
        x1_seq = self.tcn1(x1_seq)
        x2_seq = to_seq(x2, C2, H2, W2)
        x2_seq = self.tcn2(x2_seq)
        x3_seq = to_seq(x3, C3, H3, W3)
        x3_seq = self.tcn3(x3_seq)
        x4_seq = to_seq(x4, C4, H4, W4)
        x4_seq = self.tcn4(x4_seq)
        x5_seq = to_seq(x5, C5, H5, W5)
        x5_seq = self.tcn5(x5_seq)

        # Convert back to [B*T, C, H, W] for decoder
        def to_time_batch(x, C, Hs, Ws):
            return x.permute(0, 2, 1, 3, 4).contiguous().view(B*T, C, Hs, Ws)

        x5_t = to_time_batch(x5_seq, C5, H5, W5)
        x4_t = to_time_batch(x4_seq, C4, H4, W4)
        x3_t = to_time_batch(x3_seq, C3, H3, W3)
        x2_t = to_time_batch(x2_seq, C2, H2, W2)
        x1_t = to_time_batch(x1_seq, C1, H1, W1)

        # Decoder
        y = self.up1(x5_t, x4_t)
        y = self.up2(y,    x3_t)
        y = self.up3(y,    x2_t)
        y = self.up4(y,    x1_t)

        pred_depth_flat = self.outc(y)                      # [B*T, 1, H, W]
        pred_depth = pred_depth_flat.view(B, T, 1, H, W)    # [B, T, 1, H, W]

        # Confidence placeholders (for compatibility)
        confidence_depth = torch.ones_like(pred_depth)
        confidence_initial = torch.ones_like(pred_depth)

        return pred_depth, pred_depth_flat, confidence_depth, confidence_initial

class UNetTCN_Full_Depth_VIDEONet(nn.Module):
    """
    RGB + Depth reconstruction model that outputs T reconstructed depth frames.
    Early fusion: RGB and Depth are concatenated at input.
    This is Stage 1 of the two-stage architecture.
    """
    def __init__(self, bilinear=False, tcn_blocks=(1,1,2,3,3), tcn_kernel=(3,1,1), tcn_causal=True):
        super(UNetTCN_Full_Depth_VIDEONet, self).__init__()
        self.bilinear = bilinear
        self.tcn_blocks = tcn_blocks
        self.tcn_kernel = tcn_kernel

        self.recon_model = UNetTCN_Full_Depth(tcn_blocks=self.tcn_blocks, tcn_kernel=self.tcn_kernel)
        self.cls_model = VIDEONet(in_channel_num=1)

    def freeze_reconstruction(self):
        """
        Freeze all parameters of the reconstruction model
        (no gradients, no BN updates).
        """
        for p in self.recon_model.parameters():
            p.requires_grad = False

        # Optional: put recon_model in eval mode so BN stats don't change
        self.recon_model.eval()

    def forward(self, rgb, depth):
        with torch.no_grad():
            recon_depth, pred_depth_flat, confidence_depth, confidence_initial = self.recon_model(rgb, depth)  # [B, T, 1, H, W]
        
        recon_depth = recon_depth.detach()
        
        cls_logits = self.cls_model(recon_depth)
        
        return recon_depth, pred_depth_flat, confidence_depth, confidence_initial, cls_logits         

class UNetTCN_Full_Depth_UNetTCN(nn.Module):
    """
    RGB + Depth reconstruction model that outputs T reconstructed depth frames.
    Early fusion: RGB and Depth are concatenated at input.
    This is Stage 1 of the two-stage architecture.
    """
    def __init__(self, bilinear=False, tcn_blocks=(1,1,2,3,3), tcn_kernel=(3,1,1), tcn_causal=True):
        super(UNetTCN_Full_Depth_UNetTCN, self).__init__()
        self.bilinear = bilinear
        self.tcn_blocks = tcn_blocks
        self.tcn_kernel = tcn_kernel

        self.recon_model = UNetTCN_Full_Depth(tcn_blocks=self.tcn_blocks, tcn_kernel=self.tcn_kernel)
        self.cls_model = UNetTCN_Last_Depth_Cls_V3_Only(tcn_blocks=self.tcn_blocks, tcn_kernel=self.tcn_kernel)

    def freeze_reconstruction(self):
        """
        Freeze all parameters of the reconstruction model
        (no gradients, no BN updates).
        """
        for p in self.recon_model.parameters():
            p.requires_grad = False

        # Optional: put recon_model in eval mode so BN stats don't change
        self.recon_model.eval()

    def forward(self, rgb, depth):
        with torch.no_grad():
            recon_depth, pred_depth_flat, confidence_depth, confidence_initial = self.recon_model(rgb, depth)  # [B, T, 1, H, W]
        
        recon_depth = recon_depth.detach()
        
        cls_logits = self.cls_model(recon_depth)
        
        return recon_depth, pred_depth_flat, confidence_depth, confidence_initial, cls_logits        

class UNetTCN_Last_Depth_Cls(nn.Module):
    def __init__(self, bilinear=False, tcn_blocks=(1,1,2,3,3), tcn_kernel=(3,1,1), tcn_causal=True):
        super(UNetTCN_Last_Depth_Cls, self).__init__()
        self.bilinear = bilinear

        self.conv1_rgb = conv_bn_relu(3, 24, kernel=3, stride=1, padding=1,  bn=False)
        self.conv1_depth = conv_bn_relu(1, 8, kernel=3, stride=1, padding=1,  bn=False)
        self.inc = DoubleConv(32, 32)
        self.down1 = Down(32, 64)
        self.down2 = Down(64, 128)
        self.down3 = Down(128, 256)
        factor = 2 if bilinear else 1
        self.down4 = Down(256, 512 // factor)

        C1, C2, C3, C4, C5 = 32, 64, 128, 256, 512 // factor

        # Temporal TCN at bottleneck (time-only conv)
        self.tcn1 = TemporalTCN(C=C1, blocks=tcn_blocks[0], k_t=tcn_kernel[0], k_h=tcn_kernel[1], k_w=tcn_kernel[2], causal=tcn_causal)
        self.tcn2 = TemporalTCN(C=C2, blocks=tcn_blocks[1], k_t=tcn_kernel[0], k_h=tcn_kernel[1], k_w=tcn_kernel[2], causal=tcn_causal)
        self.tcn3 = TemporalTCN(C=C3, blocks=tcn_blocks[2], k_t=tcn_kernel[0], k_h=tcn_kernel[1], k_w=tcn_kernel[2], causal=tcn_causal)
        self.tcn4 = TemporalTCN(C=C4, blocks=tcn_blocks[3], k_t=tcn_kernel[0], k_h=tcn_kernel[1], k_w=tcn_kernel[2], causal=tcn_causal)
        self.tcn5 = TemporalTCN(C=C5, blocks=tcn_blocks[4], k_t=tcn_kernel[0], k_h=tcn_kernel[1], k_w=tcn_kernel[2], causal=tcn_causal)
        
        self.up1 = Up(512 // factor, 256 // factor, bilinear)
        self.up2 = Up(256 // factor, 128 // factor, bilinear)
        self.up3 = Up(128 // factor, 64 // factor, bilinear)
        self.up4 = Up(64 // factor, 32, bilinear)
        self.outc = OutConv(32, 1)

        self.gap = nn.AdaptiveAvgPool2d((1, 1))

        self.cls_down1_intention = Down_Add(32, 64)
        self.cls_down2_intention = Down_Add(64, 128)
        self.cls_down3_intention = Down_Add(128, 256)
        self.cls_down4_intention = Down_Add(256, 512)

        cls_in_dim = 512

        self.cls = nn.Sequential(nn.Linear(cls_in_dim, 256),
                                nn.Dropout(0.5),
                                nn.ReLU(),
                                nn.Linear(256, 3))

    def forward(self, rgb, depth):
        """
        rgb:   [B, T, 3, H, W]
        depth: [B, T, 1, H, W]
        """
        B, T, C_r, H, W = rgb.size()
        _, _, C_d, _, _ = depth.size()
        
        # flatten temporal dimension for each modality
        rgb_in   = rgb.view(B * T, C_r, H, W)
        depth_in = depth.view(B * T, C_d, H, W)

        rgb_feat = self.conv1_rgb(rgb_in)
        depth_feat = self.conv1_depth(depth_in)

        c_in = torch.cat((rgb_feat, depth_feat), dim=1)

        x1 = self.inc(c_in)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        # Reshape to sequences for temporal processing: [B, C, T, Hs, Ws]
        def to_seq(x, C, Hs, Ws):
            return x.view(B, T, C, Hs, Ws).permute(0, 2, 1, 3, 4).contiguous()
        
        C1, C2, C3, C4, C5 = x1.size(1), x2.size(1), x3.size(1), x4.size(1), x5.size(1)
        H1, W1 = x1.size(2), x1.size(3)
        H2, W2 = x2.size(2), x2.size(3)
        H3, W3 = x3.size(2), x3.size(3)
        H4, W4 = x4.size(2), x4.size(3)
        H5, W5 = x5.size(2), x5.size(3)

        # Only TCN on bottleneck (fast and sufficient); causal by default
        x1_seq = to_seq(x1, C1, H1, W1)     # [B, C1, T, 224, 224]
        x1_seq = self.tcn1(x1_seq)          # [B, C1, T, 224, 224]
        x2_seq = to_seq(x2, C2, H2, W2)     # [B, C2, T, 112, 112]
        x2_seq = self.tcn2(x2_seq)          # [B, C2, T, 112, 112]
        x3_seq = to_seq(x3, C3, H3, W3)     # [B, C3, T, 56, 56]
        x3_seq = self.tcn3(x3_seq)          # [B, C3, T, 56, 56]
        x4_seq = to_seq(x4, C4, H4, W4)     # [B, C4, T, 28, 28]
        x4_seq = self.tcn4(x4_seq)          # [B, C4, T, 28, 28]
        x5_seq = to_seq(x5, C5, H5, W5)     # [B, C5, T, 14, 14]
        x5_seq = self.tcn5(x5_seq)          # [B, C5, T, 14, 14]

        # Decode each time step independently (treat time as batch)
        def grab_last_feature(x):
            last_feature = x[:,:,-1,:,:]
            return last_feature
            
        x5_t = grab_last_feature(x5_seq)    # [B, C5, 14, 14]
        x4_t = grab_last_feature(x4_seq)    # [B, C4, 28, 28]
        x3_t = grab_last_feature(x3_seq)    # [B, C3, 56, 56]
        x2_t = grab_last_feature(x2_seq)    # [B, C2, 112, 112]
        x1_t = grab_last_feature(x1_seq)    # [B, C1, 224, 224]

        x1_h_s, x2_h_s, x3_h_s, x4_h_s, x5_h_s = x1_t, x2_t, x3_t, x4_t, x5_t

        y = self.up1(x5_t, x4_t)
        y = self.up2(y,    x3_t)
        y = self.up3(y,    x2_t)
        y = self.up4(y,    x1_t)

        pred_depth_initial = self.outc(y)
        pred_depth = pred_depth_initial

        confidence_depth = torch.zeros_like(pred_depth_initial)
        confidence_initial = torch.ones_like(pred_depth_initial)

        x1_h_down = self.cls_down1_intention(x1_h_s, x2_h_s)
        x2_h_down = self.cls_down2_intention(x1_h_down, x3_h_s)
        x3_h_down = self.cls_down3_intention(x2_h_down, x4_h_s)
        x4_h_down = self.cls_down4_intention(x3_h_down, x5_h_s)

        def p(z) : # GAP + Flatten 
            return self.gap(z).view(z.size(0), -1)
        
        # ---- Intention classification from encoder LSTM states ----
        cls_feat = p(x4_h_down)
        cls_out  = self.cls(cls_feat)          # [B, 3]  # [B, 3]      # [B, 3]

        return pred_depth, pred_depth_initial, confidence_depth, confidence_initial, cls_out

class UNetTCN_Last_Depth_Cls_V2(nn.Module):
    def __init__(self, bilinear=False, tcn_blocks=(1,1,2,3,3), tcn_kernel=(3,1,1), tcn_causal=True):
        super(UNetTCN_Last_Depth_Cls_V2, self).__init__()
        self.bilinear = bilinear

        self.conv1_rgb = conv_bn_relu(3, 24, kernel=3, stride=1, padding=1,  bn=False)
        self.conv1_depth = conv_bn_relu(1, 8, kernel=3, stride=1, padding=1,  bn=False)
        self.inc = DoubleConv(32, 32)
        self.down1 = Down(32, 64)
        self.down2 = Down(64, 128)
        self.down3 = Down(128, 256)
        factor = 2 if bilinear else 1
        self.down4 = Down(256, 512 // factor)

        C1, C2, C3, C4, C5 = 32, 64, 128, 256, 512 // factor

        # Temporal TCN at bottleneck (time-only conv)
        self.tcn1 = TemporalTCN(C=C1, blocks=tcn_blocks[0], k_t=tcn_kernel[0], k_h=tcn_kernel[1], k_w=tcn_kernel[2], causal=tcn_causal)
        self.tcn2 = TemporalTCN(C=C2, blocks=tcn_blocks[1], k_t=tcn_kernel[0], k_h=tcn_kernel[1], k_w=tcn_kernel[2], causal=tcn_causal)
        self.tcn3 = TemporalTCN(C=C3, blocks=tcn_blocks[2], k_t=tcn_kernel[0], k_h=tcn_kernel[1], k_w=tcn_kernel[2], causal=tcn_causal)
        self.tcn4 = TemporalTCN(C=C4, blocks=tcn_blocks[3], k_t=tcn_kernel[0], k_h=tcn_kernel[1], k_w=tcn_kernel[2], causal=tcn_causal)
        self.tcn5 = TemporalTCN(C=C5, blocks=tcn_blocks[4], k_t=tcn_kernel[0], k_h=tcn_kernel[1], k_w=tcn_kernel[2], causal=tcn_causal)
        
        self.up1 = Up(512 // factor, 256 // factor, bilinear)
        self.up2 = Up(256 // factor, 128 // factor, bilinear)
        self.up3 = Up(128 // factor, 64 // factor, bilinear)
        self.up4 = Up(64 // factor, 32, bilinear)
        self.outc = OutConv(32, 1)

        self.gap = nn.AdaptiveAvgPool2d((1, 1))

        self.cls_down1_intention = Down_Add(32, 64)
        self.cls_down2_intention = Down_Add(64, 128)
        self.cls_down3_intention = Down_Add(128, 256)
        self.cls_down4_intention = Down_Add(256, 512)

        cls_in_dim = 512

        self.cls = nn.Sequential(nn.Linear(cls_in_dim, 256),
                                nn.Dropout(0.5),
                                nn.ReLU(),
                                nn.Linear(256, 3))

    def forward(self, rgb, depth):
        """
        rgb:   [B, T, 3, H, W]
        depth: [B, T, 1, H, W]
        """
        B, T, C_r, H, W = rgb.size()
        _, _, C_d, _, _ = depth.size()
        
        # flatten temporal dimension for each modality
        rgb_in   = rgb.view(B * T, C_r, H, W)
        depth_in = depth.view(B * T, C_d, H, W)

        rgb_feat = self.conv1_rgb(rgb_in)
        depth_feat = self.conv1_depth(depth_in)

        c_in = torch.cat((rgb_feat, depth_feat), dim=1)

        x1 = self.inc(c_in)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        # Reshape to sequences for temporal processing: [B, C, T, Hs, Ws]
        def to_seq(x, C, Hs, Ws):
            return x.view(B, T, C, Hs, Ws).permute(0, 2, 1, 3, 4).contiguous()
        
        C1, C2, C3, C4, C5 = x1.size(1), x2.size(1), x3.size(1), x4.size(1), x5.size(1)
        H1, W1 = x1.size(2), x1.size(3)
        H2, W2 = x2.size(2), x2.size(3)
        H3, W3 = x3.size(2), x3.size(3)
        H4, W4 = x4.size(2), x4.size(3)
        H5, W5 = x5.size(2), x5.size(3)

        # Only TCN on bottleneck (fast and sufficient); causal by default
        x1_seq = to_seq(x1, C1, H1, W1)     # [B, C1, T, 224, 224]
        x1_seq = self.tcn1(x1_seq)          # [B, C1, T, 224, 224]
        x2_seq = to_seq(x2, C2, H2, W2)     # [B, C2, T, 112, 112]
        x2_seq = self.tcn2(x2_seq)          # [B, C2, T, 112, 112]
        x3_seq = to_seq(x3, C3, H3, W3)     # [B, C3, T, 56, 56]
        x3_seq = self.tcn3(x3_seq)          # [B, C3, T, 56, 56]
        x4_seq = to_seq(x4, C4, H4, W4)     # [B, C4, T, 28, 28]
        x4_seq = self.tcn4(x4_seq)          # [B, C4, T, 28, 28]
        x5_seq = to_seq(x5, C5, H5, W5)     # [B, C5, T, 14, 14]
        x5_seq = self.tcn5(x5_seq)          # [B, C5, T, 14, 14]

        # Decode each time step independently (treat time as batch)
        def grab_last_feature(x):
            last_feature = x[:,:,-1,:,:]
            return last_feature
            
        x5_t = grab_last_feature(x5_seq)    # [B, C5, 14, 14]
        x4_t = grab_last_feature(x4_seq)    # [B, C4, 28, 28]
        x3_t = grab_last_feature(x3_seq)    # [B, C3, 56, 56]
        x2_t = grab_last_feature(x2_seq)    # [B, C2, 112, 112]
        x1_t = grab_last_feature(x1_seq)    # [B, C1, 224, 224]

        x_up1 = self.up1(x5_t, x4_t)
        x_up2 = self.up2(x_up1,    x3_t)
        x_up3 = self.up3(x_up2,    x2_t)
        x_up4 = self.up4(x_up3,    x1_t)

        x1_h_s, x2_h_s, x3_h_s, x4_h_s, x5_h_s = x1_t, x2_t, x3_t, x4_t, x5_t
        
        pred_depth_initial = self.outc(x_up4)
        pred_depth = pred_depth_initial

        confidence_depth = torch.zeros_like(pred_depth_initial)
        confidence_initial = torch.ones_like(pred_depth_initial)

        x1_h_down = self.cls_down1_intention(x_up4, x_up3)
        x2_h_down = self.cls_down2_intention(x1_h_down, x_up2)
        x3_h_down = self.cls_down3_intention(x2_h_down, x_up1)
        x4_h_down = self.cls_down4_intention(x3_h_down, x5_h_s)

        def p(z) : # GAP + Flatten 
            return self.gap(z).view(z.size(0), -1)
        
        # ---- Intention classification from [Encoder LSTM +  Decooder] states ----
        cls_feat = p(x4_h_down)
        cls_out  = self.cls(cls_feat)          # [B, 3]  # [B, 3]      # [B, 3]

        return pred_depth, pred_depth_initial, confidence_depth, confidence_initial, cls_out

# Incorporates Additional Conv for lowest layer
# Also, Channel Squeeze Excite is incorporated
class UNetTCN_Last_Depth_Cls_V3(nn.Module):
    def __init__(self, bilinear=False, tcn_blocks=(1,1,2,3,3), tcn_kernel=(3,1,1), tcn_causal=True):
        super(UNetTCN_Last_Depth_Cls_V3, self).__init__()
        self.bilinear = bilinear

        self.conv1_rgb = conv_bn_relu(3, 24, kernel=3, stride=1, padding=1,  bn=False)
        self.conv1_depth = conv_bn_relu(1, 8, kernel=3, stride=1, padding=1,  bn=False)
        self.inc = DoubleConv(32, 32)
        self.down1 = Down(32, 64)
        self.down2 = Down(64, 128)
        self.down3 = Down(128, 256)
        factor = 2 if bilinear else 1
        self.down4 = Down(256, 512 // factor)

        C1, C2, C3, C4, C5 = 32, 64, 128, 256, 512 // factor

        # Temporal TCN at bottleneck (time-only conv)
        self.tcn1 = TemporalTCN(C=C1, blocks=tcn_blocks[0], k_t=tcn_kernel[0], k_h=tcn_kernel[1], k_w=tcn_kernel[2], causal=tcn_causal)
        self.tcn2 = TemporalTCN(C=C2, blocks=tcn_blocks[1], k_t=tcn_kernel[0], k_h=tcn_kernel[1], k_w=tcn_kernel[2], causal=tcn_causal)
        self.tcn3 = TemporalTCN(C=C3, blocks=tcn_blocks[2], k_t=tcn_kernel[0], k_h=tcn_kernel[1], k_w=tcn_kernel[2], causal=tcn_causal)
        self.tcn4 = TemporalTCN(C=C4, blocks=tcn_blocks[3], k_t=tcn_kernel[0], k_h=tcn_kernel[1], k_w=tcn_kernel[2], causal=tcn_causal)
        self.tcn5 = TemporalTCN(C=C5, blocks=tcn_blocks[4], k_t=tcn_kernel[0], k_h=tcn_kernel[1], k_w=tcn_kernel[2], causal=tcn_causal)
        
        self.up1 = Up(512 // factor, 256 // factor, bilinear)
        self.up2 = Up(256 // factor, 128 // factor, bilinear)
        self.up3 = Up(128 // factor, 64 // factor, bilinear)
        self.up4 = Up(64 // factor, 32, bilinear)
        self.outc = OutConv(32, 1)

        # ----- SE attention on decoder features -----
        self.se_cls1 = SEBlock(64,  r=8)    # matches cls_down1 output channels
        self.se_cls2 = SEBlock(128, r=8)
        self.se_cls3 = SEBlock(256, r=8)
        self.se_cls4 = SEBlock(512, r=8)

        self.gap = nn.AdaptiveAvgPool2d((1, 1))

        self.cls_down1_intention = Down_Add(32, 64)
        self.cls_down2_intention = Down_Add(64, 128)
        self.cls_down3_intention = Down_Add(128, 256)
        self.cls_down4_intention = Down_Add(256, 512)

        self.cls_preconv5 = DoubleConv(C5, C5)

        cls_in_dim = 512

        self.cls = nn.Sequential(nn.Linear(cls_in_dim, 256),
                                nn.Dropout(0.5),
                                nn.ReLU(),
                                nn.Linear(256, 3))

    def forward(self, rgb, depth):
        """
        rgb:   [B, T, 3, H, W]
        depth: [B, T, 1, H, W]
        """
        B, T, C_r, H, W = rgb.size()
        _, _, C_d, _, _ = depth.size()
        
        # flatten temporal dimension for each modality
        rgb_in   = rgb.view(B * T, C_r, H, W)
        depth_in = depth.view(B * T, C_d, H, W)

        rgb_feat = self.conv1_rgb(rgb_in)
        depth_feat = self.conv1_depth(depth_in)

        c_in = torch.cat((rgb_feat, depth_feat), dim=1)

        x1 = self.inc(c_in)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        # Reshape to sequences for temporal processing: [B, C, T, Hs, Ws]
        def to_seq(x, C, Hs, Ws):
            return x.view(B, T, C, Hs, Ws).permute(0, 2, 1, 3, 4).contiguous()
        
        C1, C2, C3, C4, C5 = x1.size(1), x2.size(1), x3.size(1), x4.size(1), x5.size(1)
        H1, W1 = x1.size(2), x1.size(3)
        H2, W2 = x2.size(2), x2.size(3)
        H3, W3 = x3.size(2), x3.size(3)
        H4, W4 = x4.size(2), x4.size(3)
        H5, W5 = x5.size(2), x5.size(3)

        # Only TCN on bottleneck (fast and sufficient); causal by default
        x1_seq = to_seq(x1, C1, H1, W1)     # [B, C1, T, 224, 224]
        x1_seq = self.tcn1(x1_seq)          # [B, C1, T, 224, 224]
        x2_seq = to_seq(x2, C2, H2, W2)     # [B, C2, T, 112, 112]
        x2_seq = self.tcn2(x2_seq)          # [B, C2, T, 112, 112]
        x3_seq = to_seq(x3, C3, H3, W3)     # [B, C3, T, 56, 56]
        x3_seq = self.tcn3(x3_seq)          # [B, C3, T, 56, 56]
        x4_seq = to_seq(x4, C4, H4, W4)     # [B, C4, T, 28, 28]
        x4_seq = self.tcn4(x4_seq)          # [B, C4, T, 28, 28]
        x5_seq = to_seq(x5, C5, H5, W5)     # [B, C5, T, 14, 14]
        x5_seq = self.tcn5(x5_seq)          # [B, C5, T, 14, 14]

        # Decode each time step independently (treat time as batch)
        def grab_last_feature(x):
            last_feature = x[:,:,-1,:,:]
            return last_feature
            
        x5_t = grab_last_feature(x5_seq)    # [B, C5, 14, 14]
        x4_t = grab_last_feature(x4_seq)    # [B, C4, 28, 28]
        x3_t = grab_last_feature(x3_seq)    # [B, C3, 56, 56]
        x2_t = grab_last_feature(x2_seq)    # [B, C2, 112, 112]
        x1_t = grab_last_feature(x1_seq)    # [B, C1, 224, 224]

        x_up1 = self.up1(x5_t, x4_t)
        x_up2 = self.up2(x_up1,    x3_t)
        x_up3 = self.up3(x_up2,    x2_t)
        x_up4 = self.up4(x_up3,    x1_t)

        x1_h_s, x2_h_s, x3_h_s, x4_h_s, x5_h_s = x1_t, x2_t, x3_t, x4_t, x5_t
        
        pred_depth_initial = self.outc(x_up4)
        pred_depth = pred_depth_initial

        confidence_depth = torch.zeros_like(pred_depth_initial)
        confidence_initial = torch.ones_like(pred_depth_initial)

        x1_h_down = self.cls_down1_intention(x_up4, x_up3)
        x1_h_down = self.se_cls1(x1_h_down)
        x2_h_down = self.cls_down2_intention(x1_h_down, x_up2)
        x2_h_down = self.se_cls2(x2_h_down) 
        x3_h_down = self.cls_down3_intention(x2_h_down, x_up1)
        x3_h_down = self.se_cls3(x3_h_down)

        x5_h_s_proc = self.cls_preconv5(x5_h_s)
        x4_h_down = self.cls_down4_intention(x3_h_down, x5_h_s_proc)
        x4_h_down = self.se_cls4(x4_h_down)
        
        def p(z) : # GAP + Flatten 
            return self.gap(z).view(z.size(0), -1)
        
        # ---- Intention classification from [Encoder LSTM +  Decooder] states ----
        cls_feat = p(x4_h_down)
        cls_out  = self.cls(cls_feat)          # [B, 3]  # [B, 3]      # [B, 3]

        return pred_depth, pred_depth_initial, confidence_depth, confidence_initial, cls_out

class UNetTCN_Last_Depth_Cls_PrevInt(nn.Module):
    def __init__(self, bilinear=False, tcn_blocks=(1,1,2,3,3), tcn_kernel=(3,1,1), tcn_causal=True):
        super(UNetTCN_Last_Depth_Cls_PrevInt, self).__init__()
        self.bilinear = bilinear

        self.conv1_rgb = conv_bn_relu(3, 24, kernel=3, stride=1, padding=1,  bn=False)
        self.conv1_depth = conv_bn_relu(1, 8, kernel=3, stride=1, padding=1,  bn=False)
        self.inc = DoubleConv(32, 32)
        self.down1 = Down(32, 64)
        self.down2 = Down(64, 128)
        self.down3 = Down(128, 256)
        factor = 2 if bilinear else 1
        self.down4 = Down(256, 512 // factor)

        C1, C2, C3, C4, C5 = 32, 64, 128, 256, 512 // factor

        # Temporal TCN at bottleneck (time-only conv)
        self.tcn1 = TemporalTCN(C=C1, blocks=tcn_blocks[0], k_t=tcn_kernel[0], k_h=tcn_kernel[1], k_w=tcn_kernel[2], causal=tcn_causal)
        self.tcn2 = TemporalTCN(C=C2, blocks=tcn_blocks[1], k_t=tcn_kernel[0], k_h=tcn_kernel[1], k_w=tcn_kernel[2], causal=tcn_causal)
        self.tcn3 = TemporalTCN(C=C3, blocks=tcn_blocks[2], k_t=tcn_kernel[0], k_h=tcn_kernel[1], k_w=tcn_kernel[2], causal=tcn_causal)
        self.tcn4 = TemporalTCN(C=C4, blocks=tcn_blocks[3], k_t=tcn_kernel[0], k_h=tcn_kernel[1], k_w=tcn_kernel[2], causal=tcn_causal)
        self.tcn5 = TemporalTCN(C=C5, blocks=tcn_blocks[4], k_t=tcn_kernel[0], k_h=tcn_kernel[1], k_w=tcn_kernel[2], causal=tcn_causal)
        
        self.up1 = Up(512 // factor, 256 // factor, bilinear)
        self.up2 = Up(256 // factor, 128 // factor, bilinear)
        self.up3 = Up(128 // factor, 64 // factor, bilinear)
        self.up4 = Up(64 // factor, 32, bilinear)
        self.outc = OutConv(32, 1)

        self.gap = nn.AdaptiveAvgPool2d((1, 1))

        self.cls_down1_intention = Down_Add(32, 64)
        self.cls_down2_intention = Down_Add(64, 128)
        self.cls_down3_intention = Down_Add(128, 256)
        self.cls_down4_intention = Down_Add(256, 512)

        cls_in_dim = 512

        self.cls_linear1 = nn.Sequential(nn.Linear(cls_in_dim + 3, 256),
                                nn.Dropout(0.5),
                                nn.ReLU())
        
        self.cls_final = nn.Linear(256 + 3, 3)
        
    def forward(self, rgb, depth, prev_int):
        """
        rgb:   [B, T, 3, H, W]
        depth: [B, T, 1, H, W]
        """
        B, T, C_r, H, W = rgb.size()
        _, _, C_d, _, _ = depth.size()
        
        # flatten temporal dimension for each modality
        rgb_in   = rgb.view(B * T, C_r, H, W)
        depth_in = depth.view(B * T, C_d, H, W)

        rgb_feat = self.conv1_rgb(rgb_in)
        depth_feat = self.conv1_depth(depth_in)

        c_in = torch.cat((rgb_feat, depth_feat), dim=1)

        x1 = self.inc(c_in)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        # Reshape to sequences for temporal processing: [B, C, T, Hs, Ws]
        def to_seq(x, C, Hs, Ws):
            return x.view(B, T, C, Hs, Ws).permute(0, 2, 1, 3, 4).contiguous()
        
        C1, C2, C3, C4, C5 = x1.size(1), x2.size(1), x3.size(1), x4.size(1), x5.size(1)
        H1, W1 = x1.size(2), x1.size(3)
        H2, W2 = x2.size(2), x2.size(3)
        H3, W3 = x3.size(2), x3.size(3)
        H4, W4 = x4.size(2), x4.size(3)
        H5, W5 = x5.size(2), x5.size(3)

        # Only TCN on bottleneck (fast and sufficient); causal by default
        x1_seq = to_seq(x1, C1, H1, W1)     # [B, C1, T, 224, 224]
        x1_seq = self.tcn1(x1_seq)          # [B, C1, T, 224, 224]
        x2_seq = to_seq(x2, C2, H2, W2)     # [B, C2, T, 112, 112]
        x2_seq = self.tcn2(x2_seq)          # [B, C2, T, 112, 112]
        x3_seq = to_seq(x3, C3, H3, W3)     # [B, C3, T, 56, 56]
        x3_seq = self.tcn3(x3_seq)          # [B, C3, T, 56, 56]
        x4_seq = to_seq(x4, C4, H4, W4)     # [B, C4, T, 28, 28]
        x4_seq = self.tcn4(x4_seq)          # [B, C4, T, 28, 28]
        x5_seq = to_seq(x5, C5, H5, W5)     # [B, C5, T, 14, 14]
        x5_seq = self.tcn5(x5_seq)          # [B, C5, T, 14, 14]

        # Decode each time step independently (treat time as batch)
        def grab_last_feature(x):
            last_feature = x[:,:,-1,:,:]
            return last_feature
            
        x5_t = grab_last_feature(x5_seq)    # [B, C5, 14, 14]
        x4_t = grab_last_feature(x4_seq)    # [B, C4, 28, 28]
        x3_t = grab_last_feature(x3_seq)    # [B, C3, 56, 56]
        x2_t = grab_last_feature(x2_seq)    # [B, C2, 112, 112]
        x1_t = grab_last_feature(x1_seq)    # [B, C1, 224, 224]

        x1_h_s, x2_h_s, x3_h_s, x4_h_s, x5_h_s = x1_t, x2_t, x3_t, x4_t, x5_t

        y = self.up1(x5_t, x4_t)
        y = self.up2(y,    x3_t)
        y = self.up3(y,    x2_t)
        y = self.up4(y,    x1_t)

        pred_depth_initial = self.outc(y)
        pred_depth = pred_depth_initial

        confidence_depth = torch.zeros_like(pred_depth_initial)
        confidence_initial = torch.ones_like(pred_depth_initial)

        x1_h_down = self.cls_down1_intention(x1_h_s, x2_h_s)
        x2_h_down = self.cls_down2_intention(x1_h_down, x3_h_s)
        x3_h_down = self.cls_down3_intention(x2_h_down, x4_h_s)
        x4_h_down = self.cls_down4_intention(x3_h_down, x5_h_s)

        def p(z) : # GAP + Flatten 
            return self.gap(z).view(z.size(0), -1)

        # ---- Intention classification from encoder LSTM states ----
        cls_feat = p(x4_h_down)
        prev_int = F.one_hot(prev_int.to(torch.int64), num_classes=3).float()
        # print('prev_int : ', type(prev_int))
        in_feat1 = torch.cat((cls_feat, prev_int), dim=1)
        cls_inter = self.cls_linear1(in_feat1)
        cls_inter = torch.cat((cls_inter, prev_int), dim=1)
        cls_out = self.cls_final(cls_inter)
        # print('cls_out : ', type(cls_out))
        return pred_depth, pred_depth_initial, confidence_depth, confidence_initial, cls_out

class UNetTCN_Last_Depth_Cls_V2_PrevInt(nn.Module):
    def __init__(self, bilinear=False, tcn_blocks=(1,1,2,3,3), tcn_kernel=(3,1,1), tcn_causal=True):
        super(UNetTCN_Last_Depth_Cls_V2_PrevInt, self).__init__()
        self.bilinear = bilinear

        self.conv1_rgb = conv_bn_relu(3, 24, kernel=3, stride=1, padding=1,  bn=False)
        self.conv1_depth = conv_bn_relu(1, 8, kernel=3, stride=1, padding=1,  bn=False)
        self.inc = DoubleConv(32, 32)
        self.down1 = Down(32, 64)
        self.down2 = Down(64, 128)
        self.down3 = Down(128, 256)
        factor = 2 if bilinear else 1
        self.down4 = Down(256, 512 // factor)

        C1, C2, C3, C4, C5 = 32, 64, 128, 256, 512 // factor

        # Temporal TCN at bottleneck (time-only conv)
        self.tcn1 = TemporalTCN(C=C1, blocks=tcn_blocks[0], k_t=tcn_kernel[0], k_h=tcn_kernel[1], k_w=tcn_kernel[2], causal=tcn_causal)
        self.tcn2 = TemporalTCN(C=C2, blocks=tcn_blocks[1], k_t=tcn_kernel[0], k_h=tcn_kernel[1], k_w=tcn_kernel[2], causal=tcn_causal)
        self.tcn3 = TemporalTCN(C=C3, blocks=tcn_blocks[2], k_t=tcn_kernel[0], k_h=tcn_kernel[1], k_w=tcn_kernel[2], causal=tcn_causal)
        self.tcn4 = TemporalTCN(C=C4, blocks=tcn_blocks[3], k_t=tcn_kernel[0], k_h=tcn_kernel[1], k_w=tcn_kernel[2], causal=tcn_causal)
        self.tcn5 = TemporalTCN(C=C5, blocks=tcn_blocks[4], k_t=tcn_kernel[0], k_h=tcn_kernel[1], k_w=tcn_kernel[2], causal=tcn_causal)
        
        self.up1 = Up(512 // factor, 256 // factor, bilinear)
        self.up2 = Up(256 // factor, 128 // factor, bilinear)
        self.up3 = Up(128 // factor, 64 // factor, bilinear)
        self.up4 = Up(64 // factor, 32, bilinear)
        self.outc = OutConv(32, 1)

        self.gap = nn.AdaptiveAvgPool2d((1, 1))

        self.cls_down1_intention = Down_Add(32, 64)
        self.cls_down2_intention = Down_Add(64, 128)
        self.cls_down3_intention = Down_Add(128, 256)
        self.cls_down4_intention = Down_Add(256, 512)

        cls_in_dim = 512

        self.cls_linear1 = nn.Sequential(nn.Linear(cls_in_dim + 3, 256),
                                nn.Dropout(0.5),
                                nn.ReLU())
        
        self.cls_final = nn.Linear(256 + 3, 3)

    def forward(self, rgb, depth, prev_int):
        """
        rgb:   [B, T, 3, H, W]
        depth: [B, T, 1, H, W]
        """
        B, T, C_r, H, W = rgb.size()
        _, _, C_d, _, _ = depth.size()
        
        # flatten temporal dimension for each modality
        rgb_in   = rgb.view(B * T, C_r, H, W)
        depth_in = depth.view(B * T, C_d, H, W)

        rgb_feat = self.conv1_rgb(rgb_in)
        depth_feat = self.conv1_depth(depth_in)

        c_in = torch.cat((rgb_feat, depth_feat), dim=1)

        x1 = self.inc(c_in)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        # Reshape to sequences for temporal processing: [B, C, T, Hs, Ws]
        def to_seq(x, C, Hs, Ws):
            return x.view(B, T, C, Hs, Ws).permute(0, 2, 1, 3, 4).contiguous()
        
        C1, C2, C3, C4, C5 = x1.size(1), x2.size(1), x3.size(1), x4.size(1), x5.size(1)
        H1, W1 = x1.size(2), x1.size(3)
        H2, W2 = x2.size(2), x2.size(3)
        H3, W3 = x3.size(2), x3.size(3)
        H4, W4 = x4.size(2), x4.size(3)
        H5, W5 = x5.size(2), x5.size(3)

        # Only TCN on bottleneck (fast and sufficient); causal by default
        x1_seq = to_seq(x1, C1, H1, W1)     # [B, C1, T, 224, 224]
        x1_seq = self.tcn1(x1_seq)          # [B, C1, T, 224, 224]
        x2_seq = to_seq(x2, C2, H2, W2)     # [B, C2, T, 112, 112]
        x2_seq = self.tcn2(x2_seq)          # [B, C2, T, 112, 112]
        x3_seq = to_seq(x3, C3, H3, W3)     # [B, C3, T, 56, 56]
        x3_seq = self.tcn3(x3_seq)          # [B, C3, T, 56, 56]
        x4_seq = to_seq(x4, C4, H4, W4)     # [B, C4, T, 28, 28]
        x4_seq = self.tcn4(x4_seq)          # [B, C4, T, 28, 28]
        x5_seq = to_seq(x5, C5, H5, W5)     # [B, C5, T, 14, 14]
        x5_seq = self.tcn5(x5_seq)          # [B, C5, T, 14, 14]

        # Decode each time step independently (treat time as batch)
        def grab_last_feature(x):
            last_feature = x[:,:,-1,:,:]
            return last_feature
            
        x5_t = grab_last_feature(x5_seq)    # [B, C5, 14, 14]
        x4_t = grab_last_feature(x4_seq)    # [B, C4, 28, 28]
        x3_t = grab_last_feature(x3_seq)    # [B, C3, 56, 56]
        x2_t = grab_last_feature(x2_seq)    # [B, C2, 112, 112]
        x1_t = grab_last_feature(x1_seq)    # [B, C1, 224, 224]

        x_up1 = self.up1(x5_t, x4_t)
        x_up2 = self.up2(x_up1,    x3_t)
        x_up3 = self.up3(x_up2,    x2_t)
        x_up4 = self.up4(x_up3,    x1_t)

        x1_h_s, x2_h_s, x3_h_s, x4_h_s, x5_h_s = x1_t, x2_t, x3_t, x4_t, x5_t
        
        pred_depth_initial = self.outc(x_up4)
        pred_depth = pred_depth_initial

        confidence_depth = torch.zeros_like(pred_depth_initial)
        confidence_initial = torch.ones_like(pred_depth_initial)

        x1_h_down = self.cls_down1_intention(x_up4, x_up3)
        x2_h_down = self.cls_down2_intention(x1_h_down, x_up2)
        x3_h_down = self.cls_down3_intention(x2_h_down, x_up1)
        x4_h_down = self.cls_down4_intention(x3_h_down, x5_h_s)

        def p(z) : # GAP + Flatten 
            return self.gap(z).view(z.size(0), -1)
        
        # ---- Intention classification from [Encoder LSTM +  Decooder] states ----
        cls_feat = p(x4_h_down)
        prev_int = F.one_hot(prev_int.to(torch.int64), num_classes=3).float()
        # print('prev_int : ', type(prev_int))
        in_feat1 = torch.cat((cls_feat, prev_int), dim=1)
        cls_inter = self.cls_linear1(in_feat1)
        cls_inter = torch.cat((cls_inter, prev_int), dim=1)
        cls_out = self.cls_final(cls_inter)
        # print('cls_out : ', type(cls_out))
        
        return pred_depth, pred_depth_initial, confidence_depth, confidence_initial, cls_out

class UNetTCN_Last_Depth_Cls_Table(nn.Module):
    def __init__(self, bilinear=False, tcn_blocks=(1,1,2,3,3), tcn_kernel=(3,1,1), tcn_causal=True):
        super(UNetTCN_Last_Depth_Cls_Table, self).__init__()
        self.bilinear = bilinear

        self.conv1_rgb = conv_bn_relu(3, 24, kernel=3, stride=1, padding=1,  bn=False)
        self.conv1_depth = conv_bn_relu(1, 8, kernel=3, stride=1, padding=1,  bn=False)
        self.inc = DoubleConv(32, 32)
        self.down1 = Down(32, 64)
        self.down2 = Down(64, 128)
        self.down3 = Down(128, 256)
        factor = 2 if bilinear else 1
        self.down4 = Down(256, 512 // factor)

        C1, C2, C3, C4, C5 = 32, 64, 128, 256, 512 // factor

        # Temporal TCN at bottleneck (time-only conv)
        self.tcn1 = TemporalTCN(C=C1, blocks=tcn_blocks[0], k_t=tcn_kernel[0], k_h=tcn_kernel[1], k_w=tcn_kernel[2], causal=tcn_causal)
        self.tcn2 = TemporalTCN(C=C2, blocks=tcn_blocks[1], k_t=tcn_kernel[0], k_h=tcn_kernel[1], k_w=tcn_kernel[2], causal=tcn_causal)
        self.tcn3 = TemporalTCN(C=C3, blocks=tcn_blocks[2], k_t=tcn_kernel[0], k_h=tcn_kernel[1], k_w=tcn_kernel[2], causal=tcn_causal)
        self.tcn4 = TemporalTCN(C=C4, blocks=tcn_blocks[3], k_t=tcn_kernel[0], k_h=tcn_kernel[1], k_w=tcn_kernel[2], causal=tcn_causal)
        self.tcn5 = TemporalTCN(C=C5, blocks=tcn_blocks[4], k_t=tcn_kernel[0], k_h=tcn_kernel[1], k_w=tcn_kernel[2], causal=tcn_causal)
        
        self.up1 = Up(512 // factor, 256 // factor, bilinear)
        self.up2 = Up(256 // factor, 128 // factor, bilinear)
        self.up3 = Up(128 // factor, 64 // factor, bilinear)
        self.up4 = Up(64 // factor, 32, bilinear)
        self.outc = OutConv(32, 1)

        self.gap = nn.AdaptiveAvgPool2d((1, 1))

        self.cls_down1_intention = Down_Add(32, 64)
        self.cls_down2_intention = Down_Add(64, 128)
        self.cls_down3_intention = Down_Add(128, 256)
        self.cls_down4_intention = Down_Add(256, 512)

        cls_in_dim = 512

        self.cls = nn.Sequential(nn.Linear(cls_in_dim, 256),
                                nn.Dropout(0.5),
                                nn.ReLU(),
                                nn.Linear(256, 3))
        
        self.table = nn.Sequential(nn.Linear(cls_in_dim, 256),
                                nn.Dropout(0.5),
                                nn.ReLU(),
                                nn.Linear(256, 2))

    def forward(self, rgb, depth):
        """
        rgb:   [B, T, 3, H, W]
        depth: [B, T, 1, H, W]
        """
        B, T, C_r, H, W = rgb.size()
        _, _, C_d, _, _ = depth.size()
        
        # flatten temporal dimension for each modality
        rgb_in   = rgb.view(B * T, C_r, H, W)
        depth_in = depth.view(B * T, C_d, H, W)

        rgb_feat = self.conv1_rgb(rgb_in)
        depth_feat = self.conv1_depth(depth_in)

        c_in = torch.cat((rgb_feat, depth_feat), dim=1)

        x1 = self.inc(c_in)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        # Reshape to sequences for temporal processing: [B, C, T, Hs, Ws]
        def to_seq(x, C, Hs, Ws):
            return x.view(B, T, C, Hs, Ws).permute(0, 2, 1, 3, 4).contiguous()
        
        C1, C2, C3, C4, C5 = x1.size(1), x2.size(1), x3.size(1), x4.size(1), x5.size(1)
        H1, W1 = x1.size(2), x1.size(3)
        H2, W2 = x2.size(2), x2.size(3)
        H3, W3 = x3.size(2), x3.size(3)
        H4, W4 = x4.size(2), x4.size(3)
        H5, W5 = x5.size(2), x5.size(3)

        # Only TCN on bottleneck (fast and sufficient); causal by default
        x1_seq = to_seq(x1, C1, H1, W1)     # [B, C1, T, 224, 224]
        x1_seq = self.tcn1(x1_seq)          # [B, C1, T, 224, 224]
        x2_seq = to_seq(x2, C2, H2, W2)     # [B, C2, T, 112, 112]
        x2_seq = self.tcn2(x2_seq)          # [B, C2, T, 112, 112]
        x3_seq = to_seq(x3, C3, H3, W3)     # [B, C3, T, 56, 56]
        x3_seq = self.tcn3(x3_seq)          # [B, C3, T, 56, 56]
        x4_seq = to_seq(x4, C4, H4, W4)     # [B, C4, T, 28, 28]
        x4_seq = self.tcn4(x4_seq)          # [B, C4, T, 28, 28]
        x5_seq = to_seq(x5, C5, H5, W5)     # [B, C5, T, 14, 14]
        x5_seq = self.tcn5(x5_seq)          # [B, C5, T, 14, 14]

        # Decode each time step independently (treat time as batch)
        def grab_last_feature(x):
            last_feature = x[:,:,-1,:,:]
            return last_feature
            
        x5_t = grab_last_feature(x5_seq)    # [B, C5, 14, 14]
        x4_t = grab_last_feature(x4_seq)    # [B, C4, 28, 28]
        x3_t = grab_last_feature(x3_seq)    # [B, C3, 56, 56]
        x2_t = grab_last_feature(x2_seq)    # [B, C2, 112, 112]
        x1_t = grab_last_feature(x1_seq)    # [B, C1, 224, 224]

        x1_h_s, x2_h_s, x3_h_s, x4_h_s, x5_h_s = x1_t, x2_t, x3_t, x4_t, x5_t

        y = self.up1(x5_t, x4_t)
        y = self.up2(y,    x3_t)
        y = self.up3(y,    x2_t)
        y = self.up4(y,    x1_t)

        pred_depth_initial = self.outc(y)
        pred_depth = pred_depth_initial

        confidence_depth = torch.zeros_like(pred_depth_initial)
        confidence_initial = torch.ones_like(pred_depth_initial)

        x1_h_down = self.cls_down1_intention(x1_h_s, x2_h_s)
        x2_h_down = self.cls_down2_intention(x1_h_down, x3_h_s)
        x3_h_down = self.cls_down3_intention(x2_h_down, x4_h_s)
        x4_h_down = self.cls_down4_intention(x3_h_down, x5_h_s)

        def p(z) : # GAP + Flatten 
            return self.gap(z).view(z.size(0), -1)
        
        # ---- Intention classification from encoder LSTM states ----
        cls_feat = p(x4_h_down)
        cls_out  = self.cls(cls_feat)          # [B, 3]  # [B, 3]      # [B, 3]

        table_feat = p(x4_h_down)
        table_out = self.table(table_feat)

        return pred_depth, pred_depth_initial, confidence_depth, confidence_initial, cls_out, table_out

class UNetTCN_Last_Depth_Cls_Only(nn.Module):
    def __init__(self, bilinear=False, tcn_blocks=(1,1,2,3,3), tcn_kernel=(3,1,1), tcn_causal=True):
        super(UNetTCN_Last_Depth_Cls_Only, self).__init__()
        self.bilinear = bilinear

        # RGB removed
        # self.conv1_rgb = conv_bn_relu(3, 24, kernel=3, stride=1, padding=1,  bn=False)
        self.conv1_depth = conv_bn_relu(1, 8, kernel=3, stride=1, padding=1,  bn=False)
        # In channels change from 32 (24+8) to 8 because rgb features (24 dims) are gone
        self.inc = DoubleConv(8, 32)
        self.down1 = Down(32, 64)
        self.down2 = Down(64, 128)
        self.down3 = Down(128, 256)
        factor = 2 if bilinear else 1
        self.down4 = Down(256, 512 // factor)

        C1, C2, C3, C4, C5 = 32, 64, 128, 256, 512 // factor

        # Temporal TCN at bottleneck (time-only conv)
        self.tcn1 = TemporalTCN(C=C1, blocks=tcn_blocks[0], k_t=tcn_kernel[0], k_h=tcn_kernel[1], k_w=tcn_kernel[2], causal=tcn_causal)
        self.tcn2 = TemporalTCN(C=C2, blocks=tcn_blocks[1], k_t=tcn_kernel[0], k_h=tcn_kernel[1], k_w=tcn_kernel[2], causal=tcn_causal)
        self.tcn3 = TemporalTCN(C=C3, blocks=tcn_blocks[2], k_t=tcn_kernel[0], k_h=tcn_kernel[1], k_w=tcn_kernel[2], causal=tcn_causal)
        self.tcn4 = TemporalTCN(C=C4, blocks=tcn_blocks[3], k_t=tcn_kernel[0], k_h=tcn_kernel[1], k_w=tcn_kernel[2], causal=tcn_causal)
        self.tcn5 = TemporalTCN(C=C5, blocks=tcn_blocks[4], k_t=tcn_kernel[0], k_h=tcn_kernel[1], k_w=tcn_kernel[2], causal=tcn_causal)
        
        self.up1 = Up(512 // factor, 256 // factor, bilinear)
        self.up2 = Up(256 // factor, 128 // factor, bilinear)
        self.up3 = Up(128 // factor, 64 // factor, bilinear)
        self.up4 = Up(64 // factor, 32, bilinear)
        self.outc = OutConv(32, 1)

        self.gap = nn.AdaptiveAvgPool2d((1, 1))

        self.cls_down1_intention = Down_Add(32, 64)
        self.cls_down2_intention = Down_Add(64, 128)
        self.cls_down3_intention = Down_Add(128, 256)
        self.cls_down4_intention = Down_Add(256, 512)

        cls_in_dim = 512

        self.cls = nn.Sequential(nn.Linear(cls_in_dim, 256),
                                nn.Dropout(0.5),
                                nn.ReLU(),
                                nn.Linear(256, 3))

    def forward(self, depth, return_features=False):
        """
        depth: [B, T, 1, H, W]
        """
        # B, T, C_r, H, W = rgb.size() # rgb removed
        B, T, C_d, H, W = depth.size()
        
        # flatten temporal dimension for depth modality
        # rgb_in   = rgb.view(B * T, C_r, H, W)
        depth_in = depth.view(B * T, C_d, H, W)

        # rgb_feat = self.conv1_rgb(rgb_in)
        depth_feat = self.conv1_depth(depth_in)

        # c_in = torch.cat((rgb_feat, depth_feat), dim=1)
        c_in = depth_feat

        x1 = self.inc(c_in)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        # Reshape to sequences for temporal processing: [B, C, T, Hs, Ws]
        def to_seq(x, C, Hs, Ws):
            return x.view(B, T, C, Hs, Ws).permute(0, 2, 1, 3, 4).contiguous()
        
        C1, C2, C3, C4, C5 = x1.size(1), x2.size(1), x3.size(1), x4.size(1), x5.size(1)
        H1, W1 = x1.size(2), x1.size(3)
        H2, W2 = x2.size(2), x2.size(3)
        H3, W3 = x3.size(2), x3.size(3)
        H4, W4 = x4.size(2), x4.size(3)
        H5, W5 = x5.size(2), x5.size(3)

        # Only TCN on bottleneck (fast and sufficient); causal by default
        x1_seq = to_seq(x1, C1, H1, W1)     # [B, C1, T, 224, 224]
        x1_seq = self.tcn1(x1_seq)          # [B, C1, T, 224, 224]
        x2_seq = to_seq(x2, C2, H2, W2)     # [B, C2, T, 112, 112]
        x2_seq = self.tcn2(x2_seq)          # [B, C2, T, 112, 112]
        x3_seq = to_seq(x3, C3, H3, W3)     # [B, C3, T, 56, 56]
        x3_seq = self.tcn3(x3_seq)          # [B, C3, T, 56, 56]
        x4_seq = to_seq(x4, C4, H4, W4)     # [B, C4, T, 28, 28]
        x4_seq = self.tcn4(x4_seq)          # [B, C4, T, 28, 28]
        x5_seq = to_seq(x5, C5, H5, W5)     # [B, C5, T, 14, 14]
        x5_seq = self.tcn5(x5_seq)          # [B, C5, T, 14, 14]

        # Decode each time step independently (treat time as batch)
        def grab_last_feature(x):
            last_feature = x[:,:,-1,:,:]
            return last_feature
            
        x5_t = grab_last_feature(x5_seq)    # [B, C5, 14, 14]
        x4_t = grab_last_feature(x4_seq)    # [B, C4, 28, 28]
        x3_t = grab_last_feature(x3_seq)    # [B, C3, 56, 56]
        x2_t = grab_last_feature(x2_seq)    # [B, C2, 112, 112]
        x1_t = grab_last_feature(x1_seq)    # [B, C1, 224, 224]

        x1_h_s, x2_h_s, x3_h_s, x4_h_s, x5_h_s = x1_t, x2_t, x3_t, x4_t, x5_t

        x1_h_down = self.cls_down1_intention(x1_h_s, x2_h_s)
        x2_h_down = self.cls_down2_intention(x1_h_down, x3_h_s)
        x3_h_down = self.cls_down3_intention(x2_h_down, x4_h_s)
        x4_h_down = self.cls_down4_intention(x3_h_down, x5_h_s)

        def p(z) : # GAP + Flatten 
            return self.gap(z).view(z.size(0), -1)
        
        # ---- Intention classification from encoder LSTM states ----
        cls_feat = p(x4_h_down)
        cls_out  = self.cls(cls_feat)          # [B, 3]  # [B, 3]      # [B, 3]

        if return_features:
            return cls_feat

        return cls_out


# ============================================================
# SlowFast Extension
# ============================================================

class SlowPathway(nn.Module):
    """
    Lightweight Slow Pathway for macro temporal context.

    Processes T_slow depth frames sparsely sampled from a long window
    (e.g. 8 frames every 8 steps = 64 frames ≈ 2.1 s @ 30 Hz) to capture
    whether the hand is approaching or withdrawing from an object.

    β = 1/4 channel ratio vs. the Fast (UNetTCN) path:
      conv(1→8) → DoubleConv(8→16) → Down(16→32) → Down(32→64) → Down(64→128)
      → TemporalTCN(128) → grab last → GAP → [B, 128]

    Input : depth_slow  [B, T_slow, 1, H_slow, W_slow]  (e.g. T_slow=8, H_slow=112)
    Output: slow_feat   [B, 128]
    """

    SLOW_OUT_DIM = 128

    def __init__(self,
                 slow_tcn_blocks: int = 2,
                 slow_tcn_kernel: tuple = (3, 1, 1),
                 slow_tcn_causal: bool = True):
        super(SlowPathway, self).__init__()

        self.slow_conv1  = conv_bn_relu(1,   8,   kernel=3, stride=1, padding=1, bn=False)
        self.slow_inc    = DoubleConv(8,  16)
        self.slow_down1  = Down(16, 32)
        self.slow_down2  = Down(32, 64)
        self.slow_down3  = Down(64, 128)   # bottleneck at H_slow/8

        self.slow_tcn    = TemporalTCN(
            C      = 128,
            blocks = slow_tcn_blocks,
            k_t    = slow_tcn_kernel[0],
            k_h    = slow_tcn_kernel[1],
            k_w    = slow_tcn_kernel[2],
            causal = slow_tcn_causal,
        )
        self.slow_gap = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, depth_slow):
        """
        depth_slow: [B, T_slow, 1, H_slow, W_slow]
        returns   : [B, 128]
        """
        B, T_slow, C_d, H, W = depth_slow.size()
        x = depth_slow.view(B * T_slow, C_d, H, W)

        x = self.slow_conv1(x)    # [B*T, 8,   H,   W  ]
        x = self.slow_inc(x)      # [B*T, 16,  H,   W  ]
        x = self.slow_down1(x)    # [B*T, 32,  H/2, W/2]
        x = self.slow_down2(x)    # [B*T, 64,  H/4, W/4]
        x = self.slow_down3(x)    # [B*T, 128, H/8, W/8]

        _, C, Hs, Ws = x.size()
        x = x.view(B, T_slow, C, Hs, Ws).permute(0, 2, 1, 3, 4).contiguous()
        # [B, 128, T_slow, H/8, W/8]

        x = self.slow_tcn(x)      # [B, 128, T_slow, H/8, W/8]
        x = x[:, :, -1, :, :]    # [B, 128, H/8, W/8]  (grab last frame)

        feat = self.slow_gap(x).view(B, -1)   # [B, 128]
        return feat


class UNetTCN_SlowFast_Cls(nn.Module):
    """
    SlowFast-inspired intention classifier.

    Fast Pathway  : UNetTCN_Last_Depth_Cls_Only (RGB+Depth, 16 frames, 224×224)
                    → fast_feat  [B, 512]
    Slow Pathway  : SlowPathway (Depth-only, T_slow frames sparsely sampled, 112×112)
                    → slow_feat  [B, 128]
    Classifier    : cat([fast_feat, slow_feat]) → Linear(640→256→3)

    Fast-path layer names are IDENTICAL to UNetTCN_Last_Depth_Cls_Only so that
    existing checkpoints can be loaded via load_fast_backbone_only().
    Slow-path layers are under 'slow_pathway.' submodule and are automatically
    skipped by load_fast_backbone_only().
    """

    def __init__(self,
                 bilinear: bool = False,
                 tcn_blocks: tuple = (1, 1, 2, 3, 3),
                 tcn_kernel: tuple = (3, 1, 1),
                 tcn_causal: bool = True,
                 slow_tcn_blocks: int = 2,
                 slow_tcn_kernel: tuple = (3, 1, 1)):
        super(UNetTCN_SlowFast_Cls, self).__init__()
        self.bilinear = bilinear

        # ------------------------------------------------------------------ #
        # FAST PATH  (same layer names as UNetTCN_Last_Depth_Cls_Only)       #
        # ------------------------------------------------------------------ #
        self.conv1_rgb   = conv_bn_relu(3, 24, kernel=3, stride=1, padding=1, bn=False)
        self.conv1_depth = conv_bn_relu(1,  8, kernel=3, stride=1, padding=1, bn=False)
        self.inc    = DoubleConv(32, 32)
        self.down1  = Down(32,  64)
        self.down2  = Down(64,  128)
        self.down3  = Down(128, 256)
        factor      = 2 if bilinear else 1
        self.down4  = Down(256, 512 // factor)

        C1, C2, C3, C4, C5 = 32, 64, 128, 256, 512 // factor

        self.tcn1 = TemporalTCN(C=C1, blocks=tcn_blocks[0], k_t=tcn_kernel[0], k_h=tcn_kernel[1], k_w=tcn_kernel[2], causal=tcn_causal)
        self.tcn2 = TemporalTCN(C=C2, blocks=tcn_blocks[1], k_t=tcn_kernel[0], k_h=tcn_kernel[1], k_w=tcn_kernel[2], causal=tcn_causal)
        self.tcn3 = TemporalTCN(C=C3, blocks=tcn_blocks[2], k_t=tcn_kernel[0], k_h=tcn_kernel[1], k_w=tcn_kernel[2], causal=tcn_causal)
        self.tcn4 = TemporalTCN(C=C4, blocks=tcn_blocks[3], k_t=tcn_kernel[0], k_h=tcn_kernel[1], k_w=tcn_kernel[2], causal=tcn_causal)
        self.tcn5 = TemporalTCN(C=C5, blocks=tcn_blocks[4], k_t=tcn_kernel[0], k_h=tcn_kernel[1], k_w=tcn_kernel[2], causal=tcn_causal)

        # Decoder layers kept for weight-compatibility with old checkpoints; not used in forward.
        self.up1  = Up(512 // factor, 256 // factor, bilinear)
        self.up2  = Up(256 // factor, 128 // factor, bilinear)
        self.up3  = Up(128 // factor,  64 // factor, bilinear)
        self.up4  = Up( 64 // factor, 32,            bilinear)
        self.outc = OutConv(32, 1)

        self.gap  = nn.AdaptiveAvgPool2d((1, 1))

        self.cls_down1_intention = Down_Add(32,  64)
        self.cls_down2_intention = Down_Add(64,  128)
        self.cls_down3_intention = Down_Add(128, 256)
        self.cls_down4_intention = Down_Add(256, 512)

        # ------------------------------------------------------------------ #
        # SLOW PATH                                                           #
        # ------------------------------------------------------------------ #
        self.slow_pathway = SlowPathway(
            slow_tcn_blocks = slow_tcn_blocks,
            slow_tcn_kernel = slow_tcn_kernel,
            slow_tcn_causal = True,
        )

        # ------------------------------------------------------------------ #
        # COMBINED CLASSIFIER  (512 fast + 128 slow = 640)                   #
        # ------------------------------------------------------------------ #
        self.cls = nn.Sequential(
            nn.Linear(512 + SlowPathway.SLOW_OUT_DIM, 256),
            nn.Dropout(0.5),
            nn.ReLU(),
            nn.Linear(256, 3),
        )

    def forward(self, rgb, depth, depth_slow):
        """
        rgb        : [B, T,      3, H,      W     ]   e.g. T=16, H=W=224
        depth      : [B, T,      1, H,      W     ]
        depth_slow : [B, T_slow, 1, H_slow, W_slow]   e.g. T_slow=8, H_slow=112
        returns    : logits  [B, 3]
        """
        B, T, C_r, H, W = rgb.size()
        _, _, C_d, _, _ = depth.size()

        # ---- Fast path: spatial encoder ----
        rgb_in   = rgb.view(B * T, C_r, H, W)
        depth_in = depth.view(B * T, C_d, H, W)

        rgb_feat   = self.conv1_rgb(rgb_in)                        # [B*T, 24, H,    W   ]
        depth_feat = self.conv1_depth(depth_in)                    # [B*T,  8, H,    W   ]
        c_in       = torch.cat((rgb_feat, depth_feat), dim=1)      # [B*T, 32, H,    W   ]

        x1 = self.inc(c_in)    # [B*T,  32, H,    W   ]
        x2 = self.down1(x1)   # [B*T,  64, H/2,  W/2 ]
        x3 = self.down2(x2)   # [B*T, 128, H/4,  W/4 ]
        x4 = self.down3(x3)   # [B*T, 256, H/8,  W/8 ]
        x5 = self.down4(x4)   # [B*T, 512, H/16, W/16]

        # ---- Fast path: temporal TCN ----
        def to_seq(x):
            C, Hs, Ws = x.size(1), x.size(2), x.size(3)
            return x.view(B, T, C, Hs, Ws).permute(0, 2, 1, 3, 4).contiguous()

        x1_seq = self.tcn1(to_seq(x1))   # [B,  32, T, H,    W   ]
        x2_seq = self.tcn2(to_seq(x2))   # [B,  64, T, H/2,  W/2 ]
        x3_seq = self.tcn3(to_seq(x3))   # [B, 128, T, H/4,  W/4 ]
        x4_seq = self.tcn4(to_seq(x4))   # [B, 256, T, H/8,  W/8 ]
        x5_seq = self.tcn5(to_seq(x5))   # [B, 512, T, H/16, W/16]

        # ---- Fast path: grab last frame ----
        def last(x): return x[:, :, -1, :, :]

        x1_t = last(x1_seq)   # [B,  32, H,    W   ]
        x2_t = last(x2_seq)   # [B,  64, H/2,  W/2 ]
        x3_t = last(x3_seq)   # [B, 128, H/4,  W/4 ]
        x4_t = last(x4_seq)   # [B, 256, H/8,  W/8 ]
        x5_t = last(x5_seq)   # [B, 512, H/16, W/16]

        # ---- Fast path: hierarchical spatial fusion cascade ----
        d1 = self.cls_down1_intention(x1_t, x2_t)   # [B,  64, H/2,  W/2 ]
        d2 = self.cls_down2_intention(d1,   x3_t)   # [B, 128, H/4,  W/4 ]
        d3 = self.cls_down3_intention(d2,   x4_t)   # [B, 256, H/8,  W/8 ]
        d4 = self.cls_down4_intention(d3,   x5_t)   # [B, 512, H/16, W/16]

        fast_feat = self.gap(d4).view(B, -1)          # [B, 512]

        # ---- Slow path ----
        slow_feat = self.slow_pathway(depth_slow)     # [B, 128]

        # ---- Combined classification ----
        combined = torch.cat([fast_feat, slow_feat], dim=1)   # [B, 640]
        return self.cls(combined)                              # [B, 3]


class UNetTCN_Last_Depth_Cls_V3_Only(nn.Module):
    def __init__(self, bilinear=False, tcn_blocks=(1,1,2,3,3), tcn_kernel=(3,1,1), tcn_causal=True):
        super(UNetTCN_Last_Depth_Cls_V3_Only, self).__init__()
        self.bilinear = bilinear

        self.conv1_depth = conv_bn_relu(1, 8, kernel=3, stride=1, padding=1,  bn=False)
        self.inc = DoubleConv(8, 32)
        self.down1 = Down(32, 64)
        self.down2 = Down(64, 128)
        self.down3 = Down(128, 256)
        factor = 2 if bilinear else 1
        self.down4 = Down(256, 512 // factor)

        C1, C2, C3, C4, C5 = 32, 64, 128, 256, 512 // factor

        # Temporal TCN at bottleneck (time-only conv)
        self.tcn1 = TemporalTCN(C=C1, blocks=tcn_blocks[0], k_t=tcn_kernel[0], k_h=tcn_kernel[1], k_w=tcn_kernel[2], causal=tcn_causal)
        self.tcn2 = TemporalTCN(C=C2, blocks=tcn_blocks[1], k_t=tcn_kernel[0], k_h=tcn_kernel[1], k_w=tcn_kernel[2], causal=tcn_causal)
        self.tcn3 = TemporalTCN(C=C3, blocks=tcn_blocks[2], k_t=tcn_kernel[0], k_h=tcn_kernel[1], k_w=tcn_kernel[2], causal=tcn_causal)
        self.tcn4 = TemporalTCN(C=C4, blocks=tcn_blocks[3], k_t=tcn_kernel[0], k_h=tcn_kernel[1], k_w=tcn_kernel[2], causal=tcn_causal)
        self.tcn5 = TemporalTCN(C=C5, blocks=tcn_blocks[4], k_t=tcn_kernel[0], k_h=tcn_kernel[1], k_w=tcn_kernel[2], causal=tcn_causal)
        
        self.up1 = Up(512 // factor, 256 // factor, bilinear)
        self.up2 = Up(256 // factor, 128 // factor, bilinear)
        self.up3 = Up(128 // factor, 64 // factor, bilinear)
        self.up4 = Up(64 // factor, 32, bilinear)
        self.outc = OutConv(32, 1)

        # ----- SE attention on decoder features -----
        self.se_cls1 = SEBlock(64,  r=8)    # matches cls_down1 output channels
        self.se_cls2 = SEBlock(128, r=8)
        self.se_cls3 = SEBlock(256, r=8)
        self.se_cls4 = SEBlock(512, r=8)

        self.gap = nn.AdaptiveAvgPool2d((1, 1))

        self.cls_down1_intention = Down_Add(32, 64)
        self.cls_down2_intention = Down_Add(64, 128)
        self.cls_down3_intention = Down_Add(128, 256)
        self.cls_down4_intention = Down_Add(256, 512)

        cls_in_dim = 512

        self.cls = nn.Sequential(nn.Linear(cls_in_dim, 256),
                                nn.Dropout(0.5),
                                nn.ReLU(),
                                nn.Linear(256, 3))

    def forward(self, depth, return_features=False):
        """
        depth: [B, T, 1, H, W]
        """
        B, T, C_d, H, W = depth.size()
        
        # flatten temporal dimension for each modality
        depth_in = depth.view(B * T, C_d, H, W)

        depth_feat = self.conv1_depth(depth_in)

        c_in = depth_feat
    
        x1 = self.inc(c_in)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        # Reshape to sequences for temporal processing: [B, C, T, Hs, Ws]
        def to_seq(x, C, Hs, Ws):
            return x.view(B, T, C, Hs, Ws).permute(0, 2, 1, 3, 4).contiguous()
        
        C1, C2, C3, C4, C5 = x1.size(1), x2.size(1), x3.size(1), x4.size(1), x5.size(1)
        H1, W1 = x1.size(2), x1.size(3)
        H2, W2 = x2.size(2), x2.size(3)
        H3, W3 = x3.size(2), x3.size(3)
        H4, W4 = x4.size(2), x4.size(3)
        H5, W5 = x5.size(2), x5.size(3)

        # Only TCN on bottleneck (fast and sufficient); causal by default
        x1_seq = to_seq(x1, C1, H1, W1)     # [B, C1, T, 224, 224]
        x1_seq = self.tcn1(x1_seq)          # [B, C1, T, 224, 224]
        x2_seq = to_seq(x2, C2, H2, W2)     # [B, C2, T, 112, 112]
        x2_seq = self.tcn2(x2_seq)          # [B, C2, T, 112, 112]
        x3_seq = to_seq(x3, C3, H3, W3)     # [B, C3, T, 56, 56]
        x3_seq = self.tcn3(x3_seq)          # [B, C3, T, 56, 56]
        x4_seq = to_seq(x4, C4, H4, W4)     # [B, C4, T, 28, 28]
        x4_seq = self.tcn4(x4_seq)          # [B, C4, T, 28, 28]
        x5_seq = to_seq(x5, C5, H5, W5)     # [B, C5, T, 14, 14]
        x5_seq = self.tcn5(x5_seq)          # [B, C5, T, 14, 14]

        # Decode each time step independently (treat time as batch)
        def grab_last_feature(x):
            last_feature = x[:,:,-1,:,:]
            return last_feature
            
        x5_t = grab_last_feature(x5_seq)    # [B, C5, 14, 14]
        x4_t = grab_last_feature(x4_seq)    # [B, C4, 28, 28]
        x3_t = grab_last_feature(x3_seq)    # [B, C3, 56, 56]
        x2_t = grab_last_feature(x2_seq)    # [B, C2, 112, 112]
        x1_t = grab_last_feature(x1_seq)    # [B, C1, 224, 224]

        x1_h_s, x2_h_s, x3_h_s, x4_h_s, x5_h_s = x1_t, x2_t, x3_t, x4_t, x5_t

        x1_h_down = self.cls_down1_intention(x1_h_s, x2_h_s)
        x1_h_down = self.se_cls1(x1_h_down)
        x2_h_down = self.cls_down2_intention(x1_h_down, x3_h_s)
        x2_h_down = self.se_cls2(x2_h_down)
        x3_h_down = self.cls_down3_intention(x2_h_down, x4_h_s)
        x3_h_down = self.se_cls3(x3_h_down)
        x4_h_down = self.cls_down4_intention(x3_h_down, x5_h_s)
        x4_h_down = self.se_cls4(x4_h_down)

        def p(z) : # GAP + Flatten 
            return self.gap(z).view(z.size(0), -1)
        
        # ---- Intention classification from encoder LSTM states ----
        cls_feat = p(x4_h_down)
        if return_features:
            return cls_feat
        cls_out  = self.cls(cls_feat)          # [B, 3]  # [B, 3]      # [B, 3]

        return cls_out