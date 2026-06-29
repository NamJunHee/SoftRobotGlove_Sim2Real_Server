import torch.nn as nn
import torch
import torch.nn.functional as F
from .unet_modules import *
from .conv_lstm import *

class UNetConvLSTM(nn.Module):
    def __init__(self, bilinear=False):
        super(UNetConvLSTM, self).__init__()
        self.bilinear = bilinear

        self.conv1_rgb = conv_bn_relu(3, 24, kernel=3, stride=1, padding=1,  bn=False)
        self.conv1_depth = conv_bn_relu(1, 8, kernel=3, stride=1, padding=1,  bn=False)
        self.inc = DoubleConv(32, 32)
        self.down1 = Down(32, 64)
        self.down2 = Down(64, 128)
        self.down3 = Down(128, 256)
        factor = 2 if bilinear else 1
        self.down4 = Down(256, 512 // factor)

        self.convlstm1 = ConvLSTM(32, [32], (3, 3), 1, True, True, False)
        self.convlstm2 = ConvLSTM(64, [64], (3, 3), 1, True, True, False)
        self.convlstm3 = ConvLSTM(128, [128], (3, 3), 1, True, True, False)
        self.convlstm4 = ConvLSTM(256, [256], (3, 3), 1, True, True, False)
        self.convlstm5 = ConvLSTM(512, [512], (3, 3), 1, True, True, False)

        self.up1 = Up(512, 256 // factor, bilinear)
        self.up2 = Up(256, 128 // factor, bilinear)
        self.up3 = Up(128, 64 // factor, bilinear)
        self.up4 = Up(64, 32, bilinear)
        self.outc = OutConv(32, 1)

        self.gap = nn.AdaptiveAvgPool2d((1, 1))

        self.cls = nn.Sequential(nn.Linear(512, 256),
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

        x1_reshaped = x1.view(B, T, x1.size()[1], x1.size()[2], x1.size()[3])
        x2_reshaped = x2.view(B, T, x2.size()[1], x2.size()[2], x2.size()[3])
        x3_reshaped = x3.view(B, T, x3.size()[1], x3.size()[2], x3.size()[3])
        x4_reshaped = x4.view(B, T, x4.size()[1], x4.size()[2], x4.size()[3])
        x5_reshaped = x5.view(B, T, x5.size()[1], x5.size()[2], x5.size()[3])

        _, x1_last_states = self.convlstm1(x1_reshaped)
        x1_h = x1_last_states[0][0]

        _, x2_last_states = self.convlstm2(x2_reshaped)
        x2_h = x2_last_states[0][0]

        _, x3_last_states = self.convlstm3(x3_reshaped)
        x3_h = x3_last_states[0][0]

        _, x4_last_states = self.convlstm4(x4_reshaped)
        x4_h = x4_last_states[0][0]

        _, x5_last_states = self.convlstm5(x5_reshaped)
        x5_h = x5_last_states[0][0]

        x = self.up1(x5_h, x4_h)
        x = self.up2(x, x3_h)
        x = self.up3(x, x2_h)
        x = self.up4(x, x1_h)

        pred_depth_initial = self.outc(x)
        pred_depth = pred_depth_initial

        confidence_depth = torch.zeros_like(pred_depth_initial)
        confidence_initial = torch.ones_like(pred_depth_initial)

        return pred_depth, pred_depth_initial, confidence_depth, confidence_initial
    

class UNetConvLSTM_Cls(nn.Module):
    def __init__(self, bilinear=False):
        super(UNetConvLSTM_Cls, self).__init__()
        self.bilinear = bilinear

        self.conv1_rgb = conv_bn_relu(3, 24, kernel=3, stride=1, padding=1,  bn=False)
        self.conv1_depth = conv_bn_relu(1, 8, kernel=3, stride=1, padding=1,  bn=False)
        self.inc = DoubleConv(32, 32)
        self.down1 = Down(32, 64)
        self.down2 = Down(64, 128)
        self.down3 = Down(128, 256)
        factor = 2 if bilinear else 1
        self.down4 = Down(256, 512 // factor)

        self.convlstm1 = ConvLSTM(32, [32], (3, 3), 1, True, True, False)
        self.convlstm2 = ConvLSTM(64, [64], (3, 3), 1, True, True, False)
        self.convlstm3 = ConvLSTM(128, [128], (3, 3), 1, True, True, False)
        self.convlstm4 = ConvLSTM(256, [256], (3, 3), 1, True, True, False)
        self.convlstm5 = ConvLSTM(512, [512], (3, 3), 1, True, True, False)

        self.up1 = Up(512, 256 // factor, bilinear)
        self.up2 = Up(256, 128 // factor, bilinear)
        self.up3 = Up(128, 64 // factor, bilinear)
        self.up4 = Up(64, 32, bilinear)
        self.outc = OutConv(32, 1)

        self.gap = nn.AdaptiveAvgPool2d((1, 1))

        self.cls = nn.Sequential(nn.Linear(512, 256),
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

        x1_reshaped = x1.view(B, T, x1.size()[1], x1.size()[2], x1.size()[3])
        x2_reshaped = x2.view(B, T, x2.size()[1], x2.size()[2], x2.size()[3])
        x3_reshaped = x3.view(B, T, x3.size()[1], x3.size()[2], x3.size()[3])
        x4_reshaped = x4.view(B, T, x4.size()[1], x4.size()[2], x4.size()[3])
        x5_reshaped = x5.view(B, T, x5.size()[1], x5.size()[2], x5.size()[3])

        _, x1_last_states = self.convlstm1(x1_reshaped)
        x1_h = x1_last_states[0][0]

        _, x2_last_states = self.convlstm2(x2_reshaped)
        x2_h = x2_last_states[0][0]

        _, x3_last_states = self.convlstm3(x3_reshaped)
        x3_h = x3_last_states[0][0]

        _, x4_last_states = self.convlstm4(x4_reshaped)
        x4_h = x4_last_states[0][0]

        _, x5_last_states = self.convlstm5(x5_reshaped)
        x5_h = x5_last_states[0][0]

        x = self.up1(x5_h, x4_h)
        x = self.up2(x, x3_h)
        x = self.up3(x, x2_h)
        x = self.up4(x, x1_h)

        pred_depth_initial = self.outc(x)
        pred_depth = pred_depth_initial

        confidence_depth = torch.zeros_like(pred_depth_initial)
        confidence_initial = torch.ones_like(pred_depth_initial)
        
        cls_out = self.gap(x5_h)
        cls_out = torch.reshape(cls_out, (-1, x5_h.size(1)))
        cls_out = self.cls(cls_out)

        return pred_depth, pred_depth_initial, confidence_depth, confidence_initial, cls_out
    
class UNetConvLSTM_Cls_V2(nn.Module):
    def __init__(self, bilinear=False):
        super(UNetConvLSTM_Cls_V2, self).__init__()
        self.bilinear = bilinear

        self.conv1_rgb = conv_bn_relu(3, 24, kernel=3, stride=1, padding=1,  bn=False)
        self.conv1_depth = conv_bn_relu(1, 8, kernel=3, stride=1, padding=1,  bn=False)
        self.inc = DoubleConv(32, 32)
        self.down1 = Down(32, 64)
        self.down2 = Down(64, 128)
        self.down3 = Down(128, 256)
        factor = 2 if bilinear else 1
        self.down4 = Down(256, 512 // factor)

        self.convlstm1 = ConvLSTM(32, [32], (3, 3), 1, True, True, False)
        self.convlstm2 = ConvLSTM(64, [64], (3, 3), 1, True, True, False)
        self.convlstm3 = ConvLSTM(128, [128], (3, 3), 1, True, True, False)
        self.convlstm4 = ConvLSTM(256, [256], (3, 3), 1, True, True, False)
        self.convlstm5 = ConvLSTM(512, [512], (3, 3), 1, True, True, False)

        self.up1 = Up(512, 256 // factor, bilinear)
        self.up2 = Up(256, 128 // factor, bilinear)
        self.up3 = Up(128, 64 // factor, bilinear)
        self.up4 = Up(64, 32, bilinear)
        self.outc = OutConv(32, 1)

        self.gap = nn.AdaptiveAvgPool2d((1, 1))

        self.cls = nn.Sequential(nn.Linear(32, 256),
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

        x1_reshaped = x1.view(B, T, x1.size()[1], x1.size()[2], x1.size()[3])
        x2_reshaped = x2.view(B, T, x2.size()[1], x2.size()[2], x2.size()[3])
        x3_reshaped = x3.view(B, T, x3.size()[1], x3.size()[2], x3.size()[3])
        x4_reshaped = x4.view(B, T, x4.size()[1], x4.size()[2], x4.size()[3])
        x5_reshaped = x5.view(B, T, x5.size()[1], x5.size()[2], x5.size()[3])

        _, x1_last_states = self.convlstm1(x1_reshaped)
        x1_h = x1_last_states[0][0]

        _, x2_last_states = self.convlstm2(x2_reshaped)
        x2_h = x2_last_states[0][0]

        _, x3_last_states = self.convlstm3(x3_reshaped)
        x3_h = x3_last_states[0][0]

        _, x4_last_states = self.convlstm4(x4_reshaped)
        x4_h = x4_last_states[0][0]

        _, x5_last_states = self.convlstm5(x5_reshaped)
        x5_h = x5_last_states[0][0]

        x = self.up1(x5_h, x4_h)
        x = self.up2(x, x3_h)
        x = self.up3(x, x2_h)
        x = self.up4(x, x1_h)

        pred_depth_initial = self.outc(x)
        pred_depth = pred_depth_initial
        confidence_depth = torch.zeros_like(pred_depth_initial)
        confidence_initial = torch.ones_like(pred_depth_initial)
        
        # ---- Intention classification on decoder output x ----
        cls_feat = self.gap(x)                 # [B, 32, 1, 1]
        cls_feat = cls_feat.view(B, -1)        # [B, 32]
        cls_out  = self.cls(cls_feat)          # [B, 3]

        return pred_depth, pred_depth_initial, confidence_depth, confidence_initial, cls_out

class UNetConvLSTM_Cls_V3(nn.Module):
    def __init__(self, bilinear=False):
        super(UNetConvLSTM_Cls_V3, self).__init__()
        self.bilinear = bilinear

        self.conv1_rgb = conv_bn_relu(3, 24, kernel=3, stride=1, padding=1,  bn=False)
        self.conv1_depth = conv_bn_relu(1, 8, kernel=3, stride=1, padding=1,  bn=False)
        self.inc = DoubleConv(32, 32)
        self.down1 = Down(32, 64)
        self.down2 = Down(64, 128)
        self.down3 = Down(128, 256)
        factor = 2 if bilinear else 1
        self.down4 = Down(256, 512 // factor)

        self.convlstm1 = ConvLSTM(32, [32], (3, 3), 1, True, True, False)
        self.convlstm2 = ConvLSTM(64, [64], (3, 3), 1, True, True, False)
        self.convlstm3 = ConvLSTM(128, [128], (3, 3), 1, True, True, False)
        self.convlstm4 = ConvLSTM(256, [256], (3, 3), 1, True, True, False)
        self.convlstm5 = ConvLSTM(512 // factor, [512 // factor], (3, 3), 1, True, True, False)

        self.up1 = Up(512 // factor, 256 // factor, bilinear)
        self.up2 = Up(256 // factor, 128 // factor, bilinear)
        self.up3 = Up(128 // factor, 64 // factor, bilinear)
        self.up4 = Up(64 // factor, 32, bilinear)
        self.outc = OutConv(32, 1)

        self.gap = nn.AdaptiveAvgPool2d((1, 1))

        cls_in_dim = 32 + 64 + 128 + 256 + (512 // factor)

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

        x1_reshaped = x1.view(B, T, x1.size()[1], x1.size()[2], x1.size()[3])
        x2_reshaped = x2.view(B, T, x2.size()[1], x2.size()[2], x2.size()[3])
        x3_reshaped = x3.view(B, T, x3.size()[1], x3.size()[2], x3.size()[3])
        x4_reshaped = x4.view(B, T, x4.size()[1], x4.size()[2], x4.size()[3])
        x5_reshaped = x5.view(B, T, x5.size()[1], x5.size()[2], x5.size()[3])

        _, x1_last_states = self.convlstm1(x1_reshaped)
        x1_h = x1_last_states[0][0]

        _, x2_last_states = self.convlstm2(x2_reshaped)
        x2_h = x2_last_states[0][0]

        _, x3_last_states = self.convlstm3(x3_reshaped)
        x3_h = x3_last_states[0][0]

        _, x4_last_states = self.convlstm4(x4_reshaped)
        x4_h = x4_last_states[0][0]

        _, x5_last_states = self.convlstm5(x5_reshaped)
        x5_h = x5_last_states[0][0]

        x = self.up1(x5_h, x4_h)
        x = self.up2(x, x3_h)
        x = self.up3(x, x2_h)
        x = self.up4(x, x1_h)

        pred_depth_initial = self.outc(x)
        pred_depth = pred_depth_initial
        confidence_depth = torch.zeros_like(pred_depth_initial)
        confidence_initial = torch.ones_like(pred_depth_initial)
        
        def p(z) : # GAP + Flatten 
            return self.gap(z).view(z.size(0), -1)
        
        # ---- Intention classification from encoder LSTM states ----
        cls_feat = torch.cat([p(x1_h), p(x2_h), p(x3_h), p(x4_h), p(x5_h)], dim=1) # [B, cls_in_dim]
        cls_out  = self.cls(cls_feat)          # [B, 3]

        return pred_depth, pred_depth_initial, confidence_depth, confidence_initial, cls_out
    
class UNetConvLSTM_Cls_V4(nn.Module):
    def __init__(self, bilinear=False):
        super(UNetConvLSTM_Cls_V4, self).__init__()
        self.bilinear = bilinear

        self.conv1_rgb = conv_bn_relu(3, 24, kernel=3, stride=1, padding=1,  bn=False)
        self.conv1_depth = conv_bn_relu(1, 8, kernel=3, stride=1, padding=1,  bn=False)
        self.inc = DoubleConv(32, 32)
        self.down1 = Down(32, 64)
        self.down2 = Down(64, 128)
        self.down3 = Down(128, 256)
        factor = 2 if bilinear else 1
        self.down4 = Down(256, 512 // factor)

        self.convlstm1 = ConvLSTM(32, [32], (3, 3), 1, True, True, False)
        self.convlstm2 = ConvLSTM(64, [64], (3, 3), 1, True, True, False)
        self.convlstm3 = ConvLSTM(128, [128], (3, 3), 1, True, True, False)
        self.convlstm4 = ConvLSTM(256, [256], (3, 3), 1, True, True, False)
        self.convlstm5 = ConvLSTM(512 // factor, [512 // factor], (3, 3), 1, True, True, False)

        self.up1 = Up(512 // factor, 256 // factor, bilinear)
        self.up2 = Up(256 // factor, 128 // factor, bilinear)
        self.up3 = Up(128 // factor, 64 // factor, bilinear)
        self.up4 = Up(64 // factor, 32, bilinear)
        self.outc = OutConv(32, 1)

        self.down1_intention = nn.Sequential(
            Down(32,64),
            Down(64, 128),
            Down(128, 256),
            Down(256, 512)
        )
        self.down2_intention = nn.Sequential(
            Down(64, 128),
            Down(128, 256),
            Down(256, 512)
        )
        self.down3_intention = nn.Sequential(
            Down(128, 256),
            Down(256, 512)
        )

        self.down4_intention = nn.Sequential(
            Down(256, 512)
        )

        self.gap = nn.AdaptiveAvgPool2d((1, 1))

        cls_in_dim = 512 + 512 + 512 + 512 + (512 // factor)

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

        x1_reshaped = x1.view(B, T, x1.size()[1], x1.size()[2], x1.size()[3])
        x2_reshaped = x2.view(B, T, x2.size()[1], x2.size()[2], x2.size()[3])
        x3_reshaped = x3.view(B, T, x3.size()[1], x3.size()[2], x3.size()[3])
        x4_reshaped = x4.view(B, T, x4.size()[1], x4.size()[2], x4.size()[3])
        x5_reshaped = x5.view(B, T, x5.size()[1], x5.size()[2], x5.size()[3])

        _, x1_last_states = self.convlstm1(x1_reshaped)
        x1_h = x1_last_states[0][0]

        _, x2_last_states = self.convlstm2(x2_reshaped)
        x2_h = x2_last_states[0][0]

        _, x3_last_states = self.convlstm3(x3_reshaped)
        x3_h = x3_last_states[0][0]

        _, x4_last_states = self.convlstm4(x4_reshaped)
        x4_h = x4_last_states[0][0]

        _, x5_last_states = self.convlstm5(x5_reshaped)
        x5_h = x5_last_states[0][0]

        x = self.up1(x5_h, x4_h)
        x = self.up2(x, x3_h)
        x = self.up3(x, x2_h)
        x = self.up4(x, x1_h)

        pred_depth_initial = self.outc(x)
        pred_depth = pred_depth_initial

        confidence_depth = torch.zeros_like(pred_depth_initial)
        confidence_initial = torch.ones_like(pred_depth_initial)
        
        x1_h_down = self.down1_intention(x1_h)
        x2_h_down = self.down2_intention(x2_h)
        x3_h_down = self.down3_intention(x3_h)
        x4_h_down = self.down4_intention(x4_h)
        x5_h_down = x5_h

        def p(z) : # GAP + Flatten 
            return self.gap(z).view(z.size(0), -1)
        
        # ---- Intention classification from encoder LSTM states ----
        cls_feat = torch.cat([p(x1_h_down), p(x2_h_down), p(x3_h_down), p(x4_h_down), p(x5_h_down)], dim=1) # [B, cls_in_dim]
        cls_out  = self.cls(cls_feat)          # [B, 3]

        
        return pred_depth, pred_depth_initial, confidence_depth, confidence_initial, cls_out

class UNetConvLSTM_Cls_V5(nn.Module):
    def __init__(self, bilinear=False):
        super(UNetConvLSTM_Cls_V5, self).__init__()
        self.bilinear = bilinear

        self.conv1_rgb = conv_bn_relu(3, 24, kernel=3, stride=1, padding=1,  bn=False)
        self.conv1_depth = conv_bn_relu(1, 8, kernel=3, stride=1, padding=1,  bn=False)
        self.inc = DoubleConv(32, 32)
        self.down1 = Down(32, 64)
        self.down2 = Down(64, 128)
        self.down3 = Down(128, 256)
        factor = 2 if bilinear else 1
        self.down4 = Down(256, 512 // factor)

        self.convlstm1 = ConvLSTM(32, [32], (3, 3), 1, True, True, False)
        self.convlstm2 = ConvLSTM(64, [64], (3, 3), 1, True, True, False)
        self.convlstm3 = ConvLSTM(128, [128], (3, 3), 1, True, True, False)
        self.convlstm4 = ConvLSTM(256, [256], (3, 3), 1, True, True, False)
        self.convlstm5 = ConvLSTM(512 // factor, [512 // factor], (3, 3), 1, True, True, False)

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

        x1_reshaped = x1.view(B, T, x1.size()[1], x1.size()[2], x1.size()[3])
        x2_reshaped = x2.view(B, T, x2.size()[1], x2.size()[2], x2.size()[3])
        x3_reshaped = x3.view(B, T, x3.size()[1], x3.size()[2], x3.size()[3])
        x4_reshaped = x4.view(B, T, x4.size()[1], x4.size()[2], x4.size()[3])
        x5_reshaped = x5.view(B, T, x5.size()[1], x5.size()[2], x5.size()[3])

        _, x1_last_states = self.convlstm1(x1_reshaped)
        x1_h = x1_last_states[0][0]

        _, x2_last_states = self.convlstm2(x2_reshaped)
        x2_h = x2_last_states[0][0]

        _, x3_last_states = self.convlstm3(x3_reshaped)
        x3_h = x3_last_states[0][0]

        _, x4_last_states = self.convlstm4(x4_reshaped)
        x4_h = x4_last_states[0][0]

        _, x5_last_states = self.convlstm5(x5_reshaped)
        x5_h = x5_last_states[0][0]

        x1_h_s, x2_h_s, x3_h_s, x4_h_s, x5_h_s = x1_h, x2_h, x3_h, x4_h, x5_h

        x = self.up1(x5_h, x4_h)
        x = self.up2(x, x3_h)
        x = self.up3(x, x2_h)
        x = self.up4(x, x1_h)

        pred_depth_initial = self.outc(x)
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

class UNetConvLSTM_Cls_Only(nn.Module):
    def __init__(self, bilinear=False):
        super(UNetConvLSTM_Cls_Only, self).__init__()
        self.bilinear = bilinear

        self.conv1_rgb = conv_bn_relu(3, 24, kernel=3, stride=1, padding=1,  bn=False)
        self.conv1_depth = conv_bn_relu(1, 8, kernel=3, stride=1, padding=1,  bn=False)
        self.inc = DoubleConv(32, 32)
        self.down1 = Down(32, 64)
        self.down2 = Down(64, 128)
        self.down3 = Down(128, 256)
        factor = 2 if bilinear else 1
        self.down4 = Down(256, 512 // factor)

        self.convlstm1 = ConvLSTM(32, [32], (3, 3), 1, True, True, False)
        self.convlstm2 = ConvLSTM(64, [64], (3, 3), 1, True, True, False)
        self.convlstm3 = ConvLSTM(128, [128], (3, 3), 1, True, True, False)
        self.convlstm4 = ConvLSTM(256, [256], (3, 3), 1, True, True, False)
        self.convlstm5 = ConvLSTM(512 // factor, [512 // factor], (3, 3), 1, True, True, False)

        self.up1 = Up(512 // factor, 256 // factor, bilinear)
        self.up2 = Up(256 // factor, 128 // factor, bilinear)
        self.up3 = Up(128 // factor, 64 // factor, bilinear)
        self.up4 = Up(64 // factor, 32, bilinear)
        self.outc = OutConv(32, 1)

        self.gap = nn.AdaptiveAvgPool2d((1, 1))

        cls_in_dim = 32 + 64 + 128 + 256 + (512 // factor)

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

        x1_reshaped = x1.view(B, T, x1.size()[1], x1.size()[2], x1.size()[3])
        x2_reshaped = x2.view(B, T, x2.size()[1], x2.size()[2], x2.size()[3])
        x3_reshaped = x3.view(B, T, x3.size()[1], x3.size()[2], x3.size()[3])
        x4_reshaped = x4.view(B, T, x4.size()[1], x4.size()[2], x4.size()[3])
        x5_reshaped = x5.view(B, T, x5.size()[1], x5.size()[2], x5.size()[3])

        _, x1_last_states = self.convlstm1(x1_reshaped)
        x1_h = x1_last_states[0][0]

        _, x2_last_states = self.convlstm2(x2_reshaped)
        x2_h = x2_last_states[0][0]

        _, x3_last_states = self.convlstm3(x3_reshaped)
        x3_h = x3_last_states[0][0]

        _, x4_last_states = self.convlstm4(x4_reshaped)
        x4_h = x4_last_states[0][0]

        _, x5_last_states = self.convlstm5(x5_reshaped)
        x5_h = x5_last_states[0][0]
        
        def p(z) : # GAP + Flatten 
            return self.gap(z).view(z.size(0), -1)
        
        # ---- Intention classification from encoder LSTM states ----
        cls_feat = torch.cat([p(x1_h), p(x2_h), p(x3_h), p(x4_h), p(x5_h)], dim=1) # [B, cls_in_dim]
        cls_out  = self.cls(cls_feat)          # [B, 3]

        return cls_out
    
class UNetConvLSTM_Cls_Only_V4(nn.Module):
    def __init__(self, bilinear=False):
        super(UNetConvLSTM_Cls_Only_V4, self).__init__()
        self.bilinear = bilinear

        self.conv1_rgb = conv_bn_relu(3, 24, kernel=3, stride=1, padding=1,  bn=False)
        self.conv1_depth = conv_bn_relu(1, 8, kernel=3, stride=1, padding=1,  bn=False)
        self.inc = DoubleConv(32, 32)
        self.down1 = Down(32, 64)
        self.down2 = Down(64, 128)
        self.down3 = Down(128, 256)
        factor = 2 if bilinear else 1
        self.down4 = Down(256, 512 // factor)

        self.convlstm1 = ConvLSTM(32, [32], (3, 3), 1, True, True, False)
        self.convlstm2 = ConvLSTM(64, [64], (3, 3), 1, True, True, False)
        self.convlstm3 = ConvLSTM(128, [128], (3, 3), 1, True, True, False)
        self.convlstm4 = ConvLSTM(256, [256], (3, 3), 1, True, True, False)
        self.convlstm5 = ConvLSTM(512 // factor, [512 // factor], (3, 3), 1, True, True, False)

        self.up1 = Up(512 // factor, 256 // factor, bilinear)
        self.up2 = Up(256 // factor, 128 // factor, bilinear)
        self.up3 = Up(128 // factor, 64 // factor, bilinear)
        self.up4 = Up(64 // factor, 32, bilinear)
        self.outc = OutConv(32, 1)

        self.gap = nn.AdaptiveAvgPool2d((1, 1))

        self.down1_intention = nn.Sequential(
            Down(32,64),
            Down(64, 128),
            Down(128, 256),
            Down(256, 512)
        )
        self.down2_intention = nn.Sequential(
            Down(64, 128),
            Down(128, 256),
            Down(256, 512)
        )
        self.down3_intention = nn.Sequential(
            Down(128, 256),
            Down(256, 512)
        )

        self.down4_intention = nn.Sequential(
            Down(256, 512)
        )

        cls_in_dim = 512 + 512 + 512 + 512 + (512 // factor)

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

        x1_reshaped = x1.view(B, T, x1.size()[1], x1.size()[2], x1.size()[3])
        x2_reshaped = x2.view(B, T, x2.size()[1], x2.size()[2], x2.size()[3])
        x3_reshaped = x3.view(B, T, x3.size()[1], x3.size()[2], x3.size()[3])
        x4_reshaped = x4.view(B, T, x4.size()[1], x4.size()[2], x4.size()[3])
        x5_reshaped = x5.view(B, T, x5.size()[1], x5.size()[2], x5.size()[3])

        _, x1_last_states = self.convlstm1(x1_reshaped)
        x1_h = x1_last_states[0][0]

        _, x2_last_states = self.convlstm2(x2_reshaped)
        x2_h = x2_last_states[0][0]

        _, x3_last_states = self.convlstm3(x3_reshaped)
        x3_h = x3_last_states[0][0]

        _, x4_last_states = self.convlstm4(x4_reshaped)
        x4_h = x4_last_states[0][0]

        _, x5_last_states = self.convlstm5(x5_reshaped)
        x5_h = x5_last_states[0][0]
        
        x1_h_down = self.down1_intention(x1_h)
        x2_h_down = self.down2_intention(x2_h)
        x3_h_down = self.down3_intention(x3_h)
        x4_h_down = self.down4_intention(x4_h)
        x5_h_down = x5_h

        def p(z) : # GAP + Flatten 
            return self.gap(z).view(z.size(0), -1)
        
        # ---- Intention classification from encoder LSTM states ----
        cls_feat = torch.cat([p(x1_h_down), p(x2_h_down), p(x3_h_down), p(x4_h_down), p(x5_h_down)], dim=1) # [B, cls_in_dim]
        cls_out  = self.cls(cls_feat)          # [B, 3]  # [B, 3]

        return cls_out

class UNetConvLSTM_Cls_Only_V5(nn.Module):
    def __init__(self, bilinear=False):
        super(UNetConvLSTM_Cls_Only_V5, self).__init__()
        self.bilinear = bilinear

        self.conv1_rgb = conv_bn_relu(3, 24, kernel=3, stride=1, padding=1,  bn=False)
        self.conv1_depth = conv_bn_relu(1, 8, kernel=3, stride=1, padding=1,  bn=False)
        self.inc = DoubleConv(32, 32)
        self.down1 = Down(32, 64)
        self.down2 = Down(64, 128)
        self.down3 = Down(128, 256)
        factor = 2 if bilinear else 1
        self.down4 = Down(256, 512 // factor)

        self.convlstm1 = ConvLSTM(32, [32], (3, 3), 1, True, True, False)
        self.convlstm2 = ConvLSTM(64, [64], (3, 3), 1, True, True, False)
        self.convlstm3 = ConvLSTM(128, [128], (3, 3), 1, True, True, False)
        self.convlstm4 = ConvLSTM(256, [256], (3, 3), 1, True, True, False)
        self.convlstm5 = ConvLSTM(512 // factor, [512 // factor], (3, 3), 1, True, True, False)

        self.up1 = Up(512 // factor, 256 // factor, bilinear)
        self.up2 = Up(256 // factor, 128 // factor, bilinear)
        self.up3 = Up(128 // factor, 64 // factor, bilinear)
        self.up4 = Up(64 // factor, 32, bilinear)
        self.outc = OutConv(32, 1)

        self.gap = nn.AdaptiveAvgPool2d((1, 1))

        self.down1_intention = Down_Add(32, 64)
        self.down2_intention = Down_Add(64, 128)
        self.down3_intention = Down_Add(128, 256)
        self.down4_intention = Down_Add(256, 512)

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

        x1_reshaped = x1.view(B, T, x1.size()[1], x1.size()[2], x1.size()[3])
        x2_reshaped = x2.view(B, T, x2.size()[1], x2.size()[2], x2.size()[3])
        x3_reshaped = x3.view(B, T, x3.size()[1], x3.size()[2], x3.size()[3])
        x4_reshaped = x4.view(B, T, x4.size()[1], x4.size()[2], x4.size()[3])
        x5_reshaped = x5.view(B, T, x5.size()[1], x5.size()[2], x5.size()[3])

        _, x1_last_states = self.convlstm1(x1_reshaped)
        x1_h = x1_last_states[0][0]

        _, x2_last_states = self.convlstm2(x2_reshaped)
        x2_h = x2_last_states[0][0]

        _, x3_last_states = self.convlstm3(x3_reshaped)
        x3_h = x3_last_states[0][0]

        _, x4_last_states = self.convlstm4(x4_reshaped)
        x4_h = x4_last_states[0][0]

        _, x5_last_states = self.convlstm5(x5_reshaped)
        x5_h = x5_last_states[0][0]
        
        x1_h_down = self.down1_intention(x1_h, x2_h)
        x2_h_down = self.down2_intention(x1_h_down, x3_h)
        x3_h_down = self.down3_intention(x2_h_down, x4_h)
        x4_h_down = self.down4_intention(x3_h_down, x5_h)
        
        def p(z) : # GAP + Flatten 
            return self.gap(z).view(z.size(0), -1)
        
        # ---- Intention classification from encoder LSTM states ----
        cls_feat = p(x4_h_down)
        cls_out  = self.cls(cls_feat)          # [B, 3]  # [B, 3]

        return cls_out