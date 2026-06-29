import torch
import torch.nn as nn
import cv2
from .resnet_features import resnet18
from .conv_lstm import *
from .unet_modules import *

class VIDEONet(nn.Module):
    def __init__(self, in_channel_num):
        super(VIDEONet, self).__init__()
        print("Using Original VIDEONet")
        self.cnn = resnet18(pretrained=False, input_ch=in_channel_num)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        self.rnn = nn.LSTM(
            input_size=512,
            hidden_size=128,
            num_layers=1,
            batch_first=True
        )

        self.rnn1 = nn.LSTM(
            input_size=128,
            hidden_size=128,
            num_layers=1,
            batch_first=True
        )

        self.tanh = nn.Tanh()
        self.relu = nn.ReLU(inplace=True)

        self.linear1 = nn.Linear(128, 128)
        self.linear2 = nn.Linear(128, 3)

    def forward(self, input):
        batch_size, timesteps, C, H, W = input.size()
        x = input.view(batch_size * timesteps, C, H, W)
        x = self.cnn(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)

        c_out = x
        
        r_in = c_out.view(batch_size, timesteps, -1)
        r_out, (h_n, h_c) = self.rnn(r_in)
        r_out = self.tanh(r_out)

        r_out, (h_n, h_c) = self.rnn1(r_out)
        r_out = self.tanh(r_out)

        r_out = self.linear1(r_out[:, -1, :])
        r_out = self.relu(r_out)
        r_out = self.linear2(r_out)

        return r_out

# Predicts whether a targeted object is on or off the table
class VIDEONet_Table(nn.Module):
    def __init__(self, in_channel_num):
        super(VIDEONet_Table, self).__init__()
        print("Using Original VIDEONet")
        self.cnn = resnet18(pretrained=False, input_ch=in_channel_num)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        self.rnn = nn.LSTM(
            input_size=512,
            hidden_size=128,
            num_layers=1,
            batch_first=True
        )

        self.rnn1 = nn.LSTM(
            input_size=128,
            hidden_size=128,
            num_layers=1,
            batch_first=True
        )

        self.tanh = nn.Tanh()
        self.relu = nn.ReLU(inplace=False)

        self.linear1 = nn.Linear(128, 128)
        self.linear2 = nn.Linear(128, 3)

        self.linear3 = nn.Linear(128, 128)
        self.linear4 = nn.Linear(128, 2) # Binary for on or off the Table

    def forward(self, input):
        batch_size, timesteps, C, H, W = input.size()
        x = input.view(batch_size * timesteps, C, H, W)
        x = self.cnn(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)

        c_out = x
        
        r_in = c_out.view(batch_size, timesteps, -1)
        r_out, (h_n, h_c) = self.rnn(r_in)
        r_out = self.tanh(r_out)

        r_out, (h_n, h_c) = self.rnn1(r_out)
        r_out = self.tanh(r_out)

        feat_last = r_out[:, -1, :]               # shared timestep feature

        # ---- Intention head ----
        r_int = self.linear1(feat_last)           # no in-place; safe
        r_int = self.relu(r_int)
        r_int = self.linear2(r_int)               # (B, 3)

        # ---- Table head ----
        # If you want to PREVENT intention gradients from affecting this path:
        # feat_tab = feat_last.detach()
        # Otherwise (shared multitask) just clone for value independence:
        feat_tab = feat_last.clone()

        r_tab = self.linear3(feat_tab)
        r_tab = self.relu(r_tab)
        r_tab = self.linear4(r_tab)  
        
        return r_int, r_tab

# Same Structure as VideoNet, but accepts both RGB & Depth
class VIDEONet_RGB_Depth(nn.Module):
    def __init__(self, in_channel_num=32):
        super(VIDEONet_RGB_Depth, self).__init__()
        print("Using Original VIDEONet with RGB & Depth Input")
        self.conv1_rgb = conv_bn_relu(3, 24, kernel=3, stride=1, padding=1,  bn=False)
        self.conv1_depth = conv_bn_relu(1, 8, kernel=3, stride=1, padding=1,  bn=False)
        
        self.cnn = resnet18(pretrained=False, input_ch=in_channel_num)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        self.rnn = nn.LSTM(
            input_size=512,
            hidden_size=128,
            num_layers=1,
            batch_first=True
        )

        self.rnn1 = nn.LSTM(
            input_size=128,
            hidden_size=128,
            num_layers=1,
            batch_first=True
        )

        self.tanh = nn.Tanh()
        self.relu = nn.ReLU(inplace=True)

        self.linear1 = nn.Linear(128, 128)
        self.linear2 = nn.Linear(128, 3)

    def forward(self, rgb, depth):
        # batch_size, timesteps, C, H, W = input.size()
        # x = input.view(batch_size * timesteps, C, H, W)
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

        x = self.cnn(c_in)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)

        c_out = x
        
        r_in = c_out.view(B, T, -1)
        r_out, (h_n, h_c) = self.rnn(r_in)
        r_out = self.tanh(r_out)

        r_out, (h_n, h_c) = self.rnn1(r_out)
        r_out = self.tanh(r_out)

        r_out = self.linear1(r_out[:, -1, :])
        r_out = self.relu(r_out)
        r_out = self.linear2(r_out)

        return r_out