import torch
import torch.nn as nn
import math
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


class VIDEONet_TemporalTF(nn.Module):
    """
    VIDEONet with Temporal Transformer Encoder (replaces LSTM).

    Architecture:
      1. ResNet18  : per-frame spatial feature extraction  [B*T, 512]
      2. Projection: 512 → d_model (linear, reduces dim)  [B, T, d_model]
      3. Pos Enc   : sinusoidal positional encoding        [B, T, d_model]
      4. Transformer Encoder (n_heads × n_layers MHSA)    [B, T, d_model]
         → ALL T frames attend to EACH OTHER equally
         → no gradient vanishing (unlike LSTM)
      5. Mean Pooling over T                               [B, d_model]
      6. Classifier head → 3 classes

    Why better than LSTM for slow-stride data:
      - LSTM는 마지막 timestep에 편향 (gradient vanishing)
      - Transformer MHSA는 8 slow frame 전체를 직접 비교
      - RANSAC depth의 장거리 일관성 효과가 실제로 반영됨
    """

    def __init__(self, in_channel_num: int = 1,
                 d_model: int = 256,
                 n_heads: int = 4,
                 n_layers: int = 2,
                 dropout: float = 0.1):
        super().__init__()
        print(f"Using VIDEONet_TemporalTF  "
              f"(d_model={d_model}, n_heads={n_heads}, n_layers={n_layers})")

        # ── Spatial backbone (same as VIDEONet) ──────────────────────
        self.cnn     = resnet18(pretrained=False, input_ch=in_channel_num)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        # ── Projection: 512 → d_model ─────────────────────────────────
        self.proj = nn.Sequential(
            nn.Linear(512, d_model),
            nn.LayerNorm(d_model),
        )

        # ── Transformer Encoder ───────────────────────────────────────
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,   # input: [B, T, d_model]
            norm_first=True,    # Pre-LN (more stable training)
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers)

        # ── Classifier head ───────────────────────────────────────────
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, 3),
        )

        self._init_weights()

    # ------------------------------------------------------------------
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    # ------------------------------------------------------------------
    @staticmethod
    def _pos_encoding(T: int, d_model: int, device) -> torch.Tensor:
        """Sinusoidal positional encoding  [1, T, d_model]"""
        pe = torch.zeros(T, d_model, device=device)
        pos = torch.arange(T, device=device).unsqueeze(1).float()
        div = torch.exp(
            torch.arange(0, d_model, 2, device=device).float()
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        return pe.unsqueeze(0)   # [1, T, d_model]

    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, T, C, H, W]   (slow-stride depth frames)
        """
        B, T, C, H, W = x.size()

        # Per-frame spatial features
        feat = self.cnn(x.view(B * T, C, H, W))   # [B*T, 512, h, w]
        feat = self.avgpool(feat).flatten(1)        # [B*T, 512]

        # Project & reshape
        feat = self.proj(feat).view(B, T, -1)       # [B, T, d_model]

        # Add positional encoding
        feat = feat + self._pos_encoding(T, feat.size(-1), feat.device)

        # Temporal self-attention (all frames attend to all frames)
        feat = self.transformer(feat)               # [B, T, d_model]

        # Aggregate: mean pooling over time
        feat = feat.mean(dim=1)                     # [B, d_model]

        return self.head(feat)                      # [B, 3]