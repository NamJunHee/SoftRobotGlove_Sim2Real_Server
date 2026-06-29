import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from .net_utils import DropPath, get_pad_mask


class Mlp(nn.Module):
    def __init__(
        self,
        in_features,
        hidden_features=None,
        out_features=None,
        act_layer=nn.GELU,
        drop=0.0,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class ScaledDotProductAttention(nn.Module):
    def __init__(self, temperature, attn_dropout=0.1):
        super().__init__()
        self.temperature = temperature
        self.dropout = nn.Dropout(attn_dropout)

    def forward(self, q, k, v, mask=None,):
        attn = torch.matmul(q / self.temperature, k.transpose(2, 3))
        if mask is not None:
            attn = attn.masked_fill(mask == 0, -1e9)
        attn = self.dropout(F.softmax(attn, dim=-1))
        output = torch.matmul(attn, v)
        return output, attn


class MultiHeadAttention(nn.Module):
    def __init__(
        self,
        dim,
        num_heads=8,
        qkv_bias=False,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        with_qkv=True,
    ):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.with_qkv = with_qkv
        if self.with_qkv:
            self.proj_q = nn.Linear(dim, dim, bias=qkv_bias)
            self.proj_k = nn.Linear(dim, dim, bias=qkv_bias)
            self.proj_v = nn.Linear(dim, dim, bias=qkv_bias)

            self.proj = nn.Linear(dim, dim)
            self.proj_drop = nn.Dropout(proj_drop)
        self.attention = ScaledDotProductAttention(temperature=qk_scale or head_dim**0.5)
        self.attn_drop = nn.Dropout(attn_drop)

    def forward(self, q, k, v, mask=None):
        B, Nq, Nk, Nv, C = q.shape[0], q.shape[1], k.shape[1], v.shape[1], q.shape[2]
        if self.with_qkv:
            q = (
                self.proj_q(q)
                .reshape(B, Nq, self.num_heads, C // self.num_heads)
                .transpose(1, 2)
            )
            k = (
                self.proj_k(k)
                .reshape(B, Nk, self.num_heads, C // self.num_heads)
                .transpose(1, 2)
            )
            v = (
                self.proj_v(v)
                .reshape(B, Nv, self.num_heads, C // self.num_heads)
                .transpose(1, 2)
            )
        else:
            q = q.reshape(B, Nq, self.num_heads, C // self.num_heads).transpose(1, 2)
            k = k.reshape(B, Nk, self.num_heads, C // self.num_heads).transpose(1, 2)
            v = v.reshape(B, Nv, self.num_heads, C // self.num_heads).transpose(1, 2)
        if mask is not None:
            mask = mask.unsqueeze(1)

        x, attn = self.attention(q, k, v, mask=mask)
        x = x.transpose(1, 2).reshape(B, Nq, C)
        if self.with_qkv:
            x = self.proj(x)
            x = self.proj_drop(x)
        return x


class EncoderBlock(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.0,
        qkv_bias=True,
        qk_scale=None,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.1,
        act_layer=nn.GELU,
        norm_layer=nn.LayerNorm,
        len_time=8
    ):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = MultiHeadAttention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop=attn_drop,
            proj_drop=drop,
            # len_time=len_time,
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            act_layer=act_layer,
            drop=drop,
        )

    def forward(self, x, B, T, N, mask=None):

        if mask is not None:
            src_mask = rearrange(mask, "b n t -> b (n t)", b=B, n=N, t=T)
            src_mask = get_pad_mask(src_mask, 0)
        else:
            src_mask = None
        x2 = self.norm1(x)
        x = x + self.drop_path(self.attn(q=x2, k=x2, v=x2, mask=src_mask))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class DecoderBlock(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.0,
        qkv_bias=True,
        qk_scale=None,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.1,
        act_layer=nn.GELU,
        norm_layer=nn.LayerNorm,
        len_time=5
    ):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.self_attn = MultiHeadAttention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop=attn_drop,
            proj_drop=drop,
            len_time=len_time,
        )

        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        self.norm2 = norm_layer(dim)
        self.enc_dec_attn = MultiHeadAttention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop=attn_drop,
            proj_drop=drop,
        )

        self.norm3 = nn.LayerNorm(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            act_layer=act_layer,
            drop=drop,
        )

    def forward(self, tgt, memory, memory_mask=None, trg_mask=None):
        tgt_2 = self.norm1(tgt)
        tgt = tgt + self.drop_path(
            self.self_attn(q=tgt_2, k=tgt_2, v=tgt_2, mask=trg_mask)
        )
        tgt = tgt + self.drop_path(
            self.enc_dec_attn(q=self.norm2(tgt), k=memory, v=memory, mask=memory_mask)
        )
        tgt = tgt + self.drop_path(self.mlp(self.norm3(tgt)))
        return tgt


class ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )
    def forward(self, x): return self.block(x)

class UpBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv = ConvBlock(cin, cout)
    def forward(self, x):
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        return self.conv(x)

class DepthReconstructionDecoder(nn.Module):
    """
    Input:  x [B, T, N, D]  (e.g., [4,16,2,256])
    Output: y [B, T, 1, 224, 224]
    """
    def __init__(self, N=2, D=256, seed_channels=256, seed_hw=7):
        super().__init__()
        self.N, self.D = N, D
        self.seed_c, self.seed_hw = seed_channels, seed_hw
        seed_dim = seed_channels * seed_hw * seed_hw

        # Map tokens -> spatial seed
        self.fc = nn.Sequential(
            nn.Linear(N * D, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, seed_dim),
        )

        # 7->14->28->56->112->224 (five doublings)
        self.stem = ConvBlock(seed_channels, 256)   # keep 256 at 7x7
        self.up1  = UpBlock(256, 256)   # 14x14
        self.up2  = UpBlock(256, 128)   # 28x28
        self.up3  = UpBlock(128, 96)    # 56x56
        self.up4  = UpBlock(96, 64)     # 112x112
        self.up5  = UpBlock(64, 32)     # 224x224
        self.out  = nn.Conv2d(32, 1, 1) # depth channel

    def forward(self, x):
        # x: [B, T, N, D]
        B, T, N, D = x.shape
        assert N == self.N and D == self.D, f"expected N={self.N}, D={self.D}, got {N},{D}"

        # collapse tokens per frame -> latent vector
        z = x.reshape(B*T, N*D)                    # [B*T, N*D]
        seed = self.fc(z)                          # [B*T, C*H*W]
        seed = seed.view(B*T, self.seed_c, self.seed_hw, self.seed_hw)  # [B*T,256,7,7]

        # upsample pyramid
        y = self.stem(seed)   # [B*T,256,7,7]
        y = self.up1(y)       # [B*T,256,14,14]
        y = self.up2(y)       # [B*T,128,28,28]
        y = self.up3(y)       # [B*T,96 ,56,56]
        y = self.up4(y)       # [B*T,64 ,112,112]
        y = self.up5(y)       # [B*T,32 ,224,224]
        y = self.out(y)       # [B*T,1,224,224]

        return y.view(B, T, 1, 224, 224)
    
# Depthwise-separable conv block: DW 3x3 + PW 1x1 (BN+ReLU)
class DWSeparable(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.dw = nn.Conv2d(cin, cin, 3, padding=1, groups=cin, bias=False)
        self.pw = nn.Conv2d(cin, cout, 1, bias=False)
        self.bn = nn.BatchNorm2d(cout)
        self.act = nn.ReLU(inplace=True)
    def forward(self, x):
        x = self.dw(x)
        x = self.pw(x)
        x = self.bn(x)
        return self.act(x)

class LightDepthDecoder(nn.Module):
    """
    Input : x [B, T, N, D]  (e.g., [4, 16, 2, 256], so N*D=512)
    Output: y [B, T, 1, 224, 224]
    Lighter: smaller seed (128x7x7), depthwise-separable convs, 5 up stages.
    """
    def __init__(self, num_classes=1, N=2, D=256, seed_c=128, seed_hw=7):
        super().__init__()
        self.N, self.D = N, D
        self.seed_c, self.seed_hw = seed_c, seed_hw
        self.num_classes = num_classes

        # Tiny MLP to spatial seed: 512 -> 128*7*7 = 6272
        self.fc = nn.Sequential(
            nn.Linear(N * D, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, seed_c * seed_hw * seed_hw),
        )

        # 7 -> 14 -> 28 -> 56 -> 112 -> 224
        self.stem = DWSeparable(seed_c, 128)  # keep at 7x7

        self.up1 = DWSeparable(128, 128)  # 14x14
        self.up2 = DWSeparable(128, 64)   # 28x28
        self.up3 = DWSeparable(64, 48)    # 56x56
        self.up4 = DWSeparable(48, 32)    # 112x112
        self.up5 = DWSeparable(32, 32)    # 224x224

        self.out = nn.Conv2d(32, self.num_classes, 1)

    @torch.no_grad()
    def _upsample(self, x):
        # nearest is fast + stable; bilinear costs more
        return F.interpolate(x, scale_factor=2, mode="nearest")

    def forward(self, x):
        # x: [B, T, N, D]
        B, T, N, D = x.shape
        assert N == self.N and D == self.D, f"expected N={self.N}, D={self.D}, got {N},{D}"

        z = x.reshape(B * T, N * D)                        # [B*T, 512]
        seed = self.fc(z).view(B * T, self.seed_c, self.seed_hw, self.seed_hw)  # [B*T,128,7,7]

        y = self.stem(seed)        # [B*T,128,7,7]
        y = self._upsample(y); y = self.up1(y)   # [B*T,128,14,14]
        y = self._upsample(y); y = self.up2(y)   # [B*T, 64,28,28]
        y = self._upsample(y); y = self.up3(y)   # [B*T, 48,56,56]
        y = self._upsample(y); y = self.up4(y)   # [B*T, 32,112,112]
        y = self._upsample(y); y = self.up5(y)   # [B*T, 32,224,224]
        y = self.out(y)                           # [B*T, 1,224,224]

        return y.view(B, T, self.num_classes, 224, 224)
