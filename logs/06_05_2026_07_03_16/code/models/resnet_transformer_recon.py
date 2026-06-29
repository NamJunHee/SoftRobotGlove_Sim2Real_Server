import cv2
import torch
import torch.nn as nn
from .resnet_features import resnet18
from einops import rearrange
from .embedding import Encoder_TemporalEmbedding
from .layer import EncoderBlock, LightDepthDecoder
from .net_utils import get_pad_mask, get_subsequent_mask, trunc_normal_
import torch.nn.functional as F

from time import time

class ResNet_Features(nn.Module):
    def __init__(self, pretrained=True, input_ch=3):
        super(ResNet_Features, self).__init__()
        self.model = resnet18(pretrained=pretrained, input_ch=input_ch)
        self.num_frames = 0

    def global_avg_pool(self, features):
        bt, c, h, w = features.shape
        features = nn.AvgPool2d(kernel_size=(h, w))(features)
        features = features.view(bt, c) 
        batch_size = int(bt / self.num_frames)
        features = features.view(batch_size, 1, self.num_frames, c)
        return features
        
    def forward(self, x):
        b, t, c, h, w = x.size()
        self.num_frames = t

        x = x.view(b * t, c, h, w)
        x = self.model(x)
        
        features = self.global_avg_pool(x)
               
        return features

class Encoder(nn.Module):
    def __init__(
        self,
        num_patches=2,
        embed_dim=512,
        depth=6,
        num_heads=8,
        mlp_ratio=4.0,
        qkv_bias=False,
        qk_scale=None,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.1,
        norm_layer=nn.LayerNorm,
        dropout=0.0,
        time_embed_type=None,
        num_frames=None,
    ):
        super().__init__()
        if time_embed_type is None or num_frames is None:
            time_embed_type = "sin"
        self.time_embed_type = time_embed_type
        self.num_patches = (
            num_patches  # (hand, object global feature patches, default: 5)
        )
        self.depth = depth
        self.dropout = nn.Dropout(dropout)
        self.embed_dim = embed_dim

        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
        self.pos_drop = nn.Dropout(p=drop_rate)
        self.time_embed = Encoder_TemporalEmbedding(embed_dim, seq_len=num_frames)
        self.time_drop = nn.Dropout(p=drop_rate)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, self.depth)]
        self.encoder_blocks = nn.ModuleList(
            [
                EncoderBlock(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    drop=drop_rate,
                    attn_drop=attn_drop_rate,
                    drop_path=dpr[i],
                    norm_layer=norm_layer,
                )
                for i in range(self.depth)
            ]
        )
        self.norm = norm_layer(embed_dim)
        trunc_normal_(self.pos_embed, std=0.02)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {"pos_embed", "time_embed"}

    def forward(self, x, mask=None):
        # x: [B, T, N, M]
        B, T, N, M = x.shape

        # ---- per-patch (spatial) pos embed: no reshape needed ----
        # self.pos_embed: [1, N, M] -> broadcast over [B, T, N, M]
        x = x + self.pos_embed[:, None, :, :]
        x = self.pos_drop(x)

        # ---- temporal embedding per patch across time ----
        # [B, T, N, M] -> [B, N, T, M] -> [(B*N), T, M]
        x = x.transpose(1, 2).contiguous().view(B * N, T, M)
        x = self.time_embed(x)
        x = self.time_drop(x)

        # flatten to a standard transformer sequence: [B, (N*T), M] (N-major, then T)
        x = x.view(B, N, T, M).view(B, N * T, M)

        # mask: expected later as [B, T, N]; keep as-is if already that shape
        # (if it comes in as [B, N, T], transpose once here)
        if mask is not None and mask.shape[1] == N:
            mask = mask.transpose(1, 2)  # -> [B, T, N]

        for blk in self.encoder_blocks:
            x = blk(x, B, T, N, mask=mask)

        # restore to [B, T, N, M] for downstream code
        x = x.view(B, N, T, M).transpose(1, 2).contiguous()
        x = self.norm(x)
        return x

class IntentionHeadAttnPool(nn.Module):
    def __init__(self, d_model=256, num_heads=4, num_classes=3, p_drop=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.query = nn.Parameter(torch.randn(1, 1, d_model))  # learned global query
        self.attn  = nn.MultiheadAttention(d_model, num_heads, batch_first=True, dropout=p_drop)
        self.proj  = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(inplace=True),
            nn.Dropout(p_drop),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, x, mask=None):
        """
        x: [B, T, N, D]
        mask (optional): [B, T] or [B, T, N] with 1=valid, 0=pad
        """
        B, T, N, D = x.shape
        x = self.norm(x)

        # flatten time & tokens → sequence
        seq = x.view(B, T * N, D)  # [B, S, D], S=T*N

        # build key padding mask: True = pad
        if mask is None:
            key_padding = None
        else:
            if mask.dim() == 2:              # [B, T]
                mask_ = mask[:, :, None].expand(B, T, N)
            else:                             # [B, T, N]
                mask_ = mask
            key_padding = (mask_.reshape(B, T * N) == 0)  # [B, S], bool

        # broadcast query per batch
        q = self.query.expand(B, 1, D)  # [B, 1, D]

        # attention pooling: output is a single token per batch
        pooled, _ = self.attn(q, seq, seq, key_padding_mask=key_padding)  # [B,1,D]
        logits = self.proj(pooled.squeeze(1))  # [B, 3]
        return logits

class ResNet_Transformer_Recon(nn.Module):
    def __init__(self, num_patches = 2, embed_dim = 512, num_frames = 16, pretrained=True):
        super(ResNet_Transformer_Recon, self).__init__()
        self.num_patches = num_patches
        self.embed_dim = embed_dim
        self.num_frames = num_frames
        self.backbone_rgb = ResNet_Features(pretrained=pretrained, input_ch=3)
        self.backbone_depth = ResNet_Features(pretrained=False, input_ch=1)
        self.downproject = nn.Linear(512, self.embed_dim)
        self.encoder = Encoder(num_patches = self.num_patches, embed_dim = self.embed_dim, num_frames=self.num_frames)
        self.depth_restoration_decoder = LightDepthDecoder(num_classes = 1, N=self.num_patches, D=self.embed_dim, seed_c=128, seed_hw=7)
        self.depth_confidence_decoder = LightDepthDecoder(num_classes = 2, N=self.num_patches, D=self.embed_dim, seed_c=128, seed_hw=7)
        self.intention_decoder = IntentionHeadAttnPool(d_model=self.embed_dim, num_heads=4, num_classes=3, p_drop=0.1)
        self.softmax = nn.Softmax(dim=2) # for 5D tensors [B, L, C, H, W]

    def encoder_input_features(self, feat):
        B, _, T, c = feat.shape
        feat = self.downproject(feat)
        feat = feat.transpose(1, 2)
        return feat

    def forward(self, in_rgb, in_depth) :
        shortcut = in_depth

        feat_rgb = self.backbone_rgb(in_rgb)
        feat_depth = self.backbone_depth(in_depth)

        feat = torch.cat((feat_rgb, feat_depth), dim=1)
        feat = self.encoder_input_features(feat)

        encoded_feat = self.encoder(feat) 

        pred_depth_initial = self.depth_restoration_decoder(encoded_feat)
        confidence = self.softmax(self.depth_confidence_decoder(encoded_feat))

        confidence_depth = confidence[:, :, 0:1, :, :]
        confidence_initial = confidence[:, :, 1:2, :, :]
        pred_depth = confidence_depth * shortcut + confidence_initial * pred_depth_initial
 
        return pred_depth, pred_depth_initial, confidence_depth, confidence_initial

class ResNet_Transformer_Recon_No_Confidence(nn.Module):
    def __init__(self, num_patches = 2, embed_dim = 512, num_frames = 16, pretrained=True):
        super(ResNet_Transformer_Recon_No_Confidence, self).__init__()
        self.num_patches = num_patches
        self.embed_dim = embed_dim
        self.num_frames = num_frames
        self.backbone_rgb = ResNet_Features(pretrained=pretrained, input_ch=3)
        self.backbone_depth = ResNet_Features(pretrained=False, input_ch=1)
        self.downproject = nn.Linear(512, self.embed_dim)
        self.encoder = Encoder(num_patches = self.num_patches, embed_dim = self.embed_dim, num_frames=self.num_frames)
        self.depth_restoration_decoder = LightDepthDecoder(num_classes = 1, N=self.num_patches, D=self.embed_dim, seed_c=128, seed_hw=7)
        # self.depth_confidence_decoder = LightDepthDecoder(num_classes = 2, N=self.num_patches, D=self.embed_dim, seed_c=128, seed_hw=7)
        self.intention_decoder = IntentionHeadAttnPool(d_model=self.embed_dim, num_heads=4, num_classes=3, p_drop=0.1)
        self.softmax = nn.Softmax(dim=2) # for 5D tensors [B, L, C, H, W]

    def encoder_input_features(self, feat):
        B, _, T, c = feat.shape
        feat = self.downproject(feat)
        feat = feat.transpose(1, 2)
        return feat

    def forward(self, in_rgb, in_depth) :
        # shortcut = in_depth

        feat_rgb = self.backbone_rgb(in_rgb)
        feat_depth = self.backbone_depth(in_depth)

        feat = torch.cat((feat_rgb, feat_depth), dim=1)
        feat = self.encoder_input_features(feat)

        encoded_feat = self.encoder(feat) 

        pred_depth_initial = self.depth_restoration_decoder(encoded_feat)

        confidence_depth = torch.zeros_like(pred_depth_initial)
        confidence_initial = torch.ones_like(pred_depth_initial)
        
        pred_depth = pred_depth_initial

        return pred_depth, pred_depth_initial, confidence_depth, confidence_initial