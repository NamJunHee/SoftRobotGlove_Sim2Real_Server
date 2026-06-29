import torch
import torch.nn as nn
import cv2
from models.resnet_transformer import ResNet_Transformer
from models.resnet_transformer_recon import ResNet_Transformer_Recon
from models.SwinTransformer3D import SwinTransformer3D
from models.unet_conv_lstm import UNetConvLSTM, UNetConvLSTM_Cls_V4, UNetConvLSTM_Cls_V5, UNetConvLSTM_Cls_Only_V4, UNetConvLSTM_Cls_Only_V5, UNetConvLSTM_Cls_Only
from models.videonet import VIDEONet
from models.unet_tcn import UNetTCN_Last_Depth, UNetTCN_Full_Depth, UNetTCN_Full_Depth_VIDEONet, UNetTCN_Full_Depth_UNetTCN, UNetTCN_Last_Depth_CA_Swin, UNetTCN_Full_Seq, UNetTCN_Last_Depth_Cls, UNetTCN_Last_Depth_Cls_V2, UNetTCN_Last_Depth_Cls_V3, UNetTCN_Last_Depth_Cls_Only

from time import time

model = UNetTCN_Full_Depth_UNetTCN(tcn_blocks=(1,1,2,3,3), tcn_kernel=(3,3,3)).cuda()
# model_intention = VIDEONet(in_channel_num=1).cuda()
rgb_input = torch.rand(1, 16, 3, 224, 224).cuda() # (B, C, L, H, W)
depth_input = torch.rand(1, 16, 1, 224, 224).cuda()
st = time()
iter = 1000
for i in range(iter):
    pred, pred_initial, conf_depth, conf_initial, intention = model(rgb_input, depth_input)
end = time()
print('avg process time : ', (end-st)/iter)
print(pred.shape)
