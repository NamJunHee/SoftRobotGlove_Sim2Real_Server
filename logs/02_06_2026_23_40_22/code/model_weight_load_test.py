import torch
import torch.nn as nn
import numpy as np
from models.unet_conv_lstm import UNetConvLSTM, UNetConvLSTM_Cls, UNetConvLSTM_Cls_V5

def load_backbone_only(model: nn.Module, ckpt_path: str, device='cuda'):
    ckpt = torch.load(ckpt_path, map_location=device)
    state = ckpt.get('state_dict', ckpt)
    # strip "module." prefix
    cleaned = {}
    for k, v in state.items():
        if k.startswith('module.'):
            k = k[len('module.'):]
        cleaned[k] = v

    model_state = model.state_dict()
    to_load = {}
    skipped = []

    for k, v in cleaned.items():
        # always skip the old classifier (and anything else you want)
        if k.startswith('cls'):
            skipped.append((k, 'classifier head'))
            continue
        # drop by-shape mismatch (e.g., old widths)
        if k in model_state and model_state[k].shape == v.shape:
            to_load[k] = v
        else:
            if k in model_state:
                skipped.append((k, f"shape {v.shape} -> {model_state[k].shape}"))
            else:
                skipped.append((k, "unexpected key"))

    missing, unexpected = model.load_state_dict(to_load, strict=False)
    print("[load_backbone_only] loaded:", len(to_load), "tensors")
    print('skipped : ', skipped)
    if skipped:
        print("[load_backbone_only] skipped:")
        for k, why in skipped:
            print(f"  - {k}: {why}")
    if missing:
        print("[load_backbone_only] missing keys after load:", missing)
    if unexpected:
        print("[load_backbone_only] unexpected keys after load:", unexpected)

    return model

def freeze_all_but_cls(model: nn.Module):
    # 1) Freeze everything
    for p in model.parameters():
        p.requires_grad = False
     # 2) Unfreeze *all* params whose name starts with 'cls'
    for name, p in model.named_parameters():
        if name.startswith('cls'):
            p.requires_grad = True

    # Keep norm layers static (no running-stat updates)
    for name, m in model.named_modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)):
            if name.startswith('cls'):
                m.train()
            else :
                m.eval()

    # (Optional) re-init the new head cleanly
    for m in model.cls.modules():
        if isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
            if m.bias is not None:
                nn.init.zeros_(m.bias)

def set_bn_eval(model):
    for name, m in model.named_modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)):
            if name.startswith('cls'):
                m.train()
            else :
                m.eval()

weight_path = './logs/30_10_2025_01_42_50/weights/12.pt'
model = UNetConvLSTM_Cls_V5().cuda()
# model.load_state_dict(torch.load(weight_path))
print(model)
model = load_backbone_only(model, weight_path)
freeze_all_but_cls(model)
model.train()
set_bn_eval(model)
print("Good")