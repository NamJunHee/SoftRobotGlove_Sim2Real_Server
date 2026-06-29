import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from collections import Counter
from torch.utils.tensorboard import SummaryWriter
from torch.optim.lr_scheduler import LambdaLR
from torch.nn.utils import clip_grad_norm_
import time
import math
import os
import cv2

IMNET_MEAN = [0.485, 0.456, 0.406]
IMNET_STD  = [0.229, 0.224, 0.225]

device = torch.device('cuda')

def _strip_dp(name):
    """Strip 'module.' prefix added by DataParallel."""
    return name[len('module.'):] if name.startswith('module.') else name

def pick_last_frame(t: torch.Tensor):
    """
    Accepts torch tensors of shape [B, L, C, H, W] or [B, C, H, W].
    Returns the last frame as [C, H, W] (torch float tensor on CPU).
    Uses batch index 0 for consistent saving.
    """
    if t.dim() == 5:
        # [B, L, C, H, W] -> pick batch=-1, frame=-1
        return t[-1, -1].detach().cpu()
    elif t.dim() == 4:
        # [B, C, H, W] -> pick batch=0
        return t[-1].detach().cpu()
    else:
        raise ValueError(f"Unsupported tensor dim {t.dim()} (expected 4 or 5).")
# ------------------------------
# Helpers to support 4D or 5D
# ------------------------------
def _flatten_time(x):
    """Accept [B,C,H,W] or [B,L,C,H,W] and return (x4d, B, L)."""
    if x is None:
        return None, None, None
    if x.dim() == 4:
        B, C, H, W = x.shape
        return x, B, 1
    elif x.dim() == 5:
        B, L, C, H, W = x.shape
        return x.reshape(B*L, C, H, W), B, L
    else:
        raise ValueError(f"Expected 4D or 5D, got {x.dim()}D with shape {tuple(x.shape)}")

def _unflatten_time(x, B, L):
    """Inverse of _flatten_time for 1D tensors of size [B*L] or scalars."""
    if L == 1:
        return x
    return x  # losses are reduced to scalars; nothing to reshape

def depth_to_xyz(depthImage, f, scale_h=1., scale_w=1.):
    """
    depthImage: [B,1,H,W]
    returns   : [B,3,H,W]
    """
    assert depthImage.dim() == 4 and depthImage.size(1) == 1, "depth_to_xyz expects [B,1,H,W]"
    fx = f * scale_w
    fy = f * scale_h
    B, _, H, W = depthImage.shape
    device = depthImage.device

    du = W / 2.0 - 0.5
    dv = H / 2.0 - 0.5

    # mesh
    xs = torch.arange(0, W, device=device) - du        # [W]
    ys = torch.arange(0, H, device=device) - dv        # [H]

    # broadcast
    z = depthImage[:, 0, :, :]                         # [B,H,W]
    X = z / fx * xs.view(1, 1, W)                      # [B,H,W]
    Y = (z.transpose(1, 2) / fy * ys.view(1, 1, H)).transpose(1, 2)  # [B,H,W]

    xyz = torch.stack([X, Y, z], dim=1)                # [B,3,H,W]
    return xyz

def gradient(x):
    # idea from tf.image.image_gradients(image)
    # https://github.com/tensorflow/tensorflow/blob/r2.1/tensorflow/python/ops/image_ops_impl.py#L3441-L3512
    # x: (b,c,h,w), float32 or float64
    # dx, dy: (b,c,h,w)

    # gradient step=1
    left = x
    right = F.pad(x, [0, 1, 0, 0])[:, :, :, 1:]
    top = x
    bottom = F.pad(x, [0, 0, 0, 1])[:, :, 1:, :]

    # dx, dy = torch.abs(right - left), torch.abs(bottom - top)
    dx, dy = right - left, bottom - top 
    # dx will always have zeros in the last column, right-left
    # dy will always have zeros in the last row,    bottom-top
    dx[:, :, :, -1] = 0
    dy[:, :, -1, :] = 0

    return dx, dy

def get_surface_normal(x, f, scale_h, scale_w):
    xyz = depth_to_xyz(x, f, scale_h, scale_w)
    dx,dy = gradient(xyz)
    surface_normal = torch.cross(dx, dy, dim=1)
    surface_normal = surface_normal / (torch.norm(surface_normal,dim=1,keepdim=True)+1e-8)
    return surface_normal, dx, dy
   

class Sobel(nn.Module):
    def __init__(self):
        super(Sobel, self).__init__()
        self.edge_conv = nn.Conv2d(1, 2, kernel_size=3, stride=1, padding=1, bias=False)
        edge_kx = np.array([[1., 0., -1.], [2., 0., -2.], [1., 0., -1.]])
        edge_ky = np.array([[1., 2., 1.], [0., 0., 0.], [-1., -2., -1.]])
        edge_k = np.stack((edge_kx, edge_ky))

        #edge_k = torch.from_numpy(edge_k).double().view(2, 1, 3, 3)
        edge_k = torch.from_numpy(edge_k).float().view(2, 1, 3, 3)
        self.edge_conv.weight = nn.Parameter(edge_k)

        for param in self.parameters():
            param.requires_grad = False

    def forward(self, x):
        """
        n, c, h, w = x.shape
            x is n examples, each have h*w pixels, and each pixel contain c=1 channel value

        n, 2, h, w = out.shape
            2 channel: first represents dx, second represents dy
        """
        out = self.edge_conv(x)
        out = out.contiguous().view(-1, 2, x.size(2), x.size(3))

        return out

class GradientLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.sobel = Sobel().cuda()

    def forward(self, input, target):
        input_grad = self.sobel(input)
        target_grad = self.sobel(target)
        #  n, 2, h, w = out.shape
        #  2 channel: first represents dx, second represents dy

        input_grad_dx = input_grad[:, 0, :, :].contiguous().view_as(input)
        input_grad_dy = input_grad[:, 1, :, :].contiguous().view_as(input)
        target_grad_dx = target_grad[:, 0, :, :].contiguous().view_as(target)
        target_grad_dy = target_grad[:, 1, :, :].contiguous().view_as(target)

        loss_dx = torch.abs(input_grad_dx - target_grad_dx)#torch.log(torch.abs(input_grad_dx - target_grad_dx) + 0.5).mean()
        loss_dy = torch.abs(input_grad_dy - target_grad_dy)#torch.log(torch.abs(input_grad_dy - target_grad_dy) + 0.5).mean()

        return loss_dx + loss_dy

# HCL Comment : Following Epoch will calculate Recall, Precision, and F-1 Score
class ReconClsEpoch():
    def __init__(self, args, configs, model):
        self.model = model
        self.cost_func = nn.CrossEntropyLoss()
        self.tot_epoch = args.epochs
        self.configs = configs

        print('Utilizing AdamW optimizer!')
        self.optimizer = torch.optim.AdamW(
            self.param_groups(self.model, self.configs),
            lr=configs["LearningRate"], betas=(0.9, 0.999), eps=1e-8,
            weight_decay=0.0,
            )

        self.scheduler = None
        self.global_step = 0
        self.warmup_epochs = 5
        self.max_epochs = self.tot_epoch
        self.max_grad_norm = 1.0  # gradient clipping

        self.log_path = configs['log_path']
        self.plot_path = self.log_path + "/plot"
        self.log_file_path = self.log_path + "/logs.txt"
        self.summary_writer = SummaryWriter('./runs/{}'.format(args.test_name))
    
        self.depth_restoration_train_with_masks =  configs["Mask"]

    @staticmethod
    def param_groups(model, configs):
        decay, no_decay = [], []
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            nl = n.lower()
            is_norm = any(k in n.lower() for k in ["norm", "bn", "ln", "layernorm"])
            is_bias = nl.endswith(".bias")
            is_pos  = ("pos_embed" in n) or ("position" in n)
            is_token = nl.endswith('query')
            if is_norm or is_bias or is_pos or is_token:
                no_decay.append(p)
            else:
                decay.append(p)
        return [
            {"params": decay,   "weight_decay": configs["WeightDecay"]},  # you can bump to 1e-3 once stable
            {"params": no_decay,"weight_decay": 0.0},
        ]

    def _build_scheduler_if_needed(self, steps_per_epoch):
        if self.scheduler is not None:
            return
        total_steps  = steps_per_epoch * self.max_epochs
        warmup_steps = steps_per_epoch * self.warmup_epochs

        def lr_lambda(step):
            if step < warmup_steps:
                return step / max(1, warmup_steps)  # linear warmup 0->1
            progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            return 0.5 * (1.0 + math.cos(math.pi * progress))  # cosine 1->0

        self.scheduler = LambdaLR(self.optimizer, lr_lambda=lr_lambda)

    def get_loss_depth_restoration(self, syn_ds, ins_masks, pred_ds, pred_ds_initial):
        f = 625.22
        ori_h = 480
        ori_w = 640
        
        loss_instance_weight = 1.0
        loss_background_weight = 0.4
        loss_normal_weight = 0.1
        loss_grad_weight = 0.6
        loss_weight_d_initial = 0.4

        l1 = nn.L1Loss(reduction='none')
        grad_loss = GradientLoss()

        # ---- Flatten time (if any) for per-frame ops ----
        syn4,  B, L = _flatten_time(syn_ds)             # [BL,1,H,W]
        pr4,   _, _ = _flatten_time(pred_ds)            # [BL,1,H,W]
        pr0_4, _, _ = _flatten_time(pred_ds_initial)    # [BL,1,H,W]
        if ins_masks is not None:
            m4, _, _ = _flatten_time(ins_masks)         # [BL,1,H,W]
        else:
            m4 = None

        H, W = syn4.shape[-2], syn4.shape[-1]
        scale_h = H / float(ori_h)
        scale_w = W / float(ori_w)

        # ---- Surface normals (per-frame) ----
        normal_labels, _, _ = get_surface_normal(syn4,  f, scale_h, scale_w)  # [BL,3,H,W]
        normal_pred,   _, _ = get_surface_normal(pr4,   f, scale_h, scale_w)  # [BL,3,H,W]
        normal_pred_ori, _, _ = get_surface_normal(pr0_4, f, scale_h, scale_w)

        # ---- Per-pixel composite losses (no reduction yet) ----
        # Depth L1
        l_depth_final = l1(pr4, syn4)                   # [BL,1,H,W]
        l_depth_init  = l1(pr0_4, syn4)                 # [BL,1,H,W]

        # Normal L1 (mean over 3 channels)
        l_norm_final = torch.mean(l1(normal_pred, normal_labels), dim=1, keepdim=True)      # [BL,1,H,W]
        l_norm_init  = torch.mean(l1(normal_pred_ori, normal_labels), dim=1, keepdim=True)  # [BL,1,H,W]

        # Gradient loss (already reduced to scalar if we call it once; we want per-pixel weights, so compute “map” version)
        # To keep your original behavior (per-pixel map), we replicate GradientLoss in-place:
        def grad_map(a, b):
            # returns per-pixel |dx|+|dy| map with same shape as inputs
            # reuse Sobel from grad_loss (same params)
            sob = grad_loss.sobel
            ag = sob(a); bg = sob(b)           # [BL,2,H,W]
            ag_dx, ag_dy = ag[:, 0:1], ag[:, 1:2]
            bg_dx, bg_dy = bg[:, 0:1], bg[:, 1:2]
            return (ag_dx - bg_dx).abs() + (ag_dy - bg_dy).abs()  # [BL,1,H,W]

        l_grad_final = grad_map(pr4, syn4)    # [BL,1,H,W]
        l_grad_init  = grad_map(pr0_4, syn4)  # [BL,1,H,W]

        loss_d_initial = l_depth_init + loss_normal_weight * l_norm_init + loss_grad_weight * l_grad_init
        loss_d_with_confidence = l_depth_final + loss_normal_weight * l_norm_final + loss_grad_weight * l_grad_final
        loss_map = loss_d_with_confidence + loss_weight_d_initial * loss_d_initial    # [BL,1,H,W]

        # ---- Reductions (with/without masks) ----
        def safe_mean(x, w=None):
            if w is None:
                return x.mean()
            num = (x * w).sum()
            den = w.sum().clamp_min(1.0)
            return num / den

        if not getattr(self, 'depth_restoration_train_with_masks', False) or m4 is None:
            loss_instance = safe_mean(loss_map)   # define for API consistency
            loss_background = loss_instance
            loss_total = loss_instance
        else:
            # m4 is [BL,1,H,W] in {0,1}; instance vs background weighting
            m_inst = (m4 > 0.5).float()
            m_back = 1.0 - m_inst

            num_instance = m_inst.sum().clamp_min(1.0)
            num_background = m_back.sum().clamp_min(1.0)

            loss_instance = (loss_map * m_inst).sum() / num_instance
            loss_background = (loss_map * m_back).sum() / num_background

            loss_total = loss_instance_weight * loss_instance + loss_background_weight * loss_background

        lambda_temp = 0.3 # Weight factor for temporal loss 

        if 'Temporal_Loss' in self.configs:
            apply_temporal_loss = self.configs['Temporal_Loss']
            if L is not None and L > 1 and apply_temporal_loss:
                # 1) 5D로 복원
                H, W = syn4.shape[-2], syn4.shape[-1]
                syn_seq = syn4.view(B, L, 1, H, W)   # [B,L,1,H,W]
                pr_seq  = pr4.view(B, L, 1, H, W)    # [B,L,1,H,W]
                m_seq   = m4.view(B, L, 1, H, W) if m4 is not None else None

                # 2) Temporal gradient (t - t-1)
                gt_dt   = syn_seq[:, 1:] - syn_seq[:, :-1]   # [B,L-1,1,H,W]
                pred_dt = pr_seq[:, 1:]  - pr_seq[:, :-1]    # [B,L-1,1,H,W]

                temp_err = (pred_dt - gt_dt).abs()           # [B,L-1,1,H,W]

                # 3) 마스크도 동일하게 한 스텝 shift
                if m_seq is not None:
                    m_mid = m_seq[:, 1:]                     # [B,L-1,1,H,W]
                    temp_err_flat = temp_err.reshape(B*(L-1), 1, H, W)
                    m_mid_flat = m_mid.reshape(B*(L-1), 1, H, W)
                    loss_temp = safe_mean(temp_err_flat, w=m_mid_flat)
                else:
                    loss_temp = temp_err.mean()

                loss_total = loss_total + lambda_temp * loss_temp
        # Normal outputs must match original return shapes; keep as 5D when L>1 if you need them per-frame.
        # Here we return normals in flattened form to avoid inflating memory; adapt if your caller expects 4D/5D.
        return normal_labels, normal_pred, loss_instance, loss_background, loss_total
        
    def set_bn_eval(self):
        for name, m in self.model.named_modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)):
                sname = _strip_dp(name)
                if sname.startswith('cls') or sname.startswith('cls_model'):
                    m.train()
                else :
                    m.eval()

    def train(self, train_generator, epoch_num, debug=False):
        self.model.train()
        if self.configs['Freeze_Backbone'] :
            print("Depth Reconstruction backbone is frozen")
            if self.configs['ModelName'] in ["UNetTCN_Full_Depth_VIDEONet", "UNetTCN_Full_Depth_UNetTCN"]:
                print("Freeze Depth Reconstruction Part Only for UNetTCN_Full_Depth_VIDEONet/UNetTCN_Full_Depth_UNetTCN")
                raw = self.model.module if hasattr(self.model, 'module') else self.model
                raw.freeze_reconstruction()
            self.set_bn_eval()
            # self._build_scheduler_if_needed(len(train_generator))
            
            # Only cls.* should require grad
            for n, p in self.model.named_parameters():
                sn = _strip_dp(n)
                if sn.startswith('cls') or sn.startswith('cls_model'):
                    assert p.requires_grad, f"{n} should be trainable"
                else:
                    assert not p.requires_grad, f"{n} should be frozen"

            # All BNs in eval
            for name, m in self.model.named_modules():
                if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)):
                    sname = _strip_dp(name)
                    if not sname.startswith('cls') and not sname.startswith('cls_model'):
                        assert not m.training, "BN should be in eval mode"
        else :
            print("Depth Reconstruction backbone is Freed!")

        total_train = 0
        total_train_loss = 0
        total_recon_loss = 0
        total_cls_loss = 0

        print(f"===================== Training : Epoch {epoch_num+1} ===========================")
        with open(self.log_file_path, "a") as log_f:
            log_f.write(f"===================== Training : Epoch {epoch_num+1} ===========================\n")

        for i, sample in enumerate(tqdm(train_generator)):
            rgb   = sample['rgb_input'].to(device).float()
            depth = sample['depth_input'].to(device).float()
            depth_gt = sample['depth_gt'].to(device).float()
            ins_masks = sample['id'].to(device).float()
            label = sample['label'].to(device).long()

            pred_ds, pred_ds_initial, confidence_sim_ds, confidence_initial, pred_cls_logits = self.model(rgb, depth)
            
            # Some models accepts a Sequence, but only outputs 
            # reconstructs the last depth.
            if pred_ds.shape != depth_gt.shape :  
                depth_gt = depth_gt[:,-1,:,:,:]
                ins_masks = ins_masks[:,-1,:,:,:]
            
            if self.configs['Freeze_Backbone'] :
                normal_labels, normal_pred, loss_instance, loss_background, loss_recon = self.get_loss_depth_restoration(depth_gt, ins_masks, pred_ds, pred_ds_initial)
                loss_intention = self.cost_func(pred_cls_logits, label)
                loss = loss_intention
            else : 
                normal_labels, normal_pred, loss_instance, loss_background, loss_recon = self.get_loss_depth_restoration(depth_gt, ins_masks, pred_ds, pred_ds_initial)
                loss_intention = self.cost_func(pred_cls_logits, label)
                loss = loss_recon + loss_intention
                
            self.optimizer.zero_grad()
            loss.backward()
            clip_grad_norm_(self.model.parameters(), max_norm=self.max_grad_norm)
            self.optimizer.step()

            # self.scheduler.step()
            # self.global_step += 1

            total_train_loss += loss.item() * rgb.size(0)
            total_recon_loss += loss_recon.item() * rgb.size(0)
            total_cls_loss += loss_intention.item() * rgb.size(0)
            total_train += rgb.size(0)

            avg_loss = total_train_loss / total_train
            avg_loss_recon = total_recon_loss / total_train
            avg_loss_cls = total_cls_loss / total_train

            if (i + 1) % 100 == 0:
                curr_lr = self.optimizer.param_groups[0]['lr']
                print(f"Epoch [{epoch_num+1}/{self.tot_epoch}], "
                      f"Step [{i+1}/{len(train_generator)}], "
                      f"Avg Cls Loss: {avg_loss_cls:.4f}, "
                      f"Avg Recon Loss: {avg_loss_recon:.4f}, "
                      f"Avg Loss: {avg_loss:.4f}, LR: {curr_lr:.6g}")

                self.summary_writer.add_scalar('Train/Loss', avg_loss,
                                               epoch_num * len(train_generator) + i)
                self.summary_writer.add_scalar('Train/LR', curr_lr,
                                               epoch_num * len(train_generator) + i)
                with open(self.log_file_path, "a") as log_f:
                    log_f.write(f"Epoch [{epoch_num+1}/{self.tot_epoch}], "
                                f"Step [{i+1}/{len(train_generator)}], "
                                f"Avg Cls Loss: {avg_loss_cls:.4f}, "
                                f"Avg Recon Loss: {avg_loss_recon:.4f}, "
                                f"Avg Loss: {avg_loss:.4f}, LR: {curr_lr:.6g}\n")
                if debug:
                    break

        print(f"===================== Testing : Epoch {epoch_num+1} ===========================")
        with open(self.log_file_path, "a") as log_f:
            log_f.write(f"===================== Testing : Epoch {epoch_num+1} ===========================\n")

    @torch.no_grad()
    def test(self, test_generator, epoch_num, test_set_name, debug=False):
        self.model.eval()
        
        N = len(test_generator)

        num_to_save = min(15, N)
        save_indices = set(np.linspace(0, max(N - 1, 0), num=num_to_save, dtype=int))

        # ---- Output dir ----
        out_dir = os.path.join(self.log_path, "outputs", f"epoch{epoch_num}_{test_set_name}")
        os.makedirs(out_dir, exist_ok=True)

        total_test = 0
        total_test_loss = 0.0
        total_recon_loss = 0
        total_cls_loss = 0
        
        confusion = torch.zeros(3, 3, device=device)

        for t_i, sample in enumerate(tqdm(test_generator)):
            rgb   = sample['rgb_input'].to(device).float()
            depth = sample['depth_input'].to(device).float()
            depth_gt = sample['depth_gt'].to(device).float()
            ins_masks = sample['id'].to(device).float()
            label = sample['label'].to(device).long()

            pred_ds, pred_ds_initial, confidence_sim_ds, confidence_initial, pred_cls_logits = self.model(rgb, depth)

            # Some models accepts a Sequence, but only outputs 
            # reconstructs the last depth.
            if pred_ds.shape != depth_gt.shape :  
                depth_gt = depth_gt[:,-1,:,:,:]
                depth = depth[:,-1,:,:,:]
                ins_masks = ins_masks[:,-1,:,:,:]
                rgb = rgb[:,-1,:,:,:]
                
            normal_labels, normal_pred, loss_instance, loss_background, loss_recon = self.get_loss_depth_restoration(depth_gt, ins_masks, pred_ds, pred_ds_initial)
            loss_intention = self.cost_func(pred_cls_logits, label)
            loss = loss_recon + loss_intention
            
            total_test_loss += loss.item() * rgb.size(0)
            total_recon_loss += loss_recon.item() * rgb.size(0)
            total_cls_loss += loss_intention.item() * rgb.size(0)
            total_test += rgb.size(0)

            preds = pred_cls_logits.argmax(dim=1)
            for t, p in zip(label.view(-1), preds.view(-1)):
                confusion[t.long(), p.long()] += 1

            if debug and t_i > 50:
                break            

            if t_i in save_indices:

                b_idx = -1

                # 시퀀스 여부 판별
                if rgb.dim() == 5:
                    # ----- 시퀀스 케이스 -----
                    _, T, _, H, W_ = rgb.shape

                    rgb_seq      = rgb[b_idx]        # [T,3,H,W]
                    depth_seq    = depth[b_idx]      # [T,1,H,W]
                    depth_gt_seq = depth_gt[b_idx]   # [T,1,H,W]
                    pred_seq     = pred_ds[b_idx]    # [T,1,H,W] (Full-Seq 모델이라 가정)

                    # 몇 프레임씩 한 장에 넣을지
                    frames_per_grid = 4
                    num_grids = int(np.ceil(T / frames_per_grid))

                    for g in range(num_grids):
                        start = g * frames_per_grid
                        end   = min(start + frames_per_grid, T)

                        rows = []
                        for t in range(start, end):
                            # ----- RGB -----
                            rgb_t = rgb_seq[t].detach().cpu().numpy()  # [3,H,W]
                            rgb_t = np.transpose(rgb_t, (1, 2, 0))      # [H,W,3]
                            rgb_vis = np.clip(rgb_t * 255.0, 0, 255).astype(np.uint8)
                            rgb_vis = cv2.cvtColor(rgb_vis, cv2.COLOR_RGB2BGR)

                            # ----- 입력 Depth -----
                            depth_in_t = depth_seq[t].detach().cpu().squeeze().numpy()  # [H,W]
                            depth_in_vis_u8 = np.clip(depth_in_t * 255.0, 0, 255).astype(np.uint8)
                            depth_in_vis_u8 = cv2.cvtColor(depth_in_vis_u8, cv2.COLOR_GRAY2BGR)

                            # ----- GT Depth -----
                            gt_t = depth_gt_seq[t].detach().cpu().squeeze().numpy()
                            gt_vis_u8 = np.clip(gt_t * 255.0, 0, 255).astype(np.uint8)
                            gt_vis_u8 = cv2.cvtColor(gt_vis_u8, cv2.COLOR_GRAY2BGR)

                            # ----- Pred Depth -----
                            pred_t = pred_seq[t].detach().cpu()  # 보통 [1,H,W]
                            if pred_t.dim() == 3 and pred_t.shape[0] == 1:
                                pred_t = pred_t[0]               # [H,W]
                            elif pred_t.dim() == 2:
                                pass
                            else:
                                # 혹시 다른 형태면 적당히 squeeze
                                pred_t = pred_t.squeeze()
                            pred_t = pred_t.numpy()

                            # 필요시 min/max normalize 가능
                            # pmin, pmax = float(pred_t.min()), float(pred_t.max())
                            # pred01 = (pred_t - pmin) / (pmax - pmin + 1e-8)
                            pred01 = np.clip(pred_t, 0.0, 1.0)
                            pred_vis_u8 = (pred01 * 255.0).astype(np.uint8)
                            pred_vis_u8 = cv2.cvtColor(pred_vis_u8, cv2.COLOR_GRAY2BGR)

                            # sanity check
                            if np.array_equal(depth_in_vis_u8, pred_vis_u8):
                                print('input and output are equal at t=', t)
                                # assert False  # 원래 있던 assert 유지하고 싶으면 살려도 됨

                            # 한 줄 (4칸) 만들기: [RGB | Depth_in | Pred | GT]
                            row = np.hstack([rgb_vis, depth_in_vis_u8, pred_vis_u8, gt_vis_u8])
                            rows.append(row)

                        # 마지막 grid가 frames_per_grid보다 적은 줄만 있을 수 있음
                        # 그냥 있는 줄만 세로로 쌓기
                        combined_grid = np.vstack(rows)  # (rows_num * H, 4*W, 3)

                        base = f"iter{t_i:05d}_grid{g:02d}"
                        cv2.imwrite(os.path.join(out_dir, f"{base}_combined.png"), combined_grid)
                else:
                    rgb_last   = pick_last_frame(rgb)      # [3,H,W]
                    depth_last = pick_last_frame(depth)    # [C,H,W] (C can be 1 or 3 depending on your pipeline)
                    depth_gt_last    = pick_last_frame(depth_gt) # [1,H,W]
                    pred_ds_last  = pick_last_frame(pred_ds)  # shape from your model, usually [1,H,W]
                    
                    # --- Extract RGB [H,W,3] in uint8 ---
                    rgb_np = rgb_last.detach().cpu().numpy()  # [3,H,W]
                    rgb_np = np.transpose(rgb_np, (1, 2, 0))   # [H,W,3], float
                    # rgb_np = rgb_np * IMNET_STD + IMNET_MEAN
                    rgb_vis = np.clip(rgb_np * 255.0, 0, 255).astype(np.uint8)
                    rgb_vis = cv2.cvtColor(rgb_vis, cv2.COLOR_RGB2BGR)

                    depth_in = depth_last.detach().cpu().squeeze().numpy()
                    depth_in_vis_u8 = np.clip(depth_in * 255.0, 0, 255).astype(np.uint8)
                    depth_in_vis_u8 = cv2.cvtColor(depth_in_vis_u8, cv2.COLOR_GRAY2BGR)

                    # --- Extract GT depth [H,W] in 0..1 (assumed) ---
                    gt = depth_gt_last.detach().cpu().squeeze().numpy()   # [H,W] or [1,H,W] -> [H,W]
                    gt_vis_u8 = np.clip(gt * 255.0, 0, 255).astype(np.uint8)
                    gt_vis_u8 = cv2.cvtColor(gt_vis_u8, cv2.COLOR_GRAY2BGR)

                    # --- Extract Pred depth last frame/channel robustly ---
                    pred = pred_ds_last.detach().cpu()
                    # Handle shapes: [L,1,H,W] or [1,H,W] or [H,W]
                    if pred.dim() == 4:
                        # [L,1,H,W] -> take last frame, channel 0
                        pred = pred[-1, 0, :, :]
                    elif pred.dim() == 3:
                        # [1,H,W] -> channel squeeze
                        pred = pred[0, :, :]
                    # else assume [H,W]
                    pred = pred.numpy()

                    # If pred is not guaranteed in [0,1], uncomment this:
                    # pmin, pmax = float(pred.min()), float(pred.max())
                    # pred01 = (pred - pmin) / (pmax - pmin + 1e-8)
                    # Otherwise, if already [0,1]:
                    pred01 = np.clip(pred, 0.0, 1.0)
                    pred_vis_u8 = (pred01 * 255.0).astype(np.uint8)
                    pred_vis_u8 = cv2.cvtColor(pred_vis_u8, cv2.COLOR_GRAY2BGR)

                    if (np.array_equal(depth_in_vis_u8, pred_vis_u8)) :
                        print('input and output are equal')
                        assert False
                    # --- Write files ---
                    combined = np.hstack([rgb_vis, depth_in_vis_u8, pred_vis_u8, gt_vis_u8])

                    base = f"iter{t_i:05d}"
                    cv2.imwrite(os.path.join(out_dir, f"{base}_combined.png"), combined)

        avg_test_loss = total_test_loss / total_test
        avg_recon_loss = total_recon_loss / total_test
        avg_cls_loss = total_cls_loss / total_test
        recall    = confusion.diag() / confusion.sum(1).clamp_min(1e-9)
        precision = confusion.diag() / confusion.sum(0).clamp_min(1e-9)
        f1        = 2 * (precision * recall) / (precision + recall).clamp_min(1e-9)

        print(f"Test Set : {test_set_name}")
        print(f"Recall per class : {recall.cpu().numpy()}")
        print(f"Precision per class : {precision.cpu().numpy()}")
        print(f"F-1 Score per class : {f1.cpu().numpy()}")
        print(f"Avg Cls Loss : {avg_cls_loss:.4f}")
        print(f"Avg Recon Loss : {avg_recon_loss:.4f}")
        print(f"Avg Loss : {avg_test_loss:.4f}")

        self.summary_writer.add_scalar(f'Test/{test_set_name}/F1_Score', f1.mean().item(), epoch_num)
        self.summary_writer.add_scalar(f'Test/{test_set_name}/Loss', avg_test_loss, epoch_num)

        with open(self.log_file_path, "a") as log_f:
            log_f.write(f"Test Set : {test_set_name}\n")
            log_f.write(f"Recall per class : {recall.cpu().numpy()}\n")
            log_f.write(f"Precision per class : {precision.cpu().numpy()}\n")
            log_f.write(f"F-1 Score per class : {f1.cpu().numpy()}\n")
            log_f.write(f"Avg Cls Loss : {avg_cls_loss:.4f}\n")
            log_f.write(f"Avg Recon Loss : {avg_recon_loss:.4f}\n")
            log_f.write(f"Avg Loss : {avg_test_loss:.4f}\n")

    def plot(self, plot_generator, epoch_num, test_set_name):
        self.model.eval()
        with torch.no_grad():
            pass
        pass

# HCL Comment : Following Epoch will calculate Recall, Precision, and F-1 Score
class ReconClsEpoch_PrevInt():
    def __init__(self, args, configs, model):
        self.model = model
        self.cost_func = nn.CrossEntropyLoss()
        self.tot_epoch = args.epochs
        self.configs = configs

        print('Utilizing AdamW optimizer!')
        self.optimizer = torch.optim.AdamW(
            self.param_groups(self.model, self.configs),
            lr=configs["LearningRate"], betas=(0.9, 0.999), eps=1e-8,
            weight_decay=0.0,
            )

        self.scheduler = None
        self.global_step = 0
        self.warmup_epochs = 5
        self.max_epochs = self.tot_epoch
        self.max_grad_norm = 1.0  # gradient clipping

        self.log_path = configs['log_path']
        self.plot_path = self.log_path + "/plot"
        self.log_file_path = self.log_path + "/logs.txt"
        self.summary_writer = SummaryWriter('./runs/{}'.format(args.test_name))
    
        self.depth_restoration_train_with_masks =  configs["Mask"]

    @staticmethod
    def param_groups(model, configs):
        decay, no_decay = [], []
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            nl = n.lower()
            is_norm = any(k in n.lower() for k in ["norm", "bn", "ln", "layernorm"])
            is_bias = nl.endswith(".bias")
            is_pos  = ("pos_embed" in n) or ("position" in n)
            is_token = nl.endswith('query')
            if is_norm or is_bias or is_pos or is_token:
                no_decay.append(p)
            else:
                decay.append(p)
        return [
            {"params": decay,   "weight_decay": configs["WeightDecay"]},  # you can bump to 1e-3 once stable
            {"params": no_decay,"weight_decay": 0.0},
        ]

    def _build_scheduler_if_needed(self, steps_per_epoch):
        if self.scheduler is not None:
            return
        total_steps  = steps_per_epoch * self.max_epochs
        warmup_steps = steps_per_epoch * self.warmup_epochs

        def lr_lambda(step):
            if step < warmup_steps:
                return step / max(1, warmup_steps)  # linear warmup 0->1
            progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            return 0.5 * (1.0 + math.cos(math.pi * progress))  # cosine 1->0

        self.scheduler = LambdaLR(self.optimizer, lr_lambda=lr_lambda)

    def get_loss_depth_restoration(self, syn_ds, ins_masks, pred_ds, pred_ds_initial):
        f = 625.22
        ori_h = 480
        ori_w = 640
        
        loss_instance_weight = 1.0
        loss_background_weight = 0.4
        loss_normal_weight = 0.1
        loss_grad_weight = 0.6
        loss_weight_d_initial = 0.4

        l1 = nn.L1Loss(reduction='none')
        grad_loss = GradientLoss()

        # ---- Flatten time (if any) for per-frame ops ----
        syn4,  B, L = _flatten_time(syn_ds)             # [BL,1,H,W]
        pr4,   _, _ = _flatten_time(pred_ds)            # [BL,1,H,W]
        pr0_4, _, _ = _flatten_time(pred_ds_initial)    # [BL,1,H,W]
        if ins_masks is not None:
            m4, _, _ = _flatten_time(ins_masks)         # [BL,1,H,W]
        else:
            m4 = None

        H, W = syn4.shape[-2], syn4.shape[-1]
        scale_h = H / float(ori_h)
        scale_w = W / float(ori_w)

        # ---- Surface normals (per-frame) ----
        normal_labels, _, _ = get_surface_normal(syn4,  f, scale_h, scale_w)  # [BL,3,H,W]
        normal_pred,   _, _ = get_surface_normal(pr4,   f, scale_h, scale_w)  # [BL,3,H,W]
        normal_pred_ori, _, _ = get_surface_normal(pr0_4, f, scale_h, scale_w)

        # ---- Per-pixel composite losses (no reduction yet) ----
        # Depth L1
        l_depth_final = l1(pr4, syn4)                   # [BL,1,H,W]
        l_depth_init  = l1(pr0_4, syn4)                 # [BL,1,H,W]

        # Normal L1 (mean over 3 channels)
        l_norm_final = torch.mean(l1(normal_pred, normal_labels), dim=1, keepdim=True)      # [BL,1,H,W]
        l_norm_init  = torch.mean(l1(normal_pred_ori, normal_labels), dim=1, keepdim=True)  # [BL,1,H,W]

        # Gradient loss (already reduced to scalar if we call it once; we want per-pixel weights, so compute “map” version)
        # To keep your original behavior (per-pixel map), we replicate GradientLoss in-place:
        def grad_map(a, b):
            # returns per-pixel |dx|+|dy| map with same shape as inputs
            # reuse Sobel from grad_loss (same params)
            sob = grad_loss.sobel
            ag = sob(a); bg = sob(b)           # [BL,2,H,W]
            ag_dx, ag_dy = ag[:, 0:1], ag[:, 1:2]
            bg_dx, bg_dy = bg[:, 0:1], bg[:, 1:2]
            return (ag_dx - bg_dx).abs() + (ag_dy - bg_dy).abs()  # [BL,1,H,W]

        l_grad_final = grad_map(pr4, syn4)    # [BL,1,H,W]
        l_grad_init  = grad_map(pr0_4, syn4)  # [BL,1,H,W]

        loss_d_initial = l_depth_init + loss_normal_weight * l_norm_init + loss_grad_weight * l_grad_init
        loss_d_with_confidence = l_depth_final + loss_normal_weight * l_norm_final + loss_grad_weight * l_grad_final
        loss_map = loss_d_with_confidence + loss_weight_d_initial * loss_d_initial    # [BL,1,H,W]

        # ---- Reductions (with/without masks) ----
        def safe_mean(x, w=None):
            if w is None:
                return x.mean()
            num = (x * w).sum()
            den = w.sum().clamp_min(1.0)
            return num / den

        if not getattr(self, 'depth_restoration_train_with_masks', False) or m4 is None:
            loss_instance = safe_mean(loss_map)   # define for API consistency
            loss_background = loss_instance
            loss_total = loss_instance
        else:
            # m4 is [BL,1,H,W] in {0,1}; instance vs background weighting
            m_inst = (m4 > 0.5).float()
            m_back = 1.0 - m_inst

            num_instance = m_inst.sum().clamp_min(1.0)
            num_background = m_back.sum().clamp_min(1.0)

            loss_instance = (loss_map * m_inst).sum() / num_instance
            loss_background = (loss_map * m_back).sum() / num_background

            loss_total = loss_instance_weight * loss_instance + loss_background_weight * loss_background

        # Normal outputs must match original return shapes; keep as 5D when L>1 if you need them per-frame.
        # Here we return normals in flattened form to avoid inflating memory; adapt if your caller expects 4D/5D.
        return normal_labels, normal_pred, loss_instance, loss_background, loss_total
        
    def set_bn_eval(self):
        for name, m in self.model.named_modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)):
                sname = _strip_dp(name)
                if sname.startswith('cls'):
                    m.train()
                else :
                    m.eval()

    def train(self, train_generator, epoch_num, debug=False):
        self.model.train()
        if self.configs['Freeze_Backbone'] :
            print("Depth Reconstruction backbone is frozen")
            self.set_bn_eval()
            # self._build_scheduler_if_needed(len(train_generator))
            
            # Only cls.* should require grad
            for n, p in self.model.named_parameters():
                sn = _strip_dp(n)
                if sn.startswith('cls'):
                    assert p.requires_grad, f"{n} should be trainable"
                else:
                    assert not p.requires_grad, f"{n} should be frozen"

            # All BNs in eval
            for name, m in self.model.named_modules():
                if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)):
                    sname = _strip_dp(name)
                    if not sname.startswith('cls'):
                        assert not m.training, "BN should be in eval mode"
        else :
            print("Depth Reconstruction backbone is Freed!")

        total_train = 0
        total_train_loss = 0
        total_recon_loss = 0
        total_cls_loss = 0

        print(f"===================== Training : Epoch {epoch_num+1} ===========================")
        with open(self.log_file_path, "a") as log_f:
            log_f.write(f"===================== Training : Epoch {epoch_num+1} ===========================\n")

        for i, sample in enumerate(tqdm(train_generator)):
            rgb   = sample['rgb_input'].to(device).float()
            depth = sample['depth_input'].to(device).float()
            depth_gt = sample['depth_gt'].to(device).float()
            ins_masks = sample['id'].to(device).float()
            label = sample['label'].to(device).long()
            prev_label = sample['prev_label'].to(device).float()

            pred_ds, pred_ds_initial, confidence_sim_ds, confidence_initial, pred_cls_logits = self.model(rgb, depth, prev_label)
            
            # Some models accepts a Sequence, but only outputs 
            # reconstructs the last depth.
            if pred_ds.shape != depth_gt.shape :  
                depth_gt = depth_gt[:,-1,:,:,:]
                ins_masks = ins_masks[:,-1,:,:,:]
            
            if self.configs['Freeze_Backbone'] :
                normal_labels, normal_pred, loss_instance, loss_background, loss_recon = self.get_loss_depth_restoration(depth_gt, ins_masks, pred_ds, pred_ds_initial)
                loss_intention = self.cost_func(pred_cls_logits, label)
                loss = loss_recon + loss_intention
            else : 
                normal_labels, normal_pred, loss_instance, loss_background, loss_recon = self.get_loss_depth_restoration(depth_gt, ins_masks, pred_ds, pred_ds_initial)
                loss_intention = self.cost_func(pred_cls_logits, label)
                loss = loss_recon + loss_intention
                
            self.optimizer.zero_grad()
            loss.backward()
            clip_grad_norm_(self.model.parameters(), max_norm=self.max_grad_norm)
            self.optimizer.step()

            # self.scheduler.step()
            # self.global_step += 1

            total_train_loss += loss.item() * rgb.size(0)
            total_recon_loss += loss_recon.item() * rgb.size(0)
            total_cls_loss += loss_intention.item() * rgb.size(0)
            total_train += rgb.size(0)

            avg_loss = total_train_loss / total_train
            avg_loss_recon = total_recon_loss / total_train
            avg_loss_cls = total_cls_loss / total_train

            if (i + 1) % 100 == 0:
                curr_lr = self.optimizer.param_groups[0]['lr']
                print(f"Epoch [{epoch_num+1}/{self.tot_epoch}], "
                      f"Step [{i+1}/{len(train_generator)}], "
                      f"Avg Cls Loss: {avg_loss_cls:.4f}, "
                      f"Avg Recon Loss: {avg_loss_recon:.4f}, "
                      f"Avg Loss: {avg_loss:.4f}, LR: {curr_lr:.6g}")

                self.summary_writer.add_scalar('Train/Loss', avg_loss,
                                               epoch_num * len(train_generator) + i)
                self.summary_writer.add_scalar('Train/LR', curr_lr,
                                               epoch_num * len(train_generator) + i)
                with open(self.log_file_path, "a") as log_f:
                    log_f.write(f"Epoch [{epoch_num+1}/{self.tot_epoch}], "
                                f"Step [{i+1}/{len(train_generator)}], "
                                f"Avg Cls Loss: {avg_loss_cls:.4f}, "
                                f"Avg Recon Loss: {avg_loss_recon:.4f}, "
                                f"Avg Loss: {avg_loss:.4f}, LR: {curr_lr:.6g}\n")
                if debug:
                    break

        print(f"===================== Testing : Epoch {epoch_num+1} ===========================")
        with open(self.log_file_path, "a") as log_f:
            log_f.write(f"===================== Testing : Epoch {epoch_num+1} ===========================\n")

    @torch.no_grad()
    def test(self, test_generator, epoch_num, test_set_name, debug=False):
        self.model.eval()
        
        N = len(test_generator)

        num_to_save = min(15, N)
        save_indices = set(np.linspace(0, max(N - 1, 0), num=num_to_save, dtype=int))

        # ---- Output dir ----
        out_dir = os.path.join(self.log_path, "outputs", f"epoch{epoch_num}_{test_set_name}")
        os.makedirs(out_dir, exist_ok=True)

        total_test = 0
        total_test_loss = 0.0
        total_recon_loss = 0
        total_cls_loss = 0
        
        confusion = torch.zeros(3, 3, device=device)
        prev_label = torch.tensor([0]).to(device).float()

        for t_i, sample in enumerate(tqdm(test_generator)):
            assert sample['depth_input'].shape[0] == 1, "Batch size must be 1"

            rgb   = sample['rgb_input'].to(device).float()
            depth = sample['depth_input'].to(device).float()
            depth_gt = sample['depth_gt'].to(device).float()
            ins_masks = sample['id'].to(device).float()
            label = sample['label'].to(device).long()

            pred_ds, pred_ds_initial, confidence_sim_ds, confidence_initial, pred_cls_logits = self.model(rgb, depth, prev_label)

            # Some models accepts a Sequence, but only outputs 
            # reconstructs the last depth.
            if pred_ds.shape != depth_gt.shape :  
                depth_gt = depth_gt[:,-1,:,:,:]
                depth = depth[:,-1,:,:,:]
                ins_masks = ins_masks[:,-1,:,:,:]
                rgb = rgb[:,-1,:,:,:]
                
            normal_labels, normal_pred, loss_instance, loss_background, loss_recon = self.get_loss_depth_restoration(depth_gt, ins_masks, pred_ds, pred_ds_initial)
            loss_intention = self.cost_func(pred_cls_logits, label)
            loss = loss_recon + loss_intention
            
            total_test_loss += loss.item() * rgb.size(0)
            total_recon_loss += loss_recon.item() * rgb.size(0)
            total_cls_loss += loss_intention.item() * rgb.size(0)
            total_test += rgb.size(0)

            preds = pred_cls_logits.argmax(dim=1)
            prev_label = preds

            for t, p in zip(label.view(-1), preds.view(-1)):
                confusion[t.long(), p.long()] += 1

            if debug and t_i > 50:
                break            

            if t_i in save_indices:
                # idx = -1
                # rgb_last = rgb[-1, idx, :, : , :]
                # depth_last = depth[-1, idx, :, :, :]
                # depth_gt_last = depth_gt[-1, idx, :, :, :]
                # pred_ds_last = pred_ds[-1, idx, :, :, :]

                rgb_last   = pick_last_frame(rgb)      # [3,H,W]
                depth_last = pick_last_frame(depth)    # [C,H,W] (C can be 1 or 3 depending on your pipeline)
                depth_gt_last    = pick_last_frame(depth_gt) # [1,H,W]
                pred_ds_last  = pick_last_frame(pred_ds)  # shape from your model, usually [1,H,W]
                
                # --- Extract RGB [H,W,3] in uint8 ---
                rgb_np = rgb_last.detach().cpu().numpy()  # [3,H,W]
                rgb_np = np.transpose(rgb_np, (1, 2, 0))   # [H,W,3], float
                # rgb_np = rgb_np * IMNET_STD + IMNET_MEAN
                rgb_vis = np.clip(rgb_np * 255.0, 0, 255).astype(np.uint8)
                rgb_vis = cv2.cvtColor(rgb_vis, cv2.COLOR_RGB2BGR)

                depth_in = depth_last.detach().cpu().squeeze().numpy()
                depth_in_vis_u8 = np.clip(depth_in * 255.0, 0, 255).astype(np.uint8)
                depth_in_vis_u8 = cv2.cvtColor(depth_in_vis_u8, cv2.COLOR_GRAY2BGR)

                # --- Extract GT depth [H,W] in 0..1 (assumed) ---
                gt = depth_gt_last.detach().cpu().squeeze().numpy()   # [H,W] or [1,H,W] -> [H,W]
                gt_vis_u8 = np.clip(gt * 255.0, 0, 255).astype(np.uint8)
                gt_vis_u8 = cv2.cvtColor(gt_vis_u8, cv2.COLOR_GRAY2BGR)

                # --- Extract Pred depth last frame/channel robustly ---
                pred = pred_ds_last.detach().cpu()
                # Handle shapes: [L,1,H,W] or [1,H,W] or [H,W]
                if pred.dim() == 4:
                    # [L,1,H,W] -> take last frame, channel 0
                    pred = pred[-1, 0, :, :]
                elif pred.dim() == 3:
                    # [1,H,W] -> channel squeeze
                    pred = pred[0, :, :]
                # else assume [H,W]
                pred = pred.numpy()

                # If pred is not guaranteed in [0,1], uncomment this:
                # pmin, pmax = float(pred.min()), float(pred.max())
                # pred01 = (pred - pmin) / (pmax - pmin + 1e-8)
                # Otherwise, if already [0,1]:
                pred01 = np.clip(pred, 0.0, 1.0)
                pred_vis_u8 = (pred01 * 255.0).astype(np.uint8)
                pred_vis_u8 = cv2.cvtColor(pred_vis_u8, cv2.COLOR_GRAY2BGR)

                if (np.array_equal(depth_in_vis_u8, pred_vis_u8)) :
                    print('input and output are equal')
                    assert False
                # --- Write files ---
                combined = np.hstack([rgb_vis, depth_in_vis_u8, pred_vis_u8, gt_vis_u8])

                base = f"iter{t_i:05d}"
                cv2.imwrite(os.path.join(out_dir, f"{base}_combined.png"), combined)

        avg_test_loss = total_test_loss / total_test
        avg_recon_loss = total_recon_loss / total_test
        avg_cls_loss = total_cls_loss / total_test
        recall    = confusion.diag() / confusion.sum(1).clamp_min(1e-9)
        precision = confusion.diag() / confusion.sum(0).clamp_min(1e-9)
        f1        = 2 * (precision * recall) / (precision + recall).clamp_min(1e-9)

        print(f"Test Set : {test_set_name}")
        print(f"Recall per class : {recall.cpu().numpy()}")
        print(f"Precision per class : {precision.cpu().numpy()}")
        print(f"F-1 Score per class : {f1.cpu().numpy()}")
        print(f"Avg Cls Loss : {avg_cls_loss:.4f}")
        print(f"Avg Recon Loss : {avg_recon_loss:.4f}")
        print(f"Avg Loss : {avg_test_loss:.4f}")

        self.summary_writer.add_scalar(f'Test/{test_set_name}/F1_Score', f1.mean().item(), epoch_num)
        self.summary_writer.add_scalar(f'Test/{test_set_name}/Loss', avg_test_loss, epoch_num)

        with open(self.log_file_path, "a") as log_f:
            log_f.write(f"Test Set : {test_set_name}\n")
            log_f.write(f"Recall per class : {recall.cpu().numpy()}\n")
            log_f.write(f"Precision per class : {precision.cpu().numpy()}\n")
            log_f.write(f"F-1 Score per class : {f1.cpu().numpy()}\n")
            log_f.write(f"Avg Cls Loss : {avg_cls_loss:.4f}\n")
            log_f.write(f"Avg Recon Loss : {avg_recon_loss:.4f}\n")
            log_f.write(f"Avg Loss : {avg_test_loss:.4f}\n")

    def plot(self, plot_generator, epoch_num, test_set_name):
        self.model.eval()
        with torch.no_grad():
            pass
        pass


class ReconClsTableEpoch():
    def __init__(self, args, configs, model):
        self.model = model
        self.cost_func = nn.CrossEntropyLoss()
        self.tot_epoch = args.epochs
        self.configs = configs

        print('Utilizing AdamW optimizer!')
        self.optimizer = torch.optim.AdamW(
            self.param_groups(self.model, self.configs),
            lr=configs["LearningRate"], betas=(0.9, 0.999), eps=1e-8,
            weight_decay=0.0,
            )

        self.scheduler = None
        self.global_step = 0
        self.warmup_epochs = 5
        self.max_epochs = self.tot_epoch
        self.max_grad_norm = 1.0  # gradient clipping

        self.log_path = configs['log_path']
        self.plot_path = self.log_path + "/plot"
        self.log_file_path = self.log_path + "/logs.txt"
        self.summary_writer = SummaryWriter('./runs/{}'.format(args.test_name))
    
        self.depth_restoration_train_with_masks =  configs["Mask"]

    @staticmethod
    def param_groups(model, configs):
        decay, no_decay = [], []
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            nl = n.lower()
            is_norm = any(k in n.lower() for k in ["norm", "bn", "ln", "layernorm"])
            is_bias = nl.endswith(".bias")
            is_pos  = ("pos_embed" in n) or ("position" in n)
            is_token = nl.endswith('query')
            if is_norm or is_bias or is_pos or is_token:
                no_decay.append(p)
            else:
                decay.append(p)
        return [
            {"params": decay,   "weight_decay": configs["WeightDecay"]},  # you can bump to 1e-3 once stable
            {"params": no_decay,"weight_decay": 0.0},
        ]

    def _build_scheduler_if_needed(self, steps_per_epoch):
        if self.scheduler is not None:
            return
        total_steps  = steps_per_epoch * self.max_epochs
        warmup_steps = steps_per_epoch * self.warmup_epochs

        def lr_lambda(step):
            if step < warmup_steps:
                return step / max(1, warmup_steps)  # linear warmup 0->1
            progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            return 0.5 * (1.0 + math.cos(math.pi * progress))  # cosine 1->0

        self.scheduler = LambdaLR(self.optimizer, lr_lambda=lr_lambda)

    def get_loss_depth_restoration(self, syn_ds, ins_masks, pred_ds, pred_ds_initial):
        f = 625.22
        ori_h = 480
        ori_w = 640
        
        loss_instance_weight = 1.0
        loss_background_weight = 0.4
        loss_normal_weight = 0.1
        loss_grad_weight = 0.6
        loss_weight_d_initial = 0.4

        l1 = nn.L1Loss(reduction='none')
        grad_loss = GradientLoss()

        # ---- Flatten time (if any) for per-frame ops ----
        syn4,  B, L = _flatten_time(syn_ds)             # [BL,1,H,W]
        pr4,   _, _ = _flatten_time(pred_ds)            # [BL,1,H,W]
        pr0_4, _, _ = _flatten_time(pred_ds_initial)    # [BL,1,H,W]
        if ins_masks is not None:
            m4, _, _ = _flatten_time(ins_masks)         # [BL,1,H,W]
        else:
            m4 = None

        H, W = syn4.shape[-2], syn4.shape[-1]
        scale_h = H / float(ori_h)
        scale_w = W / float(ori_w)

        # ---- Surface normals (per-frame) ----
        normal_labels, _, _ = get_surface_normal(syn4,  f, scale_h, scale_w)  # [BL,3,H,W]
        normal_pred,   _, _ = get_surface_normal(pr4,   f, scale_h, scale_w)  # [BL,3,H,W]
        normal_pred_ori, _, _ = get_surface_normal(pr0_4, f, scale_h, scale_w)

        # ---- Per-pixel composite losses (no reduction yet) ----
        # Depth L1
        l_depth_final = l1(pr4, syn4)                   # [BL,1,H,W]
        l_depth_init  = l1(pr0_4, syn4)                 # [BL,1,H,W]

        # Normal L1 (mean over 3 channels)
        l_norm_final = torch.mean(l1(normal_pred, normal_labels), dim=1, keepdim=True)      # [BL,1,H,W]
        l_norm_init  = torch.mean(l1(normal_pred_ori, normal_labels), dim=1, keepdim=True)  # [BL,1,H,W]

        # Gradient loss (already reduced to scalar if we call it once; we want per-pixel weights, so compute “map” version)
        # To keep your original behavior (per-pixel map), we replicate GradientLoss in-place:
        def grad_map(a, b):
            # returns per-pixel |dx|+|dy| map with same shape as inputs
            # reuse Sobel from grad_loss (same params)
            sob = grad_loss.sobel
            ag = sob(a); bg = sob(b)           # [BL,2,H,W]
            ag_dx, ag_dy = ag[:, 0:1], ag[:, 1:2]
            bg_dx, bg_dy = bg[:, 0:1], bg[:, 1:2]
            return (ag_dx - bg_dx).abs() + (ag_dy - bg_dy).abs()  # [BL,1,H,W]

        l_grad_final = grad_map(pr4, syn4)    # [BL,1,H,W]
        l_grad_init  = grad_map(pr0_4, syn4)  # [BL,1,H,W]

        loss_d_initial = l_depth_init + loss_normal_weight * l_norm_init + loss_grad_weight * l_grad_init
        loss_d_with_confidence = l_depth_final + loss_normal_weight * l_norm_final + loss_grad_weight * l_grad_final
        loss_map = loss_d_with_confidence + loss_weight_d_initial * loss_d_initial    # [BL,1,H,W]

        # ---- Reductions (with/without masks) ----
        def safe_mean(x, w=None):
            if w is None:
                return x.mean()
            num = (x * w).sum()
            den = w.sum().clamp_min(1.0)
            return num / den

        if not getattr(self, 'depth_restoration_train_with_masks', False) or m4 is None:
            loss_instance = safe_mean(loss_map)   # define for API consistency
            loss_background = loss_instance
            loss_total = loss_instance
        else:
            # m4 is [BL,1,H,W] in {0,1}; instance vs background weighting
            m_inst = (m4 > 0.5).float()
            m_back = 1.0 - m_inst

            num_instance = m_inst.sum().clamp_min(1.0)
            num_background = m_back.sum().clamp_min(1.0)

            loss_instance = (loss_map * m_inst).sum() / num_instance
            loss_background = (loss_map * m_back).sum() / num_background

            loss_total = loss_instance_weight * loss_instance + loss_background_weight * loss_background

        # Normal outputs must match original return shapes; keep as 5D when L>1 if you need them per-frame.
        # Here we return normals in flattened form to avoid inflating memory; adapt if your caller expects 4D/5D.
        return normal_labels, normal_pred, loss_instance, loss_background, loss_total
        
    def set_bn_eval(self):
        for name, m in self.model.named_modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)):
                sname = _strip_dp(name)
                if sname.startswith('cls'):
                    m.train()
                else :
                    m.eval()

    def train(self, train_generator, epoch_num, debug=False):
        self.model.train()
        if self.configs['Freeze_Backbone'] :
            print("Depth Reconstruction backbone is frozen")
            self.set_bn_eval()
            # self._build_scheduler_if_needed(len(train_generator))
            
            # Only cls.* should require grad
            for n, p in self.model.named_parameters():
                sn = _strip_dp(n)
                if sn.startswith('cls'):
                    assert p.requires_grad, f"{n} should be trainable"
                else:
                    assert not p.requires_grad, f"{n} should be frozen"

            # All BNs in eval
            for name, m in self.model.named_modules():
                if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)):
                    sname = _strip_dp(name)
                    if not sname.startswith('cls'):
                        assert not m.training, "BN should be in eval mode"
        else :
            print("Depth Reconstruction backbone is Freed!")

        total_train = 0
        total_train_loss = 0
        total_recon_loss = 0
        total_cls_loss = 0
        total_table_loss = 0

        print(f"===================== Training : Epoch {epoch_num+1} ===========================")
        with open(self.log_file_path, "a") as log_f:
            log_f.write(f"===================== Training : Epoch {epoch_num+1} ===========================\n")

        for i, sample in enumerate(tqdm(train_generator)):
            rgb   = sample['rgb_input'].to(device).float()
            depth = sample['depth_input'].to(device).float()
            depth_gt = sample['depth_gt'].to(device).float()
            ins_masks = sample['id'].to(device).float()
            label = sample['label'].to(device).long()
            table_label = sample['table_off'].to(device).long()

            pred_ds, pred_ds_initial, confidence_sim_ds, confidence_initial, pred_cls_logits, pred_table_off_logits = self.model(rgb, depth)
            
            # Some models accepts a Sequence, but only outputs 
            # reconstructs the last depth.
            if pred_ds.shape != depth_gt.shape :  
                depth_gt = depth_gt[:,-1,:,:,:]
                ins_masks = ins_masks[:,-1,:,:,:]
            
            normal_labels, normal_pred, loss_instance, loss_background, loss_recon = self.get_loss_depth_restoration(depth_gt, ins_masks, pred_ds, pred_ds_initial)
            loss_intention = self.cost_func(pred_cls_logits, label)
            loss_table = self.cost_func(pred_table_off_logits, table_label)
            loss = loss_recon + loss_intention + loss_table
                
            self.optimizer.zero_grad()
            loss.backward()
            clip_grad_norm_(self.model.parameters(), max_norm=self.max_grad_norm)
            self.optimizer.step()

            # self.scheduler.step()
            # self.global_step += 1

            total_train_loss += loss.item() * rgb.size(0)
            total_recon_loss += loss_recon.item() * rgb.size(0)
            total_cls_loss += loss_intention.item() * rgb.size(0)
            total_table_loss += loss_table.item() * depth.size(0)
            
            total_train += rgb.size(0)

            avg_loss = total_train_loss / total_train
            avg_loss_recon = total_recon_loss / total_train
            avg_loss_cls = total_cls_loss / total_train
            avg_loss_table = total_table_loss / total_train

            if (i + 1) % 100 == 0:
                curr_lr = self.optimizer.param_groups[0]['lr']
                print(f"Epoch [{epoch_num+1}/{self.tot_epoch}], "
                      f"Step [{i+1}/{len(train_generator)}], "
                      f"Avg Cls Loss: {avg_loss_cls:.4f}, "
                      f"Avg Recon Loss: {avg_loss_recon:.4f}, "
                      f"Avg Table Loss: {avg_loss_table:.4f}, "
                      f"Avg Loss: {avg_loss:.4f}, LR: {curr_lr:.6g}")

                self.summary_writer.add_scalar('Train/Loss', avg_loss,
                                               epoch_num * len(train_generator) + i)
                self.summary_writer.add_scalar('Train/LR', curr_lr,
                                               epoch_num * len(train_generator) + i)
                with open(self.log_file_path, "a") as log_f:
                    log_f.write(f"Epoch [{epoch_num+1}/{self.tot_epoch}], "
                                f"Step [{i+1}/{len(train_generator)}], "
                                f"Avg Cls Loss: {avg_loss_cls:.4f}, "
                                f"Avg Recon Loss: {avg_loss_recon:.4f}, "
                                f"Avg Table Loss: {avg_loss_table:.4f}, "
                                f"Avg Loss: {avg_loss:.4f}, LR: {curr_lr:.6g}\n")
                if debug:
                    break

        print(f"===================== Testing : Epoch {epoch_num+1} ===========================")
        with open(self.log_file_path, "a") as log_f:
            log_f.write(f"===================== Testing : Epoch {epoch_num+1} ===========================\n")

    @torch.no_grad()
    def test(self, test_generator, epoch_num, test_set_name, debug=False):
        self.model.eval()
        
        N = len(test_generator)

        num_to_save = min(15, N)
        save_indices = set(np.linspace(0, max(N - 1, 0), num=num_to_save, dtype=int))

        # ---- Output dir ----
        out_dir = os.path.join(self.log_path, "outputs", f"epoch{epoch_num}_{test_set_name}")
        os.makedirs(out_dir, exist_ok=True)

        total_test = 0
        total_test_loss = 0.0
        total_recon_loss = 0
        total_cls_loss = 0
        total_table_loss = 0
        
        confusion = torch.zeros(3, 3, device=device)
        confusion_table = torch.zeros(2, 2, device= device)

        for t_i, sample in enumerate(tqdm(test_generator)):
            rgb   = sample['rgb_input'].to(device).float()
            depth = sample['depth_input'].to(device).float()
            depth_gt = sample['depth_gt'].to(device).float()
            ins_masks = sample['id'].to(device).float()
            label = sample['label'].to(device).long()
            table_label = sample['table_off'].to(device).long()

            pred_ds, pred_ds_initial, confidence_sim_ds, confidence_initial, pred_cls_logits, pred_table_off_logits = self.model(rgb, depth)

            # Some models accepts a Sequence, but only outputs 
            # reconstructs the last depth.
            if pred_ds.shape != depth_gt.shape :  
                depth_gt = depth_gt[:,-1,:,:,:]
                depth = depth[:,-1,:,:,:]
                ins_masks = ins_masks[:,-1,:,:,:]
                rgb = rgb[:,-1,:,:,:]
                
            normal_labels, normal_pred, loss_instance, loss_background, loss_recon = self.get_loss_depth_restoration(depth_gt, ins_masks, pred_ds, pred_ds_initial)
            loss_intention = self.cost_func(pred_cls_logits, label)
            loss_table = self.cost_func(pred_table_off_logits, table_label)
            loss = loss_recon + loss_intention + loss_table
            
            total_test_loss += loss.item() * rgb.size(0)
            total_recon_loss += loss_recon.item() * rgb.size(0)
            total_cls_loss += loss_intention.item() * rgb.size(0)
            total_table_loss += loss_table.item() * depth.size(0)

            total_test += rgb.size(0)

            preds = pred_cls_logits.argmax(dim=1)
            preds_table = pred_table_off_logits.argmax(dim=1)

            for t, p in zip(label.view(-1), preds.view(-1)):
                confusion[t.long(), p.long()] += 1

            for t, p in zip(table_label.view(-1), preds_table.view(-1)):
                confusion_table[t.long(), p.long()] += 1

            if debug and t_i > 50:
                break            

            if t_i in save_indices:
                # idx = -1
                # rgb_last = rgb[-1, idx, :, : , :]
                # depth_last = depth[-1, idx, :, :, :]
                # depth_gt_last = depth_gt[-1, idx, :, :, :]
                # pred_ds_last = pred_ds[-1, idx, :, :, :]

                rgb_last   = pick_last_frame(rgb)      # [3,H,W]
                depth_last = pick_last_frame(depth)    # [C,H,W] (C can be 1 or 3 depending on your pipeline)
                depth_gt_last    = pick_last_frame(depth_gt) # [1,H,W]
                pred_ds_last  = pick_last_frame(pred_ds)  # shape from your model, usually [1,H,W]
                
                # --- Extract RGB [H,W,3] in uint8 ---
                rgb_np = rgb_last.detach().cpu().numpy()  # [3,H,W]
                rgb_np = np.transpose(rgb_np, (1, 2, 0))   # [H,W,3], float
                # rgb_np = rgb_np * IMNET_STD + IMNET_MEAN
                rgb_vis = np.clip(rgb_np * 255.0, 0, 255).astype(np.uint8)
                rgb_vis = cv2.cvtColor(rgb_vis, cv2.COLOR_RGB2BGR)

                depth_in = depth_last.detach().cpu().squeeze().numpy()
                depth_in_vis_u8 = np.clip(depth_in * 255.0, 0, 255).astype(np.uint8)
                depth_in_vis_u8 = cv2.cvtColor(depth_in_vis_u8, cv2.COLOR_GRAY2BGR)

                # --- Extract GT depth [H,W] in 0..1 (assumed) ---
                gt = depth_gt_last.detach().cpu().squeeze().numpy()   # [H,W] or [1,H,W] -> [H,W]
                gt_vis_u8 = np.clip(gt * 255.0, 0, 255).astype(np.uint8)
                gt_vis_u8 = cv2.cvtColor(gt_vis_u8, cv2.COLOR_GRAY2BGR)

                # --- Extract Pred depth last frame/channel robustly ---
                pred = pred_ds_last.detach().cpu()
                # Handle shapes: [L,1,H,W] or [1,H,W] or [H,W]
                if pred.dim() == 4:
                    # [L,1,H,W] -> take last frame, channel 0
                    pred = pred[-1, 0, :, :]
                elif pred.dim() == 3:
                    # [1,H,W] -> channel squeeze
                    pred = pred[0, :, :]
                # else assume [H,W]
                pred = pred.numpy()

                # If pred is not guaranteed in [0,1], uncomment this:
                # pmin, pmax = float(pred.min()), float(pred.max())
                # pred01 = (pred - pmin) / (pmax - pmin + 1e-8)
                # Otherwise, if already [0,1]:
                pred01 = np.clip(pred, 0.0, 1.0)
                pred_vis_u8 = (pred01 * 255.0).astype(np.uint8)
                pred_vis_u8 = cv2.cvtColor(pred_vis_u8, cv2.COLOR_GRAY2BGR)

                if (np.array_equal(depth_in_vis_u8, pred_vis_u8)) :
                    print('input and output are equal')
                    assert False
                # --- Write files ---
                combined = np.hstack([rgb_vis, depth_in_vis_u8, pred_vis_u8, gt_vis_u8])

                base = f"iter{t_i:05d}"
                cv2.imwrite(os.path.join(out_dir, f"{base}_combined.png"), combined)

        avg_test_loss = total_test_loss / total_test
        avg_recon_loss = total_recon_loss / total_test
        avg_cls_loss = total_cls_loss / total_test
        avg_loss_table = total_table_loss / total_test

        recall    = confusion.diag() / confusion.sum(1).clamp_min(1e-9)
        precision = confusion.diag() / confusion.sum(0).clamp_min(1e-9)
        f1        = 2 * (precision * recall) / (precision + recall).clamp_min(1e-9)

        recall_table    = confusion_table.diag() / confusion_table.sum(1).clamp_min(1e-9)
        precision_table = confusion_table.diag() / confusion_table.sum(0).clamp_min(1e-9)
        f1_table        = 2 * (precision_table * recall_table) / (precision_table + recall_table).clamp_min(1e-9)

        print(f"Test Set : {test_set_name}")
        print(f"Recall per class : {recall.cpu().numpy()}")
        print(f"Precision per class : {precision.cpu().numpy()}")
        print(f"F-1 Score per class : {f1.cpu().numpy()}")
        print(f"Recall Table Off per class : {recall_table.cpu().numpy()}")
        print(f"Precision Table Off per class : {precision_table.cpu().numpy()}")
        print(f"F-1 Score Table Off per class : {f1_table.cpu().numpy()}")
        print(f"Avg Cls Loss : {avg_cls_loss:.4f}")
        print(f"Avg Recon Loss : {avg_recon_loss:.4f}")
        print(f"Avg Table Loss : {avg_loss_table:.4f}")
        print(f"Avg Loss : {avg_test_loss:.4f}")

        self.summary_writer.add_scalar(f'Test/{test_set_name}/F1_Score', f1.mean().item(), epoch_num)
        self.summary_writer.add_scalar(f'Test/{test_set_name}/Loss', avg_test_loss, epoch_num)

        with open(self.log_file_path, "a") as log_f:
            log_f.write(f"Test Set : {test_set_name}\n")
            log_f.write(f"Recall per class : {recall.cpu().numpy()}\n")
            log_f.write(f"Precision per class : {precision.cpu().numpy()}\n")
            log_f.write(f"F-1 Score per class : {f1.cpu().numpy()}\n")
            log_f.write(f"Recall Table Off per class : {recall_table.cpu().numpy()}\n")
            log_f.write(f"Precision Table Off per class : {precision_table.cpu().numpy()}\n")
            log_f.write(f"F-1 Score Table Off per class : {f1_table.cpu().numpy()}\n")
            log_f.write(f"Avg Cls Loss : {avg_cls_loss:.4f}\n")
            log_f.write(f"Avg Recon Loss : {avg_recon_loss:.4f}\n")
            log_f.write(f"Avg Table Loss : {avg_loss_table:.4f}\n")
            log_f.write(f"Avg Loss : {avg_test_loss:.4f}\n")

    def plot(self, plot_generator, epoch_num, test_set_name):
        self.model.eval()
        with torch.no_grad():
            pass
        pass