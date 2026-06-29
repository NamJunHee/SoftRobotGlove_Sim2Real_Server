import torch
import torch.nn as nn
from tqdm import tqdm
from collections import Counter
from torch.utils.tensorboard import SummaryWriter
from torch.optim.lr_scheduler import LambdaLR
from torch.nn.utils import clip_grad_norm_
import time
import math

device = torch.device('cuda')

class ClsVideoNetEpoch():
    def __init__(self, args, configs, model):
        self.model = model
        self.cost_func = nn.CrossEntropyLoss()
        self.tot_epoch = args.epochs
        self.configs = configs

        print('Utilizing AdamW optimizer!')
        self.optimizer = torch.optim.AdamW(
            self.param_groups(self.model, self.configs), 
            lr=configs["LearningRate"], betas=(0.9, 0.999), eps=1e-8
            )

        self.scheduler = None
        self.global_step = 0
        self.warmup_epochs = 5
        self.max_epochs = self.tot_epoch
        self.max_grad_norm = 1.0  # gradient clipping

        log_path = configs['log_path']
        self.plot_path = log_path + "/plot"
        self.log_file_path = log_path + "/logs.txt"
        self.summary_writer = SummaryWriter('./runs/{}'.format(args.test_name))
    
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

    def train(self, train_generator, epoch_num, debug=False):
        self.model.train()
        self._build_scheduler_if_needed(len(train_generator))

        total_train = 0
        total_train_loss = 0
        print(f"===================== Training : Epoch {epoch_num+1} ===========================")
        with open(self.log_file_path, "a") as log_f:
            log_f.write(f"===================== Training : Epoch {epoch_num+1} ===========================\n")

        for i, sample in enumerate(tqdm(train_generator)):
            depth = sample['depth_input'].to(device).float()
            label = sample['label'].to(device).long()
            
            pred_cls_logits = self.model(depth)
            loss = self.cost_func(pred_cls_logits, label)

            self.optimizer.zero_grad()
            loss.backward()

            clip_grad_norm_(self.model.parameters(), max_norm=self.max_grad_norm)
            self.optimizer.step()

            self.scheduler.step()
            self.global_step += 1

            total_train_loss += loss.item() * depth.size(0)
            total_train += depth.size(0)
            avg_loss = total_train_loss / total_train

            if (i + 1) % 100 == 0:
                curr_lr = self.optimizer.param_groups[0]['lr']
                print(f"Epoch [{epoch_num+1}/{self.tot_epoch}], "
                      f"Step [{i+1}/{len(train_generator)}], "
                      f"Loss: {avg_loss:.4f}, LR: {curr_lr:.6g}")

                self.summary_writer.add_scalar('Train/Loss', avg_loss,
                                               epoch_num * len(train_generator) + i)
                self.summary_writer.add_scalar('Train/LR', curr_lr,
                                               epoch_num * len(train_generator) + i)
                with open(self.log_file_path, "a") as log_f:
                    log_f.write(f"Epoch [{epoch_num+1}/{self.tot_epoch}], "
                                f"Step [{i+1}/{len(train_generator)}], "
                                f"Loss: {avg_loss:.4f}, LR: {curr_lr:.6g}\n")
                if debug:
                    break

        print(f"===================== Testing : Epoch {epoch_num+1} ===========================")
        with open(self.log_file_path, "a") as log_f:
            log_f.write(f"===================== Testing : Epoch {epoch_num+1} ===========================\n")

    @torch.no_grad()
    def test(self, test_generator, epoch_num, test_set_name, debug=False):
        self.model.eval()
        
        total_test = 0
        total_test_loss = 0.0
        
        confusion = torch.zeros(3, 3, device=device)

        for t_i, sample in enumerate(tqdm(test_generator)):
            depth = sample['depth_input'].to(device).float()
            labels = sample['label'].to(device).long()

            pred_cls_logits = self.model(depth)
            loss = self.cost_func(pred_cls_logits, labels)

            total_test_loss += loss.item() * depth.size(0)
            total_test += depth.size(0)

            preds = pred_cls_logits.argmax(dim=1)
            for t, p in zip(labels.view(-1), preds.view(-1)):
                confusion[t.long(), p.long()] += 1

            if debug and t_i > 50:
                break

        avg_test_loss = total_test_loss / total_test
        recall    = confusion.diag() / confusion.sum(1).clamp_min(1e-9)
        precision = confusion.diag() / confusion.sum(0).clamp_min(1e-9)
        f1        = 2 * (precision * recall) / (precision + recall).clamp_min(1e-9)

        print(f"Test Set : {test_set_name}")
        print(f"Recall per class : {recall.cpu().numpy()}")
        print(f"Precision per class : {precision.cpu().numpy()}")
        print(f"F-1 Score per class : {f1.cpu().numpy()}")
        print(f"Avg Loss : {avg_test_loss:.4f}")

        self.summary_writer.add_scalar(f'Test/{test_set_name}/F1_Score', f1.mean().item(), epoch_num)
        self.summary_writer.add_scalar(f'Test/{test_set_name}/Loss', avg_test_loss, epoch_num)

        with open(self.log_file_path, "a") as log_f:
            log_f.write(f"Test Set : {test_set_name}\n")
            log_f.write(f"Recall per class : {recall.cpu().numpy()}\n")
            log_f.write(f"Precision per class : {precision.cpu().numpy()}\n")
            log_f.write(f"F-1 Score per class : {f1.cpu().numpy()}\n")
            log_f.write(f"Avg Loss : {avg_test_loss:.4f}\n")

    def plot(self, plot_generator, epoch_num, test_set_name):
        self.model.eval()
        with torch.no_grad():
            pass
        pass


class ClsVideoNetSlowDataEpoch():
    """
    VIDEONet을 slow-stride 데이터로 학습하는 Epoch 클래스.

    data_process가 생성하는 depth_slow 텐서
    (Slow_Seq_Len=8 프레임, Slow_Stride=8 간격으로 듬성듬성 샘플링)를
    VIDEONet의 입력으로 사용합니다.
    VIDEONet 구조 자체는 변경 없이 그대로 사용합니다.
    """
    def __init__(self, args, configs, model):
        self.model = model
        # 기존 VIDEONet(ClsVideoNetEpoch)과 동일한 조건으로 비교
        self.cost_func = nn.CrossEntropyLoss()
        self.tot_epoch = args.epochs
        self.configs = configs

        print('Utilizing AdamW optimizer! (VIDEONet_SlowData)')
        self.optimizer = torch.optim.AdamW(
            self.param_groups(self.model, self.configs),
            lr=configs["LearningRate"], betas=(0.9, 0.999), eps=1e-8
        )

        self.scheduler = None
        self.global_step = 0
        self.warmup_epochs = 5
        self.max_epochs = self.tot_epoch
        self.max_grad_norm = 1.0

        log_path = configs['log_path']
        self.plot_path = log_path + "/plot"
        self.log_file_path = log_path + "/logs.txt"
        self.summary_writer = SummaryWriter('./runs/{}'.format(args.test_name))

    @staticmethod
    def param_groups(model, configs):
        decay, no_decay = [], []
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            nl = n.lower()
            is_norm  = any(k in nl for k in ["norm", "bn", "ln", "layernorm"])
            is_bias  = nl.endswith(".bias")
            is_pos   = ("pos_embed" in n) or ("position" in n)
            is_token = nl.endswith('query')
            if is_norm or is_bias or is_pos or is_token:
                no_decay.append(p)
            else:
                decay.append(p)
        return [
            {"params": decay,    "weight_decay": configs["WeightDecay"]},
            {"params": no_decay, "weight_decay": 0.0},
        ]

    def _build_scheduler_if_needed(self, steps_per_epoch):
        if self.scheduler is not None:
            return
        total_steps  = steps_per_epoch * self.max_epochs
        warmup_steps = steps_per_epoch * self.warmup_epochs

        def lr_lambda(step):
            if step < warmup_steps:
                return step / max(1, warmup_steps)
            progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            return 0.5 * (1.0 + math.cos(math.pi * progress))

        self.scheduler = LambdaLR(self.optimizer, lr_lambda=lr_lambda)

    def train(self, train_generator, epoch_num, debug=False):
        self.model.train()
        self._build_scheduler_if_needed(len(train_generator))

        total_train = 0
        total_train_loss = 0
        print(f"===================== Training (SlowData) : Epoch {epoch_num+1} ===========================")
        with open(self.log_file_path, "a") as log_f:
            log_f.write(f"===================== Training (SlowData) : Epoch {epoch_num+1} ===========================\n")

        for i, sample in enumerate(tqdm(train_generator)):
            # depth_slow : [B, T_slow, 1, H, W]  (slow-stride 샘플링 프레임)
            depth_slow = sample['depth_slow'].to(device).float()
            label      = sample['label'].to(device).long()

            pred_cls_logits = self.model(depth_slow)
            loss = self.cost_func(pred_cls_logits, label)

            self.optimizer.zero_grad()
            loss.backward()
            clip_grad_norm_(self.model.parameters(), max_norm=self.max_grad_norm)
            self.optimizer.step()
            self.scheduler.step()
            self.global_step += 1

            total_train_loss += loss.item() * depth_slow.size(0)
            total_train      += depth_slow.size(0)
            avg_loss = total_train_loss / total_train

            if (i + 1) % 100 == 0:
                curr_lr = self.optimizer.param_groups[0]['lr']
                print(f"Epoch [{epoch_num+1}/{self.tot_epoch}], "
                      f"Step [{i+1}/{len(train_generator)}], "
                      f"Loss: {avg_loss:.4f}, LR: {curr_lr:.6g}")
                self.summary_writer.add_scalar('Train/Loss', avg_loss,
                                               epoch_num * len(train_generator) + i)
                self.summary_writer.add_scalar('Train/LR', curr_lr,
                                               epoch_num * len(train_generator) + i)
                with open(self.log_file_path, "a") as log_f:
                    log_f.write(f"Epoch [{epoch_num+1}/{self.tot_epoch}], "
                                f"Step [{i+1}/{len(train_generator)}], "
                                f"Loss: {avg_loss:.4f}, LR: {curr_lr:.6g}\n")
                if debug:
                    break

        print(f"===================== Testing (SlowData) : Epoch {epoch_num+1} ===========================")
        with open(self.log_file_path, "a") as log_f:
            log_f.write(f"===================== Testing (SlowData) : Epoch {epoch_num+1} ===========================\n")

    @torch.no_grad()
    def test(self, test_generator, epoch_num, test_set_name, debug=False):
        self.model.eval()

        total_test = 0
        total_test_loss = 0.0
        confusion = torch.zeros(3, 3, device=device)

        for t_i, sample in enumerate(tqdm(test_generator)):
            depth_slow = sample['depth_slow'].to(device).float()
            labels     = sample['label'].to(device).long()

            pred_cls_logits = self.model(depth_slow)
            loss = self.cost_func(pred_cls_logits, labels)

            total_test_loss += loss.item() * depth_slow.size(0)
            total_test      += depth_slow.size(0)

            preds = pred_cls_logits.argmax(dim=1)
            for t, p in zip(labels.view(-1), preds.view(-1)):
                confusion[t.long(), p.long()] += 1

            if debug and t_i > 50:
                break

        avg_test_loss = total_test_loss / total_test
        recall    = confusion.diag() / confusion.sum(1).clamp_min(1e-9)
        precision = confusion.diag() / confusion.sum(0).clamp_min(1e-9)
        f1        = 2 * (precision * recall) / (precision + recall).clamp_min(1e-9)

        print(f"Test Set : {test_set_name}")
        print(f"Recall per class : {recall.cpu().numpy()}")
        print(f"Precision per class : {precision.cpu().numpy()}")
        print(f"F-1 Score per class : {f1.cpu().numpy()}")
        print(f"Avg Loss : {avg_test_loss:.4f}")

        self.summary_writer.add_scalar(f'Test/{test_set_name}/F1_Score', f1.mean().item(), epoch_num)
        self.summary_writer.add_scalar(f'Test/{test_set_name}/Loss', avg_test_loss, epoch_num)

        with open(self.log_file_path, "a") as log_f:
            log_f.write(f"Test Set : {test_set_name}\n")
            log_f.write(f"Recall per class : {recall.cpu().numpy()}\n")
            log_f.write(f"Precision per class : {precision.cpu().numpy()}\n")
            log_f.write(f"F-1 Score per class : {f1.cpu().numpy()}\n")
            log_f.write(f"Avg Loss : {avg_test_loss:.4f}\n")

    def plot(self, plot_generator, epoch_num, test_set_name):
        self.model.eval()
        with torch.no_grad():
            pass
        pass


class ClsVideoNetTableEpoch():

    def __init__(self, args, configs, model):
        self.model = model
        self.cost_func = nn.CrossEntropyLoss()
        self.tot_epoch = args.epochs
        self.configs = configs

        print('Utilizing AdamW optimizer!')
        self.optimizer = torch.optim.AdamW(
            self.param_groups(self.model, self.configs), 
            lr=configs["LearningRate"], betas=(0.9, 0.999), eps=1e-8
            )

        self.scheduler = None
        self.global_step = 0
        self.warmup_epochs = 5
        self.max_epochs = self.tot_epoch
        self.max_grad_norm = 1.0  # gradient clipping

        log_path = configs['log_path']
        self.plot_path = log_path + "/plot"
        self.log_file_path = log_path + "/logs.txt"
        self.summary_writer = SummaryWriter('./runs/{}'.format(args.test_name))
    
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

    def train(self, train_generator, epoch_num, debug=False):
        self.model.train()
        self._build_scheduler_if_needed(len(train_generator))

        total_train = 0
        total_train_loss = 0

        total_intention_loss = 0
        total_table_loss = 0

        print(f"===================== Training : Epoch {epoch_num+1} ===========================")
        with open(self.log_file_path, "a") as log_f:
            log_f.write(f"===================== Training : Epoch {epoch_num+1} ===========================\n")

        for i, sample in enumerate(tqdm(train_generator)):
            depth = sample['depth_input'].to(device).float()
            label = sample['label'].to(device).long()
            table_label = sample['table_off'].to(device).long()

            pred_cls_logits, pred_table_off_logits = self.model(depth)

            loss_cls = self.cost_func(pred_cls_logits, label)
            loss_table = self.cost_func(pred_table_off_logits, table_label)
            loss = loss_cls + loss_table

            self.optimizer.zero_grad()
            loss.backward()

            clip_grad_norm_(self.model.parameters(), max_norm=self.max_grad_norm)
            self.optimizer.step()

            self.scheduler.step()
            self.global_step += 1

            total_train_loss += loss.item() * depth.size(0)
            total_intention_loss += loss_cls.item() * depth.size(0)
            total_table_loss += loss_table.item() * depth.size(0)

            total_train += depth.size(0)
            
            avg_loss = total_train_loss / total_train
            avg_loss_cls = total_intention_loss / total_train
            avg_loss_table = total_table_loss / total_train

            if (i + 1) % 100 == 0:
                curr_lr = self.optimizer.param_groups[0]['lr']
                print(f"Epoch [{epoch_num+1}/{self.tot_epoch}], "
                      f"Step [{i+1}/{len(train_generator)}], "
                      f"Loss: {avg_loss:.4f}, "
                      f"Loss_Cls: {avg_loss_cls:.4f}, "
                      f"Loss_Table: {avg_loss_table:.4f}, LR: {curr_lr:.6g}")

                self.summary_writer.add_scalar('Train/Loss', avg_loss,
                                               epoch_num * len(train_generator) + i)
                self.summary_writer.add_scalar('Train/LR', curr_lr,
                                               epoch_num * len(train_generator) + i)
                with open(self.log_file_path, "a") as log_f:
                    log_f.write(f"Epoch [{epoch_num+1}/{self.tot_epoch}], "
                                f"Step [{i+1}/{len(train_generator)}], "
                                f"Loss: {avg_loss:.4f}, "
                                f"Loss_Cls: {avg_loss_cls:.4f}, "
                                f"Loss_Table: {avg_loss_table:.4f}, LR: {curr_lr:.6g}\n")
                if debug:
                    break

        print(f"===================== Testing : Epoch {epoch_num+1} ===========================")
        with open(self.log_file_path, "a") as log_f:
            log_f.write(f"===================== Testing : Epoch {epoch_num+1} ===========================\n")

    @torch.no_grad()
    def test(self, test_generator, epoch_num, test_set_name, debug=False):
        self.model.eval()
        
        total_test = 0
        total_test_loss = 0.0
        
        total_intention_loss = 0
        total_table_loss = 0

        confusion = torch.zeros(3, 3, device=device)
        confusion_table = torch.zeros(2, 2, device= device)

        for t_i, sample in enumerate(tqdm(test_generator)):
            depth = sample['depth_input'].to(device).float()
            labels = sample['label'].to(device).long()
            table_label = sample['table_off'].to(device).long()

            pred_cls_logits, pred_table_off_logits = self.model(depth)

            loss_cls = self.cost_func(pred_cls_logits, labels)
            loss_table = self.cost_func(pred_table_off_logits, table_label)
            loss = loss_cls + loss_table

            total_test_loss += loss.item() * depth.size(0)
            total_intention_loss += loss_cls.item() * depth.size(0)
            total_table_loss += loss_table.item() * depth.size(0)

            total_test += depth.size(0)

            preds = pred_cls_logits.argmax(dim=1)
            preds_table = pred_table_off_logits.argmax(dim=1)

            for t, p in zip(labels.view(-1), preds.view(-1)):
                confusion[t.long(), p.long()] += 1

            for t, p in zip(table_label.view(-1), preds_table.view(-1)):
                confusion_table[t.long(), p.long()] += 1
            
            if debug and t_i > 50:
                break

        avg_test_loss = total_test_loss / total_test
        avg_loss_cls = total_intention_loss / total_test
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
        print(f"Avg Loss_Cls : {avg_loss_cls:.4f}")
        print(f"Avg Loss_Table : {avg_loss_table:.4f}")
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
            log_f.write(f"Avg Loss_Cls : {avg_loss_cls:.4f}\n")
            log_f.write(f"Avg Loss_Table : {avg_loss_table:.4f}\n")
            log_f.write(f"Avg Loss : {avg_test_loss:.4f}\n")

    def plot(self, plot_generator, epoch_num, test_set_name):
        self.model.eval()
        with torch.no_grad():
            pass
        pass

# HCL Comment : Following Epoch will calculate Recall, Precision, and F-1 Score
class ClsResNetTransformerEpoch():
    def __init__(self, args, configs, model):
        self.model = model
        # 🚨 [Class Imbalance Resolution]: Give 5x penalty for missing True Intentions (Class 1 and 2)
        weight = torch.tensor([1.0, 5.0, 5.0]).cuda()
        self.cost_func = nn.CrossEntropyLoss(weight=weight)
        self.tot_epoch = args.epochs
        self.configs = configs

        print('Utilizing AdamW optimizer!')
        self.optimizer = torch.optim.AdamW(
            self.param_groups(self.model, self.configs), 
            lr=configs["LearningRate"], betas=(0.9, 0.999), eps=1e-8
            )

        self.scheduler = None
        self.global_step = 0
        self.warmup_epochs = 5
        self.max_epochs = self.tot_epoch
        self.max_grad_norm = 1.0  # gradient clipping

        log_path = configs['log_path']
        self.plot_path = log_path + "/plot"
        self.log_file_path = log_path + "/logs.txt"
        self.summary_writer = SummaryWriter('./runs/{}'.format(args.test_name))
    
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

    def train(self, train_generator, epoch_num, debug=False):
        self.model.train()
        self._build_scheduler_if_needed(len(train_generator))

        total_train = 0
        total_train_loss = 0
        print(f"===================== Training : Epoch {epoch_num+1} ===========================")
        with open(self.log_file_path, "a") as log_f:
            log_f.write(f"===================== Training : Epoch {epoch_num+1} ===========================\n")

        for i, sample in enumerate(tqdm(train_generator)):
            rgb   = sample['rgb_input'].to(device).float()
            depth = sample['depth_input'].to(device).float()
            label = sample['label'].to(device).long()
            
            # if self.configs['ModelName'] == 'UNetTCN_SlowFast_Cls' and 'depth_slow' in sample:
            #     depth_slow = sample['depth_slow'].to(device).float()
            #     pred_cls_logits, slow_logits = self.model(depth, depth_slow=depth_slow)
            #     loss = self.cost_func(pred_cls_logits, label) + 0.3 * self.cost_func(slow_logits, label)
            # elif self.configs['ModelName'] == 'UNetTCN_SlowFast_Cls_new_01':
            #     pred_cls_logits = self.model(depth)
            #     loss = self.cost_func(pred_cls_logits, label)
            # else:
            #     pred_cls_logits = self.model(rgb, depth)
            #     loss = self.cost_func(pred_cls_logits, label)

            if self.configs['ModelName'] in ('UNetTCN_SlowFast_Cls', 'UNetTCN_SlowFast_Cls_V3Fast', 'UNetTCN_SlowFast_Cls_Concat', 'SlowFast_DualDepth', 'SlowFast_DualDepth_A4', 'SlowFast_DualDepth_A1', 'SlowFast_DualDepth_Concat', 'SlowFast_DualDepth_TrueOriginal', 'SlowFast_ResNet50_TrueOriginal', 'SlowFast_DualDepth_TrueOriginal_A1', 'SlowFast_DualDepth_TrueOriginal_A4', 'SlowFast_DualDepth_TrueOriginal_A8', 'SlowFast_DualDepth_TrueOriginal_A16', 'SlowFast_DualDepth_TrueOriginal_U4', 'SlowFast_DualDepth_TrueOriginal_U16', 'SlowFast_SlowBranchOnly_TrueOriginal', 'SlowFast_FastBranchOnly_TrueOriginal') and 'depth_slow' in sample:
                depth_slow = sample['depth_slow'].to(device).float()
                pred_cls_logits = self.model(depth, depth_slow=depth_slow)
            elif self.configs['ModelName'] == 'UNetTCN_Last_Depth_Cls_Only':
                # Depth-only model: does not accept rgb input
                pred_cls_logits = self.model(depth)
            else:
                pred_cls_logits = self.model(rgb, depth)
            loss = self.cost_func(pred_cls_logits, label)

            self.optimizer.zero_grad()
            loss.backward()

            clip_grad_norm_(self.model.parameters(), max_norm=self.max_grad_norm)
            self.optimizer.step()

            self.scheduler.step()
            self.global_step += 1

            total_train_loss += loss.item() * rgb.size(0)
            total_train += rgb.size(0)
            avg_loss = total_train_loss / total_train

            if (i + 1) % 100 == 0:
                curr_lr = self.optimizer.param_groups[0]['lr']
                print(f"Epoch [{epoch_num+1}/{self.tot_epoch}], "
                      f"Step [{i+1}/{len(train_generator)}], "
                      f"Loss: {avg_loss:.4f}, LR: {curr_lr:.6g}")

                self.summary_writer.add_scalar('Train/Loss', avg_loss,
                                               epoch_num * len(train_generator) + i)
                self.summary_writer.add_scalar('Train/LR', curr_lr,
                                               epoch_num * len(train_generator) + i)
                with open(self.log_file_path, "a") as log_f:
                    log_f.write(f"Epoch [{epoch_num+1}/{self.tot_epoch}], "
                                f"Step [{i+1}/{len(train_generator)}], "
                                f"Loss: {avg_loss:.4f}, LR: {curr_lr:.6g}\n")
                if debug:
                    break

        print(f"===================== Testing : Epoch {epoch_num+1} ===========================")
        with open(self.log_file_path, "a") as log_f:
            log_f.write(f"===================== Testing : Epoch {epoch_num+1} ===========================\n")

    @torch.no_grad()
    def test(self, test_generator, epoch_num, test_set_name, debug=False):
        self.model.eval()
        
        total_test = 0
        total_test_loss = 0.0
        
        confusion = torch.zeros(3, 3, device=device)

        for t_i, sample in enumerate(tqdm(test_generator)):
            rgb   = sample['rgb_input'].to(device).float()
            depth = sample['depth_input'].to(device).float()
            labels = sample['label'].to(device).long()

            # if self.configs['ModelName'] == 'UNetTCN_SlowFast_Cls' and 'depth_slow' in sample:
            #     depth_slow = sample['depth_slow'].to(device).float()
            #     pred_cls_logits = self.model(depth, depth_slow=depth_slow)
            # # elif self.configs['ModelName'] == 'UNetTCN_SlowFast_Cls_new_01' and 'depth_slow' in sample:
            # #     depth_slow = sample['depth_slow'].to(device).float()
            # #     pred_cls_logits, _ = self.model(depth, depth_slow=depth_slow)
            # else:
            #     pred_cls_logits = self.model(rgb, depth)
            # loss = self.cost_func(pred_cls_logits, labels)

            if self.configs['ModelName'] in ('UNetTCN_SlowFast_Cls', 'UNetTCN_SlowFast_Cls_V3Fast', 'UNetTCN_SlowFast_Cls_Concat', 'SlowFast_DualDepth', 'SlowFast_DualDepth_A4', 'SlowFast_DualDepth_A1', 'SlowFast_DualDepth_Concat', 'SlowFast_DualDepth_TrueOriginal', 'SlowFast_ResNet50_TrueOriginal', 'SlowFast_DualDepth_TrueOriginal_A1', 'SlowFast_DualDepth_TrueOriginal_A4', 'SlowFast_DualDepth_TrueOriginal_A8', 'SlowFast_DualDepth_TrueOriginal_A16', 'SlowFast_DualDepth_TrueOriginal_U4', 'SlowFast_DualDepth_TrueOriginal_U16', 'SlowFast_SlowBranchOnly_TrueOriginal', 'SlowFast_FastBranchOnly_TrueOriginal') and 'depth_slow' in sample:
                depth_slow = sample['depth_slow'].to(device).float()
                pred_cls_logits = self.model(depth, depth_slow=depth_slow)
            elif self.configs['ModelName'] == 'UNetTCN_Last_Depth_Cls_Only':
                # Depth-only model: does not accept rgb input
                pred_cls_logits = self.model(depth)
            else:
                pred_cls_logits = self.model(rgb, depth)
            loss = self.cost_func(pred_cls_logits, labels)

            total_test_loss += loss.item() * rgb.size(0)
            total_test += rgb.size(0)

            preds = pred_cls_logits.argmax(dim=1)
            for t, p in zip(labels.view(-1), preds.view(-1)):
                confusion[t.long(), p.long()] += 1

            if debug and t_i > 50:
                break

        avg_test_loss = total_test_loss / total_test
        recall    = confusion.diag() / confusion.sum(1).clamp_min(1e-9)
        precision = confusion.diag() / confusion.sum(0).clamp_min(1e-9)
        f1        = 2 * (precision * recall) / (precision + recall).clamp_min(1e-9)

        print(f"Test Set : {test_set_name}")
        print(f"Recall per class : {recall.cpu().numpy()}")
        print(f"Precision per class : {precision.cpu().numpy()}")
        print(f"F-1 Score per class : {f1.cpu().numpy()}")
        print(f"Avg Loss : {avg_test_loss:.4f}")

        self.summary_writer.add_scalar(f'Test/{test_set_name}/F1_Score', f1.mean().item(), epoch_num)
        self.summary_writer.add_scalar(f'Test/{test_set_name}/Loss', avg_test_loss, epoch_num)

        with open(self.log_file_path, "a") as log_f:
            log_f.write(f"Test Set : {test_set_name}\n")
            log_f.write(f"Recall per class : {recall.cpu().numpy()}\n")
            log_f.write(f"Precision per class : {precision.cpu().numpy()}\n")
            log_f.write(f"F-1 Score per class : {f1.cpu().numpy()}\n")
            log_f.write(f"Avg Loss : {avg_test_loss:.4f}\n")

    def plot(self, plot_generator, epoch_num, test_set_name):
        self.model.eval()
        with torch.no_grad():
            pass
        pass