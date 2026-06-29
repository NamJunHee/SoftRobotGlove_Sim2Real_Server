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

class ClsVideoNetEpoch_SGD():
    def __init__(self, args, configs, model):
        self.model = model
        self.cost_func = nn.CrossEntropyLoss()
        self.tot_epoch = args.epochs

        print('Utilizing SGD optimizer!')
        self.optimizer = torch.optim.SGD(model.parameters(), 
                                         lr = configs["LearningRate"], 
                                         momentum = configs["Momentum"], 
                                         weight_decay = configs["WeightDecay"])

        log_path = configs['log_path']
        self.plot_path = log_path + "/plot"
        self.log_file_path = log_path + "/logs.txt"
        self.summary_writer = SummaryWriter('./runs/{}'.format(args.test_name))
    

    def train(self, train_generator, epoch_num, debug=False):
        self.model.train()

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

            self.optimizer.step()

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

class ClsVideoNetTableEpoch_SGD():
    def __init__(self, args, configs, model):
        self.model = model
        self.cost_func = nn.CrossEntropyLoss()
        self.tot_epoch = args.epochs
        self.configs = configs

        print('Utilizing SGD optimizer!')
        self.optimizer = torch.optim.SGD(model.parameters(), 
                                         lr = configs["LearningRate"], 
                                         momentum = configs["Momentum"], 
                                         weight_decay = configs["WeightDecay"])
        
        log_path = configs['log_path']
        self.plot_path = log_path + "/plot"
        self.log_file_path = log_path + "/logs.txt"
        self.summary_writer = SummaryWriter('./runs/{}'.format(args.test_name))
    
    def train(self, train_generator, epoch_num, debug=False):
        self.model.train()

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

            self.optimizer.step()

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
class ClsResNetTransformerEpoch_SGD():
    def __init__(self, args, configs, model):
        self.model = model
        self.cost_func = nn.CrossEntropyLoss()
        self.tot_epoch = args.epochs

        print('Utilizing SGD optimizer!')
        self.optimizer = torch.optim.SGD(model.parameters(), 
                                         lr = configs["LearningRate"], 
                                         momentum = configs["Momentum"], 
                                         weight_decay = configs["WeightDecay"])
        
        log_path = configs['log_path']
        self.plot_path = log_path + "/plot"
        self.log_file_path = log_path + "/logs.txt"
        self.summary_writer = SummaryWriter('./runs/{}'.format(args.test_name))
    

    def train(self, train_generator, epoch_num, debug=False):
        self.model.train()

        total_train = 0
        total_train_loss = 0
        print(f"===================== Training : Epoch {epoch_num+1} ===========================")
        with open(self.log_file_path, "a") as log_f:
            log_f.write(f"===================== Training : Epoch {epoch_num+1} ===========================\n")

        for i, sample in enumerate(tqdm(train_generator)):
            rgb   = sample['rgb_input'].to(device).float()
            depth = sample['depth_input'].to(device).float()
            label = sample['label'].to(device).long()
            
            pred_cls_logits = self.model(rgb, depth)
            loss = self.cost_func(pred_cls_logits, label)

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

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