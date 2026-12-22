import argparse
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict

import loguru
import numpy as np
import torch
import torch.nn as nn
# import F
import torch.nn.functional as F
import yaml
# set cuda visible devices
# os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
from echo_logger import print_debug, print_info, dumps_json
from torch import Tensor
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

import pickle
import csv
import json
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             matthews_corrcoef, precision_score, recall_score,
                             roc_auc_score)
from _config import *
from data_process.compound_tools import CompoundKit
from data_process.data_collator import collator_finetune_pkl
from data_process.function_group_constant import nfg
# v3 split-logic: scaffold splitter + FinetuneDataset no longer used (we load my own
# test pkl). datasets.dataloader also imports the missing utils.viz module.
# from data_process.split import create_splitter
# from datasets.dataloader import FinetuneDataset as FinetuneDataset_pkl
from models.scage import Scage
from utils.global_var_util import *
from utils.loss_util import bce_loss, get_balanced_atom_fg_loss, use_balanced_atom_fg_loss
from utils.metric_util import compute_reg_metric, compute_cls_metric_tensor
from utils.public_util import set_seed, EarlyStopping
from utils.scheduler_util import *
from utils.userconfig_util import config_current_user, config_dataset_form, get_dataset_form, drop_last_flag


np.set_printoptions(threshold=10)
torch.set_printoptions(threshold=10)

torch.set_printoptions(sci_mode=False, precision=2, linewidth=400, threshold=1000000000)




# noinspection SpellCheckingInspection
class Trainer(object):
    def __init__(self, config, file_path):
        self.imbalance_ratio = None
        self.config = config

        self.test_loader = self.get_data_loaders()
        self.net = self._get_net()
        # print_info("Compiling model...")
        # self.net = torch.compile(self.net)
        # print_info("Model compiled!")
        self.criterion = self._get_loss_fn().cuda()
        self.optim = self._get_optim()
        self.lr_scheduler = self._get_lr_scheduler()
        loguru.logger.info(f"Optimizer: {self.optim}")
        if config['checkpoint'] and GlobalVar.use_ckpt:
            self.load_ckpt(self.config['checkpoint'])
        else:
            loguru.logger.warning("No checkpoint loaded!")
            self.start_epoch = 1
            self.optim_steps = 0
            self.best_metric = -np.inf if config['task'] == 'classification' else np.inf
            if not os.path.exists('../train_result'):
                os.makedirs('../train_result')
            self.writer = SummaryWriter('../train_result/{}/{}_{}_{}_{}_{}_{}'.format(
                'finetune_result', self.config['task_name'], self.config['seed'], self.config['split_type'],
                self.config['optim']['init_lr'],
                self.config['batch_size'], datetime.now().strftime('%b%d_%H:%M:%S')
            ))
        # self.txtfile = os.path.join(self.writer.log_dir, 'record.txt')
        # copyfile(file_path, self.writer.log_dir)

        self.batch_considered = 200

        self.loss_init = torch.zeros(3, self.batch_considered, device='cuda')
        self.loss_last = torch.zeros(3, self.batch_considered // 10, device='cuda')
        self.loss_last2 = torch.zeros(3, self.batch_considered // 10, device='cuda')
        self.cur_loss_step = torch.zeros(1, dtype=torch.long, device='cuda')
        # self.register_buffer('loss_init', loss_init)
        # self.register_buffer('loss_last', loss_last)
        # self.register_buffer('loss_last2', loss_last2)
        # self.register_buffer('cur_loss_step', cur_loss_step)

    def calc_mt_loss(self, loss_list):
        loss_list = torch.stack(loss_list)

        if self.cur_loss_step == 0:
            self.loss_init[:, 0] = loss_list.detach()
            self.loss_last2[:, 0] = loss_list.detach()
            self.cur_loss_step += 1
            loss_t = (loss_list / self.loss_init[:, 0]).mean()

        elif self.cur_loss_step == 1:

            self.loss_last[:, 0] = loss_list.detach()
            self.loss_init[:, 1] = loss_list.detach()
            self.cur_loss_step += 1
            loss_t = (loss_list / self.loss_init[:, :2].mean(dim=-1)).mean()

        else:
            cur_loss_init = self.loss_init[:, :self.cur_loss_step].mean(dim=-1)
            cur_loss_last = self.loss_last[:, :self.cur_loss_step - 1].mean(dim=-1)
            cur_loss_last2 = self.loss_last2[:, :self.cur_loss_step - 1].mean(dim=-1)
            w = F.softmax(cur_loss_last / cur_loss_last2, dim=-1).detach()
            loss_t = (loss_list / cur_loss_init * w).sum()

            cur_init_idx = self.cur_loss_step.item() % self.batch_considered
            self.loss_init[:, cur_init_idx] = loss_list.detach()

            cur_loss_last2_step = (self.cur_loss_step.item() - 1) % (self.batch_considered // 10)
            self.loss_last2[:, cur_loss_last2_step] = self.loss_last[:, cur_loss_last2_step - 1]
            self.loss_last[:, cur_loss_last2_step] = loss_list.detach()
            self.cur_loss_step += 1
        return loss_t

    def get_data_loaders(self):
        # v3 split-logic: load MY OWN test split file directly (no scaffold split).
        # dataset = FinetuneDataset_pkl(root=self.config['root'], task_name=self.config['task_name'])
        # splitter = create_splitter(self.config['split_type'], self.config['seed'])
        # train_dataset, val_dataset, test_dataset = splitter.split(dataset, self.config['task_name'])
        root, task = self.config['root'], self.config['task_name']
        test_dataset = pickle.load(open(os.path.join(root, f"{task}_test.pkl"), 'rb'))

        # self.imbalance_ratio = ((dataset.data.label == -1).sum()) / ((dataset.data.label == 1).sum())
        num_workers = self.config['dataloader_num_workers']
        bsz = self.config['batch_size']

        test_loader = DataLoader(test_dataset,
                                 batch_size=bsz,
                                 shuffle=False,
                                 num_workers=num_workers,
                                 pin_memory=True,
                                 collate_fn=collator_finetune_pkl,
                                 drop_last=False)  # v3: score every test molecule

        return test_loader

    def _get_net(self):
        model = Scage(mode=config['mode'], atom_names=CompoundKit.atom_vocab_dict.keys(),
                      atom_embed_dim=config['model']['atom_embed_dim'],
                      num_kernel=config['model']['num_kernel'], layer_num=config['model']['layer_num'],
                      num_heads=config['model']['num_heads'],
                      atom_FG_class=nfg() + 1,
                      hidden_size=config['model']['hidden_size'], num_tasks=config['num_tasks']).cuda()
        model_name = 'model.pth'
        if self.config['pretrain_model_path'] != 'None':
            model_path = os.path.join(self.config['pretrain_model_path'], model_name)
            state_dict = torch.load(model_path, map_location='cuda')
            model.model.load_model_state_dict(state_dict['model'])
            print("Loading pretrain model from", os.path.join(self.config['pretrain_model_path'], model_name))
        if GlobalVar.parallel_train:
            model = nn.DataParallel(model)
        return model

    def _get_loss_fn(self):
        loss_type = self.config['loss_type']
        if loss_type == 'bce':
            return bce_loss()
        elif loss_type == 'wb_bce':
            ratio = self.imbalance_ratio
            return bce_loss(weights=[1.0, ratio])
        elif loss_type == 'mse':
            return nn.MSELoss()
        elif loss_type == 'l1':
            return nn.L1Loss()
        else:
            raise ValueError('not supported loss function!')

    def _get_optim(self):
        optim_type = self.config['optim']['type']
        lr = self.config['optim']['init_lr']
        weight_decay = self.config['optim']['weight_decay']
        freezing_layers_regex = []
        freezing_layers = []
        if GlobalVar.freeze_layers > 0 and GlobalVar.use_ckpt:
            for i in range(GlobalVar.freeze_layers):
                freezing_layers_regex.append(f'EncoderAtomList.{i}')
                freezing_layers_regex.append(f'EncoderBondList.{i}')
        for name, param in self.net.named_parameters():
            if GlobalVar.freeze_layers > 0:
                for part_ in freezing_layers_regex:
                    if part_ in name:
                        param.requires_grad = False
                        freezing_layers.append(name)
                        break

        base_params = list(
            map(lambda x: x[1], list(filter(lambda kv: kv[0] not in freezing_layers, self.net.named_parameters()))))
        base_params_names = list(
            map(lambda x: x[0], list(filter(lambda kv: kv[0] not in freezing_layers, self.net.named_parameters()))))

        model_params = [{'params': base_params}]
        for p_name in freezing_layers:
            assert p_name in [p[0] for p in self.net.named_parameters()]
            assert p_name not in base_params_names
        if optim_type == 'adam':
            return torch.optim.Adam(model_params, lr=lr, weight_decay=weight_decay)
        elif optim_type == 'rms':
            return torch.optim.RMSprop(model_params, lr=lr, weight_decay=weight_decay)
        elif optim_type == 'sgd':
            momentum = self.config['optim']['momentum'] if 'momentum' in self.config['optim'] else 0
            return torch.optim.SGD(model_params, lr=lr, weight_decay=weight_decay, momentum=momentum)
        else:
            raise ValueError('not supported optimizer!')

    def _get_lr_scheduler(self):
        scheduler_type = self.config['lr_scheduler']['type']
        init_lr = self.config['lr_scheduler']['start_lr']
        warm_up_epoch = self.config['lr_scheduler']['warm_up_epoch']

        if scheduler_type == 'linear':
            return LinearSche(self.config['epochs'], warm_up_end_lr=self.config['optim']['init_lr'], init_lr=init_lr,
                              warm_up_epoch=warm_up_epoch)
        elif scheduler_type == 'square':
            return SquareSche(self.config['epochs'], warm_up_end_lr=self.config['optim']['init_lr'], init_lr=init_lr,
                              warm_up_epoch=warm_up_epoch)
        elif scheduler_type == 'cos':
            return CosSche(self.config['epochs'], warm_up_end_lr=self.config['optim']['init_lr'], init_lr=init_lr,
                           warm_up_epoch=warm_up_epoch)
        elif scheduler_type == 'None':
            return None
        else:
            raise ValueError('not supported learning rate scheduler!')

    def _step(self, model, batch: Dict[str, Tensor]):
        dataset_form: str = get_dataset_form()
        max_fn_group_edge_type_additional_importance_score = GlobalVar.max_fn_group_edge_type_additional_importance_score
        fg_edge_type_num = GlobalVar.fg_edge_type_num
        function_group_type_nmber = GlobalVar.fg_number
        pred_dict: Dict = model(batch)
        pred = pred_dict['graph_feature']
        finger = pred_dict['finger_feature']
        atom_fg = pred_dict['atom_fg']
        function_group_index = batch['function_group_index']

        loss_atom_fg = get_balanced_atom_fg_loss(atom_fg, function_group_index,
                                                         loss_f_atom_fg=F.binary_cross_entropy_with_logits)

        loss_finger = F.binary_cross_entropy_with_logits(finger, batch['morgan2048_fp'].float())
        # pred size: [batch_size, 1]
        if self.config['task'] == 'classification':
            label: Tensor = batch['label']
            # print(label.shape)
            # label = label[:, 0::2]
            # print(label.shape)
            if dataset_form == 'pyg':
                is_valid: Tensor = label ** 2 > 0
                label = ((label + 1.0) / 2).view(pred.shape)
            elif dataset_form == 'pkl':
                is_valid: Tensor = (label >= 0)
                label = (label + 0.0).view(pred.shape)
            else:
                raise ValueError('not supported dataset form!')

            loss = self.criterion(pred, label)
            # print('pred=', pred.shape)
            loss = torch.where(is_valid, loss, torch.zeros(loss.shape, device='cuda').to(loss.dtype))
            loss = torch.sum(loss) / torch.sum(is_valid)
        else:
            loss = self.criterion(pred, batch['label'].float())

        return self.calc_mt_loss([loss, loss_finger, loss_atom_fg]), pred


    def _valid_step(self, valid_loader):
        self.net.eval()
        y_pred = Tensor().to('cuda')
        y_true = Tensor().to('cuda')
        valid_loss = 0
        num_data = 0
        for batch in valid_loader:
            batch = {key: value.to('cuda') for key, value in batch.items()
                     if value is not None and not isinstance(value, list)}
            batch['edge_weight'] = None
            with torch.no_grad():
                loss, pred = self._step(self.net, batch)
            valid_loss += loss.item()
            num_data += 1
            # y_pred.extend(pred)
            # y_true.extend(batch['label'])
            # we cannot extend tensor
            y_pred = torch.cat([y_pred, pred])
            y_true = torch.cat([y_true, batch['label']])

        valid_loss /= num_data

        if self.config['task'] == 'regression':
            if self.config['task_name'] in ['qm7', 'qm8', 'qm9']:
                mae, _ = compute_reg_metric(y_true, y_pred)
                return valid_loss, mae
            else:
                _, rmse = compute_reg_metric(y_true, y_pred)
                return valid_loss, rmse
        elif self.config['task'] == 'classification':
            roc_auc = compute_cls_metric_tensor(y_true, y_pred)
            return valid_loss, roc_auc

    def save_ckpt(self, epoch):
        checkpoint = {
            "net": self.net.state_dict(),
            'optimizer': self.optim.state_dict(),
            "epoch": epoch,
            'best_metric': self.best_metric,
            'optim_steps': self.optim_steps
        }
        path = os.path.join(self.writer.log_dir, 'checkpoint')
        os.makedirs(path, exist_ok=True)
        torch.save(checkpoint, os.path.join(self.writer.log_dir, 'checkpoint', 'model_{}.pth'.format(epoch)))

    def load_ckpt(self, load_pth):
        if GlobalVar.use_ckpt:
            print(f'load model from {load_pth}')
            full_ckpt = torch.load(load_pth, map_location='cuda')  # v3
            checkpoint = full_ckpt['model']
            # v3: restore the SAME dist_bar used at finetune time (saved beside 'model')
            if 'dist_bar' in full_ckpt:
                GlobalVar.dist_bar = full_ckpt['dist_bar'].cpu().numpy()
            new_model_dict = self.net.state_dict()
            new_model_keys = set(list(new_model_dict.keys()))

            pretrained_dict = {'.'.join(k.split('.')): v for k, v in checkpoint.items()}
            pretrained_keys = set(list('.'.join(k.split('.')) for k in checkpoint.keys()))
            is_dp = model_is_dp(pretrained_keys)
            if is_dp:
                # rmv 'module.' prefix
                pretrained_dict = {k[7:]: v for k, v in pretrained_dict.items()}
                pretrained_keys = set(list(k[7:] for k in pretrained_keys))
                # only update the same keys
            pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in new_model_keys}
            diff_, same_ = new_model_keys - pretrained_keys, new_model_keys & pretrained_keys
            not_used_keys = pretrained_keys - new_model_keys
            new_model_dict.update(pretrained_dict)
            self.net.load_state_dict(new_model_dict)
            if 'dist_bar' in checkpoint:
                GlobalVar.dist_bar = checkpoint['dist_bar'].cpu().numpy()

        self.start_epoch = 1
        self.optim_steps = 0
        self.best_metric = -np.inf if config['task'] == 'classification' else np.inf
        # self.writer = SummaryWriter('{}/{}_{}_{}_{}_{}_{}'.format(
        #     'finetune_result', self.config['task_name'], self.config['seed'], self.config['split_type'],
        #     self.config['optim']['init_lr'],
        #     self.config['batch_size'], datetime.now().strftime('%b%d_%H:%M')))

    def train(self):
        # print(self.config)
        # print(self.config['DownstreamModel']['dropout'])
        # write_record(self.txtfile, self.config)
        self.net = self.net.to('cuda')
        # 设置模型并行
        # if self.config['DP']:
        #     self.net = torch.nn.DataParallel(self.net)
        # 设置早停
        mode = 'lower' if self.config['task'] == 'regression' else 'higher'
        task_name = config['task_name']

        # ---- original AUROC-only report (kept) ----
        # test_metric_list = []
        # test_loss, test_metric = self._valid_step(self.test_loader)
        # test_metric_list.append(test_metric)
        # if config['task'] == 'classification':
        #     print(f'{task_name} test_auc:{test_metric}')
        # else:
        #     print(f'{task_name} test_rmse:{test_metric}')

        # v3 METRIC REPORT: SCAGE only computes AUROC; F1/MCC need discrete predictions,
        # so we sigmoid the logits and threshold. Collection loop mirrors SCAGE's _valid_step.
        self.net.eval()
        y_logit, y_true = Tensor().to('cuda'), Tensor().to('cuda')
        for batch in self.test_loader:
            batch = {key: value.to('cuda') for key, value in batch.items()
                     if value is not None and not isinstance(value, list)}
            batch['edge_weight'] = None
            with torch.no_grad():
                _, pred = self._step(self.net, batch)
            y_logit = torch.cat([y_logit, pred])
            y_true = torch.cat([y_true, batch['label']])
        logits = y_logit.detach().cpu().numpy().reshape(-1)
        labels = y_true.detach().cpu().numpy().reshape(-1)
        probs = 1.0 / (1.0 + np.exp(-logits))          # sigmoid
        valid = labels >= 0                             # drop masked entries
        probs, labels = probs[valid], labels[valid].astype(int)
        preds = (probs >= self.config['threshold']).astype(int)
        metrics = {
            'task': task_name,
            'seed': int(self.config['seed']),
            'AUROC': float(roc_auc_score(labels, probs)),
            'AUPRC': float(average_precision_score(labels, probs)),
            'MCC': float(matthews_corrcoef(labels, preds)),
            'F1': float(f1_score(labels, preds, zero_division=0)),
            'Accuracy': float(accuracy_score(labels, preds)),
            'Precision': float(precision_score(labels, preds, zero_division=0)),
            'Recall': float(recall_score(labels, preds, zero_division=0)),
            'Specificity': float(recall_score(labels, preds, pos_label=0, zero_division=0)),
            'n_test': int(len(labels)),
            'n_pos': int(labels.sum()),
        }
        results_dir = self.config['results_dir']
        os.makedirs(results_dir, exist_ok=True)
        with open(os.path.join(results_dir, f'{task_name}_seed{self.config["seed"]}_test_preds.csv'), 'w', newline='') as f:
            wp = csv.writer(f); wp.writerow(['smiles_standarized', 'label', 'pred', 'prob', 'logit'])
            sm_all = [d['smiles'] for d in pickle.load(open(os.path.join(self.config['root'], f'{task_name}_test.pkl'), 'rb'))]
            wp.writerows(zip([s for s, m in zip(sm_all, valid, strict=True) if m], labels, preds, probs, logits[valid], strict=True))
        with open(os.path.join(results_dir, f'{task_name}_seed{self.config["seed"]}.json'), 'w') as f:
            json.dump(metrics, f, indent=2)
        cols = ['task', 'seed', 'AUROC', 'AUPRC', 'MCC', 'F1', 'Accuracy',
                'Precision', 'Recall', 'Specificity', 'n_test', 'n_pos']
        csv_path = os.path.join(results_dir, 'deeppk_v3_results.csv')
        write_header = not os.path.exists(csv_path)
        with open(csv_path, 'a', newline='') as f:
            w = csv.DictWriter(f, fieldnames=cols)
            if write_header:
                w.writeheader()
            w.writerow({k: metrics[k] for k in cols})
        print(f'\n=== {task_name} seed{self.config["seed"]} (SCAGE v3 baseline, TEST) ===')
        for k in cols[1:]:
            print(f'  {k:12s}: {metrics[k]}')
        print(f'  appended -> {csv_path}')


def parse_args():

    parser = argparse.ArgumentParser(description='Evaluation of SCAGE')

    parser.add_argument('--task', type=str, default='herg', help='DeepPK task name (default: herg)')
    parser.add_argument('--seed', default=8, type=int,
                        help='seed of the finetune run to score (default: 8)')
    parser.add_argument('--dataroot', type=str, default="./data/deeppk_v3/pkl",
                        help='dir with <task>_test.pkl (my own split)')
    parser.add_argument('--splitroot', type=str, default="./data/deeppk_v3/pkl", help='(unused in v3)')
    parser.add_argument('--model_save_path', type=str, default="./weights/deeppk_v3",
                        help='dir where finetune_mpp_v3 saved <task>.pth')
    parser.add_argument('--results_dir', type=str, default="./results", help='where metrics are written')
    parser.add_argument('--threshold', type=float, default=0.5, help='prob threshold for MCC/F1/etc.')
    parser.add_argument('--batch_size', default=32, type=int, help='batch size (default: 32)')
    parser.add_argument('--dataloader_num_workers', default=4, type=int,
                        help='number of processes loading the dataset (default: 4)')
    parser.add_argument('--gpus', type=str, default='0', help='gpu ids')

    args = parser.parse_args()
    return args



def main(config):
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus

    # v3: evaluate the model WE finetuned (not SCAGE's released ./weights/mpp weights)
    args.checkpoint = os.path.join(args.model_save_path, f'{args.task}_seed{args.seed}.pth')
    GlobalVar.use_ckpt = True

    user = 'mpp'
    config['userconfig'][user]['dataset_dir'] = args.dataroot
    config['userconfig'][user]['split_dir'] = args.splitroot
    config = config_current_user(user, config)
    config = config_dataset_form('pkl', config)
    config['task_name'] = args.task
    config['seed'] = args.seed  # v3: names the ckpt/json and is recorded in the results CSV
    config['batch_size'] = args.batch_size

    config['dataloader_num_workers'] = args.dataloader_num_workers
    # config = get_downstream_task_names(config)  # v3: DeepPK tasks aren't in _config.task_configs
    # v3: all my endpoints are single-task BINARY TOXICITY classification
    config['target'] = ['label']
    config['task'] = 'classification'
    config['loss_type'] = 'bce'
    config['num_tasks'] = 1
    config['results_dir'] = args.results_dir
    config['threshold'] = args.threshold

    GlobalVar.dist_bar = [0,0]  # overwritten by load_ckpt from the checkpoint's dist_bar
    config['checkpoint'] = args.checkpoint
    GlobalVar.freeze_layers = 0
    config['fg_num_'] = nfg() + 1
    config['freeze_layers'] = GlobalVar.freeze_layers
    GlobalVar.parallel_train = False

    print_debug(dumps_json(config))

    trainer = Trainer(config, path)
    trainer.train()



if __name__ == '__main__':
    path = Path(pdir) / "config" / "config_finetune.yaml"
    config = yaml.load(open(path, "r"), Loader=yaml.FullLoader)
    main(config)
