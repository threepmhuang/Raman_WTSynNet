import argparse
import logging
import os
import time
from collections import OrderedDict
from contextlib import suppress
from datetime import datetime
import shutil
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score, classification_report
import torch
import torch.nn as nn
import yaml
from timm.models import safe_model_name
from torch.nn.parallel import DistributedDataParallel as NativeDDP
from torch.utils.data import DataLoader, Subset
from timm import utils
from timm.loss import LabelSmoothingCrossEntropy, SoftTargetCrossEntropy
from timm.optim import create_optimizer_v2, optimizer_kwargs
from timm.scheduler import create_scheduler
from timm.data import Mixup
from utils import NativeScalerAccum as NativeScaler
from model import WTSynNet
from lib.BloodSpectra import BloodSpectra
import matplotlib.pyplot as plt
from ptflops import get_model_complexity_info
from torchinfo import summary
from sklearn.model_selection import KFold
import xlwt
import scipy.stats as stats
import xlrd

try:
    from apex import amp
    from apex.parallel import DistributedDataParallel as ApexDDP
    from apex.parallel import convert_syncbn_model
    has_apex = True
except ImportError:
    has_apex = False

has_native_amp = False
try:
    if getattr(torch, 'amp') is not None:
        has_native_amp = True
except AttributeError:
    pass

torch.backends.cudnn.benchmark = True
_logger = logging.getLogger('train')


DATASET_PATH = '/data/Raw_split_animal_data/30Reflective_animalBlood'
JSON_FILE_NAME = '/class_Reflection.json'
config_parser = argparse.ArgumentParser(description='Training Config', add_help=False)
config_parser.add_argument('-c', '--config', default='', type=str, metavar='FILE',
                           help='YAML config file specifying default arguments')

parser = argparse.ArgumentParser(description='PyTorch Raman Spectral Classification Training')
parser.add_argument('--model', default='WTSynNet_d12_w64', type=str, metavar='MODEL',
                    help='Name of model to train (default: "WTSynNet_d12_w64")')
parser.add_argument('--pretrained', action='store_true', default=False,
                    help='Start with pretrained version of specified network (if avail)')
parser.add_argument('--num_classes', type=int, default=40, help='Number of classes (40/42)')
parser.add_argument('--spectra-size', type=int, default=1400, metavar='N',
                    help='Spectra input size (default: 960)')
parser.add_argument('-b', '--batch-size', type=int, default=128, metavar='N',
                    help='Input batch size for training (default: 128)')
parser.add_argument('-vb', '--validation-batch-size', type=int, default=None, metavar='N',
                    help='Validation batch size override (default: None)')
parser.add_argument('--folds', type=int, default=10, help='Number of folds for cross-validation')
parser.add_argument('--opt', default='adamw', type=str, metavar='OPTIMIZER',
                    help='Optimizer (default: "adamw")')
parser.add_argument('--momentum', type=float, default=0.9, metavar='M',
                    help='Optimizer momentum (default: 0.9)')
parser.add_argument('--cooldown-epochs', type=int, default=0, metavar='N',
                    help='Epochs to cooldown LR at min_lr (default: 0)')
parser.add_argument('--weight-decay', type=float, default=0.02, help='Weight decay (Ref:0.02 Trans:0.01)')
parser.add_argument('--lr', type=float, default=0.01, metavar='LR', help='Learning rate (default: 0.01)')
parser.add_argument('--sched', default='cosine', type=str, metavar='SCHEDULER',
                    help='LR scheduler (default: "cosine")')
parser.add_argument('--epochs', type=int, default=80, metavar='N',
                    help='Number of epochs to train (default: 80)')
parser.add_argument('--warmup-epochs', type=int, default=15, metavar='N',
                    help='Epochs to warmup LR (Ref: 15 Trans:5)')
parser.add_argument('--min-lr', type=float, default=1e-6, metavar='LR',
                    help='Lower lr bound for cyclic schedulers (Ref: 1e-6 Trans:1e-5)')
parser.add_argument('--warmup-lr', type=float, default=1e-6, metavar='LR',
                    help='Warmup learning rate (default: 1e-6)')
parser.add_argument('--smoothing', type=float, default=0.01, help='Label smoothing (default: 0.01)')
parser.add_argument('--mixup', type=float, default=0.0, help='Mixup alpha (default: 0.5)')
parser.add_argument('--cutmix', type=float, default=0.0, help='Cutmix alpha (default: 0.0)')
parser.add_argument('--drop', type=float, default=0.3, metavar='PCT', help='Dropout rate (Ref: 0.3 Trans:0.1)')
parser.add_argument('--seed', type=int, default=42, metavar='S', help='Random seed (default: 42)')
parser.add_argument('-j', '--workers', type=int, default=8, metavar='N',
                    help='How many training processes to use (default: 8)')
parser.add_argument('--amp', action='store_true', default=True,
                    help='Use Native AMP for mixed precision training')
parser.add_argument('--output', default='', type=str, metavar='PATH',
                    help='Path to output folder (default: none, current dir)')
parser.add_argument('--experiment', default='', type=str, metavar='NAME',
                    help='Name of train experiment')
parser.add_argument('--local_rank', default=0, type=int)

def _parse_args():
    args_config, remaining = config_parser.parse_known_args()
    if args_config.config:
        with open(args_config.config, 'r') as f:
            cfg = yaml.safe_load(f)
            parser.set_defaults(**cfg)
    args = parser.parse_args(remaining)
    args_text = yaml.safe_dump(args.__dict__, default_flow_style=False)
    return args, args_text

def plot_metrics(train_losses, valid_losses, train_top1, valid_top1, output_dir, model_name, fold=None):
    epochs = range(1, len(train_losses) + 1)
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_losses, label='Train Loss')
    plt.plot(epochs, valid_losses, label='Valid Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True)
    plt.subplot(1, 2, 2)
    plt.plot(epochs, train_top1, label='Train Top1 Accuracy')
    plt.plot(epochs, valid_top1, label='Valid Top1 Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Top1 Accuracy (%)')
    plt.title('Training and Validation Top1 Accuracy')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plot_name = f'{safe_model_name(model_name)}_fold{fold+1}_metrics_plot.png' if fold is not None else f'{safe_model_name(model_name)}_metrics_plot.png'
    plot_path = os.path.join(output_dir, plot_name)
    plt.savefig(plot_path)
    plt.close()
    if args.rank == 0:
        _logger.info(f'Metrics plot saved to {plot_path}')

def train_one_epoch(epoch, model, loader, optimizer, loss_fn, args, lr_scheduler=None, amp_autocast=suppress, loss_scaler=None, mixup_fn=None):
    batch_time_m = utils.AverageMeter()
    losses_m = utils.AverageMeter()
    top1_m = utils.AverageMeter()
    model.train()
    end = time.time()
    for batch_idx, (input, target) in enumerate(loader):
        input = input.cuda()
        target = target.long().cuda()
        input = (input - input.mean()) / (input.std() + 1e-8)  # Standardize input
        if mixup_fn is not None:
            input, target = mixup_fn(input, target)
        with torch.amp.autocast(device_type='cuda'):
            output = model(input)
            loss = loss_fn(output, target)
        if torch.isnan(loss):
            _logger.warning(f'NaN loss detected at epoch {epoch}, batch {batch_idx}')
            continue
        losses_m.update(loss.item(), input.size(0))
        acc1, _ = utils.accuracy(output, target.argmax(dim=-1) if mixup_fn else target, topk=(1, 5))
        top1_m.update(acc1.item(), input.size(0))
        optimizer.zero_grad()
        if loss_scaler:
            loss_scaler(loss, optimizer, clip_grad=1.0, parameters=model.parameters())
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        torch.cuda.synchronize()
        batch_time_m.update(time.time() - end)
        if batch_idx % 50 == 0 and args.rank == 0:
            _logger.info(
                f'Train: {epoch} [{batch_idx}/{len(loader)}] '
                f'Loss: {losses_m.avg:.4f} '
                f'Top1: {top1_m.avg:.2f}% '
                f'Time: {batch_time_m.avg:.3f}s'
            )
        end = time.time()
    return OrderedDict([('loss', losses_m.avg), ('top1', top1_m.avg)])

def validate(model, loader, loss_fn, args, amp_autocast=suppress, header='Valid:', fold=None):
    losses_m = utils.AverageMeter()
    top1_m = utils.AverageMeter()
    top5_m = utils.AverageMeter()
    precision_m = utils.AverageMeter()
    recall_m = utils.AverageMeter()
    f1_m = utils.AverageMeter()
    model.eval()
    all_targets = []
    all_outputs = []
    with torch.no_grad():
        for batch_idx, (input, target) in enumerate(loader):
            input = input.cuda()
            target = target.long().cuda()
            input = (input - input.mean()) / (input.std() + 1e-8)  # Standardize input
            with torch.amp.autocast(device_type='cuda'):
                output = model(input)
                loss = loss_fn(output, target)
            acc1, acc5 = utils.accuracy(output, target, topk=(1, 5))
            losses_m.update(loss.item(), input.size(0))
            top1_m.update(acc1.item(), input.size(0))
            top5_m.update(acc5.item(), input.size(0))
            preds = output.argmax(dim=-1).cpu().numpy()
            targets = target.cpu().numpy()
            all_targets.extend(targets)
            all_outputs.extend(preds)
            precision = precision_score(targets, preds, average='weighted', zero_division=1)
            recall = recall_score(targets, preds, average='weighted', zero_division=1)
            f1 = f1_score(targets, preds, average='weighted', zero_division=1)
            precision_m.update(precision, input.size(0))
            recall_m.update(recall, input.size(0))
            f1_m.update(f1, input.size(0))
    if header.startswith('Test:') and args.rank == 0:
        report = classification_report(all_targets, all_outputs, digits=4, zero_division=1)
        print('Classification_report:\n', report)
        if fold is not None:
            with open(os.path.join(args.output or '/OUTPUT/Reflection', f'fold_{fold+1}_classification_report.txt'), 'w') as f:
                f.write(report)
    metrics = OrderedDict([
        ('loss', losses_m.avg),
        ('top1', top1_m.avg),
        ('top5', top5_m.avg),
        ('precision', precision_m.avg),
        ('recall', recall_m.avg),
        ('f1', f1_m.avg)
    ])
    if args.rank == 0:
        _logger.info(f"{header} Metrics: {metrics}")
    return metrics

class CheckpointSaver:
    def __init__(self, model, optimizer, args, checkpoint_dir, max_history=10):
        self.model = model
        self.optimizer = optimizer
        self.args = args
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_files = []
        self.best_metric = None
        self.best_epoch = None
        self.max_history = max_history

    def my_save_checkpoint(self, epoch, metric, fold=None):
        save_path = os.path.join(self.checkpoint_dir, f'checkpoint-{epoch}.pth.tar')
        torch.save({
            'epoch': epoch,
            'state_dict': self.model.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'metric': metric
        }, save_path)
        self.checkpoint_files.append((save_path, metric))
        self.checkpoint_files = sorted(self.checkpoint_files, key=lambda x: x[1], reverse=True)
        if len(self.checkpoint_files) > self.max_history:
            os.remove(self.checkpoint_files.pop()[0])
        if self.best_metric is None or metric > self.best_metric:
            self.best_metric = metric
            self.best_epoch = epoch
            best_path = os.path.join(self.checkpoint_dir, f'Reflection_fold{fold+1}_best.pth.tar')
            shutil.copy(save_path, best_path)
        return self.best_metric, self.best_epoch

def main(fold=None, worksheet=None, loader_test=None):
    args, args_text = _parse_args()
    args.distributed = False
    args.device = 'cuda:0'
    args.world_size = 1
    args.rank = 0
    if 'WORLD_SIZE' in os.environ:
        args.distributed = int(os.environ['WORLD_SIZE']) > 1
    if args.distributed:
        args.local_rank = int(os.getenv('LOCAL_RANK', 0))
        args.device = f'cuda:{args.local_rank}'
        torch.cuda.set_device(args.local_rank)
        torch.distributed.init_process_group(backend='nccl', init_method='env://')
        args.world_size = torch.distributed.get_world_size()
        args.rank = torch.distributed.get_rank()
        if args.rank == 0:
            _logger.info(f'Training in distributed mode. Process {args.rank}, total {args.world_size}.')
    else:
        if args.rank == 0:
            _logger.info('Training with a single process on 1 GPU.')
    use_amp = args.amp and has_native_amp
    if use_amp and args.rank == 0:
        _logger.info('Using native Torch AMP. Training in mixed precision.')
    utils.random_seed(args.seed, args.rank)
    if args.model == 'WTSynNet_d12_w64':
        model = WTSynNet.WTSynNet_d12_w64(num_classes=args.num_classes, drop=args.drop)
    else:
        raise ValueError(f"Unsupported model: {args.model}")
    if args.num_classes is None:
        args.num_classes = model.num_classes
    model.cuda()
    if fold == 0 and args.rank == 0:
        _logger.info('Model Architecture:')
        model_summary = summary(model, input_size=(args.batch_size, 1, args.spectra_size), verbose=0)
        _logger.info(str(model_summary))
        flops, params = get_model_complexity_info(model, (1, args.spectra_size), as_strings=False,
                                                  print_per_layer_stat=False)
        flops_total = flops / 1e9
        _logger.info(f'Model FLOPs: {flops_total:.3f} GFLOPs')
        _logger.info(f'Model {safe_model_name(args.model)} created, param count: {sum(m.numel() for m in model.parameters())}')

        print(args)

    optimizer = create_optimizer_v2(model, **optimizer_kwargs(cfg=args))
    amp_autocast = suppress
    loss_scaler = None
    if use_amp:
        amp_autocast = lambda: torch.amp.autocast(device_type='cuda')
        loss_scaler = NativeScaler()
    if args.distributed:
        if use_amp and has_apex:
            model, optimizer = amp.initialize(model, optimizer, opt_level='O1')
            model = ApexDDP(model, delay_allreduce=True)
        else:
            model = NativeDDP(model, device_ids=[args.local_rank])
    lr_scheduler, num_epochs = create_scheduler(args, optimizer)
    start_epoch = 0
    dataset_train_full = BloodSpectra(spectra_path=DATASET_PATH, json_name=JSON_FILE_NAME, mode='train')
    dataset_valid_full = BloodSpectra(spectra_path=DATASET_PATH, json_name=JSON_FILE_NAME, mode='valid')
    dataset_full = dataset_train_full + dataset_valid_full
    if args.rank == 0:
        labels = [dataset_full[i][1] for i in range(len(dataset_full))]
        unique, counts = np.unique(labels, return_counts=True)
        class_weights = torch.tensor([1.0 / count for count in counts], dtype=torch.float).cuda()
        _logger.info(f'Class distribution: {dict(zip(unique, counts))}')
        _logger.info(f'Class weights: {class_weights}')
    kf = KFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    train_idx, val_idx = list(kf.split(range(len(dataset_full))))[fold]
    assert len(set(train_idx) & set(val_idx)) == 0, "Train and validation indices overlap!"
    dataset_train = Subset(dataset_full, train_idx)
    dataset_valid = Subset(dataset_full, val_idx)
    if args.rank == 0:
        _logger.info(f'Fold {fold+1}: Training samples: {len(dataset_train)}, Validation samples: {len(dataset_valid)}')
        _logger.info(f'Fold {fold+1}: Train indices: {train_idx[:10]}..., Val indices: {val_idx[:10]}...')
    loader_train = DataLoader(
        dataset_train,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=True
    )
    loader_eval = DataLoader(
        dataset_valid,
        batch_size=args.validation_batch_size or args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
    )
    mixup_fn = None
    if args.mixup > 0 or args.cutmix > 0:
        mixup_fn = Mixup(
            mixup_alpha=args.mixup, cutmix_alpha=args.cutmix, num_classes=args.num_classes
        )
        train_loss_fn = SoftTargetCrossEntropy()
    elif args.smoothing:
        train_loss_fn = LabelSmoothingCrossEntropy(smoothing=args.smoothing)
    else:
        train_loss_fn = nn.CrossEntropyLoss(weight=class_weights)
    train_loss_fn = train_loss_fn.cuda()
    validate_loss_fn = nn.CrossEntropyLoss().cuda()
    eval_metric = 'top1'
    best_metric = None
    best_epoch = None
    saver = None
    output_dir = None
    if args.rank == 0:
        exp_name = f"{safe_model_name(args.model)}_fold{fold+1}"
        output_dir = utils.get_outdir(args.output or '/OUTPUT/Reflection', exp_name)
        saver = CheckpointSaver(model=model, optimizer=optimizer, args=args, checkpoint_dir=output_dir)
        with open(os.path.join(output_dir, 'args.yaml'), 'w') as f:
            f.write(args_text)
    train_losses = []
    valid_losses = []
    train_top1 = []
    valid_top1 = []
    for epoch in range(start_epoch, num_epochs):
        train_metrics = train_one_epoch(
            epoch, model, loader_train, optimizer, train_loss_fn, args,
            lr_scheduler=lr_scheduler, amp_autocast=amp_autocast, loss_scaler=loss_scaler, mixup_fn=mixup_fn
        )
        eval_metrics = validate(model, loader_eval, validate_loss_fn, args, amp_autocast=amp_autocast, header=f'Valid Fold {fold+1}:', fold=fold)
        train_losses.append(train_metrics['loss'])
        valid_losses.append(eval_metrics['loss'])
        train_top1.append(train_metrics['top1'])
        valid_top1.append(eval_metrics['top1'])
        if lr_scheduler is not None:
            lr_scheduler.step(epoch + 1, eval_metrics[eval_metric])
        if saver is not None:
            best_metric, best_epoch = saver.my_save_checkpoint(epoch, metric=eval_metrics[eval_metric], fold=fold)
    if args.rank == 0 and output_dir:
        plot_metrics(train_losses, valid_losses, train_top1, valid_top1, output_dir, args.model, fold=fold)
    if best_metric is not None and args.rank == 0:
        _logger.info(f'*** Best metric on validation set: {best_metric} (epoch {best_epoch})')
        best_model_path = os.path.join(output_dir, f'Reflection_fold{fold+1}_best.pth.tar')
        checkpoint = torch.load(best_model_path, map_location='cpu', weights_only=True)
        model.load_state_dict(checkpoint['state_dict'])
        _logger.info(f"Loaded best model from epoch {best_epoch} for final test evaluation")
    test_metrics = validate(model, loader_test, validate_loss_fn, args, amp_autocast=amp_autocast, header=f'Test Fold {fold+1}:', fold=fold)
    if worksheet and args.rank == 0:
        worksheet.write(fold + 2, 0, label=fold + 1)
        worksheet.write(fold + 2, 1, label=f"{test_metrics['loss']:.4f}")
        worksheet.write(fold + 2, 2, label=f"{test_metrics['top1']:.4f}")
        worksheet.write(fold + 2, 3, label=f"{test_metrics['top5']:.4f}")
        worksheet.write(fold + 2, 4, label=f"{test_metrics['precision']:.4f}")
        worksheet.write(fold + 2, 5, label=f"{test_metrics['recall']:.4f}")
        worksheet.write(fold + 2, 6, label=f"{test_metrics['f1']:.4f}")
    return test_metrics

if __name__ == '__main__':
    args, _ = _parse_args()
    args.distributed = False
    args.rank = 0
    if 'WORLD_SIZE' in os.environ:
        args.distributed = int(os.environ['WORLD_SIZE']) > 1
    if args.distributed:
        local_rank = int(os.getenv('LOCAL_RANK', 0))
        torch.cuda.set_device(local_rank)
        torch.distributed.init_process_group(backend='nccl', init_method='env://')
        args.world_size = torch.distributed.get_world_size()
        args.rank = torch.distributed.get_rank()
        if args.rank == 0:
            utils.setup_default_logging()
            _logger.info(f'Initialized distributed training. Rank {args.rank}/{args.world_size}')
    else:
        utils.setup_default_logging()
        _logger.info('Training with a single process on 1 GPU.')
    dataset_test = BloodSpectra(spectra_path=DATASET_PATH, json_name=JSON_FILE_NAME, mode='test')
    loader_test = DataLoader(
        dataset_test,
        batch_size=args.validation_batch_size or args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
    )
    workbook = xlwt.Workbook(encoding='utf-8')
    worksheet = workbook.add_sheet('CrossValidation_Results')
    if args.rank == 0:
        worksheet.write(0, 0, label=f'{args.model}_CrossValidation_Results')
        worksheet.write(1, 0, label='Fold')
        worksheet.write(1, 1, label='Test Loss')
        worksheet.write(1, 2, label='Test Top1')
        worksheet.write(1, 3, label='Test Top5')
        worksheet.write(1, 4, label='Test Precision')
        worksheet.write(1, 5, label='Test Recall')
        worksheet.write(1, 6, label='Test F1')
    for fold in range(args.folds):
        if args.rank == 0:
            _logger.info(f'Starting Fold {fold + 1}/{args.folds}')
        main(fold=fold, worksheet=worksheet, loader_test=loader_test)
    if args.rank == 0:
        output_dir = utils.get_outdir(args.output or '/OUTPUT/Reflection', 'cross_validation_result')
        workbook.save(os.path.join(output_dir, f'{args.model}_CrossValidation_Results.xls'))
        _logger.info(f'Cross-validation results saved to {output_dir}/{args.model}_CrossValidation_Results.xls')

        # Calculate the 95% confidence interval and save it to a txt file.
        workbook_read = xlrd.open_workbook(os.path.join(output_dir, f'{args.model}_CrossValidation_Results.xls'))
        worksheet_read = workbook_read.sheet_by_index(0)
        folds_data = []
        for row in range(2, 2 + args.folds):
            fold_data = {
                'loss': float(worksheet_read.cell_value(row, 1)),
                'top1': float(worksheet_read.cell_value(row, 2)),
                'top5': float(worksheet_read.cell_value(row, 3)),
                'precision': float(worksheet_read.cell_value(row, 4)),
                'recall': float(worksheet_read.cell_value(row, 5)),
                'f1': float(worksheet_read.cell_value(row, 6))
            }
            folds_data.append(fold_data)
        ci_results = {}
        for metric in ['loss', 'top1', 'top5', 'precision', 'recall', 'f1']:
            values = [d[metric] for d in folds_data]
            mean = np.mean(values)
            sem = stats.sem(values)
            ci_low, ci_high = stats.t.interval(0.95, len(values) - 1, loc=mean, scale=sem)
            ci_results[metric] = {
                'mean': mean,
                'ci_low': ci_low,
                'ci_high': ci_high
            }
        ci_file_path = os.path.join(output_dir, f'{args.model}_Confidence_Intervals.txt')
        with open(ci_file_path, 'w') as f:
            f.write(f'{args.model} {args.folds}-Fold Cross-Validation 95% Confidence Intervals\n\n')
            for metric, data in ci_results.items():
                f.write(
                    f'{metric}: Mean = {data["mean"]:.4f}, 95% CI = [{data["ci_low"]:.4f}, {data["ci_high"]:.4f}]\n')
        _logger.info(f'95% confidence intervals saved to {ci_file_path}')