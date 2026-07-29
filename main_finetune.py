# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# DeiT: https://github.com/facebookresearch/deit
# BEiT: https://github.com/microsoft/unilm/tree/master/beit
# --------------------------------------------------------

import argparse
import datetime
import json
import numpy as np
import os
import time
from pathlib import Path
import mlflow

import torch
import torch.backends.cudnn as cudnn
from torch.utils.tensorboard import SummaryWriter

import timm

assert timm.__version__ == "0.3.2" # version check
from timm.models.layers import trunc_normal_
from timm.data.mixup import Mixup
from timm.loss import LabelSmoothingCrossEntropy, SoftTargetCrossEntropy

import util.lr_decay as lrd
import util.misc as misc
from util.datasets import build_dataset
from util.pos_embed import interpolate_pos_embed, interpolate_pos_embedv2
from util.misc import NativeScalerWithGradNormCount as NativeScaler

import models_vit

from engine_finetune import train_one_epoch, evaluate
import utils
import matplotlib.pyplot as plt
comments = ''

def get_args_parser():
    parser = argparse.ArgumentParser('MAE fine-tuning for image classification', add_help=False)
    parser.add_argument('--batch_size', default=64, type=int,
                        help='Batch size per GPU (effective batch size is batch_size * accum_iter * # gpus')
    parser.add_argument('--epochs', default=50, type=int)
    parser.add_argument('--accum_iter', default=1, type=int,
                        help='Accumulate gradient iterations (for increasing the effective batch size under memory constraints)')

    # Model parameters
    parser.add_argument('--model', default='vit_large_patch16', type=str, metavar='MODEL',
                        help='Name of model to train')

    parser.add_argument('--input_size', default=224, type=int,
                        help='images input size')

    parser.add_argument('--drop_path', type=float, default=0.1, metavar='PCT',
                        help='Drop path rate (default: 0.1)')

    # Optimizer parameters
    parser.add_argument('--clip_grad', type=float, default=None, metavar='NORM',
                        help='Clip gradient norm (default: None, no clipping)')
    parser.add_argument('--weight_decay', type=float, default=0.05,
                        help='weight decay (default: 0.05)')

    parser.add_argument('--lr', type=float, default=None, metavar='LR',
                        help='learning rate (absolute lr)')
    parser.add_argument('--blr', type=float, default=1e-3, metavar='LR',
                        help='base learning rate: absolute_lr = base_lr * total_batch_size / 256')
    parser.add_argument('--layer_decay', type=float, default=0.75,
                        help='layer-wise lr decay from ELECTRA/BEiT')

    parser.add_argument('--min_lr', type=float, default=1e-6, metavar='LR',
                        help='lower lr bound for cyclic schedulers that hit 0')

    parser.add_argument('--warmup_epochs', type=int, default=5, metavar='N',
                        help='epochs to warmup LR')

    # Augmentation parameters
    parser.add_argument('--color_jitter', type=float, default=None, metavar='PCT',
                        help='Color jitter factor (enabled only when not using Auto/RandAug)')
    parser.add_argument('--aa', type=str, default='rand-m9-mstd0.5-inc1', metavar='NAME',
                        help='Use AutoAugment policy. "v0" or "original". " + "(default: rand-m9-mstd0.5-inc1)'),
    parser.add_argument('--smoothing', type=float, default=0.1,
                        help='Label smoothing (default: 0.1)')

    # * Random Erase params
    parser.add_argument('--reprob', type=float, default=0.25, metavar='PCT',
                        help='Random erase prob (default: 0.25)')
    parser.add_argument('--remode', type=str, default='pixel',
                        help='Random erase mode (default: "pixel")')
    parser.add_argument('--recount', type=int, default=1,
                        help='Random erase count (default: 1)')
    parser.add_argument('--resplit', action='store_true', default=False,
                        help='Do not random erase first (clean) augmentation split')

    # * Mixup params
    parser.add_argument('--mixup', type=float, default=0,
                        help='mixup alpha, mixup enabled if > 0.')
    parser.add_argument('--cutmix', type=float, default=0,
                        help='cutmix alpha, cutmix enabled if > 0.')
    parser.add_argument('--cutmix_minmax', type=float, nargs='+', default=None,
                        help='cutmix min/max ratio, overrides alpha and enables cutmix if set (default: None)')
    parser.add_argument('--mixup_prob', type=float, default=1.0,
                        help='Probability of performing mixup or cutmix when either/both is enabled')
    parser.add_argument('--mixup_switch_prob', type=float, default=0.5,
                        help='Probability of switching to cutmix when both mixup and cutmix enabled')
    parser.add_argument('--mixup_mode', type=str, default='batch',
                        help='How to apply mixup/cutmix params. Per "batch", "pair", or "elem"')

    # * Finetuning params
    parser.add_argument('--finetune', default='',
                        help='finetune from checkpoint')
    parser.add_argument('--global_pool', action='store_true')
    parser.set_defaults(global_pool=True)
    parser.add_argument('--cls_token', action='store_false', dest='global_pool',
                        help='Use class token instead of global pool for classification')

    # Dataset parameters
    parser.add_argument('--data_path', default='/datasets01/imagenet_full_size/061417/', type=str,
                        help='dataset path')
    parser.add_argument('--nb_classes', default=1000, type=int,
                        help='number of the classification types')

    parser.add_argument('--output_dir', default='./output_dir',
                        help='path where to save, empty for no saving')
    parser.add_argument('--log_dir', default='./output_dir',
                        help='path where to tensorboard log')
    parser.add_argument('--device', default='cuda',
                        help='device to use for training / testing')
    parser.add_argument('--seed', default=0, type=int)
    parser.add_argument('--resume', default='',
                        help='resume from checkpoint')

    parser.add_argument('--start_epoch', default=0, type=int, metavar='N',
                        help='start epoch')
    parser.add_argument('--eval', action='store_true',
                        help='Perform evaluation only')
    parser.add_argument('--dist_eval', action='store_true', default=False,
                        help='Enabling distributed evaluation (recommended during training for faster monitor')
    parser.add_argument('--num_workers', default=10, type=int)
    parser.add_argument('--pin_mem', action='store_true',
                        help='Pin CPU memory in DataLoader for more efficient (sometimes) transfer to GPU.')
    parser.add_argument('--no_pin_mem', action='store_false', dest='pin_mem')
    parser.set_defaults(pin_mem=True)

    # distributed training parameters
    parser.add_argument('--world_size', default=1, type=int,
                        help='number of distributed processes')
    parser.add_argument('--local_rank', default=-1, type=int)
    parser.add_argument('--dist_on_itp', action='store_true')
    parser.add_argument('--dist_url', default='env://',
                        help='url used to set up distributed training')
    
    parser.add_argument('--experiment_name', default=None,
                        help='mlflow experiment name')
    
    parser.add_argument('--run_name', default=None,
                        help='mlflow run name')
    
    parser.add_argument('--solo', action='store_true', help='use chckpoint from solo-learn library')

    parser.add_argument('--extra_test_dataset', default=None, help='path to extra test dataset')

    parser.add_argument('--freeze_backbone', action='store_true', help='freeze backbone')

    parser.add_argument('--deit', action='store_true', help='use chckpoint from deit')
    parser.add_argument('--dino', action='store_true', help='use chckpoint from dino')
    parser.add_argument('--dinov2', action='store_true', help='use chckpoint from dino')
    parser.add_argument('--moco', action='store_true', help='use chckpoint from moco')
    parser.add_argument('--ijepa', action='store_true', help='use chckpoint from ijepa')
    parser.add_argument('--barlow_twins', action='store_true', help='use chckpoint from barlow twins')



    return parser


def main(args):
    misc.init_distributed_mode(args)

    print('job dir: {}'.format(os.path.dirname(os.path.realpath(__file__))))
    print("{}".format(args).replace(', ', ',\n'))

    device = torch.device(args.device)

    # fix the seed for reproducibility
    seed = args.seed + misc.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)

    cudnn.benchmark = True

    dataset_train = build_dataset(is_train=True, args=args)
    dataset_val = build_dataset(is_train=False, args=args)
    
    if os.path.exists(os.path.join(args.data_path, 'test')):
        dataset_test = build_dataset(is_train=False, args=args, folder='test')
    else:
        dataset_test = dataset_val

    dataset_extra_test = None
    if args.extra_test_dataset:
        dataset_extra_test = build_dataset(is_train=False, args=args, folder='', extra=True)

    if args.solo:
        args.global_pool = False

    if True:  # args.distributed:
        num_tasks = misc.get_world_size()
        global_rank = misc.get_rank()
        sampler_train = torch.utils.data.DistributedSampler(
            dataset_train, num_replicas=num_tasks, rank=global_rank, shuffle=True
        )
        print("Sampler_train = %s" % str(sampler_train))
        if args.dist_eval:
            if len(dataset_val) % num_tasks != 0:
                print('Warning: Enabling distributed evaluation with an eval dataset not divisible by process number. '
                      'This will slightly alter validation results as extra duplicate entries are added to achieve '
                      'equal num of samples per-process.')
            sampler_val = torch.utils.data.DistributedSampler(
                dataset_val, num_replicas=num_tasks, rank=global_rank, shuffle=True) 
            
            sampler_test = torch.utils.data.DistributedSampler(
                dataset_test, num_replicas=num_tasks, rank=global_rank, shuffle=True)
             # shuffle=True to reduce monitor bias

            sampler_extra_test = None
            if dataset_extra_test:
                sampler_extra_test = torch.utils.data.DistributedSampler(
                    dataset_extra_test, num_replicas=num_tasks, rank=global_rank, shuffle=True)
        else:
            sampler_val = torch.utils.data.SequentialSampler(dataset_val)
            sampler_test = torch.utils.data.SequentialSampler(dataset_test)
            sampler_extra_test = None
            if dataset_extra_test:
                sampler_extra_test = torch.utils.data.SequentialSampler(dataset_extra_test)
    else:
        sampler_train = torch.utils.data.RandomSampler(dataset_train)
        sampler_val = torch.utils.data.SequentialSampler(dataset_val)

    if global_rank == 0 and args.log_dir is not None and not args.eval:
        os.makedirs(args.log_dir, exist_ok=True)
        log_writer = SummaryWriter(log_dir=args.log_dir)
    else:
        log_writer = None

    data_loader_train = torch.utils.data.DataLoader(
        dataset_train, sampler=sampler_train,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=True,
    )

    data_loader_val = torch.utils.data.DataLoader(
        dataset_val, sampler=sampler_val,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=False
    )

    data_loader_test = torch.utils.data.DataLoader(
        dataset_test, sampler=sampler_test,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=False
    )

    data_loader_extra_test = None
    if dataset_extra_test:
        data_loader_extra_test = torch.utils.data.DataLoader(
            dataset_extra_test, sampler=sampler_extra_test,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            pin_memory=args.pin_mem,
            drop_last=False
        )

    mixup_fn = None
    mixup_active = args.mixup > 0 or args.cutmix > 0. or args.cutmix_minmax is not None
    if mixup_active:
        print("Mixup is activated!")
        mixup_fn = Mixup(
            mixup_alpha=args.mixup, cutmix_alpha=args.cutmix, cutmix_minmax=args.cutmix_minmax,
            prob=args.mixup_prob, switch_prob=args.mixup_switch_prob, mode=args.mixup_mode,
            label_smoothing=args.smoothing, num_classes=args.nb_classes)
    
    model = models_vit.__dict__[args.model](
        num_classes=args.nb_classes,
        drop_path_rate=args.drop_path,
        global_pool=args.global_pool,
    )

    if args.finetune and not args.eval:
        checkpoint = torch.load(args.finetune, map_location='cpu')

        print("Load pre-trained checkpoint from: %s" % args.finetune)
        print("keys: ", checkpoint.keys())
        print("waited keys: ", model.state_dict().keys())
        if args.solo:
            _new_dict = {}
            state_dict = checkpoint['state_dict']
            for k in model.state_dict().keys():
                if k.startswith('head.') or k.startswith('fc_norm.'):
                    print('Skipping: ', k)
                elif 'backbone.'+k in state_dict:
                    _new_dict[k] = state_dict['backbone.'+k]
                else:
                    print('Not found: ', k)
            checkpoint_model = _new_dict
        
        elif args.moco:
            _new_dict = {}
            state_dict = checkpoint['state_dict']
            for k in model.state_dict().keys():
                if k.startswith('head.') or k.startswith('fc_norm.'):
                    print('Skipping: ', k)
                elif 'module.base_encoder.'+k in state_dict:
                    _new_dict[k] = state_dict['module.base_encoder.'+k]
                else:
                    print('Not found: ', k)
            checkpoint_model = _new_dict

        elif args.dino:
            _new_dict = {}
            state_dict = checkpoint['student']
            for k in model.state_dict().keys():
                if k.startswith('head.') or k.startswith('fc_norm.'):
                    print('Skipping: ', k)
                elif 'module.backbone.'+k in state_dict:
                    _new_dict[k] = state_dict['module.backbone.'+k]
                else:
                    print('Not found: ', k)
            checkpoint_model = _new_dict
        
        elif args.dinov2:
            checkpoint_model = checkpoint
        
        elif args.ijepa:
            _new_dict = {}
            state_dict = checkpoint['encoder']
            print(state_dict['module.pos_embed'].shape)

            print(int((state_dict['module.pos_embed'].shape[1] - 1) ** 0.5))
            for k in model.state_dict().keys():
                if k.startswith('head.') or k.startswith('fc_norm.'):
                    print('Skipping: ', k)
                elif 'module.'+k in state_dict:
                    _new_dict[k] = state_dict['module.'+k]
                else:
                    print('Not found: ', k)
            checkpoint_model = _new_dict
        
        elif args.barlow_twins:

            checkpoint_model = checkpoint['model']
            #checkpoint_model = checkpoint
            print(checkpoint_model.keys())
            state_dict = model.state_dict()

            #rename the keys to match the model
            new_checkpoint = {}
            for key, value in state_dict.items():
                if 'module.backbone.'+key in checkpoint_model:
                    new_checkpoint[key] = checkpoint_model['module.backbone.'+key]

            checkpoint_model = new_checkpoint
            for k in ['head.weight', 'head.bias']:
                if k in checkpoint_model and checkpoint_model[k].shape != state_dict[k].shape:
                    print(f"Removing key {k} from pretrained checkpoint")
                    del checkpoint_model[k]
            

        else:
            checkpoint_model = checkpoint['model']
            if args.deit:
                checkpoint_model['pos_embed'] = checkpoint_model['pos_embed'][:, :-1, :]
            state_dict = model.state_dict()
            for k in ['head.weight', 'head.bias']:
                if k in checkpoint_model and checkpoint_model[k].shape != state_dict[k].shape:
                    print(f"Removing key {k} from pretrained checkpoint")
                    del checkpoint_model[k]

        print(model.head)
       
        # interpolate position embedding
        interp = interpolate_pos_embedv2 if args.ijepa else interpolate_pos_embed
        interp(model, checkpoint_model)

        print(model.head)
        # load pre-trained model
        msg = model.load_state_dict(checkpoint_model, strict=False)

        print(msg)
       

        #if args.global_pool:
            #assert set(msg.missing_keys) == {'head.weight', 'head.bias', 'fc_norm.weight', 'fc_norm.bias'}
        #else:
            #assert set(msg.missing_keys) == {'head.weight', 'head.bias'}

        
        # manually initialize fc layer
        trunc_normal_(model.head.weight, std=2e-5)

        print(model.head)

    if args.freeze_backbone:
        if args.freeze_backbone:
            for name, param in model.named_parameters():
                if 'head' not in name and 'fc_norm' not in name:
                    param.requires_grad = False
    
    model.to(device)

    model_without_ddp = model
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("Model = %s" % str(model_without_ddp))
    print('number of params (M): %.2f' % (n_parameters / 1.e6))

    eff_batch_size = args.batch_size * args.accum_iter * misc.get_world_size()
    
    if args.lr is None:  # only base_lr is specified
        args.lr = args.blr * eff_batch_size / 256

    print("base lr: %.2e" % (args.lr * 256 / eff_batch_size))
    print("actual lr: %.2e" % args.lr)

    print("accumulate grad iterations: %d" % args.accum_iter)
    print("effective batch size: %d" % eff_batch_size)

    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu])
        model_without_ddp = model.module

    # build optimizer with layer-wise lr decay (lrd)
    param_groups = lrd.param_groups_lrd(model_without_ddp, args.weight_decay,
        no_weight_decay_list=model_without_ddp.no_weight_decay(),
        layer_decay=args.layer_decay
    )

    
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr)
    loss_scaler = NativeScaler()

    if mixup_fn is not None:
        # smoothing is handled with mixup label transform
        criterion = SoftTargetCrossEntropy()
    elif args.smoothing > 0.:
        criterion = LabelSmoothingCrossEntropy(smoothing=args.smoothing)
    else:
        criterion = torch.nn.CrossEntropyLoss()

    print("criterion = %s" % str(criterion))

    misc.load_model(args=args, model_without_ddp=model_without_ddp, optimizer=optimizer, loss_scaler=loss_scaler)

    if args.eval:
        test_stats = evaluate(data_loader_val, model, device)
        print(f"Accuracy of the network on the {len(dataset_val)} test images: {test_stats['acc1']:.1f}%")
        exit(0)

    print(f"Start training for {args.epochs} epochs")
    start_time = time.time()
    max_accuracy = 0.0
    
    
    classes = list(dataset_train.class_to_idx.keys())
    #print(classes)
    if (args.distributed and global_rank == 0) or not args.distributed:
        if args.experiment_name:
            mlflow.set_experiment(args.experiment_name)
        
        run_name = args.run_name or args.model.split('_')[-2]+'_'+args.finetune.split('/')[-1].split('.')[0].split('-')[-1]
        mlflow.start_run(run_name=run_name)
    for epoch in range(args.start_epoch, args.epochs):
        if args.distributed:
            data_loader_train.sampler.set_epoch(epoch)
        train_stats = train_one_epoch(
            model, criterion, data_loader_train,
            optimizer, device, epoch, loss_scaler,
            args.clip_grad, mixup_fn,
            log_writer=log_writer,
            args=args
        )

        test_stats = evaluate(data_loader_val, model, device, args)
        
        if args.output_dir:
            if test_stats['acc1'] > max_accuracy:
                misc.save_model(
                    args=args, model=model, model_without_ddp=model_without_ddp, optimizer=optimizer,
                    loss_scaler=loss_scaler, epoch=epoch, save_best=True)
            
        print(f"Accuracy of the network on the {len(dataset_val)} test images: {test_stats['acc1']:.1f}%")
        max_accuracy = max(max_accuracy, test_stats["acc1"])
        print(f'Max accuracy: {max_accuracy:.2f}%')

        if log_writer is not None:
            log_writer.add_scalar('perf/test_acc1', test_stats['acc1'], epoch)
            log_writer.add_scalar('perf/test_acc5', test_stats['acc5'], epoch)
            log_writer.add_scalar('perf/test_loss', test_stats['loss'], epoch)
            log_writer.add_scalar('perf/test_f1', test_stats['f1_macro'], epoch)

        log_stats = {**{f'train_{k}': v for k, v in train_stats.items()},
                        **{f'test_{k}': v for k, v in test_stats.items()},
                        'epoch': epoch,
                        'n_parameters': n_parameters}

        if args.output_dir and misc.is_main_process():
            if log_writer is not None:
                log_writer.flush()
            with open(os.path.join(args.output_dir, "log.txt"), mode="a", encoding="utf-8") as f:
                f.write(json.dumps(log_stats) + "\n")

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time {}'.format(total_time_str))
    
    if (args.distributed and global_rank == 0) or not args.distributed:
        path_weight_ft = os.path.join(args.output_dir, 'checkpoint-best.pth')
        model.load_state_dict(torch.load(path_weight_ft,  map_location=torch.device('cpu'))['model'], strict=False)

        classes_alias = {'tinto cao': 'TC', 'tinta francisca': 'TF', 'alicante': 'AC', 'alveralhao': 'AV', 'arinto': 'AT', 'bastardo': 'BT', 'boal': 'BA', 'cabernet franc': 'CF', 'cabernet sauvignon': 'CS', 'carignon noir': 'CN', 'cercial': 'CC', 'chardonnay': 'CD', 'codega': 'CG', 'codega do larinho': 'CR', 'cornifesto': 'CT', 'donzelinho': 'DZ', 'donzelinho branco': 'DB', 'donzelinho tinto': 'DT', 'esgana cao': 'EC', 'fernao pires': 'FP', 'folgasao': 'FG', 'gamay': 'GM', 'gouveio': 'GV', 'malvasia corada': 'MC', 'malvasia fina': 'MF', 'malvasia preta': 'MP', 'malvasia rei': 'MR', 'merlot': 'ML', 'moscatel galego': 'MG', 'moscatel galego roxo': 'MX', 'mourisco tinto': 'MT', 'pinot blanc': 'PB', 'rabigato': 'RB', 'rufete': 'RF', 'samarrinho': 'SM', 'sauvignon blanc': 'SB', 'sousao': 'SS', 'tinta amarela': 'TA', 'tinta barroca': 'TB', 'tinta femea': 'TM', 'tinta roriz': 'TR', 'touriga francesa': 'TS', 'touriga nacional': 'TN', 'viosinho': 'VO'}
        
        try:
            report = utils.confusion_matrix(data_loader_test, model, class_labels=[classes_alias[c.lower()] for c in classes],mode='pytorch', sns=True, normalize=True)
        except Exception as e:
            report = utils.confusion_matrix(data_loader_test, model, class_labels= classes,mode='pytorch', sns=True, normalize=True)

        mlflow.log_figure(plt.gcf(), 'cm.png')
        mlflow.log_text(report, F"cm.txt")

        #save cm 
        with open(os.path.join(args.output_dir, 'cm.txt'), "w") as f:
            f.write(report)

        if data_loader_extra_test:
            try:
                report_extra = utils.confusion_matrix(data_loader_extra_test, model, class_labels=[classes_alias[c.lower()] for c in classes],mode='pytorch', sns=True, normalize=True)
            except:
                report_extra = utils.confusion_matrix(data_loader_extra_test, model, class_labels= classes,mode='pytorch', sns=True, normalize=True)

                #save cm 
            with open(os.path.join(args.output_dir, 'cm_extra.txt'), "w") as f:
                f.write(report_extra)

        
        mlflow.log_param("batch_size", args.batch_size)
        mlflow.log_param("dim", args.input_size)
        mlflow.log_param("dataset", args.data_path)
        mlflow.log_param("optimizer", 'AdamW')
        mlflow.log_param("lr", args.lr)
        mlflow.log_artifact(path_weight_ft)
        if data_loader_extra_test:
            mlflow.log_text(report_extra, F"cm_extra.txt")
            mlflow.log_figure(plt.gcf(), 'cm_extra.png')
        mlflow.log_param("loss", 'cross_entropy')
        mlflow.log_param("comments", comments or '')
        mlflow.end_run()


if __name__ == '__main__':
    args = get_args_parser()
    args = args.parse_args()
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)
