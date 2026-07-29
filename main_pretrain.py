# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# FAREL pre-training entry point.
# References:
# DeiT: https://github.com/facebookresearch/deit
# MAE:  https://github.com/facebookresearch/mae
# --------------------------------------------------------
import argparse
import datetime
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.backends.cudnn as cudnn
from torch.utils.tensorboard import SummaryWriter
import torchvision.transforms as transforms
import torchvision.datasets as datasets

import timm.optim.optim_factory as optim_factory

import util.misc as misc
from util.misc import NativeScalerWithGradNormCount as NativeScaler
from util.datasets import GaussianBlur

import models_mae
from engine_pretrain import train_one_epoch_dual


def get_args_parser():
    parser = argparse.ArgumentParser('FAREL pre-training', add_help=False)
    parser.add_argument('--batch_size', default=64, type=int,
                        help='Batch size per GPU (effective batch size is batch_size * accum_iter * # gpus')
    parser.add_argument('--epochs', default=800, type=int)
    parser.add_argument('--accum_iter', default=1, type=int,
                        help='Accumulate gradient iterations (for increasing the effective batch size under memory constraints)')

    # Model parameters
    parser.add_argument('--model', default='farel_vit_base_patch16', type=str, metavar='MODEL',
                        help='Name of model to train')
    parser.add_argument('--input_size', default=224, type=int,
                        help='images input size')
    parser.add_argument('--mask_ratio', default=0.75, type=float,
                        help='Masking ratio (percentage of removed patches).')
    parser.add_argument('--mask_ratio2', default=None, type=float,
                        help='Masking ratio for the second (strong) branch. Defaults to --mask_ratio.')
    parser.add_argument('--norm_pix_loss', action='store_true',
                        help='Use (per-patch) normalized pixels as targets for computing loss')
    parser.set_defaults(norm_pix_loss=False)

    # Optimizer parameters
    parser.add_argument('--weight_decay', type=float, default=0.05,
                        help='weight decay (default: 0.05)')
    parser.add_argument('--lr', type=float, default=None, metavar='LR',
                        help='learning rate (absolute lr)')
    parser.add_argument('--blr', type=float, default=1e-3, metavar='LR',
                        help='base learning rate: absolute_lr = base_lr * total_batch_size / 256')
    parser.add_argument('--min_lr', type=float, default=0., metavar='LR',
                        help='lower lr bound for cyclic schedulers that hit 0')
    parser.add_argument('--warmup_epochs', type=int, default=40, metavar='N',
                        help='epochs to warmup LR')

    # Dataset parameters
    parser.add_argument('--data_path', default='/datasets01/imagenet_full_size/061417/', type=str,
                        help='dataset path')
    parser.add_argument('--output_dir', default='./output_dir',
                        help='path where to save, empty for no saving')
    parser.add_argument('--log_dir', default='./output_dir',
                        help='path where to tensorboard log')
    parser.add_argument('--device', default='cuda',
                        help='device to use for training / testing')
    parser.add_argument('--seed', default=0, type=int)
    parser.add_argument('--resume', default='', help='resume from checkpoint')
    parser.add_argument('--checkpoint_encoder', default=None, type=str,
                        help='optional encoder-only checkpoint to warm-start the ViT blocks')
    parser.add_argument('--start_epoch', default=0, type=int, metavar='N', help='start epoch')
    parser.add_argument('--num_workers', default=10, type=int)
    parser.add_argument('--pin_mem', action='store_true',
                        help='Pin CPU memory in DataLoader for more efficient (sometimes) transfer to GPU.')
    parser.add_argument('--no_pin_mem', action='store_false', dest='pin_mem')
    parser.set_defaults(pin_mem=True)
    parser.add_argument('--checkpoint_interval', default=100, type=int)

    # Frequency scoring module (Q) parameters
    parser.add_argument('--freq_loss_alpha', default=0.3, type=float,
                        help='alpha: strength of the frequency-importance weighting on the reconstruction loss')
    parser.add_argument('--freq_bins', default=5, type=int,
                        help='number of log-spaced frequency bands (K)')
    parser.add_argument('--freq_weights_learnable', action='store_true', default=True,
                        help='make the per-band importance weights learnable')
    parser.add_argument('--freq_fixed_weights', action='store_false', dest='freq_weights_learnable',
                        help='use fixed (cosine-profile) band weights instead of learnable ones')
    parser.add_argument('--freq_min_weight', default=0.6, type=float)
    parser.add_argument('--freq_max_weight', default=1.2, type=float)
    parser.add_argument('--freq_alpha_curriculum', action='store_true', default=True,
                        help='ramp freq_loss_alpha up over training instead of holding it fixed '
                             '(epoch < warmup_start: alpha=0; warmup_start..warmup_end: 0 -> 0.3*alpha; '
                             'warmup_end..mid_end: flat at 0.3*alpha; mid_end..epochs: 0.3*alpha -> alpha). '
                             'This is what actually produced the paper\'s reported (800-epoch) results, '
                             'even though Eq. 2 in the paper text presents alpha as a constant for '
                             'notational simplicity.')
    parser.add_argument('--freq_alpha_fixed', action='store_false', dest='freq_alpha_curriculum',
                        help='use a fixed --freq_loss_alpha from epoch 0 (no curriculum) instead of the '
                             'paper\'s actual training schedule')
    parser.add_argument('--freq_curriculum_warmup_start', default=None, type=int,
                        help='epoch at which the frequency-weighted loss starts ramping up (alpha=0 before this). '
                             'Defaults to epochs/8 (e.g. 100 for the standard 800-epoch schedule) if not set.')
    parser.add_argument('--freq_curriculum_warmup_end', default=120, type=int,
                        help='epoch at which alpha reaches 0.3*freq_loss_alpha')
    parser.add_argument('--freq_curriculum_mid_end', default=200, type=int,
                        help='epoch at which alpha starts ramping from 0.3*freq_loss_alpha to freq_loss_alpha')

    # Redundancy-Reduction (RR) head parameters
    parser.add_argument('--lambd', default=0.5, type=float, metavar='L',
                        help='weight balancing invariance vs. decorrelation in the RR loss')
    parser.add_argument('--projector', default='1024-1024-1024', type=str,
                        metavar='MLP', help='projector MLP')
    parser.add_argument('--bt_normalization', default='batch', choices=['batch', 'layer'], type=str,
                        help='normalization layer used inside the projector')
    parser.add_argument('--bt_loss_coef', default=0.1, type=float,
                        help='beta: weight of the redundancy-reduction loss')
    parser.add_argument('--bt_loss_coef_decay', default=None, choices=['cosine', 'exp'], type=str)
    parser.add_argument('--bt_all4one_batch_normalization', action='store_true', default=False,
                        help='use batch-norm instead of L2 normalization in the RR cross-correlation')
    parser.add_argument('--bt_global_pooling', action='store_true', default=False,
                        help='use global average pooling instead of the class token for the RR head')

    # kNN evaluation (optional monitoring)
    parser.add_argument('--knn_eval', action='store_true', default=False)
    parser.add_argument('--knn_k', default=5, type=int)
    parser.add_argument('--knn_dataset', default=None, type=str)

    # distributed training parameters
    parser.add_argument('--world_size', default=1, type=int, help='number of distributed processes')
    parser.add_argument('--local_rank', default=-1, type=int)
    parser.add_argument('--dist_on_itp', action='store_true')
    parser.add_argument('--dist_url', default='env://', help='url used to set up distributed training')

    return parser


class TwoViewTransform:
    """Produces a weakly-augmented view and a strongly-augmented view of an image.

    The weak view preserves most of the image content (reconstruction fidelity),
    while the strong contrastive-style augmentation encourages feature
    decorrelation, following the FAREL augmentation strategy.
    """

    def __init__(self, args):
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

        self.weak = transforms.Compose([
            transforms.RandomResizedCrop(args.input_size, scale=(0.2, 1.0), interpolation=3),  # 3 is bicubic
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize])

        self.strong = transforms.Compose([
            transforms.RandomResizedCrop(args.input_size, scale=(0.2, 1.)),
            transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
            transforms.RandomGrayscale(p=0.2),
            transforms.RandomApply([GaussianBlur([.1, 2.])], p=0.5),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize])

    def __call__(self, x):
        return self.weak(x), self.strong(x)


def main(args):
    misc.init_distributed_mode(args)

    print('job dir: {}'.format(os.path.dirname(os.path.realpath(__file__))))
    print("{}".format(args).replace(', ', ',\n'))

    device = torch.device(args.device)

    if args.log_dir:
        os.makedirs(args.log_dir, exist_ok=True)
        with open(os.path.join(args.log_dir, 'args.txt'), 'w') as f:
            f.write("{}".format(args).replace(', ', ',\n'))

    # fix the seed for reproducibility
    seed = args.seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    cudnn.benchmark = True

    bt_normalization = torch.nn.BatchNorm1d if args.bt_normalization == 'batch' else torch.nn.LayerNorm

    dataset_train = datasets.ImageFolder(os.path.join(args.data_path, 'train'), transform=TwoViewTransform(args))
    print(dataset_train)

    dataset_eval_train = dataset_eval_validation = None
    if args.knn_eval:
        transform_eval = transforms.Compose([
            transforms.Resize(args.input_size, interpolation=3),
            transforms.CenterCrop(args.input_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
        dataset_eval_train = datasets.ImageFolder(os.path.join(args.knn_dataset, 'train'), transform=transform_eval)
        dataset_eval_validation = datasets.ImageFolder(os.path.join(args.knn_dataset, 'val'), transform=transform_eval)

    num_tasks = misc.get_world_size()
    global_rank = misc.get_rank()
    sampler_train = torch.utils.data.DistributedSampler(
        dataset_train, num_replicas=num_tasks, rank=global_rank, shuffle=True)
    print("Sampler_train = %s" % str(sampler_train))

    if global_rank == 0 and args.log_dir is not None:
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

    data_loader_eval_train = data_loader_eval_validation = None
    if args.knn_eval:
        data_loader_eval_train = torch.utils.data.DataLoader(
            dataset_eval_train, batch_size=args.batch_size,
            num_workers=args.num_workers, pin_memory=args.pin_mem, drop_last=False)
        data_loader_eval_validation = torch.utils.data.DataLoader(
            dataset_eval_validation, batch_size=args.batch_size,
            num_workers=args.num_workers, pin_memory=args.pin_mem, drop_last=False)

    model = models_mae.__dict__[args.model](
        norm_pix_loss=args.norm_pix_loss,
        bt_norm_layer=bt_normalization,
        barlowtwins_projetcor=args.projector,
        barlowtwins_lambd=args.lambd,
        barlowtwins_loss_coef=args.bt_loss_coef,
        encoder_state_dict=args.checkpoint_encoder,
        freq_bins=args.freq_bins,
        freq_weights_learnable=args.freq_weights_learnable,
        freq_min_weight=args.freq_min_weight,
        freq_max_weight=args.freq_max_weight)

    model.to(device)
    model_without_ddp = model
    print("Model = %s" % str(model_without_ddp))

    if (not args.distributed) or misc.get_rank() == 0:
        print("\n==== Frequency Module ====")
        print(f"Number of bins: {model_without_ddp.frequency_module.num_bins}")
        print(f"Learnable weights: {model_without_ddp.frequency_module.learnable_weights}")
        for i, (low, high) in enumerate(model_without_ddp.frequency_module.bands):
            print(f"  Band {i}: [{low:.6f}, {high:.6f})")
        print("Initialized weights:", model_without_ddp.frequency_module().detach().cpu())
        print("==========================\n")

    eff_batch_size = args.batch_size * args.accum_iter * misc.get_world_size()
    if args.lr is None:  # only base_lr is specified
        args.lr = args.blr * eff_batch_size / 256

    print("base lr: %.2e" % (args.lr * 256 / eff_batch_size))
    print("actual lr: %.2e" % args.lr)
    print("accumulate grad iterations: %d" % args.accum_iter)
    print("effective batch size: %d" % eff_batch_size)

    if args.distributed:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu], find_unused_parameters=True)
        model_without_ddp = model.module

    # following timm: set wd as 0 for bias and norm layers
    param_groups = optim_factory.add_weight_decay(model_without_ddp, args.weight_decay)
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.95))
    print(optimizer)
    loss_scaler = NativeScaler()

    misc.load_model(args=args, model_without_ddp=model_without_ddp, optimizer=optimizer, loss_scaler=loss_scaler)

    print(f"Start training for {args.epochs} epochs")
    start_time = time.time()
    better_loss = np.inf
    for epoch in range(args.start_epoch, args.epochs):
        data_loader_train.sampler.set_epoch(epoch)

        train_stats, extras = train_one_epoch_dual(
            model, data_loader_train,
            optimizer, device, epoch, loss_scaler,
            log_writer=log_writer,
            args=args,
            data_loader_eval_train=data_loader_eval_train,
            data_loader_eval_val=data_loader_eval_validation,
        )

        if args.output_dir and ((epoch + 1) % args.checkpoint_interval == 0 or epoch + 1 == args.epochs or epoch == 0):
            misc.save_model(
                args=args, model=model, model_without_ddp=model_without_ddp, optimizer=optimizer,
                loss_scaler=loss_scaler, epoch=epoch)
            misc.save_extras(args=args, extras=extras, epoch=epoch)
        misc.save_model(
            args=args, model=model, model_without_ddp=model_without_ddp, optimizer=optimizer,
            loss_scaler=loss_scaler, epoch=epoch, checkpoint=True)

        if better_loss > train_stats['loss']:
            better_loss = train_stats['loss']
            misc.save_model(
                args=args, model=model, model_without_ddp=model_without_ddp, optimizer=optimizer,
                loss_scaler=loss_scaler, epoch=epoch, save_best=True)

        log_stats = {**{f'train_{k}': v for k, v in train_stats.items()}, 'epoch': epoch}

        if args.output_dir and misc.is_main_process():
            if log_writer is not None:
                log_writer.flush()
            with open(os.path.join(args.output_dir, "log.txt"), mode="a", encoding="utf-8") as f:
                f.write(json.dumps(log_stats) + "\n")

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time {}'.format(total_time_str))


if __name__ == '__main__':
    args = get_args_parser()
    args = args.parse_args()
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)
