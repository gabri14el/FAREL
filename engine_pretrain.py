# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# FAREL pre-training engine.
# References:
# DeiT: https://github.com/facebookresearch/deit
# MAE:  https://github.com/facebookresearch/mae
# --------------------------------------------------------
import math
import sys
from typing import Iterable

import numpy as np
import torch
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, f1_score

import util.misc as misc
import util.lr_sched as lr_sched
from util.bt_sched import cosine_scheduler, exp_scheduler


def train_one_epoch_dual(model: torch.nn.Module,
                         data_loader: Iterable, optimizer: torch.optim.Optimizer,
                         device: torch.device, epoch: int, loss_scaler,
                         log_writer=None,
                         args=None,
                         data_loader_eval_train=None,
                         data_loader_eval_val=None):
    """One FAREL epoch: frequency-weighted reconstruction on both views + redundancy-reduction loss."""
    model.train(True)
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', misc.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = 20

    # optional decay schedule for the redundancy-reduction coefficient
    if args.bt_loss_coef_decay == 'exp':
        bt_coef = exp_scheduler(epoch, args.epochs) * args.bt_loss_coef
    elif args.bt_loss_coef_decay == 'cosine':
        bt_coef = cosine_scheduler(epoch, args.epochs) * args.bt_loss_coef
    else:
        bt_coef = args.bt_loss_coef

    # curriculum for the frequency-weighted reconstruction loss: alpha ramps up over
    # training instead of being applied at full strength from epoch 0.
    # warmup_start defaults to epochs/8 when unset (= 100 for the standard 800-epoch
    # schedule, reproducing the original hardcoded curriculum).
    if args.freq_alpha_curriculum:
        warmup_start = args.freq_curriculum_warmup_start
        if warmup_start is None:
            warmup_start = round(args.epochs / 8)
        freq_loss_alpha = get_alpha(epoch, args.epochs, args.freq_loss_alpha,
                                     warmup_start,
                                     args.freq_curriculum_warmup_end,
                                     args.freq_curriculum_mid_end)
    else:
        freq_loss_alpha = args.freq_loss_alpha

    accum_iter = args.accum_iter
    optimizer.zero_grad()

    if log_writer is not None:
        print('log_dir: {}'.format(log_writer.log_dir))

    return_extras = {}

    projector_dim = int(args.projector.split('-')[-1])
    accum_matrix = torch.zeros((projector_dim, projector_dim), device=device)
    accum_on = torch.tensor(0.0, device=device)
    accum_off = torch.tensor(0.0, device=device)

    model_without_ddp = model.module if args.distributed else model

    for data_iter_step, ((x1, x2), _) in enumerate(metric_logger.log_every(data_loader, print_freq, header)):

        # we use a per iteration (instead of per epoch) lr scheduler
        if data_iter_step % accum_iter == 0:
            lr_sched.adjust_learning_rate(optimizer, data_iter_step / len(data_loader) + epoch, args)

        x1 = x1.to(device, non_blocking=True)
        x2 = x2.to(device, non_blocking=True)

        with torch.cuda.amp.autocast(dtype=torch.bfloat16):
            mae_loss1, mae_loss2, bt_loss, c, on, off = model(
                x1, x2, mask_ratio=args.mask_ratio, mask_ratio2=args.mask_ratio2,
                bt_coef=bt_coef, freq_loss_alpha=freq_loss_alpha,
                bt_global_pooling=args.bt_global_pooling,
                all4one_batch_normalization=args.bt_all4one_batch_normalization)
            loss = mae_loss1 + mae_loss2 + bt_loss

        loss_value = loss.item()

        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            print("mae_loss1: {}, mae_loss2: {}, bt_loss: {}".format(
                mae_loss1.item(), mae_loss2.item(), bt_loss.item()))
            sys.exit(1)

        loss.backward()
        optimizer.step()
        if (data_iter_step + 1) % accum_iter == 0:
            optimizer.zero_grad()

        torch.cuda.synchronize()

        metric_logger.update(loss=loss_value)
        metric_logger.update(mae_loss_1=mae_loss1.item())
        metric_logger.update(mae_loss_2=mae_loss2.item())
        metric_logger.update(bt_loss=bt_loss.item())
        metric_logger.update(bt_coef=bt_coef)
        metric_logger.update(freq_loss_alpha=freq_loss_alpha)

        lr = optimizer.param_groups[0]["lr"]
        metric_logger.update(lr=lr)

        loss_value_reduce = misc.all_reduce_mean(loss_value)
        if log_writer is not None and (data_iter_step + 1) % accum_iter == 0:
            """ We use epoch_1000x as the x-axis in tensorboard.
            This calibrates different curves when batch size changes.
            """
            epoch_1000x = int((data_iter_step / len(data_loader) + epoch) * 1000)
            log_writer.add_scalar('train_loss', loss_value_reduce, epoch_1000x)
            log_writer.add_scalar('lr', lr, epoch_1000x)

        metric_logger.synchronize_between_processes()

        accum_matrix = torch.add(accum_matrix, c)
        accum_on = torch.add(accum_on, on)
        accum_off = torch.add(accum_off, off)

    accum_matrix = accum_matrix.detach().cpu().float().numpy() / (data_iter_step + 1)
    accum_on = accum_on.detach().cpu().float().numpy() / (data_iter_step + 1)
    accum_off = accum_off.detach().cpu().float().numpy() / (data_iter_step + 1)

    metric_logger.update(bt_on_diag=float(accum_on))
    metric_logger.update(bt_off_diag=float(accum_off))

    return_extras['accum_matrix'] = {'value': accum_matrix, 'type': 'txt'}

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)

    if args.knn_eval and misc.get_rank() == 0:
        train_features, train_labels = extract_features(model_without_ddp, data_loader_eval_train, device)
        val_features, val_labels = extract_features(model_without_ddp, data_loader_eval_val, device)

        knn = train_knn_classifier(train_features, train_labels, k=args.knn_k)
        f1, accuracy = evaluate_knn_classifier(knn, val_features, val_labels)
        metric_logger.update(knn_f1_val=f1)
        metric_logger.update(knn_accuracy_val=accuracy)

        rep_eval = evaluate_representation_quality(val_features)
        metric_logger.update(alpha_req=rep_eval["alpha_req"])
        metric_logger.update(alpha_r2=rep_eval["alpha_r2"])
        metric_logger.update(eff_rank=rep_eval["eff_rank_entropy"])
        metric_logger.update(eff_rank_pr=rep_eval["eff_rank_pr"])

        if (epoch + 1) % 100 == 0:
            import umap
            import umap.plot
            val_mapper = umap.UMAP().fit(val_features)
            val_image = umap.plot.points(val_mapper, labels=val_labels)
            return_extras['umap_val_image'] = {'value': val_image, 'type': 'axis'}
            return_extras["eigenspectrum"] = {"value": rep_eval["eigvals"], "type": "txt"}

    print("Averaged stats:", metric_logger)

    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}, return_extras


def get_alpha(epoch, total_epochs, alpha_max, warmup_start=100, warmup_end=120, mid_end=200):
    """Curriculum for the frequency-weighted reconstruction loss.

    alpha_max: final frequency strength (--freq_loss_alpha).
    Phase 1 (epoch < warmup_start): frequency weighting disabled (alpha=0).
    Phase 2a (warmup_start..warmup_end): ramp 0 -> 0.3*alpha_max.
    Phase 2b (warmup_end..mid_end): flat at 0.3*alpha_max.
    Phase 3 (mid_end..total_epochs): ramp 0.3*alpha_max -> alpha_max.
    """
    alpha_mid = 0.3 * alpha_max

    if epoch < warmup_start:
        return 0.0
    elif epoch < warmup_end:
        progress = (epoch - warmup_start) / (warmup_end - warmup_start)
        return alpha_mid * progress
    elif epoch < mid_end:
        return alpha_mid
    else:
        progress = (epoch - mid_end) / (total_epochs - mid_end)
        return alpha_mid + progress * (alpha_max - alpha_mid)


def extract_features(model: torch.nn.Module, data_loader: Iterable, device: torch.device):
    model.eval()
    features = []
    labels = []

    with torch.no_grad():
        for (samples, targets) in data_loader:
            samples = samples.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            feature = model.forward_representations(samples)
            features.append(feature.cpu().numpy())
            labels.append(targets.cpu().numpy())

    features = np.concatenate(features, axis=0)
    labels = np.concatenate(labels, axis=0)

    return features, labels


def train_knn_classifier(features, labels, k: int = 5):
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(features, labels)
    return knn


def evaluate_knn_classifier(knn, features, true_labels):
    pred_labels = knn.predict(features)
    f1 = f1_score(true_labels, pred_labels, average='macro')
    accuracy = accuracy_score(true_labels, pred_labels)
    return f1, accuracy


# --------------------------------------------------------
# alpha-ReQ and Effective Rank evaluation utilities
# --------------------------------------------------------
def compute_alpha_req(eigvals, fit_i0=5, fit_i1=None, eps=1e-12):
    """Fit power law slope on log-log eigenspectrum."""
    eigvals = np.sort(np.clip(eigvals, eps, None))[::-1]
    if fit_i1 is None:
        fit_i1 = min(len(eigvals) // 2, 1000)
    idx = np.arange(1, len(eigvals) + 1)
    fit_mask = (idx >= fit_i0) & (idx <= fit_i1)
    x = np.log(idx[fit_mask])
    y = np.log(eigvals[fit_mask])
    m, b = np.polyfit(x, y, 1)
    alpha = -m
    y_pred = m * x + b
    r2 = 1 - np.sum((y - y_pred) ** 2) / np.sum((y - y.mean()) ** 2)
    return alpha, r2


def compute_effective_rank(eigvals, eps=1e-12):
    """Compute entropy-based effective rank and participation ratio."""
    eigvals = np.clip(eigvals, eps, None)
    p = eigvals / eigvals.sum()
    H = -(p * np.log(p)).sum()
    eff_rank = np.exp(H)
    part_ratio = (eigvals.sum() ** 2) / (np.sum(eigvals ** 2))
    return eff_rank, part_ratio


def evaluate_representation_quality(features):
    """Compute covariance eigenspectrum, alpha-ReQ, and effective rank."""
    features = features - features.mean(axis=0, keepdims=True)
    cov = np.cov(features, rowvar=False)
    eigvals = np.real(np.linalg.eigvalsh(cov))
    alpha, r2 = compute_alpha_req(eigvals)
    eff_rank, part_ratio = compute_effective_rank(eigvals)
    return {
        "alpha_req": alpha,
        "alpha_r2": r2,
        "eff_rank_entropy": eff_rank,
        "eff_rank_pr": part_ratio,
        "eigvals": eigvals,
    }
