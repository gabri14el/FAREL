#!/bin/bash
set -euo pipefail

# Local (no SLURM) example: single-node, multi-GPU FAREL pre-training,
# ViT-B/16 with learnable frequency bands. Same hyperparameters as
# slurm/farel_vitb_inat_learnable.sh, for running directly on a workstation
# or a single interactive cluster node.
#
# Usage:
#   ./examples/farel_vitb_inat_learnable_local.sh /path/to/iNaturalist-GVS /path/to/labeled_eval_dataset

NPROC_PER_NODE=${NPROC_PER_NODE:-4}

DATA_PATH=${1:?Usage: $0 <data_path> [knn_dataset]}
KNN_DATASET=${2:-}
OUTPUT_DIR=./output_dir/farel_vitb_inat

mkdir -p "$OUTPUT_DIR"

KNN_ARGS=()
if [ -n "$KNN_DATASET" ]; then
    KNN_ARGS=(--knn_eval --knn_dataset "$KNN_DATASET")
fi

torchrun --nproc_per_node "$NPROC_PER_NODE" main_pretrain.py \
    --model farel_vit_base_patch16 \
    --data_path "$DATA_PATH" \
    --output_dir "$OUTPUT_DIR" \
    --log_dir "$OUTPUT_DIR" \
    --batch_size 256 \
    --epochs 800 \
    --warmup_epochs 40 \
    --mask_ratio 0.75 \
    --blr 1.5e-4 \
    --weight_decay 0.05 \
    --num_workers 12 \
    --checkpoint_interval 100 \
    --freq_loss_alpha 0.3 \
    --freq_bins 5 \
    --freq_weights_learnable \
    --freq_min_weight 0.6 \
    --freq_max_weight 1.2 \
    --projector 1024-1024-1024 \
    --lambd 0.5 \
    --bt_loss_coef 0.1 \
    ${KNN_ARGS[@]+"${KNN_ARGS[@]}"}
    # --resume "$OUTPUT_DIR/checkpoint-99.pth"
