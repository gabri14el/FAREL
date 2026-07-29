#!/bin/bash

# Example multi-node SLURM launcher for FAREL pre-training (ViT-B/16, iNaturalist-GVS,
# learnable frequency bands), adapted from the original research repo's
# equivalent launch script to this clean repo's `main_pretrain.py` CLI.
#
# Edit the #SBATCH block, the container/module lines, and the paths below to match
# your cluster before submitting with `sbatch slurm/farel_vitb_inat_learnable.sh`.

#SBATCH --account=<account>
#SBATCH --qos=<qos>
#SBATCH --job-name=farel_vitb_inat
#SBATCH --output=output_dir/farel_vitb_inat/job_%j.out
#SBATCH --error=output_dir/farel_vitb_inat/job_%j.err
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=80
#SBATCH --time=48:00:00
#SBATCH --gres=gpu:4

export SLURM_CPU_BIND=none
export SRUN_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK}

# Uncomment / adapt if your cluster provides FAREL's dependencies via a module or
# container instead of a plain conda/venv environment on $PATH.
# module load singularity
# CONTAINER="singularity exec --nv -B /path/to/project --pwd /path/to/FAREL_CLEAN /path/to/farel.sif"
CONTAINER=""

echo "START TIME: $(date)"

export GPUS_PER_NODE=4
export NNODES=$SLURM_NNODES

# so processes know who to talk to
export MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
export MASTER_PORT=43304
export NCCL_ASYNC_ERROR_HANDLING=1

# srun error handling:
# --wait=60: wait 60 sec after the first task terminates before terminating all remaining tasks
# --kill-on-bad-exit=1: terminate a step if any task exits with a non-zero exit code
SRUN_ARGS=" \
    --wait=60 \
    --kill-on-bad-exit=1 \
    "

DATA_PATH=/path/to/iNaturalist-GVS
KNN_DATASET=/path/to/labeled_eval_dataset
OUTPUT_DIR=./output_dir/farel_vitb_inat

mkdir -p "$OUTPUT_DIR"

echo $SLURMD_NODENAME
echo $MASTER_ADDR
echo $MASTER_PORT
echo $(hostname)
echo "START TIME: $(date)"

srun $SRUN_ARGS --jobid $SLURM_JOBID $CONTAINER python -u -m torch.distributed.run \
    --nproc_per_node $GPUS_PER_NODE \
    --nnodes $NNODES \
    --rdzv_endpoint $MASTER_ADDR:$MASTER_PORT \
    --rdzv_backend c10d \
    --max_restarts 0 \
    --role $SLURMD_NODENAME \
    --tee 3 \
    main_pretrain.py \
    --model farel_vit_base_patch16 \
    --data_path $DATA_PATH \
    --output_dir $OUTPUT_DIR \
    --log_dir $OUTPUT_DIR \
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
    --knn_eval \
    --knn_dataset $KNN_DATASET
    # --resume $OUTPUT_DIR/checkpoint-99.pth
