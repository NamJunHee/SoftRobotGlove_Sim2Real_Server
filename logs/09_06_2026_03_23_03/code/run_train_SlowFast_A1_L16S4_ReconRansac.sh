#!/bin/bash
# SlowFast_DualDepth_A1: Original SlowFast architecture with alpha=1
# Variant: Fast=16 frames, Slow=L16S4 (64-frame window)
#
# alpha=1 design:
#   Fast: 16 frames, stride=1  -> 16-frame temporal window
#   Slow: 16 frames, stride=4  -> 16x4=64-frame temporal window
#   T_fast / T_slow = 16 / 16 = 1 = alpha
source ~/miniconda3/etc/profile.d/conda.sh || true
conda activate sim2real_v2
export HF_HUB_OFFLINE=1
export TIMM_FROZEN_URLS=1
mkdir -p /home/junhee/Sim2Real_Intentions/tmp
export TMPDIR=/home/junhee/Sim2Real_Intentions/tmp

# Fast Branch
TRAIN_DEPTH_FOLDER="depth_stereo_recon_ransac_20260511_003819_table_norm_apm002_pr045"
TEST_DEPTH_FOLDER="depth_recon_ransac_20260511_003819_table_norm_apm002_pr045"

# Slow Branch (L16S4)
TRAIN_SLOW_DEPTH_FOLDER="depth_stereo_recon_ransac_20260511_003819_table_norm_apm002_pr045"
TEST_SLOW_DEPTH_FOLDER="depth_recon_ransac_20260511_003819_table_norm_apm002_pr045"

CUDA_VISIBLE_DEVICES="3,4" python main.py \
    --configs_path default.yml \
    --test_name Sim_Noisy_Moves_SlowFast_L16S4_ReconRansac_Train \
    --lstm_len 16 \
    --epochs 100 \
    --seed 101 \
    --batch_size 16 \
    --test_batch_size 16 \
    --gpu 3,4 \
    --num_workers 8 \
    --default_data_path /mnt/RobustIntentionData230511 \
    --train_depth_folder $TRAIN_DEPTH_FOLDER \
    --test_depth_folder $TEST_DEPTH_FOLDER \
    --train_slow_depth_folder $TRAIN_SLOW_DEPTH_FOLDER \
    --test_slow_depth_folder $TEST_SLOW_DEPTH_FOLDER \
    --train_continue False
