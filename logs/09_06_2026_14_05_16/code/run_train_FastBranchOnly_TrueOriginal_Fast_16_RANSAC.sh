#!/bin/bash
# Ablation: SlowFast_FastBranchOnly_TrueOriginal
# TrueOriginal architecture (ICCV 2019) BUT Fast branch ONLY
# No lateral connections, no Slow branch.
# Fast Branch: Fast_16
# Uses RANSAC depth (baseline setup)

source ~/miniconda3/etc/profile.d/conda.sh || true
conda activate sim2real_v2
export HF_HUB_OFFLINE=1
export TIMM_FROZEN_URLS=1
mkdir -p /home/junhee/Sim2Real_Intentions/tmp
export TMPDIR=/home/junhee/Sim2Real_Intentions/tmp

# Fast Branch (RANSAC, Fast_16)
TRAIN_DEPTH_FOLDER="depth_stereo_recon_ransac_20260511_003819_table_norm_apm002_pr045"
TEST_DEPTH_FOLDER="depth_recon_ransac_20260511_003819_table_norm_apm002_pr045"

# Slow Branch (Ignored by model, but required by dataset loader)
TRAIN_SLOW_DEPTH_FOLDER="depth_stereo_recon_ransac_20260511_003819_table_norm_apm002_pr045"
TEST_SLOW_DEPTH_FOLDER="depth_recon_ransac_20260511_003819_table_norm_apm002_pr045"

CUDA_VISIBLE_DEVICES="1,2" python main.py \
    --configs_path default.yml \
    --test_name Sim_Noisy_Moves_FastBranchOnly_TrueOriginal_Fast_16_Train \
    --lstm_len 16 \
    --epochs 100 \
    --seed 101 \
    --batch_size 16 \
    --test_batch_size 16 \
    --gpu 1,2 \
    --num_workers 16 \
    --default_data_path /mnt/RobustIntentionData230511 \
    --train_depth_folder $TRAIN_DEPTH_FOLDER \
    --test_depth_folder $TEST_DEPTH_FOLDER \
    --train_slow_depth_folder $TRAIN_SLOW_DEPTH_FOLDER \
    --test_slow_depth_folder $TEST_SLOW_DEPTH_FOLDER \
    --train_continue False
