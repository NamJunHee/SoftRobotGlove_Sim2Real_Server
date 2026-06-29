#!/bin/bash
# SlowFast_ResNet50_TrueOriginal: Facebook ICCV 2019 Exact Architecture (ResNet-50)
# Uses Bottleneck blocks [3, 4, 6, 3] and strict lateral fusion timings
# Fast Branch: 16 frames (stride 1)
# Slow Branch: L8S8 (64-frame window)
# Both pathways use RANSAC depth (baseline setup)

source ~/miniconda3/etc/profile.d/conda.sh || true
conda activate sim2real_v2
export HF_HUB_OFFLINE=1
export TIMM_FROZEN_URLS=1
mkdir -p /home/junhee/Sim2Real_Intentions/tmp
export TMPDIR=/home/junhee/Sim2Real_Intentions/tmp

# Fast Branch (RANSAC)
TRAIN_DEPTH_FOLDER="depth_stereo_recon_ransac_20260511_003819_table_norm_apm002_pr045"
TEST_DEPTH_FOLDER="depth_recon_ransac_20260511_003819_table_norm_apm002_pr045"

# Slow Branch (RANSAC, L8S8)
TRAIN_SLOW_DEPTH_FOLDER="depth_stereo_recon_ransac_20260511_003819_table_norm_apm002_pr045"
TEST_SLOW_DEPTH_FOLDER="depth_recon_ransac_20260511_003819_table_norm_apm002_pr045"

CUDA_VISIBLE_DEVICES="3,4" python main.py \
    --configs_path default.yml \
    --test_name Sim_Noisy_Moves_SlowFast_ResNet50_TrueOriginal_L8S8_Train \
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
