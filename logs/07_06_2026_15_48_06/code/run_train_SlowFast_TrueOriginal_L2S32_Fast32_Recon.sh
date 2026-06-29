#!/bin/bash
# SlowFast_DualDepth_TrueOriginal: Facebook ICCV 2019 exact structure
# Fast Branch: 32 frames
# Slow Branch: L2S32 (64-frame window)
# Both pathways use Recon depth

source ~/miniconda3/etc/profile.d/conda.sh || true
conda activate sim2real_v2
export HF_HUB_OFFLINE=1
export TIMM_FROZEN_URLS=1
mkdir -p /home/junhee/Sim2Real_Intentions/tmp
export TMPDIR=/home/junhee/Sim2Real_Intentions/tmp

# Fast Branch (Recon, Fast=32)
TRAIN_DEPTH_FOLDER="depth_stereo_recon"
TEST_DEPTH_FOLDER="depth_recon"

# Slow Branch (Recon, L2S32)
TRAIN_SLOW_DEPTH_FOLDER="depth_stereo_recon"
TEST_SLOW_DEPTH_FOLDER="depth_recon"

CUDA_VISIBLE_DEVICES="1,2" python main.py \
    --configs_path default.yml \
    --test_name Sim_Noisy_Moves_SlowFast_TrueOriginal_L2S32_Fast32_Train \
    --lstm_len 32 \
    --epochs 100 \
    --seed 101 \
    --batch_size 16 \
    --test_batch_size 16 \
    --gpu 1,2 \
    --num_workers 32 \
    --default_data_path /mnt/RobustIntentionData230511 \
    --train_depth_folder $TRAIN_DEPTH_FOLDER \
    --test_depth_folder $TEST_DEPTH_FOLDER \
    --train_slow_depth_folder $TRAIN_SLOW_DEPTH_FOLDER \
    --test_slow_depth_folder $TEST_SLOW_DEPTH_FOLDER \
    --train_continue False
