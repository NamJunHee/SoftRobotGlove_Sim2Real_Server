#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh || source ~/miniconda3/etc/profile.d/conda.sh || true
conda activate sim2real_v2
export HF_HUB_OFFLINE=1
export TIMM_FROZEN_URLS=1
mkdir -p /home/junhee/Sim2Real_Intentions/tmp
export TMPDIR=/home/junhee/Sim2Real_Intentions/tmp

TRAIN_DEPTH_FOLDER="depth_recon_ransac"
TEST_DEPTH_FOLDER="depth_recon_ransac"

CUDA_VISIBLE_DEVICES="4" python main.py \
    --configs_path default.yml \
    --test_name Sim2Real_SlowFast_Train_KaistRealRansac_Finetune \
    --lstm_len 16 \
    --epochs 100 \
    --seed 101 \
    --batch_size 8 \
    --test_batch_size 8 \
    --gpu 4 \
    --num_workers 32 \
    --default_data_path /mnt/RobustIntentionData230511 \
    --train_continue True \
    --load_pretrained_path /home/junhee/Sim2Real_Intentions/logs/27_03_2026_00_21_09/weights/21.pt\
    --use_ransac_depth \
    --train_depth_folder $TRAIN_DEPTH_FOLDER \
    --test_depth_folder $TEST_DEPTH_FOLDER
