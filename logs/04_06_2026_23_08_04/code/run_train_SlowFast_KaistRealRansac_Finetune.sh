#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh || source ~/miniconda3/etc/profile.d/conda.sh || true
conda activate sim2real_v2
export HF_HUB_OFFLINE=1
export TIMM_FROZEN_URLS=1
mkdir -p /home/junhee/Sim2Real_Intentions/tmp
export TMPDIR=/home/junhee/Sim2Real_Intentions/tmp

TRAIN_DEPTH_FOLDER="depth_recon_ransac_20260506_234229_table_norm_apm002_pr04"
TEST_DEPTH_FOLDER="depth_recon_ransac_20260506_234229_table_norm_apm002_pr04"

CUDA_VISIBLE_DEVICES="3,4" python main.py \
    --configs_path default.yml \
    --test_name Sim2Real_SlowFast_Train_KaistRealRansac_Finetune \
    --lstm_len 16 \
    --epochs 20 \
    --seed 101 \
    --batch_size 16 \
    --test_batch_size 16 \
    --gpu 3,4 \
    --num_workers 8 \
    --default_data_path /mnt/RobustIntentionData230511 \
    --train_continue True \
    --load_pretrained_path /home/junhee/Sim2Real_Intentions/logs/07_05_2026_03_00_24/weights/3.pt\
    --use_ransac_depth \
    --train_depth_folder $TRAIN_DEPTH_FOLDER \
    --test_depth_folder $TEST_DEPTH_FOLDER
