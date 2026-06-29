#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh || source ~/miniconda3/etc/profile.d/conda.sh || true
conda activate sim2real_v2
export HF_HUB_OFFLINE=1
export TIMM_FROZEN_URLS=1
mkdir -p /home/junhee/Sim2Real_Intentions/tmp
export TMPDIR=/home/junhee/Sim2Real_Intentions/tmp

TRAIN_DEPTH_FOLDER="depth_stereo_recon"
TEST_DEPTH_FOLDER="depth_recon"

CUDA_VISIBLE_DEVICES="1,2" python main.py \
    --configs_path default.yml \
    --test_name Sim_Noisy_Moves_SlowFast_Recon_Train_UNetTCN_SlowFast_Cls_new_01 \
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
    --train_continue False \
    # --load_pretrained_path /home/junhee/Sim2Real_Intentions/logs/17_03_2026_14_38_16/weights/4.pt\
    

