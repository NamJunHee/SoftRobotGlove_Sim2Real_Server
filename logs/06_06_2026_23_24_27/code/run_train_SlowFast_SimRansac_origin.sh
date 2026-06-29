#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh || source ~/miniconda3/etc/profile.d/conda.sh || true
conda activate sim2real_v2
export HF_HUB_OFFLINE=1
export TIMM_FROZEN_URLS=1
mkdir -p /home/junhee/Sim2Real_Intentions/tmp
export TMPDIR=/home/junhee/Sim2Real_Intentions/tmp

CUDA_VISIBLE_DEVICES="3,4" python main.py \
    --configs_path default.yml \
    --test_name Sim_Noisy_Moves_SlowFast_Ransac_Train \
    --lstm_len 16 \
    --epochs 100 \
    --seed 101 \
    --batch_size 8 \
    --test_batch_size 8 \
    --gpu 3,4 \
    --num_workers 16 \
    --default_data_path /mnt/RobustIntentionData230511 \
    --train_continue False \
    --use_ransac_depth

# CUDA_VISIBLE_DEVICES="3,4" python main.py \
#     --configs_path default.yml 
#     --test_name Sim2Real_SlowFast_Train 
#     --lstm_len 16 
#     --epochs 100 
#     --batch_size 4 
#     --gpu 3,4 
#     --num_workers 16 
#     --default_data_path /mnt/RobustIntentionData230511 
#     --train_continue True 
#     --load_pretrained_path /home/junhee/Sim2Real_Intentions/logs/09_03_2026_17_42_06/weights/33.pt 
#     --use_ransac_depth
