#!/bin/bash
# ============================================================
# VIDEONet + Slow-stride Data (RANSAC 방식)
#   · 모델 : VIDEONet (구조 변경 없음)
#   · 입력 : depth_slow  (Slow_Seq_Len=8, Slow_Stride=8)
#            data_process(Depth_Recon_Hard)의 slow-stride 프레임
#   · Depth : RANSAC table-relative normalization depth
# ============================================================

source ~/miniconda3/etc/profile.d/conda.sh || true
conda activate sim2real_v2

export HF_HUB_OFFLINE=1
export TIMM_FROZEN_URLS=1
mkdir -p /home/junhee/Sim2Real_Intentions/tmp
export TMPDIR=/home/junhee/Sim2Real_Intentions/tmp

# 사용할 RANSAC depth 폴더 선택 (SlowFast RANSAC 실험과 동일한 폴더 사용)
TRAIN_DEPTH_FOLDER='depth_stereo_recon_ransac_20260511_003819_table_norm_apm002_pr045'
TEST_DEPTH_FOLDER='depth_recon_ransac_20260511_003819_table_norm_apm002_pr045'

# TRAIN_DEPTH_FOLDER='depth_stereo_recon_ransac_20260511_003819_table_norm_apm002_pr030'
# TEST_DEPTH_FOLDER='depth_recon_ransac_20260511_003819_table_norm_apm002_pr030'

# TRAIN_DEPTH_FOLDER='depth_stereo_recon_ransac_20260511_003819_table_norm_apm002_pr015'
# TEST_DEPTH_FOLDER='depth_recon_ransac_20260511_003819_table_norm_apm002_pr015'

CUDA_VISIBLE_DEVICES="3,4" python main.py \
    --configs_path default.yml \
    --test_name Sim_Noisy_Moves_VIDEONet_SlowData_ReconRansac_Train \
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
    --train_continue False \
