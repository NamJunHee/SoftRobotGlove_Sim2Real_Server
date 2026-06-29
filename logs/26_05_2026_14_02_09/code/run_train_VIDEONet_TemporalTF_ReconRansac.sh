#!/bin/bash
# ============================================================
# VIDEONet_TemporalTF + Slow-stride Data (RANSAC)
#   · 모델 : ResNet18 + Temporal Transformer Encoder (MHSA)
#            LSTM 대신 Self-Attention → 8 slow frame 전체 균등 처리
#            gradient vanishing 없음
#   · 입력 : depth_slow  (Slow_Seq_Len=8, Slow_Stride=8)
#   · Depth: RANSAC table-relative normalization depth
#   · 목적 : 장거리 temporal 분석 모델에서 RANSAC 효과 입증
# ============================================================

source ~/miniconda3/etc/profile.d/conda.sh || true
conda activate sim2real_v2

export HF_HUB_OFFLINE=1
export TIMM_FROZEN_URLS=1
mkdir -p /home/junhee/Sim2Real_Intentions/tmp
export TMPDIR=/home/junhee/Sim2Real_Intentions/tmp

TRAIN_DEPTH_FOLDER='depth_stereo_recon_ransac_20260511_003819_table_norm_apm002_pr045'
TEST_DEPTH_FOLDER='depth_recon_ransac_20260511_003819_table_norm_apm002_pr045'

CUDA_VISIBLE_DEVICES="3,4" python main.py \
    --configs_path default.yml \
    --test_name Sim_Noisy_Moves_VIDEONet_TemporalTF_ReconRansac_Train \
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
