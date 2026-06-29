#!/bin/bash
# ============================================================
# SlowBranch_3DResNet + Slow-stride Data (RANSAC)
#   · 모델 : SlowFast Slow Branch 단독 (3D ResNet-18 + 1D TCN)
#            Fast Branch 없음 — 3D Conv로 공간+시간 동시 인코딩
#   · 입력 : depth_slow (Slow_Seq_Len=8, Slow_Stride=8)
#   · Depth: RANSAC table-relative normalization depth
#   · 목적 : "3D 시공간 인코딩 + RANSAC → 성능 향상" 가설 직접 검증
#            SlowFast 없이 Slow Branch만으로 RANSAC > Recon 재현 목표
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
    --test_name Sim_Noisy_Moves_SlowBranch_3DResNet_ReconRansac_Train \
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
