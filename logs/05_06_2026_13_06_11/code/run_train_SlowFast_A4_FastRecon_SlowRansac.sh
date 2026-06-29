#!/bin/bash
# SlowFast_DualDepth_A4: Paper-faithful SlowFast (alpha=4)
# Variant 2: Fast=Recon, Slow=Ransac (key experiment)
#
# alpha=4 design:
#   Fast: 16 frames, stride=1  -> 16-frame temporal window (Recon - fine geometry)
#   Slow:  4 frames, stride=4  -> 4x4=16-frame temporal window (Ransac - domain-invariant)
#   T_fast / T_slow = 16 / 4 = 4 = alpha  (paper faithful)
#
# Hypothesis: lateral connections propagate Recon's geometric detail into
# Ransac's domain-invariant representation at every stage.
source ~/miniconda3/etc/profile.d/conda.sh || true
conda activate sim2real_v2
export HF_HUB_OFFLINE=1
export TIMM_FROZEN_URLS=1
mkdir -p /home/junhee/Sim2Real_Intentions/tmp
export TMPDIR=/home/junhee/Sim2Real_Intentions/tmp

# Fast Branch (Recon - dense geometric detail)
TRAIN_DEPTH_FOLDER="depth_stereo_recon"
TEST_DEPTH_FOLDER="depth_recon"

# Slow Branch (Ransac - domain-invariant, Slow_Seq_Len=4, Slow_Stride=4)
TRAIN_SLOW_DEPTH_FOLDER="depth_stereo_recon_ransac_20260511_003819_table_norm_apm002_pr045"
TEST_SLOW_DEPTH_FOLDER="depth_recon_ransac_20260511_003819_table_norm_apm002_pr045"

CUDA_VISIBLE_DEVICES="1,2" python main.py \
    --configs_path default.yml \
    --test_name Sim_Noisy_Moves_SlowFast_A4_FastRecon_SlowRansac_Train \
    --lstm_len 16 \
    --epochs 100 \
    --seed 101 \
    --batch_size 16 \
    --test_batch_size 16 \
    --gpu 1,2 \
    --num_workers 8 \
    --default_data_path /mnt/RobustIntentionData230511 \
    --train_depth_folder $TRAIN_DEPTH_FOLDER \
    --test_depth_folder $TEST_DEPTH_FOLDER \
    --train_slow_depth_folder $TRAIN_SLOW_DEPTH_FOLDER \
    --test_slow_depth_folder $TEST_SLOW_DEPTH_FOLDER \
    --train_continue False
