#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh || source ~/miniconda3/etc/profile.d/conda.sh || true
conda activate sim2real_v2
export HF_HUB_OFFLINE=1
export TIMM_FROZEN_URLS=1
mkdir -p /home/junhee/Sim2Real_Intentions/tmp
export TMPDIR=/home/junhee/Sim2Real_Intentions/tmp

# TRAIN_DEPTH_FOLDER="depth_stereo_recon_ransac"
# TEST_DEPTH_FOLDER="depth_recon_ransac"

# TRAIN_DEPTH_FOLDER="depth_stereo_recon_ransac_20260506_234229_table_norm_apm002_pr04"
# TEST_DEPTH_FOLDER="depth_recon_ransac_20260506_234229_table_norm_apm002_pr04"

# TRAIN_DEPTH_FOLDER="depth_stereo_recon_ransac_20260502_133142_apm02_pr8"
# TEST_DEPTH_FOLDER="depth_recon_ransac_20260502_133142_apm02_pr8"

# TRAIN_DEPTH_FOLDER="depth_stereo_recon_masked_20260425_231813"
# TEST_DEPTH_FOLDER="depth_recon_masked_20260425_231813"

# TRAIN_DEPTH_FOLDER='depth_stereo_recon_ransac_20260430_005437'
# TEST_DEPTH_FOLDER='depth_recon_ransac_20260430_005437'

# TRAIN_DEPTH_FOLDER='depth_stereo_recon_ransac_20260509_150856_table_norm_apm002_pr03'
# TEST_DEPTH_FOLDER='depth_recon_ransac_20260509_150856_table_norm_apm002_pr03'

## vertical table base

# TRAIN_DEPTH_FOLDER='depth_stereo_recon_ransac_20260511_003819_table_norm_apm002_pr045'
# TEST_DEPTH_FOLDER='depth_recon_ransac_20260511_003819_table_norm_apm002_pr045'

# TRAIN_DEPTH_FOLDER='depth_stereo_recon_ransac_20260511_003819_table_norm_apm002_pr030'
# TEST_DEPTH_FOLDER='depth_recon_ransac_20260511_003819_table_norm_apm002_pr030'

TRAIN_DEPTH_FOLDER='depth_stereo_recon_ransac_20260511_003819_table_norm_apm002_pr015'
TEST_DEPTH_FOLDER='depth_recon_ransac_20260511_003819_table_norm_apm002_pr015'

CUDA_VISIBLE_DEVICES="3,4" python main.py \
    --configs_path default.yml \
    --test_name Sim_Noisy_Moves_SlowFast_ReconRansac_Train \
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
    # --load_pretrained_path /home/junhee/Sim2Real_Intentions/logs/17_03_2026_14_38_16/weights/4.pt\
    

