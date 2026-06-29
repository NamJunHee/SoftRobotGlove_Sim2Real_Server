#!/bin/bash
# Set depth folder names (can be overridden by arguments)
# Usage: ./run_train_ransac_sim.sh [TRAIN_DEPTH_FOLDER] [TEST_DEPTH_FOLDER]
# TRAIN_DEPTH_FOLDER="depth_stereo_recon_ransac"
# TEST_DEPTH_FOLDER="depth_recon_ransac"

CUDA_VISIBLE_DEVICES="3,4" python main.py \
    --gpu 3,4 \
    --batch_size 16 \
    --log_location ./logs/ \
    --test_batch_size 16 \
    --num_workers 32 \
    --configs_path default.yml \
    --epochs 100 \
    --test_plot True \
    --test_plot_epoch 1 \
    --test_name Sim_Noisy_Moves_Trial_Full_EgoView_UNetTCN_Full_Seq_Depth_Temporal_UNetTCN_Freeze \
    --lstm_len 16 \
    --default_data_path /mnt/RobustIntentionData230511 \
    --train_continue True \
    --load_pretrained_path /home/hochang/workspace/Sim2Real_Intentions/logs/22_11_2025_01_34_04/weights/6.pt \
    --interpret False \
    --interpret_type lime
   
