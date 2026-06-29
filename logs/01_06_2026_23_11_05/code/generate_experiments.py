import os

configs_file = "/home/junhee/Sim2Real_Intentions/configs/default.yml"

yaml_template = """
  Sim_Noisy_Moves_SlowBranch_3DResNet_L{L}S{S}_{TYPE}_Train:
    ModelName: "SlowBranch_3DResNet"
    Optimizer : 'AdamW'
    Freeze_Backbone : False
    Mask : True
    RequiredDataKeys: ['depth', 'depth_slow', 'depth_gt', 'id', 'label']
    DataSetName: 'Depth_Recon_Hard'
    ImageSize : [224, 224]
    Layers: [ 64, 128, 256, 512 ]
    LearningRate: 0.0001
    Momentum: 0.9
    WeightDecay: 0.001
    Gaussian : 0.006
    DataAugmentation: False
    Static: False
    DropEllipses: False
    FalsePrevRatio : 0.08
    Seq_Len: 16
    Slow_Seq_Len: {L}
    Slow_Stride: {S}
    TestDataList: ['Sim_Noisy_Moves_Trials_Train']
    ExtraTestList: ['Real_Ego_0219_Data_test','D435_intention_Real_Ego_HCL_jello_test_unfilled','D435_intention_Real_Ego_HCL_small_jello_unfilled','D435_intention_Real_Ego_HCL_campbell_unfilled','D435_intention_Real_Ego_HCL_pringles_unfilled','D435_intention_Real_Ego_HCL_nametag_unfilled','D435_intention_Real_Ego_HCL_ourglove_unfilled','D435_intention_Real_Ego_HCL_multi_objs_unfilled','D435_intention_Real_Ego_HCL_exopoly_unfilled']
"""

sh_template_recon = """#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh || true
conda activate sim2real_v2
export HF_HUB_OFFLINE=1
export TIMM_FROZEN_URLS=1
mkdir -p /home/junhee/Sim2Real_Intentions/tmp
export TMPDIR=/home/junhee/Sim2Real_Intentions/tmp

CUDA_VISIBLE_DEVICES="0,1" python main.py \\
    --configs_path default.yml \\
    --test_name Sim_Noisy_Moves_SlowBranch_3DResNet_L{L}S{S}_Recon_Train \\
    --lstm_len 16 \\
    --epochs 100 \\
    --seed 101 \\
    --batch_size 8 \\
    --test_batch_size 8 \\
    --gpu 0,1 \\
    --num_workers 8 \\
    --default_data_path /mnt/RobustIntentionData230511 \\
    --train_depth_folder depth_stereo_recon \\
    --test_depth_folder depth_recon \\
    --train_continue False
"""

sh_template_ransac = """#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh || true
conda activate sim2real_v2
export HF_HUB_OFFLINE=1
export TIMM_FROZEN_URLS=1
mkdir -p /home/junhee/Sim2Real_Intentions/tmp
export TMPDIR=/home/junhee/Sim2Real_Intentions/tmp

CUDA_VISIBLE_DEVICES="0,1" python main.py \\
    --configs_path default.yml \\
    --test_name Sim_Noisy_Moves_SlowBranch_3DResNet_L{L}S{S}_RANSAC_Train \\
    --lstm_len 16 \\
    --epochs 100 \\
    --seed 101 \\
    --batch_size 8 \\
    --test_batch_size 8 \\
    --gpu 0,1 \\
    --num_workers 8 \\
    --default_data_path /mnt/RobustIntentionData230511 \\
    --train_depth_folder depth_stereo_recon_ransac_20260511_003819_table_norm_apm002_pr045 \\
    --test_depth_folder depth_recon_ransac_20260511_003819_table_norm_apm002_pr045 \\
    --train_continue False
"""

experiments = []

# Experiment 1: Frame fixed (L=8), Stride=2..7
for s in range(2, 8):
    experiments.append((8, s))

# Experiment 2: Stride fixed (S=1), Frame=24, 40, 48, 56
for l in [24, 40, 48, 56]:
    experiments.append((l, 1))

with open(configs_file, "a") as f:
    for l, s in experiments:
        f.write(yaml_template.format(L=l, S=s, TYPE="Recon"))
        f.write(yaml_template.format(L=l, S=s, TYPE="RANSAC"))

for l, s in experiments:
    recon_path = f"/home/junhee/Sim2Real_Intentions/run_train_SlowBranch_3DResNet_L{l}S{s}_Recon.sh"
    ransac_path = f"/home/junhee/Sim2Real_Intentions/run_train_SlowBranch_3DResNet_L{l}S{s}_RANSAC.sh"
    
    with open(recon_path, "w") as f:
        f.write(sh_template_recon.format(L=l, S=s))
    
    with open(ransac_path, "w") as f:
        f.write(sh_template_ransac.format(L=l, S=s))
    
    os.chmod(recon_path, 0o755)
    os.chmod(ransac_path, 0o755)

print("Done generating configs and shell scripts.")
