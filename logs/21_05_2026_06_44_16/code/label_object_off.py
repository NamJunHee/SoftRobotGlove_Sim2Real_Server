# Used for creating binary label for which the object is on or off from the table.
import pandas as pd
import numpy as np
import os
# Rule : 
# Object is off from table starting from 'end of grasp'
# ending at 'beginning of release'

label_paths = [
                # "intention_data_noisy_trials/1_trials",
                #  "intention_data_noisy_trials/2_trials",
                #  "intention_data_noisy_trials/3_trials",
                #  "intention_data_noisy_trials/4_trials",
                #  "intention_data_noisy_trials/6_trials",
                #  "intention_data_noisy_trials/7_trials",
                #  "intention_data_noisy_trials/8_trials_gloves",
                #  "intention_data_noisy_trials/9_trials_gloves",
                #  "intention_data_noisy_trials/2025-11-11_11-44-20",
                #  "intention_data_noisy_trials/2025-11-11_18-32-32",
                #  "intention_data_noisy_trials/2025-11-11_20-31-21",
                #  "intention_data_noisy_trials/2025-11-12_02-12-25",
                #  "intention_data_noisy_trials/2025-11-12_09-07-34",
                #  "intention_data_noisy_trials/2025-11-12_23-56-48",
                #  "intention_data_noisy_trials/2025-11-18_20-03-58_large1",
                #  "intention_data_noisy_trials/2025-11-19_12-24-24_large2",
                #  "intention_data_noisy_trials/5_trials",
                #  "intention_data_noisy_trials/10_trials_gloves",
                #  "intention_data_noisy_trials/2025-11-12_16-11-09",
                #  "intention_data_noisy_trials/2025-11-13_12-32-44",
                #  "intention_data_noisy_trials/2025-11-19_20-58-53_large3",
                 "intention_data_noisy_trials/13_trials_gloves",
                #  "intention_data_noisy_trials/2025-11-20_21-43-18_large4",
                #  "intention_data_noisy_trials/2025-11-21_15-08-46_large5",
                #  "intention_data_noisy_trials/2025-11-22_00-14-49_large6",
                 ]

# label_paths = ["/mnt/RobustIntentionData230511/real_intention_data/single_obj/jello/ego_view/HCL_unfilled/24_06_2024_12_01_58/label.txt",
#                  "/mnt/RobustIntentionData230511/real_intention_data/single_obj/jello/ego_view/HCL_unfilled/24_06_2024_12_04_35/label.txt",
#                  "/mnt/RobustIntentionData230511/real_intention_data/single_obj/jello/ego_view/HCL_unfilled/24_06_2024_12_06_27/label.txt",
#                  "/mnt/RobustIntentionData230511/real_intention_data/single_obj/jello/ego_view/HCL_unfilled/24_06_2024_12_11_34/label.txt",
#                  "/mnt/RobustIntentionData230511/real_intention_data/single_obj/jello/ego_view/HCL_unfilled/24_06_2024_12_13_08/label.txt",
#                  "/mnt/RobustIntentionData230511/real_intention_data/single_obj/jello/ego_view/HCL_unfilled/24_06_2024_12_15_02/label.txt",
#                  "/mnt/RobustIntentionData230511/real_intention_data/single_obj/small_jello/ego_view/HCL_unfilled/24_06_2024_12_28_22/label.txt",
#                  "/mnt/RobustIntentionData230511/real_intention_data/single_obj/small_jello/ego_view/HCL_unfilled/24_06_2024_12_29_47/label.txt",
#                  "/mnt/RobustIntentionData230511/real_intention_data/single_obj/campbell/ego_view/HCL_unfilled/24_06_2024_12_20_10/label.txt",
#                  "/mnt/RobustIntentionData230511/real_intention_data/single_obj/campbell/ego_view/HCL_unfilled/24_06_2024_12_21_42/label.txt",
#                  "/mnt/RobustIntentionData230511/real_intention_data/single_obj/pringles/ego_view/HCL_unfilled/24_06_2024_12_24_22/label.txt",
#                  "/mnt/RobustIntentionData230511/real_intention_data/single_obj/pringles/ego_view/HCL_unfilled/24_06_2024_12_26_20/label.txt",
#                  "/mnt/RobustIntentionData230511/real_intention_data/multi_objs/multi_objs/ego_view/HCL_unfilled/24_06_2024_12_34_24/label.txt",
#                  "/mnt/RobustIntentionData230511/real_intention_data/multi_objs/multi_objs/ego_view/HCL_unfilled/24_06_2024_12_35_48/label.txt",
#                  "/mnt/RobustIntentionData230511/real_intention_data/gloves/exo_poly/ego_view/HCL_unfilled/24_06_2024_12_44_21/label.txt",
#                  "/mnt/RobustIntentionData230511/real_intention_data/gloves/exo_poly/ego_view/HCL_unfilled/24_06_2024_12_45_38/label.txt",
#                  "/mnt/RobustIntentionData230511/real_intention_data/gloves/name_tag/ego_view/HCL_unfilled/24_06_2024_12_50_03/label.txt",
#                  "/mnt/RobustIntentionData230511/real_intention_data/gloves/name_tag/ego_view/HCL_unfilled/24_06_2024_12_51_34/label.txt",
#                  "/mnt/RobustIntentionData230511/real_intention_data/gloves/our_glove/ego_view/HCL_unfilled/24_06_2024_12_57_04/label.txt",
#                  "/mnt/RobustIntentionData230511/real_intention_data/gloves/our_glove/ego_view/HCL_unfilled/24_06_2024_12_58_27/label.txt"]

for label_path in label_paths :
    # label_path = label_path.replace('/mnt/RobustIntentionData230511/', '/home/hochang/data/RobustIntentionData230511/')
    label_path = os.path.join('/mnt/RobustIntentionData230511', label_path, 'label.txt')
    df = pd.read_csv(label_path, sep=r"\s+|,|\t", engine="python",
                    header=None, names=["img_num", "intention"])

    df["intention"] = pd.to_numeric(df["intention"], errors="coerce").fillna(-1).astype(int)
    # print(df)

    # === 2. Determine when the object is off the table ===
    # Rule:
    #   - The object is lifted OFF the table from the *end of a Grasp (1)* 
    #     until the *beginning of a Release (2)*.

    df = df.sort_values("img_num").reset_index(drop=True)
    off_table = np.zeros(len(df), dtype=int)

    in_air = False
    prev_intent = None

    for i, intent in enumerate(df["intention"]):
        # If the previous frame was grasping (1) and now intention changes → lift begins
        if prev_intent == 1 and intent != 1 and not in_air:
            in_air = True
        # When release (2) starts → object back on table
        if intent == 2 and in_air:
            in_air = False
        off_table[i] = 1 if in_air else 0
        prev_intent = intent

    # === 3. Combine and save result ===
    output = pd.DataFrame({
        0: df["img_num"].astype(int),
        1: off_table.astype(int)
    })

    out_path = label_path.replace('label.txt', 'off_table.txt')
    output.to_csv(out_path, sep="\t", header=False, index=False)

    print("✅ off_table.txt created successfully.")
    # print(output.head(100))