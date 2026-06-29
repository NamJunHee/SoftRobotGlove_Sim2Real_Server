import os, sys
import pandas as pd
import re

def f1_scores(log_path, cases_of_interest=None):
    log = open(log_path, 'r')
    prev_epoch = 1
    cur_epoch = 1
    best_epoch = 0
    f1_score_total_list = []
    f1_score_dic = {}

    for line in log:
        # Keeping track of the training epochs
        epoch_num_ind = line.find('Testing : Epoch ')
        
        if epoch_num_ind != -1 :
            prev_epoch = cur_epoch
            cur_epoch = int(line[epoch_num_ind+len('Testing : Epoch '):line.find(' =')])

            if cur_epoch != prev_epoch :
                f1_score_total_list.append(f1_score_dic)
                f1_score_dic = {}

        dataset_name_ind = line.find('Test Set : ')
        if dataset_name_ind != -1 : 
            dataset_name = line[dataset_name_ind+len('Test Set : '):line.find('\n')].strip()

        f1_score_ind = line.find('F-1 Score per class : ')

        if f1_score_ind != -1 :
            scores = line[line.find('['):line.find(']')+1]
            scores = scores.replace('nan', '0.0') # Dealing with 'nan' in the log string
            floats = re.findall(r'-?(?:\d+(?:\.\d*)?|\.\d+)', scores)
            f1_score = [float(num) for num in floats]

            if cases_of_interest != None : 
                if dataset_name in cases_of_interest :
                    f1_score_dic[dataset_name] = f1_score
            else :
                f1_score_dic[dataset_name] = f1_score
            
    # Adding the last f1_scores
    f1_score_total_list.append(f1_score_dic)

    return f1_score_total_list

def best_epoch(f1_score_list):
    best_neutral = 0
    best_grasp = 0
    best_release = 0
    best_average = 0

    best_neutral_ind = 0
    best_grasp_ind = 0
    best_release_ind = 0
    best_average_ind  = 0

    num_keys = 0

    for ind, f1_scores in enumerate(f1_score_list) :
        neutral_score_sum = 0
        grasp_score_sum = 0
        release_score_sum = 0

        keys = list(f1_scores.keys())
        
        if ind == 0:
            num_keys = len(keys)

        # To ensure that all f1_scores have same number of dataset_names
        # Since most logs will contain not finished jobs
        if num_keys != len(keys):
            continue    
        
        for key in keys :
            if key == 'Topview_Valid' or key == 'RealHand_Train_New_Labeling':
                continue
            neutral_score_sum += f1_scores[key][0]
            grasp_score_sum += f1_scores[key][1]
            release_score_sum += f1_scores[key][2]
        
        # average = [neutral_score_sum/(len(keys)-1), grasp_score_sum/(len(keys)-1), release_score_sum/(len(keys)-1)]
        average = [neutral_score_sum/(len(keys)), grasp_score_sum/(len(keys)), release_score_sum/(len(keys))]

        if average[0] > best_neutral :
            best_neutral = average[0]
            best_neutral_ind = ind
        if average[1] > best_grasp :
            best_grasp = average[1]
            best_grasp_ind = ind
        if average[2] > best_release : 
            best_release = average[2]
            best_release_ind = ind
        if sum(average) > best_average :
            best_average = sum(average)
            best_average_ind = ind
        
    return {'best neutral':best_neutral_ind, 'best grasp' : best_grasp_ind, 
            'best release':best_release_ind, 'best average' : best_average_ind}

if __name__ == '__main__':

    # log_path = "/home/junhee/Sim2Real_Intentions/logs/27_03_2026_00_21_09/logs.txt"
    # log_path = "/home/junhee/sim2real_original/Sim2Real_Intentions/logs/27_03_2026_00_21_14/logs.txt"
    # log_path = "/home/junhee/Sim2Real_Intentions/logs/2025_11_25_12_12_30/logs.txt"
    # log_path = "/home/junhee/sim2real_original/Sim2Real_Intentions/logs/28_03_2026_10_19_29/logs.txt"

    # log_path = "/home/junhee/Sim2Real_Intentions/logs/2025_11_25_12_12_30_0401/log.txt"
    # log_path = "/home/junhee/Sim2Real_Intentions/logs/02_04_2026_19_35_23/logs.txt"

    # log_path = "/home/junhee/Sim2Real_Intentions/logs/06_04_2026_03_36_19/logs.txt"
    # log_path = "/home/junhee/sim2real_original/Sim2Real_Intentions/logs/04_04_2026_23_48_21/logs.txt"

    # log_path = "/home/junhee/Sim2Real_Intentions/logs/2025_11_25_12_12_30_0402/log.txt"
    log_path  = "/home/junhee/sim2real_original/Sim2Real_Intentions/logs/26_04_2026_12_28_01/logs.txt"

    ## Real Trained & Real Tested    
    ## Unfilled
    cases_of_interest = [
                        'Sim_Noisy_Moves_Trials_Train',
                        'Real_Ego_0219_Data_Test',
                        'D435_intention_Real_Ego_HCL_jello_test_unfilled', 
                        'D435_intention_Real_Ego_HCL_exopoly_unfilled',
                        'D435_intention_Real_Ego_HCL_nametag_unfilled', 
                        'D435_intention_Real_Ego_HCL_ourglove_unfilled',
                        'D435_intention_Real_Ego_HCL_small_jello_unfilled',
                        'D435_intention_Real_Ego_HCL_campbell_unfilled',
                        'D435_intention_Real_Ego_HCL_pringles_unfilled',
                        'D435_intention_Real_Ego_HCL_multi_objs_unfilled'
                        ]

    ## Filled
    # cases_of_interest = [
    #                     'D435_intention_Real_Ego_HCL_jello_filled', 
    #                     'D435_intention_Real_Ego_HCL_jello_test_filled',
    #                     'D435_intention_Real_Ego_HCL_exopoly_filled',
    #                     'D435_intention_Real_Ego_HCL_nametag_filled', 
    #                     'D435_intention_Real_Ego_HCL_ourglove_filled',
    #                     'D435_intention_Real_Ego_HCL_small_jello_filled',
    #                     'D435_intention_Real_Ego_HCL_campbell_filled',
    #                     'D435_intention_Real_Ego_HCL_pringles_filled',
    #                     'D435_intention_Real_Ego_HCL_multi_objs_filled'
    #                     ]

    ## For Sim Trained & Real Tested 
    ## Unfilled    
    # cases_of_interest = [
    #                     'Sim_Noisy_Moves_Trials_Train',
    #                     'Sim_Noisy_Moves_Trials_Test', 
    #                     ]
    # cases_of_interest = [
    #                     'Sim_intention_Stereo_Train_15cm',
    #                     'Sim_intention_Stereo_Test_15cm', 
    #                     'D435_intention_Real_Ego_HCL_jello_test_unfilled_full',
    #                     'D435_intention_Real_Ego_HCL_exopoly_unfilled',
    #                     'D435_intention_Real_Ego_HCL_nametag_unfilled', 
    #                     'D435_intention_Real_Ego_HCL_ourglove_unfilled',
    #                     'D435_intention_Real_Ego_HCL_small_jello_unfilled',
    #                     'D435_intention_Real_Ego_HCL_campbell_unfilled',
    #                     'D435_intention_Real_Ego_HCL_pringles_unfilled',
    #                     'D435_intention_Real_Ego_HCL_multi_objs_unfilled'
    #                     ]

    ## Filled    
    # cases_of_interest = [
    #                     'Sim_intention_Stereo_Train_15cm',
    #                     'Sim_intention_Stereo_Test_15cm', 
    #                     'D435_intention_Real_Ego_HCL_jello_test_filled_full',
    #                     'D435_intention_Real_Ego_HCL_exopoly_filled',
    #                     'D435_intention_Real_Ego_HCL_nametag_filled', 
    #                     'D435_intention_Real_Ego_HCL_ourglove_filled',
    #                     'D435_intention_Real_Ego_HCL_small_jello_filled',
    #                     'D435_intention_Real_Ego_HCL_campbell_filled',
    #                     'D435_intention_Real_Ego_HCL_pringles_unfilled',
    #                     'D435_intention_Real_Ego_HCL_multi_objs_unfilled'
    #                     ]

    f1_score_list = f1_scores(log_path, cases_of_interest)
    best_inds = best_epoch(f1_score_list)
    print(best_inds)

    print("f1_score best grasp : ", f1_score_list[best_inds['best grasp']])
    print("f1_score best release : ", f1_score_list[best_inds['best release']])
    print("f1_score best average : ", f1_score_list[best_inds['best average']])

    # Find F1 score regarding a particular epoch 
    print('-------------------------------------')
    f1_score = f1_score_list[best_inds['best average']]
    for f1 in f1_score :
        if f1 in cases_of_interest :
            print('{} : '.format(f1), f1_score[f1])
    