import matplotlib.pyplot as plt
import numpy as np
import re
import os

def parse_etc(file_path):
    if not os.path.exists(file_path):
        print(f"Error: {file_path} not found")
        return []

    with open(file_path, 'r') as f:
        lines = f.readlines()

    weights_data = []
    current_weight = None
    current_dataset = None
    
    # Mapping for cleaner labels based on the directories in etc.txt
    # and strings provided by the user.
    scenario_map = {
        '22_03_2026_21_40_31': 'All ransac',
        '23_03_2026_17_17_03': 'TrainRansac_TestReconRansac',
        '25_03_2026_01_14_40': 'onlyRanc'
    }

    for line in lines:
        line = line.strip()
        if line.startswith('weight_path ='):
            match = re.search(r'"(.*?)"', line)
            if match:
                weight_path = match.group(1)
                
                label = 'Unknown'
                for key, val in scenario_map.items():
                    if key in weight_path:
                        label = val
                        break
                
                current_weight = {'label': label, 'results': {}}
                weights_data.append(current_weight)
            
        elif line.startswith('depth_stereo_path :'):
            path = line.split(':')[-1].strip()
            if 'multi_objs' in path:
                current_dataset = 'multi_objs'
            elif 'pringles' in path:
                current_dataset = 'pringles'
            elif 'campbell' in path:
                current_dataset = 'campbell'
            else:
                current_dataset = None
                
        elif line.startswith('F-1 Score per class :'):
            if current_dataset is None: continue
            score_str = line.split(':')[-1].strip()
            score_str = score_str.replace('[', '').replace(']', '')
            # Handle multiple spaces, tabs or commas
            scores = [float(s) for s in re.split(r'[\s,]+', score_str) if s]
            if current_weight is not None:
                current_weight['results'][current_dataset] = scores
            
    return weights_data

def plot_final_charts(weights_data, output_dir='plot'):
    if not weights_data:
        print("No data parsed.")
        return

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Models (The 3 Bars in each plot)
    scenarios = ['All ransac', 'TrainRansac_TestReconRansac', 'onlyRanc']
    # Objects (The 3 Plots)
    objects = ['multi_objs', 'pringles', 'campbell']
    colors = ['#3498db', '#2ecc71', '#e74c3c'] # Blue, Green, Red

    for obj in objects:
        plt.figure(figsize=(10, 7))
        
        avg_f1_scores = []
        actual_labels = []
        for scenario_label in scenarios:
            # Find the data for this scenario
            scenario_data = next((w for w in weights_data if w['label'] == scenario_label), None)
            if scenario_data and obj in scenario_data['results']:
                scores = scenario_data['results'][obj]
                # Average F1 of the 3 classes
                avg_f1 = sum(scores) / len(scores) if scores else 0
                avg_f1_scores.append(avg_f1)
                actual_labels.append(scenario_label)
        
        if not avg_f1_scores:
            print(f"Warning: No data found for object {obj}")
            plt.close()
            continue

        y_pos = np.arange(len(actual_labels))
        bars = plt.bar(y_pos, avg_f1_scores, color=colors[:len(actual_labels)], alpha=0.8, edgecolor='black', linewidth=1.2)
        
        # Add values on top of bars
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=12, fontweight='bold')

        plt.xticks(y_pos, actual_labels, fontsize=11, rotation=10)
        plt.title(f'Performance Comparison of Models (Average F1 Score)\nObject: {obj}', fontsize=16, pad=20)
        plt.ylabel('Average F1 Score', fontsize=14)
        plt.ylim(0, 1.1)
        plt.grid(axis='y', linestyle='--', alpha=0.4)
        
        # Custom legend
        from matplotlib.patches import Patch
        legend_elements = [Patch(facecolor=colors[i], label=actual_labels[i]) for i in range(len(actual_labels))]
        plt.legend(handles=legend_elements, title="Models", loc='upper right', fontsize=10)

        plt.tight_layout()
        
        # Save plot
        save_path = os.path.join(output_dir, f'avg_f1_object_{obj}.png')
        plt.savefig(save_path, dpi=300)
        print(f"Saved bar chart to {save_path}")
        plt.close()

if __name__ == "__main__":
    import matplotlib
    matplotlib.use('Agg')
    
    input_file = '/home/junhee/Sim2Real_Intentions/plot/etc.txt'
    output_directory = '/home/junhee/Sim2Real_Intentions/plot'
    
    print(f"Parsing {input_file}...")
    parsed_data = parse_etc(input_file)
    
    print("Generating bar charts (Object-wise Comparison with models)...")
    plot_final_charts(parsed_data, output_directory)
    print("Done.")
