import os
import re
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for server
import matplotlib.pyplot as plt

def parse_logs(log_path):
    # Target dataset names as recorded in the logs
    targets = [
        "Real_Ego_0219_Data_test",
        "D435_intention_Real_Ego_HCL_jello_test_unfilled",
        "D435_intention_Real_Ego_HCL_exopoly_unfilled",
        "D435_intention_Real_Ego_HCL_pringles_unfilled",
        "D435_intention_Real_Ego_HCL_multi_objs_unfilled"
    ]
    
    # Store results: data[dataset_name][epoch] = [class0, class1, class2]
    data = {t: {} for t in targets}
    # Build a case-insensitive lookup: lowercase → original target name
    target_lookup = {t.lower(): t for t in targets}
    
    current_epoch = None
    current_test_set = None
    
    if not os.path.exists(log_path):
        print(f"Error: Log file not found at {log_path}")
        return None

    with open(log_path, 'r') as f:
        for line in f:
            line = line.strip()
            
            # Detect Epoch from boundary line
            epoch_match = re.search(r"Testing : Epoch (\d+)", line)
            if epoch_match:
                current_epoch = int(epoch_match.group(1))
                continue
            
            # Detect Test Set name (case-insensitive matching)
            if line.startswith("Test Set :"):
                raw_name = line.replace("Test Set :", "").strip()
                current_test_set = target_lookup.get(raw_name.lower(), raw_name)
                continue
            
            # Detect F-1 Score per class
            if current_epoch is not None and current_test_set in targets and line.startswith("F-1 Score per class :"):
                # Format: "F-1 Score per class : [0.9457777 0.9265536 0.8191489]"
                score_str = line.replace("F-1 Score per class :", "").strip()
                # Remove brackets and split by space
                score_str = score_str.replace("[", "").replace("]", "")
                scores = [float(s) for s in score_str.split() if s]
                
                if len(scores) == 3:
                    data[current_test_set][current_epoch] = scores
                elif len(scores) == 1:
                    # Some logs might have 1 class if it's binary or something else? 
                    # But the code assumes 3 classes for average. Let's keep it safe.
                    data[current_test_set][current_epoch] = scores * 3 # Placeholder if only 1 score
                    
    return data

def plot_metrics(all_logs_data, save_dir):
    if not all_logs_data:
        return
    
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
        print(f"Created directory: {save_dir}")
    
    # Get all unique targets that actually have data
    available_targets = set()
    for log_label, log_data in all_logs_data.items():
        for target, epochs_data in log_data.items():
            if epochs_data:
                available_targets.add(target)
    
    # Colors for different logs
    colors = ['r', 'g', 'b', 'c', 'm', 'y', 'k']
    
    for target in sorted(list(available_targets)):
        plt.figure(figsize=(12, 7))
        
        has_plot = False
        for idx, (log_label, log_data) in enumerate(all_logs_data.items()):
            if target in log_data and log_data[target]:
                epochs_data = log_data[target]
                epochs = sorted(epochs_data.keys())
                
                # Calculate average F1-score
                avg_scores = [sum(epochs_data[e]) / len(epochs_data[e]) for e in epochs]
                
                color = colors[idx % len(colors)]
                plt.plot(epochs, avg_scores, label=f"Log: {log_label}", color=color, marker='o', linewidth=2, markersize=4)
                
                # Find max value and its epoch
                if avg_scores:
                    max_score = max(avg_scores)
                    max_epoch = epochs[avg_scores.index(max_score)]
                    
                    # Annotate peak value with a yellow background box for visibility
                    plt.annotate(f'{max_score:.3f}', 
                                xy=(max_epoch, max_score), 
                                xytext=(0, 12), 
                                textcoords='offset points', 
                                ha='center', 
                                va='bottom',
                                color=color,
                                weight='bold',
                                fontsize=11,
                                bbox=dict(boxstyle='round,pad=0.2', fc='yellow', alpha=0.3, ec=color))
                    
                    # Highlight the peak point with a star
                    plt.scatter(max_epoch, max_score, color=color, s=150, marker='*', edgecolors='black', zorder=5)
                
                has_plot = True
        
        if not has_plot:
            plt.close()
            continue

        plt.title(f"Average F-1 Score Comparison: {target}", fontsize=16)
        plt.xlabel("Epoch", fontsize=14)
        plt.ylabel("Average F-1 Score", fontsize=14)
        plt.ylim(0, 1.05)
        plt.legend(fontsize=10, loc='lower right')
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.tight_layout()
        
        # Save the plot
        save_path = os.path.join(save_dir, f"{target}_comparison.png")
        plt.savefig(save_path)
        plt.close()
        print(f"Saved comparison plot for {target} to: {save_path}")

if __name__ == "__main__":
    # List of log file paths to compare
    log_file_paths = [
        # "/home/junhee/Sim2Real_Intentions/logs/22_03_2026_21_40_31/logs.txt",
        # "/home/junhee/Sim2Real_Intentions/logs/23_03_2026_17_17_03/logs.txt",
        # "/home/junhee/Sim2Real_Intentions/logs/25_03_2026_01_14_40/logs.txt",
        # "/home/junhee/Sim2Real_Intentions/logs/26_03_2026_10_48_00/logs.txt"
        # "/home/junhee/Sim2Real_Intentions/logs/27_03_2026_00_21_09/logs.txt",
        # "/home/junhee/sim2real_original/Sim2Real_Intentions/logs/27_03_2026_00_21_14/logs.txt",
        # "/home/junhee/Sim2Real_Intentions/logs/2025_11_25_12_12_30/logs.txt",
        # "/home/junhee/sim2real_original/Sim2Real_Intentions/logs/30_03_2026_20_45_11/logs.txt",
        # "/home/junhee/sim2real_original/Sim2Real_Intentions/logs/28_03_2026_10_19_29/logs.txt",
        "/home/hochang/workspace/Sim2Real_Intentions/logs/25_11_2025_12_12_30/code/logs/31_03_2026_16_51_02/logs.txt",
        "/home/hochang/workspace/Sim2Real_Intentions/logs/25_11_2025_12_12_30/code/logs/01_04_2026_15_10_57/logs.txt"
    ]
    
    all_logs_data = {}
    
    # Generate a unique directory name for saving comparison plots
    timestamp = "-".join([os.path.basename(os.path.dirname(p)) for p in log_file_paths])
    if len(timestamp) > 50: # Limit length
        timestamp = timestamp[:50] + "...etc"
    save_dir = os.path.join("plot", f"comparison_{timestamp}")
    
    for log_path in log_file_paths:
        if not os.path.exists(log_path):
            print(f"Warning: Skipping {log_path} (not found)")
            continue
            
        # Use the directory name as the label
        log_label = os.path.basename(os.path.dirname(log_path))
        print(f"Reading logs from {log_path}...")
        
        data = parse_logs(log_path)
        if data:
            all_logs_data[log_label] = data
    
    if all_logs_data:
        plot_metrics(all_logs_data, save_dir)
    else:
        print("No metrics extracted from any logs.")
