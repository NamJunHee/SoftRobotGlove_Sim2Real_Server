import os
from datetime import datetime
import re
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for server
import matplotlib.pyplot as plt
import numpy as np

def parse_logs(log_path):
    """Parse logs for line-chart targets.
    Returns: (f1_data, precision_data, recall_data)
      - f1_data[dataset_name][epoch] = [class0, class1, class2]
      - precision_data[dataset_name][epoch] = [class0, class1, class2]
      - recall_data[dataset_name][epoch] = [class0, class1, class2]
    """
    targets = [
        "Real_Ego_0219_Data_Test",
        "D435_intention_Real_Ego_HCL_jello_test_unfilled",
        "D435_intention_Real_Ego_HCL_exopoly_unfilled",
        "D435_intention_Real_Ego_HCL_pringles_unfilled",
        "D435_intention_Real_Ego_HCL_multi_objs_unfilled"
    ]
    
    f1_data = {t: {} for t in targets}
    prec_data = {t: {} for t in targets}
    recall_data = {t: {} for t in targets}
    target_lookup = {t.lower(): t for t in targets}
    
    current_epoch = None
    current_test_set = None
    
    if not os.path.exists(log_path):
        print(f"Error: Log file not found at {log_path}")
        return None, None

    with open(log_path, 'r') as f:
        for line in f:
            line = line.strip()
            
            epoch_match = re.search(r"Testing.*: Epoch (\d+)", line)
            if epoch_match:
                current_epoch = int(epoch_match.group(1))
                continue
            
            if line.startswith("Test Set :"):
                raw_name = line.replace("Test Set :", "").strip()
                current_test_set = target_lookup.get(raw_name.lower(), raw_name)
                continue
            
            if current_epoch is not None and current_test_set in targets:
                if line.startswith("F-1 Score per class :"):
                    score_str = line.replace("F-1 Score per class :", "").strip()
                    score_str = score_str.replace("[", "").replace("]", "")
                    scores = [float(s) for s in score_str.split() if s]
                    if len(scores) == 3:
                        f1_data[current_test_set][current_epoch] = scores
                
                elif line.startswith("Precision per class :"):
                    score_str = line.replace("Precision per class :", "").strip()
                    score_str = score_str.replace("[", "").replace("]", "")
                    score_str = score_str.replace("nan", "0.0")
                    scores = [float(s) for s in score_str.split() if s]
                    if len(scores) == 3:
                        prec_data[current_test_set][current_epoch] = scores

                elif line.startswith("Recall per class :"):
                    score_str = line.replace("Recall per class :", "").strip()
                    score_str = score_str.replace("[", "").replace("]", "")
                    score_str = score_str.replace("nan", "0.0")
                    scores = [float(s) for s in score_str.split() if s]
                    if len(scores) == 3:
                        recall_data[current_test_set][current_epoch] = scores
                    
    return f1_data, prec_data, recall_data

def parse_logs_all(log_path):
    """Parse logs and return ALL datasets found (not filtered by targets).
    Returns: (f1_data, precision_data, recall_data)
      - f1_data[dataset_name][epoch] = [class0, class1, class2]
      - precision_data[dataset_name][epoch] = [class0, class1, class2]
      - recall_data[dataset_name][epoch] = [class0, class1, class2]
    """
    f1_data = {}
    precision_data = {}
    recall_data = {}
    current_epoch = None
    current_test_set = None
    
    if not os.path.exists(log_path):
        print(f"Error: Log file not found at {log_path}")
        return None, None

    with open(log_path, 'r') as f:
        for line in f:
            line = line.strip()
            
            epoch_match = re.search(r"Testing.*: Epoch (\d+)", line)
            if epoch_match:
                current_epoch = int(epoch_match.group(1))
                continue
            
            if line.startswith("Test Set :"):
                raw_name = line.replace("Test Set :", "").strip()
                # Normalize case variants of Real_Ego_0219_Data_Test
                if raw_name.lower() == "real_ego_0219_data_test":
                    current_test_set = "Real_Ego_0219_Data_Test"
                else:
                    current_test_set = raw_name
                continue
            
            if current_epoch is not None and current_test_set is not None:
                if line.startswith("F-1 Score per class :"):
                    score_str = line.replace("F-1 Score per class :", "").strip()
                    score_str = score_str.replace("[", "").replace("]", "")
                    score_str = score_str.replace("nan", "0.0")
                    scores = [float(s) for s in score_str.split() if s]
                    
                    if len(scores) >= 3:
                        if current_test_set not in f1_data:
                            f1_data[current_test_set] = {}
                        f1_data[current_test_set][current_epoch] = scores[:3]
                
                elif line.startswith("Precision per class :"):
                    score_str = line.replace("Precision per class :", "").strip()
                    score_str = score_str.replace("[", "").replace("]", "")
                    score_str = score_str.replace("nan", "0.0")
                    scores = [float(s) for s in score_str.split() if s]
                    
                    if len(scores) >= 3:
                        if current_test_set not in precision_data:
                            precision_data[current_test_set] = {}
                        precision_data[current_test_set][current_epoch] = scores[:3]

                elif line.startswith("Recall per class :"):
                    score_str = line.replace("Recall per class :", "").strip()
                    score_str = score_str.replace("[", "").replace("]", "")
                    score_str = score_str.replace("nan", "0.0")
                    scores = [float(s) for s in score_str.split() if s]
                    
                    if len(scores) >= 3:
                        if current_test_set not in recall_data:
                            recall_data[current_test_set] = {}
                        recall_data[current_test_set][current_epoch] = scores[:3]
                    
    return f1_data, precision_data, recall_data

def find_best_average_epoch(f1_data, precision_data, recall_data, cases_of_interest,
                             best_epoch_criterion=None):
    """Find the epoch with the best F1 score.

    Args:
        best_epoch_criterion : None  → highest average F1 across all `cases_of_interest` datasets (기존 동작)
                               str  → dataset name (e.g. 'Real_Ego_0219_Data_test') whose average
                                      per-class F1 is maximised.  Case-insensitive prefix/suffix
                                      matching is applied so both 'Real_Ego_0219_Data_Test' and
                                      'Real_Ego_0219_Data_test' resolve correctly.
    Returns: (best_epoch_num, best_f1_scores_dict, best_precision_scores_dict, best_recall_scores_dict)
    """
    # ── resolve dataset name (case-insensitive) ──────────────────────────────
    criterion_ds = None
    if best_epoch_criterion is not None:
        crit_lower = best_epoch_criterion.lower()
        for ds in f1_data:
            if ds.lower() == crit_lower:
                criterion_ds = ds
                break
        if criterion_ds is None:
            print(f"[WARNING] best_epoch_criterion '{best_epoch_criterion}' not found in f1_data keys. "
                  f"Falling back to cases_of_interest average.")

    # Collect all epochs present
    all_epochs = set()
    for ds in cases_of_interest:
        if ds in f1_data:
            all_epochs.update(f1_data[ds].keys())
    # also include criterion dataset epochs if specified
    if criterion_ds and criterion_ds in f1_data:
        all_epochs.update(f1_data[criterion_ds].keys())
    
    best_average = 0
    best_epoch_num = 0
    best_f1_scores = {}
    best_precision_scores = {}
    best_recall_scores = {}
    
    for epoch in sorted(all_epochs):
        epoch_f1 = {}
        epoch_prec = {}
        epoch_recall = {}
        
        # Collect scores for all datasets (for reporting)
        for ds in set(list(cases_of_interest) + ([] if criterion_ds is None else [criterion_ds])):
            if ds in f1_data and epoch in f1_data[ds]:
                epoch_f1[ds] = f1_data[ds][epoch]
                if precision_data and ds in precision_data and epoch in precision_data[ds]:
                    epoch_prec[ds] = precision_data[ds][epoch]
                if recall_data and ds in recall_data and epoch in recall_data[ds]:
                    epoch_recall[ds] = recall_data[ds][epoch]

        # ── compute score used for comparison ────────────────────────────────
        if criterion_ds is not None and criterion_ds in f1_data and epoch in f1_data[criterion_ds]:
            # Single dataset criterion
            scores = f1_data[criterion_ds][epoch]
            total = sum(scores) / len(scores)
            count = 1
        else:
            # Average across cases_of_interest (original behaviour)
            neutral_sum = grasp_sum = release_sum = count = 0
            for ds in cases_of_interest:
                if ds in f1_data and epoch in f1_data[ds]:
                    scores = f1_data[ds][epoch]
                    neutral_sum += scores[0]
                    grasp_sum  += scores[1]
                    release_sum+= scores[2]
                    count += 1
            if count == 0:
                continue
            average = [neutral_sum / count, grasp_sum / count, release_sum / count]
            total = sum(average)
        
        if count == 0:
            continue
        
        if total > best_average:
            best_average = total
            best_epoch_num = epoch
            best_f1_scores = epoch_f1
            best_precision_scores = epoch_prec
            best_recall_scores = epoch_recall
    
    return best_epoch_num, best_f1_scores, best_precision_scores, best_recall_scores

def _plot_metric_bars(all_best_data, save_dir, metric_key='f1', groups=None, use_gradient_colors=False):
    """Plot grouped bar charts for a given metric.
    all_best_data: dict of {legend_name: (best_epoch, scores_dict, color)}
    metric_key: 'f1', 'precision' or 'recall' (used in titles/filenames)
    """
    if not all_best_data:
        return
    
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    if metric_key == 'f1':
        metric_label = 'F-1 Score'
    elif metric_key == 'precision':
        metric_label = 'Precision'
    else:
        metric_label = 'Recall'
    
    # Collect all dataset names
    all_datasets = set()
    for legend, (epoch, scores, color) in all_best_data.items():
        all_datasets.update(scores.keys())
    all_datasets = sorted(all_datasets)
    
    if not all_datasets:
        print(f"No best average {metric_key} data to plot.")
        return
    
    class_names = ['Neutral', 'Grasp', 'Release']
    legends = list(all_best_data.keys())
    n_logs = len(legends)
    n_datasets = len(all_datasets)

    # --- Group-aware bar position helper ---
    gap_bars = 0.6  # inter-group gap in bar-width units
    if groups and len(groups) > 1:
        total_units = n_logs + gap_bars * (len(groups) - 1)
    else:
        total_units = n_logs
    bar_width = 0.8 / total_units

    def get_offsets():
        if not groups or len(groups) <= 1:
            return list(range(n_logs))
        offsets = []
        cumulative = 0
        for gi, g_size in enumerate(groups):
            for _ in range(g_size):
                offsets.append(cumulative)
                cumulative += 1
            if gi < len(groups) - 1:
                cumulative += gap_bars
        return offsets

    bar_offsets = get_offsets()
    # Center: shift so the whole group is centered around x
    center_shift = -(bar_offsets[-1] + 1) / 2 * bar_width + bar_width / 2

    # --- Group-aware color palette ---
    # Each group gets its own colormap; bars within a group share similar hues
    _group_cmaps = [
        plt.cm.Blues,    # group 0: blue tones
        plt.cm.Oranges,  # group 1: orange/warm tones
        plt.cm.Greens,   # group 2: green tones
        plt.cm.Purples,  # group 3: purple tones
    ]
    if groups and use_gradient_colors:
        _auto_colors = []
        for gi, g_size in enumerate(groups):
            cmap = _group_cmaps[gi % len(_group_cmaps)]
            # range 0.40 ~ 0.85 avoids too-pale and too-dark extremes
            shades = [cmap(0.40 + 0.45 * j / max(g_size - 1, 1)) for j in range(g_size)]
            _auto_colors.extend(shades)
    else:
        _auto_colors = [clr for _, (_, _, clr) in all_best_data.items()]

    def bar_x(x_base, legend_idx):
        return x_base + bar_offsets[legend_idx] * bar_width + center_shift

    def xtick_center(x_base):
        # center of all bars at this x tick
        return x_base + (bar_offsets[0] + bar_offsets[-1]) / 2 * bar_width + center_shift

    # --- Per-dataset grouped bar chart (average of 3 classes) ---
    fig, ax = plt.subplots(figsize=(max(16, n_datasets * 2), 7))

    x = np.arange(n_datasets)
    
    for i, legend in enumerate(legends):
        epoch, scores, color = all_best_data[legend]
        avg_vals = []
        for ds in all_datasets:
            if ds in scores:
                avg_vals.append(sum(scores[ds]) / len(scores[ds]))
            else:
                avg_vals.append(0)
        
        bars = ax.bar(bar_x(x, i), avg_vals, bar_width, 
                      label=f"{legend} (ep{epoch})", color=_auto_colors[i % len(_auto_colors)], alpha=0.85, edgecolor='black', linewidth=0.5)
        
        for bar, val in zip(bars, avg_vals):
            if val > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                        f'{val:.4f}', ha='center', va='bottom', fontsize=8, fontweight='bold', rotation=90)
    
    ax.set_xlabel('Dataset', fontsize=12)
    ax.set_ylabel(f'Average {metric_label}', fontsize=12)
    ax.set_title(f'Best Average Epoch: Per-Dataset {metric_label} Comparison', fontsize=14)
    ax.set_xticks([xtick_center(xi) for xi in x])
    ax.set_xticklabels([ds.replace('D435_intention_Real_Ego_HCL_', '').replace('_unfilled', '') 
                        for ds in all_datasets], rotation=30, ha='right', fontsize=9)
    ax.set_ylim(0, 1.25)
    ax.legend(fontsize=9, bbox_to_anchor=(1.01, 1), loc='upper left')
    ax.grid(True, axis='y', linestyle='--', alpha=0.4)
    plt.tight_layout()
    
    save_path = os.path.join(save_dir, f"best_average_per_dataset_{metric_key}.png")
    plt.savefig(save_path, dpi=400, bbox_inches='tight')
    plt.savefig(save_path.replace('.png', '.svg'), format='svg', bbox_inches='tight')
    plt.close()
    print(f"Saved best average per-dataset {metric_key} bar chart to: {save_path}")
    
    # --- Per-dataset grouped bar chart (for each specific class) ---
    class_names_lower = ['none', 'grasp', 'release']
    for class_idx, cls_name in enumerate(class_names_lower):
        fig, ax = plt.subplots(figsize=(max(16, n_datasets * 2), 7))
        x_cls = np.arange(n_datasets)
        
        for i, legend in enumerate(legends):
            epoch, scores, color = all_best_data[legend]
            cls_vals = []
            for ds in all_datasets:
                if ds in scores and len(scores[ds]) > class_idx:
                    cls_vals.append(scores[ds][class_idx])
                else:
                    cls_vals.append(0)
            
            bars = ax.bar(bar_x(x_cls, i), cls_vals, bar_width, 
                          label=f"{legend} (ep{epoch})", color=_auto_colors[i % len(_auto_colors)], alpha=0.85, edgecolor='black', linewidth=0.5)
            
            for bar, val in zip(bars, cls_vals):
                if val > 0:
                    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                            f'{val:.4f}', ha='center', va='bottom', fontsize=8, fontweight='bold', rotation=90)
        
        ax.set_xlabel('Dataset', fontsize=12)
        ax.set_ylabel(f'{cls_name.capitalize()} {metric_label}', fontsize=12)
        ax.set_title(f'Best Average Epoch: Per-Dataset {metric_label} ({cls_name.capitalize()})', fontsize=14)
        ax.set_xticks([xtick_center(xi) for xi in x_cls])
        ax.set_xticklabels([ds.replace('D435_intention_Real_Ego_HCL_', '').replace('_unfilled', '') 
                            for ds in all_datasets], rotation=30, ha='right', fontsize=9)
        ax.set_ylim(0, 1.25)
        ax.legend(fontsize=9, bbox_to_anchor=(1.01, 1), loc='upper left')
        ax.grid(True, axis='y', linestyle='--', alpha=0.4)
        plt.tight_layout()
        
        save_path_cls = os.path.join(save_dir, f"best_average_per_dataset_{cls_name}_{metric_key}.png")
        plt.savefig(save_path_cls, dpi=400, bbox_inches='tight')
        plt.savefig(save_path_cls.replace('.png', '.svg'), format='svg', bbox_inches='tight')
        plt.close()
        print(f"Saved best average per-dataset {cls_name} {metric_key} bar chart to: {save_path_cls}")

    class_names_avg = ['Neutral', 'Grasp', 'Release', 'Average']
    # --- Per-class grouped bar chart ---
    fig, ax = plt.subplots(figsize=(max(16, n_logs * 3), 6))

    x = np.arange(4)  # Changed from 3 to 4 to include Average
    
    for i, legend in enumerate(legends):
        epoch, scores, color = all_best_data[legend]
        class_avgs = [0, 0, 0]
        count = 0
        for ds in scores:
            class_avgs[0] += scores[ds][0]
            class_avgs[1] += scores[ds][1]
            class_avgs[2] += scores[ds][2]
            count += 1
        if count > 0:
            class_avgs = [v / count for v in class_avgs]
            
        overall_avg = sum(class_avgs) / 3 if len(class_avgs) > 0 else 0
        class_avgs.append(overall_avg)
        
        bars = ax.bar(bar_x(x, i), class_avgs, bar_width,
                      label=f"{legend} (ep{epoch})", color=_auto_colors[i % len(_auto_colors)], alpha=0.85, edgecolor='black', linewidth=0.5)
        
        for bar, val in zip(bars, class_avgs):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f'{val:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold', rotation=90)
    
    ax.set_xlabel('Class', fontsize=12)
    ax.set_ylabel(f'Average {metric_label}', fontsize=12)
    ax.set_title(f'Best Average Epoch: Per-Class {metric_label} Comparison', fontsize=14)
    ax.set_xticks([xtick_center(xi) for xi in x])
    ax.set_xticklabels(class_names_avg, fontsize=11)
    ax.set_ylim(0, 1.25)
    ax.legend(fontsize=9, bbox_to_anchor=(1.01, 1), loc='upper left')
    ax.grid(True, axis='y', linestyle='--', alpha=0.4)
    plt.tight_layout()
    
    save_path = os.path.join(save_dir, f"best_average_per_class_{metric_key}.png")
    plt.savefig(save_path, dpi=400, bbox_inches='tight')
    plt.savefig(save_path.replace('.png', '.svg'), format='svg', bbox_inches='tight')
    plt.close()
    print(f"Saved best average per-class {metric_key} bar chart to: {save_path}")

    # --- Specific plot for Real_Ego_0219_Data_test ---
    target_dataset = "Real_Ego_0219_Data_Test"
    if target_dataset in all_datasets:
        fig, ax = plt.subplots(figsize=(max(16, n_logs * 3), 6))

        x_target = np.arange(4)  # 4 includes Average
        
        for i, legend in enumerate(legends):
            epoch, scores, color = all_best_data[legend]
            if target_dataset in scores:
                cls_vals = scores[target_dataset][:3]
                if len(cls_vals) < 3:
                    cls_vals = cls_vals + [0] * (3 - len(cls_vals))
            else:
                cls_vals = [0, 0, 0]
                
            overall_avg = sum(cls_vals) / 3 if len(cls_vals) > 0 else 0
            cls_vals.append(overall_avg)
            
            bars = ax.bar(bar_x(x_target, i), cls_vals, bar_width,
                          label=f"{legend} (ep{epoch})", color=_auto_colors[i % len(_auto_colors)], alpha=0.85, edgecolor='black', linewidth=0.5)
            
            for bar, val in zip(bars, cls_vals):
                if val > 0:
                    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                            f'{val:.4f}', ha='center', va='bottom', fontsize=9, fontweight='bold', rotation=90)
        
        ax.set_xlabel('Class', fontsize=12)
        ax.set_ylabel(f'{metric_label}', fontsize=12)
        ax.set_title(f'Comparison on {target_dataset} ({metric_label})', fontsize=14)
        ax.set_xticks([xtick_center(xi) for xi in x_target])
        ax.set_xticklabels(class_names_avg, fontsize=11)
        ax.set_ylim(0, 1.25)
        ax.legend(fontsize=9, bbox_to_anchor=(1.01, 1), loc='upper left')
        ax.grid(True, axis='y', linestyle='--', alpha=0.4)
        plt.tight_layout()
        
        save_path_target = os.path.join(save_dir, f"{target_dataset}_comparison_{metric_key}.png")
        plt.savefig(save_path_target, dpi=400, bbox_inches='tight')
        plt.savefig(save_path_target.replace('.png', '.svg'), format='svg', bbox_inches='tight')
        plt.close()
        print(f"Saved {target_dataset} {metric_key} comparison bar chart to: {save_path_target}")

def save_best_results_md(all_best_data, save_dir):
    """Save best performance results as markdown tables.
    Generates three tables:
      1. Best Average Per-Class F1  (= best_average_per_class_f1.png)
      2. Real_Ego_0219_Data_Test F1 (= Real_Ego_0219_Data_Test_comparison_f1.png)
      3. Per-Dataset Breakdown
    """
    if not all_best_data:
        return

    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    legends = list(all_best_data.keys())

    all_datasets = set()
    for legend, (epoch, f1, prec, recall, color) in all_best_data.items():
        all_datasets.update(f1.keys())
    all_datasets = sorted(all_datasets)

    def fmt(val, best, thr=0.0001):
        s = f"{val:.4f}"
        return f"**{s}**" if abs(val - best) < thr else s

    lines_md = []
    lines_md.append("# Best Performance Results")
    lines_md.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines_md.append("")
    # description is injected from outside via a tag in all_best_data or hardcoded here
    _criterion_note = getattr(save_best_results_md, '_criterion_note', 'cases_of_interest avg F1')
    lines_md.append(f"> Best epoch is chosen by: **{_criterion_note}**")
    lines_md.append("")

    # ── Table 1: best_average_per_class_f1 ──────────────────────────
    lines_md.append("## 1. Best Average Per-Class F1 (all datasets avg)")
    lines_md.append("")
    lines_md.append("| Model | Best Ep | F1-None | F1-Grasp | F1-Release | F1-Avg | Prec-None | Prec-Grasp | Prec-Release | Prec-Avg | Rec-None | Rec-Grasp | Rec-Release | Rec-Avg |")
    lines_md.append("|-------|:-------:|:-------:|:--------:|:----------:|:------:|:---------:|:----------:|:------------:|:--------:|:--------:|:---------:|:-----------:|:-------:|")

    rows_avg = []
    all_metrics = [[] for _ in range(12)]
    
    for legend in legends:
        epoch, f1, prec, recall, color = all_best_data[legend]
        fn_sum = fg_sum = fr_sum = 0
        pn_sum = pg_sum = pr_sum = 0
        rn_sum = rg_sum = rr_sum = cnt = 0
        for ds in f1:
            fv = (f1[ds] + [0, 0, 0])[:3]
            pv = (prec.get(ds, [0, 0, 0]) + [0, 0, 0])[:3] if prec else [0, 0, 0]
            rv = (recall.get(ds, [0, 0, 0]) + [0, 0, 0])[:3] if recall else [0, 0, 0]
            fn_sum += fv[0]; fg_sum += fv[1]; fr_sum += fv[2]
            pn_sum += pv[0]; pg_sum += pv[1]; pr_sum += pv[2]
            rn_sum += rv[0]; rg_sum += rv[1]; rr_sum += rv[2]
            cnt += 1
            
        def avg(s, c): return s/c if c>0 else 0.0
        
        row = [
            avg(fn_sum, cnt), avg(fg_sum, cnt), avg(fr_sum, cnt), 0,
            avg(pn_sum, cnt), avg(pg_sum, cnt), avg(pr_sum, cnt), 0,
            avg(rn_sum, cnt), avg(rg_sum, cnt), avg(rr_sum, cnt), 0
        ]
        row[3] = (row[0] + row[1] + row[2]) / 3
        row[7] = (row[4] + row[5] + row[6]) / 3
        row[11] = (row[8] + row[9] + row[10]) / 3
        
        rows_avg.append((legend, epoch, *row))
        for i in range(12):
            all_metrics[i].append(row[i])
            
    b_max = [max(m) if m else 0 for m in all_metrics]
    
    for row_data in rows_avg:
        legend, epoch = row_data[0], row_data[1]
        row = row_data[2:]
        formatted = " | ".join([fmt(val, b_max[i]) for i, val in enumerate(row)])
        lines_md.append(f"| {legend} | {epoch} | {formatted} |")
    lines_md.append("")

    # ── Table 1.5: Best Average Per-Class F1 (excluding specific datasets) ──
    excluded_ds = ["Sim_Noisy_Moves_Trials_Train", "Real_Ego_0219_Data_Test"]
    lines_md.append("## 1.5. Best Average Per-Class F1 (excluding Train & Real_Ego)")
    lines_md.append("> *Average across HCL simulated-like datasets only*")
    lines_md.append("")
    lines_md.append("| Model | Best Ep | F1-None | F1-Grasp | F1-Release | F1-Avg | Prec-None | Prec-Grasp | Prec-Release | Prec-Avg | Rec-None | Rec-Grasp | Rec-Release | Rec-Avg |")
    lines_md.append("|-------|:-------:|:-------:|:--------:|:----------:|:------:|:---------:|:----------:|:------------:|:--------:|:--------:|:---------:|:-----------:|:-------:|")

    rows_filtered = []
    all_metrics_filtered = [[] for _ in range(12)]
    
    for legend in legends:
        epoch, f1, prec, recall, color = all_best_data[legend]
        fn_sum = fg_sum = fr_sum = 0
        pn_sum = pg_sum = pr_sum = 0
        rn_sum = rg_sum = rr_sum = cnt = 0
        for ds in f1:
            if ds in excluded_ds:
                continue
            fv = (f1[ds] + [0, 0, 0])[:3]
            pv = (prec.get(ds, [0, 0, 0]) + [0, 0, 0])[:3] if prec else [0, 0, 0]
            rv = (recall.get(ds, [0, 0, 0]) + [0, 0, 0])[:3] if recall else [0, 0, 0]
            fn_sum += fv[0]; fg_sum += fv[1]; fr_sum += fv[2]
            pn_sum += pv[0]; pg_sum += pv[1]; pr_sum += pv[2]
            rn_sum += rv[0]; rg_sum += rv[1]; rr_sum += rv[2]
            cnt += 1
            
        def avg(s, c): return s/c if c>0 else 0.0
        
        row = [
            avg(fn_sum, cnt), avg(fg_sum, cnt), avg(fr_sum, cnt), 0,
            avg(pn_sum, cnt), avg(pg_sum, cnt), avg(pr_sum, cnt), 0,
            avg(rn_sum, cnt), avg(rg_sum, cnt), avg(rr_sum, cnt), 0
        ]
        row[3] = (row[0] + row[1] + row[2]) / 3
        row[7] = (row[4] + row[5] + row[6]) / 3
        row[11] = (row[8] + row[9] + row[10]) / 3
        
        rows_filtered.append((legend, epoch, *row))
        for i in range(12):
            all_metrics_filtered[i].append(row[i])
            
    b_max_f = [max(m) if m else 0 for m in all_metrics_filtered]
    
    for row_data in rows_filtered:
        legend, epoch = row_data[0], row_data[1]
        row = row_data[2:]
        formatted = " | ".join([fmt(val, b_max_f[i]) for i, val in enumerate(row)])
        lines_md.append(f"| {legend} | {epoch} | {formatted} |")
    lines_md.append("")

    # ── Table 2: Real_Ego_0219_Data_Test_comparison_f1 ──────────────
    target_0219 = "Real_Ego_0219_Data_Test"
    lines_md.append("## 2. Real_Ego_0219_Data_Test F1")
    lines_md.append("")
    lines_md.append("| Model | Best Ep | F1-None | F1-Grasp | F1-Release | F1-Avg | Prec-None | Prec-Grasp | Prec-Release | Prec-Avg | Rec-None | Rec-Grasp | Rec-Release | Rec-Avg |")
    lines_md.append("|-------|:-------:|:-------:|:--------:|:----------:|:------:|:---------:|:----------:|:------------:|:--------:|:--------:|:---------:|:-----------:|:-------:|")

    rows_0219 = []
    all_metrics_0219 = [[] for _ in range(12)]
    
    for legend in legends:
        epoch, f1, prec, recall, color = all_best_data[legend]
        fv = (f1.get(target_0219, [0, 0, 0]) + [0, 0, 0])[:3]
        pv = (prec.get(target_0219, [0, 0, 0]) + [0, 0, 0])[:3] if prec else [0, 0, 0]
        rv = (recall.get(target_0219, [0, 0, 0]) + [0, 0, 0])[:3] if recall else [0, 0, 0]
        
        row = [
            fv[0], fv[1], fv[2], sum(fv)/3,
            pv[0], pv[1], pv[2], sum(pv)/3,
            rv[0], rv[1], rv[2], sum(rv)/3
        ]
        
        rows_0219.append((legend, epoch, *row))
        for i in range(12):
            all_metrics_0219[i].append(row[i])

    b_max_0219 = [max(m) if m else 0 for m in all_metrics_0219]

    for row_data in rows_0219:
        legend, epoch = row_data[0], row_data[1]
        row = row_data[2:]
        formatted = " | ".join([fmt(val, b_max_0219[i]) for i, val in enumerate(row)])
        lines_md.append(f"| {legend} | {epoch} | {formatted} |")
    lines_md.append("")

    # ── Table 3: Per-Dataset Breakdown ───────────────────────────────
    lines_md.append("## 3. Per-Dataset Breakdown")
    lines_md.append("")

    for ds in all_datasets:
        ds_short = ds.replace('D435_intention_Real_Ego_HCL_', '').replace('_unfilled', '')
        lines_md.append(f"### {ds_short}")
        lines_md.append("")
        lines_md.append("| Model | Best Ep | F1-None | F1-Grasp | F1-Release | F1-Avg | Prec-Avg | Recall-Avg |")
        lines_md.append("|-------|:-------:|:-------:|:--------:|:----------:|:------:|:--------:|:----------:|")

        rows_ds, f1_n, f1_g, f1_r = [], [], [], []
        f1_avgs, prec_avgs, recall_avgs = [], [], []
        for legend in legends:
            epoch, f1, prec, recall, color = all_best_data[legend]
            f1_vals   = (f1.get(ds, [0, 0, 0]) + [0, 0, 0])[:3]
            prec_vals = (prec.get(ds, [0, 0, 0]) + [0, 0, 0])[:3] if prec else [0, 0, 0]
            rec_vals  = (recall.get(ds, [0, 0, 0]) + [0, 0, 0])[:3] if recall else [0, 0, 0]
            fa = sum(f1_vals) / 3; pa = sum(prec_vals) / 3; ra = sum(rec_vals) / 3
            rows_ds.append((legend, epoch, f1_vals[0], f1_vals[1], f1_vals[2], fa, pa, ra))
            f1_n.append(f1_vals[0]); f1_g.append(f1_vals[1]); f1_r.append(f1_vals[2])
            f1_avgs.append(fa); prec_avgs.append(pa); recall_avgs.append(ra)

        b_n   = max(f1_n)       if f1_n       else 0
        b_g   = max(f1_g)       if f1_g       else 0
        b_r   = max(f1_r)       if f1_r       else 0
        b_fa  = max(f1_avgs)    if f1_avgs    else 0
        b_pa  = max(prec_avgs)  if prec_avgs  else 0
        b_ra  = max(recall_avgs)if recall_avgs else 0

        for legend, epoch, n, g, r, fa, pa, ra in rows_ds:
            lines_md.append(
                f"| {legend} | {epoch} "
                f"| {fmt(n, b_n)} | {fmt(g, b_g)} | {fmt(r, b_r)} "
                f"| {fmt(fa, b_fa)} | {fmt(pa, b_pa)} | {fmt(ra, b_ra)} |"
            )
        lines_md.append("")

    md_path = os.path.join(save_dir, "best_results.md")
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write("\n".join(lines_md))
    print(f"Saved best results markdown to: {md_path}")




def plot_best_average_bar(all_best_data, save_dir, groups=None, use_gradient_colors=False):
    """Plot grouped bar charts for F1, Precision, and Recall.
    all_best_data: dict of {legend_name: (best_epoch, best_f1_dict, best_prec_dict, best_recall_dict, color)}
    groups: list of int, e.g. [6, 6] to add spacing between first 6 and next 6 models
    """
    # F1 bars
    f1_data = {legend: (epoch, f1_scores, color) 
               for legend, (epoch, f1_scores, prec_scores, recall_scores, color) in all_best_data.items()}
    _plot_metric_bars(f1_data, save_dir, metric_key='f1', groups=groups, use_gradient_colors=use_gradient_colors)
    
    # Precision bars
    prec_data = {legend: (epoch, prec_scores, color) 
                 for legend, (epoch, f1_scores, prec_scores, recall_scores, color) in all_best_data.items()
                 if prec_scores}
    if prec_data:
        _plot_metric_bars(prec_data, save_dir, metric_key='precision', groups=groups, use_gradient_colors=use_gradient_colors)

    # Recall bars
    recall_data = {legend: (epoch, recall_scores, color) 
                 for legend, (epoch, f1_scores, prec_scores, recall_scores, color) in all_best_data.items()
                 if recall_scores}
    if recall_data:
        _plot_metric_bars(recall_data, save_dir, metric_key='recall', groups=groups, use_gradient_colors=use_gradient_colors)

def _plot_line_charts(all_logs_data, save_dir, metric_key='f1'):
    """Generic line-chart plotter for any metric.
    all_logs_data: dict of {legend_name: (metric_data, color)}
    metric_key: 'f1', 'precision' or 'recall'
    """
    if not all_logs_data:
        return
    
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
        print(f"Created directory: {save_dir}")
    
    if metric_key == 'f1':
        metric_label = 'F-1 Score'
        suffix = ''
    elif metric_key == 'precision':
        metric_label = 'Precision'
        suffix = '_precision'
    else:
        metric_label = 'Recall'
        suffix = '_recall'
    
    available_targets = set()
    for log_label, (log_data, _color) in all_logs_data.items():
        for target, epochs_data in log_data.items():
            if epochs_data:
                available_targets.add(target)
    
    for target in sorted(list(available_targets)):
        plt.figure(figsize=(12, 7))
        
        has_plot = False
        for log_label, (log_data, color) in all_logs_data.items():
            if target in log_data and log_data[target]:
                epochs_data = log_data[target]
                epochs = sorted(epochs_data.keys())
                
                avg_scores = [sum(epochs_data[e]) / len(epochs_data[e]) for e in epochs]
                
                plt.plot(epochs, avg_scores, label=log_label, color=color, marker='o', linewidth=2, markersize=4)
                
                if avg_scores:
                    max_score = max(avg_scores)
                    max_epoch = epochs[avg_scores.index(max_score)]
                    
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
                    
                    plt.scatter(max_epoch, max_score, color=color, s=150, marker='*', edgecolors='black', zorder=5)
                
                has_plot = True
        
        if not has_plot:
            plt.close()
            continue

        plt.title(f"Average {metric_label} Comparison: {target}", fontsize=16)
        plt.xlabel("Epoch", fontsize=14)
        plt.ylabel(f"Average {metric_label}", fontsize=14)
        plt.ylim(0, 1.05)
        plt.legend(fontsize=10, loc='lower right')
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.tight_layout()
        
        save_path = os.path.join(save_dir, f"{target}_comparison{suffix}.png")
        plt.savefig(save_path, dpi=400, bbox_inches='tight')
        plt.savefig(save_path.replace('.png', '.svg'), format='svg', bbox_inches='tight')
        plt.close()
        print(f"Saved {metric_key} comparison plot for {target} to: {save_path}")

def plot_metrics(all_f1_data, all_prec_data, all_recall_data, save_dir):
    """Plot line charts for F1, Precision, and Recall."""
    _plot_line_charts(all_f1_data, save_dir, metric_key='f1')
    _plot_line_charts(all_prec_data, save_dir, metric_key='precision')
    _plot_line_charts(all_recall_data, save_dir, metric_key='recall')

if __name__ == "__main__":
    # List of (log_file_path, legend_name, color) tuples
    # color: any matplotlib color string, e.g. 'r', 'blue', '#FF5733', 'tab:orange'
    log_file_paths = [
        # Setting : ("/path/to/logs.txt", "Legend Name", "color"),

        # ("/home/junhee/Sim2Real_Intentions/logs/14_04_2026_23_05_38/logs.txt", "Vedio-Net / Depth_Recon","m"),
        # ("/home/junhee/Sim2Real_Intentions/logs/16_04_2026_01_07_23/logs.txt", "Vedio-Net / Depth_Recon_Ransac","y"),

        # ("/home/junhee/Sim2Real_Intentions/logs/2025_11_25_12_12_30_0402/log.txt", "DIR-NET(depth_recon + IP) / Freeze_Backbone_True / Depth_png", "r"),
        
        # ("/home/junhee/Sim2Real_Intentions/logs/09_05_2026_00_35_13/logs.txt", "slow_fast / recon_ransac / pr15 / table_base", "purple"),
        # ("/home/junhee/Sim2Real_Intentions/logs/10_05_2026_07_34_47/logs.txt", "slow_fast / recon_ransac / pr30 / table_base", "orange"),
        # ("/home/junhee/Sim2Real_Intentions/logs/07_05_2026_03_00_24/logs.txt", "slow_fast / recon_ransac_0506_234229 / pr40 / table_base", "k"),

        # ("/home/junhee/Sim2Real_Intentions/logs/07_05_2026_11_42_45/logs.txt", "slow_fast / kasit_train(finetune)", "purple")        
        # ("/home/junhee/sim2real_original/Sim2Real_Intentions/logs/03_05_2026_17_04_41/logs.txt", "DIR-NET(IP) / recon_ransac_0503_113723 / pr80  / non-normalized / table_base", "k"),
        # ("/home/junhee/sim2real_original/Sim2Real_Intentions/logs/02_05_2026_00_18_56/logs.txt", "DIR-NET(IP) / recon_ransac_0501_151229 / pr30  / non-normalized / camera_base", "k"),
        # ("/home/junhee/sim2real_original/Sim2Real_Intentions/logs/04_05_2026_01_30_08/logs.txt", "DIR-NET(IP) / recon_ransac_masked_0425_231813", "cyan")


        ##------------------------------------------------------------
        # ("/home/junhee/Sim2Real_Intentions/logs/14_04_2026_23_05_38/logs.txt", "Vedio-Net / Depth_Recon","darkgreen"),

        # ("/home/junhee/Sim2Real_Intentions/logs/14_05_2026_11_00_11/logs.txt", "Vedio-Net / recon_ransac_0502_133142 / pr80","forestgreen"),
        # ("/home/junhee/Sim2Real_Intentions/logs/14_05_2026_11_00_27/logs.txt", "Vedio-Net / recon_ransac_0425_231813 / pr100","limegreen"),
        # ("/home/junhee/Sim2Real_Intentions/logs/13_05_2026_18_58_43/logs.txt", "Vedio-Net / recon_ransac_0511_003819 / pr45","mediumseagreen"),
        # ("/home/junhee/Sim2Real_Intentions/logs/13_05_2026_18_59_13/logs.txt", "Vedio-Net / recon_ransac_0511_003819 / pr30","seagreen"),
        # ("/home/junhee/Sim2Real_Intentions/logs/13_05_2026_19_02_57/logs.txt", "Vedio-Net / recon_ransac_0511_003819 / pr15","springgreen"),


        # ("/home/junhee/sim2real_original/Sim2Real_Intentions/logs/04_04_2026_23_48_21/logs.txt", "DIR-NET(IP) / depth_recon", "navy"),

        # ("/home/junhee/sim2real_original/Sim2Real_Intentions/logs/02_05_2026_17_43_31/logs.txt", "DIR-NET(IP) / recon_ransac_0502_133142 / pr80  / camera_base", "steelblue"),
        # ("/home/junhee/sim2real_original/Sim2Real_Intentions/logs/26_04_2026_12_28_01/logs.txt", "DIR-NET(IP) / recon_ransac_0425_231813 / pr100 / camera_base", "cornflowerblue"),
        # ("/home/junhee/sim2real_original/Sim2Real_Intentions/logs/12_05_2026_15_42_18/logs.txt", "DIR-NET(IP) / recon_ransac_0511_003819 / pr45  / table_base", "red"),
        # ("/home/junhee/sim2real_original/Sim2Real_Intentions/logs/12_05_2026_22_50_54/logs.txt", "DIR-NET(IP) / recon_ransac_0511_003819 / pr30  / table_base", "dodgerblue"),
        # ("/home/junhee/sim2real_original/Sim2Real_Intentions/logs/13_05_2026_09_32_09/logs.txt", "DIR-NET(IP) / recon_ransac_0430_005437 / pr15  / table_base", "deepskyblue"),
        

        # ("/home/junhee/Sim2Real_Intentions/logs/30_04_2026_10_06_39/logs.txt", "DIP-NET / depth_recon", "darkred"),

        # ("/home/junhee/Sim2Real_Intentions/logs/07_05_2026_22_53_21/logs.txt","DIP-NET / recon_ransac_0502_133142 / pr80  / camera_base", "darkorange"),
        # ("/home/junhee/Sim2Real_Intentions/logs/08_05_2026_11_39_50/logs.txt","DIP-NET / recon_ransac_0425_231813 / pr100 / camera_base", "orangered"),
        # ("/home/junhee/Sim2Real_Intentions/logs/11_05_2026_05_44_52/logs.txt","DIP-NET / recon_ransac_0511_003819 / pr45 / table_base(vertical)", "blue"),
        # ("/home/junhee/Sim2Real_Intentions/logs/11_05_2026_21_04_25/logs.txt","DIP-NET / recon_ransac_0511_003819 / pr30 / table_base(vertical)", "coral"),
        # ("/home/junhee/Sim2Real_Intentions/logs/12_05_2026_05_47_42/logs.txt","DIP-NET / recon_ransac_0511_003819 / pr15 / table_base(vertical)", "gold"),

        ##------------------------------------------------------------
        # ("/home/junhee/Sim2Real_Intentions/logs/20_05_2026_19_20_01/logs.txt", "Vedio-Net + slowdata / Depth_Recon / L8S8","darkgreen"),
        # ("/home/junhee/Sim2Real_Intentions/logs/20_05_2026_19_21_04/logs.txt", "Vedio-Net + slowdata / Recon_Ransac / L8S8","steelblue"),

        # ("/home/junhee/Sim2Real_Intentions/logs/21_05_2026_06_42_28/logs.txt", "Vedio-Net + slowdata / Recon / L8S8","green"),
        # ("/home/junhee/Sim2Real_Intentions/logs/21_05_2026_06_44_16/logs.txt", "Vedio-Net + slowdata / Ransac / L8S8","red"),

        # ("/home/junhee/Sim2Real_Intentions/logs/21_05_2026_20_38_30/logs.txt", "3D-ResNet + slowdata / Recon / L2S8","green"),
        # ("/home/junhee/Sim2Real_Intentions/logs/21_05_2026_20_39_14/logs.txt", "3D-ResNet + slowdata / Ransac / L2S8","cyan"),

        # ("/home/junhee/Sim2Real_Intentions/logs/21_05_2026_20_46_31/logs.txt", "3D-ResNet + slowdata / Recon / L4S8","purple"),
        # ("/home/junhee/Sim2Real_Intentions/logs/21_05_2026_20_46_29/logs.txt", "3D-ResNet + slowdata / Ransac / L4S8","orange"),

        # ("/home/junhee/Sim2Real_Intentions/logs/21_05_2026_13_18_00/logs.txt", "3D-ResNet + slowdata / Recon / L8S8","red"),
        # ("/home/junhee/Sim2Real_Intentions/logs/21_05_2026_13_18_11/logs.txt", "3D-ResNet + slowdata / Ransac / L8S8","blue"),

        
        # ("/home/junhee/Sim2Real_Intentions/logs/22_05_2026_21_11_39/logs.txt", "3D-ResNet + slowdata / Recon / L16S1","green"),
        # ("/home/junhee/Sim2Real_Intentions/logs/22_05_2026_21_12_56/logs.txt", "3D-ResNet + slowdata / Ransac / L16S1","yellow"),

        # ("/home/junhee/Sim2Real_Intentions/logs/22_05_2026_21_09_25/logs.txt", "3D-ResNet + slowdata / Recon / L32S1","blue"),
        # ("/home/junhee/Sim2Real_Intentions/logs/22_05_2026_21_10_22/logs.txt", "3D-ResNet + slowdata / Ransac / L32S1","red"),

        # ("/home/junhee/Sim2Real_Intentions/logs/23_05_2026_12_54_52/logs.txt", "3D-ResNet + slowdata / Recon / L64S1", "purple"),
        # ("/home/junhee/Sim2Real_Intentions/logs/23_05_2026_12_53_49/logs.txt", "3D-ResNet + slowdata / Ransac / L64S1", "cyan"),

        ##------------------------------------------------------------
        # ("/home/junhee/Sim2Real_Intentions/logs/28_05_2026_02_17_00/logs.txt", "3D-ResNet + slowdata / Recon / L8S1", "green"), 
        # ("/home/junhee/Sim2Real_Intentions/logs/28_05_2026_02_20_32/logs.txt", "3D-ResNet + slowdata / Ransac / L8S1", "green"),

        # ("/home/junhee/Sim2Real_Intentions/logs/25_05_2026_19_04_31/logs.txt", "3D-ResNet + slowdata / Recon / L8S2", "red"),
        # ("/home/junhee/Sim2Real_Intentions/logs/25_05_2026_19_07_14/logs.txt", "3D-ResNet + slowdata / Ransac / L8S2", "green"),

        # ("/home/junhee/Sim2Real_Intentions/logs/25_05_2026_19_08_12/logs.txt", "3D-ResNet + slowdata / Recon / L8S3", "blue"),
        # ("/home/junhee/Sim2Real_Intentions/logs/25_05_2026_19_09_52/logs.txt", "3D-ResNet + slowdata / Ransac / L8S3", "orange"),

        # ("/home/junhee/Sim2Real_Intentions/logs/26_05_2026_14_00_58/logs.txt", "3D-ResNet + slowdata / Recon / L8S4", "yellow"),
        # ("/home/junhee/Sim2Real_Intentions/logs/26_05_2026_14_00_59/logs.txt", "3D-ResNet + slowdata / Ransac / L8S4", "k"),

        # ("/home/junhee/Sim2Real_Intentions/logs/27_05_2026_01_02_53/logs.txt", "3D-ResNet + slowdata / Recon / L8S5", "blue"),
        # ("/home/junhee/Sim2Real_Intentions/logs/27_05_2026_01_02_55/logs.txt", "3D-ResNet + slowdata / Ransac / L8S5", "black"),

        # ("/home/junhee/Sim2Real_Intentions/logs/26_05_2026_14_02_08/logs.txt", "3D-ResNet + slowdata / Recon / L8S6", "purple"),
        # ("/home/junhee/Sim2Real_Intentions/logs/26_05_2026_14_02_09/logs.txt", "3D-ResNet + slowdata / Ransac / L8S6", "cyan"),

        # ("/home/junhee/Sim2Real_Intentions/logs/27_05_2026_00_04_58/logs.txt", "3D-ResNet + slowdata / Recon / L8S7", "green"),
        # ("/home/junhee/Sim2Real_Intentions/logs/27_05_2026_00_04_59/logs.txt", "3D-ResNet + slowdata / Ransac / L8S7", "orange"),

        # ("/home/junhee/Sim2Real_Intentions/logs/21_05_2026_13_18_00/logs.txt", "3D-ResNet + slowdata / Recon / L8S8","red"),
        # ("/home/junhee/Sim2Real_Intentions/logs/21_05_2026_13_18_11/logs.txt", "3D-ResNet + slowdata / Ransac / L8S8","blue"),

        # ("/home/junhee/Sim2Real_Intentions/logs/09_06_2026_03_23_03/logs.txt", "SlowBranchOnly_TrueOriginal / Ransac / 64 / Fast_x, Slow_L8S8", "magenta"),
        # ("/home/junhee/Sim2Real_Intentions/logs/09_06_2026_03_05_44/logs.txt", "FastBranchOnly_TrueOriginal / Ransac / 16 / Fast_16,Slow_x", "cyan"),

        #-------------------------------------------------------------------------
        # ("/home/junhee/Sim2Real_Intentions/logs/28_05_2026_02_17_00/logs.txt", "3D-ResNet + longfame / Recon / L8S1", "green"), 
        # ("/home/junhee/Sim2Real_Intentions/logs/28_05_2026_02_20_32/logs.txt", "3D-ResNet + longfame / Ransac / L8S1", "green"),

        # ("/home/junhee/Sim2Real_Intentions/logs/22_05_2026_21_11_39/logs.txt", "3D-ResNet + longfame / Recon / L16S1","green"),
        # ("/home/junhee/Sim2Real_Intentions/logs/22_05_2026_21_12_56/logs.txt", "3D-ResNet + longfame / Ransac / L16S1","yellow"),

        # ("/home/junhee/Sim2Real_Intentions/logs/01_06_2026_23_11_05/logs.txt", "3D-ResNet + longfame / Recon / L24S1","blue"),
        # ("/home/junhee/Sim2Real_Intentions/logs/01_06_2026_23_11_04/logs.txt", "3D-ResNet + longfame / Ransac / L24S1","red"),

        # ("/home/junhee/Sim2Real_Intentions/logs/22_05_2026_21_09_25/logs.txt", "3D-ResNet + longfame / Recon / L32S1","blue"),
        # ("/home/junhee/Sim2Real_Intentions/logs/22_05_2026_21_10_22/logs.txt", "3D-ResNet + longfame / Ransac / L32S1","red"),

        # ("/home/junhee/Sim2Real_Intentions/logs/29_05_2026_19_31_04/logs.txt", "3D-ResNet + longfame / Recon / L40S1","blue"),
        # ("/home/junhee/Sim2Real_Intentions/logs/29_05_2026_19_31_48/logs.txt", "3D-ResNet + longfame / Ransac / L40S1","red"),

        # ("/home/junhee/Sim2Real_Intentions/logs/27_05_2026_11_27_22/logs.txt", "3D-ResNet + longfame / Recon / L48S1","green"),
        # ("/home/junhee/Sim2Real_Intentions/logs/27_05_2026_11_28_14/logs.txt", "3D-ResNet + longfame / Ransac / L48S1","red"),

        # ("/home/junhee/Sim2Real_Intentions/logs/27_05_2026_11_23_32/logs.txt", "3D-ResNet + longfame / Recon / L56S1", "green"),
        # ("/home/junhee/Sim2Real_Intentions/logs/27_05_2026_11_23_25/logs.txt", "3D-ResNet + longfame / Ransac / L56S1", "purple"),

        # ("/home/junhee/Sim2Real_Intentions/logs/23_05_2026_12_54_52/logs.txt", "3D-ResNet + longfame / Recon / L64S1", "purple"),
        # ("/home/junhee/Sim2Real_Intentions/logs/23_05_2026_12_53_49/logs.txt", "3D-ResNet + longfame / Ransac / L64S1", "cyan"),

        # ("/home/junhee/Sim2Real_Intentions/logs/02_06_2026_11_36_49/logs.txt", "3D-ResNet + longfame / Ransac / L72S1", "green"),

        # ("/home/junhee/Sim2Real_Intentions/logs/02_06_2026_11_44_29/logs.txt", "3D-ResNet + longfame / Ransac / L80S1", "red"),
        
        #---------------------------------------------------------
        # ("/home/junhee/sim2real_original/Sim2Real_Intentions/logs/12_05_2026_15_42_18/logs.txt", "DIR-NET(IP) / recon_ransac_0511_003819 / pr45  / table_base", "red"),
        # ("/home/junhee/Sim2Real_Intentions/logs/11_05_2026_05_44_52/logs.txt","slowfast / gating / recon_ransac_0511_003819 / pr45 / table_base(vertical)", "blue"),
        # ("/home/junhee/Sim2Real_Intentions/logs/31_05_2026_15_08_11/logs.txt", "Fast_recon_Slow_ransac_v3", "green"),
        # ("/home/junhee/Sim2Real_Intentions/logs/02_06_2026_21_04_41/logs.txt", "slowfast / simple_concat / Ransac / Fast_16, Slow_L8S8", "red"),
        # ("/home/junhee/Sim2Real_Intentions/logs/02_06_2026_23_40_22/logs.txt", "fast_recon_slow_ransac_concat", "blue"),

        # ("/home/junhee/sim2real_original/Sim2Real_Intentions/logs/04_04_2026_23_48_21/logs.txt", "DIR-Net / recon", "red"),
        # ("/home/junhee/sim2real_original/Sim2Real_Intentions/logs/04_04_2026_19_03_21/logs.txt", "DIR-Net / ransac", "blue"),

        # ------------------------------------------------------
        # ("/home/junhee/Sim2Real_Intentions/logs/03_06_2026_19_00_25/logs.txt", "slowfast_original / Ransac / Fast_16, Slow_L4S4", "red"),
        # ("/home/junhee/Sim2Real_Intentions/logs/03_06_2026_13_32_02/logs.txt", "slowfast_original / Ransac / Fast_16, Slow_L8S8", "blue"),
        # ("/home/junhee/Sim2Real_Intentions/logs/04_06_2026_18_06_30/logs.txt", "slowfast_original / Ransac / Fast_16, Slow_L16S4", "orange"),

        # ("/home/junhee/Sim2Real_Intentions/logs/05_06_2026_13_13_49/logs.txt", "slowfast_true_original / Ransac / Fast_8, Slow_L8S8", "red"),
        # ("/home/junhee/Sim2Real_Intentions/logs/05_06_2026_13_06_11/logs.txt", "slowfast_true_original / Ransac / 64 / Fast_16, Slow_L16S4", "blue"),
        # ("/home/junhee/Sim2Real_Intentions/logs/05_06_2026_03_37_30/logs.txt", "slowfast_true_original / Ransac / Fast_16, Slow_L8S8", "green"),

        # ("/home/junhee/Sim2Real_Intentions/logs/05_06_2026_21_40_53/logs.txt", "slowfast_true_original / Ransac / 128 / Fast_32, Slow_L4S32", "purple"),
        # ("/home/junhee/Sim2Real_Intentions/logs/05_06_2026_21_44_08/logs.txt", "slowfast_true_original / Ransac / 128 / Fast_16, Slow_L16S16", "cyan"),
        # ("/home/junhee/Sim2Real_Intentions/logs/05_06_2026_21_45_16/logs.txt", "slowfast_true_original / Ransac / 128 / Fast_16, Slow_L16S8", "yellow"),

        # ("/home/junhee/Sim2Real_Intentions/logs/06_06_2026_06_56_47/logs.txt", "slowfast_true_original / Ransac / 64 / Fast_32, Slow_L2S32 / slow_experiment", "gray"),
        # ("/home/junhee/Sim2Real_Intentions/logs/06_06_2026_06_55_31/logs.txt", "slowfast_true_original / Ransac / 64 / Fast_16, Slow_L4S16 / fast_experiment", "magenta"),
        # ("/home/junhee/Sim2Real_Intentions/logs/05_06_2026_13_13_49/logs.txt", "slowfast_true_original / Ransac / 64 / Fast_8, Slow_L8S8 / fast_experiment", "red"),
        # ("/home/junhee/Sim2Real_Intentions/logs/06_06_2026_06_57_03/logs.txt", "slowfast_true_original / Ransac / 64 / Fast_4, Slow_L16S4 / fast_experiment", "black"),
        # ("/home/junhee/Sim2Real_Intentions/logs/06_06_2026_13_08_07/logs.txt", "slowfast_true_original / Ransac / 64 / Fast_2, Slow_L32S2 / fast_experiment", "pink"),

        # ("/home/junhee/Sim2Real_Intentions/logs/05_06_2026_13_13_49/logs.txt", "slowfast_true_original / Ransac / 64 / Fast_8, Slow_L8S8 / slow_experiment", "red"),
        # ("/home/junhee/Sim2Real_Intentions/logs/05_06_2026_03_37_30/logs.txt", "slowfast_true_original / Ransac / 64 / Fast_16, Slow_L8S8 / slow_experiment", "green"),

        # ("/home/junhee/Sim2Real_Intentions/logs/06_06_2026_19_50_33/logs.txt", "SlowBranchOnly_TrueOriginal / Ransac / 64 / Fast_x, Slow_L4S16", "gray"), 
        # ("/home/junhee/Sim2Real_Intentions/logs/06_06_2026_19_50_38/logs.txt", "SlowBranchOnly_TrueOriginal / Ransac / 64 / Fast_x, Slow_L8S8", "magenta"),
        # ("/home/junhee/Sim2Real_Intentions/logs/06_06_2026_19_50_42/logs.txt", "SlowBranchOnly_TrueOriginal / Ransac / 64 / Fast_x, Slow_L16S4", "cyan"),

        # ("/home/junhee/Sim2Real_Intentions/logs/06_06_2026_23_25_12/logs.txt", "FastBranchOnly_TrueOriginal / Recon / Fast_4, Slow_x","red"),
        # ("/home/junhee/Sim2Real_Intentions/logs/06_06_2026_23_25_14/logs.txt", "FastBranchOnly_TrueOriginal / Recon / Fast_8, Slow_x","green"),
        # ("/home/junhee/Sim2Real_Intentions/logs/06_06_2026_23_25_43/logs.txt", "FastBranchOnly_TrueOriginal / Recon / Fast_16, Slow_x","blue"),

        # ("/home/junhee/Sim2Real_Intentions/logs/07_06_2026_02_23_09/logs.txt", "DIP-NET / Recon / L2S32", "red"),
        # ("/home/junhee/Sim2Real_Intentions/logs/07_06_2026_02_23_11/logs.txt", "DIP-NET / Recon / L4S16", "green"),
        # ("/home/junhee/Sim2Real_Intentions/logs/07_06_2026_02_23_13/logs.txt", "DIP-NET / Recon / L8S8", "blue"),
        # ("/home/junhee/Sim2Real_Intentions/logs/07_06_2026_02_24_51/logs.txt", "DIP-NET / Recon / L16S4", "orange"),
        # ("/home/junhee/Sim2Real_Intentions/logs/07_06_2026_14_27_06/logs.txt", "DIP-NET / Recon / L32S2", "purple"),

        # ("/home/junhee/Sim2Real_Intentions/logs/07_06_2026_11_32_26/logs.txt", "DIP-NET / Recon / L2S32 / Fast 16", "k"),

        # ("/home/junhee/Sim2Real_Intentions/logs/07_06_2026_14_03_41/logs.txt", "DIP-NET / Recon / L8S8 / Fast 16","gray"),

        # ("/home/junhee/Sim2Real_Intentions/logs/07_06_2026_20_37_45/logs.txt", "DIP-NET / Ransac / L2S32", "m")

        # ("/home/junhee/Sim2Real_Intentions/logs/07_06_2026_14_03_41/logs.txt", "slowfast_true_original / Recon / Fast 16_Slow_L8S8", "orange"), # 예전에 1epoch까지만 한거
        # ("/home/junhee/Sim2Real_Intentions/logs/08_06_2026_01_19_37/logs.txt", "slowfast_true_original / Recon / Fast 16_Slow_L8S8", "blue"), # 지금 진행중

        # ("/home/junhee/Sim2Real_Intentions/logs/08_06_2026_06_47_57/logs.txt", "slowfast_true_original / Recon / Fast 16_Slow_L8S8 / datagrgumentation", "red"),

        # -----------------------------------최종 모델--------------------------------------------------------------------
        # ("/home/junhee/Sim2Real_Intentions/logs/14_04_2026_23_05_38/logs.txt", "Vedio-Net / Depth_Recon","darkgreen"),
        # ("/home/junhee/sim2real_original/Sim2Real_Intentions/logs/04_04_2026_23_48_21/logs.txt", "DIR-NET(IP) / depth_recon", "navy"),
        # ("/home/junhee/Sim2Real_Intentions/logs/21_05_2026_13_18_11/logs.txt", "3D-ResNet + slowdata / Ransac / L8S8","blue"),
        # ("/home/junhee/Sim2Real_Intentions/logs/09_06_2026_03_05_44/logs.txt", "FastBranchOnly_TrueOriginal / Ransac /  Fast_16,Slow_x", "cyan"),
        ("/home/junhee/Sim2Real_Intentions/logs/05_06_2026_03_37_30/logs.txt", "slowfast_true_original / Ransac /  Fast_16, Slow_L8S8", "green"),
        ]

    # groups: number of models per visual group (adds spacing between groups in bar charts)
    # e.g. [6, 6] = first 6 are DIR-NET, next 6 are DRAG-Net -> separated by a visible gap
    # groups = [1,1,1]  # adjust if you add/remove entries in log_file_paths
    
    # groups = [2,2,2,2,2,2,2,2] 
    groups = [1,1,1,1] 
    
    # 막대그래프 색상 토글: True면 그라데이션, False면 꺾은선 그래프와 동일한 색상 사용
    use_gradient_colors = True

    # ─────────────────────────────────────────────────────────────────────────
    # BEST EPOCH CRITERION
    # ─────────────────────────────────────────────────────────────────────────
    # None   → highest average F1 across all cases_of_interest (original)
    # str    → dataset name to maximise. Case-insensitive.
    #          e.g. 'Real_Ego_0219_Data_test'
    #               'D435_intention_Real_Ego_HCL_jello_test_unfilled'
    # BEST_EPOCH_CRITERION = 'Real_Ego_0219_Data_test'
    BEST_EPOCH_CRITERION = None
    # cases_of_interest for best_average calculation (from process_logs.py)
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

    all_f1_data = {}
    all_prec_data = {}
    all_recall_data = {}
    all_best_data = {}
    
    # Generate save directory with current timestamp
    save_dir = os.path.join("plot", datetime.now().strftime("%Y%m%d_%H%M%S"))
    
    for log_path, legend_name, color in log_file_paths:
        if not os.path.exists(log_path):
            print(f"Warning: Skipping {log_path} (not found)")
            continue
            
        print(f"Reading logs from {log_path}...")
        
        # For epoch-line plots (uses filtered targets)
        f1_filtered, prec_filtered, recall_filtered = parse_logs(log_path)
        if f1_filtered:
            all_f1_data[legend_name] = (f1_filtered, color)
        if prec_filtered:
            all_prec_data[legend_name] = (prec_filtered, color)
        if recall_filtered:
            all_recall_data[legend_name] = (recall_filtered, color)
        
        # For best-average bar chart (uses all datasets + cases_of_interest)
        f1_all, prec_all, recall_all = parse_logs_all(log_path)
        if f1_all:
            best_epoch_num, best_f1, best_prec, best_recall = find_best_average_epoch(
                f1_all, prec_all, recall_all, cases_of_interest,
                best_epoch_criterion=BEST_EPOCH_CRITERION
            )
            
            print(log_path)
            if "2025_11_25_12_12_30_0402" in log_path:
                #/home/hochang/workspace/Sim2Real_Intentions/model_test_intention_0219_data.py
                best_f1["Real_Ego_0219_Data_Test"] = [0.79418886, 0.6007604, 0.5986395]
                best_prec["Real_Ego_0219_Data_Test"] = [0.73214287, 0.8061224, 0.5398773]
                best_recall["Real_Ego_0219_Data_Test"] = [0.8675143, 0.4790419, 0.67346936] # Added based on log format
            
            # if "04_04_2026_23_48_21" in log_path: # DIR-NET(intention_prediction) / Depth_Recon
            #     # /home/nmail-njh/Sim2Real_Intentions/model_test_intention_dir-net_intention_only.py
            #     best_f1["Real_Ego_0219_Data_test"] = [0.89693594, 0.761062, 0.6691176]
            #     best_prec["Real_Ego_0219_Data_test"] = [0.9470588, 0.7413793, 0.6453901]
            #     best_recall["Real_Ego_0219_Data_test"] = [0.8518519, 0.7818182, 0.6946565]

            # if "05_04_2026_13_53_37" in log_path: # DIR-NET(intention_prediction) / Depth_Recon_Ransac
            #     # /home/nmail-njh/Sim2Real_Intentions/model_test_intention_dir-net_intention_only.py
            #     best_f1["Real_Ego_0219_Data_test"] = [0.90638304, 0.7111111, 0.44324327]
            #     best_prec["Real_Ego_0219_Data_test"] = [0.930131, 0.8296296, 0.338843]
            #     best_recall["Real_Ego_0219_Data_test"] = [0.88381743, 0.62222224, 0.640625]
                
            all_best_data[legend_name] = (best_epoch_num, best_f1, best_prec, best_recall, color)
            print(f"  Best average epoch: {best_epoch_num}")
    
    if all_f1_data or all_prec_data or all_recall_data:
        plot_metrics(all_f1_data, all_prec_data, all_recall_data, save_dir)
    
    if all_best_data:
        plot_best_average_bar(all_best_data, save_dir, groups=groups, use_gradient_colors=use_gradient_colors)
        # inject criterion description into markdown header
        if BEST_EPOCH_CRITERION is None:
            save_best_results_md._criterion_note = 'highest avg F1 across all `cases_of_interest` datasets'
        else:
            save_best_results_md._criterion_note = f'highest F1 on `{BEST_EPOCH_CRITERION}`'
        save_best_results_md(all_best_data, save_dir)
    
    if not all_f1_data and not all_best_data:
        print("No metrics extracted from any logs.")
        
    # Save a backup of the current script
    if os.path.exists(save_dir):
        import shutil
        current_script_path = os.path.abspath(__file__)
        backup_path = os.path.join(save_dir, os.path.basename(current_script_path))
        shutil.copy2(current_script_path, backup_path)
        print(f"Saved a backup of this script to {backup_path}")
