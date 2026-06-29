
import sys, os
sys.path.append('.')
from data_process.data_process_recon import Depth_Recon_Hard
from data_process.data_process_utils import find_str

def test_boundaries():
    # Setup dummy data structure
    x_dic = {
        "folder1/00.png": {"cls_label": 1},
        "folder1/01.png": {"cls_label": 1},
        "folder2/00.png": {"cls_label": 2},
        "folder2/01.png": {"cls_label": 2},
    }
    
    # Mocking self.x_path and self.x_labels as they would appear after import_cls_file_new
    dataset = Depth_Recon_Hard({}, [224, 224], 2, False)
    dataset.x_path = list(x_dic.keys())
    dataset.x_labels = [x_dic[p] for p in dataset.x_path]
    
    print(f"Dataset path list: {dataset.x_path}")
    
    for i in range(len(dataset)):
        path = dataset.x_path[i]
        mother, _ = find_str(path)
        
        # This part simulates the logic in __getitem__
        actual_idx = i
        if actual_idx == 0:
            prev_label = dataset.x_labels[actual_idx]['cls_label']
        else:
            prev_label = dataset.x_labels[actual_idx - 1]['cls_label']
            prev_mother, _ = find_str(dataset.x_path[actual_idx - 1])
            if prev_mother != mother:
                print(f"BUG DETECTED at index {i}: Current mother '{mother}', Prev mother '{prev_mother}'. Prev label {prev_label} taken from different video!")
            else:
                print(f"Index {i}: Same mother '{mother}'. Prev label {prev_label} is safe.")

if __name__ == "__main__":
    test_boundaries()
