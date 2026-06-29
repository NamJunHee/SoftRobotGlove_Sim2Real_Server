import os
path = '/home/nmail-njh/Sim2Real_Intentions/24_06_2024_12_01_58'
print("Exists:", os.path.exists(path))
print("Files:", os.listdir(path))
print("Label file exists:", os.path.isfile(os.path.join(path, "label.txt")))
