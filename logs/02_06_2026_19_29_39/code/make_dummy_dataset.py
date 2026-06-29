import os
import numpy as np
import cv2
np.random.seed(42)

root = 'test_dataset'
os.makedirs(f'{root}/images', exist_ok=True)
os.makedirs(f'{root}/depth_png', exist_ok=True)

N = 100
H, W = 224, 224

# RGB 이미지 생성
for i in range(N):
    img = np.random.randint(0, 256, (H, W, 3), dtype=np.uint8)
    cv2.imwrite(f'{root}/images/{i:04d}.png', img)

# Depth 이미지 생성 (0~1000, uint16)
for i in range(N):
    depth = np.random.randint(0, 1000, (H, W), dtype=np.uint16)
    cv2.imwrite(f'{root}/depth_png/{i:04d}.png', depth)

# 라벨 생성 (0,1,2 중 랜덤)
labels = np.random.randint(0, 3, N)
with open(f'{root}/label.txt', 'w') as f:
    for i, l in enumerate(labels):
        f.write(f'{i}\t{l}\n')

print('Dummy dataset 생성 완료:', root)
