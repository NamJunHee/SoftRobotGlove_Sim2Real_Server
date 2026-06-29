import cv2
from PIL import Image
import numpy as np
from imgaug import augmenters as iaa
import imgaug as ia

augs_test = iaa.Sequential([
    iaa.Resize({
        "height": 224,
        "width": 224
    }, interpolation='nearest'),
])

det_tf = augs_test.to_deterministic()

img_path = '/mnt/RobustIntentionData230511/intention_data_stereo_height_15_noisy_moves/41/images/20.png'

img_cv2 = cv2.imread(img_path)
img_cv2 = cv2.cvtColor(img_cv2, cv2.COLOR_BGR2RGB)
img_cv2 = cv2.resize(img_cv2, (224, 224), interpolation=cv2.INTER_NEAREST)
print(img_cv2.shape)

img_pil = Image.open(img_path).convert('RGB')
img_pil = np.array(img_pil)
img_pil = det_tf.augment_image(img_pil)
print(img_pil.shape)

if np.array_equal(img_cv2, img_pil):
    print('They are the same!')
else :
    print("NOT SAME!")