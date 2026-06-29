import os, sys
import cv2
import numpy as np
import re
import random
import torch
from tqdm import tqdm
import matplotlib.pyplot as plt
import pandas as pd

color_code = {'hand': [255, 178, 255],
              'arm': [255, 255, 255],
              'obj': [0, 0, 0],
              'background_obj' : [255,0,0],
              'background': [0, 255, 0],
              'table': [178,255,0]}

def get_color_mask(object_index, nc=None):
    """ Colors each index differently. Useful for visualizing semantic masks

        @param object_index: a [H x W] numpy array of ints from {0, ..., nc-1}
        @param nc: total number of colors. If None, this will be inferred by masks

        @return: a [H x W x 3] numpy array of dtype np.uint8
    """
    object_index = object_index.astype(int)

    if nc is None:
        NUM_COLORS = object_index.max() + 1
    else:
        NUM_COLORS = nc

    cm = plt.get_cmap('gist_rainbow')
    colors = [cm(1. * i / NUM_COLORS) for i in range(NUM_COLORS)]

    color_mask = np.zeros(object_index.shape + (3,)).astype(np.uint8)
    for i in np.unique(object_index):
        if i == 0 or i == -1:
            continue
        color_mask[object_index == i, :] = np.array(colors[i][:3]) * 255

    return color_mask

def array_to_tensor(array):
    """ Converts a numpy.ndarray (N x H x W x C) to a torch.FloatTensor of shape (N x C x H x W)
        OR
        converts a nump.ndarray (H x W x C) to a torch.FloatTensor of shape (C x H x W)
    """

    if array.ndim == 4: # NHWC
        tensor = torch.from_numpy(array).permute(0,3,1,2).float()
    elif array.ndim == 3: # HWC
        tensor = torch.from_numpy(array).permute(2,0,1).float()
    else: # everything else
        tensor = torch.from_numpy(array).float()

    return tensor


def add_noise_to_depth(depth_img, noise_params):
    """ Add noise to depth image.
        This is adapted from the DexNet 2.0 code.
        Their code: https://github.com/BerkeleyAutomation/gqcnn/blob/75040b552f6f7fb264c27d427b404756729b5e88/gqcnn/sgd_optimizer.py

        @param depth_img: a [H x W] set of depth z values
    """
    depth_img = depth_img.copy()

    # Multiplicative noise: Gamma random variable
    multiplicative_noise = np.random.gamma(noise_params['gamma_shape'], noise_params['gamma_scale'])
    depth_img = multiplicative_noise * depth_img

    return depth_img

def add_noise_to_depth_static(depth_img, multiplicative_noise):
    """ Add noise to depth image.
        This is adapted from the DexNet 2.0 code.
        Their code: https://github.com/BerkeleyAutomation/gqcnn/blob/75040b552f6f7fb264c27d427b404756729b5e88/gqcnn/sgd_optimizer.py

        @param depth_img: a [H x W] set of depth z values
    """
    depth_img = depth_img.copy()

    # Multiplicative noise: Gamma random variable
    depth_img = multiplicative_noise * depth_img

    return depth_img

def add_noise_to_depth_static_z(depth_img, gp_rescale_factor, gp_scale):
    """ Add noise to depth image.
        This is adapted from the DexNet 2.0 code.
        Their code: https://github.com/BerkeleyAutomation/gqcnn/blob/75040b552f6f7fb264c27d427b404756729b5e88/gqcnn/sgd_optimizer.py

        @param depth_img: a [H x W] set of depth z values
    """
    depth_img = depth_img.copy()
    depth_img_ref = depth_img.copy()
 
    H,W = depth_img.shape

    # Additive noise: Gaussian process, approximated by zero-mean anisotropic Gaussian random variable,
    #                 which is rescaled with bicubic interpolation.

    small_H, small_W = (np.array([H, W]) / gp_rescale_factor).astype(int)
    additive_noise = np.random.normal(loc=0.0, scale=gp_scale, size=(small_H, small_W))
    additive_noise = cv2.resize(additive_noise, (W, H), interpolation=cv2.INTER_CUBIC)
    # print('additive noise : ', additive_noise)
    # print('addtive noise shape : ', additive_noise.shape)
    # print(depth_img_ref > 0)
    # print(depth_img[depth_img_ref > 0])
    # print(depth_img[depth_img_ref > 0].shape)
    # assert False
    depth_img[depth_img_ref > 0] += additive_noise[depth_img_ref > 0]

    return depth_img

def add_noise_to_depth_z(depth_img, noise_params):
    """ Add noise to depth image.
        This is adapted from the DexNet 2.0 code.
        Their code: https://github.com/BerkeleyAutomation/gqcnn/blob/75040b552f6f7fb264c27d427b404756729b5e88/gqcnn/sgd_optimizer.py

        @param depth_img: a [H x W] set of depth z values
    """
    depth_img = depth_img.copy()
    depth_img_ref = depth_img.copy()
 
    H,W = depth_img.shape

    # Additive noise: Gaussian process, approximated by zero-mean anisotropic Gaussian random variable,
    #                 which is rescaled with bicubic interpolation.
    gp_rescale_factor = np.random.randint(noise_params['gp_rescale_factor_range'][0],
                                          noise_params['gp_rescale_factor_range'][1])
    gp_scale = np.random.uniform(noise_params['gaussian_scale_range'][0],
                                 noise_params['gaussian_scale_range'][1])

    small_H, small_W = (np.array([H, W]) / gp_rescale_factor).astype(int)
    additive_noise = np.random.normal(loc=0.0, scale=gp_scale, size=(small_H, small_W))
    additive_noise = cv2.resize(additive_noise, (W, H), interpolation=cv2.INTER_CUBIC)
    depth_img[depth_img_ref > 0] += additive_noise[depth_img_ref > 0]
    
    return depth_img

def dropout_random_ellipses(depth_img, noise_params):
    """ Randomly drop a few ellipses in the image for robustness.
        This is adapted from the DexNet 2.0 code.
        Their code: https://github.com/BerkeleyAutomation/gqcnn/blob/75040b552f6f7fb264c27d427b404756729b5e88/gqcnn/sgd_optimizer.py

        @param depth_img: a [H x W] set of depth z values
    """
    depth_img = depth_img.copy()

    # Sample number of ellipses to dropout
    num_ellipses_to_dropout = np.random.poisson(noise_params['ellipse_dropout_mean'])

    # Sample ellipse centers
    nonzero_pixel_indices = np.array(np.where(depth_img > 0)).T # Shape: [#nonzero_pixels x 2]
    
    if nonzero_pixel_indices.shape[0] == 0:
        return depth_img

    dropout_centers_indices = np.random.choice(nonzero_pixel_indices.shape[0], size=num_ellipses_to_dropout)
    dropout_centers = nonzero_pixel_indices[dropout_centers_indices, :] # Shape: [num_ellipses_to_dropout x 2]

    # Sample ellipse radii and angles
    x_radii = np.random.gamma(noise_params['ellipse_gamma_shape'], noise_params['ellipse_gamma_scale'], size=num_ellipses_to_dropout)
    y_radii = np.random.gamma(noise_params['ellipse_gamma_shape'], noise_params['ellipse_gamma_scale'], size=num_ellipses_to_dropout)
    angles = np.random.randint(0, 360, size=num_ellipses_to_dropout)

    # Dropout ellipses
    for i in range(num_ellipses_to_dropout):
        center = dropout_centers[i, :]
        x_radius = np.round(x_radii[i]).astype(int)
        y_radius = np.round(y_radii[i]).astype(int)
        angle = angles[i]

        # dropout the ellipse
        mask = np.zeros_like(depth_img)
        mask = cv2.ellipse(mask, tuple(center[::-1]), (x_radius, y_radius), angle=angle, startAngle=0, endAngle=360, color=1, thickness=-1)
        depth_img[mask == 1] = 0

    return depth_img
def mask_to_tight_box_pytorch(mask):
    """ Return bbox given mask

        @param mask: a [H x W] torch tensor
    """
    a = torch.nonzero(mask)
    bbox = torch.min(a[:, 1]), torch.min(a[:, 0]), torch.max(a[:, 1]), torch.max(a[:, 0])
    return bbox  # x_min, y_min, x_max, y_max


def mask_to_tight_box(mask):
    if type(mask) == torch.Tensor:
        return mask_to_tight_box_pytorch(mask)
    elif type(mask) == np.ndarray:
        return mask_to_tight_box_numpy(mask)
    else:
        raise Exception(f"Data type {type(mask)} not understood for mask_to_tight_box...")

def mask_to_tight_box_numpy(mask):
    """ Return bbox given mask

        @param mask: a [H x W] numpy array
    """
    a = np.transpose(np.nonzero(mask))
    bbox = np.min(a[:, 1]), np.min(a[:, 0]), np.max(a[:, 1]), np.max(a[:, 0])
    return bbox  # x_min, y_min, x_max, y_max

def random_morphological_transform(label, noise_params):
    """ Randomly erode/dilate the label

        @param label: a [H x W] numpy array of {0, 1}
    """

    num_tries = 0
    valid_transform = False
    while not valid_transform:

        if num_tries >= noise_params['max_augmentation_tries']:
            #print('Morph: Exhausted number of augmentation tries...')
            return label

        # Sample whether we do erosion or dilation, and kernel size for that
        x_min, y_min, x_max, y_max = mask_to_tight_box(label)
        sidelength = np.mean([x_max - x_min, y_max - y_min])

        morphology_kernel_size = 0; num_ksize_tries = 0;
        while morphology_kernel_size == 0:
            if num_ksize_tries >= 50: # 50 tries for this
                #print(f'Morph: Exhausted number of augmentation tries... Sidelength: {sidelength}')
                return label

            dilation_percentage = np.random.beta(noise_params['label_dilation_alpha'],
                                                 noise_params['label_dilation_beta'])
            morphology_kernel_size = int(round(sidelength * dilation_percentage))

            num_ksize_tries += 1

        iterations = np.random.randint(1, noise_params['morphology_max_iters']+1)

        # Erode/dilate the mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morphology_kernel_size, morphology_kernel_size))
        if np.random.rand() < 0.5:
            morphed_label = cv2.erode(label, kernel, iterations=iterations)
        else:
            morphed_label = cv2.dilate(label, kernel, iterations=iterations)

        # Make sure there the mass is reasonable
        if (np.count_nonzero(morphed_label) / morphed_label.size > 0.001) and \
           (np.count_nonzero(morphed_label) / morphed_label.size < 0.98):
            valid_transform = True

        num_tries += 1

    return morphed_label

def build_matrix_of_indices(height, width):
    """ Builds a [height, width, 2] numpy array containing coordinates.

        @return: 3d array B s.t. B[..., 0] contains y-coordinates, B[..., 1] contains x-coordinates
    """
    return np.indices((height, width), dtype=np.float32).transpose(1,2,0)

def rotate(img, angle, center=None, interpolation=cv2.INTER_LINEAR):
    """ Rotate img <angle> degrees counter clockwise w.r.t. center of image

        @param img: a [H x W x C] image (could be an RGB image, flow image, or label image)
    """
    H, W = img.shape[:2]
    if center is None:
        center = (W//2, H//2)
    M = cv2.getRotationMatrix2D(center, angle, 1)
    return cv2.warpAffine(img, M, (W, H), flags=interpolation)

def random_rotation(label, noise_params):
    """ Randomly rotate mask

        @param label: a [H x W] numpy array of {0, 1}
    """
    #print(label.shape)
    #assert False
    H, W = label.shape

    num_tries = 0
    valid_transform = False
    while not valid_transform:

        if num_tries >= noise_params['max_augmentation_tries']:
            #print('Rotate: Exhausted number of augmentation tries...')
            return label

        # Rotate about center of box
        pixel_indices = build_matrix_of_indices(H, W)
        h_idx, w_idx = np.where(label)
        mean = np.mean(pixel_indices[h_idx, w_idx, :], axis=0) # Shape: [2]. y_center, x_center

        # Sample an angle
        applied_angle = np.random.uniform(-noise_params['rotation_angle_max'],
                                           noise_params['rotation_angle_max'])

        rotated_label = rotate(label, applied_angle, center=tuple(mean[::-1]), interpolation=cv2.INTER_NEAREST)

        # Make sure the mass is reasonable
        if (np.count_nonzero(rotated_label) / rotated_label.size > 0.001) and \
           (np.count_nonzero(rotated_label) / rotated_label.size < 0.98):
            valid_transform = True

        num_tries += 1

    return rotated_label

def translate(img, tx, ty, interpolation=cv2.INTER_LINEAR):
    """ Translate img by tx, ty

        @param img: a [H x W x C] image (could be an RGB image, flow image, or label image)
    """
    H, W = img.shape[:2]
    M = np.array([[1,0,tx],
                  [0,1,ty]], dtype=np.float32)
    return cv2.warpAffine(img, M, (W, H), flags=interpolation)

def random_translation(label, noise_params):
    """ Randomly translate mask

        @param label: a [H x W] numpy array of {0, 1}
    """

    num_tries = 0
    valid_transform = False
    while not valid_transform:

        if num_tries >= noise_params['max_augmentation_tries']:
            #print('Translate: Exhausted number of augmentation tries...')
            return label

        # Get tight bbox of mask
        x_min, y_min, x_max, y_max = mask_to_tight_box(label)
        sidelength = max(x_max - x_min, y_max - y_min)

        # sample translation pixels
        translation_percentage = np.random.beta(noise_params['translation_alpha'],
                                                noise_params['translation_beta'])
        translation_percentage = max(translation_percentage, noise_params['translation_percentage_min'])
        translation_max = int(round(translation_percentage * sidelength))
        translation_max = max(translation_max, 1) # To make sure things don't error out

        tx = np.random.randint(-translation_max, translation_max)
        ty = np.random.randint(-translation_max, translation_max)

        translated_label = translate(label, tx, ty, interpolation=cv2.INTER_NEAREST)

        # Make sure the mass is reasonable
        if (np.count_nonzero(translated_label) / translated_label.size > 0.001) and \
           (np.count_nonzero(translated_label) / translated_label.size < 0.98):
            valid_transform = True

        num_tries += 1

    return translated_label

def random_add(label, noise_params):
    """ Randomly add part of mask

        @param label: a [H x W] numpy array of {0, 1}
    """
    H, W = label.shape

    num_tries = 0
    valid_transform = False
    while not valid_transform:
        if num_tries >= noise_params['max_augmentation_tries']:
            #print('Add: Exhausted number of augmentation tries...')
            return label

        added_label = label.copy()

        # Sample add percentage
        add_percentage = np.random.uniform(noise_params['add_percentage_min'],
                                           noise_params['add_percentage_max'])

        x_min, y_min, x_max, y_max = mask_to_tight_box(label)

        # Sample translation from center
        translation_percentage_x = np.random.uniform(0, 2*add_percentage)
        tx = int(round( (x_max - x_min) * translation_percentage_x ))
        translation_percentage_y = np.random.uniform(0, 2*add_percentage)
        ty = int(round( (y_max - y_min) * translation_percentage_y ))

        if np.random.rand() < 0.5: # choose x direction

            sidelength = x_max - x_min
            ty = np.random.choice([-1, 1]) * ty # mask will be moved to the left/right. up/down doesn't matter

            if np.random.rand() < 0.5: # mask copied from the left.
                x = int(round(add_percentage * sidelength)) + x_min
                try:
                    temp = added_label[y_min+ty : y_max+1+ty, x_min-tx : x-tx]
                    added_label[y_min+ty : y_max+1+ty, x_min-tx : x-tx] = np.logical_or(temp, added_label[y_min : y_max+1, x_min : x])
                except ValueError as e: # indices were out of bounds
                    num_tries += 1
                    continue
            else: # mask copied from the right
                x = x_max - int(round(add_percentage * sidelength))
                try:
                    temp = added_label[y_min+ty : y_max+1+ty, x+tx : x_max+1+tx]
                    added_label[y_min+ty : y_max+1+ty, x+tx : x_max+1+tx] = np.logical_or(temp, added_label[y_min : y_max+1, x : x_max+1])
                except ValueError as e: # indices were out of bounds
                    num_tries += 1
                    continue

        else: # choose y direction

            sidelength = y_max - y_min
            tx = np.random.choice([-1, 1]) * tx # mask will be moved up/down. lef/right doesn't matter

            if np.random.rand() < 0.5:  # from the top
                y = int(round(add_percentage * sidelength)) + y_min
                try:
                    temp = added_label[y_min-ty : y-ty, x_min+tx : x_max+1+tx]
                    added_label[y_min-ty : y-ty, x_min+tx : x_max+1+tx] = np.logical_or(temp, added_label[y_min : y, x_min : x_max+1])
                except ValueError as e: # indices were out of bounds
                    num_tries += 1
                    continue
            else: # from the bottom
                y = y_max - int(round(add_percentage * sidelength))
                try:
                    temp = added_label[y+ty : y_max+1+ty, x_min+tx : x_max+1+tx]
                    added_label[y+ty : y_max+1+ty, x_min+tx : x_max+1+tx] = np.logical_or(temp, added_label[y : y_max+1, x_min : x_max+1])
                except ValueError as e: # indices were out of bounds
                    num_tries += 1
                    continue

        # Make sure the mass is reasonable
        if (np.count_nonzero(added_label) / added_label.size > 0.001) and \
           (np.count_nonzero(added_label) / added_label.size < 0.98):
            valid_transform = True

        num_tries += 1

    return added_label


def random_cut(label, noise_params):
    """ Randomly cut part of mask

        @param label: a [H x W] numpy array of {0, 1}
    """

    H, W = label.shape

    num_tries = 0
    valid_transform = False
    while not valid_transform:

        if num_tries >= noise_params['max_augmentation_tries']:
            # print('Cut: Exhausted number of augmentation tries...')
            return label

        cut_label = label.copy()

        # Sample cut percentage
        cut_percentage = np.random.uniform(noise_params['cut_percentage_min'],
                                           noise_params['cut_percentage_max'])

        x_min, y_min, x_max, y_max = mask_to_tight_box(label)
        if np.random.rand() < 0.5:  # choose width

            sidelength = x_max - x_min
            if np.random.rand() < 0.5:  # from the left
                x = int(round(cut_percentage * sidelength)) + x_min
                cut_label[y_min:y_max + 1, x_min:x] = 0
            else:  # from the right
                x = x_max - int(round(cut_percentage * sidelength))
                cut_label[y_min:y_max + 1, x:x_max + 1] = 0

        else:  # choose height

            sidelength = y_max - y_min
            if np.random.rand() < 0.5:  # from the top
                y = int(round(cut_percentage * sidelength)) + y_min
                cut_label[y_min:y, x_min:x_max + 1] = 0
            else:  # from the bottom
                y = y_max - int(round(cut_percentage * sidelength))
                cut_label[y:y_max + 1, x_min:x_max + 1] = 0

        # Make sure the mass is reasonable
        if (np.count_nonzero(cut_label) / cut_label.size > 0.001) and \
                (np.count_nonzero(cut_label) / cut_label.size < 0.98):
            valid_transform = True

        num_tries += 1

    return cut_label

def random_ellipses(label, noise_params):
    """ Randomly add/drop a few ellipses in the mask
        This is adapted from the DexNet 2.0 code.
        Their code: https://github.com/BerkeleyAutomation/gqcnn/blob/75040b552f6f7fb264c27d427b404756729b5e88/gqcnn/sgd_optimizer.py

        @param label: a [H x W] numpy array of {0, 1}
    """
    H, W = label.shape

    num_tries = 0
    valid_transform = False
    while not valid_transform:

        if num_tries >= noise_params['max_augmentation_tries']:
            #print('Ellipse: Exhausted number of augmentation tries...')
            return label

        new_label = label.copy()

        # Sample number of ellipses to include/dropout
        num_ellipses = np.random.poisson(noise_params['num_ellipses_mean'])

        # Sample ellipse centers by sampling from Gaussian at object center
        pixel_indices = build_matrix_of_indices(H, W)
        h_idx, w_idx = np.where(new_label)

        if len(h_idx) == 0:
            return label

        mu = np.mean(pixel_indices[h_idx, w_idx, :], axis=0) # Shape: [2]. y_center, x_center
        sigma = 2*np.cov(pixel_indices[h_idx, w_idx, :].T) # Shape: [2 x 2]
        if np.any(np.isnan(mu)) or np.any(np.isnan(sigma)):
            print(mu, sigma, h_idx, w_idx)
        ellipse_centers = np.random.multivariate_normal(mu, sigma, size=num_ellipses) # Shape: [num_ellipses x 2]
        ellipse_centers = np.round(ellipse_centers).astype(int)

        # Sample ellipse radii and angles
        x_min, y_min, x_max, y_max = mask_to_tight_box(new_label)
        scale_factor = max(x_max - x_min, y_max - y_min) * noise_params['ellipse_size_percentage'] # Mean of gamma r.v.
        x_radii = np.random.gamma(noise_params['ellipse_gamma_base_shape'] * scale_factor,
                                  noise_params['ellipse_gamma_base_scale'],
                                  size=num_ellipses)
        y_radii = np.random.gamma(noise_params['ellipse_gamma_base_shape'] * scale_factor,
                                  noise_params['ellipse_gamma_base_scale'],
                                  size=num_ellipses)
        angles = np.random.randint(0, 360, size=num_ellipses)

        # Dropout ellipses
        for i in range(num_ellipses):
            center = ellipse_centers[i, :]
            x_radius = np.round(x_radii[i]).astype(int)
            y_radius = np.round(y_radii[i]).astype(int)
            angle = angles[i]

            # include or dropout the ellipse
            mask = np.zeros_like(new_label)
            mask = cv2.ellipse(mask, tuple(center[::-1]), (x_radius, y_radius), angle=angle, startAngle=0, endAngle=360, color=1, thickness=-1)
            if np.random.rand() < 0.5:
                new_label[mask == 1] = 0 # Drop out ellipse
            else:
                new_label[mask == 1] = 1 # Add ellipse

        # Make sure the mass is reasonable
        if (np.count_nonzero(new_label) / new_label.size > 0.001) and \
           (np.count_nonzero(new_label) / new_label.size < 0.98):
            valid_transform = True

        num_tries += 1

    return new_label

def standardize_image(image):
    """ Convert a numpy.ndarray [H x W x 3] of images to [0,1] range, and then standardizes

        @return: a [H x W x 3] numpy array of np.float32
    """
    image_standardized = np.zeros_like(image).astype(np.float32)

    mean=[0.485, 0.456, 0.406]
    std=[0.229, 0.224, 0.225]
    for i in range(3):
        image_standardized[...,i] = (image[...,i]/255. - mean[i]) / std[i]

    return image_standardized

def add_noise_to_xyz(xyz_img, depth_img, noise_params):
    """ Add (approximate) Gaussian Process noise to ordered point cloud

        @param xyz_img: a [H x W x 3] ordered point cloud
    """
    xyz_img = xyz_img.copy()

    H, W, C = xyz_img.shape

    # Additive noise: Gaussian process, approximated by zero-mean anisotropic Gaussian random variable,
    #                 which is rescaled with bicubic interpolation.
    gp_rescale_factor = np.random.randint(noise_params['gp_rescale_factor_range'][0],
                                          noise_params['gp_rescale_factor_range'][1])
    gp_scale = np.random.uniform(noise_params['gaussian_scale_range'][0],
                                 noise_params['gaussian_scale_range'][1])

    small_H, small_W = (np.array([H, W]) / gp_rescale_factor).astype(int)
    additive_noise = np.random.normal(loc=0.0, scale=gp_scale, size=(small_H, small_W, C))
    additive_noise = cv2.resize(additive_noise, (W, H), interpolation=cv2.INTER_CUBIC)
    xyz_img[depth_img > 0, :] += additive_noise[depth_img > 0, :]

    return xyz_img

def add_noise_to_xyz_D435_errors(xyz_img, depth_img, noise_params):
    """ Add (approximate) Gaussian Process noise to ordered point cloud

        @param xyz_img: a [H x W x 3] ordered point cloud
    """
    xyz_img = xyz_img.copy()
    depth_img = depth_img.copy()
    H, W, C = xyz_img.shape

    # Additive noise: Gaussian process, approximated by zero-mean anisotropic Gaussian random variable,
    #                 which is rescaled with bicubic interpolation.
    
    # Upon testing, obtaining a set of gp_scale_z from scaled down depth image, then interpolating seems to yield smoother results
    
    gp_rescale_factor = np.random.randint(noise_params['gp_rescale_factor_range'][0],
                                          noise_params['gp_rescale_factor_range'][1])
    
    
    small_H, small_W = (np.array([H, W]) / gp_rescale_factor).astype(int)
    resized_depth_image = cv2.resize(depth_img, (small_W, small_H), interpolation=cv2.INTER_AREA)
    
    gp_scale_xy = np.random.uniform(noise_params['gaussian_scale_range'][0],
                                    noise_params['gaussian_scale_range'][1])
        
    gp_scale_z = 0.001063 + 0.0007278 * resized_depth_image + 0.003949 * resized_depth_image**2
    # gp_scale_z = 0.001063 + 0.0007278 * depth_img + 0.003949 * depth_img**2
    
    # print('gp_scale : ', gp_scale_z)

    additive_noise_xy = np.random.normal(loc=0.0, scale=gp_scale_xy, size=(small_H, small_W, 2))
    additive_noise_z = np.random.normal(loc=0.0, scale=gp_scale_z, size=(small_H, small_W))
    additive_noise_z = np.expand_dims(additive_noise_z, axis=-1) 

    additive_noise = np.concatenate((additive_noise_xy, additive_noise_z), axis=-1)    
    additive_noise = cv2.resize(additive_noise, (W, H), interpolation=cv2.INTER_CUBIC)

    xyz_img[depth_img > 0, :] += additive_noise[depth_img > 0, :]
    return xyz_img

def add_noise_to_xyz_static(xyz_img, depth_img, gp_rescale_factor, gp_scale):
    """ Add (approximate) Gaussian Process noise to ordered point cloud

        @param xyz_img: a [H x W x 3] ordered point cloud
    """
    xyz_img = xyz_img.copy()

    H, W, C = xyz_img.shape

    # Additive noise: Gaussian process, approximated by zero-mean anisotropic Gaussian random variable,
    #                 which is rescaled with bicubic interpolation.

    small_H, small_W = (np.array([H, W]) / gp_rescale_factor).astype(int)
    additive_noise = np.random.normal(loc=0.0, scale=gp_scale, size=(small_H, small_W, C))
    additive_noise = cv2.resize(additive_noise, (W, H), interpolation=cv2.INTER_CUBIC)
    xyz_img[depth_img > 0, :] += additive_noise[depth_img > 0, :]

    return xyz_img

def build_matrix_of_indices(height, width):
    """ Builds a [height, width, 2] numpy array containing coordinates.

        @return: 3d array B s.t. B[..., 0] contains y-coordinates, B[..., 1] contains x-coordinates
    """
    return np.indices((height, width), dtype=np.float32).transpose(1,2,0)

def compute_xyz(depth_img, camera_params):
    """ Compute ordered point cloud from depth image and camera parameters.
        Assumes camera uses left-handed coordinate system, with
            x-axis pointing right
            y-axis pointing up
            z-axis pointing "forward"

        @param depth_img: a [H x W] numpy array of depth values in meters
        @param camera_params: a dictionary with parameters of the camera used

        @return: a [H x W x 3] numpy array
    """

    # Compute focal length from camera parameters
    if 'fx' in camera_params and 'fy' in camera_params:
        # print('Using camera fx and fy')
        fx = camera_params['fx']
        fy = camera_params['fy']
    else: # simulated data
        aspect_ratio = camera_params['img_width'] / camera_params['img_height']
        e = 1 / (np.tan(np.radians(camera_params['fov']/2.)))
        t = camera_params['near'] / e; b = -t
        r = t * aspect_ratio; l = -r
        alpha = camera_params['img_width'] / (r-l) # pixels per meter
        focal_length = camera_params['near'] * alpha # focal length of virtual camera (frustum camera)
        fx = focal_length; fy = focal_length

    if 'x_offset' in camera_params and 'y_offset' in camera_params:
        # print('Using camera x_offset and y_offset')
        x_offset = camera_params['x_offset']
        y_offset = camera_params['y_offset']
    else: # simulated data
        x_offset = camera_params['img_width']/2
        y_offset = camera_params['img_height']/2

    indices = build_matrix_of_indices(camera_params['img_height'], camera_params['img_width'])
    indices[..., 0] = np.flipud(indices[..., 0]) # pixel indices start at top-left corner. for these equations, it starts at bottom-left
    z_e = depth_img
    x_e = (indices[..., 1] - x_offset) * z_e / fx
    y_e = (indices[..., 0] - y_offset) * z_e / fy
    xyz_img = np.stack([x_e, y_e, z_e], axis=-1) # Shape: [H x W x 3]

    return xyz_img

def compute_xyz_no_flip(depth_img, camera_params):
    """ Compute ordered point cloud from depth image and camera parameters.
        Assumes camera uses left-handed coordinate system, with
            x-axis pointing right
            y-axis pointing up
            z-axis pointing "forward"

        @param depth_img: a [H x W] numpy array of depth values in meters
        @param camera_params: a dictionary with parameters of the camera used

        @return: a [H x W x 3] numpy array
    """

    # Compute focal length from camera parameters
    if 'fx' in camera_params and 'fy' in camera_params:
        # print('Using camera fx and fy')
        fx = camera_params['fx']
        fy = camera_params['fy']
    else: # simulated data
        aspect_ratio = camera_params['img_width'] / camera_params['img_height']
        e = 1 / (np.tan(np.radians(camera_params['fov']/2.)))
        t = camera_params['near'] / e; b = -t
        r = t * aspect_ratio; l = -r
        alpha = camera_params['img_width'] / (r-l) # pixels per meter
        focal_length = camera_params['near'] * alpha # focal length of virtual camera (frustum camera)
        fx = focal_length; fy = focal_length

    if 'x_offset' in camera_params and 'y_offset' in camera_params:
        # print('Using camera x_offset and y_offset')
        x_offset = camera_params['x_offset']
        y_offset = camera_params['y_offset']
    else: # simulated data
        x_offset = camera_params['img_width']/2
        y_offset = camera_params['img_height']/2

    indices = build_matrix_of_indices(camera_params['img_height'], camera_params['img_width'])
    # indices[..., 0] = np.flipud(indices[..., 0]) # pixel indices start at top-left corner. for these equations, it starts at bottom-left
    z_e = depth_img
    x_e = (indices[..., 1] - x_offset) * z_e / fx
    y_e = (indices[..., 0] - y_offset) * z_e / fy
    xyz_img = np.stack([x_e, y_e, z_e], axis=-1) # Shape: [H x W x 3]

    return xyz_img

def create_specific_color_mask(image, color_code_name):
    color = np.array(color_code[color_code_name])
    mask_val = np.all((image == color), axis=-1)
    raw_mask_val = mask_val.astype(np.float32)
    return raw_mask_val

def filter_specific_id(id, source_color_code_name, target_color_code_name):
    source_color = np.array(color_code[source_color_code_name])
    target_color = np.array(color_code[target_color_code_name])
    indices = (id[:,:,0]==source_color[0]) & (id[:,:,1]==source_color[1]) & (id[:,:,2]==source_color[2])
    id[indices] = target_color
    return id
    
def import_class_label(label_path):
    label = np.loadtxt(label_path, dtype='int', delimiter='\t')
    return label[:,1]

def import_trial_label(trial_path):
    trial = np.loadtxt(trial_path, dtype='int', delimiter='\t')
    return trial[:,1]

def import_on_off_label(trial_path):
    trial = np.loadtxt(trial_path, dtype='int', delimiter='\t')
    return trial[:,1]

def import_class_label_csv(label_path):
    label = pd.read_csv(label_path)
    return label[['intention',
            'hand_center_x', 'hand_center_y', 'hand_center_z',
            'obj_x', 'obj_y', 'obj_z',
            'local_time_opti', 'hc_missing']].to_numpy()

def import_pos_label(label_path):
    label = np.loadtxt(label_path, dtype='float', delimiter='\t')
    return label[:,1:]

def read_cam_data(cam_path):
    cam0_path_list = []
    cam0_path_dic = {}

    cam0_fold_path = os.path.join(cam_path, "images")

    for cam0_img_file_name in os.listdir(cam0_fold_path):
        cam0_path_dic[int(cam0_img_file_name.split(".")[0])] = os.path.join(cam0_fold_path,cam0_img_file_name)
    sorted_keys = sorted(cam0_path_dic.keys())

    for key in sorted_keys:
        tmp_path = cam0_path_dic[key].replace("\\","/")
        cam0_path_list.append(tmp_path)

    return cam0_path_list

def find_str(in_str):
    last = in_str.rfind('/')
    mother = in_str[:last]
    child = in_str[last + 1:-4]

    return mother, child

def generate_rand(idx, list_len):
    ind = random.randint(0, (list_len-idx+idx-1))
    return ind

def import_background(base_dir):
    out_list = []
    for file_name in os.listdir(base_dir):
        out_list.append(os.path.join(base_dir, file_name))

    return out_list

def import_moving_background(base_dir):
    out_folder = {}
    for folder_name in os.listdir(base_dir):
        out_folder[os.path.join(base_dir, folder_name)] = len(os.listdir(os.path.join(base_dir, folder_name)))

    return out_folder
def import_hand_center(hand_center_path):
    hand_center = np.loadtxt(hand_center_path, dtype='float', delimiter='\t')
    return hand_center[:,1:]

def import_view_mat(view_mat_path):
    view_mat = np.loadtxt(view_mat_path, dtype='float', delimiter='\t')
    return view_mat[:,1:]

def get_time_delta(local_time):
    delta_time = []
    for i in range(0, len(local_time)):
        if i == 0 :
            delta_time.append(1/30)
        else :
            delta_time.append(local_time[i] - local_time[i-1])

    delta_time = np.array(delta_time)
    delta_time = delta_time.reshape(-1, 1)

    return delta_time
    
def import_cls_file_new(fold_list, seq_length, train=True, train_test_split=False, train_ratio=0.8):
    if train_test_split:
        print("Train Test split")
        train_out = {}
        test_out = {}
    else:
        if train:
            print("Train Data")
        else:
            print("Test Data")
        _out = {}

    for file_dir in fold_list:
        print(file_dir)

        # if os.path.isfile(file_dir + "/label.csv"):
        #     class_labels = import_class_label_csv(file_dir + "/label.csv")
        if os.path.isfile(file_dir + "/label.txt"):
            class_labels = import_class_label(file_dir + "/label.txt")
        else:
            print("No label file found")
            assert False

        # For Detecting whether object is on or off the table
        if os.path.isfile(file_dir + "/off_table.txt"):
            print("Forming Data regarding on or off the table status of object")
            on_off_info = import_on_off_label(file_dir + "/off_table.txt")
        else : 
            on_off_info = None
        # For simulation data with trials, ensure that no trials overlap
        # This is done to prevent train or test data from containing sudden scene skips
        if os.path.isfile(file_dir + "/trials.txt"):
            print("Forming data based on trials (Simulation)")
            trial_info = import_trial_label(file_dir + "/trials.txt")
        else : 
            trial_info = None

        # Flexible folder detection for standard (images) or 0219 data (t_cam2_rgb)
        img_dir = os.path.join(file_dir, "images")
        if not os.path.exists(img_dir):
            img_dir = os.path.join(file_dir, "t_cam2_rgb")
        
        if not os.path.exists(img_dir):
            print(f"Error: Neither 'images' nor 't_cam2_rgb' found in {file_dir}")
            assert False

        cur_length = len(os.listdir(img_dir))
        class_labels = class_labels[0:cur_length]

        print("Import data : {} {}".format(file_dir, cur_length))

        for file_name in os.listdir(img_dir):
            try:
                pass
            except ValueError as e:
                print(f"Caught ValueError: {file_name}. Please provide a valid integer.")

        i = 0
        # class_labels = class_labels[:300]
        train_len = int((len(class_labels) - 10) * train_ratio)
        prev_local_time = 0.0
        
        for imageName in sorted(os.listdir(img_dir), key=lambda x: (int(re.sub('\D', '', x)), x))[
                         :len(class_labels) - seq_length]:
            if i >= cur_length - seq_length:
                break

            if (len(class_labels.shape) == 2) and (class_labels.shape[1] == 9):
                grasp_type = class_labels[i + (seq_length - 1)][0]
                tmp_pos_data = class_labels[i:i+seq_length, 1:7] ## uses the matching frame of the sequence
                local_time = class_labels[i:i+seq_length, 7] ## uses the matching frame of the sequence
                
                time_delta = get_time_delta(local_time)
                
                hc_missing = class_labels[i:i+seq_length, -1]
                hc_missing = np.reshape(hc_missing, (seq_length, 1))

                pos_data = np.hstack((tmp_pos_data, time_delta, hc_missing))
               
            elif len(class_labels.shape) == 1:
                if isinstance(trial_info,np.ndarray) and isinstance(on_off_info,np.ndarray):
                    trials_cur = trial_info[i:i+seq_length]
                    unique_trials = np.unique(trials_cur)
                    if len(unique_trials) != 1 :
                        i += 1
                        continue
                    grasp_type = class_labels[i+(seq_length - 1)]
                    on_off_type = on_off_info[i+(seq_length - 1)]
                    pos_data = None
                elif isinstance(trial_info,np.ndarray):
                    trials_cur = trial_info[i:i+seq_length]
                    unique_trials = np.unique(trials_cur)
                    if len(unique_trials) != 1 :
                        i += 1
                        continue
                    grasp_type = class_labels[i+(seq_length - 1)]
                    on_off_type = None
                    pos_data = None
                elif isinstance(on_off_info,np.ndarray):
                    grasp_type = class_labels[i+(seq_length - 1)]
                    on_off_type = on_off_info[i+(seq_length - 1)]
                    pos_data = None
                else : 
                    grasp_type = class_labels[i + (seq_length - 1)]
                    on_off_type = None
                    pos_data = None
            else:
                print("Fault detected : {} {} {}".format(img_dir, i, cur_length))
                print(class_labels.shape)
                print("Unknown Label Type")
                assert False

            if grasp_type == 3:
                continue

            if grasp_type == None:
                print("Fault detected but proceed : {} {} {}".format(img_dir, i, cur_length))
                break

            if train_test_split:
                if not(pos_data is None):
                    if i < train_len:
                        train_out[img_dir + "/" + imageName] = {'cls_label': grasp_type,
                                                                'pos_label': pos_data}
                    else:
                        test_out[img_dir + "/" + imageName] = {'cls_label': grasp_type,
                                                               'pos_label': pos_data}
                else:
                    if i < train_len:
                        train_out[img_dir + "/" + imageName] = {'cls_label': grasp_type}
                    else:
                        test_out[img_dir + "/" + imageName] = {'cls_label': grasp_type}
                
                if not(on_off_type is None) :
                    if i < train_len:
                        train_out[img_dir + "/" + imageName]['on_off_label'] = on_off_type
                    else:
                        test_out[img_dir + "/" + imageName]['on_off_label'] = on_off_type
                
            else:
                if not(pos_data is None):
                    _out[img_dir + "/" + imageName] = {'cls_label': grasp_type,
                                                       'pos_label': pos_data}
                else:
                    _out[img_dir + "/" + imageName] = {'cls_label': grasp_type}
                if not(on_off_type is None) :
                    _out[img_dir + "/" + imageName]['on_off_label'] = on_off_type
            i += 1

    if train_test_split:
        print("Train Test size : {} {}".format(len(train_out.items()), len(test_out.items())))
        return train_out, test_out# 프린트 해보기
    else:
        if train:
            print("Train size : {}".format(len(_out)))
        else:
            print("Test size : {}".format(len(_out)))
        return _out

def import_cls_file(fold_list, seq_length, train=True, train_test_split=False, train_ratio=0.8):
    if train_test_split:
        print("Train Test split")
        train_out = {}
        test_out = {}
    else:
        if train:
            print("Train Data")
        else:
            print("Test Data")
        _out = {}

    for file_dir in fold_list:
        # First read the class labels
        class_labels = import_class_label(file_dir + "/label.txt")
                   
        img_dir = file_dir + "/images"
        
        pos_dir = file_dir + '/pos.txt'
        
        movements_dir = file_dir + '/label_movements.csv'

        cur_length = len(os.listdir(img_dir))
        
        if os.path.isfile(movements_dir) and os.path.isfile(pos_dir):
            print('Utilize only movements.csv or pos.txt')
            assert False
        
        class_labels = class_labels[0:cur_length]
        
        print("Import data : {} {}".format(file_dir, cur_length))

        for file_name in os.listdir(img_dir):
            try :
                pass
            except ValueError as e:
                print(f"Caught ValueError: {file_name}. Please provide a valid integer.")

        i = 0
        train_len = int((len(class_labels) - 10) * train_ratio)
        for imageName in sorted(os.listdir(img_dir), key=lambda x: (int(re.sub('\D', '', x)), x))[:len(class_labels) - seq_length]:
            if i >= cur_length - seq_length:
                break
            
            grasp_type = class_labels[i + (seq_length - 1)]
            
            if grasp_type == 3:
                print(grasp_type)
                assert False,"check"
                continue

            if grasp_type == None:
                print("Fault detected but proceed : {} {} {}".format(img_dir, i, cur_length))
                break

            if train_test_split:
                if i < train_len:
                    train_out[img_dir + "/" + imageName] = grasp_type
                else:
                    #print("catch test data : {} {}".format(img_dir, i))
                    test_out[img_dir + "/" + imageName] = grasp_type
            else:
                _out[img_dir + "/" + imageName] = grasp_type

            i += 1

    if train_test_split:
        print("Train Test size : {} {}".format(len(train_out.items()), len(test_out.items())))
        return train_out, test_out
    else:
        if train:
            print("Train size : {}".format(len(_out)))
        else:
            print("Test size : {}".format(len(_out)))
        return _out

class ImbalancedDatasetSampler(torch.utils.data.sampler.Sampler):
    """Samples elements randomly from a given list of indices for imbalanced dataset
    Arguments:
        indices (list, optional): a list of indices
        num_samples (int, optional): number of samples to draw
        callback_get_label func: a callback-like function which takes two arguments - dataset and index
    """

    def __init__(self, dataset, indices=None, num_samples=None, callback_get_label=None, weight_path = None):

        # if indices is not provided,
        # all elements in the dataset will be considered
        self.indices = list(range(len(dataset))) \
            if indices is None else indices

        # define custom callback
        self.callback_get_label = callback_get_label

        # if num_samples is not provided,
        # draw `len(indices)` samples in each iteration
        self.num_samples = len(self.indices) \
            if num_samples is None else num_samples

        # distribution of classes in the dataset

        label_to_count = {}
        label_list = []

        for idx in tqdm(self.indices):
            label = self._get_label(dataset, idx)
            label_list.append(label)
            if label in label_to_count:
                label_to_count[label] += 1
            else:
                label_to_count[label] = 1

        print("Label to count : {}".format(label_to_count))
        # weight for each sample
        weights = [1.0 / label_to_count[label_list[idx]]
                   for idx in self.indices]

        self.weights = torch.DoubleTensor(weights)

    def _get_label(self, dataset, idx):
        return int(dataset.get_label(idx)['label'])

    def __iter__(self):
        return (self.indices[i] for i in torch.multinomial(
            self.weights, self.num_samples, replacement=True))

    def __len__(self):
        return self.num_samples