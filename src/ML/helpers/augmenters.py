"""
Augmenter functions to replace imgaug functionality.
This module provides functions that mimic the behavior of imgaug augmenters.
"""

import cv2 as cv
import numpy as np


def augmenter(images):
    """
    Define a data augmenter which does horizontal flip (50% chance),
    vertical flip (50% chance), zoom and shear.
    
    This is a replacement for imgaug functionality that was removed due to 
    incompatibility with NumPy 2.
    
    Args:
        images: Array of images to augment
        
    Returns:
        Augmented images array
    """
    rng = np.random.default_rng()

    def flips(img):
        if rng.random() < 0.5:  # horizontally flip 50% of all images
            img = img[:, ::-1]
        if rng.random() < 0.5:  # vertically flip 50% of all images
            img = img[::-1, :]
        return img

    def affine(img):
        h, w = img.shape[0:2]
        scale_x = rng.uniform(0.8, 1.2)
        scale_y = rng.uniform(0.8, 1.2)
        shear = np.deg2rad(rng.uniform(-15, 15))
        # Scale/shear around the image centre and fill the borders with
        # edge pixels, like imgaug's mode="edge".
        center_x = (w - 1) / 2.0
        center_y = (h - 1) / 2.0
        shear_x = np.tan(shear) * scale_y
        matrix = np.array(
            [
                [
                    scale_x,
                    shear_x,
                    center_x * (1 - scale_x) - shear_x * center_y,
                ],
                [0.0, scale_y, center_y * (1 - scale_y)],
            ],
            dtype=np.float32,
        )
        img = np.ascontiguousarray(img)
        return cv.warpAffine(
            img,
            matrix,
            (w, h),
            flags=cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )

    augmented = []
    for img in images:
        transforms = [flips, affine]
        rng.shuffle(transforms)  # apply these transformations in random order
        for transform in transforms:
            img = transform(img)
        augmented.append(img)
    return np.asarray(augmented, dtype=images.dtype)