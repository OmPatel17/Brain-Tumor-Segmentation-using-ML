"""Finds the Kaggle LGG MRI slices, splits them by patient, and feeds them to Keras.

train.py and the notebook both import from here, so they always use the same patient split.
"""
import os
from glob import glob

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Change this if the dataset lives somewhere else (for example on Google Colab).
DATASET_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "Tumor_Dataset", "lgg-mri-segmentation", "kaggle_3m"
)
IMAGE_SIZE = (256, 256)
SPLIT_SEED = 42
TRAIN_AUGMENTATION = dict(
    rotation_range=10,
    width_shift_range=0.05,
    height_shift_range=0.05,
    shear_range=0.05,
    zoom_range=0.05,
    horizontal_flip=True,
    fill_mode="nearest",
)


def load_splits(dataset_dir=DATASET_DIR, seed=SPLIT_SEED):
    """Returns (train, validation, test) data frames; no patient appears in more than one of them.

    Neighbouring slices of one patient look almost identical, so splitting by slice would put
    test patients into training and inflate the scores.
    """
    slices = load_slices(dataset_dir)
    rest, test = _split_by_patient(slices, test_size=0.1, seed=seed)
    train, validation = _split_by_patient(rest, test_size=0.2, seed=seed)
    return train, validation, test


def load_slices(dataset_dir=DATASET_DIR):
    """Returns one row per MRI slice with columns: image (path), mask (path), patient (folder name)."""
    mask_files = sorted(glob(os.path.join(dataset_dir, "*", "*_mask.tif")))
    if not mask_files:
        raise FileNotFoundError(f"No *_mask.tif files found under {os.path.abspath(dataset_dir)}")
    return pd.DataFrame(
        {
            "image": [path.replace("_mask.tif", ".tif") for path in mask_files],
            "mask": mask_files,
            "patient": [os.path.basename(os.path.dirname(path)) for path in mask_files],
        }
    )


def make_generator(data_frame, batch_size, augment=False, seed=1):
    """Yields (images, masks) batches forever: images rescaled by normalize_images, masks set to 0 or 1.

    Images and masks share one seed, so each mask gets exactly the same random augmentation as its image.
    """
    augmentation = TRAIN_AUGMENTATION if augment else {}
    images = ImageDataGenerator(**augmentation).flow_from_dataframe(
        data_frame,
        x_col="image",
        class_mode=None,
        color_mode="rgb",
        target_size=IMAGE_SIZE,
        batch_size=batch_size,
        seed=seed,
    )
    masks = ImageDataGenerator(**augmentation).flow_from_dataframe(
        data_frame,
        x_col="mask",
        class_mode=None,
        color_mode="grayscale",
        target_size=IMAGE_SIZE,
        batch_size=batch_size,
        seed=seed,
    )
    for image_batch, mask_batch in zip(images, masks):
        yield _normalize(image_batch, mask_batch)


def normalize_images(images):
    """Rescales each channel of each image (0-255 pixel values) so that its brightest pixel becomes 1.

    Works on one image (height, width, channels) or a batch (count, height, width, channels). Scans differ
    a lot in brightness and in the balance between their three MRI sequences; with a fixed division by 255
    the model missed every tumor on the darker scans.
    """
    images = np.asarray(images, dtype="float32")
    brightest = images.max(axis=(-3, -2), keepdims=True)
    return images / np.maximum(brightest, 1)


def _split_by_patient(slices, test_size, seed):
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    keep_idx, held_out_idx = next(splitter.split(slices, groups=slices["patient"]))
    return slices.iloc[keep_idx], slices.iloc[held_out_idx]


def _normalize(images, masks):
    # Augmentation interpolates mask edges, so threshold them back to tumor (1) or background (0).
    return normalize_images(images), (masks / 255 > 0.5).astype("float32")
