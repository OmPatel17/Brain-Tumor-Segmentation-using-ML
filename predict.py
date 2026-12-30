"""Runs the trained U-Net on one MRI slice and saves a copy with the predicted tumor outlined in red.

    python predict.py path/to/TCGA_CS_4941_19960909_12.tif --output prediction.png
"""
import argparse

import cv2
import numpy as np

from data import IMAGE_SIZE, normalize_images
from train import MODEL_PATH
from unet import unet

RED = (255, 0, 0)


def main():
    parser = argparse.ArgumentParser(description="Outline the tumor the trained U-Net finds on one MRI slice.")
    parser.add_argument("image", help="an MRI slice from the dataset (a .tif file, not a _mask.tif)")
    parser.add_argument("--output", default="prediction.png", help="where to save the result (default: prediction.png)")
    parser.add_argument("--model", default=MODEL_PATH, help="trained model file (default: unet.keras in this folder)")
    args = parser.parse_args()

    image = load_slice(args.image)
    tumor = predict_tumor(load_trained_model(args.model), image)
    cv2.imwrite(args.output, cv2.cvtColor(draw_outline(image, tumor, RED), cv2.COLOR_RGB2BGR))
    print(f"Predicted tumor area: {int(tumor.sum())} pixels. Saved {args.output}")


def load_slice(path):
    """Returns the slice as an RGB uint8 array of IMAGE_SIZE."""
    image = cv2.imread(path)
    if image is None:
        raise FileNotFoundError(f"Could not read an image at {path}")
    return cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), IMAGE_SIZE[::-1])


def load_trained_model(model_path):
    """Returns the U-Net with the trained weights from model_path."""
    # Rebuilt from unet.py rather than load_model(): a model saved by Colab's newer Keras has layer
    # settings that older Keras can't read, but its weights load fine.
    model = unet(input_size=(*IMAGE_SIZE, 3))
    model.load_weights(model_path)
    return model


def predict_tumor(model, image, threshold=0.5):
    """Returns a (height, width) True/False array marking the pixels the model calls tumor."""
    probabilities = model.predict(normalize_images(image[np.newaxis]), verbose=0)[0, :, :, 0]
    return probabilities > threshold


def draw_outline(image, mask, color):
    """Returns a copy of the RGB image with the edge of each region in mask drawn in color."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return cv2.drawContours(image.copy(), contours, -1, color, thickness=2)


if __name__ == "__main__":
    main()
