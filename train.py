"""Trains the U-Net on the training patients and saves the best model (lowest validation loss) to unet.keras.

Run it from Terminal with the Python that has TensorFlow; caffeinate keeps the Mac awake:
    caffeinate -i ~/anaconda3/bin/python train.py
"""
import math
import os

import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras.optimizers import Adam

from data import IMAGE_SIZE, load_splits, make_generator
from unet import unet
from utils import dice_coefficients, dice_coefficients_loss, iou

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "unet.keras")
EPOCHS = 200
BATCH_SIZE = 32
LEARNING_RATE = 1e-4


def main():
    # Training falls back to the CPU when this list is empty, and the CPU is very slow for this model.
    print("GPUs:", tf.config.list_physical_devices("GPU"))

    train, validation, _ = load_splits()
    model = unet(input_size=(*IMAGE_SIZE, 3))

    # Same schedule as the old legacy Adam `decay` argument, which Keras 3 removed: lr / (1 + decay_rate * step).
    lr_schedule = tf.keras.optimizers.schedules.InverseTimeDecay(
        initial_learning_rate=LEARNING_RATE, decay_steps=1, decay_rate=LEARNING_RATE / EPOCHS
    )
    model.compile(
        optimizer=Adam(learning_rate=lr_schedule),
        loss=dice_coefficients_loss,
        metrics=["binary_accuracy", iou, dice_coefficients],
    )
    model.fit(
        make_generator(train, BATCH_SIZE, augment=True),
        steps_per_epoch=math.ceil(len(train) / BATCH_SIZE),
        validation_data=make_generator(validation, BATCH_SIZE),
        validation_steps=math.ceil(len(validation) / BATCH_SIZE),
        epochs=EPOCHS,
        callbacks=[ModelCheckpoint(MODEL_PATH, verbose=1, save_best_only=True)],
    )


if __name__ == "__main__":
    main()
