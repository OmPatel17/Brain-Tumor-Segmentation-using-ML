"""Builds the files the browser demo in web/ needs: the trained model as web/unet.onnx, and the test-patient samples
with their predicted tumors in web/samples/.

    pip install tf2onnx==1.16.1
    python export_web.py

Run it again after retraining, then attach the new web/unet.onnx to the GitHub Release (see README).
"""
import glob
import os
import shutil

import cv2
import numpy as np
import onnx
import tensorflow as tf
import tf2onnx
from onnx import TensorProto, helper, numpy_helper

from data import IMAGE_SIZE
from predict import load_slice, load_trained_model, predict_tumor
from train import MODEL_PATH

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
EXAMPLES_DIR = os.path.join(REPO_DIR, "demo", "examples")
ONNX_PATH = os.path.join(REPO_DIR, "web", "unet.onnx")
SAMPLES_DIR = os.path.join(REPO_DIR, "web", "samples")


def main():
    if not os.path.exists(MODEL_PATH):
        raise SystemExit(f"{MODEL_PATH} not found. Download unet.keras from the GitHub Release first (see README).")
    model = load_trained_model(MODEL_PATH)
    export_onnx(model, ONNX_PATH)
    print(f"Saved {ONNX_PATH} ({os.path.getsize(ONNX_PATH) / 1e6:.1f} MB)")
    export_samples(model)


def export_onnx(model, path):
    """Saves the model as ONNX with its weights stored as float16 and turned back into float32 when it loads.

    That halves the download (124 MB to 62 MB) while the math stays float32; on the test samples the predicted
    tumors are pixel for pixel the same as Keras's.
    """
    spec = (tf.TensorSpec((None, *IMAGE_SIZE, 3), tf.float32, name="image"),)

    @tf.function(input_signature=spec)
    def forward(image):
        return model(image, training=False)

    proto, _ = tf2onnx.convert.from_function(forward, input_signature=spec, opset=17)
    graph = proto.graph
    initializers, casts = [], []
    for initializer in graph.initializer:
        weights = numpy_helper.to_array(initializer)
        if weights.dtype != np.float32 or weights.size <= 1024:
            initializers.append(initializer)
            continue
        half_name = initializer.name + "_fp16"
        initializers.append(numpy_helper.from_array(weights.astype(np.float16), half_name))
        casts.append(helper.make_node("Cast", [half_name], [initializer.name], to=TensorProto.FLOAT))
    nodes = casts + list(graph.node)
    del graph.initializer[:]
    graph.initializer.extend(initializers)
    del graph.node[:]
    graph.node.extend(nodes)
    onnx.checker.check_model(proto)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    onnx.save(proto, path)


def export_samples(model):
    """Copies each demo example into web/samples/ next to a black-and-white PNG of the tumor the model finds in it."""
    os.makedirs(SAMPLES_DIR, exist_ok=True)
    for path in sorted(glob.glob(os.path.join(EXAMPLES_DIR, "*.png"))):
        name = os.path.splitext(os.path.basename(path))[0]
        tumor = predict_tumor(model, load_slice(path))
        shutil.copyfile(path, os.path.join(SAMPLES_DIR, f"{name}.png"))
        cv2.imwrite(os.path.join(SAMPLES_DIR, f"{name}_mask.png"), tumor.astype(np.uint8) * 255)
        print(f"{name}: {int(tumor.sum()):,} tumor pixels")


if __name__ == "__main__":
    main()
