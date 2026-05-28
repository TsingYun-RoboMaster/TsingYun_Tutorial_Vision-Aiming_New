"""MNIST digit model scaffold for Task 2.

Detector code should call the inference function in this module. Training code
lives in train.py so detector.py stays focused on board detection, corner
geometry, and PnP.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from train import MNISTClassifier

import cv2
import numpy as np

import torch
import torch.nn.functional as F

RgbPixel = tuple[int, int, int] # (R, G, B) pixel values in [0, 255]
ImageLike = np.ndarray # HxWx3 array of uint8 RGB pixel values in [0, 255]

DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "mnist_classifier.npz"


def preprocess_mnist_crop(board_crop: ImageLike) -> np.ndarray:
    # TODO(student): Convert a detected board crop into classifier input.
    # convert board_crop to a single-channel image using cv2
    # resize the grayscale crop to 28x28, for example with cv2.resize(...)
    # normalize values to [0, 1]
    # convert the result to the tensor/array shape expected by your classifier
    # return normalized input array
    board_crop = np.asarray(board_crop, dtype=np.uint8)  # ensure input is a numpy array of type uint8
    inputs = cv2.cvtColor(board_crop, cv2.COLOR_RGB2GRAY)
    inputs = cv2.resize(inputs, (28, 28), interpolation=cv2.INTER_AREA)
    inputs = inputs.astype(np.float32) / 255.0
    inputs = inputs.reshape(1, 1, 28, 28) # (batch_size, channels, height, width)

    return inputs


def load_mnist_model(model_path: Path = DEFAULT_MODEL_PATH) -> object:
    # TODO(student): Load your trained MNIST classifier from disk.
    # Input: model_path.
    # Output: a trained classifier model ready for inference.
    # If you use PyTorch, instantiate the model, load the weights, and switch to eval mode.
    model = MNISTClassifier()
    model.load_state_dict(torch.load(model_path))
    model.eval()  # set the model to evaluation mode (important for layers like dropout or batchnorm)
    return model

def predict_mnist_digit(model: object, model_input: np.ndarray) -> tuple[int, float]:
    # TODO(student): Run classifier inference and convert scores to digit/confidence.
    # convert model_input to a torch tensor if needed
    # run inference under torch.no_grad()
    # apply F.softmax(...) if the model returns logits
    # digit = argmax(probabilities)
    # confidence = probabilities[digit]
    # return digit, confidence
    torch_input = torch.from_numpy(model_input).float()  # convert to torch tensor
    with torch.no_grad():
        outputs = model(torch_input)  # run inference
        probabilities = F.softmax(outputs, dim=1)  # convert logits to probabilities
        digit = torch.argmax(probabilities, dim=1).item()  # get predicted digit
        confidence = probabilities[0, digit].item()  # get confidence for the predicted digit

    return digit, confidence


def classify_mnist_digit(board_crop: ImageLike, model_path: Path = DEFAULT_MODEL_PATH) -> tuple[int, float]:
    # TODO(student): Classify the MNIST digit shown on one detected board crop.
    # model_input = preprocess_mnist_crop(board_crop)
    # model = load_mnist_model(model_path)
    # digit, confidence = predict_mnist_digit(model, model_input)
    # return digit, confidence
    model_input = preprocess_mnist_crop(board_crop)
    model = load_mnist_model(model_path)
    digit, confidence = predict_mnist_digit(model, model_input)
    return digit, confidence