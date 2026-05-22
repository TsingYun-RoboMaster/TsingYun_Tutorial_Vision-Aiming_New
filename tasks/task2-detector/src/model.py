"""MNIST digit model scaffold for Task 2.

Detector code should call the inference function in this module. Training code
lives in train.py so detector.py stays focused on board detection, corner
geometry, and PnP.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

import torch
import torch.nn.functional as F

RgbPixel = tuple[int, int, int]
ImageLike = np.ndarray

DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "mnist_classifier.npz"


_MNIST_TEMPLATE_CACHE: dict[int, np.ndarray] | None = None


def preprocess_mnist_crop(board_crop: ImageLike) -> np.ndarray:
    image_array = np.asarray(board_crop)
    if image_array.ndim == 3 and image_array.shape[2] == 3:
        gray = cv2.cvtColor(image_array, cv2.COLOR_BGR2GRAY)
    elif image_array.ndim == 3 and image_array.shape[2] == 4:
        gray = cv2.cvtColor(image_array, cv2.COLOR_BGRA2GRAY)
    else:
        gray = image_array.astype(np.uint8)

    resized = cv2.resize(gray, (28, 28), interpolation=cv2.INTER_AREA)
    equalized = cv2.equalizeHist(resized)
    blurred = cv2.GaussianBlur(equalized, (3, 3), 0)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    if np.mean(binary) > 127:
        binary = 255 - binary

    non_zero = cv2.findNonZero(binary)
    if non_zero is not None:
        x, y, w, h = cv2.boundingRect(non_zero)
        digit_crop = binary[y : y + h, x : x + w]
        square_size = max(w, h)
        square = np.zeros((square_size, square_size), dtype=np.uint8)
        x_offset = (square_size - w) // 2
        y_offset = (square_size - h) // 2
        square[y_offset : y_offset + h, x_offset : x_offset + w] = digit_crop
        digit_image = cv2.resize(square, (20, 20), interpolation=cv2.INTER_AREA)
        normalized = np.zeros((28, 28), dtype=np.float32)
        normalized[4:24, 4:24] = digit_image.astype(np.float32)
    else:
        normalized = equalized.astype(np.float32)

    normalized = normalized / 255.0
    return normalized


def load_mnist_model(model_path: Path = DEFAULT_MODEL_PATH) -> object:
    global _MNIST_TEMPLATE_CACHE
    if _MNIST_TEMPLATE_CACHE is not None:
        return _MNIST_TEMPLATE_CACHE

    templates: list[tuple[int, np.ndarray]] = []
    if model_path.exists():
        try:
            data = np.load(model_path, allow_pickle=True)
            for key in data.files:
                value = data[key].astype(np.float32)
                if value.ndim == 2:
                    templates.append((int(key), value))
                elif value.ndim == 3:
                    templates.extend((int(key), template) for template in value)
        except Exception:
            templates = []

    if not templates:
        dataset_root = Path(__file__).resolve().parents[3] / "simulator" / "MNIST"
        for digit in range(10):
            digit_dir = dataset_root / str(digit)
            if not digit_dir.exists():
                continue

            for image_path in sorted(digit_dir.glob("*.png")):
                image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
                if image is None:
                    continue
                templates.append((digit, preprocess_mnist_crop(image)))

    if not templates:
        raise FileNotFoundError(f"Cannot find MNIST template assets under {model_path} or simulator/MNIST")

    _MNIST_TEMPLATE_CACHE = templates
    return templates


def predict_mnist_digit(model: object, model_input: np.ndarray) -> tuple[int, float]:
    model_input_array = np.asarray(model_input, dtype=np.float32)
    if model_input_array.ndim != 2:
        raise ValueError("model_input must be a 2D array")

    input_flat = model_input_array.flatten()
    input_mean = float(np.mean(input_flat))
    input_std = float(np.std(input_flat))
    input_norm = (input_flat - input_mean) / (input_std + 1e-8)

    digit_scores: dict[int, list[float]] = {}
    for digit, template in model:
        template_flat = template.flatten()
        template_mean = float(np.mean(template_flat))
        template_std = float(np.std(template_flat))
        template_norm = (template_flat - template_mean) / (template_std + 1e-8)
        score = float(np.dot(input_norm, template_norm))
        digit_scores.setdefault(digit, []).append(score)

    averaged_scores = np.array([float(np.mean(digit_scores.get(digit, [-1e9]))) for digit in range(10)], dtype=np.float64)
    averaged_scores -= float(np.max(averaged_scores))
    exp_scores = np.exp(averaged_scores)
    probabilities = exp_scores / float(np.sum(exp_scores))

    best_digit = int(np.argmax(probabilities))
    return best_digit, float(probabilities[best_digit])


def classify_mnist_digit(board_crop: ImageLike, model_path: Path = DEFAULT_MODEL_PATH) -> tuple[int, float]:
    model_input = preprocess_mnist_crop(board_crop)
    model = load_mnist_model(model_path)
    return predict_mnist_digit(model, model_input)
