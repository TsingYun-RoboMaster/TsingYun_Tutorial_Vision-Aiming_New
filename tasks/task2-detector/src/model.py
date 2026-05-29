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


def preprocess_mnist_crop(board_crop: ImageLike) -> np.ndarray:
    # 把检测到的板子裁剪图转换为分类器输入：灰度 -> 28x28 -> 归一化 -> (1,1,28,28)。
    crop = np.asarray(board_crop)
    if crop.ndim == 3 and crop.shape[2] == 3:
        gray = cv2.cvtColor(crop.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    elif crop.ndim == 3 and crop.shape[2] == 1:
        gray = crop[:, :, 0]
    else:
        gray = crop
    gray = np.asarray(gray, dtype=np.uint8)
    resized = cv2.resize(gray, (28, 28), interpolation=cv2.INTER_AREA)
    normalized = resized.astype(np.float32) / 255.0
    # 形状 (N=1, C=1, H=28, W=28)，与 PyTorch 卷积/全连接输入一致。
    return normalized.reshape(1, 1, 28, 28)


# 缓存已加载的模型，避免每帧都从磁盘反序列化。
_MODEL_CACHE: dict[str, object] = {}


def load_mnist_model(model_path: Path = DEFAULT_MODEL_PATH) -> object:
    # 从磁盘加载训练好的 MNIST 分类器（PyTorch state_dict），并切换到 eval 模式。
    key = str(model_path)
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]

    if not Path(model_path).exists():
        # 还没训练出权重时给出清晰提示：请先运行 train.py。
        raise FileNotFoundError(
            f"MNIST model weights not found: {model_path}. "
            f"Run `uv run python tasks/task2-detector/src/train.py --download-mnist` then train.py first."
        )

    # 复用 train.py 中定义的网络结构，保证训练/推理一致。
    import importlib.util

    train_path = Path(__file__).resolve().parent / "train.py"
    spec = importlib.util.spec_from_file_location("task2_train_for_infer", train_path)
    train = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(train)

    model = train.MNISTClassifier()
    state = torch.load(model_path, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    _MODEL_CACHE[key] = model
    return model


def predict_mnist_digit(model: object, model_input: np.ndarray) -> tuple[int, float]:
    # 运行推理，softmax 后取最大概率的类别与置信度。
    tensor = torch.as_tensor(np.asarray(model_input), dtype=torch.float32)
    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1)
        confidence, digit = torch.max(probs, dim=1)
    return int(digit.item()), float(confidence.item())


def classify_mnist_digit(board_crop: ImageLike, model_path: Path = DEFAULT_MODEL_PATH) -> tuple[int, float]:
    # 对单个板子裁剪图分类，返回 (数字, 置信度)。
    model_input = preprocess_mnist_crop(board_crop)
    model = load_mnist_model(model_path)
    digit, confidence = predict_mnist_digit(model, model_input)
    return digit, confidence
