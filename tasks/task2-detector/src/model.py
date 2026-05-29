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
from torch import nn
import torch.nn.functional as F

RgbPixel = tuple[int, int, int] #定义一个类型别名，表示一个 RGB 像素值
ImageLike = np.ndarray #定义一个类型别名，表示一个图像，NumPy 数组都可以视为图像

# 模型文件默认路径
DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "mnist_classifier.npz"

# 全局模型缓存
_cached_model = None
_cached_device = None

# 定义一个用于识别手写数字（MNIST）的卷积神经网络（CNN）
# 接收一张 28×28 的灰度图像（数字 0~9），输出 10 个分数（每个数字一个），分数最高的数字就是预测结果
"""model.py里的卷积神经网络模型用于推理:创建空模型骨架，然后加载训练好的权重文件，不进行训练"""
class MNISTClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1) #第一层卷积层。输入是单通道灰度图（1），输出是 32 张“特征图”
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1) #第二层卷积层。输入 32 个特征图，输出 64 个更抽象的特征图。
        self.fc1 = nn.Linear(64 * 7 * 7, 128) #第一个全连接层。输入是展平后的特征向量（64×7×7 = 3136 个值），输出 128 个神经元
        self.fc2 = nn.Linear(128, 10) #第二个全连接层。输入 128 个神经元，输出 10 个分数，对应数字 0~9 的预测结果

    def forward(self, x):
        x = F.relu(self.conv1(x)) # 输入 x（形状 batch×1×28×28）经过第一层卷积，然后应用 ReLU 激活函数（将负数变成 0，正数不变）。
        x = F.max_pool2d(x, 2) # 最大池化：将 2×2 的区域压缩成一个最大值，使图像尺寸减半（28×28 → 14×14）
        x = F.relu(self.conv2(x)) #第二次卷积 + ReLU，输入 14×14，输出还是 14×14（因为 padding=1）
        x = F.max_pool2d(x, 2) #第二次池化，尺寸减半：14×14 → 7×7。此时 x 的形状为 batch×64×7×7
        x = x.view(x.size(0), -1) #展平：把 64×7×7 的多维数据拉成一维向量（长度 3136）
        x = F.relu(self.fc1(x)) #全连接层 + ReLU，输出 128 个值。
        x = self.fc2(x) #输出层，得到 10 个原始的分数
        return x

def preprocess_mnist_crop(board_crop: ImageLike) -> np.ndarray:
    """
    预处理裁剪后的目标板图像，转换成 MNIST 分类器能够识别的标准格式。
    输入: board_crop - BGR 图像 (H,W,3) 或灰度图
    输出: (1,1,28,28) 的 float32 数组，值在 [0,1] 之间
    """
    # 如果输入是彩色图像（H,W,3），则转换为灰度图（H,W）。如果已经是灰度图（H,W），则直接使用。
    if len(board_crop.shape) == 3: 
        gray = cv2.cvtColor(board_crop, cv2.COLOR_BGR2GRAY)
    else:
        gray = board_crop

    # 调整大小到 28x28，MNIST 分类器要求的输入尺寸是 28×28 像素
    resized = cv2.resize(gray, (28, 28), interpolation=cv2.INTER_AREA)

    # 归一化：原始灰度图的像素值范围是 0~255，将其归一化到 0~1 之间，方便神经网络处理
    normalized = resized.astype(np.float32) / 255.0

    # 反转颜色：MNIST 是黑底白字，而仿真器中的目标板可能是白底黑字，需要反转
    normalized = 1.0 - normalized

    # 添加 batch 和 channel 维度 (28,28) -> (1,1,28,28)
    # 神经网络要求输入形状为 (batch_size, channels, height, width)，这里 batch_size=1, channels=1。
    # 这四个参数分别表示 一次同时处理的图片数量、图像的通道数（灰度图是1，彩色图是3）、图像的高度和宽度。
    input_tensor = normalized[np.newaxis, np.newaxis, :, :]
    return input_tensor.astype(np.float32)


def load_mnist_model(model_path: Path = DEFAULT_MODEL_PATH) -> object:
    """
    加载训练好的 MNIST 分类模型，返回 (model, device) 元组，方便后续使用。
    """
    global _cached_model, _cached_device # 声明使用模块级的全局变量缓存模型和设备，避免重复加载
    if _cached_model is not None: #如果已经缓存过模型，则直接返回缓存的 (model, device)，不再重新加载
        return _cached_model, _cached_device

    # 自动选择计算设备：如果机器有 NVIDIA GPU 且 PyTorch CUDA 可用，则使用 "cuda"；否则回退到 "cpu"。
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 实例化模型（创建网络结构），并将模型的所有参数和缓冲区移动到选定的设备上
    model = MNISTClassifier().to(device)
    if not model_path.exists(): # 检查模型文件是否存在
        raise FileNotFoundError(f"Model not found at {model_path}. Please run train.py first.")
    # 从磁盘加载模型权重,读取之前训练好的模型参数（state_dict 是一个字典，包含各层的参数）
    state_dict = torch.load(model_path, map_location=device)
    # 将加载的权重字典填入模型实例中，使模型具有训练好的参数
    model.load_state_dict(state_dict)
    # 将模型设置为评估模式，这样在推理时会禁用 dropout 和 batch normalization 等训练特有的行为
    model.eval()
    # 将加载好的模型和设备存入全局缓存变量，供下次调用直接返回。
    _cached_model = model
    _cached_device = device
    return model, device


def predict_mnist_digit(model: object, model_input: np.ndarray) -> tuple[int, float]:
    """
    模型推理,输入预处理后的图像数据 (28*28 灰度图，已经转成 (1,1,28,28) 的 NumPy 数组）
    送入神经网络模型,得到数字分类结果(0~9)和置信度。
    """
    model, device = model # 传入的 model 参数实际上是 (model, device) 元组，这里将其解包成两个变量
    # 将 NumPy 数组转换为 PyTorch 张量（Tensor）
    input_tensor = torch.from_numpy(model_input).to(device)
    # with torch.no_grad()是一个上下文管理器，在这个代码块中，PyTorch 不会计算梯度，推理阶段不需要反向传播。
    with torch.no_grad(): 
        logits = model(input_tensor) # 将输入数据送入神经网络，进行前向传播
        probs = F.softmax(logits, dim=1) # 对输出的原始分数应用 softmax 函数，得到每个类别的概率分布。
        prob_np = probs.cpu().numpy().flatten() # 将概率张量移动到 CPU 上，并转换为 NumPy 数组，然后展平成一维数组
    digit = int(np.argmax(prob_np)) #找到一维数组中最大值的索引（0~9），即概率最高的数字
    confidence = float(prob_np[digit]) #找到对应数字的概率值，作为置信度
    return digit, confidence


def classify_mnist_digit(board_crop: ImageLike, model_path: Path = DEFAULT_MODEL_PATH) -> tuple[int, float]:
    """
    该文件里的高层封装函数
    对单个目标板裁剪图进行分类，返回 (digit, confidence)
    """
    model_input = preprocess_mnist_crop(board_crop)
    model = load_mnist_model(model_path)
    digit, confidence = predict_mnist_digit(model, model_input)
    return digit, confidence