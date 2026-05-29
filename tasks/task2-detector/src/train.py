"""Training scaffold for the Task 2 MNIST digit classifier."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
import torchvision
import torchvision.transforms as transforms

TASK_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MNIST_DATA_DIR = TASK_ROOT / "data"

# 下载 MNIST 手写数字数据集到指定的本地目录，并返回数据集存放的根目录路径。
def download_mnist_dataset(data_dir: Path = DEFAULT_MNIST_DATA_DIR) -> Path:
    """Download torchvision MNIST into the Task 2 data directory."""

    data_dir.mkdir(parents=True, exist_ok=True) #创建目录，如果目录已经存在则不报错
    torchvision.datasets.MNIST(root=data_dir, train=True, download=True) #下载 MNIST 训练集
    torchvision.datasets.MNIST(root=data_dir, train=False, download=True) #下载 MNIST 测试集
    return data_dir / "MNIST" #返回 MNIST 数据集的根目录路径


"""train.py里的卷积神经网络模型用于训练:随机初始化权重，通过反向传播更新参数，保存最终权重到文件"""
class MNISTClassifier(nn.Module):
    """Small PyTorch classifier scaffold for 28x28 MNIST crops."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# 自动选择当前可用的最佳计算设备，返回字符串
def select_training_device(torch_module) -> str:
    """Pick the best accelerator available."""
    if torch_module.cuda.is_available():
        return "cuda"
    elif hasattr(torch_module.backends, 'mps') and torch_module.backends.mps.is_available():
        return "mps"
    else:
        return "cpu"


def train_mnist_classifier(dataset_dir: Path, output_path: Path) -> Path:
    """Train MNIST classifier and save model."""
    # 选择训练设备
    device = select_training_device(torch)
    print(f"Using device: {device}")

    # 定义数据预处理
    transform = transforms.Compose([
        transforms.ToTensor(), # 将 PIL 图像或 NumPy 数组转换为 PyTorch 张量，并将像素值从 [0,255] 缩放到 [0,1]。
        # 对每个通道进行标准化：(x - mean) / std。
        # 这里 mean=0.1307，std=0.3081 是 MNIST 数据集预先计算好的均值和标准差，使得数据分布接近标准正态分布
        transforms.Normalize((0.1307,), (0.3081,)) 
    ])
    # 加载 MNIST 数据集
    full_dataset = torchvision.datasets.MNIST(
        root=str(dataset_dir.parent), 
        train=True, # 加载训练集
        download=False, # 已经下载过了，不需要再次下载
        transform=transform # 应用定义好的数据预处理
    )
    # 将数据集划分为训练集和验证集，90% 用于训练，10% 用于验证
    train_size = int(0.9 * len(full_dataset)) 
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size]) #随机划分数据集

    # 创建数据加载器
    batch_size = 64 #批量大小，每次训练迭代处理 64 张图像
    # DataLoader 负责批量读取数据，并行加载，提高训练效率。shuffle表示验证集是否需要打乱。
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    #初始化模型、损失函数、优化器
    model = MNISTClassifier().to(device)
    criterion = nn.CrossEntropyLoss() #CrossEntropyLoss 适用于多分类问题。
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001) #Adam 是一种自适应学习率的优化算法

    # 训练循环
    num_epochs = 5 #整个 MNIST 训练集完整训练的轮次
    for epoch in range(num_epochs):
        model.train() ## 设置为训练模式（启用 dropout、batch norm 等）
        total_loss = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device) #将数据移动到选定的设备上
            optimizer.zero_grad()        # 清空上一步的梯度
            outputs = model(images)      # 前向传播，得到 logits
            loss = criterion(outputs, labels) # 计算损失
            loss.backward()              # 反向传播，计算梯度
            optimizer.step()             # 更新模型参数
            total_loss += loss.item()    # 累加损失（.item() 提取标量）
        avg_loss = total_loss / len(train_loader)   # 平均损失

        # 验证阶段（每个 epoch 后）
        model.eval() # 切换到评估模式（关闭 dropout 等）
        correct = 0
        total = 0
        with torch.no_grad(): # 禁用梯度计算，节省内存
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs, 1) # 取最大值的索引（预测类别）
                total += labels.size(0) #表示到目前为止已经处理过的验证样本总数
                correct += (predicted == labels).sum().item() #表示到目前为止正确预测的总样本数
        accuracy = 100 * correct / total
        print(f"Epoch {epoch+1}: Loss={avg_loss:.4f}, Val Acc={accuracy:.2f}%")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output_path) # 只保存模型权重（state_dict），不保存整个模型结构
    print(f"Model saved to {output_path}")
    return output_path

# 定义并解析命令行参数
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the Task 2 MNIST digit classifier.")
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_MNIST_DATA_DIR / "MNIST", help="Directory containing labeled MNIST board crops.")
    parser.add_argument("--output", type=Path, default=TASK_ROOT / "models" / "mnist_classifier.npz", help="Where to save the trained classifier.")
    parser.add_argument("--download-mnist", action="store_true", help="Download MNIST into tasks/task2-detector/data/MNIST before training.")
    return parser.parse_args()


def main() -> None:
    args = parse_args() #获取用户通过命令行传入的参数
    if args.download_mnist:
        dataset_path = download_mnist_dataset(DEFAULT_MNIST_DATA_DIR)
        print(f"Downloaded MNIST dataset to: {dataset_path}")
        return

    output_path = train_mnist_classifier(args.dataset_dir, args.output)
    print(f"Saved MNIST classifier to: {output_path}")


if __name__ == "__main__":
    main()
