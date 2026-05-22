"""Training scaffold for the Task 2 MNIST digit classifier."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn

TASK_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MNIST_DATA_DIR = TASK_ROOT / "data"


def download_mnist_dataset(data_dir: Path = DEFAULT_MNIST_DATA_DIR) -> Path:
    """Download torchvision MNIST into the Task 2 data directory."""
    import torchvision

    data_dir.mkdir(parents=True, exist_ok=True)
    torchvision.datasets.MNIST(root=data_dir, train=True, download=True)
    torchvision.datasets.MNIST(root=data_dir, train=False, download=True)
    return data_dir / "MNIST"


class MNISTClassifier(nn.Module):
    """Small PyTorch classifier scaffold for 28x28 MNIST crops."""

    def __init__(self, input_size: int = 28 * 28, num_classes: int = 10) -> None:
        super().__init__()
        # TODO(student): fill in your custom model architectures
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(input_size, 256)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(256, 128)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(128, num_classes)

    def forward(self, inputs):
        # TODO(student): fill in your forward process according to your model
        x = self.flatten(inputs)
        x = self.fc1(x)
        x = self.relu1(x)
        x = self.fc2(x)
        x = self.relu2(x)
        x = self.fc3(x)
        return x


def select_training_device(torch_module) -> str:
    # TODO(student): Pick the best accelerator available on the student's PC.
    # if torch reports CUDA is available:
    #     return "cuda" for NVIDIA GPU training
    # else if torch reports MPS is available:
    #     return "mps" for Apple Silicon GPU training
    # otherwise:
    #     return "cpu" so training still works without an accelerator
    if torch_module.cuda.is_available():
        return "cuda"
    elif hasattr(torch_module.backends, "mps") and torch_module.backends.mps.is_available():
        return "mps"
    else:
        return "cpu"


def train_mnist_classifier(dataset_dir: Path, output_path: Path) -> Path:
    
    from torch.utils.data import DataLoader, random_split
    import torchvision
    # TODO(student): Train the MNIST digit classifier used by model.py.
    # device = select_training_device(torch)
    # move the model and each batch to device
    # read training images and labels from dataset_dir
    # split examples into training and validation sets
    # preprocess every image the same way model.preprocess_mnist_crop does
    # model = MNISTClassifier()
    # choose loss function, optimizer, batch size, and number of epochs
    # train until validation accuracy is stable
    # save the trained model weights or serialized estimator to output_path
    # return output_path
    import torchvision.transforms as transforms
    import numpy as np

    device = select_training_device(torch)

    transform = transforms.Compose([
        transforms.ToTensor(),
    ])

    train_full = torchvision.datasets.MNIST(
        root=dataset_dir.parent, train=True, download=False, transform=transform
    )
    train_size = int(0.9 * len(train_full))
    val_size = len(train_full) - train_size
    train_set, val_set = random_split(train_full, [train_size, val_size])

    train_loader = DataLoader(train_set, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=64, shuffle=False)

    model = MNISTClassifier().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    num_epochs = 10
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)
                outputs = model(batch_x)
                _, predicted = torch.max(outputs, 1)
                total += batch_y.size(0)
                correct += (predicted == batch_y).sum().item()

        val_acc = correct / total
        print(f"Epoch {epoch + 1}/{num_epochs}, Loss: {running_loss / len(train_loader):.4f}, Val Acc: {val_acc:.4f}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    state_dict = model.cpu().state_dict()
    np.savez(output_path, **{k: v.numpy() for k, v in state_dict.items()})

    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the Task 2 MNIST digit classifier.")
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_MNIST_DATA_DIR / "MNIST", help="Directory containing labeled MNIST board crops.")
    parser.add_argument("--output", type=Path, default=TASK_ROOT / "models" / "mnist_classifier.npz", help="Where to save the trained classifier.")
    parser.add_argument("--download-mnist", action="store_true", help="Download MNIST into tasks/task2-detector/data/MNIST before training.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.download_mnist:
        dataset_path = download_mnist_dataset(DEFAULT_MNIST_DATA_DIR)
        print(f"Downloaded MNIST dataset to: {dataset_path}")
        return

    output_path = train_mnist_classifier(args.dataset_dir, args.output)
    print(f"Saved MNIST classifier to: {output_path}")


if __name__ == "__main__":
    main()
