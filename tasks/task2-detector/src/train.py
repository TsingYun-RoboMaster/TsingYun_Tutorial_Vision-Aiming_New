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
        self.model = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128),
            nn.ReLU(),                          # add non-linearity
            nn.Linear(128, num_classes)
        )

    def forward(self, inputs):
        # TODO(student): fill in your forward process according to your model
        return self.model(inputs)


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
    elif torch_module.backends.mps.is_available():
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
    device = select_training_device(torch)
    dataset = torchvision.datasets.MNIST(root=dataset_dir, train=True, download=False, transform=torchvision.transforms.Compose([
    torchvision.transforms.ToTensor(),
    ]))
    
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
    model = MNISTClassifier().to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    num_epochs = 5

    for epoch in range(num_epochs):
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        print(f'Epoch {epoch+1}/{num_epochs}, Validation Accuracy: {100 * correct / total:.2f}%')

    torch.save(model.state_dict(), output_path)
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
