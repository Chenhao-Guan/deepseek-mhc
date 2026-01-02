"""
Quickstart Example for mHC

This example demonstrates how to use mHC in a simple classification task.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
from models import resnet18_mhc
from tqdm import tqdm


def quickstart_example():
    """Train a small mHC model on CIFAR-10."""
    print("=" * 60)
    print("mHC Quickstart Example")
    print("=" * 60)

    # Configuration
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = 128
    num_epochs = 5
    learning_rate = 0.1
    num_streams = 4

    print(f"\nDevice: {device}")
    print(f"Batch size: {batch_size}")
    print(f"Epochs: {num_epochs}")
    print(f"Number of streams: {num_streams}")

    # Load CIFAR-10
    print("\nLoading CIFAR-10 dataset...")
    transform_train = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ]
    )
    transform_test = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ]
    )

    trainset = torchvision.datasets.CIFAR10(
        root="./data", train=True, download=True, transform=transform_train
    )
    trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=2)

    testset = torchvision.datasets.CIFAR10(
        root="./data", train=False, download=True, transform=transform_test
    )
    testloader = DataLoader(testset, batch_size=100, shuffle=False, num_workers=2)

    print(f"Train samples: {len(trainset)}")
    print(f"Test samples: {len(testset)}")

    # Create model
    print("\nCreating ResNet-18-mHC model...")
    model = resnet18_mhc(
        num_streams=num_streams,  # Number of parallel streams
        num_classes=10,  # CIFAR-10 has 10 classes
        sinkhorn_iter=20,  # Sinkhorn-Knopp iterations
        use_dynamic_mapping=True,  # Use dynamic mapping
        in_channels=3,
    )
    model = model.to(device)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[3, 4], gamma=0.1)

    # Training loop
    print("\nStarting training...")
    for epoch in range(1, num_epochs + 1):
        model.train()
        train_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(trainloader, desc=f"Epoch {epoch}/{num_epochs}")
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)

            # Forward
            outputs = model(images)
            loss = criterion(outputs, labels)

            # Backward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # Metrics
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            pbar.set_postfix(
                {
                    "loss": f"{loss.item():.4f}",
                    "acc": f"{100.*correct/total:.2f}%",
                }
            )

        scheduler.step()

        # Validation
        model.eval()
        test_loss = 0.0
        test_correct = 0
        test_total = 0

        with torch.no_grad():
            for images, labels in testloader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)

                test_loss += loss.item()
                _, predicted = outputs.max(1)
                test_total += labels.size(0)
                test_correct += predicted.eq(labels).sum().item()

        train_acc = 100.0 * correct / total
        test_acc = 100.0 * test_correct / test_total

        print(
            f"Epoch {epoch}: Train Acc: {train_acc:.2f}%, Test Acc: {test_acc:.2f}%"
        )

    print("\n" + "=" * 60)
    print("Training completed!")
    print("=" * 60)

    # Save model
    torch.save(model.state_dict(), "mhc_quickstart_model.pth")
    print("Model saved to: mhc_quickstart_model.pth")


if __name__ == "__main__":
    quickstart_example()
