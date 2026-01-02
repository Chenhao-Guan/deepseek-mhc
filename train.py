"""
Training script for ResNet-mHC models

Supports CIFAR-10, CIFAR-100, and ImageNet datasets
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
from tqdm import tqdm
import argparse
import os
import time
from models import resnet18_mhc, resnet34_mhc, resnet50_mhc


class AverageMeter:
    """Computes and stores the average and current value."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def train_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    epoch: int,
    device: torch.device,
) -> tuple:
    """
    Train for one epoch.

    Returns:
        Average loss and accuracy
    """
    model.train()
    losses = AverageMeter()
    accs = AverageMeter()

    pbar = tqdm(train_loader, desc=f"Epoch {epoch}")
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)

        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, labels)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Metrics
        _, predicted = outputs.max(1)
        correct = predicted.eq(labels).sum().item()
        acc = 100.0 * correct / labels.size(0)

        losses.update(loss.item(), images.size(0))
        accs.update(acc, images.size(0))

        pbar.set_postfix({"loss": f"{losses.avg:.4f}", "acc": f"{accs.avg:.2f}%"})

    return losses.avg, accs.avg


def validate(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple:
    """
    Validate the model.

    Returns:
        Average loss and accuracy
    """
    model.eval()
    losses = AverageMeter()
    accs = AverageMeter()

    with torch.no_grad():
        pbar = tqdm(val_loader, desc="Validation")
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)

            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)

            # Metrics
            _, predicted = outputs.max(1)
            correct = predicted.eq(labels).sum().item()
            acc = 100.0 * correct / labels.size(0)

            losses.update(loss.item(), images.size(0))
            accs.update(acc, images.size(0))

            pbar.set_postfix({"loss": f"{losses.avg:.4f}", "acc": f"{accs.avg:.2f}%"})

    return losses.avg, accs.avg


def get_data_loaders(
    dataset: str,
    batch_size: int,
    num_workers: int = 4,
) -> tuple:
    """
    Get train and validation data loaders.

    Args:
        dataset: 'cifar10', 'cifar100', or 'imagenet'
        batch_size: Batch size
        num_workers: Number of data loading workers

    Returns:
        (train_loader, val_loader, num_classes)
    """
    if dataset == "cifar10":
        transform_train = transforms.Compose(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(
                    (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)
                ),
            ]
        )
        transform_test = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(
                    (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)
                ),
            ]
        )

        trainset = torchvision.datasets.CIFAR10(
            root="./data", train=True, download=True, transform=transform_train
        )
        valset = torchvision.datasets.CIFAR10(
            root="./data", train=False, download=True, transform=transform_test
        )
        num_classes = 10

    elif dataset == "cifar100":
        transform_train = transforms.Compose(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(
                    (0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)
                ),
            ]
        )
        transform_test = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(
                    (0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)
                ),
            ]
        )

        trainset = torchvision.datasets.CIFAR100(
            root="./data", train=True, download=True, transform=transform_train
        )
        valset = torchvision.datasets.CIFAR100(
            root="./data", train=False, download=True, transform=transform_test
        )
        num_classes = 100

    elif dataset == "imagenet":
        # Placeholder for ImageNet
        # Users need to provide their own ImageNet data path
        raise NotImplementedError(
            "ImageNet requires manual data path configuration. "
            "Please modify the data loading code for your ImageNet setup."
        )

    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    train_loader = DataLoader(
        trainset, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    val_loader = DataLoader(
        valset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )

    return train_loader, val_loader, num_classes


def main():
    parser = argparse.ArgumentParser(description="Train ResNet-mHC")
    parser.add_argument("--model", type=str, default="resnet18_mhc", help="Model architecture")
    parser.add_argument("--dataset", type=str, default="cifar10", choices=["cifar10", "cifar100"])
    parser.add_argument("--num_streams", type=int, default=4, help="Number of mHC streams")
    parser.add_argument("--sinkhorn_iter", type=int, default=20, help="Sinkhorn iterations")
    parser.add_argument(
        "--static_mapping", action="store_true", help="Use static mapping instead of dynamic"
    )
    parser.add_argument("--batch_size", type=int, default=128, help="Batch size")
    parser.add_argument("--epochs", type=int, default=200, help="Number of epochs")
    parser.add_argument("--lr", type=float, default=0.1, help="Initial learning rate")
    parser.add_argument("--momentum", type=float, default=0.9, help="SGD momentum")
    parser.add_argument("--weight_decay", type=float, default=5e-4, help="Weight decay")
    parser.add_argument("--milestones", type=int, nargs="+", default=[100, 150], help="LR milestones")
    parser.add_argument("--gpu", type=int, default=0, help="GPU device ID")
    parser.add_argument("--num_workers", type=int, default=4, help="Data loading workers")
    parser.add_argument("--save_dir", type=str, default="./checkpoints", help="Checkpoint directory")
    parser.add_argument("--resume", type=str, default="", help="Resume from checkpoint")
    args = parser.parse_args()

    # Device
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Create save directory
    os.makedirs(args.save_dir, exist_ok=True)

    # Get data loaders
    print(f"\nLoading {args.dataset} dataset...")
    train_loader, val_loader, num_classes = get_data_loaders(
        args.dataset, args.batch_size, args.num_workers
    )
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Val samples: {len(val_loader.dataset)}")
    print(f"Number of classes: {num_classes}")

    # Create model
    print(f"\nCreating {args.model} model...")
    model_fn = {
        "resnet18_mhc": resnet18_mhc,
        "resnet34_mhc": resnet34_mhc,
        "resnet50_mhc": resnet50_mhc,
    }[args.model]

    model = model_fn(
        num_streams=args.num_streams,
        num_classes=num_classes,
        sinkhorn_iter=args.sinkhorn_iter,
        use_dynamic_mapping=not args.static_mapping,
        in_channels=3,
    )
    model = model.to(device)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(
        model.parameters(), lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay
    )
    scheduler = optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=args.milestones, gamma=0.1
    )

    # Resume from checkpoint if specified
    start_epoch = 0
    best_acc = 0.0
    if args.resume:
        if os.path.isfile(args.resume):
            print(f"\nLoading checkpoint from {args.resume}")
            checkpoint = torch.load(args.resume)
            model.load_state_dict(checkpoint["model"])
            optimizer.load_state_dict(checkpoint["optimizer"])
            scheduler.load_state_dict(checkpoint["scheduler"])
            start_epoch = checkpoint["epoch"]
            best_acc = checkpoint["best_acc"]
            print(f"Resumed from epoch {start_epoch}, best acc: {best_acc:.2f}%")

    # Training loop
    print("\nStarting training...")
    for epoch in range(start_epoch + 1, args.epochs + 1):
        # Train
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, epoch, device
        )

        # Validate
        val_loss, val_acc = validate(model, val_loader, criterion, device)

        # Learning rate scheduling
        scheduler.step()

        # Save checkpoint
        is_best = val_acc > best_acc
        best_acc = max(val_acc, best_acc)

        checkpoint = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_acc": best_acc,
        }

        # Save latest checkpoint
        latest_path = os.path.join(args.save_dir, f"{args.model}_latest.pth")
        torch.save(checkpoint, latest_path)

        # Save best checkpoint
        if is_best:
            best_path = os.path.join(args.save_dir, f"{args.model}_best.pth")
            torch.save(checkpoint, best_path)
            print(f"*** New best accuracy: {best_acc:.2f}% ***")

        # Print epoch summary
        print(
            f"\nEpoch {epoch}/{args.epochs} - "
            f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}% | "
            f"Best: {best_acc:.2f}%\n"
        )

    print(f"\nTraining completed! Best accuracy: {best_acc:.2f}%")


if __name__ == "__main__":
    main()
