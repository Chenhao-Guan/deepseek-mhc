"""
Evaluation script for ResNet-mHC models

Evaluate trained models and compute metrics
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
from tqdm import tqdm
import argparse
import os
from models import resnet18_mhc, resnet34_mhc, resnet50_mhc
from train import get_data_loaders


def evaluate(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
) -> dict:
    """
    Evaluate model on a dataset.

    Returns:
        Dictionary with metrics
    """
    model.eval()
    correct = 0
    total = 0

    class_correct = {}
    class_total = {}
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in tqdm(data_loader, desc="Evaluating"):
            images, labels = images.to(device), labels.to(device)

            # Forward pass
            outputs = model(images)
            _, predicted = outputs.max(1)

            # Overall accuracy
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            # Per-class accuracy
            for i in range(labels.size(0)):
                label = labels[i].item()
                pred = predicted[i].item()
                if label not in class_total:
                    class_total[label] = 0
                    class_correct[label] = 0
                class_total[label] += 1
                if pred == label:
                    class_correct[label] += 1

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    overall_acc = 100.0 * correct / total

    # Per-class accuracy
    per_class_acc = {}
    for label in class_total:
        per_class_acc[label] = 100.0 * class_correct[label] / class_total[label]

    metrics = {
        "overall_accuracy": overall_acc,
        "correct": correct,
        "total": total,
        "per_class_accuracy": per_class_acc,
    }

    return metrics


def print_metrics(metrics: dict, num_classes: int):
    """Print evaluation metrics."""
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)

    print(f"\nOverall Accuracy: {metrics['overall_accuracy']:.2f}%")
    print(f"Correct: {metrics['correct']}/{metrics['total']}")

    print("\nPer-Class Accuracy:")
    print("-" * 60)
    for label in sorted(metrics["per_class_accuracy"].keys()):
        acc = metrics["per_class_accuracy"][label]
        bar_length = int(acc / 2)
        bar = "█" * bar_length + "░" * (50 - bar_length)
        print(f"Class {label:3d}: {acc:5.2f}% |{bar}")

    # Average per-class accuracy
    avg_per_class = sum(metrics["per_class_accuracy"].values()) / len(metrics["per_class_accuracy"])
    print("-" * 60)
    print(f"Average Per-Class Accuracy: {avg_per_class:.2f}%")
    print("=" * 60 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Evaluate ResNet-mHC")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint")
    parser.add_argument("--dataset", type=str, default="cifar10", choices=["cifar10", "cifar100"])
    parser.add_argument("--batch_size", type=int, default=100, help="Batch size")
    parser.add_argument("--gpu", type=int, default=0, help="GPU device ID")
    parser.add_argument("--num_workers", type=int, default=4, help="Data loading workers")
    args = parser.parse_args()

    # Device
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load checkpoint
    print(f"\nLoading checkpoint from {args.checkpoint}")
    if not os.path.isfile(args.checkpoint):
        print(f"Error: Checkpoint file not found: {args.checkpoint}")
        return

    checkpoint = torch.load(args.checkpoint, map_location=device)

    # Get model info from checkpoint or infer from filename
    if "model_name" in checkpoint:
        model_name = checkpoint["model_name"]
        num_streams = checkpoint.get("num_streams", 4)
        sinkhorn_iter = checkpoint.get("sinkhorn_iter", 20)
        use_dynamic_mapping = checkpoint.get("use_dynamic_mapping", True)
    else:
        # Try to infer from checkpoint filename
        import re

        filename = os.path.basename(args.checkpoint)
        if "resnet18" in filename:
            model_name = "resnet18_mhc"
        elif "resnet34" in filename:
            model_name = "resnet34_mhc"
        elif "resnet50" in filename:
            model_name = "resnet50_mhc"
        else:
            print("Warning: Could not infer model name, using resnet18_mhc")
            model_name = "resnet18_mhc"
        num_streams = 4
        sinkhorn_iter = 20
        use_dynamic_mapping = True

    print(f"Model: {model_name}")
    print(f"Num streams: {num_streams}")
    print(f"Sinkhorn iterations: {sinkhorn_iter}")
    print(f"Dynamic mapping: {use_dynamic_mapping}")

    # Get data loaders
    print(f"\nLoading {args.dataset} dataset...")
    _, val_loader, num_classes = get_data_loaders(args.dataset, args.batch_size, args.num_workers)
    print(f"Validation samples: {len(val_loader.dataset)}")

    # Create model
    print(f"\nCreating model...")
    model_fn = {
        "resnet18_mhc": resnet18_mhc,
        "resnet34_mhc": resnet34_mhc,
        "resnet50_mhc": resnet50_mhc,
    }[model_name]

    model = model_fn(
        num_streams=num_streams,
        num_classes=num_classes,
        sinkhorn_iter=sinkhorn_iter,
        use_dynamic_mapping=use_dynamic_mapping,
        in_channels=3,
    )
    model = model.to(device)

    # Load model weights
    model.load_state_dict(checkpoint["model"])
    print("Model weights loaded successfully")

    # Print training info if available
    if "epoch" in checkpoint:
        print(f"Trained for {checkpoint['epoch']} epochs")
    if "best_acc" in checkpoint:
        print(f"Best validation accuracy: {checkpoint['best_acc']:.2f}%")

    # Evaluate
    print("\nEvaluating model...")
    metrics = evaluate(model, val_loader, device)

    # Print results
    print_metrics(metrics, num_classes)

    # Save results to file
    results_file = args.checkpoint.replace(".pth", "_eval_results.txt")
    with open(results_file, "w") as f:
        f.write(f"Evaluation Results for {args.checkpoint}\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Overall Accuracy: {metrics['overall_accuracy']:.2f}%\n")
        f.write(f"Correct: {metrics['correct']}/{metrics['total']}\n\n")
        f.write("Per-Class Accuracy:\n")
        for label in sorted(metrics["per_class_accuracy"].keys()):
            f.write(f"Class {label}: {metrics['per_class_accuracy'][label]:.2f}%\n")

    print(f"Results saved to: {results_file}")


if __name__ == "__main__":
    main()
