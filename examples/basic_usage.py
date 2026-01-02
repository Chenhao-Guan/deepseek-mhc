"""
Basic Usage Example for mHC

This script demonstrates the simplest way to use mHC in your projects.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
from models import resnet18_mhc

def main():
    print("=" * 70)
    print("mHC Basic Usage Example")
    print("=" * 70)

    # 1. Create a model
    print("\n1. Creating ResNet-18 with mHC...")
    model = resnet18_mhc(
        num_streams=4,      # Number of parallel streams (expansion rate)
        num_classes=10,     # Number of output classes
        sinkhorn_iter=20,   # Sinkhorn-Knopp iterations (default: 20)
        use_dynamic_mapping=True,  # Use dynamic mapping (default: True)
    )

    # 2. Prepare input
    print("\n2. Preparing input tensor...")
    # Batch size: 2, Channels: 3, Height: 224, Width: 224
    x = torch.randn(2, 3, 224, 224)
    print(f"   Input shape: {x.shape}")

    # 3. Forward pass
    print("\n3. Running forward pass...")
    model.eval()
    with torch.no_grad():
        output = model(x)
    print(f"   Output shape: {output.shape}")

    # 4. Get predictions
    print("\n4. Getting predictions...")
    probabilities = torch.softmax(output, dim=1)
    predicted_classes = torch.argmax(probabilities, dim=1)
    print(f"   Predicted classes: {predicted_classes.tolist()}")
    print(f"   Top probabilities: {probabilities.max(dim=1).values.tolist()}")

    # 5. Model info
    print("\n5. Model Information:")
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   Total parameters: {total_params:,}")
    print(f"   Trainable parameters: {trainable_params:,}")

    # 6. Save model
    print("\n6. Saving model...")
    torch.save(model.state_dict(), "mhc_basic_model.pth")
    print("   ✓ Model saved to: mhc_basic_model.pth")

    print("\n" + "=" * 70)
    print("Basic usage example completed!")
    print("=" * 70)

    print("\nNext steps:")
    print("  - Train on your dataset: python train.py --model resnet18_mhc --dataset cifar10")
    print("  - Try different stream counts: num_streams=2, 4, or 8")
    print("  - Use larger models: resnet50_mhc, resnet101_mhc")
    print("  - See examples/ for more detailed usage")


if __name__ == "__main__":
    main()
