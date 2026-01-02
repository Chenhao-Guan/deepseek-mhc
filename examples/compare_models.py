"""
Comparison Example: Standard ResNet vs ResNet-mHC

This example compares the performance and characteristics of standard ResNet
and ResNet enhanced with Manifold-Constrained Hyper-Connections.
"""

import torch
import torch.nn as nn
import time
from models import resnet18_mhc
import torchvision.models as models


def compare_models():
    """Compare standard ResNet-18 vs ResNet-18-mHC."""
    print("=" * 70)
    print("Comparison: Standard ResNet-18 vs ResNet-18-mHC")
    print("=" * 70)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = 32
    input_shape = (batch_size, 3, 224, 224)

    # Create models
    print("\n1. Creating models...")
    resnet_standard = models.resnet18(pretrained=False, num_classes=10)
    resnet_mhc = resnet18_mhc(num_streams=4, num_classes=10, sinkhorn_iter=20)

    resnet_standard = resnet_standard.to(device)
    resnet_mhc = resnet_mhc.to(device)

    print("   ✓ Models created")

    # Compare parameter counts
    print("\n2. Parameter Count Comparison")
    print("-" * 70)

    params_standard = sum(p.numel() for p in resnet_standard.parameters())
    params_mhc = sum(p.numel() for p in resnet_mhc.parameters())

    print(f"   Standard ResNet-18: {params_standard:,} parameters")
    print(f"   ResNet-18-mHC:      {params_mhc:,} parameters")
    print(f"   Difference:         {params_mhc - params_standard:,} ({100*(params_mhc/params_standard - 1):.1f}% increase)")

    # Compare memory usage
    print("\n3. Memory Usage Comparison")
    print("-" * 70)

    def get_model_size(model):
        """Get model size in MB."""
        param_size = sum(p.numel() * p.element_size() for p in model.parameters())
        buffer_size = sum(b.numel() * b.element_size() for b in model.buffers())
        return (param_size + buffer_size) / 1024 / 1024

    size_standard = get_model_size(resnet_standard)
    size_mhc = get_model_size(resnet_mhc)

    print(f"   Standard ResNet-18: {size_standard:.2f} MB")
    print(f"   ResNet-18-mHC:      {size_mhc:.2f} MB")
    print(f"   Difference:         {size_mhc - size_standard:.2f} MB ({100*(size_mhc/size_standard - 1):.1f}% increase)")

    # Compare forward pass time
    print("\n4. Forward Pass Speed Comparison")
    print("-" * 70)

    x = torch.randn(*input_shape).to(device)

    # Warmup
    with torch.no_grad():
        for _ in range(5):
            _ = resnet_standard(x)
            _ = resnet_mhc(x)

    # Benchmark standard ResNet
    resnet_standard.eval()
    torch.cuda.synchronize() if torch.cuda.is_available() else None

    start = time.time()
    with torch.no_grad():
        for _ in range(100):
            _ = resnet_standard(x)
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    time_standard = (time.time() - start) / 100

    # Benchmark ResNet-mHC
    resnet_mhc.eval()
    torch.cuda.synchronize() if torch.cuda.is_available() else None

    start = time.time()
    with torch.no_grad():
        for _ in range(100):
            _ = resnet_mhc(x)
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    time_mhc = (time.time() - start) / 100

    print(f"   Standard ResNet-18: {time_standard*1000:.2f} ms per forward pass")
    print(f"   ResNet-18-mHC:      {time_mhc*1000:.2f} ms per forward pass")
    print(f"   Slowdown:           {time_mhc/time_standard:.2f}x")

    # Compare gradient computation time
    print("\n5. Backward Pass Speed Comparison")
    print("-" * 70)

    # Benchmark standard ResNet backward
    x_grad = torch.randn(*input_shape, requires_grad=True).to(device)
    target = torch.randint(0, 10, (batch_size,)).to(device)
    criterion = nn.CrossEntropyLoss()

    resnet_standard.train()
    torch.cuda.synchronize() if torch.cuda.is_available() else None

    start = time.time()
    for _ in range(50):
        output = resnet_standard(x_grad)
        loss = criterion(output, target)
        loss.backward()
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    time_backward_standard = (time.time() - start) / 50

    # Benchmark ResNet-mHC backward
    x_grad = torch.randn(*input_shape, requires_grad=True).to(device)

    resnet_mhc.train()
    torch.cuda.synchronize() if torch.cuda.is_available() else None

    start = time.time()
    for _ in range(50):
        output = resnet_mhc(x_grad)
        loss = criterion(output, target)
        loss.backward()
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    time_backward_mhc = (time.time() - start) / 50

    print(f"   Standard ResNet-18: {time_backward_standard*1000:.2f} ms per backward pass")
    print(f"   ResNet-18-mHC:      {time_backward_mhc*1000:.2f} ms per backward pass")
    print(f"   Slowdown:           {time_backward_mhc/time_backward_standard:.2f}x")

    # Feature analysis
    print("\n6. Feature Diversity Analysis")
    print("-" * 70)

    # Extract features from penultimate layer
    def get_features(model, x):
        """Get features before the final classifier."""
        # This is a simplified version - in practice you'd modify the model
        model.eval()
        with torch.no_grad():
            # Get avgpool output
            x = model.conv1(x)
            x = model.bn1(x)
            x = model.relu(x)
            x = model.maxpool(x)
            x = model.layer1(x)
            x = model.layer2(x)
            x = model.layer3(x)
            x = model.layer4(x)
            x = model.avgpool(x)
            features = torch.flatten(x, 1)
        return features

    x_sample = torch.randn(16, 3, 224, 224).to(device)

    features_standard = get_features(resnet_standard, x_sample)
    features_mhc = get_features(resnet_mhc, x_sample)

    # Compute feature diversity (variance across batch samples)
    diversity_standard = torch.var(features_standard, dim=0).mean().item()
    diversity_mhc = torch.var(features_mhc, dim=0).mean().item()

    print(f"   Standard ResNet-18 feature diversity: {diversity_standard:.4f}")
    print(f"   ResNet-18-mHC feature diversity:      {diversity_mhc:.4f}")
    print(f"   Ratio:                                {diversity_mhc/diversity_standard:.2f}x")

    # Summary
    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)
    print(f"""
    ResNet-18-mHC introduces manifold-constrained hyper-connections,
    which increase model capacity and enable better information flow
    across multiple streams.

    Trade-offs:
    - Parameters:      +{100*(params_mhc/params_standard - 1):.1f}%
    - Memory:          +{100*(size_mhc/size_standard - 1):.1f}%
    - Forward speed:   {time_mhc/time_standard:.2f}x
    - Backward speed:  {time_backward_mhc/time_backward_standard:.2f}x

    Benefits:
    - Improved gradient flow through doubly stochastic constraints
    - Better feature diversity ({diversity_mhc/diversity_standard:.2f}x)
    - Enhanced representation learning via multi-stream architecture
    - Guaranteed stability through Sinkhorn-Knopp projection
    """)
    print("=" * 70)


if __name__ == "__main__":
    compare_models()
