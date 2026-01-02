"""
Unit tests for mHC implementation

Run all tests with: python -m pytest tests/
Or run individual tests: python tests/test_mhc.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn as nn
from mhc import (
    SinkhornKnopp,
    DoublyStochasticProjection,
    MHCBlock,
    MHCBlockBottleneck,
    flatten_streams,
    expand_streams,
    apply_mapping,
    get_optimal_block_size,
)
from models import resnet18_mhc, resnet50_mhc


def test_sinkhorn_knopp():
    """Test Sinkhorn-Knopp algorithm."""
    print("\n" + "=" * 60)
    print("Testing Sinkhorn-Knopp Algorithm")
    print("=" * 60)

    sinkhorn = SinkhornKnopp(num_iter=20)
    x = torch.randn(4, 4, 4)  # Batch of 4 matrices

    # Project to doubly stochastic
    x_ds = sinkhorn(x)

    # Test properties
    # 1. Row sums should be ~1
    row_sums = x_ds.sum(dim=-1)
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5), "Row sums != 1"
    print("✓ Row sums are 1.0")

    # 2. Column sums should be ~1
    col_sums = x_ds.sum(dim=-2)
    assert torch.allclose(col_sums, torch.ones_like(col_sums), atol=1e-5), "Column sums != 1"
    print("✓ Column sums are 1.0")

    # 3. All elements non-negative
    assert torch.all(x_ds >= 0), "Matrix has negative elements"
    print("✓ All elements are non-negative")

    # 4. Spectral norm ≤ 1
    from torch.linalg import matrix_norm

    spectral_norms = [matrix_norm(x_ds[i], ord=2).item() for i in range(x_ds.shape[0])]
    assert all(n <= 1.01 for n in spectral_norms), f"Spectral norm > 1: {spectral_norms}"
    print(f"✓ Spectral norms ≤ 1.0: {[f'{n:.4f}' for n in spectral_norms]}")

    print("\n✓ Sinkhorn-Knopp test passed!")


def test_stream_operations():
    """Test stream flattening and expansion operations."""
    print("\n" + "=" * 60)
    print("Testing Stream Operations")
    print("=" * 60)

    batch_size, num_streams, channels, height, width = 2, 4, 64, 32, 32

    # Test flatten
    x = torch.randn(batch_size, num_streams, channels, height, width)
    x_flat = flatten_streams(x, num_streams)

    expected_shape = (batch_size, num_streams * channels, height, width)
    assert x_flat.shape == expected_shape, f"Flatten shape mismatch: {x_flat.shape} != {expected_shape}"
    print(f"✓ Flatten: {x.shape} -> {x_flat.shape}")

    # Test expand
    x_expanded = expand_streams(x_flat, num_streams, channels)
    assert x_expanded.shape == x.shape, f"Expand shape mismatch: {x_expanded.shape} != {x.shape}"
    print(f"✓ Expand: {x_flat.shape} -> {x_expanded.shape}")

    # Test round-trip preservation
    assert torch.allclose(x, x_expanded, atol=1e-6), "Round-trip failed"
    print("✓ Round-trip preservation")

    print("\n✓ Stream operations test passed!")


def test_mapping_application():
    """Test applying mapping matrix to streams."""
    print("\n" + "=" * 60)
    print("Testing Mapping Application")
    print("=" * 60)

    batch_size, num_streams, channels, height, width = 2, 4, 64, 32, 32

    # Create streams
    streams = torch.randn(batch_size, num_streams, channels, height, width)

    # Create identity mapping (should preserve streams)
    identity_matrix = torch.eye(num_streams).unsqueeze(0).expand(batch_size, -1, -1)

    mixed = apply_mapping(streams, identity_matrix)

    # Identity mapping should preserve the input
    assert torch.allclose(streams, mixed, atol=1e-5), "Identity mapping failed"
    print("✓ Identity mapping preserves streams")

    # Create uniform mixing matrix
    uniform_matrix = torch.ones(num_streams, num_streams) / num_streams
    uniform_matrix = uniform_matrix.unsqueeze(0).expand(batch_size, -1, -1)

    mixed_uniform = apply_mapping(streams, uniform_matrix)
    assert mixed_uniform.shape == streams.shape, "Mixed shape mismatch"
    print(f"✓ Uniform mixing: {streams.shape} -> {mixed_uniform.shape}")

    # Check that uniform mixing averages the streams
    expected_avg = streams.mean(dim=1, keepdim=True).expand(-1, num_streams, -1, -1, -1)
    assert torch.allclose(mixed_uniform, expected_avg, atol=1e-5), "Uniform mixing incorrect"
    print("✓ Uniform mixing correctly averages streams")

    print("\n✓ Mapping application test passed!")


def test_mhc_block():
    """Test MHC block forward pass."""
    print("\n" + "=" * 60)
    print("Testing MHC Block")
    print("=" * 60)

    # Test basic MHC block (in_channels must equal out_channels for residual connection)
    block = MHCBlock(in_channels=64, out_channels=64, num_streams=4)
    x = torch.randn(2, 64, 56, 56)

    print(f"Block parameters: {sum(p.numel() for p in block.parameters()):,}")

    # Forward pass
    out = block(x)
    print(f"Forward pass: {x.shape} -> {out.shape}")

    assert out.shape == (2, 64, 56, 56), "Output shape mismatch"
    print("✓ Basic MHC block")

    # Test with stride (need downsample for different dimensions)
    downsample = nn.Sequential(
        nn.Conv2d(64, 128, kernel_size=1, stride=2, bias=False),
        nn.BatchNorm2d(128),
    )
    block_stride = MHCBlock(in_channels=64, out_channels=128, num_streams=4, stride=2, downsample=downsample)
    out_stride = block_stride(x)

    assert out_stride.shape == (2, 128, 28, 28), "Stride output shape mismatch"
    print(f"✓ MHC block with stride 2: {x.shape} -> {out_stride.shape}")

    # Test bottleneck
    bottleneck = MHCBlockBottleneck(in_channels=256, out_channels=64, num_streams=4)
    x_bn = torch.randn(2, 256, 56, 56)
    out_bn = bottleneck(x_bn)

    assert out_bn.shape == (2, 256, 56, 56), "Bottleneck output shape mismatch"
    print(f"✓ MHC bottleneck: {x_bn.shape} -> {out_bn.shape}")

    # Test gradient flow
    x_grad = torch.randn(2, 64, 56, 56, requires_grad=True)
    out_grad = block(x_grad)
    loss = out_grad.sum()
    loss.backward()

    assert x_grad.grad is not None, "Gradient not computed"
    assert not torch.isnan(x_grad.grad).any(), "Gradient has NaN values"
    print("✓ Gradient flow works correctly")

    print("\n✓ MHC block test passed!")


def test_resnet_mhc():
    """Test ResNet-mHC models."""
    print("\n" + "=" * 60)
    print("Testing ResNet-mHC Models")
    print("=" * 60)

    # Test ResNet-18
    model18 = resnet18_mhc(num_streams=4, num_classes=10)
    x = torch.randn(2, 3, 224, 224)
    out18 = model18(x)

    assert out18.shape == (2, 10), f"ResNet-18 output mismatch: {out18.shape}"
    params18 = sum(p.numel() for p in model18.parameters())
    print(f"✓ ResNet-18-mHC: {x.shape} -> {out18.shape}, params: {params18:,}")

    # Test ResNet-50
    model50 = resnet50_mhc(num_streams=4, num_classes=1000)
    out50 = model50(x)

    assert out50.shape == (2, 1000), f"ResNet-50 output mismatch: {out50.shape}"
    params50 = sum(p.numel() for p in model50.parameters())
    print(f"✓ ResNet-50-mHC: {x.shape} -> {out50.shape}, params: {params50:,}")

    # Test different stream counts
    for num_streams in [2, 4, 8]:
        model = resnet18_mhc(num_streams=num_streams, num_classes=10)
        out = model(x)
        assert out.shape == (2, 10), f"Stream count {num_streams} failed"
        print(f"✓ ResNet-18 with {num_streams} streams works")

    print("\n✓ ResNet-mHC models test passed!")


def test_optimal_block_size():
    """Test optimal block size calculation."""
    print("\n" + "=" * 60)
    print("Testing Optimal Block Size")
    print("=" * 60)

    test_cases = [
        (24, 4),
        (50, 8),
        (100, 2),
    ]

    for total_layers, expansion_rate in test_cases:
        block_size = get_optimal_block_size(total_layers, expansion_rate)
        print(f"L={total_layers}, n={expansion_rate} -> optimal block size: {block_size}")
        assert block_size >= 1, "Block size should be at least 1"
        assert block_size <= total_layers, "Block size should not exceed total layers"

    print("\n✓ Optimal block size test passed!")


def test_stability():
    """Test numerical stability of mHC components."""
    print("\n" + "=" * 60)
    print("Testing Numerical Stability")
    print("=" * 60)

    # Test Sinkhorn with extreme inputs
    sinkhorn = SinkhornKnopp(num_iter=20)

    # Large values
    x_large = torch.randn(4, 4, 4) * 100
    x_ds_large = sinkhorn(x_large)
    assert not torch.isnan(x_ds_large).any(), "NaN with large inputs"
    assert not torch.isinf(x_ds_large).any(), "Inf with large inputs"
    print("✓ Stable with large inputs")

    # Small values
    x_small = torch.randn(4, 4, 4) * 0.01
    x_ds_small = sinkhorn(x_small)
    assert not torch.isnan(x_ds_small).any(), "NaN with small inputs"
    assert not torch.isinf(x_ds_small).any(), "Inf with small inputs"
    print("✓ Stable with small inputs")

    # Deep stack of MHC blocks (test compositional stability)
    block = MHCBlock(in_channels=64, out_channels=64, num_streams=4)
    x = torch.randn(1, 64, 32, 32)

    for i in range(10):
        x = block(x)
        assert not torch.isnan(x).any(), f"NaN at depth {i}"
        assert not torch.isinf(x).any(), f"Inf at depth {i}"

    print(f"✓ Stable through 10 stacked MHC blocks")

    print("\n✓ Numerical stability test passed!")


def run_all_tests():
    """Run all tests."""
    print("\n" + "=" * 60)
    print("Running mHC Test Suite")
    print("=" * 60)

    tests = [
        test_sinkhorn_knopp,
        test_stream_operations,
        test_mapping_application,
        test_mhc_block,
        test_resnet_mhc,
        test_optimal_block_size,
        test_stability,
    ]

    passed = 0
    failed = 0

    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            failed += 1
            print(f"\n✗ Test failed: {test.__name__}")
            print(f"Error: {e}")
            import traceback

            traceback.print_exc()

    print("\n" + "=" * 60)
    print(f"Test Results: {passed} passed, {failed} failed")
    print("=" * 60)

    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
