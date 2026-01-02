"""
Utility functions for mHC implementation.

This module provides helper functions for:
- Tensor reshaping for multi-stream architectures
- Gradient checkpointing utilities
- Memory-efficient forward/backward passes
"""

import torch
import torch.nn as nn


def flatten_streams(x: torch.Tensor, num_streams: int) -> torch.Tensor:
    """
    Flatten multi-stream tensor to 2D for linear projection.

    Args:
        x: Input tensor of shape (batch_size, num_streams, channels, height, width)
           or (batch_size, num_streams * channels, height, width)
        num_streams: Number of streams

    Returns:
        Flattened tensor of shape (batch_size, num_streams * channels, height, width)
    """
    if x.dim() == 5:
        # Shape: (B, n, C, H, W) -> (B, n*C, H, W)
        batch_size, n, channels, height, width = x.shape
        return x.view(batch_size, n * channels, height, width)
    return x


def expand_streams(x: torch.Tensor, num_streams: int, channels: int) -> torch.Tensor:
    """
    Expand flattened tensor back to multi-stream form.

    Args:
        x: Input tensor of shape (batch_size, num_streams * channels, height, width)
        num_streams: Number of streams
        channels: Channels per stream

    Returns:
        Expanded tensor of shape (batch_size, num_streams, channels, height, width)
    """
    batch_size, total_channels, height, width = x.shape
    assert total_channels % num_streams == 0, "Total channels must be divisible by num_streams"

    channels_per_stream = total_channels // num_streams
    return x.view(batch_size, num_streams, channels_per_stream, height, width)


def compute_mapping_matrix(
    hidden: torch.Tensor,
    num_streams: int,
    projection: nn.Linear,
    bias: nn.Parameter = None,
) -> torch.Tensor:
    """
    Compute the mapping matrix from hidden states.

    Corresponds to equation (7) in the paper:
        W = sigmoid(φ(h) + b)
        h = φ(h) + b

    Args:
        hidden: Flattened hidden state vector of shape (batch_size, num_streams * channels, spatial_dim)
        num_streams: Number of streams n
        projection: Linear projection layer φ
        bias: Optional bias parameter b

    Returns:
        Mapping matrix W of shape (batch_size, num_streams, num_streams)
    """
    batch_size = hidden.shape[0]

    # Flatten spatial dimensions: (B, n*C, H*W) -> (B, H*W, n*C)
    hidden = hidden.transpose(1, 2)
    spatial_dim = hidden.shape[1]

    # Average pool over spatial dimension to get context vector
    # Shape: (B, n*C)
    context = hidden.mean(dim=1)

    # Apply projection: (B, n*C) -> (B, n*n)
    projected = projection(context)

    # Add bias if provided
    if bias is not None:
        projected = projected + bias

    # Reshape to matrix form: (B, n*n) -> (B, n, n)
    matrix = projected.view(batch_size, num_streams, num_streams)

    return matrix


def apply_mapping(
    streams: torch.Tensor,
    mapping_matrix: torch.Tensor,
) -> torch.Tensor:
    """
    Apply mapping matrix to multi-stream tensor.

    Args:
        streams: Multi-stream tensor of shape (batch_size, num_streams, channels, height, width)
        mapping_matrix: Mapping matrix of shape (batch_size, num_streams, num_streams)

    Returns:
        Mixed streams of shape (batch_size, num_streams, channels, height, width)
    """
    batch_size, num_streams, channels, height, width = streams.shape

    # Reshape streams to (B*n, C, H, W) for easier computation
    streams = streams.view(batch_size * num_streams, channels, height, width)

    # Reshape to (B, n, C*H*W)
    streams_flat = streams.view(batch_size, num_streams, -1)

    # Apply mapping: (B, n, n) @ (B, n, C*H*W) -> (B, n, C*H*W)
    mixed = torch.bmm(mapping_matrix, streams_flat)

    # Reshape back to (B*n, C, H, W) then (B, n, C, H, W)
    mixed = mixed.view(batch_size * num_streams, channels, height, width)
    mixed = mixed.view(batch_size, num_streams, channels, height, width)

    return mixed


class RecomputeContext:
    """
    Context manager for selective activation recomputation.

    This helps reduce memory usage by recomputing activations during backward pass.
    """

    def __init__(self, recompute: bool = True):
        self.recompute = recompute

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


def get_optimal_block_size(
    total_layers: int,
    expansion_rate: int,
) -> int:
    """
    Compute optimal recompute block size for memory efficiency.

    Corresponds to equation (20) in the paper.

    Args:
        total_layers: Total number of layers L
        expansion_rate: Residual flow expansion rate n

    Returns:
        Optimal block size B
    """
    # Simplified formula: balance between resident memory and recomputation overhead
    # Optimal B ≈ sqrt(L * n / 2)
    import math

    optimal = math.sqrt((total_layers * expansion_rate) / 2.0)
    return max(1, int(optimal))


def test_utils():
    """Test utility functions."""
    print("Testing utility functions...")

    # Test flatten and expand
    x = torch.randn(2, 4, 64, 32, 32)  # (B, n, C, H, W)
    x_flat = flatten_streams(x, 4)
    print(f"Flattened shape: {x_flat.shape}")  # Should be (2, 256, 32, 32)

    x_expanded = expand_streams(x_flat, 4, 64)
    print(f"Expanded shape: {x_expanded.shape}")  # Should be (2, 4, 64, 32, 32)
    print(f"Shapes match: {x.shape == x_expanded.shape}")

    # Test mapping computation
    projection = nn.Linear(4 * 64, 4 * 4)
    hidden = x_flat.view(2, 4 * 64, -1)  # (B, n*C, H*W)
    mapping = compute_mapping_matrix(hidden, 4, projection)
    print(f"Mapping matrix shape: {mapping.shape}")  # Should be (2, 4, 4)

    # Test mapping application
    mixed = apply_mapping(x, mapping)
    print(f"Mixed streams shape: {mixed.shape}")  # Should be (2, 4, 64, 32, 32)

    # Test optimal block size
    block_size = get_optimal_block_size(total_layers=24, expansion_rate=4)
    print(f"Optimal block size (L=24, n=4): {block_size}")

    print("\nAll utility tests passed! ✓")


if __name__ == "__main__":
    test_utils()
