"""
Manifold-Constrained Hyper-Connections (mHC) Block Implementation

This module implements the core mHC block that replaces standard residual connections.

Reference: mHC Paper, Sections 3-4
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from .sinkhorn import DoublyStochasticProjection
from .utils import flatten_streams, expand_streams, compute_mapping_matrix, apply_mapping


class MHCBlock(nn.Module):
    """
    Manifold-Constrained Hyper-Connections Block.

    This block implements the mHC mechanism which:
    1. Applies standard convolution transformations
    2. Expands features into n parallel streams
    3. Computes a doubly stochastic mapping matrix via Sinkhorn-Knopp
    4. Mixes streams using the constrained mapping
    5. Recombines streams via residual connection

    Args:
        in_channels: Number of input channels
        out_channels: Number of output channels
        num_streams: Number of parallel streams n (expansion rate)
        stride: Stride for the first convolution
        downsample: Optional downsampling module for residual connection
        groups: Number of groups for grouped convolution
        base_width: Base width for bottleneck channels
        norm_layer: Normalization layer to use
        sinkhorn_iter: Number of Sinkhorn-Knopp iterations
        use_dynamic_mapping: Whether to use dynamic mapping (default: True)
                            False uses static learnable mapping
    """

    expansion = 1  # For compatibility with ResNet

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_streams: int = 4,
        stride: int = 1,
        downsample: nn.Module = None,
        groups: int = 1,
        base_width: int = 64,
        norm_layer: nn.Module = None,
        sinkhorn_iter: int = 20,
        use_dynamic_mapping: bool = True,
    ):
        super().__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d

        self.num_streams = num_streams
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.use_dynamic_mapping = use_dynamic_mapping

        # Calculate channels per stream (for output)
        self.channels_per_stream = out_channels // num_streams
        assert (
            out_channels % num_streams == 0
        ), "out_channels must be divisible by num_streams"

        # Standard conv layers (like basic ResNet block)
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = norm_layer(out_channels)
        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn2 = norm_layer(out_channels)

        # Downsample for residual connection if needed
        self.downsample = downsample

        # Sinkhorn-Knopp projection for manifold constraint
        self.sinkhorn = DoublyStochasticProjection(
            num_streams=num_streams,
            num_iter=sinkhorn_iter,
            learnable_temperature=False,
        )

        if use_dynamic_mapping:
            # Dynamic mapping: compute from input features
            projection_dim = in_channels
            self.mapping_projection = nn.Linear(projection_dim, num_streams * num_streams)
            self.mapping_bias = nn.Parameter(torch.zeros(num_streams * num_streams))
        else:
            # Static mapping: learnable matrix directly
            self.static_matrix = nn.Parameter(torch.randn(num_streams, num_streams))

    def _split_streams(self, x: torch.Tensor) -> torch.Tensor:
        """
        Split input tensor into n streams.

        Args:
            x: Input tensor of shape (B, C, H, W)

        Returns:
            Streams of shape (B, n, C/n, H, W)
        """
        batch_size, channels, height, width = x.shape

        # Expand to multiple streams by splitting channels
        streams = x.view(
            batch_size, self.num_streams, channels // self.num_streams, height, width
        )
        return streams

    def _merge_streams(self, streams: torch.Tensor) -> torch.Tensor:
        """
        Merge n streams back to single tensor.

        Args:
            streams: Multi-stream tensor of shape (B, n, C/n, H, W)

        Returns:
            Merged tensor of shape (B, C, H, W)
        """
        batch_size, num_streams, channels_per_stream, height, width = streams.shape

        # Merge streams by concatenating
        merged = streams.view(batch_size, num_streams * channels_per_stream, height, width)
        return merged

    def _compute_mapping_matrix(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute the doubly stochastic mapping matrix.

        Args:
            x: Input tensor of shape (B, C, H, W)

        Returns:
            Mapping matrix of shape (B, n, n)
        """
        batch_size = x.shape[0]

        if self.use_dynamic_mapping:
            # Compute mapping matrix via projection
            # For efficiency, we use a pooled version
            x_pooled = F.adaptive_avg_pool2d(x, (1, 1)).view(batch_size, -1)

            # Project and reshape
            mapping_flat = self.mapping_projection(x_pooled) + self.mapping_bias
            mapping_matrix = mapping_flat.view(batch_size, self.num_streams, self.num_streams)
        else:
            # Static mapping: use learnable matrix
            mapping_matrix = self.static_matrix.unsqueeze(0).expand(batch_size, -1, -1)

        # Project to doubly stochastic manifold using Sinkhorn-Knopp
        mapping_matrix = self.sinkhorn(mapping_matrix)

        return mapping_matrix

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of mHC block.

        Args:
            x: Input tensor of shape (B, C, H, W)

        Returns:
            Output tensor of shape (B, out_channels, H', W')
        """
        identity = x

        # Apply standard convolution transformations
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        # Split into streams for mHC mixing
        streams = self._split_streams(out)  # (B, n, C/n, H', W')

        # Compute doubly stochastic mapping matrix from input
        mapping_matrix = self._compute_mapping_matrix(x)

        # Apply mapping to mix streams
        streams = apply_mapping(streams, mapping_matrix)

        # Merge streams back
        out = self._merge_streams(streams)  # (B, C', H', W')

        # Residual connection
        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class MHCBlockBottleneck(nn.Module):
    """
    Bottleneck version of mHC block for deeper networks.

    This uses the classic ResNet bottleneck pattern with 1x1 -> 3x3 -> 1x1 convolutions.
    """

    expansion = 4

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_streams: int = 4,
        stride: int = 1,
        downsample: nn.Module = None,
        groups: int = 1,
        base_width: int = 64,
        norm_layer: nn.Module = None,
        sinkhorn_iter: int = 20,
        use_dynamic_mapping: bool = True,
    ):
        super().__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d

        self.num_streams = num_streams
        self.in_channels = in_channels
        self.use_dynamic_mapping = use_dynamic_mapping

        width = int(out_channels * (base_width / 64.0)) * groups

        # Bottleneck structure
        self.conv1 = nn.Conv2d(in_channels, width, kernel_size=1, bias=False)
        self.bn1 = norm_layer(width)
        self.conv2 = nn.Conv2d(
            width,
            width,
            kernel_size=3,
            stride=stride,
            padding=1,
            groups=groups,
            bias=False,
        )
        self.bn2 = norm_layer(width)
        self.conv3 = nn.Conv2d(
            width, out_channels * self.expansion, kernel_size=1, bias=False
        )
        self.bn3 = norm_layer(out_channels * self.expansion)
        self.relu = nn.ReLU(inplace=True)

        self.downsample = downsample
        self.stride = stride

        # Sinkhorn projection
        self.sinkhorn = DoublyStochasticProjection(
            num_streams=num_streams,
            num_iter=sinkhorn_iter,
            learnable_temperature=False,
        )

        if use_dynamic_mapping:
            self.mapping_projection = nn.Linear(
                in_channels, num_streams * num_streams
            )
            self.mapping_bias = nn.Parameter(torch.zeros(num_streams * num_streams))
        else:
            self.static_matrix = nn.Parameter(torch.randn(num_streams, num_streams))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        identity = x

        # Standard bottleneck forward
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        # Split into streams for mHC mixing
        batch_size, channels, height, width = out.shape
        streams = out.view(
            batch_size, self.num_streams, channels // self.num_streams, height, width
        )

        # Compute mapping and apply
        if self.use_dynamic_mapping:
            x_pooled = F.adaptive_avg_pool2d(x, (1, 1)).view(batch_size, -1)
            mapping_flat = self.mapping_projection(x_pooled) + self.mapping_bias
            mapping_matrix = mapping_flat.view(batch_size, self.num_streams, self.num_streams)
        else:
            mapping_matrix = self.static_matrix.unsqueeze(0).expand(batch_size, -1, -1)

        mapping_matrix = self.sinkhorn(mapping_matrix)

        # Apply mapping
        from .utils import apply_mapping

        streams = apply_mapping(streams, mapping_matrix)

        # Merge streams
        out = streams.view(batch_size, channels, height, width)

        # Residual
        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


def test_mhc_block():
    """Test MHC block implementation."""
    print("Testing MHC Block...")

    # Test basic block
    block = MHCBlock(in_channels=64, out_channels=256, num_streams=4)
    x = torch.randn(2, 64, 56, 56)
    out = block(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    assert out.shape == (2, 256, 56, 56), "Output shape mismatch"

    # Test with stride
    block_stride = MHCBlock(in_channels=64, out_channels=256, num_streams=4, stride=2)
    out_stride = block_stride(x)
    print(f"Output shape with stride=2: {out_stride.shape}")
    assert out_stride.shape == (2, 256, 28, 28), "Stride output shape mismatch"

    # Test bottleneck
    bottleneck = MHCBlockBottleneck(in_channels=256, out_channels=64, num_streams=4)
    x_bn = torch.randn(2, 256, 56, 56)
    out_bn = bottleneck(x_bn)
    print(f"Bottleneck input shape: {x_bn.shape}")
    print(f"Bottleneck output shape: {out_bn.shape}")
    assert out_bn.shape == (2, 256, 56, 56), "Bottleneck output shape mismatch"

    # Count parameters
    total_params = sum(p.numel() for p in block.parameters())
    print(f"Total parameters in MHC block: {total_params:,}")

    print("\nAll MHC block tests passed! ✓")


if __name__ == "__main__":
    test_mhc_block()
