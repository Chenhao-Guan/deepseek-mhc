"""
ResNet with Manifold-Constrained Hyper-Connections

This module implements ResNet architectures enhanced with mHC blocks.
"""

import torch
import torch.nn as nn
from typing import Type, Any, Callable, Union, List, Optional
from mhc import MHCBlock, MHCBlockBottleneck


class ResNetMHC(nn.Module):
    """
    ResNet architecture with Manifold-Constrained Hyper-Connections.

    This replaces standard residual blocks with mHC blocks while maintaining
    the overall ResNet structure.

    Args:
        block: Type of block to use (MHCBlock or MHCBlockBottleneck)
        layers: List of number of blocks in each layer
        num_classes: Number of output classes
        num_streams: Number of parallel streams in mHC (expansion rate)
        in_channels: Number of input image channels
        groups: Number of groups for grouped convolution
        width_per_group: Width per group
        sinkhorn_iter: Number of Sinkhorn-Knopp iterations
        use_dynamic_mapping: Whether to use dynamic mapping
    """

    def __init__(
        self,
        block: Union[MHCBlock, MHCBlockBottleneck],
        layers: List[int],
        num_classes: int = 1000,
        num_streams: int = 4,
        in_channels: int = 3,
        groups: int = 1,
        width_per_group: int = 64,
        sinkhorn_iter: int = 20,
        use_dynamic_mapping: bool = True,
    ):
        super().__init__()
        self._norm_layer = nn.BatchNorm2d
        self.in_channels = in_channels
        self.num_streams = num_streams
        self.use_dynamic_mapping = use_dynamic_mapping

        # Initial convolution
        self.conv1 = nn.Conv2d(
            in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
        self.bn1 = self._norm_layer(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # Update in_channels to match output of initial stem
        self.in_channels = 64

        # Build layers
        self.layer1 = self._make_layer(
            block,
            64,
            layers[0],
            num_streams=num_streams,
            sinkhorn_iter=sinkhorn_iter,
            use_dynamic_mapping=use_dynamic_mapping,
        )
        self.layer2 = self._make_layer(
            block,
            128,
            layers[1],
            stride=2,
            num_streams=num_streams,
            sinkhorn_iter=sinkhorn_iter,
            use_dynamic_mapping=use_dynamic_mapping,
        )
        self.layer3 = self._make_layer(
            block,
            256,
            layers[2],
            stride=2,
            num_streams=num_streams,
            sinkhorn_iter=sinkhorn_iter,
            use_dynamic_mapping=use_dynamic_mapping,
        )
        self.layer4 = self._make_layer(
            block,
            512,
            layers[3],
            stride=2,
            num_streams=num_streams,
            sinkhorn_iter=sinkhorn_iter,
            use_dynamic_mapping=use_dynamic_mapping,
        )

        # Classification head
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        # Initialize weights
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(
        self,
        block: Union[MHCBlock, MHCBlockBottleneck],
        out_channels: int,
        blocks: int,
        stride: int = 1,
        num_streams: int = 4,
        sinkhorn_iter: int = 20,
        use_dynamic_mapping: bool = True,
    ) -> nn.Sequential:
        """
        Create a ResNet layer with mHC blocks.

        Args:
            block: Block type
            out_channels: Output channels
            blocks: Number of blocks
            stride: Stride for first block
            num_streams: Number of streams
            sinkhorn_iter: Sinkhorn iterations
            use_dynamic_mapping: Dynamic or static mapping

        Returns:
            Sequential layer of blocks
        """
        norm_layer = self._norm_layer
        downsample = None

        # Determine if we need downsampling
        if stride != 1 or self.in_channels != out_channels * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(
                    self.in_channels,
                    out_channels * block.expansion,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                norm_layer(out_channels * block.expansion),
            )

        layers = []
        layers.append(
            block(
                self.in_channels,
                out_channels,
                num_streams=num_streams,
                stride=stride,
                downsample=downsample,
                groups=1,
                base_width=64,
                norm_layer=norm_layer,
                sinkhorn_iter=sinkhorn_iter,
                use_dynamic_mapping=use_dynamic_mapping,
            )
        )
        self.in_channels = out_channels * block.expansion

        for _ in range(1, blocks):
            layers.append(
                block(
                    self.in_channels,
                    out_channels,
                    num_streams=num_streams,
                    sinkhorn_iter=sinkhorn_iter,
                    use_dynamic_mapping=use_dynamic_mapping,
                )
            )

        return nn.Sequential(*layers)

    def _forward_impl(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass implementation."""
        # Initial stem
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        # mHC layers
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        # Classification
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)

        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        return self._forward_impl(x)


def resnet18_mhc(
    num_streams: int = 4,
    num_classes: int = 1000,
    sinkhorn_iter: int = 20,
    use_dynamic_mapping: bool = True,
    **kwargs
) -> ResNetMHC:
    """
    ResNet-18 with mHC blocks.

    Args:
        num_streams: Number of parallel streams
        num_classes: Number of output classes
        sinkhorn_iter: Sinkhorn-Knopp iterations
        use_dynamic_mapping: Use dynamic or static mapping

    Returns:
        ResNet-18 with mHC model
    """
    model = ResNetMHC(
        MHCBlock,
        [2, 2, 2, 2],
        num_classes=num_classes,
        num_streams=num_streams,
        sinkhorn_iter=sinkhorn_iter,
        use_dynamic_mapping=use_dynamic_mapping,
        **kwargs
    )
    return model


def resnet34_mhc(
    num_streams: int = 4,
    num_classes: int = 1000,
    sinkhorn_iter: int = 20,
    use_dynamic_mapping: bool = True,
    **kwargs
) -> ResNetMHC:
    """ResNet-34 with mHC blocks."""
    model = ResNetMHC(
        MHCBlock,
        [3, 4, 6, 3],
        num_classes=num_classes,
        num_streams=num_streams,
        sinkhorn_iter=sinkhorn_iter,
        use_dynamic_mapping=use_dynamic_mapping,
        **kwargs
    )
    return model


def resnet50_mhc(
    num_streams: int = 4,
    num_classes: int = 1000,
    sinkhorn_iter: int = 20,
    use_dynamic_mapping: bool = True,
    **kwargs
) -> ResNetMHC:
    """
    ResNet-50 with mHC bottleneck blocks.

    Args:
        num_streams: Number of parallel streams
        num_classes: Number of output classes
        sinkhorn_iter: Sinkhorn-Knopp iterations
        use_dynamic_mapping: Use dynamic or static mapping

    Returns:
        ResNet-50 with mHC model
    """
    model = ResNetMHC(
        MHCBlockBottleneck,
        [3, 4, 6, 3],
        num_classes=num_classes,
        num_streams=num_streams,
        sinkhorn_iter=sinkhorn_iter,
        use_dynamic_mapping=use_dynamic_mapping,
        **kwargs
    )
    return model


def resnet101_mhc(
    num_streams: int = 4,
    num_classes: int = 1000,
    sinkhorn_iter: int = 20,
    use_dynamic_mapping: bool = True,
    **kwargs
) -> ResNetMHC:
    """ResNet-101 with mHC bottleneck blocks."""
    model = ResNetMHC(
        MHCBlockBottleneck,
        [3, 4, 23, 3],
        num_classes=num_classes,
        num_streams=num_streams,
        sinkhorn_iter=sinkhorn_iter,
        use_dynamic_mapping=use_dynamic_mapping,
        **kwargs
    )
    return model


def resnet152_mhc(
    num_streams: int = 4,
    num_classes: int = 1000,
    sinkhorn_iter: int = 20,
    use_dynamic_mapping: bool = True,
    **kwargs
) -> ResNetMHC:
    """ResNet-152 with mHC bottleneck blocks."""
    model = ResNetMHC(
        MHCBlockBottleneck,
        [3, 8, 36, 3],
        num_classes=num_classes,
        num_streams=num_streams,
        sinkhorn_iter=sinkhorn_iter,
        use_dynamic_mapping=use_dynamic_mapping,
        **kwargs
    )
    return model


def test_resnet_mhc():
    """Test ResNet-mHC models."""
    print("Testing ResNet-mHC models...")

    # Test ResNet-18
    print("\n1. Testing ResNet-18-mHC...")
    model = resnet18_mhc(num_streams=4, num_classes=10, in_channels=3)
    x = torch.randn(2, 3, 224, 224)
    out = model(x)
    print(f"   Input: {x.shape}")
    print(f"   Output: {out.shape}")
    assert out.shape == (2, 10), "ResNet-18 output shape mismatch"
    print("   ✓ ResNet-18 passed")

    # Test ResNet-50
    print("\n2. Testing ResNet-50-mHC...")
    model50 = resnet50_mhc(num_streams=4, num_classes=1000)
    x50 = torch.randn(2, 3, 224, 224)
    out50 = model50(x50)
    print(f"   Input: {x50.shape}")
    print(f"   Output: {out50.shape}")
    assert out50.shape == (2, 1000), "ResNet-50 output shape mismatch"
    print("   ✓ ResNet-50 passed")

    # Count parameters
    total_params = sum(p.numel() for p in model50.parameters())
    trainable_params = sum(p.numel() for p in model50.parameters() if p.requires_grad)
    print(f"\n   Total parameters: {total_params:,}")
    print(f"   Trainable parameters: {trainable_params:,}")

    # Test forward pass with different stream counts
    print("\n3. Testing different stream counts...")
    for num_streams in [2, 4, 8]:
        model_test = resnet18_mhc(num_streams=num_streams, num_classes=10)
        out_test = model_test(x)
        print(f"   num_streams={num_streams}: output shape {out_test.shape} ✓")

    print("\n✓ All ResNet-mHC tests passed!")


if __name__ == "__main__":
    import torch
    test_resnet_mhc()
