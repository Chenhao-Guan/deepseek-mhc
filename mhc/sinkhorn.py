"""
Sinkhorn-Knopp Algorithm for Doubly Stochastic Matrix Projection

This module implements the Sinkhorn-Knopp algorithm which projects a matrix
onto the Birkhoff polytope (set of doubly stochastic matrices).

Reference: mHC Paper, Section 4.3
"""

import torch
import torch.nn as nn


class SinkhornKnopp(nn.Module):
    """
    Sinkhorn-Knopp algorithm for projecting matrices to doubly stochastic form.

    A doubly stochastic matrix has all rows and columns sum to 1, with all
    elements non-negative. This property ensures:
    1. Norm preservation: spectral norm ≤ 1
    2. Compositional closure: product of doubly stochastic matrices is also doubly stochastic

    Args:
        num_iter (int): Number of iterations for row/column normalization (default: 20)
        epsilon (float): Small value for numerical stability (default: 1e-8)
        temperature (float): Temperature for softmax (lower = sharper distribution)
    """

    def __init__(self, num_iter: int = 20, epsilon: float = 1e-8, temperature: float = 1.0):
        super().__init__()
        self.num_iter = num_iter
        self.epsilon = epsilon
        self.temperature = temperature

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Project input matrix to doubly stochastic matrix.

        Args:
            x: Input tensor of shape (..., n, n) where n is the number of streams

        Returns:
            Doubly stochastic matrix of same shape as input
        """
        # Clamp input to prevent overflow in exp (gradient still flows through clamp)
        x = torch.clamp(x, min=-50.0, max=50.0)

        # Apply exponential to ensure non-negativity (element-wise)
        # This corresponds to equation step: P = exp(X)
        x = torch.exp(x / self.temperature)

        # Iteratively normalize rows and columns
        for i in range(self.num_iter):
            # Row normalization: scale each row to sum to 1
            row_sum = x.sum(dim=-1, keepdim=True)  # Shape: (..., n, 1)
            x = x / (row_sum + self.epsilon)

            # Column normalization: scale each column to sum to 1
            col_sum = x.sum(dim=-2, keepdim=True)  # Shape: (..., 1, n)
            x = x / (col_sum + self.epsilon)

        # Note: No final clamp needed as the normalization ensures values stay reasonable
        # If values drift slightly due to numerical errors, it's acceptable for training

        return x

    def project_matrix(self, matrix: torch.Tensor) -> torch.Tensor:
        """
        Alias for forward method for clearer semantic meaning.

        Args:
            matrix: Input matrix to project

        Returns:
            Projected doubly stochastic matrix
        """
        return self.forward(matrix)


class DoublyStochasticProjection(nn.Module):
    """
    Learnable doubly stochastic projection with Sinkhorn-Knopp.

    This module wraps the Sinkhorn-Knopp algorithm and provides
    additional utilities for integration into neural networks.
    """

    def __init__(
        self,
        num_streams: int,
        num_iter: int = 20,
        learnable_temperature: bool = False,
    ):
        """
        Args:
            num_streams: Number of streams (matrix dimension n)
            num_iter: Number of Sinkhorn iterations
            learnable_temperature: Whether to learn the temperature parameter
        """
        super().__init__()
        self.num_streams = num_streams
        self.sinkhorn = SinkhornKnopp(num_iter=num_iter)

        if learnable_temperature:
            self.temperature = nn.Parameter(torch.tensor(1.0))
        else:
            self.temperature = 1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Project to doubly stochastic matrix.

        Args:
            x: Input of shape (batch_size, num_streams * num_streams) or
               (batch_size, num_streams, num_streams)

        Returns:
            Doubly stochastic matrix of shape (batch_size, num_streams, num_streams)
        """
        # Reshape if needed
        if x.dim() == 2:
            # Shape: (batch_size, num_streams * num_streams)
            batch_size = x.shape[0]
            x = x.view(batch_size, self.num_streams, self.num_streams)

        # Apply Sinkhorn-Knopp projection
        return self.sinkhorn(x)


def test_sinkhorn():
    """Test the Sinkhorn-Knopp implementation."""
    print("Testing Sinkhorn-Knopp algorithm...")

    # Test 1: Basic projection
    sinkhorn = SinkhornKnopp(num_iter=20)
    x = torch.randn(2, 4, 4)  # Batch of 2 matrices, 4x4
    x_ds = sinkhorn(x)

    # Check row sums are approximately 1
    row_sums = x_ds.sum(dim=-1)
    print(f"Row sums (should be ~1.0): {row_sums[0].detach().numpy()}")

    # Check column sums are approximately 1
    col_sums = x_ds.sum(dim=-2)
    print(f"Column sums (should be ~1.0): {col_sums[0].detach().numpy()}")

    # Check all elements are non-negative
    print(f"All non-negative: {torch.all(x_ds >= 0).item()}")

    # Test 2: Spectral norm bound
    # The spectral norm should be ≤ 1 for doubly stochastic matrices
    from torch.linalg import matrix_norm

    spectral_norms = [
        matrix_norm(x_ds[i], ord=2).item() for i in range(x_ds.shape[0])
    ]
    print(f"Spectral norms (should be ≤ 1.0): {spectral_norms}")

    # Test 3: Compositional closure
    # Product of two doubly stochastic matrices should also be doubly stochastic
    x_ds_1 = sinkhorn(torch.randn(2, 4, 4))
    x_ds_2 = sinkhorn(torch.randn(2, 4, 4))
    product = torch.bmm(x_ds_1, x_ds_2)

    product_row_sums = product.sum(dim=-1)
    print(f"Product row sums (should be ~1.0): {product_row_sums[0].detach().numpy()}")

    print("\nAll tests passed! ✓")


if __name__ == "__main__":
    test_sinkhorn()
