"""
Visualization Example: Sinkhorn-Knopp Algorithm

This example visualizes the Sinkhorn-Knopp algorithm convergence and
doubly stochastic matrix properties.
"""

import torch
import matplotlib.pyplot as plt
import numpy as np
from mhc import SinkhornKnopp


def visualize_sinkhorn_convergence():
    """Visualize Sinkhorn-Knopp convergence process."""
    print("=" * 70)
    print("Visualizing Sinkhorn-Knopp Algorithm Convergence")
    print("=" * 70)

    # Create a random matrix
    torch.manual_seed(42)
    n = 5
    x = torch.randn(n, n)

    print(f"\n1. Original Matrix (n={n}):")
    print(x.numpy())

    # Run Sinkhorn-Knopp with tracking
    sinkhorn = SinkhornKnopp(num_iter=50, temperature=1.0)

    # Track convergence
    iterations = []
    row_norms = []
    col_norms = []
    matrices = []

    x_exp = torch.exp(x)
    current = x_exp.clone()

    for i in range(50):
        # Row normalize
        row_sum = current.sum(dim=-1, keepdim=True)
        current = current / (row_sum + 1e-8)

        # Column normalize
        col_sum = current.sum(dim=-2, keepdim=True)
        current = current / (col_sum + 1e-8)

        # Track metrics
        iterations.append(i + 1)
        row_norms.append(torch.max(torch.abs(current.sum(dim=-1) - 1.0)).item())
        col_norms.append(torch.max(torch.abs(current.sum(dim=-2) - 1.0)).item())

        if i in [0, 1, 2, 4, 9, 19, 49]:
            matrices.append(current.clone())

    print(f"\n2. After 50 iterations (Doubly Stochastic):")
    print(matrices[-1].numpy())

    # Verify properties
    print(f"\n3. Properties:")
    row_sums = matrices[-1].sum(dim=-1)
    col_sums = matrices[-1].sum(dim=-2)

    print(f"   Row sums: {row_sums.numpy()}")
    print(f"   Column sums: {col_sums.numpy()}")
    print(f"   All non-negative: {torch.all(matrices[-1] >= 0).item()}")

    # Create visualization
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    fig.suptitle("Sinkhorn-Knopp Algorithm Convergence", fontsize=16)

    # Plot matrix evolution
    iter_labels = ["Initial", "Iter 1", "Iter 2", "Iter 5", "Iter 10", "Iter 20", "Iter 50"]

    for idx, (matrix, label) in enumerate(zip(matrices, iter_labels)):
        ax = axes[0, idx]
        im = ax.imshow(matrix.numpy(), cmap="viridis", aspect="auto", vmin=0, vmax=0.5)
        ax.set_title(label)
        ax.set_xticks([])
        ax.set_yticks([])
        plt.colorbar(im, ax=ax)

    # Hide last subplot in first row
    axes[0, 7].axis("off")

    # Plot convergence metrics
    ax = axes[1, 0]
    ax.plot(iterations, row_norms, label="Row norm deviation", linewidth=2)
    ax.plot(iterations, col_norms, label="Column norm deviation", linewidth=2)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Max deviation from 1.0")
    ax.set_title("Convergence")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_yscale("log")

    # Plot row sums evolution
    ax = axes[1, 1]
    for i in range(min(n, 5)):
        row_sum_evolution = []
        for matrix in matrices:
            row_sum_evolution.append(matrix.sum(dim=-1)[i].item())
        ax.plot(range(len(matrices)), row_sum_evolution, label=f"Row {i}", marker="o")
    ax.set_xticks(range(len(matrices)))
    ax.set_xticklabels(iter_labels, rotation=45, ha="right")
    ax.set_ylabel("Row sum")
    ax.set_title("Row Sum Evolution")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.axhline(y=1.0, color="r", linestyle="--", alpha=0.5)

    # Plot column sums evolution
    ax = axes[1, 2]
    for i in range(min(n, 5)):
        col_sum_evolution = []
        for matrix in matrices:
            col_sum_evolution.append(matrix.sum(dim=-2)[i].item())
        ax.plot(range(len(matrices)), col_sum_evolution, label=f"Column {i}", marker="s")
    ax.set_xticks(range(len(matrices)))
    ax.set_xticklabels(iter_labels, rotation=45, ha="right")
    ax.set_ylabel("Column sum")
    ax.set_title("Column Sum Evolution")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.axhline(y=1.0, color="r", linestyle="--", alpha=0.5)

    # Plot spectral norm
    ax = axes[1, 3]
    from torch.linalg import matrix_norm

    spectral_norms = [matrix_norm(matrix, ord=2).item() for matrix in matrices]
    ax.plot(range(len(matrices)), spectral_norms, marker="d", linewidth=2, color="green")
    ax.set_xticks(range(len(matrices)))
    ax.set_xticklabels(iter_labels, rotation=45, ha="right")
    ax.set_ylabel("Spectral norm")
    ax.set_title("Spectral Norm Evolution")
    ax.grid(True, alpha=0.3)
    ax.axhline(y=1.0, color="r", linestyle="--", alpha=0.5, label="Target (≤1)")
    ax.legend()

    # Remaining subplots
    for i in range(4, 7):
        axes[1, i].axis("off")

    plt.tight_layout()
    plt.savefig("sinkhorn_convergence.png", dpi=300, bbox_inches="tight")
    print(f"\n4. Visualization saved to: sinkhorn_convergence.png")

    # Additional analysis: Compositional closure
    print(f"\n5. Testing Compositional Closure:")
    print("   (Product of doubly stochastic matrices is doubly stochastic)")

    # Generate two random doubly stochastic matrices
    P1 = sinkhorn(torch.randn(n, n))
    P2 = sinkhorn(torch.randn(n, n))

    # Compute product
    P_product = torch.mm(P1, P2)

    # Check properties
    product_row_sums = P_product.sum(dim=-1)
    product_col_sums = P_product.sum(dim=-2)

    print(f"   Product row sums: {product_row_sums.numpy()}")
    print(f"   Product column sums: {product_col_sums.numpy()}")
    print(f"   All non-negative: {torch.all(P_product >= 0).item()}")
    print(f"   Spectral norm ≤ 1: {matrix_norm(P_product, ord=2).item() <= 1.01}")

    print("\n" + "=" * 70)
    print("Visualization complete!")
    print("=" * 70)


def visualize_different_stream_counts():
    """Compare different numbers of streams."""
    print("\n" + "=" * 70)
    print("Comparing Different Stream Counts")
    print("=" * 70)

    stream_counts = [2, 4, 8]
    sinkhorn = SinkhornKnopp(num_iter=20)

    fig, axes = plt.subplots(1, len(stream_counts), figsize=(15, 5))
    fig.suptitle("Doubly Stochastic Matrices with Different Stream Counts", fontsize=16)

    for idx, n in enumerate(stream_counts):
        # Generate random matrix and project
        x = torch.randn(n, n)
        x_ds = sinkhorn(x)

        # Plot heatmap
        im = axes[idx].imshow(x_ds.numpy(), cmap="viridis", aspect="auto")
        axes[idx].set_title(f"{n} Streams")
        axes[idx].set_xticks(range(n))
        axes[idx].set_yticks(range(n))
        plt.colorbar(im, ax=axes[idx])

        # Print stats
        print(f"\n{n} streams:")
        print(f"   Spectral norm: {torch.linalg.matrix_norm(x_ds, ord=2).item():.4f}")
        print(f"   Min value: {x_ds.min().item():.4f}")
        print(f"   Max value: {x_ds.max().item():.4f}")

    plt.tight_layout()
    plt.savefig("sinkhorn_stream_comparison.png", dpi=300, bbox_inches="tight")
    print(f"\nVisualization saved to: sinkhorn_stream_comparison.png")

    print("\n" + "=" * 70)


if __name__ == "__main__":
    visualize_sinkhorn_convergence()
    visualize_different_stream_counts()

    print("\nAll visualizations complete! ✓")
    print("\nTo view the plots:")
    print("  - sinkhorn_convergence.png")
    print("  - sinkhorn_stream_comparison.png")
