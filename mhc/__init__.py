"""
Manifold-Constrained Hyper-Connections (mHC) Package

This package implements the mHC framework as described in the DeepSeek-AI paper.
"""

from .sinkhorn import SinkhornKnopp, DoublyStochasticProjection
from .block import MHCBlock, MHCBlockBottleneck
from .utils import (
    flatten_streams,
    expand_streams,
    compute_mapping_matrix,
    apply_mapping,
    get_optimal_block_size,
)

__all__ = [
    # Sinkhorn-Knopp
    "SinkhornKnopp",
    "DoublyStochasticProjection",
    # mHC Blocks
    "MHCBlock",
    "MHCBlockBottleneck",
    # Utils
    "flatten_streams",
    "expand_streams",
    "compute_mapping_matrix",
    "apply_mapping",
    "get_optimal_block_size",
]

__version__ = "0.1.0"
