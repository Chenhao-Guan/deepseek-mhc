# Manifold-Constrained Hyper-Connections (mHC) Implementation

A PyTorch implementation of **Manifold-Constrained Hyper-Connections (mHC)** based on the DeepSeek-AI paper.

## Overview

mHC extends residual connections by:
- Expanding the residual flow dimension from 1 to `n` streams
- Constraining the residual mapping matrix to be a **doubly stochastic matrix**
- Using the **Sinkhorn-Knopp algorithm** to enforce the manifold constraint
- Restoring identity-mapping stability while preserving information exchange

## Features

- ✅ **Doubly Stochastic Matrix Constraint** - Ensures norm preservation and compositional closure
- ✅ **Sinkhorn-Knopp Projection** - Efficient iterative normalization algorithm
- ✅ **Dynamic & Static Mappings** - Flexible parameterization schemes
- ✅ **ResNet Integration** - Drop-in replacement for standard residual blocks
- ✅ **Memory Efficient** - Supports selective activation recomputation
- ✅ **Fully Tested** - 7/7 test suites passing

## Installation

```bash
git clone https://github.com/Chenhao-Guan/deepseek-mhc.git
cd deepseek-mhc
pip install -r requirements.txt
```

## Quick Start

### Basic Usage

```python
from models import resnet18_mhc
import torch

# Create model
model = resnet18_mhc(
    num_streams=4,      # Number of parallel streams
    num_classes=10,     # Number of output classes
)

# Forward pass
x = torch.randn(2, 3, 224, 224)
output = model(x)  # Shape: (2, 10)
```

### Train on CIFAR-10

```bash
python train.py \
    --model resnet18_mhc \
    --dataset cifar10 \
    --num_streams 4 \
    --batch_size 128 \
    --epochs 200
```

### Evaluate Model

```bash
python eval.py --checkpoint checkpoints/resnet18_mhc_best.pth
```

## Available Models

- `resnet18_mhc` - ResNet-18 with mHC
- `resnet34_mhc` - ResNet-34 with mHC
- `resnet50_mhc` - ResNet-50 with mHC (bottleneck)
- `resnet101_mhc` - ResNet-101 with mHC (bottleneck)
- `resnet152_mhc` - ResNet-152 with mHC (bottleneck)

## Project Structure

```
deepseek-mhc/
├── mhc/                  # Core mHC implementation
│   ├── sinkhorn.py      # Sinkhorn-Knopp algorithm
│   ├── block.py         # mHC block module
│   └── utils.py         # Helper functions
├── models/              # Model architectures
│   └── resnet.py        # ResNet with mHC
├── examples/            # Usage examples
├── tests/               # Unit tests
├── train.py             # Training script
├── eval.py              # Evaluation script
└── README.md            # This file
```

## Configuration

### Model Parameters

```python
model = resnet18_mhc(
    num_streams=4,              # Number of streams (2, 4, 8)
    num_classes=1000,           # Number of classes
    sinkhorn_iter=20,           # Sinkhorn iterations (10-30)
    use_dynamic_mapping=True,   # Dynamic (True) or Static (False)
)
```

### Performance Tips

**For speed:**
```python
model = resnet18_mhc(
    num_streams=2,
    sinkhorn_iter=10,
    use_dynamic_mapping=False,  # Static mapping is faster
)
```

**For accuracy:**
```python
model = resnet50_mhc(
    num_streams=8,
    sinkhorn_iter=30,
    use_dynamic_mapping=True,   # Dynamic mapping performs better
)
```

## Performance

**⚠️ Important Note**: This is an implementation of the mHC framework based on the DeepSeek-AI paper.

**Actual Test Results (CIFAR-10)**:
| Model                     | Accuracy | Training Configuration |
| ------------------------- | -------- | --------------------- |
| **ResNet-18 (standard)**   | ~94%     | Typical result (reference) |
| **ResNet-18-mHC (tested)** | **78.02%** | 100 epochs, 4 streams |

**Analysis**:
- The current implementation underperforms compared to standard ResNet-18
- This suggests the implementation may need refinement or the paper's benefits are specific to certain configurations
- The paper reports improvements on MoE models, not necessarily on standard ResNet

**Speed & Parameters**:
| Model                     | Parameters | Speed (vs ResNet) |
| ------------------------- | ---------- | ----------------- |
| ResNet-18                 | 11.2M      | 1.0x              |
| ResNet-18-mHC (4 streams) | 11.2M      | 1.4x slower       |

**Optimization Options**:
- Reduce overhead: `sinkhorn_iter=10, use_dynamic_mapping=False`
- Adjust streams: Try `num_streams=2` for faster training

**To verify or improve performance**:
```bash
# Test current implementation
python train.py --model resnet18_mhc --dataset cifar10 --epochs 100 --num_streams 4

# Try different configurations
python train.py --model resnet18_mhc --dataset cifar10 --epochs 100 --num_streams 2
python train.py --model resnet18_mhc --dataset cifar10 --epochs 100 --num_streams 4 --use_dynamic_mapping False
```

## Testing

Run the test suite:

```bash
python tests/test_mhc.py
```

All tests passing:
- ✅ Sinkhorn-Knopp algorithm
- ✅ Stream operations
- ✅ Mapping application
- ✅ MHC blocks
- ✅ ResNet-mHC models
- ✅ Numerical stability
- ✅ Optimal block size

## Examples

See `examples/` directory for:
- Basic usage
- Training on CIFAR-10
- Model comparison
- Algorithm visualization

## Technical Details

### Doubly Stochastic Matrix

The mapping matrix P is constrained to the Birkhoff polytope:
```
B_n = {P ∈ ℝ^(n×n) : P ≥ 0, P1 = 1, P^T1 = 1}
```

### Key Properties

1. **Norm Preservation**: ‖P‖₂ ≤ 1 prevents gradient explosion
2. **Compositional Closure**: P₁P₂ ∈ B_n ensures deep stacking stability
3. **Permutation Extremes**: Vertices are permutation matrices

### Sinkhorn-Knopp Algorithm

Iterative normalization to project onto doubly stochastic matrices:

```python
for i in range(num_iter):
    P = P / row_sums(P)  # Normalize rows
    P = P / col_sums(P)  # Normalize columns
```

## Citation

If you use this code in your research, please cite:

```bibtex
@article{deepseek_mhc_2025,
  title={Manifold-Constrained Hyper-Connections},
  author={DeepSeek-AI Team},
  year={2025}
}
```

## License

MIT License

## Acknowledgments

- Based on the paper by DeepSeek-AI
- Inspired by the ResNet architecture
- Uses Sinkhorn-Knopp algorithm for manifold projection

## Contributing

Contributions welcome! Please feel free to submit a Pull Request.

## Contact

For issues and questions, please open an issue on GitHub.
