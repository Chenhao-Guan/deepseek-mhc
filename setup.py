from setuptools import setup, find_packages

setup(
    name="mhc-pytorch",
    version="0.1.0",
    description="Manifold-Constrained Hyper-Connections Implementation",
    author="Based on DeepSeek-AI Research",
    packages=find_packages(),
    install_requires=[
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "numpy>=1.24.0",
        "tqdm>=4.65.0",
    ],
    python_requires=">=3.8",
)
