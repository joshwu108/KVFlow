# KVFlow

An open-source research project exploring transform-based KV cache compression and compression-aware attention for efficient large language model (LLM) inference.

## Overview

KV caches store intermediate key and value representations generated during LLM inference. As context lengths and batch sizes increase, these caches consume significant memory and memory bandwidth, limiting inference efficiency and scalability.

KVFlow builds upon the methodology proposed in [KV Cache Transform Coding for Compact Storage in LLM Inference](https://arxiv.org/abs/2511.01815) (ICLR 2026), which combines:

- Principal Component Analysis (PCA) for dimensionality reduction.
- Adaptive quantization for variable-precision encoding of principal components.
- Entropy coding for further reducing storage and transmission requirements.

While KVTC primarily targets KV cache storage and transmission, KVFlow investigates how transform-based compressed representations can be efficiently utilized during active inference.

The research objective is to explore whether compressed-domain attention and optimized GPU kernels can reduce memory consumption, memory bandwidth requirements, and decoding latency without substantially degrading model accuracy.

## Development Setup

### Requirements

- Python 3.11+
- PyTorch
- Hugging Face Transformers
- Git
- Apple Silicon, CPU, or NVIDIA CUDA-compatible GPU

NVIDIA GPU access is recommended for future kernel optimization and performance benchmarking but is not required for initial development.

### Environment Setup

From the project root, create a Python virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Upgrade pip:

```bash
python -m pip install --upgrade pip
```

Install the initial dependencies:

```bash
pip install torch transformers datasets accelerate safetensors pytest
```

### Verify Installation

```bash
python -c "import torch; print(torch.__version__)"
```

Check available hardware acceleration:

```bash
python -c "import torch; print('CUDA:', torch.cuda.is_available()); print('MPS:', torch.backends.mps.is_available())"
```

## Initial Model

Initial experimentation uses [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B), a lightweight pretrained language model suitable for local development and KV cache experimentation.

## Project Status

Early-stage research and development.

## References

- Staniszewski, K., & Łańcucki, A. (2026).
  [KV Cache Transform Coding for Compact Storage in LLM Inference](https://arxiv.org/abs/2511.01815). ICLR 2026.
