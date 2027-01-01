"""GPU kernels for attention on a compressed KV cache.

Every module here needs Triton and a CUDA device, so nothing is imported
eagerly: import the module you need, and fall back to
:mod:`kvflow.attention.latent_torch` where Triton is unavailable.
"""
