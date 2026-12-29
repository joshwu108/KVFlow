"""KVFlow — attention in compressed KV-cache space.

Research prototype extending arXiv:2511.01815. NumPy + PyTorch + TensorFlow.
"""

__version__ = "0.1.0"

from kvflow import calibration, codecs, attention  # noqa: F401

__all__ = ["calibration", "codecs", "attention"]
