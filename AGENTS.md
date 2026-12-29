# KVFlow — agent working guide

## Purpose

Test whether attention can be performed directly in compressed KV-cache space,
extending arXiv:2511.01815. Tech stack: NumPy + PyTorch + TensorFlow.

## Repository layout

- `src/kvflow/calibration/` — KV-cache compression calibration routines
- `src/kvflow/codecs/` — Encode/decode for compressed KV representations
- `src/kvflow/attention/` — Attention kernels over compressed KV-cache space
- `experiments/` — Research notebooks and scratch experiments (not committed)
- `benchmarks/` — Latency / memory / accuracy benchmarks
- `tests/` — Unit and integration tests
- `docs/` — Notes, plots, design docs

## Conventions

- Python >= 3.10. `src/` layout; package importable as `kvflow`.
- Keep framework-specific code isolated: NumPy = reference, PyTorch = GPU
  prototype, TensorFlow = parity backend.
- Every experiment must include a NumPy reference implementation for
  correctness cross-checks.
- Run `pytest` before opening a PR. Target >= 80% coverage on `src/kvflow`.

## Commands

```bash
pip install -e ".[dev]"
pytest
ruff check src tests
black --check src tests
```

## When in doubt

Ask before adding new dependencies (especially heavy ML frameworks) or changing
the package layout.
