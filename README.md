# KVFlow

Experiments testing whether attention can be performed directly in compressed
KV-cache space, extending the research direction of
[arXiv:2511.01815](https://arxiv.org/pdf/2511.01815).

## Tech stack

- **NumPy** — reference implementations and offline calibration
- **PyTorch** — GPU-accelerated prototypes and experiments
- **TensorFlow** — alternative backend parity checks

## Repository layout

```
kvflow/
├── AGENTS.md
├── README.md
├── pyproject.toml
├── src/
│   └── kvflow/
│       ├── calibration/   # KV-cache compression calibration routines
│       ├── codecs/        # Encode/decode for compressed KV representations
│       └── attention/     # Attention kernels over compressed KV-cache space
├── experiments/           # Research notebooks and scratch experiments
├── benchmarks/            # Latency/memory/accuracy benchmarks
├── tests/                 # Unit and integration tests
└── docs/                  # Notes, plots, and design docs
```

## Install

```bash
pip install -e .
```

Dev install:

```bash
pip install -e ".[dev]"
```

## Status

Early scaffolding. Nothing is implemented yet — this is a research playground,
not a library.
