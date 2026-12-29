# Adaptive LLM Inference Engine

A single-worker streaming inference engine and research benchmark for adaptive greedy speculative decoding.

## Current implementation

- Seeded tiny Qwen2 fixture and PyTorch reference path with contiguous KV.
- Fixed-size paged KV pools, prefix reuse, chunked prefill scheduling, and greedy speculative verification.
- FastAPI streaming endpoint with bounded admission, cancellation, and request accounting.
- Seeded replay, development policy fitting, held-out evaluation, profiler and GPU preflight tools.

The tiny CPU fixture is for correctness and integration. GPU performance results require Linux, CUDA, and the pinned real model pair.

## Setup

Windows CPU development:

```powershell
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe -m adaptive_engine.server
```

Run a short replay in another terminal:

```powershell
.venv\Scripts\python.exe -m bench.replay --count 24 --rate 15 --out runs/demo
```

On Linux with a CUDA-enabled PyTorch and Triton environment, run preflight and serve the real target with `--real --device cuda`. See `bench/experiment.py` and `bench/vllm_compare.py` for the paired benchmark workflow. Reports must identify the actual device and model revisions.

See [A100 validation results](reports/a100-validation.md) for the completed GPU study, including parity limits, kernel and cache measurements, held-out policy goodput, and the tuned vLLM comparison.

The target and draft tokenizer revisions are pinned in `adaptive_engine/model.py`. CPU dependency pins are in `requirements.txt` and `requirements-windows.lock`.
