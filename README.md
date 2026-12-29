# Adaptive LLM Inference Engine

A single-worker streaming inference engine and research benchmark for adaptive greedy speculative decoding.

## Current implementation

- Seeded tiny Qwen2 fixture and PyTorch reference path with contiguous KV.
- Fixed-size paged KV pools, prefix reuse, chunked prefill scheduling, and greedy speculative verification.
- FastAPI streaming endpoint with bounded admission, cancellation, and request accounting.
- Seeded replay, development policy fitting, held-out evaluation, profiler and GPU preflight tools.

The tiny CPU fixture is for correctness and integration. GPU performance results require Linux, CUDA, and the pinned real model pair.

## Setup

Python 3.12 CPU setup:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe -m adaptive_engine.server
```

Run a short replay in another terminal:

```powershell
.venv\Scripts\python.exe -m bench.replay --count 24 --rate 15 --out runs/demo
```

On Linux with a CUDA-enabled PyTorch environment, install `requirements-gpu.txt` to add Triton. Then run preflight, real-weight parity validation, and the held-out matrix:

```bash
python -m bench.preflight --out runs/gpu_preflight.json
python -m bench.validate_gpu --kernel --out runs/real-validation.json --max-relative-l2 0.13
MPLBACKEND=Agg python -m bench.experiment --real --kernel --loads 8 15 --seeds 41 53 67 --count 20 --out runs/a100-matrix
MPLBACKEND=Agg python -m bench.report runs/a100-matrix
```

The report archives the exact source, configuration, arrivals, client deliveries, scheduler observations, and figures. `requirements-vllm.txt` is for a separate Linux environment because vLLM resolves its own compatible PyTorch build. Compare that service against the custom study with:

```bash
python -m bench.vllm_compare runs/a100-matrix --binary /path/to/vllm-env/bin/vllm --dtype bfloat16 --memory 0.85
```

The checked-in [A100 study](reports/a100-validation.md) and its raw evidence are a completed research result. Exact token parity against the cached Transformers oracle remains a known limitation, and the measured custom engine does not match vLLM throughput on the tested traces.

See [A100 validation results](reports/a100-validation.md) for the completed GPU study, including parity limits, kernel and cache measurements, held-out policy goodput, and the tuned vLLM comparison.

The target and draft tokenizer revisions are pinned in `adaptive_engine/model.py`. CPU dependency pins are in `requirements.txt` and `requirements-windows.lock`.
