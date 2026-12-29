# A100 evidence bundle

`../a100-evidence.tar.gz` is the portable archive of the GPU validation run. SHA-256:

`169c37e6a9f2ced131716573237df3b14f34a98bb1ae3855d8f70ccd8691a558`

The expanded tree here includes the 54-run custom held-out matrix, dev runs and frozen policies, raw client and scheduler JSONL, each traffic trace and manifest, vLLM tuning and held-out runs, the cache study, model/token validation, kernel microbenchmarks, GPU preflight, generated figures, and the controller-transition timeline. `gpu_matrix/source/` records the source snapshot used for the matrix. The 160 MB Chrome profiler trace is excluded; its profiler summary is transcribed in `../a100-validation.md`.

The GPU study can be summarized again from the expanded raw results with `python -m bench.report reports/a100-evidence/gpu_matrix` (set `MPLBACKEND=Agg` for headless environments).
