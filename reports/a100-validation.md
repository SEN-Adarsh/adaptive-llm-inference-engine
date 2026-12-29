# A100 validation results

Run completed in Google Colab on an NVIDIA A100-SXM4-40GB, with PyTorch 2.7.1+cu126 and BF16. Model revisions were Qwen2.5-1.5B-Instruct `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` and Qwen2.5-0.5B-Instruct `7ae557604adf67be50417f59c2c2f167def9a775`. Source under test included commit `21b2e70` and the eager-attention/Triton rounding parity corrections.

## Device and kernel checks

- Paired model and context/KV stress preflight peaked at about 4.86 GB allocated at context 4096 and batch 4, leaving about 33 GB free on the 40 GB device.
- GPU validation covered 12 real-prompt comparisons across target-only and K=0, 1, 2, 4. Those fixtures had no output-token flips against the Transformers oracle.
- A broader synthetic sequence parity sweep still exposed near-tie argmax differences. Across the held-out target-only matrix, 30 of 60 completed requests differed in token IDs from the cached Transformers oracle. The first divergence was at token 0–62 (median position 11). One investigated divergence had two top cached-Transformers candidates tied at 25.25 in BF16. The saved run records do not prove that every divergence is tie-only, so exact greedy parity is an open release limitation.
- Triton kernel microbench passed 72 cases. Maximum absolute difference was 0.015625; speedup versus gather ranged from 1.126x to 10.269x (median 8.639x).
- The end-to-end PyTorch profiler completed on the A100. Its largest CUDA operator totals included matrix multiply (69.2 ms), elementwise multiply (35.2 ms), attention (30.6 ms), and indexed cache writes (28.1 ms). The trace is retained in the connected Colab session at `runs/gpu_profile/trace.json`.

## Cache study

On a 24-arrival real-model trace, all requests completed. Chunked prefill measured 0.141 requests/s deadline-goodput and about 33.85 output tokens/s (2/24 requests met both deadlines). Unchunked long prefill measured 0.258 requests/s and about 40.77 tokens/s (3/24). Prefix reuse disabled measured 0.138 requests/s and about 33.12 tokens/s (2/24). This trace did not show a benefit from chunking or prefix reuse; the workload was too small to treat that as a general result.

## Held-out policy matrix

The matrix used held-out seeds 41, 53, and 67, 20 arrivals per seed and offered base rates 8 and 15 requests/s. A request counted only when it met both the 0.5 s first-token deadline and 0.15 s maximum delivery-gap deadline. The development-selected fixed policy was K=0.

| Policy | Base rate 8, mean goodput (range) | Base rate 15, mean goodput (range) |
|---|---:|---:|
| Serial Transformers | 0.031 (0.031–0.031) | 0.032 (0.032–0.032) |
| Custom target-only | 0.082 (0.062–0.092) | 0.085 (0.064–0.096) |
| Fixed K=0 | 0.082 (0.062–0.092) | 0.085 (0.064–0.096) |
| Fixed K=1, 2, or 4 | 0 | 0 |
| Adaptive, no telemetry | 0.082 (0.062–0.092) | 0.085 (0.064–0.096) |
| Adaptive, load only | 0.061 (0–0.092) | 0.085 (0.064–0.096) |
| Adaptive, acceptance only | 0.082 (0.062–0.092) | 0.085 (0.064–0.096) |

The fixed K=4 proposal acceptance was 56.84% (3,049/5,364, including warm-up), yet speculative policies missed the deadlines on this workload. Acceptance alone did not offset draft and verification cost. This validates K=0 as the sensible policy for these measured traces, not as a universal conclusion.

## vLLM comparison

Tuned target-only vLLM 0.11.2 ran with `max_num_seqs=32` and `gpu_memory_utilization=0.85`; the initial 0.90 setting failed startup because the reported free memory was 10 MB under the requirement. Across the same six held-out rate/seed combinations, vLLM completed 20/20 requests per run and measured mean goodput of about 7.09 requests/s at base rate 8 and 11.87 requests/s at base rate 15. The custom engine’s deadline-goodput was far lower. These are measurements of the submitted benchmark paths, not a claim of scheduler/cache/kernel equivalence with vLLM. The vLLM speculative path was attempted but release 0.11.2 raised `NotImplementedError` for draft-model speculative decoding.

## Artifacts and limits

The checked-in evidence archive [`a100-evidence.tar.gz`](a100-evidence.tar.gz) contains raw run manifests, arrival traces, request and scheduler JSONL, `results.json`, frozen policy settings, goodput and latency figures, validation outputs, kernel results, cache study, and a synchronized timeline. The same evidence is expanded under [`a100-evidence`](a100-evidence/). The controller transition demo completed with decode ticks at K=0 and K=2. The notebook batch process required `MPLBACKEND=Agg` to generate figures.

The main limitation is numerical: the target-only path differs from the cached Transformers oracle on half of the held-out requests, and the exact-match cause has not been established for every divergence. The goodput figures should be read alongside those mismatch records. K>0 missed deadlines on the selected traces; more trace classes and longer held-out runs are needed before making broad performance claims. This release is reproducible as a research result, but the real-model exact-parity gate remains open.

## Figures

![A100 deadline goodput](a100-evidence/gpu_matrix/goodput.png)

![A100 completed request latency](a100-evidence/gpu_matrix/class-latency.png)

![Controller and client-visible latency timeline](a100-evidence/controller_demo/replay/timeline.png)
