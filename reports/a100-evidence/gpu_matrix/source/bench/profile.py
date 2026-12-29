"""Isolated profiler capture for interleaved chunked prefill and verification."""
import argparse
from pathlib import Path

import torch

from adaptive_engine.engine import Engine, Request


def capture(path, real, kernel):
    engine = Engine(real=real,device="cuda" if real else "cpu",kernel=kernel,k=2)
    activities = [torch.profiler.ProfilerActivity.CPU]
    if real:
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    requests = [Request([7,8,9]*n,12) for n in (8,15,32,48)]
    engine.tick(requests)
    with torch.profiler.profile(activities=activities,record_shapes=True) as profile:
        while engine.active or engine.waiting:
            with torch.profiler.record_function("scheduler_tick"):
                engine.tick()
        engine.sync()
    engine.close()
    path.parent.mkdir(parents=True,exist_ok=True)
    profile.export_chrome_trace(str(path))
    print(profile.key_averages().table(sort_by="self_cuda_time_total" if real else "self_cpu_time_total",row_limit=10))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--real",action="store_true")
    p.add_argument("--kernel",action="store_true")
    args=p.parse_args()
    torch.set_num_threads(1)
    capture(args.out,args.real,args.kernel)
