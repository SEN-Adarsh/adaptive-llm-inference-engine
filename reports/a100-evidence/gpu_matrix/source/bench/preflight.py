"""Record actual hardware, parity, and paired CUDA capacity before timing runs."""
import argparse
import gc
import json
import platform
from pathlib import Path
import time

import torch

from adaptive_engine.engine import Engine, Request
from adaptive_engine.model import Contiguous, MODELS, load


@torch.inference_mode()
def parity(runner):
    reports = []
    for length in (1, 15, 16, 17, 33):
        ids = [2+i for i in range(length)]
        full = runner.model(torch.tensor([ids], device=runner.device)).logits[0,:,:runner.valid_vocab].float()
        cache = Contiguous()
        cached = torch.cat([runner.forward([ids[i:i+7]], [cache])[0] for i in range(0, length, 7)]).float()
        ref = full.topk(2)
        error = (full-cached).abs()
        flips = torch.where(full.argmax(-1) != cached.argmax(-1))[0]
        reports.append(dict(length=length, max_abs=error.max().item(),
                            relative_l2=(error.norm()/full.norm()).item(),
                            argmax_flips=flips.tolist(), min_margin=(ref.values[:,0]-ref.values[:,1]).min().item()))
    return reports


def probe():
    info = dict(platform=platform.platform(), torch=torch.__version__, cuda=torch.version.cuda,
                available=torch.cuda.is_available(), models=MODELS)
    if not info["available"]:
        runner, _ = load()
        info.update(fixture="seeded tiny Qwen2 FP32", parity=parity(runner))
        return info
    info.update(device=torch.cuda.get_device_name(), memory=torch.cuda.mem_get_info(), sweeps=[])
    for resident in (False, True):
        for context, batch in [(256,1), (1024,2), (4096,4)]:
            engine = None
            torch.cuda.reset_peak_memory_stats()
            row = dict(resident=resident, context=context, batch=batch)
            try:
                engine = Engine(real=True, device="cuda", resident=resident, k=4 if resident else 0,
                                context=context, blocks=context*batch//16, active=batch)
                row["resident_bytes_with_pools"] = torch.cuda.memory_allocated()
                row["target_weight_bytes"] = sum(p.numel()*p.element_size() for p in engine.target.model.parameters())
                row["draft_weight_bytes"] = (sum(p.numel()*p.element_size() for p in engine.draft.model.parameters())
                                             if engine.draft else 0)
                row["target_pool_bytes"] = engine.tp.data.numel()*engine.tp.data.element_size()
                row["draft_pool_bytes"] = engine.dp.data.numel()*engine.dp.data.element_size() if engine.dp else 0
                if batch == 1:
                    row["parity"] = parity(engine.target)
                    if resident:
                        row["draft_parity"] = parity(engine.draft)
                items = [Request([32+i]*(context-8),8) for i in range(batch)]
                start = time.perf_counter()
                engine.tick(items)
                while engine.active or engine.waiting:
                    engine.tick()
                engine.sync()
                row.update(seconds=time.perf_counter()-start, lengths=[len(r.output) for r in items])
            except torch.OutOfMemoryError:
                row["failure"] = "CUDA out of memory"
            finally:
                row["peak_bytes"] = torch.cuda.max_memory_allocated()
                row["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
                row["free_bytes_at_end"] = torch.cuda.mem_get_info()[0]
                if engine:
                    engine.close()
                del engine
                gc.collect()
                torch.cuda.empty_cache()
            info["sweeps"].append(row)
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(probe(), indent=2))
