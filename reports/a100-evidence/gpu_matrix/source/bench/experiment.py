"""Launch isolated localhost services, tune on dev traces, then score held-out traces."""
import argparse
import asyncio
import hashlib
import importlib.metadata
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
import shutil

import httpx

from adaptive_engine.model import MODELS
from adaptive_engine.policy import fit
from .replay import record, run, trace, write_json


async def measure(root, name, flags, traffic, config):
    folder = root/name
    folder.mkdir(parents=True, exist_ok=False)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    endpoint = f"http://127.0.0.1:{port}"
    cmd = [sys.executable, "-m", "adaptive_engine.server", "--port", str(port),
           "--log", str(folder/"scheduler.jsonl"), *flags]
    model = "qwen" if config["real"] else "tiny"
    with (folder/"server.log").open("w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            async with httpx.AsyncClient(trust_env=False) as client:
                deadline = time.monotonic()+600
                while time.monotonic() < deadline:
                    if proc.poll() is not None:
                        raise RuntimeError(f"server exited, inspect {folder}/server.log")
                    try:
                        if (await client.get(endpoint+"/health")).is_success:
                            break
                    except httpx.TransportError:
                        pass
                    await asyncio.sleep(.1)
                else:
                    raise TimeoutError("server initialization")
                warm = await client.post(endpoint+"/v1/completions", json=dict(model=model,
                                         prompt="Warmup.", max_tokens=2, stream=True, temperature=0))
                warm.raise_for_status()
            results = await run(traffic, endpoint, model, config["drain"])
            return record(folder, traffic, *results, config | {"server":cmd, "warmup":"Warmup., 2 tokens"})
        finally:
            proc.terminate()
            proc.wait(timeout=30)


async def experiment(args):
    root = args.out
    root.mkdir(parents=True, exist_ok=False)
    flags = ["--active", str(args.active), "--blocks", str(args.blocks),
             "--context", str(args.context)]
    if args.real:
        flags += ["--real", "--device", "cuda"]
    if args.kernel:
        flags += ["--kernel"]
    config = vars(args) | {"out": str(root)}
    config["versions"] = {name:importlib.metadata.version(name) for name in ["torch","transformers","httpx"]}
    config["models"] = MODELS if args.real else "tiny seeds 17 and 23"
    sources = sorted(p for folder in ("bench","adaptive_engine") for p in Path(folder).glob("*.py"))
    config["source_sha256"] = hashlib.sha256(b"".join(p.read_bytes() for p in sources)).hexdigest()
    for path in sources + [Path("requirements.txt"), Path("requirements-windows.lock")]:
        dest = root/"source"/path
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,dest)
    import torch
    import platform
    config["device"] = torch.cuda.get_device_name() if args.real else platform.processor()
    config["dtype"] = ("bfloat16" if torch.cuda.is_bf16_supported() else "float16") if args.real else "float32"
    config["cuda_runtime"] = torch.version.cuda
    if args.real:
        config["driver"] = subprocess.check_output(["nvidia-smi","--query-gpu=driver_version",
                                                   "--format=csv,noheader"],text=True).strip()
    head = subprocess.run(["git", "rev-parse", "--verify", "HEAD"], capture_output=True, text=True)
    config["commit"] = head.stdout.strip() or None
    status = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True)
    config["dirty"] = bool(status.stdout.strip()) if status.returncode == 0 else None
    scores, logs = {}, []
    dev = trace(17, "dev", args.rate, args.count, not args.real)
    for k in (0,1,2,4):
        name = f"dev-k{k}"
        result = await measure(root,name,flags+["--resident","--k",str(k)],dev,config)
        scores[k] = result["goodput"]
        logs.append(root/name/"scheduler.jsonl")
    best = max(scores, key=scores.get)
    policies = {}
    for mode in ("none", "load", "acceptance"):
        path = root/f"policy-{mode}.json"
        write_json(path, fit(logs,mode))
        policies[mode] = path
    write_json(root/"frozen.json",dict(best_fixed=best, development=scores, config=config))
    variants = {"serial":["--oracle"], "target":["--blocks",str(args.target_blocks or args.blocks)],
                **{f"k{k}":["--resident","--k",str(k)] for k in scores},
                **{f"adaptive-{mode}":["--policy",str(path)] for mode,path in policies.items()}}
    results = []
    for seed in args.seeds:
        for rate in args.loads or [args.rate]:
            traffic = trace(seed,"heldout",rate,args.count,not args.real)
            oracle_ids = {}
            for variant, extra in variants.items():
                name = f"heldout-{seed}-{rate:g}-{variant}"
                summary = await measure(root,name,flags+extra,traffic,config)
                mismatches = []
                for line in (root/name/"requests.jsonl").read_text().splitlines():
                    row = json.loads(line)
                    if row["status"] != "complete":
                        continue
                    ids = [i for d in row["deliveries"] for i in d["ids"]]
                    if len(ids) != row["output_tokens"]:
                        raise ValueError("stream token accounting mismatch")
                    if variant == "serial":
                        oracle_ids[row["id"]] = ids
                    elif row["id"] in oracle_ids and ids != oracle_ids[row["id"]]:
                        mismatches.append(row["id"])
                summary["oracle_mismatches"] = mismatches
                if mismatches and not args.real:
                    raise ValueError(f"fixture output differs from oracle in {name}: {mismatches}")
                results.append(dict(seed=seed, rate=rate, variant=variant, folder=name, **summary))
                write_json(root/"results.json",results)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--real", action="store_true")
    p.add_argument("--kernel", action="store_true")
    p.add_argument("--blocks", type=int, default=256)
    p.add_argument("--target-blocks", type=int)
    p.add_argument("--context", type=int, default=2048)
    p.add_argument("--active", type=int, default=4)
    p.add_argument("--count", type=int, default=20)
    p.add_argument("--rate", type=float, default=15)
    p.add_argument("--loads", nargs="+", type=float)
    p.add_argument("--seeds", nargs="+", type=int, default=[41,53,67])
    p.add_argument("--ttft", type=float, default=.5)
    p.add_argument("--gap", type=float, default=.15)
    p.add_argument("--drain", type=float, default=30)
    asyncio.run(experiment(p.parse_args()))
