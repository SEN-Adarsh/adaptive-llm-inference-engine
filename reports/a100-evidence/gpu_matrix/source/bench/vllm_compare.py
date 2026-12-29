"""Run after the custom GPU study. Each candidate starts with a cold prefix cache."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time

import httpx
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer, GenerationConfig

from adaptive_engine.model import MODELS
from .replay import record, run, write_json


def read_trace(folder):
    return [json.loads(line) for line in (folder/"trace.jsonl").read_text().splitlines()]


async def candidate(folder, binary, flags, config, source, tokenizer):
    folder.mkdir(parents=True, exist_ok=False)
    traffic = read_trace(source)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        port = sock.getsockname()[1]
    endpoint = f"http://127.0.0.1:{port}"
    cmd = [binary, "serve", *flags, "--host","127.0.0.1","--port",str(port)]
    with (folder/"service.log").open("w") as log:
        proc = subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            async with httpx.AsyncClient(base_url=endpoint,trust_env=False,timeout=120) as client:
                deadline = time.monotonic()+900
                while time.monotonic()<deadline:
                    if proc.poll() is not None:
                        raise RuntimeError(f"vLLM startup failed, see {folder}/service.log")
                    try:
                        if (await client.get("/health")).is_success:
                            break
                    except httpx.TransportError:
                        pass
                    await asyncio.sleep(.3)
                else:
                    raise TimeoutError("vLLM startup")
                for prompt in sorted({r["prompt"] for r in traffic}):
                    resp = await client.post("/tokenize",json=dict(model="qwen",prompt=prompt,add_special_tokens=False))
                    resp.raise_for_status()
                    if resp.json()["tokens"] != tokenizer.encode(prompt,add_special_tokens=False):
                        raise ValueError("backend prompt tokenization mismatch")
                warm = await client.post("/v1/completions",json=dict(model="qwen",prompt="Warmup.",
                                         max_tokens=2,temperature=0,stream=True))
                warm.raise_for_status()
            results = await run(traffic,endpoint,"qwen",config["drain"],True)
            summary = record(folder,traffic,*results,config | {"server":cmd})
            saved = json.loads((folder/"manifest.json").read_text())
            reference = json.loads((source/"manifest.json").read_text())
            if saved["trace_sha256"] != reference["trace_sha256"]:
                raise ValueError("trace digest mismatch")
            if not summary["outcomes"].get("complete"):
                raise RuntimeError(f"no successful comparator responses in {folder}")
            return summary
        finally:
            try:
                os.killpg(proc.pid,signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGKILL)
                proc.wait()


async def compare(args):
    frozen = json.loads((args.study/"frozen.json").read_text())
    config = frozen["config"]
    if not config["real"] or os.name != "posix":
        raise ValueError("supply a real-model study on its original Linux GPU")
    version = subprocess.check_output([args.binary,"--version"],text=True).strip()
    target, revision = MODELS["target"]
    tokenizer = AutoTokenizer.from_pretrained(target,revision=revision)
    stop = GenerationConfig.from_pretrained(target,revision=revision).eos_token_id
    base = [target,"--revision",revision,"--tokenizer-revision",revision,"--served-model-name","qwen",
            "--dtype",args.dtype,"--max-model-len",str(config["context"]),"--generation-config","vllm",
            "--override-generation-config",json.dumps({"eos_token_id": stop}),
            "--enable-prefix-caching","--gpu-memory-utilization",str(args.memory)]
    root = args.study/"vllm"
    root.mkdir(exist_ok=False)
    settings = config | {"vllm_version":version,"dtype":args.dtype,"memory":args.memory}
    results = []
    variants = {"target":[]}
    if args.speculative:
        name, revision = MODELS["draft"]
        snapshot = snapshot_download(name,revision=revision)
        variants["draft"] = ["--speculative-config",json.dumps(
            {"model":snapshot,"num_speculative_tokens":frozen["best_fixed"] or 1})]
    for variant, extra in variants.items():
        candidates = {}
        for seqs in (8,32):
            flags = base+extra+["--max-num-seqs",str(seqs)]
            summary = await candidate(root/f"dev-{variant}-{seqs}",args.binary,flags,settings,
                                      args.study/"dev-k0",tokenizer)
            candidates[seqs] = summary["goodput"]
        best = max(candidates,key=candidates.get)
        write_json(root/f"frozen-{variant}.json",dict(candidates=candidates,best=best))
        for src in sorted(args.study.glob("heldout-*-target")):
            dest = root/(src.name+"-"+variant)
            summary = await candidate(dest,args.binary,base+extra+["--max-num-seqs",str(best)],
                                      settings,src,tokenizer)
            results.append(dict(run=dest.name,matched_run=src.name,**summary))
            write_json(root/"results.json",results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("study",type=Path)
    p.add_argument("--binary",required=True,help="vllm executable in the separate vLLM environment")
    p.add_argument("--dtype",required=True,choices=["bfloat16","float16"])
    p.add_argument("--memory",type=float,default=.90)
    p.add_argument("--speculative",action="store_true")
    asyncio.run(compare(p.parse_args()))
