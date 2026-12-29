"""Seeded open-loop traffic, one client clock, one terminal record per arrival."""
import argparse
import asyncio
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import random
import sys
import time

import httpx


def trace(seed, split, rate, count, tiny=False):
    if rate <= 0 or count < 1:
        raise ValueError("rate and count must be positive")
    rng = random.Random(f"{split}/{seed}")
    topics = (["wind farms", "bicycle repairs", "public libraries"] if split == "dev" else
              ["night markets", "tidal power", "railway signals"])
    offset = 0.
    rows = []
    for i in range(count):
        phase = i / count
        if i:
            offset += rng.expovariate(rate * (3 if .3 <= phase < .8 else .5))
        kind = "long" if i == count//2 else rng.choices(["short", "long", "prefix"], [7, 1, 2])[0]
        topic = rng.choice(topics)
        if kind == "short":
            prompt = f"Explain one practical benefit of {topic} and give an example."
        elif kind == "long":
            prompt = (f"The committee reviewed costs and maintenance of {topic}. " *
                      (8 if tiny else 140)) + "Summarize the tradeoffs."
        else:
            prompt = ("Answer from the perspective of a city planner. " * (4 if tiny else 30)
                      + f"How would you evaluate {topic}?")
        rows.append(dict(id=f"{split}-{seed}-{i}", at=offset, kind=kind, prompt=prompt,
                         cap=12 if tiny else (128 if kind == "long" else 64)))
    return rows


def summarize(rows, end, ttft, gap):
    met = 0
    classes = {}
    for r in rows:
        deliveries = r["deliveries"]
        times = [d["at"] for d in deliveries]
        first = times[0]-r["dispatch"] if times else None
        largest = max((b-a for a,b in zip(times, times[1:])), default=0.)
        ok = bool(r["status"] == "complete" and times and first <= ttft and largest <= gap)
        met += ok
        item = classes.setdefault(r["kind"], {"arrivals": 0, "met": 0, "ttft_s": [], "latency_s": []})
        item["arrivals"] += 1
        item["met"] += ok
        if first is not None:
            item["ttft_s"].append(first)
        if r["status"] == "complete":
            item["latency_s"].append(r["end"]-r["dispatch"])
    for item in classes.values():
        for metric in ("ttft_s", "latency_s"):
            values = sorted(item.pop(metric))
            for p in (50, 95, 99):
                if len(values) >= (100 / (100-p)):
                    import math
                    item[f"p{p}_{metric}"] = values[math.ceil(p*len(values)/100)-1]
    duration = end - min(r["at"] for r in rows)
    return dict(arrivals=len(rows), outcomes=dict(Counter(r["status"] for r in rows)),
                met=met, seconds=duration, goodput=met/duration, classes=classes,
                output_tokens_per_s=sum(r.get("output_tokens", 0) for r in rows)/duration)


async def run(trace_rows, endpoint, model, drain, vllm=False):
    if not trace_rows or drain <= 0:
        raise ValueError("empty trace or nonpositive drain")
    async with httpx.AsyncClient(timeout=None, trust_env=False,
                                 limits=httpx.Limits(max_connections=None)) as client:
        origin = time.perf_counter()
        epoch = time.time()
        now = lambda: time.perf_counter() - origin
        cutoff = max(r["at"] for r in trace_rows) + drain

        async def send(r):
            result = dict(id=r["id"], at=r["at"], kind=r["kind"], deliveries=[], status="outstanding")
            try:
                async with asyncio.timeout_at(asyncio.get_running_loop().time() + max(0, cutoff-now())):
                    await asyncio.sleep(max(0, r["at"]-now()))
                    result["dispatch"] = now()
                    result["launch_lag_s"] = result["dispatch"] - r["at"]
                    payload = dict(model=model, prompt=r["prompt"], max_tokens=r["cap"],
                                   temperature=0, stream=True)
                    if vllm:
                        payload.update(stream_options={"include_usage": True}, return_token_ids=True)
                    async with client.stream("POST", endpoint+"/v1/completions", json=payload) as response:
                        if response.status_code != 200:
                            result["status"] = "rejected" if response.status_code in (429,503) else "error"
                            result["http"] = response.status_code
                            return result
                        finish = None
                        async for line in response.aiter_lines():
                            if line == "data: [DONE]":
                                if finish in ("stop", "length"):
                                    result["status"] = "complete"
                                break
                            if not line.startswith("data: "):
                                continue
                            event = json.loads(line[6:])
                            result["server_id"] = event.get("id")
                            if event.get("usage"):
                                result["output_tokens"] = event["usage"]["completion_tokens"]
                                result["input_tokens"] = event["usage"]["prompt_tokens"]
                            for choice in event.get("choices", []):
                                ids = event.get("token_ids", choice.get("token_ids"))
                                if ids or choice.get("text"):
                                    result["deliveries"].append(dict(at=now(), tokens=len(ids) if ids is not None else None,
                                                                     ids=ids))
                                finish = choice.get("finish_reason") or finish
                        if result["status"] == "outstanding":
                            result["status"] = "error"
            except TimeoutError:
                result["status"] = "timeout"
            except (httpx.HTTPError, ValueError, KeyError) as exc:
                result.update(status="error", detail=str(exc))
            finally:
                result["end"] = min(now(), cutoff)
            return result
        rows = await asyncio.gather(*(send(r) for r in trace_rows))
    return rows, max(r["end"] for r in rows), epoch


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2), encoding="utf8")


def record(out, traffic, rows, end, origin, config):
    out.mkdir(parents=True, exist_ok=True)
    trace_data = "\n".join(json.dumps(r) for r in traffic)+"\n"
    (out/"trace.jsonl").write_bytes(trace_data.encode())
    (out/"requests.jsonl").write_text("\n".join(json.dumps(r) for r in rows)+"\n")
    write_json(out/"manifest.json", dict(config=config, origin=origin, python=sys.version,
               platform=platform.platform(), command=sys.argv, trace_sha256=hashlib.sha256(trace_data.encode()).hexdigest()))
    summary = summarize(rows, end, config["ttft"], config["gap"])
    write_json(out/"summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint", default="http://127.0.0.1:8000")
    parser.add_argument("--trace", type=Path, help="Replay a saved JSONL trace verbatim")
    parser.add_argument("--model", default="tiny")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--split", choices=["dev", "heldout"], default="dev")
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--rate", type=float, default=20)
    parser.add_argument("--drain", type=float, default=30)
    parser.add_argument("--ttft", type=float, default=.5)
    parser.add_argument("--gap", type=float, default=.15)
    parser.add_argument("--vllm", action="store_true")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    traffic = ([json.loads(line) for line in args.trace.read_text().splitlines()] if args.trace
               else trace(args.seed, args.split, args.rate, args.count, args.model == "tiny"))
    results = asyncio.run(run(traffic, args.endpoint, args.model, args.drain, args.vllm))
    print(record(args.out, traffic, *results, vars(args) | {"out": str(args.out), "trace": str(args.trace)}))
