"""Illustrative phase-change policy to exercise transitions on any CPU."""
import argparse
import asyncio
from pathlib import Path

from .experiment import measure
from .replay import trace, write_json
from .report import timeline


async def demo(root):
    root.mkdir(parents=True, exist_ok=False)
    # Controlled policy example. Learned policy measurements live in experiment runs.
    table = {f"{load}/{rate}":{"0":1, "2":2 if load == 0 else .5}
             for load in (0,1) for rate in (0,1)}
    policy = root/"illustrative-policy.json"
    write_json(policy, dict(table=table, ablation="none", dwell=1, wait_ms=50))
    traffic = trace(73,"heldout",20,32,True)
    for i, row in enumerate(traffic):
        row["at"] = i*.18 if i < 8 else (1.5+(i-8)*.004 if i < 24 else 2.4+(i-24)*.18)
    config = dict(real=False, ttft=.5, gap=.15, drain=30, seed=73, policy="illustrative")
    await measure(root,"replay",["--active","4","--policy",str(policy)],traffic,config)
    print("Decode ticks by K:",dict(timeline(root/"replay")))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    asyncio.run(demo(p.parse_args().out))
