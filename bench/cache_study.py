"""Paired service runs for prefill interference and prefix retention."""
import argparse
import asyncio
from pathlib import Path

from .experiment import measure
from .replay import write_json


async def compare(args):
    root=args.out
    root.mkdir(parents=True,exist_ok=False)
    traffic=[]
    for i in range(24):
        at=i*.012
        if i==6:
            kind="long"
            prompt="The harbor authority reviewed freight arrivals and tidal forecasts. "*(120 if args.real else 18)
        elif i%3==0:
            kind="prefix"
            prompt="Review this planning brief and provide a concise reply. "*8+f"Case {i}."
        else:
            kind="short"
            prompt=f"How should a port schedule delivery number {i}?"
        traffic.append(dict(at=at,id=str(i),kind=kind,prompt=prompt,cap=20))
    shared=["--context","4096","--blocks","512","--active","4"]
    if args.real:
        shared+=["--real","--device","cuda"]
    variants={"chunked":["--budget","128","--chunk","32"],
              "long-prefill":["--budget","8192","--chunk","4096"],
              "private":["--budget","128","--chunk","32","--no-prefixes"]}
    config=dict(real=args.real,ttft=.5,gap=.15,drain=30)
    results={}
    for name,extra in variants.items():
        results[name]=await measure(root,name,shared+extra,traffic,config)
    write_json(root/"summary.json",results)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--real",action="store_true")
    asyncio.run(compare(p.parse_args()))
