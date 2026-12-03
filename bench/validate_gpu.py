"""Real-weight release gate. Save evidence even if a numerical comparison fails."""
import argparse
import json
from pathlib import Path

import torch

from adaptive_engine.engine import Engine, Request
from .preflight import parity


@torch.inference_mode()
def validate(kernel):
    engine = Engine(real=True,device="cuda",resident=True,kernel=kernel,blocks=64,budget=64)
    oracle = engine.target.model
    report = dict(device=torch.cuda.get_device_name(),dtype=str(oracle.dtype),kernel=kernel,
                  logits=parity(engine.target),draft_logits=parity(engine.draft),comparisons=[])
    try:
        for k in (0,1,2,4):
            prompts=["A bicycle has two", "The sum of one and one is", "The ocean is"]
            requests=[Request(engine.tokenizer.encode(p,add_special_tokens=False),8) for p in prompts]
            engine.k=k
            engine.tick(requests)
            while engine.active or engine.waiting:
                engine.tick()
            for req in requests:
                flips=[]
                for i,token in enumerate(req.output):
                    ids=torch.tensor([req.prompt+req.output[:i]],device="cuda")
                    logits=oracle(ids).logits[0,-1,:engine.target.valid_vocab].float()
                    top=logits.topk(2)
                    if token != top.indices[0].item():
                        flips.append(dict(position=i,actual=token,expected=top.indices[0].item(),
                                          margin=(top.values[0]-top.values[1]).item()))
                report["comparisons"].append(dict(k=k,prompt_ids=req.prompt,output=req.output,flips=flips))
    finally:
        engine.close()
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--kernel",action="store_true")
    p.add_argument("--max-relative-l2",type=float,required=True,
                   help="Set the deployment-dtype tolerance from development fixtures")
    args=p.parse_args()
    report=validate(args.kernel)
    report["max_relative_l2"]=args.max_relative_l2
    report["passed"]=(all(not r["flips"] for r in report["comparisons"]) and
                      all(r["relative_l2"]<=args.max_relative_l2 for r in report["logits"]+report["draft_logits"]))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,indent=2))
    raise SystemExit(0 if report["passed"] else 1)
