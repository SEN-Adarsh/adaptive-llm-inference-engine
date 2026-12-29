"""Device-time microbenchmarks of direct page reads against the gather reference."""
import argparse
import json
from pathlib import Path

import torch

from adaptive_engine.kernel import paged_attention
from adaptive_engine.model import attention


@torch.inference_mode()
def sweep():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.manual_seed(17)
    results = []
    for h,dim in [(12,128),(14,64)]:
        for dtype in [torch.float16,torch.bfloat16]:
            if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
                continue
            for length in [15,16,17,257,1024,4096]:
                for width in [1,3,5]:
                    count=(length+15)//16
                    table=torch.randperm(count,device="cuda")
                    keys,values=torch.randn(2,count,16,2,dim,device="cuda",dtype=dtype)
                    q=torch.randn(width,h,dim,device="cuda",dtype=dtype)
                    pos=torch.arange(length, device="cuda")
                    def reference():
                        return attention(q,keys[table[pos//16],pos%16],values[table[pos//16],pos%16],
                                         length-width)
                    def kernel():
                        return paged_attention(q,keys,values,table,length-width)
                    ref,actual=reference(),kernel()
                    tolerance=.02 if dtype==torch.bfloat16 else .003
                    torch.testing.assert_close(actual,ref,atol=tolerance,rtol=tolerance)
                    record=dict(heads=h,dim=dim,dtype=str(dtype),length=length,width=width,
                                max_abs=(actual.float()-ref.float()).abs().max().item())
                    for name,fn in [("gather",reference),("triton",kernel)]:
                        for _ in range(5):
                            fn()
                        start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                        start.record()
                        for _ in range(50):
                            fn()
                        end.record()
                        end.synchronize()
                        record[name+"_ms"]=start.elapsed_time(end)/50
                    results.append(record)
    return dict(device=torch.cuda.get_device_name(),rows=results)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(sweep(),indent=2))
