import pytest
import torch

from adaptive_engine.cache import Pool
from adaptive_engine.model import Contiguous, load


@pytest.mark.parametrize("length", [1,15,16,17,32,33])
def test_paged_logits(length):
    runner, _ = load()
    pool = Pool(runner, 8)
    prompt = [5+i%9 for i in range(length)]
    ref = runner.forward([prompt], [Contiguous()])[0]
    for suffix in ([],[7]):
        row = prompt+suffix
        pages = pool.open(row,1)
        start = pages.length
        logits = runner.forward([row[start:]], [pages])[0]
        expected = ref if not suffix else runner.forward([row],[Contiguous()])[0]
        torch.testing.assert_close(logits,expected[start:],atol=2e-6,rtol=2e-5)
        pool.publish(pages,row)
        pages.close()


def test_pressure_and_repeated_release():
    runner, _ = load()
    pool = Pool(runner, 3)
    row = [5]*31
    pages = pool.open(row,1)
    runner.forward([row],[pages])
    pool.publish(pages,row)
    assert pool.open([8]*32,1) is None
    pages.close()
    with pytest.raises(AssertionError):
        pages.close()
    other = pool.open([8]*32,1)
    assert other is not None and not pool.entries
    other.close()
    assert sorted(pool.free) == [0,1,2]


@pytest.mark.skipif(not torch.cuda.is_available(),reason="requires CUDA and Triton on Linux")
@pytest.mark.parametrize("length", [1,15,16,17,33,127])
def test_kernel(length):
    runner, _ = load(device="cuda")
    prompt = [5+i%9 for i in range(length)]
    pool = Pool(runner, 10,kernel=True)
    pages = pool.open(prompt,1)
    out = torch.cat([runner.forward([prompt[i:i+3]],[pages])[0] for i in range(0,length,3)])
    ref = runner.forward([prompt],[Contiguous()])[0]
    torch.testing.assert_close(out,ref,atol=2e-5,rtol=2e-4)
    pages.close()
