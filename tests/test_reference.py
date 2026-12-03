import pytest
import torch

from adaptive_engine.model import Contiguous, load, serial

torch.set_num_threads(1)


@pytest.mark.parametrize("length", [1, 15, 16, 17, 33])
@torch.inference_mode()
def test_reference(length):
    runner, _ = load()
    ids = [2 + i % 90 for i in range(length)]
    expected = runner.model(torch.tensor([ids])).logits[0]
    cache = Contiguous()
    chunks = [runner.forward([ids[i:i+5]], [cache])[0] for i in range(0, length, 5)]
    torch.testing.assert_close(torch.cat(chunks), expected, atol=2e-6, rtol=2e-5)
    output = serial(runner, ids, 5)
    for i, token in enumerate(output):
        logits = runner.model(torch.tensor([ids + output[:i]])).logits
        assert token == logits[0, -1].argmax().item()
