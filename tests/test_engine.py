import itertools
import json

import pytest
from fastapi.testclient import TestClient

from adaptive_engine.engine import Engine, Request, verify
from adaptive_engine.model import serial
from adaptive_engine.server import app_for


@pytest.mark.parametrize("k", [0, 1, 2, 4])
def test_interleaved(k):
    e = Engine(k=k, resident=True, chunk=7, budget=32, active=3, blocks=15)
    prompts = [[6]*n + [i+3] for i, n in enumerate([15, 16, 17, 33, 48])]
    requests = [Request(prompt, 9) for prompt in prompts]
    for i in range(500):
        e.tick(requests if i == 0 else [])
        if not (e.active or e.waiting):
            break
    for r in requests:
        assert r.output == serial(e.target, r.prompt, r.cap)
    for pool in [e.tp, e.dp]:
        assert len(pool.free) + len(pool.entries) == len(pool.refs)
        assert max(pool.refs) <= 1
    e.close()


def test_verifier():
    for size in [0, 1, 2, 4]:
        for p in itertools.product(range(2), repeat=size):
            for pred in itertools.product(range(2), repeat=size+1):
                for cap in range(1, size+2):
                    out, count = verify(p, pred, cap, {1})
                    assert out == list(pred[:len(out)])
                    assert all(i == j for i,j in zip(p[:count], out))
                    assert 1 <= len(out) <= cap
                    assert 1 not in out[:-1]
                    assert len(out) == count + 1 or out[-1] == 1 or len(out) == cap


def test_cancel_reuse_and_toggle():
    e = Engine(resident=True, blocks=12, budget=32, chunk=3, active=2)
    prefix = [3, 4] * 20
    first = Request(prefix, 8)
    e.tick([first])
    first.cancelled.set()
    queued = Request(prefix, 20)
    queued.cancelled.set()
    live = Request(prefix+[5], 12)
    for i in range(100):
        e.k = [0, 2, 1, 4][i%4]
        e.tick([queued, live] if i == 0 else [])
        if not e.active and not e.waiting:
            break
    assert not first.output and not queued.output
    assert live.output == serial(e.target, live.prompt, live.cap)
    warm = Request(prefix+[6], 10)
    e.tick([warm])
    assert e.tp.hits >= 32
    while e.active:
        e.tick()
    assert warm.output == serial(e.target, warm.prompt, warm.cap)
    e.close()


def test_http():
    with TestClient(app_for({"chunk": 3})) as client:
        assert client.get("/health").json()["ready"]
        payload = dict(model="tiny", prompt="hello", max_tokens=3, stream=True, temperature=0)
        for changes in [dict(prompt=""), dict(max_tokens=9999), dict(model="bad"),
                        dict(temperature=1), dict(top_p=.8)]:
            assert client.post("/v1/completions", json=payload | changes).status_code >= 400
        result = client.post("/v1/completions", json=payload)
        events = [json.loads(s[6:]) for s in result.text.splitlines() if s.startswith("data: {")]
        assert events[-1]["usage"]["completion_tokens"] == sum(len(e["token_ids"]) for e in events)
        assert events[-1]["choices"][0]["finish_reason"] in ("length", "stop")
