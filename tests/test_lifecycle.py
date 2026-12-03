import asyncio
import json
import socket

import httpx
import torch
import uvicorn

from adaptive_engine.cache import Pool
from adaptive_engine.engine import Engine, Request
from adaptive_engine.model import serial
from adaptive_engine.server import Completion, app_for
from fastapi import HTTPException
import pytest


def test_identical_draft_and_bonus():
    e = Engine(k=4)
    e.draft = e.target
    e.dp = Pool(e.draft, 32)
    req = Request([3,6,7], 8)
    first = e.tick([req])[0][1]
    assert len(first) == 5 or first[-1] in e.target.stop
    while e.active:
        e.tick()
    assert req.output == serial(e.target,req.prompt,req.cap)
    assert req.target.blocks == req.draft.blocks == []


def test_cancel_during_verify_and_after_finish():
    e = Engine(k=2)
    r = Request([2,3],20)
    peer = Request([4,5],3)
    original = e.target.forward

    def cancel(rows,caches):
        if any(len(row)>1 for row in rows):
            r.cancelled.set()
        return original(rows,caches)

    e.target.forward = cancel
    e.tick([r,peer])
    assert not r.target.blocks and not r.draft.blocks
    while e.active:
        e.tick()
    peer.cancelled.set()
    e.tick()
    assert peer.output == serial(e.target,peer.prompt,3)
    assert all(v == 0 for v in e.tp.refs+e.dp.refs)


def test_disconnect_overlapping_http():
    asyncio.run(disconnect_case())


def test_admission_and_stalled_consumer():
    async def exercise():
        app = app_for({"active":1},queue_size=1,outbound=1)
        handler = next(r.endpoint for r in app.routes if r.path == "/v1/completions")
        async with app.router.lifespan_context(app):
            body = Completion(model="tiny",prompt="backpressure",max_tokens=30)
            response = await handler(body)
            with pytest.raises(HTTPException) as rejected:
                await handler(body)
            assert rejected.value.status_code == 429
            async with asyncio.timeout(10):
                while not app.state.engine.tp.hits and not app.state.engine.active:
                    await asyncio.sleep(0)
                while app.state.engine.active:
                    await asyncio.sleep(0)
            event = await anext(response.body_iterator)
            assert json.loads(event[6:])["choices"][0]["finish_reason"] == "error"
            await response.body_iterator.aclose()
    asyncio.run(exercise())


async def disconnect_case():
    app = app_for({"chunk":2,"active":2,"context":2048,"k":1},queue_size=1)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        sock.listen()
        endpoint = f"http://127.0.0.1:{sock.getsockname()[1]}"
        server = uvicorn.Server(uvicorn.Config(app,log_level="error"))
        service = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            async with asyncio.timeout(30):
                while not server.started:
                    await asyncio.sleep(.01)
                async with httpx.AsyncClient(base_url=endpoint,trust_env=False) as client:
                    payload = dict(model="tiny",prompt="Testing concurrent streams",max_tokens=600)
                    async with client.stream("POST","/v1/completions",json=payload) as response:
                        survivor = asyncio.create_task(client.post("/v1/completions",json=payload | {"max_tokens":8}))
                        async for line in response.aiter_lines():
                            if line.startswith("data: {"):
                                break
                    response = await survivor
                    events = [json.loads(s[6:]) for s in response.text.splitlines() if s.startswith("data: {")]
                    result = [i for e in events for i in e["token_ids"]]
                    while app.state.engine.active or app.state.engine.waiting:
                        await asyncio.sleep(.005)
                    engine = app.state.engine
                    assert result == serial(engine.target,engine.tokenizer.encode(payload["prompt"]),8)
                    assert max(engine.tp.refs)<=1 and max(engine.dp.refs)<=1
        finally:
            server.should_exit=True
            await service
