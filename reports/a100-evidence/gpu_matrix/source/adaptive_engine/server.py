import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import json
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
import torch
import uvicorn

from .engine import Engine, Request
from .oracle import Oracle


class Completion(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    model: str
    prompt: str = Field(min_length=1)
    max_tokens: int = Field(gt=0)
    temperature: Literal[0] = 0
    stream: Literal[True] = True


def app_for(options, queue_size=64, outbound=16):
    alias = "qwen" if options.get("real") else "tiny"
    ingress = asyncio.Queue(queue_size)
    clients = {}

    @asynccontextmanager
    async def lifespan(app):
        loop = asyncio.get_running_loop()
        executor = ThreadPoolExecutor(max_workers=1)
        factory = Oracle if options.get("oracle") else Engine
        engine_options = {key: value for key, value in options.items() if key != "oracle"}
        engine = await loop.run_in_executor(executor, lambda: factory(**engine_options))
        app.state.engine = engine

        async def worker():
            while True:
                incoming = []
                if not (engine.active or engine.waiting):
                    incoming.append(await ingress.get())
                while not ingress.empty():
                    incoming.append(ingress.get_nowait())
                events = await loop.run_in_executor(executor, engine.tick, incoming)
                for req, tokens, reason in events:
                    channel = clients.get(req.id)
                    if channel is None:
                        continue
                    if channel.full():
                        req.cancelled.set()
                        clients.pop(req.id, None)
                        while not channel.empty():
                            channel.get_nowait()
                        channel.put_nowait(([], "error"))
                    else:
                        channel.put_nowait((tokens, reason))
                await asyncio.sleep(0)

        task = asyncio.create_task(worker())
        app.state.worker = task

        def failed(future):
            if not future.cancelled() and future.exception():
                for channel in clients.values():
                    while not channel.empty():
                        channel.get_nowait()
                    channel.put_nowait(([], "error"))
        task.add_done_callback(failed)
        try:
            yield
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            await loop.run_in_executor(executor, engine.close)
            executor.shutdown()

    app = FastAPI(lifespan=lifespan)

    @app.get("/health")
    async def health():
        if app.state.worker.done():
            raise HTTPException(503, "engine worker stopped")
        return {"ready": True, "model": alias}

    @app.post("/v1/completions")
    async def completions(body: Completion):
        await health()
        if body.model != alias:
            raise HTTPException(400, "unknown model")
        engine = app.state.engine
        tok = engine.tokenizer
        ids = tok.encode(body.prompt, add_special_tokens=False)
        if not ids or len(ids) + body.max_tokens > engine.context:
            raise HTTPException(400, "prompt and output exceed engine capacity or empty token input")
        if len(clients) >= engine.limit + queue_size or ingress.full():
            raise HTTPException(429, "admission queue full")
        req = Request(ids, body.max_tokens)
        channel = asyncio.Queue(outbound)
        clients[req.id] = channel
        ingress.put_nowait(req)

        async def stream():
            output = []
            emitted = ""
            try:
                while True:
                    tokens, reason = await channel.get()
                    output.extend(tokens)
                    text = tok.decode(output, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                    if not reason:
                        text = text.rstrip("\ufffd")
                    delta = text[len(emitted):]
                    emitted = text
                    event = {"id": req.id, "choices": [{"text": delta, "finish_reason": reason}],
                             "token_ids": tokens}
                    if reason:
                        event["usage"] = {"prompt_tokens": len(ids), "completion_tokens": len(output),
                                          "total_tokens": len(ids)+len(output)}
                    yield "data: " + json.dumps(event) + "\n\n"
                    if reason:
                        yield "data: [DONE]\n\n"
                        break
            finally:
                req.cancelled.set()
                clients.pop(req.id, None)

        return StreamingResponse(stream(), media_type="text/event-stream")
    return app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", action="store_true")
    parser.add_argument("--oracle", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--k", type=int, choices=[0, 1, 2, 4], default=0)
    parser.add_argument("--resident", action="store_true")
    parser.add_argument("--kernel", action="store_true")
    parser.add_argument("--no-prefixes", dest="prefixes", action="store_false")
    for name, default in dict(blocks=256, context=2048, active=8, budget=128, chunk=32).items():
        parser.add_argument("--"+name, type=int, default=default)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--log", type=Path)
    parser.add_argument("--port", type=int, default=8000)
    args = vars(parser.parse_args())
    port = args.pop("port")
    if args["policy"]:
        args["policy"] = json.loads(args["policy"].read_text())
    torch.set_num_threads(1)
    uvicorn.run(app_for(args), host="127.0.0.1", port=port)


if __name__ == "__main__":
    main()
