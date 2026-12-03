"""Serial Transformers baseline with its own cached forward implementation."""
from collections import deque

import torch

from .model import load


class Oracle:
    def __init__(self, *, real=False, device="cpu", context=2048, **options):
        self.target, self.tokenizer = load("target", real, device)
        self.context = min(context, self.target.config.max_position_embeddings)
        self.limit = 1
        self.active = []
        self.waiting = deque()
        self.cache = None

    @torch.inference_mode()
    def tick(self, incoming):
        self.waiting.extend(incoming)
        self.waiting = deque(r for r in self.waiting if not r.cancelled.is_set())
        if self.active and self.active[0].cancelled.is_set():
            self.active.clear()
            self.cache = None
        if not self.active and self.waiting:
            self.active.append(self.waiting.popleft())
        if not self.active:
            return []
        req = self.active[0]
        row = req.output[-1:] if self.cache is not None else req.prompt
        results = self.target.model(torch.tensor([row], device=self.target.device),
                                    past_key_values=self.cache, use_cache=True)
        self.cache = results.past_key_values
        token = results.logits[0,-1,:self.target.valid_vocab].argmax().item()
        req.output.append(token)
        reason = None
        if token in self.target.stop:
            reason = "stop"
        elif len(req.output) == req.cap:
            reason = "length"
        if reason:
            self.active.clear()
            self.cache = None
        return [(req, [token], reason)]

    def close(self):
        self.cache = None
        self.active.clear()
        self.waiting.clear()
