from collections import deque
from dataclasses import dataclass, field
import json
from pathlib import Path
import threading
import time
import uuid

import torch

from .cache import Pool
from .model import load
from .policy import Controller


@dataclass(eq=False)
class Request:
    prompt: list
    cap: int
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    arrival: float = field(default_factory=time.perf_counter)
    cancelled: threading.Event = field(default_factory=threading.Event)
    output: list = field(default_factory=list)
    target: object = None
    draft: object = None
    prefetched: bool = False

    @property
    def history(self):
        return self.prompt + self.output


def verify(proposals, predictions, remaining, stop):
    """predictions[0] predicts proposal 0. Last prediction is the bonus."""
    committed = []
    accepted = 0
    for i, token in enumerate(predictions):
        match = i < len(proposals) and token == proposals[i]
        accepted += int(match)
        committed.append(token)
        if not match or token in stop or len(committed) == remaining:
            break
    return committed, accepted


class Engine:
    def __init__(self, *, real=False, device="cpu", k=0, resident=False, blocks=256,
                 chunk=32, budget=128, active=8, context=2048, prefixes=True,
                 kernel=False, policy=None, log=None):
        if min(blocks, chunk, active, context) < 1 or budget < 2 or k not in (0, 1, 2, 4):
            raise ValueError("invalid capacity or draft length")
        if kernel and device != "cuda":
            raise ValueError("Triton requires CUDA")
        self.target, self.tokenizer = load("target", real, device)
        self.draft = None
        self.tp = Pool(self.target, blocks, prefixes=prefixes, kernel=kernel)
        self.dp = None
        if resident or policy or k:
            self.draft, tokenizer = load("draft", real, device)
            if real and (self.tokenizer.get_vocab() != tokenizer.get_vocab()
                         or self.tokenizer.special_tokens_map != tokenizer.special_tokens_map
                         or self.tokenizer.chat_template != tokenizer.chat_template
                         or self.target.stop != self.draft.stop):
                raise ValueError("incompatible tokenizer or stop contract")
            self.dp = Pool(self.draft, blocks, prefixes=prefixes, kernel=kernel)
        self.context = min(context, blocks * 16, self.target.config.max_position_embeddings)
        self.k, self.chunk, self.budget, self.limit = k, chunk, budget, active
        self.policy = Controller(policy) if policy else None
        self.acceptance = 0.
        self.decisions = 0
        self.waiting = deque()
        self.active = []
        self.log = None
        if log:
            path = Path(log)
            path.parent.mkdir(parents=True, exist_ok=True)
            self.log = path.open("x", encoding="utf8")

    def event(self, **fields):
        if self.log:
            self.log.write(json.dumps(dict(time=time.time(), **fields)) + "\n")
            self.log.flush()

    def release(self, req):
        for pages in (req.target, req.draft):
            if pages is not None:
                pages.close()
        self.active.remove(req)

    def admit(self):
        while self.waiting and len(self.active) < self.limit:
            req = self.waiting[0]
            req.target = self.tp.open(req.prompt, req.cap)
            if req.target is None:
                break
            if self.dp:
                req.draft = self.dp.open(req.prompt, req.cap)
                if req.draft is None:
                    req.target.close()
                    req.target = None
                    break
            self.active.append(self.waiting.popleft())
            self.event(kind="admit", id=req.id, queue_ms=(time.perf_counter()-req.arrival)*1000)

    def prefill(self, allowance):
        used = 0
        rows, caches = [], []
        for req in self.active:
            n = min(self.chunk, allowance - used, len(req.prompt) - 1 - req.target.length)
            if n > 0:
                start = req.target.length
                rows.append(req.prompt[start:start+n])
                caches.append(req.target)
                used += n
        if rows:
            self.target.forward(rows, caches)
        for req in self.active:
            if not req.prefetched and req.target.length == len(req.prompt) - 1:
                self.tp.publish(req.target, req.prompt)
                req.prefetched = True
        return used

    @torch.inference_mode()
    def tick(self, incoming=()):
        self.waiting.extend(r for r in incoming if not r.cancelled.is_set())
        self.waiting = deque(r for r in self.waiting if not r.cancelled.is_set())
        for req in self.active.copy():
            if req.cancelled.is_set():
                self.release(req)
        self.admit()
        if not self.active:
            return []
        allowance = self.budget // 2 if any(r.prefetched for r in self.active) else self.budget
        prefill_start = time.perf_counter()
        used = self.prefill(allowance)
        left = self.budget - used
        if used:
            self.event(kind="prefill", tokens=used, queued=len(self.waiting),
                       host_ms=(time.perf_counter()-prefill_start)*1000)
        batch = [r for r in self.active if r.prefetched][:left]
        if not batch:
            return []
        # Rotate row priority when the token budget is smaller than the active set.
        selected = set(batch)
        self.active = [r for r in self.active if r not in selected] + batch
        oldest = max((time.perf_counter() - r.arrival for r in [*self.waiting, *self.active]
                      if not r.prefetched), default=0.) * 1000
        feasible = [0]
        for k in (1, 2, 4):
            if self.dp and sum(1 + 2 * k + max(0, len(r.history)-1-r.draft.length)
                               for r in batch) <= left:
                feasible.append(k)
        decision_start = time.perf_counter()
        decision_batch = len(batch)
        cold = bool(self.policy and self.decisions == 0)
        if self.policy:
            k = self.policy.choose([0] if cold else feasible, decision_batch,
                                   len(self.waiting), self.acceptance, oldest)
        else:
            k = self.k
        self.decisions += 1
        policy_us = (time.perf_counter() - decision_start) * 1e6
        start = time.perf_counter()
        if k:
            # Fixed policies can spend whole ticks bringing a stale draft up to date.
            rows, states = [], []
            spent = 0
            for req in batch:
                gap = req.history[req.draft.length:-1][:left-spent]
                if gap:
                    rows.append(gap)
                    states.append(req.draft)
                    spent += len(gap)
            if rows:
                self.draft.forward(rows, states)
                self.sync()
                for req in batch:
                    self.dp.publish(req.draft, req.prompt)
            left -= spent
            size = min(len(batch), left // (2*k + 1))
            if not size:
                self.event(kind="catchup", ms=(time.perf_counter()-start)*1000, tokens=spent,
                           k=k, batch=decision_batch, queued=len(self.waiting), acceptance=self.acceptance)
                # Small configured work budgets must still permit a target-only step.
                if spent:
                    return []
                k = 0
            else:
                batch = batch[:size]
        after_catchup = time.perf_counter()
        proposals = [[] for _ in batch]
        last = [r.history[-1] for r in batch]
        for i in range(k):
            indices = [j for j, r in enumerate(batch) if i < r.cap - len(r.output)]
            if not indices:
                break
            logits = self.draft.forward([[last[j]] for j in indices], [batch[j].draft for j in indices])
            for j, row in zip(indices, logits):
                last[j] = row[-1].argmax().item()
                proposals[j].append(last[j])
        after_draft = time.perf_counter()
        inputs = [[r.history[-1], *p] for r, p in zip(batch, proposals)]
        predictions = self.target.forward(inputs, [r.target for r in batch])
        results = []
        accepted = 0
        counts = []
        for req, p, logits in zip(batch, proposals, predictions):
            tokens, matches = verify(p, logits.argmax(-1).tolist(), req.cap-len(req.output), self.target.stop)
            accepted += matches
            counts.append(matches)
            req.output.extend(tokens)
            valid = len(req.history) - 1
            req.target.length = valid
            if req.draft:
                req.draft.length = min(valid, req.draft.length)
            reason = "stop" if tokens[-1] in self.target.stop else None
            if not reason and len(req.output) == req.cap:
                reason = "length"
            results.append((req, tokens, reason))
            if reason or req.cancelled.is_set():
                self.release(req)
        end = time.perf_counter()
        proposed = sum(map(len, proposals))
        self.event(kind="decode", batch=len(batch), decision_batch=decision_batch, cold=cold,
                   queued=len(self.waiting), k=k,
                   feasible=feasible, wait_ms=oldest, acceptance=self.acceptance,
                   accepted_prefix=counts, proposed=proposed, accepted=accepted,
                   committed=sum(len(tokens) for _, tokens, _ in results),
                   policy_us=policy_us, catchup_ms=(after_catchup-start)*1000,
                   draft_ms=(after_draft-after_catchup)*1000, verify_ms=(end-after_draft)*1000,
                   ms=(end-start)*1000, free_blocks=len(self.tp.free), reused=self.tp.hits)
        if proposed:
            self.acceptance = .8*self.acceptance + .2*accepted/proposed
        return results

    def sync(self):
        if self.target.device.type == "cuda":
            torch.cuda.synchronize()

    def close(self):
        self.sync()
        for req in self.active.copy():
            self.release(req)
        self.waiting.clear()
        if self.log:
            self.log.close()
