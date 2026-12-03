"""A pool belongs to exactly one runner, revision, dtype and execution path."""
from collections import OrderedDict
from math import ceil
import hashlib
import struct

import torch

from .model import attention


class Pool:
    def __init__(self, runner, blocks, size=16, prefixes=True, kernel=False):
        self.size = size
        self.prefixes = prefixes
        self.kernel = kernel
        c = runner.config
        shape = (c.num_hidden_layers, 2, blocks, size, c.num_key_value_heads, runner.dim)
        self.data = torch.empty(shape, device=runner.device, dtype=runner.model.dtype)
        self.refs = [0] * blocks
        self.free = list(reversed(range(blocks)))
        self.entries = OrderedDict()
        self.hits = 0

    def keys(self, prompt):
        chain = b""
        for i in range(0, len(prompt) - self.size + 1, self.size):
            chunk = prompt[i:i+self.size]
            chain = hashlib.sha256(chain + struct.pack(f"<{self.size}I", *chunk)).digest()
            yield chain

    def drop(self, block):
        assert self.refs[block] > 0
        self.refs[block] -= 1
        if not self.refs[block]:
            self.free.append(block)

    def open(self, prompt, cap):
        count = ceil((len(prompt) + cap) / self.size)
        shared = []
        # Leave one input to recompute the next-token logits on a full hit.
        if self.prefixes:
            for key in self.keys(prompt[:-1]):
                if key not in self.entries:
                    break
                block = self.entries[key]
                self.entries.move_to_end(key)
                self.refs[block] += 1
                shared.append(block)
        need = count - len(shared)
        for key in list(self.entries):
            if len(self.free) >= need:
                break
            block = self.entries[key]
            if self.refs[block] == 1:
                del self.entries[key]
                self.drop(block)
        if len(self.free) < need:
            for block in shared:
                self.drop(block)
            return None
        owned = []
        for _ in range(need):
            block = self.free.pop()
            self.refs[block] = 1
            owned.append(block)
        length = len(shared) * self.size
        self.hits += length
        return Pages(self, shared + owned, length)

    def publish(self, pages, prompt):
        if self.prefixes:
            for key, block in zip(self.keys(prompt[:pages.length]), pages.blocks):
                if key not in self.entries:
                    self.entries[key] = block
                    self.refs[block] += 1


class Pages:
    def __init__(self, pool, blocks, length):
        self.pool = pool
        self.blocks = blocks
        self.length = length
        self.table = torch.tensor(blocks, dtype=torch.long, device=pool.data.device)

    def close(self):
        assert self.blocks
        for block in self.blocks:
            self.pool.drop(block)
        self.blocks.clear()

    def attend(self, layer, q, k, v):
        size = self.pool.size
        keys, values = self.pool.data[layer]
        end = self.length + len(q)
        assert end <= len(self.blocks) * size
        positions = torch.arange(self.length, end, device=q.device)
        physical = self.table[positions // size]
        keys[physical, positions % size] = k
        values[physical, positions % size] = v
        if self.pool.kernel:
            from .kernel import paged_attention
            return paged_attention(q, keys, values, self.table, self.length)
        positions = torch.arange(end, device=q.device)
        physical = self.table[positions // size]
        return attention(q, keys[physical, positions % size], values[physical, positions % size], self.length)
