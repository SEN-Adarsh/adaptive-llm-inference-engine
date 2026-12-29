"""Packed Qwen2 forward using standard checkpoint modules as weight containers."""
import argparse

import torch
from torch.nn import functional as F
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

MODELS = {
    "target": ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"),
    "draft": ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"),
}


class TinyTokenizer:
    eos_token_id = 1

    def encode(self, text, **kwargs):
        return [2 + (ord(c) - 32) % 95 for c in text]

    def decode(self, ids, **kwargs):
        return "".join(chr(i + 30) for i in ids if 2 <= i < 97)


def rope_base(config):
    """Read RoPE base across Transformers config schema versions."""
    theta = getattr(config, "rope_theta", None)
    if theta is not None:
        return theta
    return getattr(config, "rope_parameters", {}).get("rope_theta", 10000.0)


def load(role="target", real=False, device="cpu"):
    if real:
        name, revision = MODELS[role]
        tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
        dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else (
            torch.float16 if device == "cuda" else torch.float32)
        model = Qwen2ForCausalLM.from_pretrained(name, revision=revision, torch_dtype=dtype,
                                                 attn_implementation="eager")
    else:
        tokenizer = TinyTokenizer()
        with torch.random.fork_rng():
            torch.manual_seed(17 if role == "target" else 23)
            config = Qwen2Config(vocab_size=97, hidden_size=32, intermediate_size=64,
                                 num_attention_heads=4, num_key_value_heads=2,
                                 num_hidden_layers=2 if role == "target" else 1,
                                 max_position_embeddings=4096, eos_token_id=1, bos_token_id=0)
            config._attn_implementation = "eager"
            model = Qwen2ForCausalLM(config)
    return Runner(model.eval().to(device), tokenizer), tokenizer


def attention(q, k, v, start):
    query_pos = torch.arange(q.shape[0], device=q.device) + start
    groups = q.shape[1] // k.shape[1]
    query = q.transpose(0, 1)
    keys = k.repeat_interleave(groups, 1).transpose(0, 1)
    values = v.repeat_interleave(groups, 1).transpose(0, 1)
    scores = torch.matmul(query, keys.transpose(1, 2)) * (q.shape[-1] ** -0.5)
    key_pos = torch.arange(k.shape[0], device=q.device)
    scores = scores.masked_fill(
        key_pos[None, None, :] > query_pos[None, :, None], torch.finfo(scores.dtype).min
    )
    # Match the checkpoint's eager attention: softmax accumulates in FP32,
    # then probabilities are rounded to the model dtype before multiplying V.
    probs = torch.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
    return torch.matmul(probs, values).transpose(0, 1)


class Contiguous:
    def __init__(self):
        self.length = 0
        self.layers = {}

    def attend(self, layer, q, k, v):
        if self.length:
            old_k, old_v = self.layers[layer]
            k = torch.cat((old_k[:self.length], k))
            v = torch.cat((old_v[:self.length], v))
        self.layers[layer] = k, v
        return attention(q, k, v, self.length)


class Runner:
    def __init__(self, model, tokenizer):
        self.model = model
        self.device = model.device
        self.config = c = model.config
        self.dim = c.hidden_size // c.num_attention_heads
        rope_theta = rope_base(c)
        self.freq = 1 / (rope_theta ** (torch.arange(0, self.dim, 2, device=self.device).float() / self.dim))
        self.valid_vocab = len(tokenizer) if hasattr(tokenizer, "__len__") else c.vocab_size
        eos = model.generation_config.eos_token_id
        self.stop = set(eos if isinstance(eos, list) else [eos])

    @torch.inference_mode()
    def forward(self, rows, caches):
        """Project all scheduled tokens together, attending only within each row."""
        sizes = [len(row) for row in rows]
        ids = torch.tensor([i for row in rows for i in row], device=self.device)
        positions = torch.cat([torch.arange(c.length, c.length + n, device=self.device)
                               for c, n in zip(caches, sizes, strict=True)])
        core = self.model.model
        h = core.embed_tokens(ids)
        angles = torch.outer(positions.float(), self.freq).repeat(1, 2)[:, None, :]
        cos, sin = angles.cos().to(h.dtype), angles.sin().to(h.dtype)

        def rotary(x):
            first, second = x.chunk(2, dim=-1)
            return x * cos + torch.cat((-second, first), -1) * sin

        for index, layer in enumerate(core.layers):
            norm = layer.input_layernorm(h)
            a = layer.self_attn
            q = rotary(a.q_proj(norm).reshape(len(ids), -1, self.dim))
            k = rotary(a.k_proj(norm).reshape(len(ids), -1, self.dim))
            v = a.v_proj(norm).reshape(len(ids), -1, self.dim)
            parts = [cache.attend(index, qi, ki, vi) for cache, qi, ki, vi in
                     zip(caches, q.split(sizes), k.split(sizes), v.split(sizes), strict=True)]
            h = h + a.o_proj(torch.cat(parts).reshape(len(ids), -1))
            x = layer.post_attention_layernorm(h)
            mlp = layer.mlp
            h = h + mlp.down_proj(F.silu(mlp.gate_proj(x)) * mlp.up_proj(x))
        for cache, size in zip(caches, sizes):
            cache.length += size
        return self.model.lm_head(core.norm(h))[..., :self.valid_vocab].split(sizes)


def serial(runner, ids, cap):
    cache = Contiguous()
    output = []
    row = ids
    for _ in range(cap):
        token = runner.forward([row], [cache])[0][-1].argmax().item()
        output.append(token)
        if token in runner.stop:
            break
        row = [token]
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("prompt")
    parser.add_argument("--max-tokens", type=int, default=12)
    args = parser.parse_args()
    runner, tok = load()
    result = serial(runner, tok.encode(args.prompt), args.max_tokens)
    print(result, tok.decode(result))
