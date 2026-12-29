"""Inspect pinned tokenizer artifacts independently of GPU or weight availability."""
import argparse
import hashlib
import json
from pathlib import Path

from transformers import AutoConfig, AutoTokenizer, GenerationConfig

from adaptive_engine.model import MODELS


def inspect():
    samples = ["A comma, a newline\nand café.", "你好 👋", "A repeated prefix " * 32]
    records, tokenizers = {}, []
    for role,(repo,revision) in MODELS.items():
        tok = AutoTokenizer.from_pretrained(repo,revision=revision)
        config = AutoConfig.from_pretrained(repo,revision=revision)
        generation = GenerationConfig.from_pretrained(repo,revision=revision)
        vocab = tok.get_vocab()
        ids = set(vocab.values())
        if ids != set(range(len(ids))) or len(ids) > config.vocab_size:
            raise ValueError(f"{role} requires an explicit valid-ID mask")
        tokenizers.append(tok)
        records[role] = dict(revision=revision, vocab_sha256=hashlib.sha256(json.dumps(
            vocab, sort_keys=True,ensure_ascii=True).encode()).hexdigest(),
            usable_ids=len(ids),output_rows=config.vocab_size,stop=generation.eos_token_id,
            kv_bytes_per_token_half=2*config.num_hidden_layers*config.num_key_value_heads*
            (config.hidden_size//config.num_attention_heads)*2)
    a,b = tokenizers
    if (a.get_vocab()!=b.get_vocab() or a.special_tokens_map!=b.special_tokens_map
        or a.chat_template!=b.chat_template or records["target"]["stop"]!=records["draft"]["stop"]):
        raise ValueError("incompatible tokenizers or stop rules")
    for s in samples:
        if a.encode(s)!=b.encode(s) or a.decode(a.encode(s))!=b.decode(b.encode(s)):
            raise ValueError("incompatible tokenization")
    return records


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",required=True,type=Path)
    args=p.parse_args()
    args.out.parent.mkdir(exist_ok=True,parents=True)
    args.out.write_text(json.dumps(inspect(),indent=2))
