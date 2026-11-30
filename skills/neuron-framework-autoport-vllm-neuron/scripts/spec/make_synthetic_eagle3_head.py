#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Write a random-init EAGLE3 draft head for a target that has no published one.

The head is in the speculators format (``Eagle3DraftModel``), so
vLLM rewrites it to the generic Llama Eagle3 draft. It matches the target's
hidden size and vocab, and its head counts divide the given TP (raised for
targets that replicate heads). Its proposals are noise: nearly every draft
token is rejected (acceptance length about 1.0). Use it only to check the
target side of eagle3 (verify graph, return arity, s1 fallback, rejected-slot
overwrite); see the skill's references/speculative-decoding.md section 4.3.

Usage:
    python make_synthetic_eagle3_head.py --target /path/to/target_ckpt --out /tmp/head
"""

import argparse
import json
import os

import torch
from safetensors.torch import save_file


def _text_config(cfg: dict) -> dict:
    """Return the decoder config (multimodal checkpoints nest it under text_config)."""
    return cfg.get("text_config") or cfg


def _round_up(x: int, m: int) -> int:
    return (x + m - 1) // m * m


def build(target: str, out: str, tp: int, draft_vocab: int, seed: int) -> dict:
    with open(os.path.join(target, "config.json")) as f:
        tcfg = _text_config(json.load(f))
    hidden = tcfg["hidden_size"]
    vocab = tcfg["vocab_size"]
    layers = tcfg["num_hidden_layers"]
    heads = tcfg.get("num_attention_heads") or hidden // 128
    head_dim = tcfg.get("head_dim") or hidden // heads
    kv_heads = tcfg.get("num_key_value_heads") or heads
    # MLA, wide heads (> 128: some decode kernels cap head_dim at 128) or odd
    # widths: use a plain 128-wide GQA layer that still shards at tp.
    if head_dim > 128 or heads * head_dim > 4 * hidden:
        head_dim = 128
        heads = _round_up(max(hidden // head_dim, tp), tp)
        kv_heads = max(1, min(heads, tp))
    # vLLM checks the draft config at the target TP: q heads must divide by it.
    # Targets that replicate heads (TP > heads) get a head count that does.
    if heads % tp:
        heads = _round_up(heads, tp)
    # KV heads must divide the q heads and shard (or replicate) at tp; 1 always does.
    kv_heads = max(
        d for d in range(1, min(kv_heads, heads) + 1)
        if heads % d == 0 and (d % tp == 0 or tp % d == 0)
    )
    inter = _round_up(2 * hidden, 128 * tp)
    dv = min(draft_vocab, vocab)
    aux = [2, layers // 2, layers - 3]

    g = torch.Generator().manual_seed(seed)

    def rnd(*shape):
        return (torch.randn(*shape, generator=g) * 0.02).to(torch.bfloat16)

    q, kv = heads * head_dim, kv_heads * head_dim
    tensors = {
        "embed_tokens.weight": rnd(vocab, hidden),
        "fc.weight": rnd(hidden, 3 * hidden),
        "layers.0.hidden_norm.weight": torch.ones(hidden, dtype=torch.bfloat16),
        "layers.0.input_layernorm.weight": torch.ones(hidden, dtype=torch.bfloat16),
        "layers.0.post_attention_layernorm.weight": torch.ones(
            hidden, dtype=torch.bfloat16
        ),
        "layers.0.self_attn.q_proj.weight": rnd(q, 2 * hidden),
        "layers.0.self_attn.k_proj.weight": rnd(kv, 2 * hidden),
        "layers.0.self_attn.v_proj.weight": rnd(kv, 2 * hidden),
        "layers.0.self_attn.o_proj.weight": rnd(hidden, q),
        "layers.0.mlp.gate_proj.weight": rnd(inter, hidden),
        "layers.0.mlp.up_proj.weight": rnd(inter, hidden),
        "layers.0.mlp.down_proj.weight": rnd(hidden, inter),
        "norm.weight": torch.ones(hidden, dtype=torch.bfloat16),
        "lm_head.weight": rnd(dv, hidden),
        # Draft id i maps to target id i + d2t[i]: the first dv target ids.
        "d2t": torch.zeros(dv, dtype=torch.int64),
        "t2d": torch.arange(vocab) < dv,
    }
    config = {
        "architectures": ["Eagle3DraftModel"],
        "draft_vocab_size": dv,
        "dtype": "bfloat16",
        "eagle_aux_hidden_state_layer_ids": aux,
        "embed_requires_grad": False,
        "norm_before_fc": False,
        "norm_before_residual": True,
        "speculators_config": {
            "algorithm": "eagle3",
            "default_proposal_method": "greedy",
            "proposal_methods": [
                {
                    "accept_tolerance": 0.0,
                    "proposal_type": "greedy",
                    "speculative_tokens": 3,
                    "verifier_accept_k": 1,
                }
            ],
            "verifier": {"architectures": [], "name_or_path": target},
        },
        "speculators_model_type": "eagle3",
        "speculators_version": "0.5.0.dev27",
        "target_hidden_size": None,
        "tie_word_embeddings": False,
        "transformer_layer_config": {
            "attention_bias": False,
            "attention_dropout": 0.0,
            "head_dim": head_dim,
            "hidden_act": "silu",
            "hidden_size": hidden,
            "intermediate_size": inter,
            "max_position_embeddings": tcfg.get("max_position_embeddings", 32768),
            "mlp_bias": False,
            "model_type": "llama",
            "num_attention_heads": heads,
            "num_hidden_layers": 1,
            "num_key_value_heads": kv_heads,
            "rms_norm_eps": tcfg.get("rms_norm_eps", 1e-6),
            "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
            "tie_word_embeddings": False,
            "vocab_size": vocab,
        },
        "synthetic_head": {"seed": seed, "note": "random init; acceptance ~1.0"},
    }
    os.makedirs(out, exist_ok=True)
    save_file(tensors, os.path.join(out, "model.safetensors"))
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(config, f, indent=1)
    return config


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--target", required=True, help="target checkpoint dir")
    p.add_argument("--out", required=True, help="output dir for the head")
    p.add_argument(
        "--tp", type=int, default=8, help="largest TP the head must shard at"
    )
    p.add_argument("--draft-vocab", type=int, default=32000)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    cfg = build(a.target, a.out, a.tp, a.draft_vocab, a.seed)
    layer = cfg["transformer_layer_config"]
    print(
        f"wrote {a.out}: hidden {layer['hidden_size']} heads "
        f"{layer['num_attention_heads']}/{layer['num_key_value_heads']}x"
        f"{layer['head_dim']} vocab {layer['vocab_size']} draft_vocab "
        f"{cfg['draft_vocab_size']} aux {cfg['eagle_aux_hidden_state_layer_ids']}"
    )


if __name__ == "__main__":
    main()
