#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Make a published EAGLE3 head loadable by the Neuron EAGLE3 draft loader.

SpecForge heads (``"architectures": ["LlamaForCausalLMEagle3"]``, most community
heads) differ from what the Neuron EAGLE3 loader accepts in two ways:

1. The architecture name. vLLM keeps ``LlamaForCausalLMEagle3``; the Neuron
   proposer prefixes ``Eagle3`` and looks up ``Eagle3LlamaForCausalLMEagle3``,
   which is not registered. The registry name is ``Eagle3LlamaForCausalLM``.
2. No ``embed_tokens.weight``. SpecForge freezes the target embedding and does
   not save it; the Neuron draft loads its own embedding with strict=True.

``loadable_head`` writes a head directory without these two traits: the config
names the registry architecture, the original safetensors are symlinked, and
``embed_tokens.safetensors`` holds the target's embedding. The draft weights do
not change. It returns the original directory when the head needs neither fix.
See the skill's references/speculative-decoding.md section 4.2.

``--check`` (rule F8) lists head tensors the Neuron draft loader maps to nothing and
truthy config flags its ``LlamaConfig`` does not implement (TorchSpec ``fc_norm`` /
``norm_output``): both are dropped silently at load.

Usage:
    python adapt_eagle3_head.py --head <head_dir> --target <target_ckpt> --out <dir>
    python adapt_eagle3_head.py --head <head_dir> --check --tree <vllm-neuron tree>
"""

import argparse
import json
import os
import re

from safetensors import safe_open

EMBED_KEY = "embed_tokens.weight"
EMBED_FILE = "embed_tokens.safetensors"
PREFIX = "Eagle3"


def _config(path: str) -> dict:
    with open(os.path.join(path, "config.json")) as f:
        return json.load(f)


def _st_files(path: str) -> list[str]:
    return sorted(f for f in os.listdir(path) if f.endswith(".safetensors"))


def _keys(path: str) -> set[str]:
    keys: set[str] = set()
    for name in _st_files(path):
        with safe_open(os.path.join(path, name), framework="pt") as f:
            keys.update(f.keys())
    return keys


def registry_architecture(arch: str) -> str:
    """Return the Neuron registry name of an EAGLE3 draft architecture.

    >>> registry_architecture("LlamaForCausalLMEagle3")
    'Eagle3LlamaForCausalLM'
    """
    if arch.startswith(PREFIX):
        return arch
    return PREFIX + arch.removesuffix(PREFIX)


def reasons(head: str) -> list[str]:
    """Return why the Neuron draft loader cannot load ``head`` as is."""
    out = []
    archs = _config(head).get("architectures") or []
    if any(not a.startswith(PREFIX) and a.endswith(PREFIX) for a in archs):
        out.append(f"architecture {archs} has a trailing {PREFIX}")
    if EMBED_KEY not in _keys(head):
        out.append(f"no {EMBED_KEY}: the head shares the target embedding")
    return out


def _target_embedding(target: str):
    """Return the target's input embedding (text model of a multimodal one)."""
    index = os.path.join(target, "model.safetensors.index.json")
    if os.path.isfile(index):
        with open(index) as f:
            wmap = json.load(f)["weight_map"]
    else:
        wmap = {}
        for name in _st_files(target):
            with safe_open(os.path.join(target, name), framework="pt") as f:
                wmap.update({k: name for k in f.keys()})
    cands = [
        k for k in wmap
        if k.endswith(EMBED_KEY) and "vision" not in k and "mtp" not in k
    ]
    if not cands:
        raise KeyError(f"{target} has no *{EMBED_KEY}; pass the full checkpoint")
    key = min(cands, key=len)  # model.embed_tokens over deeper copies
    with safe_open(os.path.join(target, wmap[key]), framework="pt") as f:
        return f.get_tensor(key)


def loadable_head(head: str, target: str, out: str) -> str:
    """Return ``head`` if loadable as is, else an adapted copy in ``out``."""
    if not reasons(head):
        return head
    from safetensors.torch import save_file

    os.makedirs(out, exist_ok=True)
    # A reused `out` must not pair this config with an earlier head's weights.
    for name in os.listdir(out):
        path = os.path.join(out, name)
        if os.path.islink(path) or name in (EMBED_FILE, "config.json"):
            os.remove(path)
    if _st_files(out):
        raise ValueError(f"{out} holds weights this adapter did not write")
    cfg = _config(head)
    cfg["architectures"] = [
        registry_architecture(a) for a in cfg.get("architectures") or []
    ]
    for name in _st_files(head):
        os.symlink(os.path.abspath(os.path.join(head, name)), os.path.join(out, name))
    if EMBED_KEY not in _keys(head):
        embed = _target_embedding(target).contiguous()
        vocab = cfg.get("vocab_size") or cfg.get("transformer_layer_config", {}).get(
            "vocab_size"
        )
        if vocab is not None and embed.shape[0] != vocab:
            raise ValueError(
                f"target embedding has {embed.shape[0]} rows, head vocab {vocab}"
            )
        save_file({EMBED_KEY: embed}, os.path.join(out, EMBED_FILE))
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    return out


# Tensor names the Eagle3 draft loader maps
# (_build_eagle3_weight_mappings in vllm_neuron/model/llama3/eagle3_model.py).
_LAYER = (
    r"(midlayer|layers\.0)\.(self_attn\.[qkvo]_proj\.weight|"
    r"mlp\.(gate|up|down)_proj\.weight|input_layernorm\.weight|"
    r"post_attention_layernorm\.weight|hidden_norm\.weight)"
)
_MAPPED = re.compile(
    r"^(model\.)?(embed_tokens\.weight|norm\.weight|fc\.weight|input_norm\.weight|"
    r"lm_head\.weight|d2t|t2d|" + _LAYER + r")$"
)


def _tree_config_fields(tree: str) -> set[str]:
    path = os.path.join(tree, "vllm_neuron/model/llama3/config.py")
    with open(path) as f:
        return set(re.findall(r"^    (\w+): ", f.read(), flags=re.M))


def check(head: str, tree: str) -> list[str]:
    """Return F8 problems: unmapped tensors and unimplemented config flags."""
    problems = [
        f"unmapped tensor {k}" for k in sorted(_keys(head)) if not _MAPPED.match(k)
    ]
    cfg = _config(head)
    fields = _tree_config_fields(tree)
    for key, val in cfg.items():
        if isinstance(val, bool) and val and key not in fields and key not in (
            "tie_word_embeddings", "embed_requires_grad", "use_cache"
        ):
            problems.append(f"config flag {key}=true is not a LlamaConfig field")
    return problems


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--head", required=True)
    p.add_argument("--target")
    p.add_argument("--out")
    p.add_argument("--check", action="store_true", help="rule F8 only")
    p.add_argument("--tree", help="vllm-neuron tree, for --check")
    a = p.parse_args()
    if a.check:
        problems = check(a.head, a.tree)
        ok = "F8 pass: every tensor and flag mapped"
        print("\n".join(problems) if problems else ok)
        raise SystemExit(1 if problems else 0)
    if not (a.target and a.out):
        p.error("--target and --out are required unless --check")
    why = reasons(a.head)
    print("needs adapting:" if why else "loadable as is", "; ".join(why))
    print(loadable_head(a.head, a.target, a.out))


if __name__ == "__main__":
    main()
