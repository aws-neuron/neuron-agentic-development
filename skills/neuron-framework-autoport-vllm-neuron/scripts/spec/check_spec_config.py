#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build vLLM's speculative config for a target on CPU, before writing any spec code.

vLLM validates the draft config at the target's TP (head divisibility, per-layer
config conversion, vocab), rewrites MTP method names and picks the draft
architecture. Running that here, with the real checkpoint config and TP and no
weights or devices, finds vLLM-side blockers in Step 1j instead of at the first
device run. See the skill's references/speculative-decoding.md section 1.

"ok": true means vLLM accepts the config, not that the port can speculate: the
feasibility rules (F1 MRv1, F2 recurrent state, F8 head tensors) are separate checks.
`--target`/`--draft` may be local dirs or HF ids; an HF id downloads config files
into HF_HOME (set it inside your work area) and runs remote config code only
with --trust-remote-code.

Usage:
    python check_spec_config.py --target <ckpt> --method eagle3 --draft <head> --tp 8
    python check_spec_config.py --target <ckpt> --method mtp --tp 128 --json-out r.json
"""

import argparse
import json


def check(
    target: str, method: str, draft: str | None, tp: int, k: int, remote: bool
) -> dict:
    from vllm.config import ModelConfig, ParallelConfig, SpeculativeConfig

    model_config = ModelConfig(model=target, trust_remote_code=remote, dtype="bfloat16")
    parallel = ParallelConfig(tensor_parallel_size=tp)
    spec = SpeculativeConfig(
        method=method,
        model=draft,
        num_speculative_tokens=k,
        target_model_config=model_config,
        target_parallel_config=parallel,
    )
    dmc = spec.draft_model_config
    hf = getattr(dmc, "hf_text_config", None) or dmc.hf_config
    return {
        "method": spec.method,
        "draft_architecture": getattr(dmc, "architecture", None)
        or (getattr(dmc.hf_config, "architectures", None) or [None])[0],
        "draft_hidden_size": getattr(hf, "hidden_size", None),
        "draft_num_attention_heads": getattr(hf, "num_attention_heads", None),
        "draft_num_key_value_heads": getattr(hf, "num_key_value_heads", None),
        "draft_vocab_size": getattr(hf, "draft_vocab_size", None)
        or getattr(hf, "vocab_size", None),
        "n_predict": getattr(dmc.hf_config, "n_predict", None)
        or getattr(hf, "n_predict", None),
        "aux_layer_ids": getattr(hf, "eagle_aux_hidden_state_layer_ids", None)
        or (getattr(hf, "eagle_config", None) or {}).get(
            "eagle_aux_hidden_state_layer_ids"
        ),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--target", required=True)
    p.add_argument("--method", required=True)
    p.add_argument("--draft", default=None)
    p.add_argument("--tp", type=int, required=True)
    p.add_argument("-k", type=int, default=3)
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--json-out", help="also write the result here (logs share stdout)")
    a = p.parse_args()
    try:
        out = {"ok": True, **check(
            a.target, a.method, a.draft, a.tp, a.k, a.trust_remote_code
        )}
    except Exception as e:  # report vLLM's own rejection verbatim
        out = {"ok": False, "error": f"{type(e).__name__}: {e}"}
    text = json.dumps(out, indent=1)
    print(text)
    if a.json_out:
        with open(a.json_out, "w") as f:
            f.write(text + "\n")
    raise SystemExit(0 if out["ok"] else 1)


if __name__ == "__main__":
    main()
