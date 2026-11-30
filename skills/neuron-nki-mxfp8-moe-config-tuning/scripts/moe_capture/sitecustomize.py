# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture torchtitan-neuron's MXFP8 MoE kernel calls, with no framework change.

Put this directory first on PYTHONPATH and set ``KCT_MOE_DUMP=<file.jsonl>``. Every process
that imports ``torchtitan_neuron.models.common.nki_mxfp8_utils`` then wraps the module's
``wrapped_fwd`` / ``wrapped_bwd`` (the nkilib MoE kernels its ops call). Each kernel call
appends one JSON line from rank 0: the NTT op it ran under (``mxfp8_moe_fwd`` /
``mxfp8_moe_bwd`` / the ``_prequantized`` siblings), every tensor argument's shape and dtype,
and the scalar arguments (block size, quant scheme, routed, num_static_block, activation, ...),
read from the op's own frame. ``kct.py manifest`` turns the file into sites.

``KCT_MOE_ROUTING_DUMP=<file.jsonl>`` appends, from rank 0 after every ``forward_backward_step``,
each MoE layer's per-expert token counts for that step (the difference of its
``tokens_per_expert_E`` buffer, which the model's forward accumulates, AC recomputes included).
``moe_routing.py counts`` turns them into the replay's routing.

``KCT_MOE_ROUTING_STEPS=N`` limits the routing dump to steps 1..N (no per-step sync after them).

``KCT_MOE_TUNING_PATH=<json>`` additionally makes the experts converter default to that
tuning file (``NeuronMXFP8GroupedExpertsConverter.Config.tuning_path``) when a recipe can't
pass one (e.g. a launcher builds the recipe); an explicit ``tuning_path`` still wins.

If another ``sitecustomize`` is on the path after this one, it is still imported.
"""

import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import json
import os
import sys

_TARGET = "torchtitan_neuron.models.common.nki_mxfp8_utils"
_CONVERTER = "torchtitan_neuron.components.quantization.mx_moe"
_OPS = ("mxfp8_moe_fwd", "mxfp8_moe_bwd", "mxfp8_moe_fwd_prequantized", "mxfp8_moe_bwd_prequantized")


def _rank0():
    return os.environ.get("RANK", "0") == "0" and os.environ.get("LOCAL_RANK", "0") == "0"


def _spec(v):
    shape = getattr(v, "shape", None)
    if shape is not None and hasattr(v, "dtype"):
        return {"shape": [int(s) for s in shape], "dtype": str(v.dtype).replace("torch.", "")}
    return None


def _scalar(v):
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    return v.value if hasattr(v, "value") else repr(v)


class _Dumping:
    def __init__(self, inner, path):
        self.inner, self.path = inner, path

    def __getitem__(self, grid):
        fn = self.inner[grid]
        path = self.path

        def call(*args, **kwargs):
            frame = sys._getframe(1)
            op = frame.f_code.co_name
            if op in _OPS and _rank0():
                operands, kw = {}, {}
                for name, val in frame.f_locals.items():
                    if name.startswith("_") or name in ("fwd_tuning", "bwd_tuning", "bias", "grads"):
                        continue
                    s = _spec(val)
                    if s is not None:
                        operands[name] = s
                    elif name != "tuning":
                        kw[name] = _scalar(val)
                kw["prequantized"] = op.endswith("_prequantized")
                rec = {"kernel": op.replace("_prequantized", ""), "operands": operands, "kwargs": kw,
                       "tuned": frame.f_locals.get("tuning") is not None}
                try:
                    _scripts = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                    if _scripts not in sys.path:  # appended: never shadow the training's own modules
                        sys.path.append(_scripts)
                    from plugins import moe_mxfp8 as P  # keys from the plugin's own derivation
                    rec["keys"] = P.keys_for(rec)
                except Exception as e:  # noqa: BLE001
                    rec["keys_error"] = f"{type(e).__name__}: {e}"
                with open(path, "a") as f:
                    f.write(json.dumps(rec, sort_keys=True) + "\n")
            return fn(*args, **kwargs)

        return call


def _patch_utils(mod):
    path = os.environ.get("KCT_MOE_DUMP")
    if path:
        for name in ("wrapped_fwd", "wrapped_bwd"):
            if hasattr(mod, name) and not isinstance(getattr(mod, name), _Dumping):
                setattr(mod, name, _Dumping(getattr(mod, name), path))
        if _rank0():
            print(f"[kct-moe] dumping MXFP8 MoE kernel calls to {path}", file=sys.stderr)


def _patch_converter(mod):
    path = os.environ.get("KCT_MOE_TUNING_PATH")
    scheme = os.environ.get("KCT_MOE_QUANT_SCHEME")  # recipe arbitration: force the experts' MXFP8 layout
    if not path and not scheme:
        return
    cfg = mod.NeuronMXFP8GroupedExpertsConverter.Config
    orig = cfg.__init__

    def init(self, *a, **k):
        if path:
            k.setdefault("tuning_path", path)
        if scheme:
            k["quant_scheme"] = scheme
        orig(self, *a, **k)

    cfg.__init__ = init
    if _rank0():
        print(f"[kct-moe] NeuronMXFP8GroupedExpertsConverter tuning_path={path} quant_scheme={scheme or 'recipe'}",
              file=sys.stderr)


_IN_STEP = [0]


def _expert_counts(trainer):
    out = {}
    for i, part in enumerate(getattr(trainer, "model_parts", None) or []):
        for name, mod in part.named_modules():
            t = getattr(mod, "tokens_per_expert_E", None)
            if t is not None and hasattr(t, "shape"):
                t = t.to_local() if hasattr(t, "to_local") else t
                out[f"{i}.{name}"] = t.detach().float().cpu().clone()  # a copy even when the buffer is on the CPU
    return out


def _patch_trainer(mod):
    path = os.environ.get("KCT_MOE_ROUTING_DUMP")
    # KCT_MOE_ROUTING_STEPS=N records steps 1..N only, so a long run doubles as a capture without per-step syncs later.
    limit = int(os.environ.get("KCT_MOE_ROUTING_STEPS", "0"))
    for cls in vars(mod).values():
        if not (isinstance(cls, type) and cls.__module__ == mod.__name__ and "forward_backward_step" in vars(cls)):
            continue
        orig = vars(cls)["forward_backward_step"]

        def fbs(self, *a, _orig=orig, **k):
            if _IN_STEP[0] or not _rank0() or (limit and (getattr(self, "step", 0) or 0) > limit):  # outermost call only
                return _orig(self, *a, **k)
            _IN_STEP[0] += 1
            try:
                before = _expert_counts(self)
                res = _orig(self, *a, **k)
                after = _expert_counts(self)
            finally:
                _IN_STEP[0] -= 1
            with open(path, "a") as f:
                for name, b in before.items():
                    counts = [int(round(x)) for x in (after[name] - b).tolist()]
                    f.write(json.dumps({"step": getattr(self, "step", None), "layer": name, "counts": counts}) + "\n")
            return res

        cls.forward_backward_step = fbs


_PATCHES = {_TARGET: _patch_utils, _CONVERTER: _patch_converter}
if os.environ.get("KCT_MOE_ROUTING_DUMP"):
    _PATCHES.update({"torchtitan.trainer": _patch_trainer, "torchtitan.experiments.graph_trainer.trainer": _patch_trainer})


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name not in _PATCHES:
            return None
        for f in sys.meta_path:
            if f is self or not hasattr(f, "find_spec"):
                continue
            spec = f.find_spec(name, path, target)
            if spec is not None and spec.loader is not None:
                loader, patch = spec.loader, _PATCHES[name]
                orig_exec = loader.exec_module

                def exec_module(module, _orig=orig_exec, _patch=patch):
                    _orig(module)
                    _patch(module)

                loader.exec_module = exec_module
                return spec
        return None


if any(os.environ.get(v) for v in ("KCT_MOE_DUMP", "KCT_MOE_TUNING_PATH", "KCT_MOE_QUANT_SCHEME", "KCT_MOE_ROUTING_DUMP")):
    sys.meta_path.insert(0, _Finder())

# Chain to the next sitecustomize on the path, if any.
_here = os.path.dirname(os.path.abspath(__file__))
_rest = [p for p in sys.path if os.path.abspath(p or ".") != _here]
_spec_next = importlib.machinery.PathFinder.find_spec("sitecustomize", _rest)
if _spec_next is not None and _spec_next.origin and os.path.dirname(_spec_next.origin) != _here:
    _m = importlib.util.module_from_spec(_spec_next)
    _spec_next.loader.exec_module(_m)
