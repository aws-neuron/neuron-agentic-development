# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""kct plugin: nkilib's MXFP8 MoE kernels as torchtitan-neuron calls them.

A site is one kernel call the training run makes: NTT's ``mxfp8_moe_fwd`` (the forward,
gate/up + down) or ``mxfp8_moe_bwd`` (the backward, phases 1-4), captured by
``moe_capture/sitecustomize.py``. Its phase keys are

    moe:<shape>:fwd:gate_up@<rows>   moe:<shape>:fwd:down@<rows>   moe:<shape>:fwd:wide
    moe:<shape>:bwd:phase1@<rows> ... moe:<shape>:bwd:phase4@<rows>   moe:<shape>:bwd:wide

where <rows> is a block size the call runs (the block size, plus the shortened tail sizes a
dense call can run) and ``wide`` holds the kernel-wide knobs (transpose modes, ...). An entry
is the JSON object the framework's tuning file takes for that phase and block size
(``TUNABLE_MATMUL_FIELDS``) or for the kernel-wide fields; ``None`` keeps the kernel's choice.
``framework_json`` turns a ``{key: entry}`` map into the NTT tuning JSON
(``NeuronMXFP8GroupedExpertsConverter.Config.tuning_path``).

Jobs replay the exact op on device with ``tuning=<that JSON's canonical text>``, i.e. NTT's own
``read_tuning`` -> ``parse_tuning`` -> ``_fwd_config`` / ``_bwd_config`` path, and the plugin
checks that every set knob reached the kernel config (``hits``). Timing is done by
neuron-explorer on the kernel NEFF, fed the site's real operands (``TIMING = None``): the kernel
takes block tables, so a NEFF can't be replayed on generated inputs. ``time_call`` is the
optional wall-clock path (``TIMING = "worker"``, a device sync around each warm execution); it is
off by default because wall-clock includes the output allocations.

Routed kernels unroll every block (ceil(T*top_k/B) + E of them), so the exact 30B-class backward
compiles for 20-30 min. ``proxy_site`` gives a screening copy with E/s experts and T/s tokens:
the same rows per expert, so each block does the same work, with ~s x fewer blocks to compile.
Screening stages run on the proxy, finals on the exact call (kct.py).
"""

import functools
import hashlib
import itertools
import json
import math
import os
import sys
import time

KERNELS = ("mxfp8_moe_fwd", "mxfp8_moe_bwd")
# Jobs are timed by neuron-explorer from the kernel NEFF, fed the site's real operands (``ifmaps``):
# the kernels read block tables and receive counts, so generated inputs would time a different
# kernel. Wall-clock timing of the op is off by its output allocations (dense 235B backward:
# 5.4-8.1 ms wall vs 4.31 ms on device).
TIMING = None
DIRECTION = {"mxfp8_moe_fwd": "fwd", "mxfp8_moe_bwd": "bwd"}
SECTION = {"fwd": "forward", "bwd": "backward"}
PHASES = {"fwd": ("gate_up", "down"), "bwd": ("phase1", "phase2", "phase3", "phase4")}

TILE_FIELDS = ("tile_m", "tile_k", "tile_n", "TILES_IN_BLOCK_M", "TILES_IN_BLOCK_N", "TILES_IN_BLOCK_K",
               "TILES_IN_LOAD_M", "TILES_IN_LOAD_N")
FIELDS = {
    "tile_m": "rows per M tile (128; phases 1/2 and the forward: token tiles, 128 only)",
    "tile_k": "K tile: 128, 256 or 512",
    "tile_n": "N tile: even, a multiple of 8, <= 512",
    "TILES_IN_BLOCK_M": "M tiles per block (a multiple of TILES_IN_LOAD_M)",
    "TILES_IN_BLOCK_N": "N tiles per block (a multiple of TILES_IN_LOAD_N)",
    "TILES_IN_BLOCK_K": "K tiles per block (clamped to the phase's K tiles)",
    "TILES_IN_LOAD_M": "M tiles per load; unset means 1, so always set it",
    "TILES_IN_LOAD_N": "N tiles per load; unset means 1, so always set it",
    "TILES_IN_LOAD_K": "1x32 forward only: K tiles per load group (a proper divisor of TILES_IN_BLOCK_K)",
    "spill_reload": "bool (default on); acts with more than one M or N block",
    "enable_scale_packing": "bool (default on)",
    "psum_copy_in_ratio": "[0, 1]; acts only when the phase accumulates several K blocks",
    "strided_copy_swizzle_1x32_ratio": "[0, 1]; 1x32 backward K-by-F weight loads (phases 1/2; 3/4 dense)",
}
# Kernel-wide knobs that act, by (direction, routed). Routed 1x32 rejects fast_dma_transpose and
# reuse_spilled_weights, fails pe_transpose_only at trace, and ignores the swizzle modes.
# "pe" (default: PE transposes in the K-by-F loader), "dgt" (DMA gather-transpose), "dgt_fast" (direct 4-D AP; usable on
# trn3 with a recent nkilib and runtime)
_T_SWIZZLES = {n: [None, "dgt", "dgt_fast"] for n in ("d_gate_up_t_swizzle_mode", "hidden_states_t_swizzle_mode",
                                                       "output_grad_t_swizzle_mode", "scaled_intermediate_t_swizzle_mode")}
_WIDE_ALL = {
    # routed: the *_t swizzles act in recent nkilib (phases 3/4 read [B, F] K-by-F through the PE loaders unless "dgt");
    # the transpose modes then act only on the transpose a "dgt" swizzle brings back.
    ("bwd", True): {"phase3_transpose_mode": ["nc", "dma"], "phase4_transpose_mode": ["nc", "dma"], **_T_SWIZZLES},
    ("bwd", False): {"phase3_transpose_mode": ["nc", "dma"], "phase4_transpose_mode": ["nc", "dma"],
                     "fast_dma_transpose": [True, False], "pe_transpose_only": [False, True], **_T_SWIZZLES},
    ("fwd", True): {},
    ("fwd", False): {"fast_dma_transpose": [True, False], "reuse_spilled_weights": [True, False]},
}


def _tuning_fields(direction):
    """Kernel-wide fields this torchtitan-neuron's tuning JSON accepts (None: can't tell, keep all)."""
    try:
        from dataclasses import fields as _f
        U = _ntt()
        cls = U.MXFP8MoEFwdTuning if direction == "fwd" else U.MXFP8MoEBwdTuning
        return {f.name for f in _f(cls)}
    except Exception:  # noqa: BLE001
        return None


class _Wide(dict):
    """WIDE[(direction, routed)]: the kernel-wide knobs that act, filtered to the ones NTT parses."""

    def __getitem__(self, k):
        knobs = _WIDE_ALL[k]
        ok = _tuning_fields(k[0])
        return {n: v for n, v in knobs.items() if ok is None or n in ok}

    def get(self, k, default=None):
        return self[k] if k in _WIDE_ALL else default


WIDE = _Wide(_WIDE_ALL)
STOCK_TILINGS = 16
NEIGHBOR_CAP = 24
TOP = 3
PROXY_SCALE = 8          # proxy: E/8 experts, T/8 tokens (same rows per expert)
PROXY_MIN_EXPERTS = 8
# correctness: vs the kernel's own default-config output (tight) and the fp32 CPU reference
COS_VS_DEFAULT = 0.9995
REL_VS_DEFAULT = 0.02
REF_SLACK = 1.25


# ----------------------------------------------------------------------------------------------
# sites and keys
# ----------------------------------------------------------------------------------------------
def _experts_ef(site):
    """(E, F): from the bf16 weights, or from NTT's pre-quantized encodings (``quantize_experts``):
    forward down_data [E, F/4, D*4], backward down_data [E, D/4, F*4]."""
    op = site["operands"]
    if "gate_up_EFGD" in op:
        return tuple(op["gate_up_EFGD"]["shape"][:2])
    E, a, b = op["down_data"]["shape"]
    return E, (a * 4 if site["kernel"] == "mxfp8_moe_fwd" else b // 4)


def _dims(site):
    op, kw = site["operands"], site["kwargs"]
    T, D = op["x_TD"]["shape"]
    E, F = _experts_ef(site)
    B, routed = kw["block_size"], bool(kw["routed"])
    if routed:
        N = op["block_to_expert"]["shape"][0]
        top_k = kw.get("top_k")
        if top_k is None:  # routed tables: N = ceil(T * min(top_k, E) / B) + E
            top_k = next((k for k in range(1, E + 1) if -(-T * k // B) + E == N), None)
        valid = None  # routed live rows come from the block tables (_inputs)
    else:  # dense (neuron_ep): one expert over a receive buffer of T rows = N whole blocks
        N, top_k = T // B, None
        nst = kw.get("num_static_block")
        # the receive count replayed: the site's, else a balanced load (the static blocks), else every row
        valid = kw.get("valid_rows") or ((nst * B) if (nst and op.get("num_valid_tokens")) else None)
    return dict(T=T, D=D, E=E, F=F, N=N, B=B, routed=routed, scheme=kw["quant_scheme"], top_k=top_k,
                nst=kw.get("num_static_block"), valid=valid)


def shape_tag(site):
    d = _dims(site)
    return (f"{'routed' if d['routed'] else 'dense'}-{d['scheme']}-T{d['T']}-D{d['D']}-F{d['F']}-E{d['E']}"
            f"-N{d['N']}-B{d['B']}" + ("-pq" if site["kwargs"].get("prequantized") else ""))


def _tag_dims(tag):
    """The dims a key's shape tag carries (``shape_tag``), for code that has a key but no site."""
    kind, scheme, *rest = tag.split("-")
    v = {p[0]: int(p[1:]) for p in rest if p[:1] in tuple("TDFENB") and p[1:].isdigit()}
    return dict(routed=kind == "routed", scheme=scheme, T=v["T"], D=v["D"], F=v["F"], E=v["E"], N=v["N"], B=v["B"])


def row_sizes(site):
    """Block sizes the call runs at its replayed receive count: the block size, plus the
    shortened last block a dense call's dynamic loop runs when the count isn't whole blocks."""
    d = _dims(site)
    sizes = [d["B"]]
    if not d["routed"] and d["valid"] and d["valid"] % d["B"]:
        sizes.append(d["valid"] % d["B"])
    return sizes


def tail_sizes(site):
    """Every tail size a dense call can run (nkilib's tail_sizes_for), for `expand_site`."""
    d = _dims(site)
    if d["routed"] or not site["operands"].get("num_valid_tokens"):
        return []
    try:
        from nkilib.experimental.mxfp_utils.mxfp8_utils._dyn_blocks import tail_sizes_for
        return [r for r in tail_sizes_for(d["B"]) if r < d["B"]]
    except Exception as e:  # noqa: BLE001
        print(f"WARNING: nkilib tail_sizes_for unavailable ({type(e).__name__}: {e}); --tails adds no tail sites",
              file=sys.stderr)
        return []


def expand_site(site, tails=True, full=True):
    """Count variants of a dense call with a dynamic block loop: the balanced count (static
    blocks only, the common case) and, per tail size, the balanced count plus one shortened
    block, so each tail's phase keys are tuned where they run. Routed calls: [site]."""
    d = _dims(site)
    if d["routed"] or not d["nst"] or not site["operands"].get("num_valid_tokens"):
        return [site]
    out = []
    counts = [0] + (tail_sizes(site) if tails else [])
    if full:  # every block of the receive buffer: an overloaded expert (e.g. an untrained router) runs all of them
        counts.append(d["T"] - d["nst"] * d["B"])
    for extra in counts:
        v = json.loads(json.dumps(site))
        v["kwargs"]["valid_rows"] = d["nst"] * d["B"] + extra
        if v["kwargs"]["valid_rows"] > d["T"]:
            continue
        v["keys"] = keys_for(v)
        out.append(v)
    return out


def keys_for(site):
    d, tag = DIRECTION[site["kernel"]], shape_tag(site)
    keys = [f"moe:{tag}:{d}:{p}@{r}" for r in row_sizes(site) for p in PHASES[d]]
    if _WIDE_ALL[(d, _dims(site)["routed"])]:  # environment-independent keys
        keys.append(f"moe:{tag}:{d}:wide")
    return keys


def parse_key(key):
    _, tag, d, rest = key.split(":")
    if rest == "wide":
        return d, "wide", None
    phase, rows = rest.split("@")
    return d, phase, int(rows)


def site_phases(site):
    return list(site["keys"])


def describe(site):
    d = _dims(site)
    kw = site["kwargs"]
    sw = _swiglu(site)
    extra = (" prequantized" if kw.get("prequantized") else "") + (
        f" routing={kw['routing']['mode']}" if kw.get("routing") else "") + (
        f" act={sw['activation']}" if sw["activation"] != "silu" else "") + (" bias" if sw["bias"] else "") + (
        " clamps=" + "/".join(str(sw[c]) for c in CLAMPS) if any(sw[c] is not None for c in CLAMPS) else "")
    return [f"{site['kernel']} {'routed' if d['routed'] else 'dense'} {d['scheme']} T={d['T']} D={d['D']} "
            f"F={d['F']} E={d['E']} blocks={d['N']}x{d['B']} static={d['nst']}{extra}"
            + (" (proxy)" if site.get("proxy_of") else "")]


def validate_site(site):
    problems = []
    if site["kernel"] not in KERNELS:
        problems.append(f"kernel {site['kernel']} not handled")
        return problems
    if not site.get("proxy_of") and list(site["keys"]) != keys_for(site):
        problems.append(f"keys {site['keys']} != re-derived {keys_for(site)}")
    if not _dims(site)["routed"] and _dims(site)["E"] != 1:
        problems.append("dense calls must have one local expert")
    if site["kwargs"].get("prequantized") and not (_dims(site)["routed"] and _dims(site)["scheme"] == "1x32"):
        problems.append("pre-quantized expert weights: NTT has a routed 1x32 path only")
    if site["kwargs"].get("routing") and not _dims(site)["routed"]:
        problems.append("a replay routing applies to routed calls only")
    act = site["kwargs"].get("activation", "silu")
    if act not in _ACTS:
        problems.append(f"activation {act!r} has no reference here (known: {sorted(_ACTS)})")
    return problems


def weight_dims(site):
    d = _dims(site)
    return (d["E"] * d["F"] * 2, d["D"])


def baseline_entry(key):
    return None


def proxy_site(site, scale=PROXY_SCALE):
    """A screening copy of a routed site: E/scale experts and T/scale tokens, so each expert
    still gets the same rows (the same per-block work) but the unrolled kernel has ~scale x fewer
    blocks. Same keys: its winners are entries for the exact call. None if not worth it."""
    d = _dims(site)
    if not d["routed"] or d["E"] // scale < PROXY_MIN_EXPERTS or d["T"] % scale:
        return None
    E, T = d["E"] // scale, d["T"] // scale
    top_k = d["top_k"]
    if not top_k:
        return None
    N = -(-T * min(top_k, E) // d["B"]) + E
    p = json.loads(json.dumps(site))
    p["operands"]["x_TD"]["shape"][0] = T
    p["operands"]["affinities_TE"]["shape"] = [T, E]
    if "grad_output_TD" in p["operands"]:
        p["operands"]["grad_output_TD"]["shape"] = [T, d["D"]]
    for name in ("gate_up_EFGD", "down_EDF", "gate_up_data", "gate_up_scales", "down_data", "down_scales"):
        if name in p["operands"]:
            p["operands"][name]["shape"][0] = E
    routing = p["kwargs"].get("routing") or {}
    if routing.get("mode") == "counts":
        p["kwargs"]["routing"] = dict(routing, counts=proxy_counts(routing["counts"], scale, T * min(top_k, E), T))
    p["operands"]["token_position_to_id"]["shape"] = [N * d["B"]]
    p["operands"]["block_to_expert"]["shape"] = [N, 1]
    if "gate_up_proj_act_checkpoint_T" in p["operands"]:
        ck = p["operands"]["gate_up_proj_act_checkpoint_T"]["shape"]
        ck[0] = N
    p["proxy_scale"] = scale
    p["kwargs"]["top_k"] = top_k
    if p["kwargs"].get("num_static_block"):  # mainline NTT: static prefix = expected live blocks; scale with E
        p["kwargs"]["num_static_block"] = max(1, round(p["kwargs"]["num_static_block"] / scale))
    return p


# ----------------------------------------------------------------------------------------------
# kernel defaults (the starting point every entry is relative to)
# ----------------------------------------------------------------------------------------------
_DEF = {}


def _nk():
    from nkilib.experimental.moe_mxfp8.bwd import config as bc
    from nkilib.experimental.moe_mxfp8.bwd.blockwise_mm_backward_mxfp8 import _phase_shapes, _resolve_phase_configs
    from nkilib.experimental.moe_mxfp8.fwd import config as fc
    from nkilib.experimental.mxfp_utils.mxfp8_utils.common_dataclasses import QuantScheme
    return bc, fc, _phase_shapes, _resolve_phase_configs, QuantScheme


def phase_default(site, key):
    """The kernel's resolved config for one phase key: dict with M/K/N and TILE_FIELDS."""
    return _phase_default(_dims(site), key)


def _phase_default(dims, key):
    d, phase, rows = parse_key(key)
    ck = (d, phase, rows, dims["D"], dims["F"], dims["scheme"], dims["routed"])
    if ck in _DEF:
        return _DEF[ck]
    bc, fc, phase_shapes, resolve, QS = _nk()
    s = QS(dims["scheme"])
    if d == "fwd":
        cfg = fc.MXFP8MOEFwdConfig(**{n: fc._default_matmul_config(s) for n in ("gate_up_config", "down_config")})
        fc._auto_generate_moe_fwd_configs(cfg, block_size=rows, H=dims["D"], I_TP=dims["F"])
    else:
        ph = {n: bc._default_matmul_config() for n in ("phase1_config", "phase2_config", "phase3_config", "phase4_config")}
        for p in ph.values():
            p.quant_scheme = s
        cfg = bc.MXFP8MOEBwdConfig(**ph)
        import inspect
        if "split_phase1_rows" in inspect.signature(phase_shapes).parameters:  # newer nkilib
            from nkilib.experimental.moe_mxfp8.bwd.bwmm_bwd_dropless_mxfp8 import _phase1_splits_block_rows
            from nkilib.experimental.moe_mxfp8.config_helpers import ExecutionMode
            mode = ExecutionMode.ROUTED_MOE if dims["routed"] else ExecutionMode.DENSE_MOE
            shapes = phase_shapes(rows, dims["D"], dims["F"], 2,
                                  _phase1_splits_block_rows(mode, s, 2, rows, dims["F"]))
        elif len(inspect.signature(phase_shapes).parameters) >= 5:  # (rows, H, I_TP, num_shards, dense)
            shapes = phase_shapes(rows, dims["D"], dims["F"], 2, not dims["routed"])
        else:  # (rows, H, I_TP, num_shards)
            shapes = phase_shapes(rows, dims["D"], dims["F"], 2)
        resolve(config=cfg, phase_shapes=shapes,
                hidden_size=dims["D"], run_with_lnc2=True)
    pc = getattr(cfg, f"{phase}_config")
    out = {f: getattr(pc, f) for f in ("M", "K", "N") + TILE_FIELDS}
    out["spill_reload"] = bool(getattr(pc, "spill_reload", True))
    out["enable_scale_packing"] = bool(getattr(pc, "enable_scale_packing", True))
    out["TILES_IN_LOAD_K"] = getattr(pc, "TILES_IN_LOAD_K", None)
    _DEF[ck] = out
    return out


# ----------------------------------------------------------------------------------------------
# dense 1x32 tail weight-layout lock
# ----------------------------------------------------------------------------------------------
# The fields of nkilib's _WEIGHT_LAYOUT_FIELDS (moe_mxfp8/_config_helpers.py) a tuning entry can set.
LAYOUT_FIELDS = ("tile_k", "tile_n", "TILES_IN_BLOCK_N", "TILES_IN_BLOCK_K", "TILES_IN_LOAD_N", "TILES_IN_LOAD_K",
                 "enable_scale_packing")


def _tail_rows(block_size):
    from nkilib.experimental.mxfp_utils.mxfp8_utils._dyn_blocks import tail_sizes_for
    return [r for r in tail_sizes_for(block_size) if r < block_size]


def _layout(dims, key, e):
    df = _phase_default(dims, key)
    return {f: (e or {}).get(f, df.get(f)) for f in LAYOUT_FIELDS}


def lock_tails(entries):
    """Dense 1x32 backward: give each phase1/phase2 tail entry the whole block's weight layout.

    A tail block in the dynamic loop reuses the whole blocks' quantized down (phase 1) / gate_up
    (phase 2) weight only under nkilib's same_weight_layout; otherwise it re-quantizes the raw
    weight with a static DMA inside the loop, which neuronx-cc rejects (NCC_IBIR251). The loop is
    compiled for every tail size whatever the receive count, so this applies to every dense site.
    Tails keep their own M blocking. Returns a new {key: entry}; other keys pass through.
    """
    groups = {}
    for key in entries:
        d, phase, _ = parse_key(key)
        tag = key.split(":")[1]
        dims = _tag_dims(tag)
        if d == "bwd" and phase in ("phase1", "phase2") and not dims["routed"] and dims["scheme"] == "1x32":
            groups[(tag, phase)] = dims
    out = dict(entries)
    for (tag, phase), dims in groups.items():
        wkey = f"moe:{tag}:bwd:{phase}@{dims['B']}"
        whole = _layout(dims, wkey, entries.get(wkey))
        for rows in _tail_rows(dims["B"]):
            tkey = f"moe:{tag}:bwd:{phase}@{rows}"
            te = out.get(tkey)
            if _layout(dims, tkey, te) == whole:
                continue
            df = _phase_default(dims, tkey)  # full entries, as the stages write them
            locked = {f: df[f] for f in TILE_FIELDS}
            locked.update({k: v for k, v in (te or {}).items()})
            for f, v in whole.items():
                if v is None:
                    locked.pop(f, None)
                else:
                    locked[f] = v
            out[tkey] = locked
    return out


def default_entry(site, key):
    d, phase, _ = parse_key(key)
    if phase == "wide":
        return {k: v[0] for k, v in WIDE[(d, _dims(site)["routed"])].items() if v[0] is not None}
    df = phase_default(site, key)
    return {f: df[f] for f in TILE_FIELDS}


def filled_defaults(site):
    return []


def entry_sig(e):
    return json.dumps(e, sort_keys=True) if e is not None else "default"


def _ceil(a, b):
    return -(-a // b)


def _divisors(n):
    return [i for i in range(1, n + 1) if n % i == 0]


def _sbuf_ok(e, df):
    """Cheap SBUF screen (the kernel's estimator, as the existing MoE sweeps use it)."""
    try:
        from nkilib.experimental.matmul_mxfp8._matmul_mxfp8_constants import (BYTES_PER_DTYPE, PRECISION_FP32,
                                                                                SBUF_LIMIT_BYTES,
                                                                                TILE_SIZE_P_MAX_LOGICAL)
        from nkilib.experimental.matmul_mxfp8.matmul_mxfp8_config import _fits_sbuf
        from nkilib.experimental.mlp_mxfp8._common_utils import L_TILE_K
    except Exception:  # noqa: BLE001  (no nkilib: let the kernel decide)
        return True
    lim = SBUF_LIMIT_BYTES / (TILE_SIZE_P_MAX_LOGICAL / L_TILE_K) * 1.5
    return _fits_sbuf(e["TILES_IN_BLOCK_M"], e["TILES_IN_BLOCK_N"], e["TILES_IN_BLOCK_K"], e["tile_m"], e["tile_n"],
                      L_TILE_K, 2, BYTES_PER_DTYPE[PRECISION_FP32], lim)


def _max_load(tile_f, cap=8):
    try:
        from nkilib.experimental.matmul_mxfp8.matmul_mxfp8_config import _max_tiles_for_dgt
        return max(1, min(cap, _max_tiles_for_dgt(tile_f)))
    except Exception:  # noqa: BLE001
        return cap


def legal(site, key, e):
    """(ok, why) for a phase entry; wide entries are checked against WIDE."""
    if e is None:
        return True, ""
    d, phase, _ = parse_key(key)
    dims = _dims(site)
    if phase == "wide":
        allowed = WIDE[(d, dims["routed"])]
        bad = [k for k in e if k not in allowed or e[k] not in allowed[k]]
        return (not bad), (f"wide knobs {bad} not allowed here" if bad else "")
    df = phase_default(site, key)
    full = {f: dict(e).get(f, df[f]) for f in TILE_FIELDS}
    tm, tk, tn = full["tile_m"], full["tile_k"], full["tile_n"]
    if tm != 128 and (d == "fwd" or phase in ("phase1", "phase2")):
        return False, "token-tile phases take tile_m=128 only"
    if tk not in (128, 256, 512):
        return False, "tile_k must be 128/256/512"
    if tn <= 0 or tn > 512 or tn % 8 or tn % 2:
        return False, "tile_n must be even, a multiple of 8, <= 512"
    fm, fk, fn = _ceil(df["M"], tm), _ceil(df["K"], tk), _ceil(df["N"], tn)
    bm, bn, bk = full["TILES_IN_BLOCK_M"], full["TILES_IN_BLOCK_N"], full["TILES_IN_BLOCK_K"]
    lm, ln = full["TILES_IN_LOAD_M"], full["TILES_IN_LOAD_N"]
    if not (1 <= bm <= fm and 1 <= bn <= fn and 1 <= bk <= fk):
        return False, f"blocks {bm}x{bn}x{bk} exceed tiles {fm}x{fn}x{fk}"
    if bm % lm or bn % ln:
        return False, "TILES_IN_BLOCK_* must be multiples of TILES_IN_LOAD_*"
    if lm > _max_load(tm) or ln > _max_load(tn):
        return False, "load tiles exceed the DGT transpose limit"
    if "TILES_IN_LOAD_K" in e:
        if not (d == "fwd" and dims["scheme"] == "1x32"):
            return False, "TILES_IN_LOAD_K acts on the 1x32 forward only"
        if bk % e["TILES_IN_LOAD_K"] or e["TILES_IN_LOAD_K"] >= bk:
            return False, "TILES_IN_LOAD_K must be a proper divisor of TILES_IN_BLOCK_K"
    if "strided_copy_swizzle_1x32_ratio" in e:
        # recent nkilib: routed phases 3/4 read their [B, F] operands K-by-F too (PE-transposed unless strided)
        ok = dims["scheme"] == "1x32" and d == "bwd"
        if not ok:
            return False, "strided copy acts on 1x32 backward K-by-F weight loads only"
    if "psum_copy_in_ratio" in e and fk <= bk:
        return False, "psum_copy_in_ratio acts only with several K blocks"
    if not _sbuf_ok(full, df):
        return False, "SBUF estimate"
    return True, ""


def entry_legal(site, key, e):
    return legal(site, key, e)


def _full(site, key, e):
    """The entry with every TILE_FIELD filled from the kernel default (None -> the default)."""
    df = default_entry(site, key)
    return {**df, **(e or {})}


def _fix_loads(e):
    """Load tiles = the largest divisor of the block within the DGT limit."""
    e = dict(e)
    for blk, ld, tile in (("TILES_IN_BLOCK_M", "TILES_IN_LOAD_M", "tile_m"), ("TILES_IN_BLOCK_N", "TILES_IN_LOAD_N", "tile_n")):
        cap = _max_load(e[tile])
        e[ld] = max(x for x in _divisors(e[blk]) if x <= cap)
    return e


def _tile_n_options(N, cur):
    opts = {cur}
    for t in range(8, 513, 8):
        if N % t == 0 or _ceil(N, t) * t - N < t // 4:  # exact divisors, or small remainder
            opts.add(t)
    return sorted(o for o in opts if o % 2 == 0)


# ----------------------------------------------------------------------------------------------
# candidates
# ----------------------------------------------------------------------------------------------
def stock_entries(site, key, n=STOCK_TILINGS):
    d, phase, _ = parse_key(key)
    if phase == "wide":
        return [e for e in _wide_stock(site, key) if legal(site, key, e)[0]]
    return _tile_stock(site, key, n)


def _wide_stock(site, key):
    d, _, _ = parse_key(key)
    allowed = WIDE[(d, _dims(site)["routed"])]
    names = sorted(allowed)
    out = []
    for k in names:  # each knob alone
        for v in allowed[k][1:]:
            out.append({k: v})
    modes = [k for k in names if k.endswith("_transpose_mode")]
    if len(modes) >= 2:  # and every combination of the transpose modes
        for combo in itertools.product(*[allowed[k] for k in modes]):
            e = {k: v for k, v in zip(modes, combo) if v is not None and v != allowed[k][0]}
            if len(e) >= 2:
                out.append(e)
    return out


def _tile_stock(site, key, n):
    df = phase_default(site, key)
    base = default_entry(site, key)
    tm, tk, tn = base["tile_m"], base["tile_k"], base["tile_n"]
    fm, fk, fn = _ceil(df["M"], tm), _ceil(df["K"], tk), _ceil(df["N"], tn)
    grid = []
    for bm in _divisors(fm):
        for bn in _divisors(fn):
            for bk in _divisors(fk):
                e = _fix_loads(dict(base, TILES_IN_BLOCK_M=bm, TILES_IN_BLOCK_N=bn, TILES_IN_BLOCK_K=bk))
                if legal(site, key, e)[0] and e != base:
                    grid.append(e)
    # prior: big blocks first (the defaults run one tile per block), then balanced
    grid.sort(key=lambda e: (-(e["TILES_IN_BLOCK_M"] * e["TILES_IN_BLOCK_N"] * e["TILES_IN_BLOCK_K"]),
                             abs(math.log2(e["TILES_IN_BLOCK_M"] + 1e-9) - math.log2(e["TILES_IN_BLOCK_N"] + 1e-9))))
    if len(grid) > n:  # even sample over the prior order, so small blocks are tried too
        step = len(grid) / n
        grid = [grid[int(i * step)] for i in range(n)]
    return grid


FAMILY_ORDER = ("bm", "bn", "bk", "tile_n", "tile_k", "load_m", "load_n", "spill", "pack")


def neighbor_moves(site, key, e):
    """{family: [entries one move from e]}."""
    d, phase, _ = parse_key(key)
    if phase == "wide":
        allowed = WIDE[(d, _dims(site)["routed"])]
        cur = dict(default_entry(site, key), **(e or {}))
        out = {}
        for k, vals in allowed.items():
            out[k] = [{kk: vv for kk, vv in dict(cur, **{k: v}).items() if vv is not None} for v in vals if v != cur.get(k)]
        return out
    df = phase_default(site, key)
    cur = _full(site, key, e)
    fam = {f: [] for f in FAMILY_ORDER}

    def add(f, x, fix=True):
        x = _fix_loads(x) if fix else x
        if x != cur and legal(site, key, x)[0]:
            fam[f].append(x)

    tm, tk, tn = cur["tile_m"], cur["tile_k"], cur["tile_n"]
    fm, fk, fn = _ceil(df["M"], tm), _ceil(df["K"], tk), _ceil(df["N"], tn)
    for f, fullc, name in (("bm", fm, "TILES_IN_BLOCK_M"), ("bn", fn, "TILES_IN_BLOCK_N"), ("bk", fk, "TILES_IN_BLOCK_K")):
        divs = _divisors(fullc)
        i = divs.index(cur[name]) if cur[name] in divs else 0
        for j in (i - 1, i + 1, len(divs) - 1, 0):
            if 0 <= j < len(divs):
                add(f, dict(cur, **{name: divs[j]}))
    for t in _tile_n_options(df["N"], tn):
        if t != tn:
            nf = _ceil(df["N"], t)
            add("tile_n", dict(cur, tile_n=t, TILES_IN_BLOCK_N=min(nf, max(1, cur["TILES_IN_BLOCK_N"] * tn // t))))
    for t in (128, 256, 512):
        if t != tk:
            kf = _ceil(df["K"], t)
            add("tile_k", dict(cur, tile_k=t, TILES_IN_BLOCK_K=min(kf, max(1, cur["TILES_IN_BLOCK_K"] * tk // t))))
    for blk, ld, f in (("TILES_IN_BLOCK_M", "TILES_IN_LOAD_M", "load_m"), ("TILES_IN_BLOCK_N", "TILES_IN_LOAD_N", "load_n")):
        for x in _divisors(cur[blk]):
            if x != cur[ld]:
                add(f, dict(cur, **{ld: x}), fix=False)
    add("spill", dict(cur, spill_reload=not (e or {}).get("spill_reload", True)), fix=False)
    add("pack", dict(cur, enable_scale_packing=not (e or {}).get("enable_scale_packing", True)), fix=False)
    # order each family by distance from the current point
    for f in fam:
        seen, uniq = set(), []
        for x in fam[f]:
            s = entry_sig(x)
            if s not in seen:
                seen.add(s)
                uniq.append(x)
        fam[f] = uniq
    return fam


def ratio_moves(site, key, e):
    d, phase, _ = parse_key(key)
    if phase == "wide":
        return []
    dims = _dims(site)
    cur = _full(site, key, e)
    out = []
    for r in (0.25, 0.5, 1.0):
        out.append(dict(cur, psum_copy_in_ratio=r))
    if dims["scheme"] == "1x32" and d == "bwd":
        for r in (0.25, 0.5, 0.75, 1.0):
            out.append(dict(cur, strided_copy_swizzle_1x32_ratio=r))
    if dims["scheme"] == "1x32" and d == "fwd":
        df = phase_default(site, key)
        fk = _ceil(df["K"], cur["tile_k"])
        bk = cur["TILES_IN_BLOCK_K"] if cur["TILES_IN_BLOCK_K"] > 1 else fk
        for lk in _divisors(bk)[:-1]:
            out.append(dict(cur, TILES_IN_BLOCK_K=bk, TILES_IN_LOAD_K=lk))
    return [x for x in out if legal(site, key, x)[0]]


def _round_robin(groups, cap):
    out, seen = [], set()
    while len(out) < cap and any(groups):
        for g in groups:
            while g:
                x = g.pop(0)
                if entry_sig(x) not in seen:
                    seen.add(entry_sig(x))
                    out.append(x)
                    break
            if len(out) >= cap:
                break
    return out


def candidates(site, stage, ranked, args):
    keys = site_phases(site)
    ctx = ranked["context"]
    owned = ranked["owned"]
    out = []
    cap = getattr(args, "per_key_cap", None)
    if stage == "stock":
        for k in keys:
            if k not in owned:
                continue
            for e in stock_entries(site, k, cap or STOCK_TILINGS):
                out.append(dict(ctx, **{k: e}))
        return out
    if stage == "neighbors":
        top = getattr(args, "top", None) or TOP
        for k in keys:
            if k not in owned:
                continue
            tried = ranked["tried"][k]
            seeds = [r["entry"] for r in ranked["by_key"][k][:top]] or [ctx.get(k)]
            groups = []
            for f in FAMILY_ORDER + tuple(WIDE.get((parse_key(k)[0], _dims(site)["routed"]), {})):
                for s in seeds:
                    moves = neighbor_moves(site, k, s).get(f, [])
                    groups.append([m for m in moves if entry_sig(m) not in tried])
            for e in _round_robin(groups, cap or NEIGHBOR_CAP):
                out.append(dict(ctx, **{k: e}))
        return out
    if stage == "ratios":
        top = getattr(args, "top", None) or TOP
        for k in keys:
            if k not in owned:
                continue
            seeds = [r["entry"] for r in ranked["by_key"][k][:top]] or [ctx.get(k)]
            for s in seeds:
                for e in ratio_moves(site, k, s):
                    if entry_sig(e) not in ranked["tried"][k]:
                        out.append(dict(ctx, **{k: e}))
        return out
    return None


# ----------------------------------------------------------------------------------------------
# framework JSON
# ----------------------------------------------------------------------------------------------
def framework_json(tuned):
    """{key: entry} (this plugin's keys) -> the NTT tuning JSON {"forward": .., "backward": ..}.

    Dense 1x32 tails are locked to the whole block's weight layout (``lock_tails``), so the JSON
    a job runs and the JSON emit ships are the same."""
    out = {}
    for key, e in sorted(lock_tails(tuned).items()):
        if e is None:
            continue
        d, phase, rows = parse_key(key)
        sec = out.setdefault(SECTION[d], {})
        if phase == "wide":
            for k, v in e.items():
                if v is not None:
                    sec[k] = v
        else:
            sec.setdefault(f"{phase}_block_configs", {})[str(rows)] = dict(e)
    return out


def tuning_text(entries):
    spec = framework_json({k: v for k, v in entries.items() if v is not None})
    return json.dumps(spec, sort_keys=True, separators=(",", ":")) if spec else None


# ----------------------------------------------------------------------------------------------
# device side: operands, reference, call, check
# ----------------------------------------------------------------------------------------------
def _seed(site):
    return int(hashlib.sha1(site["fullsig"].encode()).hexdigest()[:8], 16)


def _cache_dir(site, cache_dir):
    return os.path.join(cache_dir, site["fullsig"])


def _ntt():
    from torchtitan_neuron.models.common import nki_mxfp8_utils as U
    return U


def _routing(torch, T, E, top_k, g, skew=0.0, routing=None):
    """Router scores [T, E] (zero off the top_k picks, rows summing to 1), by ``routing["mode"]``:

    - None / "uniform": top_k of random logits; ``skew`` > 0 adds a per-expert popularity bias
      (skew x N(0, 1) on the logits), so some experts overflow their balanced blocks.
    - "force_balance": torchtitan's ``debug.moe_force_load_balance`` assignment, expert(token i,
      slot k) = (i * top_k + k) % E (NTT ``_debug_force_load_balance_masked_scores``).
    - "counts": exactly ``routing["counts"][e]`` tokens per expert (captured from a training run
      by moe_capture's routing dump), each token on top_k distinct experts, tokens shuffled.
    """
    mode = (routing or {}).get("mode", "uniform")
    k = min(top_k, E)
    if mode == "uniform":
        logits = torch.randn(T, E, generator=g)
        if skew:
            logits = logits + skew * torch.randn(1, E, generator=g)
        val, idx = torch.softmax(logits, dim=-1).topk(top_k, dim=-1)
        val = val / val.sum(-1, keepdim=True)
        return torch.zeros(T, E).scatter(1, idx, val).bfloat16()
    if mode == "force_balance":
        idx = torch.arange(T * k, dtype=torch.int64).reshape(T, k) % E
    elif mode == "counts":
        idx = _assign_counts(torch, routing["counts"], T, k, g)
    else:
        raise ValueError(f"unknown routing mode {mode!r}")
    val = torch.rand(T, k, generator=g) + 0.1
    val = val / val.sum(-1, keepdim=True)
    masked = torch.zeros(T, E).scatter(1, idx, val)
    return masked.bfloat16()


def _assign_counts(torch, counts, T, k, g):
    """[T, k] expert ids with expert e on exactly counts[e] tokens and k distinct experts per token.

    Expert e's counts[e] slots are consecutive in the slot sequence and slot j goes to token
    j % T, so a token's slots are T apart and (counts[e] <= T) never hit one expert twice.
    """
    if sum(counts) != T * k or max(counts) > T or min(counts) < 0:
        raise ValueError(f"routing counts must be in [0, {T}] and sum to {T * k}; got sum {sum(counts)}")
    seq = torch.repeat_interleave(torch.arange(len(counts), dtype=torch.int64), torch.tensor(counts))
    idx = seq.reshape(k, T).T.contiguous()
    return idx[torch.randperm(T, generator=g)]


def proxy_counts(counts, scale, total, T):
    """A ``proxy_site`` copy of captured per-expert counts: every ``scale``-th expert of the
    count-sorted list (the middle of each stratum), so rows per expert keep their spread, then
    the largest nudged until the counts sum to the proxy's ``total`` (each in [0, T])."""
    srt = sorted(counts)
    n = len(srt) // scale  # the proxy's expert count (E // scale), also when E % scale != 0
    out = [srt[min(i * scale + scale // 2, len(srt) - 1)] for i in range(n)]
    out = [min(c, T) for c in out]
    diff = total - sum(out)
    order = sorted(range(len(out)), key=lambda i: -out[i])
    while diff:
        for i in order:
            step = max(-out[i], min(T - out[i], diff))
            out[i] += step
            diff -= step
            if not diff:
                break
        else:
            raise ValueError("proxy counts cannot reach the proxy's token total")
    return out


# The gate activations of NTT's ``ACTIVATIONS`` (nki_mxfp8_utils): "SiLU, or Swish x * sigmoid(1.702 x)".
_ACTS = {"silu": lambda torch, g: g * torch.sigmoid(g), "swish": lambda torch, g: g * torch.sigmoid(1.702 * g)}
CLAMPS = ("gate_clamp_upper", "up_clamp_lower", "up_clamp_upper")
# Replayed bias spread: gate/up pre-activations ~ N(0, 1 + 3^2), so a few % fall outside the clamps of a clamped-Swish (biased) model
# (gate <= 7, up in [-6, 8]) and the clamp masking is checked too. Elementwise work: timing is data-independent.
BIAS_STD = {"gub": 3.0, "dnb": 1.0}


def _swiglu(site):
    """The op's SwiGLU arguments as the capture recorded them: activation, clamps, and whether the
    call has biases (gate/up [E, 2, F] + down [E, D] forward, down [E, D] backward; both or neither)."""
    kw, op = site["kwargs"], site["operands"]
    return dict(activation=kw.get("activation", "silu"), bias="down_bias_ED" in op,
                **{c: kw.get(c) for c in CLAMPS})


def _golden(torch, x, masked, gu, down, grad_out, gub=None, dnb=None, activation="silu", gate_clamp_upper=None,
            up_clamp_lower=None, up_clamp_upper=None):
    """fp32 CPU reference of the routed SwiGLU MoE and its gradients (independent of the kernel), with
    NTT's ``mxfp8_moe_fwd`` semantics: biases added before the clamps, the gate clamped from above and
    the up from both sides, and the down bias added to the down output, which the router score scales.
    Returns (out, dx, daff, dw_gate_up, dw_down[, db_gate_up, db_down])."""
    leaf = lambda t: t.float().requires_grad_(True)  # noqa: E731
    x, m, gu32, dn32 = leaf(x), leaf(masked), leaf(gu), leaf(down)
    biases = [leaf(gub), leaf(dnb)] if gub is not None else []
    act = _ACTS[activation]
    out = torch.zeros_like(x)
    sel = m != 0
    for e in range(m.shape[1]):
        rows = sel[:, e].nonzero().flatten()
        if rows.numel() == 0:
            continue
        xe = x[rows]
        gate = xe @ gu32[e, :, 0, :].T
        up = xe @ gu32[e, :, 1, :].T
        if biases:
            gate = gate + biases[0][e, 0]
            up = up + biases[0][e, 1]
        if gate_clamp_upper is not None:
            gate = gate.clamp(max=gate_clamp_upper)
        if up_clamp_lower is not None or up_clamp_upper is not None:
            up = up.clamp(min=up_clamp_lower, max=up_clamp_upper)
        h = act(torch, gate) * up
        y = h @ dn32[e].T
        if biases:
            y = y + biases[1][e]
        out = out.index_add(0, rows, y * m[rows, e:e + 1])
    out.backward(grad_out.float())
    return (out.detach(), x.grad, m.grad, gu32.grad, dn32.grad, *(b.grad for b in biases))


def _block_tables_cpu(torch, masked, top_k, B):
    """NTT's ``routed_block_tables`` on CPU: each expert's tokens (in token order) in its own
    whole blocks (at least one), -1 padding, the last expert padded to ceil(T*top_k/B) + E blocks."""
    T, E = masked.shape
    N = -(-T * min(top_k, E) // B) + E
    sel = masked != 0
    counts = sel.sum(0)
    bpe = ((counts + B - 1) // B).clamp(min=1)
    bpe[-1] += N - bpe.sum()
    tpi = torch.full((N * B,), -1, dtype=torch.int32)
    off = 0
    for e in range(E):
        rows = sel[:, e].nonzero().flatten().to(torch.int32)
        tpi[off * B: off * B + rows.numel()] = rows
        off += int(bpe[e])
    b2e = torch.repeat_interleave(torch.arange(E, dtype=torch.int32), bpe).unsqueeze(1)
    return tpi, b2e


def _live_rows(torch, masked, B):
    """Rows of the leading live blocks (NTT routed_block_tables' third output)."""
    counts = (masked != 0).sum(0)
    return int((((counts + B - 1) // B).clamp(min=1)).sum()) * B


def _inputs(torch, site, g):
    """Operands as NTT passes them. Routed: tokens, router scores, block tables (CPU, NTT's
    layout). Dense (after neuron_ep dispatch): the receive buffer with the live rows first and
    zero padding after, unit affinities, [1]/[1, 1] table placeholders and the receive count."""
    d = _dims(site)
    T, D, E, F = d["T"], d["D"], d["E"], d["F"]
    x = torch.randn(T, D, generator=g).bfloat16()
    gu = (torch.randn(E, F, 2, D, generator=g) / math.sqrt(D)).bfloat16()
    down = (torch.randn(E, D, F, generator=g) / math.sqrt(F)).bfloat16()
    grad_out = torch.randn(T, D, generator=g).bfloat16()
    t = dict(x=x, gu=gu, down=down, grad_out=grad_out)
    if d["routed"]:
        t["masked"] = _routing(torch, T, E, d["top_k"], g, site["kwargs"].get("routing_skew", 0.0),
                               site["kwargs"].get("routing"))
        t["tpi"], t["b2e"] = _block_tables_cpu(torch, t["masked"], d["top_k"], d["B"])
        if site["operands"].get("num_valid_tokens"):  # mainline NTT: live blocks + dynamic loop
            t["nvt"] = torch.tensor([_live_rows(torch, t["masked"], d["B"])], dtype=torch.int32)
    else:
        v = d["valid"] or T
        x[v:] = 0
        grad_out[v:] = 0
        t["masked"] = torch.ones(T, 1, dtype=torch.bfloat16)
        t["tpi"] = torch.zeros(1, dtype=torch.int32)
        t["b2e"] = torch.zeros(1, 1, dtype=torch.int32)
        if d["valid"]:
            t["nvt"] = torch.tensor([v], dtype=torch.int32)
    if _swiglu(site)["bias"]:  # drawn last, so a bias-free site's operands don't change
        t["gub"] = (torch.randn(E, 2, F, generator=g) * BIAS_STD["gub"]).bfloat16()
        t["dnb"] = (torch.randn(E, D, generator=g) * BIAS_STD["dnb"]).bfloat16()
    return t


def _ref_mask(site, t):
    """[T, E] mask of the (token, expert) pairs the reference computes."""
    d = _dims(site)
    if d["routed"]:
        return t["masked"]
    m = t["masked"].clone()
    m[(d["valid"] or d["T"]):] = 0
    return m


def prepare(site, cache_dir):
    """Operands, the forward checkpoint (default config, on device), the default config's
    outputs and the fp32 CPU reference, cached per site."""
    import torch
    import torch_neuronx  # noqa: F401
    U = _ntt()
    d = _dims(site)
    out_dir = _cache_dir(site, cache_dir)
    os.makedirs(out_dir, exist_ok=True)
    g = torch.Generator().manual_seed(_seed(site))
    t = _inputs(torch, site, g)
    dev = "neuron"
    if d["routed"] and d["T"] % (16 * d["B"]) == 0:
        # NTT's own (NKI) table builder needs (T // 512) % 16 == 0: cross-check the CPU one
        ntpi, nb2e, *rest = U.routed_block_tables(t["masked"].to(dev), d["top_k"], d["B"])
        if rest and "nvt" in t and int(rest[0].cpu()[0]) != int(t["nvt"][0]):
            raise RuntimeError("CPU live rows differ from NTT routed_block_tables")
        if not (torch.equal(ntpi.cpu().to(t["tpi"].dtype), t["tpi"]) and torch.equal(nb2e.cpu().to(t["b2e"].dtype), t["b2e"])):
            raise RuntimeError("CPU block tables differ from NTT routed_block_tables")
    ctx = _Ctx()
    ctx.site, ctx.d, ctx.torch, ctx.dev = site, d, torch, {k: v.to(dev) for k, v in t.items()}
    _add_encodings(U, ctx)
    _add_bwd_layouts(ctx)
    fwd_out, ckpt = _fwd(U, ctx, None)
    t["ckpt"] = ckpt.cpu()
    sw = _swiglu(site)
    ref = _golden(torch, t["x"], _ref_mask(site, t), t["gu"], t["down"], t["grad_out"], t.get("gub"), t.get("dnb"),
                  sw["activation"], *(sw[c] for c in CLAMPS))
    ref = dict(fwd=[ref[0]], bwd=list(ref[1:]))
    torch.save(t, os.path.join(out_dir, "inputs.pt"))
    torch.save(ref, os.path.join(out_dir, "ref.pt"))
    ctx = build(site, cache_dir)
    U2 = _ntt()
    args, restore = _grab_kernel_args(U2)
    try:
        dflt = [o.cpu() for o in call(ctx, {})]
    finally:
        restore()
    torch.save(dflt, os.path.join(out_dir, "default.pt"))
    ifm = _write_ifmaps(args, out_dir)
    names = _names(site)
    got = _comparable(site, dflt, t)
    want = _comparable_ref(site, ref[DIRECTION[site["kernel"]]], t)
    meta = dict(fullsig=site["fullsig"], kernel=site["kernel"], dims=d, ifmaps=ifm,
                default_rel_vs_ref={n: _rel(torch, got[n], want[n]) for n in names})
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    return meta


class _Ctx:
    pass


def _add_bwd_layouts(ctx):
    """Bf16 backward sites: the weights in the layout the captured call had in memory. NTT's backward reads
    each weight in place, backward-natural (F_BY_K) when the forward got a permuted view of backward-natural
    parameters (``gate_up_natural`` / ``down_natural``, read from the op's frame), else forward-natural."""
    kw, t = ctx.site["kwargs"], ctx.dev
    if DIRECTION[ctx.site["kernel"]] != "bwd" or kw.get("prequantized"):
        return
    if kw.get("gate_up_natural"):
        t["gu_bwd"] = t["gu"].permute(0, 3, 2, 1).contiguous().permute(0, 3, 2, 1)
    if kw.get("down_natural"):
        t["down_bwd"] = t["down"].transpose(1, 2).contiguous().transpose(1, 2)


def _add_encodings(U, ctx):
    """Pre-quantized sites: NTT's 1x32 encodings of the bf16 weights, both orientations
    (``_quantize_both_orientations``, what training's refresh/before_gather schedules compute)."""
    if not ctx.site["kwargs"].get("prequantized"):
        return
    names = ("gu_data_fwd", "gu_scales_fwd", "dn_data_fwd", "dn_scales_fwd",
             "gu_data_bwd", "gu_scales_bwd", "dn_data_bwd", "dn_scales_bwd")
    with ctx.torch.no_grad():
        ctx.dev.update(zip(names, U._quantize_both_orientations(ctx.dev["gu"], ctx.dev["down"])))


def _grab_kernel_args(U):
    """Record the tensors NTT's op passes to the nkilib kernel, in call order (positional, then
    keyword): the kernel NEFF's input0..inputN."""
    got = []
    names = ("wrapped_fwd", "wrapped_bwd")
    orig = {n: getattr(U, n) for n in names}

    class Grab:
        def __init__(self, inner):
            self.inner = inner

        def __getitem__(self, grid):
            fn = self.inner[grid]

            def f(*a, **k):
                got[:] = [x for x in _signature_order(fn, a, k) if hasattr(x, "shape") and hasattr(x, "dtype")]
                return fn(*a, **k)
            return f

    for n in names:
        setattr(U, n, Grab(orig[n]))
    return got, lambda: [setattr(U, n, orig[n]) for n in names]


def _signature_order(fn, a, k):
    """The call's arguments in the kernel's parameter order: torch_neuronx's NKIHOPCaller binds them to
    ``kernel_arg_names`` before tracing, so that is the NEFF's input order. NTT passes the biases by
    keyword ahead of ``num_valid_tokens``, which the kernels declare first. Call order if unknown."""
    names = getattr(fn, "kernel_arg_names", None)
    if not names:
        return list(a) + list(k.values())
    bound = {**dict(zip(names, a)), **k}
    return [bound[n] for n in names if n in bound]


def _write_ifmaps(args, out_dir):
    """Write the kernel inputs as input<i>.npy (bf16 / fp8 as their bit patterns, which numpy lacks
    dtypes for) -> [name, path, ...]."""
    import numpy as np
    import torch
    out = []
    for i, t in enumerate(args):
        t = t.detach().cpu().contiguous()
        if t.dtype == torch.bfloat16:
            a = t.view(torch.int16).numpy()
        elif t.is_floating_point() and t.element_size() == 1:  # float8_e4m3fn data, float8_e8m0fnu scales
            a = t.view(torch.uint8).numpy()
        else:
            a = t.numpy()
        path = os.path.join(out_dir, f"input{i}.npy")
        np.save(path, a)
        out += [f"input{i}", path]
    return out


def ifmaps(ctx):
    """neuron-explorer ifmap arguments for this site's kernel NEFF (written by prepare)."""
    return (ctx.meta or {}).get("ifmaps")


def build(site, cache_dir, device="neuron"):
    import torch
    import torch_neuronx  # noqa: F401
    out_dir = _cache_dir(site, cache_dir)
    mp = os.path.join(out_dir, "meta.json")
    meta = json.load(open(mp)) if os.path.exists(mp) else None
    if meta and meta.get("fullsig") != site["fullsig"]:
        raise RuntimeError("operand cache fullsig mismatch")
    t = torch.load(os.path.join(out_dir, "inputs.pt"))
    ctx = _Ctx()
    ctx.site, ctx.d, ctx.torch, ctx.dir = site, _dims(site), torch, out_dir
    ctx.cpu = t
    ctx.dev = {k: v.to(device) for k, v in t.items()}
    _add_encodings(_ntt(), ctx)
    _add_bwd_layouts(ctx)
    rp = os.path.join(out_dir, "ref.pt")
    ctx.ref = torch.load(rp)[DIRECTION[site["kernel"]]] if os.path.exists(rp) else None
    p = os.path.join(out_dir, "default.pt")
    ctx.default = torch.load(p) if os.path.exists(p) else None
    ctx.meta = meta
    ctx.last_hits = None
    return ctx


class OverlayMiss(Exception):
    pass


def _probe(U):
    """Wrap NTT's config builders; the configs they build land in the returned list."""
    seen = []
    names = ("_fwd_config", "_bwd_config")
    orig = {n: getattr(U, n) for n in names}

    def wrap(n):
        def f(*a, **k):
            c = orig[n](*a, **k)
            seen.append(c)
            return c
        return f

    for n in names:
        setattr(U, n, wrap(n))
    return seen, lambda: [setattr(U, n, orig[n]) for n in names]


def _value(v):
    return getattr(v, "value", v)


def _hits(config, entries):
    hits = []
    for key, e in entries.items():
        if e is None:
            continue
        d, phase, rows = parse_key(key)
        if phase == "wide":
            ok = all(_value(getattr(config, k)) == v for k, v in e.items())
        else:
            blocks = {b.block_size: b.config for b in getattr(config, f"{phase}_block_configs", ())}
            pc = blocks.get(rows)
            ok = pc is not None and all(_value(getattr(pc, k)) == v for k, v in e.items())
        hits.append(bool(ok))
        if not ok:
            raise OverlayMiss(f"{key}: {e} did not reach the kernel config")
    return hits


def _fwd(U, ctx, text):
    t, d = ctx.dev, ctx.d
    if ctx.site["kwargs"].get("prequantized"):
        return U.mxfp8_moe_fwd_prequantized(t["x"], t["masked"], t["gu_data_fwd"], t["gu_scales_fwd"], t["dn_data_fwd"],
                                            t["dn_scales_fwd"], t["tpi"], t["b2e"], d["B"], d["scheme"], True,
                                            d["routed"], t.get("nvt"), d["nst"], text)
    sw = _swiglu(ctx.site)
    return U.mxfp8_moe_fwd(t["x"], t["masked"], t["gu"], t["down"], t["tpi"], t["b2e"], block_size=d["B"],
                           quant_scheme=d["scheme"], save_gate_up_proj_act=True, routed=d["routed"],
                           gate_up_bias_EGF=t.get("gub"), down_bias_ED=t.get("dnb"), activation=sw["activation"],
                           **{c: sw[c] for c in CLAMPS}, num_valid_tokens=t.get("nvt"), num_static_block=d["nst"],
                           tuning=text)


def _op(ctx, text):
    U = _ntt()
    t, d = ctx.dev, ctx.d
    if DIRECTION[ctx.site["kernel"]] == "fwd":
        return [_fwd(U, ctx, text)[0]]
    if ctx.site["kwargs"].get("prequantized"):  # the op always takes the zeroed gradient buffers
        E, D, F = t["down"].shape
        g = U.mxfp8_moe_bwd_prequantized(
            t["x"], t["masked"], t["gu_data_bwd"], t["gu_scales_bwd"], t["dn_data_bwd"], t["dn_scales_bwd"], t["ckpt"],
            t["tpi"], t["b2e"], t["grad_out"], *U._zeroed_grad_buffers(t["x"], t["masked"], E, D, F),
            d["B"], d["scheme"], d["routed"], t.get("nvt"), d["nst"], text)
        return list(g[:4])
    pre = (t["x"], t["masked"], t.get("gu_bwd", t["gu"]), t.get("down_bwd", t["down"]), t["ckpt"], t["tpi"],
           t["b2e"], t["grad_out"])
    E, D, F = t["down"].shape
    if hasattr(U, "_zeroed_grad_buffers"):  # mainline NTT: the op takes zeroed gradient buffers (routed)
        bufs = U._zeroed_grad_buffers(t["x"], t["masked"], E, D, F) if d["routed"] else (None,) * 4
        pre = pre + tuple(bufs)
    sw = _swiglu(ctx.site)
    bias_bufs = {}
    if sw["bias"]:  # zeroed per call, as NTT's _backward passes them: routed blocks accumulate into them
        zeros = functools.partial(ctx.torch.zeros, device=t["x"].device, dtype=ctx.torch.bfloat16)
        bias_bufs = {"grad_gate_up_bias_out_EGF": zeros((E, 2, F)), "grad_down_bias_out_ED": zeros((E, D))}
    g = U.mxfp8_moe_bwd(*pre, d["B"], d["scheme"], d["routed"], t.get("dnb"), sw["activation"],
                        *(sw[c] for c in CLAMPS), t.get("nvt"), d["nst"], text, **bias_bufs)
    return list(g[:6] if sw["bias"] else g[:4])


def call(ctx, entries):
    U = _ntt()
    entries = lock_tails(entries)  # what the kernel runs, so the hit check sees the locked tails
    text = tuning_text(entries)
    if text:
        U.parse_tuning(text, ctx.d["scheme"])  # raises ValueError on a malformed entry (a result)
    seen, restore = _probe(U)
    try:
        out = _op(ctx, text)
        for o in out:
            o.cpu()
    finally:
        restore()
    ctx.last_hits = _hits(seen[-1], entries) if (seen and text) else []
    return out


INNER = 8  # executions per timed sample: one device sync per INNER calls amortises launch overhead


def time_call(ctx, entries, reps, warmup=1):
    """Warm device latencies (µs per execution) of the job's call: each sample times INNER
    back-to-back executions between two device syncs."""
    import torch
    text = tuning_text(entries)
    lats = []
    for i in range(warmup + reps):
        torch.neuron.synchronize()
        t0 = time.perf_counter()
        for _ in range(INNER):
            _op(ctx, text)
        torch.neuron.synchronize()
        if i >= warmup:
            lats.append((time.perf_counter() - t0) * 1e6 / INNER)
    return lats


def _names(site):
    if DIRECTION[site["kernel"]] == "fwd":
        return ["y"]
    names = ["dx", "daff", "dw_gate_up", "dw_down"] if _dims(site)["routed"] else ["dx", "dw_gate_up", "dw_down"]
    return names + (["db_gate_up", "db_down"] if _swiglu(site)["bias"] else [])


def _rows(site):
    d = _dims(site)
    return d["T"] if d["routed"] else (d["valid"] or d["T"])


def _comparable(site, out, cpu):
    """Kernel outputs in the reference's layout: weight grads forward-natural, routed affinity
    grads on the routed slots only, rows past a dense receive count dropped (undefined)."""
    out = [o.cpu().float() for o in out]
    v = _rows(site)
    if DIRECTION[site["kernel"]] == "fwd":
        return {"y": out[0][:v]}
    gx, gm, ggu, gdn = out[:4]
    r = {"dx": gx[:v], "dw_gate_up": ggu.permute(0, 3, 2, 1), "dw_down": gdn.transpose(1, 2)}
    if _dims(site)["routed"]:
        r["daff"] = gm.reshape(-1) * (cpu["masked"] != 0).reshape(-1)
    if len(out) == 6:  # bias gradients: gate/up [E, 2, F], down [E, D], the reference's layouts
        r["db_gate_up"], r["db_down"] = out[4], out[5]
    return r


def _comparable_ref(site, ref, cpu):
    v = _rows(site)
    if DIRECTION[site["kernel"]] == "fwd":
        return {"y": ref[0][:v]}
    gx, gm, ggu, gdn = ref[:4]
    r = {"dx": gx[:v], "dw_gate_up": ggu, "dw_down": gdn}
    if _dims(site)["routed"]:
        r["daff"] = gm.reshape(-1) * (cpu["masked"] != 0).reshape(-1)
    if len(ref) == 6:
        r["db_gate_up"], r["db_down"] = ref[4], ref[5]
    return r


def _rel(torch, a, b):
    a, b = a.double().reshape(-1), b.double().reshape(-1)
    return float((a - b).norm() / (b.norm() + 1e-30))


def _cos(torch, a, b):
    a, b = a.double().reshape(-1), b.double().reshape(-1)
    return float((a @ b) / (a.norm() * b.norm() + 1e-30))


def check(ctx, output):
    torch = ctx.torch
    got = _comparable(ctx.site, output, ctx.cpu)
    ref = _comparable_ref(ctx.site, ctx.ref, ctx.cpu) if ctx.ref is not None else None
    dflt = _comparable(ctx.site, ctx.default, ctx.cpu) if ctx.default is not None else None
    parts, ok = [], True
    for n in _names(ctx.site):
        a = got[n]
        p = {"out": n, "finite": bool(torch.isfinite(a).all())}
        ok &= p["finite"]
        if ref is not None:
            p["rel_ref"] = _rel(torch, a, ref[n])
        if dflt is not None:
            p["cos_default"] = _cos(torch, a, dflt[n])
            p["rel_default"] = _rel(torch, a, dflt[n])
            ok &= p["cos_default"] >= COS_VS_DEFAULT and p["rel_default"] <= REL_VS_DEFAULT
            if ref is not None:
                ok &= p["rel_ref"] <= _rel(torch, dflt[n], ref[n]) * REF_SLACK + 1e-3
        parts.append(p)
    cos = min((p.get("cos_default", 1.0) for p in parts), default=None)
    return {"passed": bool(ok), "cos": cos, "euc": max((p.get("rel_ref", 0) for p in parts), default=None),
            "parts": parts}


FRAMEWORK_SUFFIX = "ntt"


def owns_key(key):
    return key.startswith("moe:")
