# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""kct.py plugin for nkilib ``matmul_mxfp8`` / ``matmul_mxfp8_backward`` (MXFP8 training matmuls).

A site is one distinct resolver call from the ``MXFP8_NKI_TUNED_CONFIGS_DUMP`` dump. Everything
here is derived from the dumped operands and kwargs through nkilib's own code (descriptor
builder, LNC2 resolution, cache-key builder, candidate generator), never from key names.

Host-side functions (keys, facts, candidates) need only ``nki`` + ``nkilib``. Device functions
(``build``/``call``/``check``) also need torch, torch_neuronx and torchao, and run in the worker.

Candidates are applied exactly as torchao applies a tuned config: through
``resolve_matmul_mxfp8_configs`` / ``resolve_matmul_mxfp8_backward_configs`` with
``overlays=[{key: entry}]``, and the kernel is launched as
``wrap_nki(nki.jit(kernel), _frontend_cls=TracerFrontend)[(2,)]``.
"""

import hashlib
import inspect
import json
import math
import os

KERNELS = ("matmul_mxfp8", "matmul_mxfp8_backward")

FIELDS = {
    "tile_m": "M tile (128)",
    "tile_k": "K tile (512; <512 with a fast-DMA operand is wrong output)",
    "tile_n": "N tile (multiples of 32; exact divisors of eN often win)",
    "TILES_IN_BLOCK_M": "tiles per block in M (kernel: BLOCK_M*tile_m <= 2*eM)",
    "TILES_IN_BLOCK_N": "tiles per block in N (kernel: <= 2*eN; SBUF-limited)",
    "TILES_IN_BLOCK_K": "tiles per block in K (kernel: <= 2*K; SBUF-limited; 10 ran on prequant fwd)",
    "TILES_IN_LOAD_M": "tiles per DMA load in M (divides BLOCK_M)",
    "TILES_IN_LOAD_N": "tiles per DMA load in N (divides BLOCK_N)",
    "spill_reload": "spill quantized blocks to HBM and reload (bool)",
    "psum_copy_in_ratio": "fraction of K-block PSUM copy-ins (None/0.25..1)",
    "strided_copy_swizzle_1x32_ratio": "tensor-copy loader fraction for 1x32 K-by-F BF16 loads (None/0.5/0.75/1.0)",
    "tile_loop_order": "tile order inside a block: 'mnk' (default) or 'nmk'",
}

# Entry fields the resolver passes to the kernel. TILES_IN_LOAD_K is never emitted: the
# resolver rejects (silently ignores) any entry carrying it.
REQUIRED = ("tile_m", "tile_k", "tile_n", "TILES_IN_BLOCK_M", "TILES_IN_BLOCK_N", "TILES_IN_BLOCK_K",
            "TILES_IN_LOAD_M", "TILES_IN_LOAD_N", "spill_reload")
OPTIONAL = ("psum_copy_in_ratio", "strided_copy_swizzle_1x32_ratio")
OPTIONAL_STR = ("tile_loop_order",)  # passed through as strings; 'mnk' (the kernel default) is dropped
UNPASSABLE = ("TILES_IN_LOAD_K",)

# torchao's NKI ops always pass these; an offline (fake-tensor) dump may omit them.
_TORCHAO_DEFAULTS = {
    "matmul_mxfp8": dict(run_with_lnc2=True, output_dtype="bfloat16", float8_dtype="float8_e4m3fn"),
    "matmul_mxfp8_backward": dict(run_with_lnc2=True, output_dtype="bfloat16", float8_dtype="float8_e4m3fn",
                                  lnc_2_shard_rhs=None),
}
_BWD_OPERANDS = ("output_grad", "weights", "input_activation")
_BWD_SCALES = ("output_grad_scales", "weight_scales", "input_scales")

# SBUF bounds, empirical (trn3, 2026-10 campaigns: armCfg/armC/armE/armCode on neuronx-cc 2.0.410xxx-
# 2.0.417xxx, the NAD pilot and fresh runs on 2.0.415950; ~9,000 configs that compiled and ran).
# K-by-F dW (both operands PE-loaded bf16), per partition: no passing config exceeded these, and every
# NCC_IBIR229 SBUF overflow did (K=8192: BK8 x BLOCK_F 2560 -> 160 KiB staging; BM12 x BN10 -> 240 KiB
# accumulator). Other kinds run with larger accumulators (BM16 x BN5 x tile_n 1024 = 320 KiB passed on a
# prequant forward), so these apply to K-by-F dW only.
SBUF_ACC_MAX = 192 * 1024    # fp32 accumulator: BLOCK_M * BLOCK_N * 4 / 128
SBUF_STAGE_MAX = 144 * 1024  # bf16 K-block staging: BLOCK_K / 128 * 2 * max(BLOCK_M, BLOCK_N)
# Every kind: 2 * BLOCK_K * (BLOCK_M + BLOCK_N) + 4 * BLOCK_M * BLOCK_N bytes (nkilib _fits_sbuf's
# total with k_bytes=2, fp32 out). The largest passing config is 2.34 x 32 MiB, so 2.5 x 32 MiB; the
# stock generator's 1.5 x 32 MiB rejected configs that ran.
SBUF_TOTAL_MAX = int(2.5 * 32 * 1024 * 1024)
PE_WRAPX_TILE_F = 128        # load_tile_PE_swizzle_wrapX: "Currently tile_f must be divisible by 128" (load tile)
STRIDED_RATIOS = (0.5, 0.75, 1.0)  # `ratios` stage values of strided_copy_swizzle_1x32_ratio (K-by-F 1x32 keys)
STOCK_TILINGS = 24  # tilings sampled per key in `stock`, each with spill True and False
NEIGHBOR_CAP = 36
TOP = 3


# ----------------------------------------------------------------------------------------
# dump decoding
# ----------------------------------------------------------------------------------------
class FakeOperand:
    """Shape/dtype stand-in for a dumped tensor (what the resolver itself needs)."""

    def __init__(self, spec):
        self.shape = tuple(int(d) for d in spec["shape"])
        self.dtype = spec.get("dtype", "")

    def __repr__(self):
        return f"FakeOperand({list(self.shape)}, {self.dtype})"


def is_tensor_spec(v):
    return isinstance(v, dict) and "shape" in v


def _decode_value(v):
    if isinstance(v, str) and v.startswith("TensorOrientation."):
        from nkilib.experimental.mxfp_utils.mxfp8_utils.common_dataclasses import TensorOrientation

        return TensorOrientation[v.split(".", 1)[1]]
    if isinstance(v, str) and v.startswith("torch."):  # e.g. a dumped torch dtype
        return v
    return v


def call_kwargs(site, tensor_factory=FakeOperand):
    """The site's kernel kwargs, torchao defaults filled in, tensors made by ``tensor_factory``."""
    kw = dict(_TORCHAO_DEFAULTS[site["kernel"]])
    for k, v in site["kwargs"].items():
        kw[k] = tensor_factory(v) if is_tensor_spec(v) else _decode_value(v)
    return kw


def filled_defaults(site):
    return sorted(k for k in _TORCHAO_DEFAULTS[site["kernel"]] if k not in site["kwargs"])


def _positional(site, tensor_factory=FakeOperand):
    ops = site["operands"]
    if site["kernel"] == "matmul_mxfp8":
        return [tensor_factory(ops["lhs"]), tensor_factory(ops["rhs"])]
    return [tensor_factory(ops[n]) for n in _BWD_OPERANDS]


def _tensor_kwargs_from_operands(site, tensor_factory=FakeOperand):
    """Backward scales are recorded under 'operands' by the dump; they are kernel kwargs."""
    if site["kernel"] != "matmul_mxfp8_backward":
        return {}
    return {n: tensor_factory(site["operands"][n]) for n in _BWD_SCALES if n in site["operands"]}


# ----------------------------------------------------------------------------------------
# nkilib host-side helpers (key, LNC2, descriptors)
# ----------------------------------------------------------------------------------------
def _nk():
    from nkilib.experimental.matmul_mxfp8 import matmul_mxfp8_config as C
    from nkilib.experimental.matmul_mxfp8 import matmul_mxfp8_generic_kernel as G
    from nkilib.experimental.matmul_mxfp8 import matmul_mxfp8_tuning as T

    return T, C, G


def _phase_operand_sets(site):
    """[(lhs, rhs, kwargs)] for each matmul_mxfp8 call the site makes (1 fwd, 2 bwd: dX, dW)."""
    kw = call_kwargs(site)
    pos = _positional(site)
    if site["kernel"] == "matmul_mxfp8":
        return [(pos[0], pos[1], kw)]
    from nkilib.experimental.matmul_mxfp8.matmul_mxfp8_tuning import _backward_phase_operands

    kw.update(_tensor_kwargs_from_operands(site))
    names = list(inspect.signature(_backward_phase_operands).parameters)
    phase_kw = {k: kw.pop(k) for k in list(kw) if k in names}
    out = []
    for ops in _backward_phase_operands(*pos, **phase_kw):
        ops = dict(ops)
        lhs, rhs = ops.pop("lhs"), ops.pop("rhs")
        out.append((lhs, rhs, dict(kw, **ops)))
    return out


def _mode_name(td):
    if td.is_quantized:
        return "prequant"
    if td.is_swizzled:
        return "swizzled"
    return str(td.swizzle_mode.name).lower()


def phase_facts(site):
    """Per phase: {key, M, K, N (full), eM, eN, lnc, scheme, lhs, rhs, prequant flags}."""
    T, C, G = _nk()
    from nkilib.experimental.matmul_mxfp8.matmul_mxfp8_constants import _effective_shard_dims
    from nkilib.experimental.matmul_mxfp8._matmul_mxfp8_constants import operand_precision

    defaults = {n: p.default for n, p in inspect.signature(T._resolve_call).parameters.items()
                if p.default is not inspect.Parameter.empty}
    facts = []
    for lhs, rhs, kw in _phase_operand_sets(site):
        config, key, _ = T._resolve_call(lhs, rhs, [], False, **kw)
        a = dict(defaults)
        a.update({k: v for k, v in kw.items() if k in defaults})
        h = T._host
        lhs_td, rhs_td, _ = G._build_operand_descriptors(
            h(lhs), h(rhs), h(a["lhs_scales"]), h(a["rhs_scales"]), a["lhs_is_swizzled"], a["rhs_is_swizzled"],
            a["load_with_PE_swizzle"], a["lhs_orientation"], a["rhs_orientation"], a["fast_dma_transpose"],
            a["quant_scheme"], a["disable_dma_transpose"])
        eM, eN = _effective_shard_dims(config.M, config.N, config.run_with_lnc2, config.lnc_2_shard_rhs)
        flags = G._descriptor_cache_key_flags(lhs_td, rhs_td)

        def side(td, kbyf):
            return dict(mode=_mode_name(td), kbyf=bool(kbyf), prequant=bool(td.is_quantized),
                        bf16=not td.is_quantized)

        facts.append(dict(
            key=key, M=config.M, K=config.K, N=config.N, eM=eM, eN=eN,
            lnc=config.lnc_sharding.value, scheme=a["quant_scheme"],
            lhs=side(lhs_td, flags["lhs_k_by_f"]), rhs=side(rhs_td, flags["rhs_k_by_f"]),
            lhs_prec=operand_precision(lhs_td.is_quantized, lhs_td.is_x4),
            rhs_prec=operand_precision(rhs_td.is_quantized, rhs_td.is_x4),
            fast_dma_transpose=bool(a["fast_dma_transpose"]), disable_dma_transpose=bool(a["disable_dma_transpose"]),
            flags=flags, output_dtype=kw.get("output_dtype", "bfloat16"),
            _config=config,
            _descs=(lambda lhs=lhs, rhs=rhs, a=a: G._build_operand_descriptors(
                h(lhs), h(rhs), h(a["lhs_scales"]), h(a["rhs_scales"]), a["lhs_is_swizzled"], a["rhs_is_swizzled"],
                a["load_with_PE_swizzle"], a["lhs_orientation"], a["rhs_orientation"], a["fast_dma_transpose"],
                a["quant_scheme"], a["disable_dma_transpose"]) + (a,)),
        ))
    return facts


_FACTS = {}


def _facts_for(site, key):
    sig = site.get("fullsig") or json.dumps([site["kernel"], site["operands"], site["kwargs"]], sort_keys=True)
    if sig not in _FACTS:
        _FACTS[sig] = phase_facts(site)
    for f in _FACTS[sig]:
        if f["key"] == key:
            return f
    raise KeyError(key)


# ----------------------------------------------------------------------------------------
# plugin API: keys, defaults, description
# ----------------------------------------------------------------------------------------
def site_phases(site):
    """Keys this site resolves, in phase order (fwd: [key]; bwd: [dX key, dW key])."""
    return list(site["keys"])


def baseline_entry(key):
    """nkilib's built-in _AUTOTUNE_CACHE entry for ``key`` (None if the key is uncached)."""
    _, C, _ = _nk()
    e = C._AUTOTUNE_CACHE.get(key)
    return dict(e) if e is not None else None


def default_entry(site, key):
    """The tiling the kernel resolves for ``key`` with no overlay (cache entry, else heuristic)."""
    _, C, _ = _nk()
    f = _facts_for(site, key)
    cfg0 = f["_config"]
    cfg = C.MatmulMxfp8KernelConfig(M=cfg0.M, K=cfg0.K, N=cfg0.N, lnc_sharding=cfg0.lnc_sharding,
                                    quant_scheme=cfg0.quant_scheme)
    out = "fp32" if f["output_dtype"] == "float32" else "bfloat16"
    C.auto_generate_default(cfg, f["lhs_prec"], f["rhs_prec"], out, fast_dma_transpose=f["fast_dma_transpose"],
                            disable_dma_transpose=f["disable_dma_transpose"], **f["flags"])
    e = {n: getattr(cfg, n) for n in REQUIRED}
    e["spill_reload"] = bool(cfg.spill_reload)
    for n in OPTIONAL:
        if getattr(cfg, n) is not None:
            e[n] = getattr(cfg, n)
    return e


def describe(site):
    """Per-key facts for the manifest (JSON-safe)."""
    out = []
    for f in phase_facts(site):
        f = {k: v for k, v in f.items() if not k.startswith("_") and k != "flags"}
        f["cached"] = baseline_entry(f["key"]) is not None
        out.append(f)
    return out


def validate_site(site):
    """Problems that make a site untunable (empty list = OK)."""
    problems = []
    try:
        keys = [f["key"] for f in phase_facts(site)]
    except Exception as e:  # noqa: BLE001
        return [f"nkilib could not resolve the call: {type(e).__name__}: {e}"]
    if keys != list(site["keys"]):
        problems.append(f"recomputed keys {keys} != dumped keys {site['keys']} (kwargs filled: {filled_defaults(site)})")
    try:
        operand_plan(site)
    except NotImplementedError as e:
        problems.append(f"unsupported operand layout: {e}")
    return problems


def weight_dims(site):
    """The linear's weight [out, in] (for --drop-unsharded). Forward: N x K; backward: W [N, K]."""
    f = phase_facts(site)
    if site["kernel"] == "matmul_mxfp8":
        return (f[0]["N"], f[0]["K"])
    return (f[0]["K"], f[0]["N"])  # dX = dY @ W: contraction = W rows (N), output cols = W cols (K)


# ----------------------------------------------------------------------------------------
# candidates
# ----------------------------------------------------------------------------------------
def entry_sig(e):
    return "default" if e is None else json.dumps(e, sort_keys=True)


def normalize(e):
    """Canonical entry: required fields, ints/bools, ratios only when set."""
    if e is None:
        return None
    out = {n: (bool(e[n]) if n == "spill_reload" else int(e[n])) for n in REQUIRED if n in e}
    out.setdefault("spill_reload", False)
    for n in OPTIONAL:
        if e.get(n) is not None:
            out[n] = float(e[n])
    for n in OPTIONAL_STR:
        if e.get(n) not in (None, "mnk"):
            out[n] = str(e[n])
    return out


def _ceil(a, b):
    return -(-a // b)


def legal(f, e):
    """(ok, reason) for entry ``e`` on phase facts ``f``.

    The kernel's own rules (re-stated here so the filter works without running nkilib, then checked
    by running its host-side validation), plus two empirical bounds from trn3 campaigns:
      - tile_m <= 128 and tile_n <= 8192, both multiples of 32; LOAD divides BLOCK;
      - 2 * dim >= BLOCK (or dim < tile) for M, N (per core) and K: _validate_shapes' "too small";
      - LNC2: >= 2 blocks on the sharded axis;
      - wrapX PE loader: every load tile_f % 128 == 0;
      - fast-DMA operand: tile_k >= 512 (smaller tiles produce wrong output);
      - SBUF, empirical: the K-by-F (both operands PE-loaded bf16, i.e. dW) envelope below, and a
        loose total-bytes cap for every other kind (see SBUF_TOTAL_MAX).
    Every config that ran in the 2026-10 campaigns passes; every NCC_IBIR229 / NCC_INKI016 failure
    is rejected (tests/test_matmul_mxfp8_plugin.py, regression set).
    """
    if e is None:
        return True, ""
    if any(n not in e for n in REQUIRED):
        return False, "missing field"
    if any(n in e for n in UNPASSABLE):
        return False, "TILES_IN_LOAD_K cannot be passed"
    tm, tk, tn = e["tile_m"], e["tile_k"], e["tile_n"]
    bm, bn, bk = e["TILES_IN_BLOCK_M"], e["TILES_IN_BLOCK_N"], e["TILES_IN_BLOCK_K"]
    lm, ln = e["TILES_IN_LOAD_M"], e["TILES_IN_LOAD_N"]
    if min(tm, tk, tn, bm, bn, bk, lm, ln) < 1:
        return False, "non-positive"
    if bm % lm or bn % ln:
        return False, "LOAD does not divide BLOCK"
    if tn % 32 or tm % 32 or tm > 128 or tn > 8192:
        return False, "tile_m/tile_n out of range (multiple of 32; tile_m <= 128, tile_n <= 8192)"
    for name, dim, tile, b in (("M", f["eM"], tm, bm), ("N", f["eN"], tn, bn), ("K", f["K"], tk, bk)):
        if dim >= tile and b * tile > 2 * dim:
            return False, f"BLOCK_{name} * tile > 2 * {name} (kernel: {name} too small)"
    fast = f["lhs"]["mode"] == "dgt_fast" or f["rhs"]["mode"] == "dgt_fast"
    if fast and tk < 512 and f["K"] >= 512:
        return False, "tile_k < 512 with a fast-DMA operand (wrong output)"
    if f["lnc"] == "shard_n" and _ceil(f["N"], tn * bn) < 2:
        return False, "LNC2 N-shard needs >= 2 N blocks"
    if f["lnc"] == "shard_m" and _ceil(f["M"], tm * bm) < 2:
        return False, "LNC2 M-shard needs >= 2 M blocks"
    if f["scheme"] == "wrapX":
        # The wrapX PE-swizzle loader asserts tile_f % 128 on every load tile, i.e. on
        # TILES_IN_LOAD x tile and on the dimension's remainder load (pilot: tile_n 160 with
        # LOAD_N 6 -> 960 failed, LOAD_N 16 -> 2560 passed; tile_n 320 x 6 = 1920 passed).
        for side, tile, ld, dim in (("lhs", tm, lm, f["eM"]), ("rhs", tn, ln, f["eN"])):
            if f[side]["mode"] == "pe" and f[side]["bf16"]:
                load_f = tile * ld
                if load_f % PE_WRAPX_TILE_F or (dim % load_f) % PE_WRAPX_TILE_F:
                    return False, f"PE wrapX loader needs load tile_f % {PE_WRAPX_TILE_F} == 0 ({tile} x {ld})"
    BM, BN, BK = bm * tm, bn * tn, bk * tk
    both_kbyf = all(f[x]["kbyf"] and f[x]["bf16"] for x in ("lhs", "rhs"))
    if both_kbyf:
        if BM * BN * 4 / 128 > SBUF_ACC_MAX:
            return False, "SBUF: fp32 accumulator over the K-by-F (dW) envelope"
        if BK / 128 * 2 * max(BM, BN) > SBUF_STAGE_MAX:
            return False, "SBUF: K-block staging over the K-by-F (dW) envelope"
    if 2 * BK * (BM + BN) + BM * BN * 4 > SBUF_TOTAL_MAX:
        return False, "SBUF: block bytes over the observed envelope"
    why = kernel_validation(f, e)
    if why:
        return False, why
    r = e.get("psum_copy_in_ratio")
    s = e.get("strided_copy_swizzle_1x32_ratio")
    for v in (r, s):
        if v is not None and not (0.0 <= v <= 1.0):
            return False, "ratio out of [0, 1]"
    return True, ""


def entry_legal(site, key, e):
    """(ok, reason) for entry ``e`` on ``key`` of ``site`` (engine hook, e.g. for seed files)."""
    try:
        f = _facts_for(site, key)
    except KeyError:
        return False, "key not resolved by this site"
    if any(n in e for n in UNPASSABLE):
        return False, "TILES_IN_LOAD_K cannot be passed (the resolver would ignore the entry)"
    return legal(f, normalize(e))


def kernel_validation(f, e):
    """Run the kernel's own host-side shape validation (_validate_shapes + its LNC2 block
    asserts) for entry ``e``; returns the failure message, or "" if it passes / can't run."""
    if "_descs" not in f:
        return ""
    try:
        _, C, G = _nk()
        lhs_td, rhs_td, qs, a = f["_descs"]()
        mode = G._resolve_operand_lnc2(lhs_td, rhs_td, a["run_with_lnc2"], a["lnc_2_shard_rhs"])
        mode.shard_operands(lhs_td, rhs_td)
        cfg = C.MatmulMxfp8KernelConfig(
            M=lhs_td.logical_shape[1], K=lhs_td.logical_shape[0], N=rhs_td.logical_shape[1],
            tile_m=e["tile_m"], tile_k=e["tile_k"], tile_n=e["tile_n"],
            TILES_IN_BLOCK_M=e["TILES_IN_BLOCK_M"], TILES_IN_BLOCK_N=e["TILES_IN_BLOCK_N"],
            TILES_IN_BLOCK_K=e["TILES_IN_BLOCK_K"], TILES_IN_LOAD_M=e["TILES_IN_LOAD_M"],
            TILES_IN_LOAD_N=e["TILES_IN_LOAD_N"], lnc_sharding=mode, quant_scheme=qs,
            lhs_matmul_tile_shape_logical=(e["tile_k"], e["tile_m"]),
            rhs_matmul_tile_shape_logical=(e["tile_k"], e["tile_n"]))
    except Exception:  # noqa: BLE001  (nkilib internals moved: skip this check)
        return ""
    try:
        C._validate_shapes(cfg, lhs_td, rhs_td)
    except AssertionError as ex:
        return "kernel validation: " + str(ex).replace("[INTERNAL_ERROR] [NCC_INKI016] Kernel validation exception: ", "")[:160]
    except Exception:  # noqa: BLE001
        return ""
    if mode.run_with_lnc2 and mode.lnc_2_shard_rhs and cfg.BLOCKS_IN_N < 2:
        return "kernel validation: LNC2 N-sharding needs >= 2 N blocks"
    if mode.run_with_lnc2 and mode.lnc_2_shard_rhs is False and cfg.BLOCKS_IN_M < 2:
        return "kernel validation: LNC2 M-sharding needs >= 2 M blocks"
    return ""


def _divisors(n):
    return [d for d in range(1, n + 1) if n % d == 0]


def _even_sample(items, n):
    if len(items) <= n:
        return list(items)
    step = len(items) / n
    return [items[int(i * step)] for i in range(n)]


def stock_entries(site, key, n_tilings=STOCK_TILINGS):
    """~n_tilings tilings from nkilib's _generate_autotune_candidates, each with spill False/True."""
    _, C, _ = _nk()
    f = _facts_for(site, key)
    cfg0 = f["_config"]
    cfg = C.MatmulMxfp8KernelConfig(M=cfg0.M, K=cfg0.K, N=cfg0.N, lnc_sharding=cfg0.lnc_sharding)
    cands = C._generate_autotune_candidates(cfg, lhs_is_prequant=f["lhs"]["prequant"],
                                            rhs_is_prequant=f["rhs"]["prequant"])
    tilings, seen = [], set()
    for c in cands:
        e = normalize({n: getattr(c, n) for n in REQUIRED})
        e["spill_reload"] = False
        s = entry_sig(e)
        if s in seen or not legal(f, e)[0]:
            continue
        seen.add(s)
        tilings.append(e)
    out = []
    kbyf_1x32 = f["scheme"] == "1x32" and any(f[x]["kbyf"] and f[x]["bf16"] for x in ("lhs", "rhs"))
    for e in _even_sample(tilings, n_tilings):
        out += [dict(e, spill_reload=False), dict(e, spill_reload=True)]
        if kbyf_1x32:
            # The tensor-copy loader changes which tiling is fastest (the swizzle moves off PE), so
            # K-by-F keys are also screened with it on, not only after their PE-loader winners.
            out += [dict(e, spill_reload=sp, strided_copy_swizzle_1x32_ratio=1.0) for sp in (False, True)]
    return out


def _fix_loads(e, reset=False):
    for blk, ld in (("TILES_IN_BLOCK_M", "TILES_IN_LOAD_M"), ("TILES_IN_BLOCK_N", "TILES_IN_LOAD_N")):
        if reset or e[blk] % e[ld]:
            e[ld] = e[blk]
    return e


# Neighbour families in prior order: balanced block counts and exact-divisor tiles won most
# often in past campaigns (e.g. BLOCK_M = LOAD_M = 13 for 25 M tiles; tile_n 640 on eN 6400), so
# they come first and keep their best values under a per-key cap.
FAMILY_ORDER = ("bm", "tile_n", "bk_full", "bn", "bk", "load_m", "load_n", "spill", "loop")


def neighbor_moves(f, e):
    """[(family, entry)] one-move neighbours of ``e`` (see SPEC: matmul_mxfp8 neighbors), grouped by
    family in FAMILY_ORDER and, within a family, best prior first:

    - BLOCK_M/N/K: the balanced counts ceil(T/nb) (nb = 1..8) before their +-1 neighbours, then the
      least padding (partial-block waste), then nearest to the seed's value;
    - tile_n: exact divisors of eN, nearest to the seed's tile_n first; the width-preserving block
      before the 128-aligned-load variant;
    - LOAD_M/N: divisors of the block, nearest to the seed's load first.
    """
    ranked = []  # (family, sort key, entry)

    def add(fam, key, **ch):
        n = dict(e, **ch)
        if any(k in ch for k in ("TILES_IN_BLOCK_M", "TILES_IN_BLOCK_N", "tile_n")):
            _fix_loads(n, reset=True)
        ranked.append((fam, key, n))

    tm, tk, tn = e["tile_m"], e["tile_k"], e["tile_n"]
    for fam, dim, tile, fld in (("bm", f["eM"], tm, "TILES_IN_BLOCK_M"), ("bn", f["eN"], tn, "TILES_IN_BLOCK_N"),
                                ("bk", f["K"], tk, "TILES_IN_BLOCK_K")):
        T = _ceil(dim, tile)
        balanced = {_ceil(T, nb) for nb in range(1, 9)}
        vals = set()
        for b in balanced:
            vals |= {b - 1, b, b + 1}
        for v in vals:
            if v >= 1 and v != e[fld]:
                waste = (_ceil(T, v) * v - T) / T
                add(fam, (0 if v in balanced else 1, round(waste, 6), abs(v - e[fld]), v), **{fld: v})
    width = e["TILES_IN_BLOCK_N"] * tn
    for t in range(128, 1025, 32):
        if f["eN"] % t == 0 and t != tn:
            bn = max(1, round(width / t))
            add("tile_n", (0, abs(t - tn), 0, t), tile_n=t, TILES_IN_BLOCK_N=bn)
            # Also the nearest block whose load tile is a multiple of 128 (the wrapX PE loader's
            # requirement), so exact-divisor tile_n stays reachable there (160 x 16, 320 x 6).
            step = 128 // math.gcd(t, 128)
            bn128 = max(step, round(bn / step) * step)
            if bn128 != bn:
                add("tile_n", (0, abs(t - tn), 1, t), tile_n=t, TILES_IN_BLOCK_N=bn128)
    for d in _divisors(e["TILES_IN_BLOCK_M"]):
        if d != e["TILES_IN_LOAD_M"]:
            add("load_m", (abs(d - e["TILES_IN_LOAD_M"]), -d), TILES_IN_LOAD_M=d)
    for d in _divisors(e["TILES_IN_BLOCK_N"]):
        if d != e["TILES_IN_LOAD_N"]:
            add("load_n", (abs(d - e["TILES_IN_LOAD_N"]), -d), TILES_IN_LOAD_N=d)
    add("spill", (0,), spill_reload=not e["spill_reload"])
    add("loop", (0,), tile_loop_order="mnk" if e.get("tile_loop_order") == "nmk" else "nmk")
    kt = _ceil(f["K"], tk)
    if kt <= 9 and e["TILES_IN_BLOCK_K"] != kt:
        add("bk_full", (0,), TILES_IN_BLOCK_K=kt)
    order = {fam: i for i, fam in enumerate(FAMILY_ORDER)}
    ranked.sort(key=lambda x: (order.get(x[0], len(order)), x[1]))
    return [(fam, n) for fam, _, n in ranked]


def neighbor_candidates(f, seeds, tried, cap, moves_fn=None):
    """Up to ``cap`` legal, untried neighbours of ``seeds`` (best seed first).

    Interleaves (family x seed) groups, families in FAMILY_ORDER and seeds in rank order within a
    family, taking each group's next-best move per pass, so under a cap every family gets its best
    moves for every seed before any group gets its second.
    """
    moves_fn = moves_fn or neighbor_moves
    seen, groups = set(tried), {}
    for si, s in enumerate(seeds):
        for fam, e in moves_fn(f, s):
            e = normalize(e)
            sg = entry_sig(e)
            if sg in seen or not legal(f, e)[0]:
                continue
            seen.add(sg)
            groups.setdefault((fam, si), []).append(e)
    order = {fam: i for i, fam in enumerate(FAMILY_ORDER)}
    keys = sorted(groups, key=lambda k: (order.get(k[0], len(order)), k[1]))
    return _round_robin([groups[k] for k in keys], cap)


def ratio_moves(f, e):
    out = []
    if f["lhs"]["mode"] == "dgt_fast" and f["rhs"]["mode"] == "dgt_fast" and e["TILES_IN_BLOCK_K"] >= 2:
        out.append(("psum", dict(e, psum_copy_in_ratio=0.25)))
    if f["scheme"] == "1x32" and _ceil(f["K"], e["tile_k"]) > e["TILES_IN_BLOCK_K"]:
        # More than one K block: the running sum is a DVE add per block; copy-in replaces it with
        # PSUM copies that can run on ACT (DVE is the 1x32 prequant kernels' second-busiest engine).
        for r in (0.5, 1.0):
            out.append(("psum", dict(e, psum_copy_in_ratio=r)))
    if f["scheme"] == "1x32" and any(f[s]["kbyf"] and f[s]["bf16"] for s in ("lhs", "rhs")):
        # The tensor-copy loader moves K-by-F swizzles off PE onto ACT/DVE. PE and DVE are both
        # ~90% busy on these keys, so a fraction often beats all-or-nothing (dW: 0.75 won on w2).
        for r in STRIDED_RATIOS:
            out.append(("strided", dict(e, strided_copy_swizzle_1x32_ratio=r)))
    return out


def _round_robin(groups, cap):
    """Interleave lists (one per seed/family) so a cap keeps every group represented."""
    out, i = [], 0
    while len(out) < cap and any(i < len(g) for g in groups):
        for g in groups:
            if i < len(g) and len(out) < cap:
                out.append(g[i])
        i += 1
    return out


def candidates(site, stage, ranked, args):
    """Candidate phase-entry maps ``{key: entry|None}`` for ``stock``/``neighbors``/``ratios``.

    ``ranked`` (built by the engine for this site):
      context: {key: entry|None} the other phases are held at (the site's best measured map for
               multi-phase sites, so neighbours of a fused site vary one phase next to the best pair);
      by_key:  {key: [{"entry": e|None, "latency_us": screen, "n": n}, ...]} best first, passing only,
               from jobs that varied only this key with the other phases at ``context``;
      tried:   {key: set(entry_sig)} entries already measured for the key in that context (any status);
      owned:   keys this site screens (a key shared with a single-phase site is screened there).
    Returns None for stages the engine handles generically (baseline/fused/finals).
    """
    keys = site_phases(site)
    top = getattr(args, "top", None) or TOP
    context = ranked.get("context") or {k: None for k in keys}
    owned = ranked.get("owned", set(keys))
    out = []
    for key in keys:
        if key not in owned:
            continue  # screened in another site that shares the key
        f = _facts_for(site, key)
        tried = set(ranked.get("tried", {}).get(key, ()))
        dflt = normalize(context[key]) if context.get(key) is not None else normalize(default_entry(site, key))
        tried.add(entry_sig(dflt))
        if context.get(key) is not None:
            tried.add(entry_sig(normalize(default_entry(site, key))))
        if stage == "stock":
            cap = getattr(args, "per_key_cap", None) or 2 * STOCK_TILINGS
            # K-by-F 1x32 keys get each tiling with the tensor-copy loader too (4 per tiling), so 2 x cap.
            ents = [e for e in stock_entries(site, key, n_tilings=max(1, cap // 2)) if entry_sig(e) not in tried][:2 * cap]
        elif stage in ("neighbors", "ratios"):
            seeds = [normalize(r["entry"]) if r["entry"] is not None else dflt
                     for r in ranked.get("by_key", {}).get(key, [])[:top]] or [dflt]
            cap = getattr(args, "per_key_cap", None) or (NEIGHBOR_CAP if stage == "neighbors" else 2 * top)
            ents = neighbor_candidates(f, seeds, tried, cap,
                                       neighbor_moves if stage == "neighbors" else ratio_moves)
        else:
            return None
        for e in ents:
            out.append(dict(context, **{key: e}))
    return out


# ----------------------------------------------------------------------------------------
# operand synthesis (shared by host-side validation and the device build)
# ----------------------------------------------------------------------------------------
def operand_plan(site):
    """How to synthesise each dumped tensor from random bf16 'sources'.

    Returns {"sources": {src: [rows, cols]}, "tensors": {name: (how, src)}, "ref": spec} where
    ``how`` is one of: "fk" (= source), "t" (= source.T), "swz" (wrapX host swizzle of
    source.T, as torchao's _swizzle_tensor), "q_data"/"q_scales" (quantize_mx_nki(source):
    data [K/4, F*4], scales [K/32, F] for source [F, K]), "qk_data"/"qk_scales" (the K-by-F
    dgrad encoding of a [K, F] source). Raises NotImplementedError for layouts torchao never makes.
    """
    kw = site["kwargs"]
    ops = site["operands"]
    plan = {"sources": {}, "tensors": {}}

    def sh(spec):
        return [int(d) for d in spec["shape"]]

    if site["kernel"] == "matmul_mxfp8":
        scheme = kw.get("quant_scheme", "wrapX")
        for side in ("lhs", "rhs"):
            spec = ops[side]
            scales = kw.get(f"{side}_scales")
            swz = kw.get(f"{side}_is_swizzled", True)
            orient = str(kw.get(f"{side}_orientation") or "")
            s0, s1 = sh(spec)
            if scales is not None:
                if scheme != "1x32":
                    raise NotImplementedError(f"{side}: pre-quantized {scheme} operand")
                F, Kc = s1 // 4, s0 * 4
                plan["sources"][side] = [F, Kc]
                plan["tensors"][side] = ("q_data", side)
                plan["tensors"][f"{side}_scales"] = ("q_scales", side)
            elif "float8" in str(spec.get("dtype")):
                raise NotImplementedError(f"{side}: fp8 data without scales")
            elif swz:
                if scheme != "wrapX":
                    raise NotImplementedError(f"{side}: host-swizzled bf16 under {scheme}")
                plan["sources"][side] = [s1 // 4, s0 * 4]
                plan["tensors"][side] = ("swz", side)
            elif orient.endswith("K_BY_F"):
                plan["sources"][side] = [s1, s0]
                plan["tensors"][side] = ("t", side)
            else:
                plan["sources"][side] = [s0, s1]
                plan["tensors"][side] = ("fk", side)
        if plan["sources"]["lhs"][1] != plan["sources"]["rhs"][1]:
            raise NotImplementedError(f"contraction mismatch {plan['sources']}")
        plan["ref"] = "fwd"  # lhs_src [M, K] @ rhs_src[N, K].T
        return plan

    # backward: dY [M, N], W [N, K], X [M, K]
    if kw.get("output_grad_is_swizzled") or "output_grad_scales" in ops:
        raise NotImplementedError("pre-swizzled / pre-quantized output_grad")
    M, N = sh(ops["output_grad"])
    plan["sources"]["dy"] = [M, N]
    plan["tensors"]["output_grad"] = ("fk", "dy")
    w = sh(ops["weights"])
    if "weight_scales" in ops:
        if not kw.get("weights_is_swizzled") or kw.get("quant_scheme") != "1x32":
            raise NotImplementedError("pre-quantized weights must be the 1x32 swizzled dgrad encoding")
        plan["sources"]["w"] = [w[0] * 4, w[1] // 4]  # data [N/4, K*4]
        plan["tensors"]["weights"] = ("qk_data", "w")
        plan["tensors"]["weight_scales"] = ("qk_scales", "w")
    elif kw.get("weights_is_swizzled"):
        raise NotImplementedError("pre-swizzled bf16 weights")
    elif kw.get("weights_is_f_by_k"):
        plan["sources"]["w"] = [w[1], w[0]]
        plan["tensors"]["weights"] = ("t", "w")
    else:
        plan["sources"]["w"] = w
        plan["tensors"]["weights"] = ("fk", "w")
    x = sh(ops["input_activation"])
    if "input_scales" in ops:
        if not kw.get("input_is_swizzled") or kw.get("quant_scheme") != "1x32":
            raise NotImplementedError("pre-quantized input must be the 1x32 swizzled K-by-F encoding")
        plan["sources"]["x"] = [x[0] * 4, x[1] // 4]
        plan["tensors"]["input_activation"] = ("qk_data", "x")
        plan["tensors"]["input_scales"] = ("qk_scales", "x")
    elif kw.get("input_is_swizzled"):
        raise NotImplementedError("pre-swizzled bf16 input")
    elif kw.get("input_is_f_by_k"):
        plan["sources"]["x"] = [x[1], x[0]]
        plan["tensors"]["input_activation"] = ("t", "x")
    else:
        plan["sources"]["x"] = x
        plan["tensors"]["input_activation"] = ("fk", "x")
    Wn, Wk = plan["sources"]["w"]
    Xm, Xk = plan["sources"]["x"]
    if Wn != N or Xm != M or Wk != Xk:
        raise NotImplementedError(f"inconsistent backward shapes dY {[M, N]} W {[Wn, Wk]} X {[Xm, Xk]}")
    plan["ref"] = "bwd"  # (dY @ W, dY.T @ X)
    return plan


def expected_specs(site):
    """{name: spec} of every dumped tensor the call takes (operands + tensor kwargs)."""
    out = dict(site["operands"])
    for k, v in site["kwargs"].items():
        if is_tensor_spec(v):
            out[k] = v
    return out


# ----------------------------------------------------------------------------------------
# device side (worker only): build / call / check
# ----------------------------------------------------------------------------------------
def _seed(site):
    return int(hashlib.sha1(site["fullsig"].encode()).hexdigest()[:8], 16)


def _swizzle_tensor(t):
    """torchao kernels._swizzle_tensor: [M, N] -> [M/4, N*4]."""
    m, n = t.shape
    return t.reshape(m // 4, 4, n).permute(0, 2, 1).reshape(m // 4, n * 4)


def _quantize(torch, src_fk, k_by_f=False):
    """torchao's quantize_mx_nki on device. src [F, K] -> (data [K/4, F*4], scales [K/32, F]);
    with k_by_f the source is [K, F] (dgrad encoding of a weight)."""
    import torchao.prototype.mx_formats.kernels  # noqa: F401  registers neuron:: ops

    op = torch.ops.neuron.quantize_mx_nki
    fp8 = torch.float8_e4m3fn
    args = [a.name for a in op.default._schema.arguments]
    dev = src_fk.to("neuron")
    if k_by_f and "k_by_f" in args:
        d, s = op(dev.contiguous(), fp8, True)
    elif k_by_f:
        d, s = op(dev.t().contiguous(), fp8)
    else:
        d, s = op(dev.contiguous(), fp8)
    return d.cpu(), s.cpu()


def _cache_paths(site, cache_dir):
    d = os.path.join(cache_dir, site["fullsig"])
    return d, os.path.join(d, "inputs.pt"), os.path.join(d, "ref.pt"), os.path.join(d, "meta.json")


def prepare(site, cache_dir):
    """Build and save the site's operands (quantizing on device where needed) and its fp32
    CPU reference. Idempotent. Returns the meta dict."""
    import torch

    d, ip, rp, mp = _cache_paths(site, cache_dir)
    if os.path.exists(mp):
        meta = json.load(open(mp))
        if cache_matches(site, meta):
            return meta
        os.remove(mp)  # stale or foreign cache: rebuild
    os.makedirs(d, exist_ok=True)
    plan = operand_plan(site)
    g = torch.Generator().manual_seed(_seed(site))
    src = {n: torch.randn(*shape, generator=g, dtype=torch.float32).to(torch.bfloat16)
           for n, shape in sorted(plan["sources"].items())}
    tensors, qcache = {}, {}
    for name, (how, s) in plan["tensors"].items():
        if how == "fk":
            tensors[name] = src[s].contiguous()
        elif how == "t":
            tensors[name] = src[s].t().contiguous()
        elif how == "swz":
            tensors[name] = _swizzle_tensor(src[s].t().contiguous()).to(torch.bfloat16).contiguous()
        else:
            kbyf = how.startswith("qk")
            if (s, kbyf) not in qcache:
                # q_*: source is [F, K]. qk_*: source is W [N, K] (or X [M, K]); the dgrad encoding
                # contracts its first dim, i.e. quantize_mx_nki(src.T) / quantize_mx_nki(src, k_by_f=True).
                qcache[(s, kbyf)] = _quantize(torch, src[s], k_by_f=kbyf)
            tensors[name] = qcache[(s, kbyf)][1 if how.endswith("scales") else 0].contiguous()
    exp = expected_specs(site)
    meta = {"site": site["id"], "fullsig": site["fullsig"], "shapes": {}, "dtype_notes": []}
    for name, spec in exp.items():
        got = list(tensors[name].shape)
        if got != [int(x) for x in spec["shape"]]:
            raise RuntimeError(f"synthesised {name} shape {got} != dumped {spec['shape']}")
        if str(tensors[name].dtype) != str(spec.get("dtype")):
            meta["dtype_notes"].append(f"{name}: built {tensors[name].dtype}, dump says {spec.get('dtype')}")
        meta["shapes"][name] = got
    s32 = {k: v.float() for k, v in src.items()}
    if plan["ref"] == "fwd":
        ref = [s32["lhs"] @ s32["rhs"].t()]
    else:
        ref = [s32["dy"] @ s32["w"], s32["dy"].t() @ s32["x"]]
        if _decode_value(site["kwargs"].get("weight_grad_transposed", False)):
            ref[1] = ref[1].t().contiguous()  # the kernel returns dW^T = X^T @ dY
    torch.save(tensors, ip + ".tmp")
    os.replace(ip + ".tmp", ip)
    torch.save(ref, rp + ".tmp")
    os.replace(rp + ".tmp", rp)
    meta["ref_shapes"] = [list(r.shape) for r in ref]
    with open(mp + ".tmp", "w") as fh:
        json.dump(meta, fh, indent=1)
    os.replace(mp + ".tmp", mp)
    return meta


def cache_matches(site, meta):
    """True if a cached operand set was built for exactly this call (fullsig + every shape)."""
    if meta.get("fullsig") != site.get("fullsig"):
        return False
    exp = {n: [int(x) for x in v["shape"]] for n, v in expected_specs(site).items()}
    return meta.get("shapes") == exp


class CallContext:
    def __init__(self, site, args, kwargs, ref, meta):
        self.site, self.args, self.kwargs, self.ref, self.meta = site, args, kwargs, ref, meta
        self.last_hits = None


_WRAPPED = {}


def _wrapped(kernel):
    if kernel not in _WRAPPED:
        import nki
        from nki.compiler.frontend import TracerFrontend
        from torch_neuronx.nki_hop import wrap_nki

        if kernel == "matmul_mxfp8":
            from nkilib.experimental.matmul_mxfp8.matmul_mxfp8_generic_kernel import matmul_mxfp8 as fn
        else:
            from nkilib.experimental.matmul_mxfp8.matmul_mxfp8_generic_backward_kernel import matmul_mxfp8_backward as fn
        _WRAPPED[kernel] = wrap_nki(nki.jit(fn), _frontend_cls=TracerFrontend)
    return _WRAPPED[kernel]


def build(site, cache_dir, device="neuron"):
    """CallContext with the cached operands on ``device`` and the cached CPU reference."""
    import torch
    import torch_neuronx  # noqa: F401

    meta = prepare(site, cache_dir)
    if not cache_matches(site, meta):
        raise RuntimeError(f"operand cache for {site['id']} does not match its fullsig/shapes")
    _, ip, rp, _ = _cache_paths(site, cache_dir)
    tensors = torch.load(ip, weights_only=False)
    ref = torch.load(rp, weights_only=False)
    dev = {k: v.to(device) for k, v in tensors.items()}
    names = ("lhs", "rhs") if site["kernel"] == "matmul_mxfp8" else _BWD_OPERANDS
    args = [dev[n] for n in names]
    kwargs = call_kwargs(site, tensor_factory=lambda spec: None)
    for k in list(kwargs):
        if k in dev:
            kwargs[k] = dev[k]
    for k in _BWD_SCALES:
        if k in dev and site["kernel"] == "matmul_mxfp8_backward":
            kwargs[k] = dev[k]
    return CallContext(site, args, kwargs, ref, meta)


class OverlayMiss(RuntimeError):
    pass


def call(ctx, entries):
    """Run the call as torchao does, with ``entries`` ({key: entry|None}) as the resolver overlay."""
    from nkilib.experimental.matmul_mxfp8 import matmul_mxfp8_tuning as T

    overlay = {k: normalize(e) for k, e in entries.items() if e is not None}
    overlays = [overlay] if overlay else []
    keys = site_phases(ctx.site)
    kern = _wrapped(ctx.site["kernel"])
    if ctx.site["kernel"] == "matmul_mxfp8":
        tiling = T.resolve_matmul_mxfp8_configs(*ctx.args, overlays=overlays, **ctx.kwargs)
        ctx.last_hits = [bool(tiling)]
    else:
        tiling = T.resolve_matmul_mxfp8_backward_configs(*ctx.args, overlays=overlays, **ctx.kwargs)
        ctx.last_hits = [tiling["input_grad_config"] is not None, tiling["weight_grad_config"] is not None]
    want = [k in overlay for k in keys]
    if want != ctx.last_hits:
        raise OverlayMiss(f"resolver hits {ctx.last_hits} != requested {want} for keys {keys}")
    out = kern[(2,)](*ctx.args, **ctx.kwargs, **tiling)
    return list(out) if isinstance(out, (tuple, list)) else [out]


# nkilib MXFP8 test criteria (utils.check_correctness).
ATOL_FRAC, RTOL, COS_MIN, EUC_MAX = 0.2, 1e-3, 0.995, 0.10


def compare(got, ref):
    """Metrics for one output tensor vs its fp32 reference (torch CPU tensors)."""
    import torch

    a = got.detach().float().cpu().reshape(-1)
    g = ref.float().reshape(-1)
    finite = bool(torch.isfinite(a).all())
    a64, g64 = a.double(), g.double()
    na, ng = float(a64.norm()), float(g64.norm())
    cos = float((a64 @ g64) / (na * ng)) if na and ng else 0.0
    euc = float((a64 - g64).norm() / (na + ng + 1e-12))
    atol = float(g.abs().max()) * ATOL_FRAC
    close = bool(torch.allclose(a, g, atol=atol, rtol=RTOL))
    return dict(cos=cos, euc=euc, allclose=close, finite=finite, maxdiff=float((a - g).abs().max()),
                passed=bool(finite and close and cos >= COS_MIN and euc <= EUC_MAX))


def check(ctx, output):
    """Correctness of ``output`` (list of tensors) vs the site's reference."""
    if len(output) != len(ctx.ref):
        return dict(passed=False, err=f"{len(output)} outputs, expected {len(ctx.ref)}")
    parts = []
    for o, r in zip(output, ctx.ref):
        if list(o.shape) != list(r.shape):
            parts.append(dict(passed=False, err=f"shape {list(o.shape)} != {list(r.shape)}"))
        else:
            parts.append(compare(o, r))
    return dict(passed=all(p["passed"] for p in parts), parts=parts,
                cos=min(p.get("cos", 0.0) for p in parts), euc=max(p.get("euc", 1.0) for p in parts))
