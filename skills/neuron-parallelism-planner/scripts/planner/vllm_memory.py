"""vLLM-Neuron KV-cache allocation and scheduler admission.

This module mirrors the documented vLLM 0.31 / vLLM-Neuron flow for the
generic cache specs the planner can derive from a model config:

1. Neuron supplies the per-rank bytes available for KV cache.
2. Per-layer KV specs define a page size, resident decode blocks, and
   worst-case admission blocks per request.
3. vLLM groups compatible layers, converts bytes to a shared block count, and
   computes worst-case admission concurrency at ``max_model_len``.
4. An explicitly configured ``max_num_seqs`` is a separate
   scheduler/compiled-graph ceiling. When it is absent, capacity planning stays
   HBM-derived and the selected local batch becomes the recommended launch
   value.

The reported admission concurrency matches vLLM's conservative startup number.
The recommended decode batch uses the serving-time cache residency: a
disaggregated decode node holds only resident blocks, while colocated serving
allows one request to hold its temporary prefill admission blocks.

Model-specific sparse/index caches that cannot be reconstructed from generic
HF attention fields are reported through the analytical fallback and are never
labelled as framework-exact block allocations.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from typing import Iterable, Mapping, Optional

from planner import shard
from planner.routes import ComponentRoute, RouteKey
from planner.segments import _attn_type_label, kv_unit_per_token
from planner.shard import ShardConfig


VLLM_BLOCK_SIZE_DEFAULT = 32
VLLM_MAX_NUM_BATCHED_TOKENS_DEFAULT = 2048
# Above this many tokens per step, NKI decode kernels (TKG MLP/attention) shard T
# across the LNC cores of a logical core and need T % LNC == 0.
LNC_KERNEL_BATCH_THRESHOLD = 128


class UnsupportedKVCacheSpec(ValueError):
    """The framework owns a model-specific cache spec absent from the run spec."""


@dataclass(frozen=True)
class _LayerCacheSpec:
    variant: str
    spec_kind: str
    page_size_bytes: int
    blocks_per_request: int
    resident_blocks_per_request: int
    block_size: int
    dcp_sharded: bool
    sliding_window: Optional[int] = None

    @property
    def merge_key(self) -> tuple:
        """Fields whose equality lets vLLM merge specs directly."""
        return (
            self.spec_kind,
            self.page_size_bytes,
            self.blocks_per_request,
            self.resident_blocks_per_request,
            self.block_size,
            self.dcp_sharded,
            self.sliding_window,
        )

    @property
    def uniform_type_key(self) -> tuple:
        """vLLM ``UniformTypeKVCacheSpecs`` compatibility."""
        base_kind = "full" if self.spec_kind in ("full", "mla") else self.spec_kind
        return (
            base_kind,
            self.block_size,
            self.dcp_sharded,
            self.sliding_window if base_kind == "sliding" else None,
            self.blocks_per_request,
            self.resident_blocks_per_request,
        )


@dataclass(frozen=True)
class _CacheGroup:
    layer_specs: tuple[_LayerCacheSpec, ...]

    @property
    def page_size_bytes(self) -> int:
        return sum(spec.page_size_bytes for spec in self.layer_specs)

    @property
    def blocks_per_request(self) -> int:
        # A group shares one block table. Uniform-type groups may contain
        # different physical page widths, but every member needs the same
        # number of token slots.
        values = {spec.blocks_per_request for spec in self.layer_specs}
        if len(values) != 1:
            raise ValueError(
                "one KV cache group has inconsistent per-request block counts: "
                f"{sorted(values)}"
            )
        return values.pop()

    @property
    def resident_blocks_per_request(self) -> int:
        values = {
            spec.resident_blocks_per_request
            for spec in self.layer_specs
        }
        if len(values) != 1:
            raise ValueError(
                "one KV cache group has inconsistent resident block counts: "
                f"{sorted(values)}"
            )
        return values.pop()


def _cdiv(numerator: int, denominator: int) -> int:
    return (numerator + denominator - 1) // denominator


def _positive_int(raw: dict, key: str, default: int) -> int:
    value = int(raw.get(key, default))
    if value < 1:
        raise ValueError(f"run-spec {key!r} must be positive")
    return value


def sequence_buckets(max_num_seqs: int) -> list[int]:
    """Return Neuron's power-of-two bucket ladder plus the exact final size."""
    if max_num_seqs < 1:
        raise ValueError("max_num_seqs must be positive")
    buckets = []
    size = 1
    while size < max_num_seqs:
        buckets.append(size)
        size *= 2
    buckets.append(max_num_seqs)
    return buckets


def decode_scheduler_batch_cap(settings: Mapping[str, object]) -> int:
    """Return the explicit scheduler cap that applies to one decode step."""
    cap = int(settings["max_num_batched_tokens"])
    max_num_seqs = settings.get("max_num_seqs")
    if max_num_seqs is not None:
        cap = min(cap, int(max_num_seqs))
    return cap


def scheduler_settings(raw: dict, max_model_len: int) -> dict:
    """Resolve the vLLM/Neuron scheduler fields that affect KV admission."""
    if "max_local_batch_size" in raw:
        raise ValueError(
            "run-spec 'max_local_batch_size' is a planner-only legacy knob; "
            "use vLLM's 'max_num_seqs'"
        )
    block_size = _positive_int(raw, "block_size", VLLM_BLOCK_SIZE_DEFAULT)
    configured_max_num_seqs = raw.get("max_num_seqs")
    max_num_seqs = (
        None
        if configured_max_num_seqs is None
        else _positive_int(raw, "max_num_seqs", 1)
    )
    max_num_seqs_source = (
        "not_configured_planner_derives_launch_value"
        if max_num_seqs is None
        else "run_spec"
    )
    configured_max_tokens = _positive_int(
        raw,
        "max_num_batched_tokens",
        VLLM_MAX_NUM_BATCHED_TOKENS_DEFAULT,
    )
    # vLLM-Neuron's get_max_num_batched_tokens clamps this to max_model_len.
    max_num_batched_tokens = min(configured_max_tokens, max_model_len)
    max_concurrent_batches = 2 if bool(raw.get("async_scheduling", False)) else 1
    max_in_flight_tokens = max_concurrent_batches * max_num_batched_tokens

    configured_buckets = raw.get("num_seqs_buckets")
    if configured_buckets is None:
        buckets = (
            []
            if max_num_seqs is None
            else sequence_buckets(max_num_seqs)
        )
    else:
        if not isinstance(configured_buckets, (list, tuple)):
            raise ValueError("run-spec 'num_seqs_buckets' must be a list")
        buckets = [int(value) for value in configured_buckets]
        if (
            not buckets
            or any(value < 1 for value in buckets)
            or buckets != sorted(set(buckets))
        ):
            raise ValueError(
                "run-spec 'num_seqs_buckets' must be positive, strictly "
                "increasing"
            )
        if max_num_seqs is None:
            max_num_seqs = buckets[-1]
            max_num_seqs_source = "num_seqs_buckets"
        elif buckets[-1] != max_num_seqs:
            raise ValueError(
                "run-spec 'num_seqs_buckets' must end at max_num_seqs"
            )

    override = raw.get("num_gpu_blocks_override")
    if override is not None:
        override = int(override)
        if override < 1:
            raise ValueError(
                "run-spec 'num_gpu_blocks_override' must be positive"
            )

    return {
        "block_size": block_size,
        "max_num_seqs": max_num_seqs,
        "max_num_seqs_source": max_num_seqs_source,
        "num_seqs_buckets": buckets,
        "max_num_batched_tokens": max_num_batched_tokens,
        "max_concurrent_batches": max_concurrent_batches,
        "max_in_flight_tokens": max_in_flight_tokens,
        "max_prefills_per_batch": 1,
        "num_gpu_blocks_override": override,
        "hybrid_kv_cache_manager_enabled": not bool(
            raw.get("disable_hybrid_kv_cache_manager", False)
        ),
        "enable_prefix_caching": bool(
            raw.get("enable_prefix_caching", True)
        ),
    }


def _route_map(
    routes: Optional[
        Mapping[RouteKey, ComponentRoute] | Iterable[ComponentRoute]
    ],
) -> dict[RouteKey, ComponentRoute]:
    if not routes:
        return {}
    if isinstance(routes, Mapping):
        return dict(routes)
    return {route.key: route for route in routes}


def _integer_page_size(value: float, variant: str) -> int:
    rounded = int(round(value))
    if rounded <= 0 or not math.isclose(value, rounded, rel_tol=0, abs_tol=1e-6):
        raise UnsupportedKVCacheSpec(
            f"{variant}: derived KV page size {value!r} is not an integer byte "
            "count; use a framework-exported KVCacheSpec"
        )
    return rounded


def _layer_cache_specs(
    bundle,
    common: ShardConfig,
    max_model_len: int,
    prefill: bool,
    routes,
    settings: dict,
) -> list[_LayerCacheSpec]:
    custom_reason = getattr(
        bundle.arch, "custom_kv_cache_spec_reason", None
    )
    if custom_reason:
        raise UnsupportedKVCacheSpec(custom_reason)

    route_by_key = _route_map(routes)
    regime = "prefill" if prefill else "decode"
    specs = []

    for _group_index, group in bundle.arch.ordered_layer_groups():
        variant = _attn_type_label(group)
        route = route_by_key.get(("attention", variant))

        if route is None:
            local_cfg = common
            local_regime = (
                "prefill_dcp"
                if prefill and common.CP > 1
                else regime
            )
        else:
            local_cfg = route.shard_config(
                common, cls="attn_kv", quantity="kv"
            )
            local_regime = route.effective_regime(regime)

        is_mla = group.mla is not None
        n_kv = 1 if is_mla else max(group.n_kv_heads, 1)
        head_divisor = shard.head_divisor(local_cfg, local_regime, n_kv)
        page_size = _integer_page_size(
            settings["block_size"]
            * kv_unit_per_token(bundle.arch, group)
            / head_divisor,
            variant,
        )

        context_degree = shard.cp_g(
            local_cfg,
            local_regime,
            group.kv_seq_cap,
            group.n_kv_heads,
            is_mla,
        )
        if (
            group.kv_seq_cap is not None
            and settings["hybrid_kv_cache_manager_enabled"]
        ):
            resident_tokens = min(
                group.kv_seq_cap - 1
                + int(bundle.raw.get("sliding_extra_retained_tokens", 0)),
                max_model_len,
            )
            resident_blocks = (
                _cdiv(max(resident_tokens, 0), settings["block_size"]) + 1
            )
            admission_tokens = min(
                resident_tokens + settings["max_in_flight_tokens"],
                max_model_len,
            )
            blocks = (
                _cdiv(max(admission_tokens, 0), settings["block_size"]) + 1
            )
            kind = "sliding"
            context_degree = 1
        else:
            blocks = _cdiv(
                max_model_len,
                settings["block_size"] * max(context_degree, 1),
            )
            resident_blocks = blocks
            kind = "mla" if is_mla else "full"

        specs.append(
            _LayerCacheSpec(
                variant=variant,
                spec_kind=kind,
                page_size_bytes=page_size,
                blocks_per_request=blocks,
                resident_blocks_per_request=resident_blocks,
                block_size=settings["block_size"],
                dcp_sharded=context_degree > 1,
                sliding_window=(
                    group.kv_seq_cap if kind == "sliding" else None
                ),
            )
        )
    return specs


def _cache_groups(specs: list[_LayerCacheSpec]) -> list[_CacheGroup]:
    if not specs:
        return []

    if len({spec.merge_key for spec in specs}) == 1:
        return [_CacheGroup(tuple(specs))]

    if len({spec.uniform_type_key for spec in specs}) == 1:
        return [_CacheGroup(tuple(specs))]

    # vLLM's hybrid manager first buckets directly mergeable specs, then
    # splits all buckets to a common group size. The widest resulting group
    # defines physical bytes per shared block; shorter tails are padding.
    buckets = defaultdict(list)
    for spec in specs:
        buckets[spec.merge_key].append(spec)
    layer_buckets = list(buckets.values())
    min_layers = min(len(bucket) for bucket in layer_buckets)
    max_layers = max(len(bucket) for bucket in layer_buckets)
    group_size = max_layers if max_layers < min_layers * 1.5 else min_layers

    groups = []
    for bucket in layer_buckets:
        num_groups = _cdiv(len(bucket), group_size)
        for index in range(num_groups):
            members = tuple(bucket[index::num_groups])
            groups.append(_CacheGroup(members))
    return groups


def kv_cache_capacity(
    bundle,
    common: ShardConfig,
    max_model_len: int,
    available_memory_bytes: float,
    prefill: bool = False,
    routes=None,
    per_request_non_kv_bytes: float = 0.0,
) -> dict:
    """Return block allocation, admission concurrency, and serving batch."""
    if per_request_non_kv_bytes < 0:
        raise ValueError("per_request_non_kv_bytes must be non-negative")
    settings = scheduler_settings(bundle.raw, max_model_len)
    specs = _layer_cache_specs(
        bundle,
        common,
        max_model_len,
        prefill,
        routes,
        settings,
    )
    groups = _cache_groups(specs)
    if not groups:
        scheduler_batch_cap = (
            settings["max_prefills_per_batch"]
            if prefill
            else decode_scheduler_batch_cap(settings)
        )
        memory_limited_batch = (
            scheduler_batch_cap
            if per_request_non_kv_bytes == 0
            else int(
                max(available_memory_bytes, 0)
                // per_request_non_kv_bytes
            )
        )
        return {
            **settings,
            "capacity_source": "vllm_0_31_attention_free",
            "framework_exact_structure": True,
            "available_kv_bytes": int(max(available_memory_bytes, 0)),
            "bytes_per_block": 0,
            "num_gpu_blocks": 1,
            "blocks_per_request": 0,
            "admission_blocks_per_request": 0,
            "resident_blocks_per_request": 0,
            "max_kv_concurrency": float("inf"),
            "max_admission_concurrency": float("inf"),
            "max_resident_concurrency": float("inf"),
            "scheduler_batch_cap": scheduler_batch_cap,
            "per_request_non_kv_bytes": per_request_non_kv_bytes,
            "memory_limited_batch_size": memory_limited_batch,
            "batch_capacity_rule": (
                "attention_free_per_request_memory"
                if per_request_non_kv_bytes
                else "attention_free_scheduler_cap"
            ),
            "max_batch_size": min(
                memory_limited_batch, scheduler_batch_cap
            ),
            "cache_groups": [],
        }

    bytes_per_block = max(group.page_size_bytes for group in groups)
    num_blocks = int(max(available_memory_bytes, 0) // bytes_per_block)
    if settings["num_gpu_blocks_override"] is not None:
        num_blocks = settings["num_gpu_blocks_override"]
    admission_blocks_per_request = sum(
        group.blocks_per_request for group in groups
    )
    resident_blocks_per_request = sum(
        group.resident_blocks_per_request for group in groups
    )
    max_admission_concurrency = (
        num_blocks / admission_blocks_per_request
        if admission_blocks_per_request
        else float("inf")
    )
    max_resident_concurrency = (
        num_blocks / resident_blocks_per_request
        if resident_blocks_per_request
        else float("inf")
    )
    scheduler_batch_cap = (
        settings["max_prefills_per_batch"]
        if prefill
        else decode_scheduler_batch_cap(settings)
    )
    if prefill:
        block_limited_batch = int(max_admission_concurrency)
        batch_capacity_rule = "prefill_admission_worst_case"
    elif bundle.serving == "disaggregated":
        block_limited_batch = int(max_resident_concurrency)
        batch_capacity_rule = "disaggregated_decode_resident"
    elif num_blocks < admission_blocks_per_request:
        block_limited_batch = 0
        batch_capacity_rule = "colocated_one_admission_plus_resident"
    elif resident_blocks_per_request:
        block_limited_batch = 1 + (
            num_blocks - admission_blocks_per_request
        ) // resident_blocks_per_request
        batch_capacity_rule = "colocated_one_admission_plus_resident"
    else:
        block_limited_batch = scheduler_batch_cap
        batch_capacity_rule = "colocated_scheduler_cap"

    admission_bytes_per_request = (
        admission_blocks_per_request * bytes_per_block
        + per_request_non_kv_bytes
    )
    resident_bytes_per_request = (
        resident_blocks_per_request * bytes_per_block
        + per_request_non_kv_bytes
    )
    if per_request_non_kv_bytes == 0:
        byte_limited_batch = block_limited_batch
    elif prefill:
        byte_limited_batch = int(
            max(available_memory_bytes, 0)
            // admission_bytes_per_request
        )
    elif bundle.serving == "disaggregated":
        byte_limited_batch = int(
            max(available_memory_bytes, 0)
            // resident_bytes_per_request
        )
    elif available_memory_bytes < admission_bytes_per_request:
        byte_limited_batch = 0
    elif resident_bytes_per_request:
        byte_limited_batch = 1 + int(
            (
                available_memory_bytes
                - admission_bytes_per_request
            )
            // resident_bytes_per_request
        )
    else:
        byte_limited_batch = scheduler_batch_cap
    memory_limited_batch = min(
        block_limited_batch, byte_limited_batch
    )
    max_batch = min(memory_limited_batch, scheduler_batch_cap)

    # vLLM Neuron admits no more running requests than its worst-case admission
    # concurrency (the "Maximum concurrency" it logs at startup: every request
    # sized at max_model_len in every cache group). Resident (window-only)
    # blocks can make the block arithmetic look larger for hybrid sliding/global
    # KV models, but hardware never admits beyond the logged figure.
    admission_capped = False
    if not prefill and math.isfinite(max_admission_concurrency):
        admission_cap = int(max_admission_concurrency)
        if max_batch > admission_cap:
            max_batch = admission_cap
            admission_capped = True

    # NKI decode kernels shard the token dimension across the LNC cores of a
    # logical core and require T % LNC == 0 once the batch takes the kernel
    # path (T > 128). Round the batch down to that multiple.
    lnc = int(getattr(getattr(bundle, "hw", None), "lnc", None) or 1)
    lnc_rounded = False
    if (not prefill and lnc > 1 and max_batch > LNC_KERNEL_BATCH_THRESHOLD
            and max_batch % lnc):
        max_batch -= max_batch % lnc
        lnc_rounded = True

    return {
        **settings,
        "capacity_source": "vllm_0_31_block_allocator_model",
        "admission_capped": admission_capped,
        "lnc_rounded": lnc_rounded,
        "framework_exact_structure": True,
        "available_kv_bytes": int(max(available_memory_bytes, 0)),
        "bytes_per_block": bytes_per_block,
        "num_gpu_blocks": num_blocks,
        "allocated_kv_bytes": num_blocks * bytes_per_block,
        # Keep these compatibility fields tied to vLLM's conservative
        # admission/startup concurrency.
        "blocks_per_request": admission_blocks_per_request,
        "max_kv_concurrency": max_admission_concurrency,
        "admission_blocks_per_request": admission_blocks_per_request,
        "resident_blocks_per_request": resident_blocks_per_request,
        "max_admission_concurrency": max_admission_concurrency,
        "max_resident_concurrency": max_resident_concurrency,
        "scheduler_batch_cap": scheduler_batch_cap,
        "per_request_non_kv_bytes": per_request_non_kv_bytes,
        "admission_bytes_per_request": admission_bytes_per_request,
        "resident_bytes_per_request": resident_bytes_per_request,
        "block_limited_batch_size": block_limited_batch,
        "byte_limited_batch_size": byte_limited_batch,
        "memory_limited_batch_size": memory_limited_batch,
        "batch_capacity_rule": batch_capacity_rule,
        "max_batch_size": max(max_batch, 0),
        "cache_groups": [
            {
                "layer_count": len(group.layer_specs),
                "page_size_bytes": group.page_size_bytes,
                "blocks_per_request": group.blocks_per_request,
                "admission_blocks_per_request": group.blocks_per_request,
                "resident_blocks_per_request": (
                    group.resident_blocks_per_request
                ),
                "attention_variants": sorted(
                    {spec.variant for spec in group.layer_specs}
                ),
                "spec_kinds": sorted(
                    {spec.spec_kind for spec in group.layer_specs}
                ),
            }
            for group in groups
        ],
    }
