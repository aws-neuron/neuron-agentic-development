"""CLI: run the parallelism planner on a run-spec and print the plan.

    PYTHONPATH=$SKILL python3.12 -m planner ./agent_artifacts/tmp/my-model-run.json

The run-spec is REQUIRED and is a direct PATH -- the skill ships no model of its own to fall back
to, because a planner that silently analyzes some other model when you forget the argument is
worse than one that stops. The agent writes the run-spec (typically into agent_artifacts/tmp/,
beside the hf.json it references by bare filename); no environment variable names a run-spec.
samples/granite4-8b-walkthrough.md writes out a complete example.

The run-spec's ``serving`` field selects the planner automatically:

* ``colocated`` runs the global single-node planner and gates on both prefill and decode;
* ``disaggregated`` plans both DI roles: the prefill server (kv_producer, gated on TTFT and
  ranked by node input throughput) and the decode server (kv_consumer, the component-aware
  planner gated on ITL).

The caller never chooses a second planner command. SLA values come from the run-spec; CLI
flags may override them without changing the serving mode.

Generated artifacts go to ``<project root>/agent_artifacts/tmp``. The project root is the cwd
unless you name one with ``--project-root`` (or ``$NEURON_PROJECT_ROOT``) -- which is what you
want when the run-spec is read in place from a directory that is not your project.
"""

from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # scripts/ on path (siblings: entitlement_formulas)

from entitlement_formulas import (
    LEGACY_USABLE_FRACTION_MEMORY_POLICY,
    UNSUPPORTED_ARCHITECTURE_EXIT,
    UnsupportedArchitecture,
    unsupported_architecture_result,
    VLLM_NEURON_FIXED_HEADROOM_MEMORY_POLICY,
    VLLM_NEURON_MEMORY_POLICY,
    _validate_memory_budget_fields,
)
from planner.build import build_bundle, cell
from planner.plan import plan, GRID_AXES, DISABLED_AXES, set_disabled_axes
from planner.shard import ShardConfig
from planner.build import ep_default_enabled


def _parse_ints(value: str) -> tuple:
    out = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    if not out or any(item < 1 for item in out):
        raise argparse.ArgumentTypeError(
            "expected a comma-separated list of positive integers")
    return out


def _memory_budget_label(hw) -> str:
    """Describe the active memory-admission policy for diagnostics/tests."""
    policy = getattr(hw, "memory_budget_policy", VLLM_NEURON_MEMORY_POLICY)
    if policy == VLLM_NEURON_MEMORY_POLICY:
        return (f"KV budget=min(HBM*{hw.gpu_memory_utilization:g} - params, "
                f"HBM*{hw.gpu_memory_utilization:g}*{hw.kv_gmu_budget_cap_fraction:g})/core")
    if policy == VLLM_NEURON_FIXED_HEADROOM_MEMORY_POLICY:
        reserve_gib = (
            getattr(hw, "reserved_hbm_bytes_per_core", 0.0)
            / 1024**3
        )
        return f"HBM reserve={reserve_gib:g} GiB/core"
    if policy == LEGACY_USABLE_FRACTION_MEMORY_POLICY:
        return f"usable HBM={hw.usable_fraction:.0%}"
    raise ValueError(f"unknown memory_budget_policy {policy!r}")


def _run_cell(b, args) -> None:
    """--cell mode: evaluate ONE (config, bucket, bs, regime) and print its per-(component,
    layer-type) by_type breakdown -- the same table `planner.build.cell(...)['by_type']`
    produces, exposed on the CLI. This is the entitlement to compare against a single
    on-hardware run at the SAME (TP, CP, DP, bs, context) operating point (rather than the
    sweep's max-feasible-bs pick). Nothing is computed here that cell() doesn't already return.
    """
    ep = ep_default_enabled(b.arch) and "EP" not in DISABLED_AXES
    cfg = ShardConfig(TP=args.tp, CP=args.cp, DP=args.dp, ep_enabled=ep,
                      ep_degree=args.ep_degree if ep else None)
    c = cell(b, cfg, args.ctx, args.bs, args.prefill)
    regime = c["regime"]
    # --bs is one DP engine's batch; the mesh's DP engines all decode each step.
    otps = (cfg.DP * args.bs * 1e3 / c["step_ms"]) if c["step_ms"] > 0 else 0.0
    N = b.hw.cores_per_node
    tput_node = otps * N / cfg.world if cfg.world else 0.0
    ep_s = f" EP{c['ep_degree']}" if c["expert_parallel_enabled"] else ""

    print(f"=== {b.raw.get('model', args.runspec)} on {b.raw.get('hardware_name','hw')} "
          f"| cell TP{cfg.TP} CP{cfg.CP} DP{cfg.DP}{ep_s} bs{args.bs} ctx{args.ctx // 1024}k "
          f"regime={regime} ===")
    print(f"cores(world)={cfg.world}  step_ms={c['step_ms']:.3f}  comm_ms={c['comm_ms']:.3f}  "
          f"binding={c['binding']}")
    if c["expert_parallel_enabled"]:
        cb = c["comm_breakdown"]
        skews = [d.get("expert_load", {}).get("skew_factor") for d in (c.get("moe_dispatch") or {}).values()]
        skew = f" skew_factor={max(v for v in skews if v is not None):.3f}" if any(v is not None for v in skews) else ""
        print(f"expert parallel: pattern={cb['ep_pattern']} ep_ms={cb['ep_ms']:.3f} "
              f"(replaces {cb['tp_ms_replaced_by_expert_parallel']:.3f} ms of TP AllReduce){skew}")
    if not args.prefill:
        print(f"decode otps={otps:.0f}/replica  tput/node(x{N // cfg.world if cfg.world else 0})="
              f"{tput_node:.0f}")
    print()
    hdr = ("%-36s %6s %10s %10s %10s %9s %8s %8s %8s  %s"
           % ("component/type", "layers", "W_MB", "KV_MB", "Act_MB", "FLOP_G",
              "load_ms", "flop_ms", "time_ms", "bind"))
    print(hdr)
    print("-" * len(hdr))
    for k, v in c["by_type"].items():
        print("%-36s %6d %10.2f %10.1f %10.1f %9.3f %8.3f %8.3f %8.3f  %s"
              % (k, v["layers"], v["weight_bytes"] / 1e6, v["kv_bytes"] / 1e6,
                 v["component_activation_hbm_bytes"] / 1e6,
                 v["flops"] / 1e9, v["load_ms"], v["flop_ms"], v["time_ms"], v["bound"]))
    print("-" * len(hdr))
    print("%-36s %6s %10.2f %10.1f %10.1f %9.3f"
          % ("model total", "", c["per_device_weight_bytes"] / 1e6,
             c["per_device_kv_bytes"] / 1e6,
             c["per_device_activation_hbm_bytes"] / 1e6,
             c["per_device_flops"] / 1e9))


def _shown(path: str) -> str:
    """The clearest way to name `path` for a human: relative when it is under the cwd (the
    common ``agent_artifacts/tmp/...`` case), absolute otherwise. ``os.path.relpath`` on a temp
    dir or an absolute override yields a wall of ``../`` that nobody can read or copy."""
    ap = os.path.abspath(path)
    rel = os.path.relpath(ap)
    return rel if not rel.startswith(os.pardir) else ap


def _resolve_outdir(project_root_arg: str = None) -> str:
    """The artifacts destination, validated UP FRONT.

    A sweep takes minutes, so an unusable destination has to surface before the work rather than
    as a traceback after it -- and as a one-line message, since the fix (run from the project
    dir, pass --project-root, or set the override) is an operator action, not a bug report.
    """
    from planner.emit import artifacts_dir
    try:
        return artifacts_dir(project_root_arg)
    except RuntimeError as e:
        raise SystemExit("error: %s" % e)


def _print_summary(result: dict) -> None:
    """Print the planner table of ``result`` (the result.json document just written): a header
    with the SLAs, then per bucket the selected candidate -- PREFILL and DECODE lines for a
    disaggregated run -- and one row per other Pareto configuration at its top batch, best
    throughput first. A row over the SLA says so; when nothing meets the SLA the lead line
    reads ``NO PICK (<selection_status>) closest ...`` (``PREFILL``/``DECODE`` keep their role
    label) and shows the closest candidate with ``sla_met=False``. Throughput is per node for a
    colocated run and per server when the result carries a DI ``placement`` block."""
    def label(launch):
        out = f"TP{launch['tensor_parallel_size']}"
        if (launch.get("decode_context_parallel_size") or 1) > 1:
            out += f" CP{launch['decode_context_parallel_size']}"
        if (launch.get("data_parallel_size") or 1) > 1:
            out += f" x DP{launch['data_parallel_size']}"
        if launch.get("expert_parallel_enabled"):
            out += f" EP{launch['expert_parallel_size']}"
        for key, short in (("attention_dp_size", "attn_dp"), ("mlp_dp_size", "mlp_dp")):
            if ((launch.get("neuron_config") or {}).get(key) or 0) > 1:
                out += f" {short}={launch['neuron_config'][key]}"
        cores = launch["tensor_parallel_size"] * (launch.get("data_parallel_size") or 1)
        return f"{out:<14} cores={cores:<3}"
    def flag(c):
        return "" if c["meets_sla"] else " (misses SLA)"
    def shortfall(c):           # the closest candidate when none meets the SLA
        return max((abs(r["actual"] - r["target"]) / abs(r["target"])
                    for r in c["constraint_results"] if not r["met"]), default=0.0)

    prefill = result.get("prefill") or {}
    scope = "server" if result.get("placement") else "node"
    sla = {c["metric"]: c["value"] for c in result["selection_criteria"]["constraints"]}
    sla.update((prefill.get("selection_criteria") or {}).get("prefill_sla") or {})
    terms = [f"serving={result['serving']}"] + [text.format(sla[key]) for key, text in (
        ("prefill_ttft_ceiling_ms", "TTFT ceiling={:g} ms"),
        ("prefill_ttft_ms", "TTFT ceiling={:g} ms"),
        ("prefill_itps_floor", "ITPS floor={:g}"),
        ("prefill_input_throughput_tps", "ITPS floor={:g}"),
        ("decode_itl_ms", "ITL ceiling={:g} ms"),
        ("server_throughput_tps", "tput floor={:g} tok/s"),
    ) if isinstance(sla.get(key), (int, float))]
    buckets = sorted(int(key) for key in result["contexts"])
    unit = "k" if all(tokens % 1024 == 0 for tokens in buckets) else ""
    shown = [str(tokens // 1024 if unit else tokens) for tokens in buckets]
    launches = {c["configuration_id"]: c["launch"] for c in result["configurations"]}
    print(f"=== {result['model']} on {result['hardware']['name']} [{', '.join(terms)}] "
          f"grid={len(launches)} configs, buckets=[{', '.join(shown)}]{unit}")
    for tokens, short in zip(buckets, shown):
        print(f"--- {short}{unit} ---")
        pc = (prefill.get("contexts") or {}).get(str(tokens))
        if pc:
            by_id = {c["candidate_id"]: c for c in pc["candidates"]}
            lead = by_id.get(pc["selected_candidate_id"]) or by_id.get(pc["closest_candidate_id"])
            if lead is None:
                print(f"  PREFILL  none ({pc['selection_status']})")
            else:
                m = lead["metrics"]
                tag = ("" if lead["candidate_id"] == pc["selected_candidate_id"]
                       else f"({pc['selection_status']}) closest ")
                print(f"  PREFILL  {tag}{label(lead['configuration']['launch'])}"
                      f" TTFT={m['prefill_ttft_ms'] / 1000:.2f}s"
                      f" ceiling={pc['ttft_ceiling_ms'] / 1000:.2f}s"
                      f" input tok/s/{scope}={m['node_input_throughput_tps']:.0f}"
                      f" sla_met={lead['meets_sla']} bind={m['binding']}")
            for c in sorted((c for c in pc["candidates"] if c is not lead),
                            key=lambda c: -c["metrics"]["node_input_throughput_tps"]):
                m = c["metrics"]
                print(f"      {label(c['configuration']['launch'])}"
                      f" TTFT={m['prefill_ttft_ms'] / 1000:.2f}s"
                      f" input tok/s/{scope}={m['node_input_throughput_tps']:9.0f}"
                      f" bind={m['binding']}{flag(c)}")
        context = result["contexts"][str(tokens)]
        rows = context["pareto_candidates"]
        lead = next((c for c in rows if c["candidate_id"] == context["selected_candidate_id"]),
                    min(rows, key=shortfall) if rows else None)
        role = "DECODE  " if pc else "SELECTED"
        if lead is None:
            print(f"  {role} none ({context['selection_status']})")
            continue
        if lead["candidate_id"] != context["selected_candidate_id"]:
            role = f"{'DECODE  ' if pc else 'NO PICK '} ({context['selection_status']}) closest"
        m = lead["operating_point"]["metrics"]
        detail = (f" bs={lead['operating_point']['runtime']['recommended_max_num_seqs']}" if pc else
                  f" TTFT={m['prefill_ttft_ms'] / 1000:.2f}s" if "prefill_ttft_ms" in m else "")
        print(f"  {role} {label(launches[lead['configuration_id']])}{detail}"
              f" ITL={m['decode_itl_ms']:.0f}ms sla_met={lead['meets_sla']}"
              f" tput/{scope}={m['server_throughput_tps']:.0f}")
        top = {c["configuration_id"]: c         # the last row per configuration is its top batch
               for c in sorted(rows, key=lambda c: c["operating_point"]["system_batch"])
               if c["configuration_id"] != lead["configuration_id"]}
        for c in sorted(top.values(),
                        key=lambda c: -c["operating_point"]["metrics"]["server_throughput_tps"]):
            m = c["operating_point"]["metrics"]
            print(f"      {label(launches[c['configuration_id']])}"
                  f" bs={c['operating_point']['runtime']['recommended_max_num_seqs']:<4}"
                  f" ITL={m['decode_itl_ms']:6.1f}ms tput/{scope}={m['server_throughput_tps']:9.0f}"
                  f" bind={m['binding']}{flag(c)}")


def _refuse_unsupported_architecture(error, runspec: str, outdir: str) -> None:
    """Write result.json with status "unsupported_architecture" and exit non-zero. A stale
    execution_breakdown.json from an earlier run is removed so it cannot be read as this
    run's output."""
    import json
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "result.json")
    with open(path, "w") as handle:
        json.dump(unsupported_architecture_result(
            error, "neuron_parallelism_planner_result", runspec), handle, indent=2)
    stale = os.path.join(outdir, "execution_breakdown.json")
    if os.path.exists(stale):
        os.remove(stale)
    print(f"error: {error}", file=sys.stderr)
    print(f"wrote {_shown(path)}", file=sys.stderr)
    raise SystemExit(UNSUPPORTED_ARCHITECTURE_EXIT)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=(
            "Parallelism planner. Run-spec serving='colocated' selects global "
            "sharding; serving='disaggregated' plans the DI prefill server and the "
            "component-aware decode server."
        ))
    ap.add_argument("runspec", nargs="?", default=None,
                    help="path to a run-spec JSON. Typically the one the agent wrote into "
                         "agent_artifacts/tmp/ beside the hf.json it references. Required: there "
                         "is no default model, and no environment variable names a run-spec.")
    ap.add_argument("--project-root", default=None,
                    help="the PROJECT directory this run belongs to; generated artifacts land in "
                         "<project-root>/agent_artifacts/tmp/. Defaults to $NEURON_PROJECT_ROOT, "
                         "then to the cwd. Must already exist.")
    ap.add_argument(
        "--system-batches",
        type=_parse_ints,
        default=None,
        help=(
            "[disaggregated] optional comma-separated decode system batches; "
            "the planner derives the HBM-fitting ladder when omitted"
        ),
    )
    ap.add_argument("--prefill-itps-floor", type=float, default=None,
                    help="override the prefill TTFT SLA (input-tokens/s floor).")
    ap.add_argument("--prefill-ttft-ceiling-ms", type=float, default=None,
                    help="override the prefill TTFT SLA as a flat ceiling (ms) applied at every "
                         "context. Mutually exclusive with --prefill-itps-floor.")
    ap.add_argument("--decode-itl-ceiling-ms", type=float, default=None,
                    help="override the decode ITL ceiling (ms).")
    ap.add_argument(
        "--server-throughput-tps-floor",
        type=float,
        default=None,
        help=(
            "optional minimum per-node server throughput (tokens/s); "
            "candidates must also satisfy the latency SLA"
        ),
    )
    memory = ap.add_mutually_exclusive_group()
    memory.add_argument(
        "--reserved-headroom-gib",
        type=float,
        default=None,
        help=(
            "select the older vLLM-Neuron fixed-headroom admission "
            "(HBM - params - this headroom per logical core) instead of the default "
            "gpu_memory_utilization + KV-cap contract"
        ),
    )
    memory.add_argument(
        "--kv-cap-fraction",
        type=float,
        default=None,
        help=(
            "vLLM-Neuron VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION: cap the KV pool at this "
            "fraction of HBM*gpu_memory_utilization (default 0.30; overrides the run-spec)"
        ),
    )
    memory.add_argument(
        "--usable-fraction",
        type=float,
        default=None,
        help=(
            "explicitly select the legacy capacity-times-fraction sensitivity "
            "model instead of vLLM-Neuron admission"
        ),
    )
    # Per-axis enable/disable (TP/CP/DP/EP). A disabled axis is pinned to degree 1 (EP: off),
    # so it never appears in a planned config -- e.g. --disable-cp for TP-only planning.
    # Behavior is CLI-only: there is no environment variable for the grid. (PP is out of
    # scope entirely, so it has no flag.)
    for ax in GRID_AXES:
        g = ap.add_mutually_exclusive_group()
        g.add_argument("--disable-%s" % ax.lower(), dest="disable_%s" % ax.lower(),
                       action="store_true", default=None,
                       help="exclude %s from the parallelism grid (pin to 1)." % ax)
        g.add_argument("--enable-%s" % ax.lower(), dest="disable_%s" % ax.lower(),
                       action="store_false", default=None,
                       help="allow %s in the parallelism grid." % ax)
    # --cell: evaluate a SINGLE (config, bs, context) operating point and print its by_type
    # breakdown, then exit -- the entitlement to compare against one on-hardware run at that
    # exact point. Skips the sweep. Uses --tp/--cp/--dp/--bs/--ctx/--prefill below.
    ap.add_argument("--cell", action="store_true",
                    help="evaluate ONE (config, bs, context) cell and print its per-(component,"
                         " layer-type) by_type breakdown, then exit (no sweep). Pin the point "
                         "with --tp/--cp/--dp/--bs/--ctx/--prefill.")
    ap.add_argument("--tp", type=int, default=8, help="[--cell] tensor-parallel degree.")
    ap.add_argument("--cp", type=int, default=1, help="[--cell] context-parallel degree.")
    ap.add_argument("--dp", type=int, default=1, help="[--cell] data-parallel degree.")
    ap.add_argument("--ep-degree", type=int, default=None,
                    help="[--cell] expert-parallel degree for a MoE model (default: the "
                         "largest valid degree <= min(num_experts, TP*DP)).")
    ap.add_argument("--bs", type=int, default=16,
                    help="[--cell] batch size per DP engine.")
    ap.add_argument("--ctx", type=int, default=8192, help="[--cell] context length (tokens).")
    ap.add_argument("--prefill", action="store_true",
                    help="[--cell] evaluate the prefill regime (default: decode).")
    ap.add_argument("--emit", action="store_true",
                    help="deprecated compatibility flag; both serving modes always write "
                         "result.json and execution_breakdown.json.")
    ap.add_argument("--quiet", action="store_true", help="do not print the planner table.")
    ap.add_argument("--visualize", action="store_true",
                    help="write the roofline / Pareto / prefill figures (PNG) to the resolved "
                         "artifacts dir (needs matplotlib).")
    args = ap.parse_args()
    if not args.runspec:
        raise SystemExit(
            "error: a run-spec path is required. It names the model (HF config.json) and hardware "
            "constants; there is no default model, and no environment variable names one. The "
            "agent writes one (typically into agent_artifacts/tmp/); "
            "samples/granite4-8b-walkthrough.md writes out a complete example.")
    if not os.path.isfile(args.runspec):
        raise SystemExit(f"error: run-spec not found: {args.runspec}")
    # Validate the artifacts destination before the sweep, not after it.
    outdir = _resolve_outdir(args.project_root)

    # Apply per-axis flags (None = leave at default; nothing is disabled unless asked).
    disabled = set(DISABLED_AXES)
    for ax in GRID_AXES:
        val = getattr(args, "disable_%s" % ax.lower(), None)
        if val is True:
            disabled.add(ax)
        elif val is False:
            disabled.discard(ax)
    set_disabled_axes(disabled)

    try:
        b = build_bundle(args.runspec)
    except UnsupportedArchitecture as error:
        _refuse_unsupported_architecture(error, args.runspec, outdir)
    # CLI memory override (highest precedence). Fixed headroom is the vLLM-Neuron
    # runtime contract; usable-fraction remains an explicit legacy sensitivity mode.
    if args.usable_fraction is not None:
        if not 0 < args.usable_fraction <= 1:
            ap.error("--usable-fraction must be in (0, 1]")
        b.hw.memory_budget_policy = LEGACY_USABLE_FRACTION_MEMORY_POLICY
        b.hw.usable_fraction = args.usable_fraction
    if args.reserved_headroom_gib is not None:
        reserve = args.reserved_headroom_gib * 1024**3
        if reserve < 0 or reserve >= b.hw.hbm_capacity_bytes_per_core:
            ap.error(
                "--reserved-headroom-gib must be non-negative and smaller "
                "than logical-core HBM"
            )
        b.hw.memory_budget_policy = VLLM_NEURON_FIXED_HEADROOM_MEMORY_POLICY
        b.hw.reserved_hbm_bytes_per_core = reserve
        try:
            _validate_memory_budget_fields(
                b.hw,
                "--reserved-headroom-gib",
            )
        except ValueError as exc:
            ap.error(str(exc))
    if args.kv_cap_fraction is not None:
        b.hw.memory_budget_policy = VLLM_NEURON_MEMORY_POLICY
        b.hw.kv_gmu_budget_cap_fraction = args.kv_cap_fraction
        try:
            _validate_memory_budget_fields(b.hw, "--kv-cap-fraction")
        except ValueError as exc:
            ap.error(str(exc))

    # --cell: single-point entitlement breakdown, then exit (no sweep).
    if args.cell:
        _run_cell(b, args)
        return

    if args.prefill_itps_floor is not None and args.prefill_ttft_ceiling_ms is not None:
        ap.error("set only one of --prefill-itps-floor or --prefill-ttft-ceiling-ms.")
    # Flat TTFT ceiling: CLI flag > run-spec (b.prefill_ttft_ceiling_ms), unless a floor is
    # given on the CLI (which selects the context-scaled ceiling instead).
    if args.prefill_itps_floor is not None:
        itps, ttft_ceil = args.prefill_itps_floor, None
    elif args.prefill_ttft_ceiling_ms is not None:
        itps, ttft_ceil = b.prefill_itps_floor, args.prefill_ttft_ceiling_ms
    else:
        itps, ttft_ceil = b.prefill_itps_floor, b.prefill_ttft_ceiling_ms
    itl = args.decode_itl_ceiling_ms if args.decode_itl_ceiling_ms is not None else b.decode_itl_ceiling_ms
    throughput_floor = (
        args.server_throughput_tps_floor
        if args.server_throughput_tps_floor is not None
        else b.server_throughput_tps_floor
    )
    if throughput_floor is not None and throughput_floor <= 0:
        ap.error("--server-throughput-tps-floor must be positive")

    if b.serving == "disaggregated":
        if args.prefill_itps_floor is not None:
            b.prefill_itps_floor = itps
            b.prefill_ttft_ceiling_ms = None
        elif args.prefill_ttft_ceiling_ms is not None:
            b.prefill_ttft_ceiling_ms = ttft_ceil
        if args.visualize:
            ap.error(
                "--visualize is not yet supported by the "
                "disaggregated planner"
            )
        from planner.component_plan import run_disaggregated_plan
        result, _paths = run_disaggregated_plan(
            b,
            outdir=outdir,
            system_batches=args.system_batches,
            prefill_itps_floor=itps,
            decode_itl_ceiling_ms=itl,
            server_throughput_tps_floor=throughput_floor,
        )
        if not args.quiet:
            _print_summary(result)
        return

    if args.system_batches is not None:
        ap.error(
            "--system-batches applies only when run-spec "
            "serving='disaggregated'"
        )

    p = plan(b, serving="colocated", prefill_itps_floor=itps,
             decode_itl_ceiling_ms=itl,
             prefill_ttft_ceiling_ms=ttft_ceil,
             server_throughput_tps_floor=throughput_floor)

    from planner.emit import write_result_artifacts
    from planner.result import build_colocated_result
    result, execution_breakdown = (
        build_colocated_result(b, p)
    )
    write_result_artifacts(
        result,
        execution_breakdown,
        outdir=outdir,
    )
    if not args.quiet:
        _print_summary(result)

    if args.visualize:
        from planner.visualize import visualize
        for path in visualize(b, p, outdir):
            print(f"wrote {_shown(path)}")


if __name__ == "__main__":
    main()
