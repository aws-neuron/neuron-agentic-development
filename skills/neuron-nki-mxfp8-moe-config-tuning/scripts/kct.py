#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""kct.py: kernel config tuning engine (no kernel code change).

Replays the exact kernel calls a framework made (from a resolver call dump), searches each
call's config space in stages, and writes the winners as the framework's tuned-config JSON.
Kernel-specific work (keys, candidates, operands, the call itself, correctness) lives in a
plugin under plugins/; this file is kernel-agnostic. Run everything on the Trainium box, in
the training image and venv (compiler parity).

Subcommands:
  manifest  dump(s) -> call sites (deduped, counted, filtered), printed as a table
  plan      sites + results -> jobs for one stage (baseline|stock|neighbors|ratios|fused|finals)
  run       execute jobs: one pinned subprocess per job, neuron-explorer timing, resume-safe
  rank      per-site / per-key tables, items/min per stage, failures by type
  emit      finals medians -> tuned.json (+ tuned.provenance.json)
  doctor    environment checks (compiler, libraries, neuron-explorer, devices, trace cache)

See README.md for usage.
"""

import argparse
import collections
import datetime
import glob
import hashlib
import itertools
import json
import math
import os
import queue
import re
import shutil
import socket
import statistics
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import plugins  # noqa: E402
import kct_worker  # noqa: E402  (stdlib-only at import time: classify / err_code / err_msg)

WORKER = os.path.join(HERE, "kct_worker.py")
STAGES = ("baseline", "stock", "seeds", "neighbors", "ratios", "fused", "finals")
SCREEN_STAGES = ("baseline", "stock", "seeds", "neighbors", "ratios", "fused")
STATUSES = ("ok", "compile_fail", "wrong_output", "run_fail", "infra_fail")
IMAGE_ENV_VARS = ("KCT_IMAGE_TAG", "IMAGE_TAG", "NEURON_IMAGE_TAG", "CONTAINER_IMAGE")


# ----------------------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------------------
def now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def read_jsonl(path):
    out = []
    if not path or not os.path.exists(path):
        return out
    with open(path) as f:
        lines = [(i, ln.strip()) for i, ln in enumerate(f, 1) if ln.strip()]
    bad = []
    for j, (i, ln) in enumerate(lines):
        try:
            out.append(json.loads(ln))
        except json.JSONDecodeError:
            if j != len(lines) - 1:  # a torn last line from an interrupted writer is expected
                bad.append(i)
    if bad:
        print(f"WARNING: {path}: skipped {len(bad)} unparseable line(s) before the last "
              f"(line {', '.join(map(str, bad[:10]))}{', ...' if len(bad) > 10 else ''}); "
              "those measurements are lost", file=sys.stderr)
    return out


def write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")


def esig(e):
    """Signature of one entry (None = kernel default)."""
    return "default" if e is None else json.dumps(e, sort_keys=True)


def psig(phase_entries):
    """Signature of a job's phase-entry map {key: entry|None}."""
    return json.dumps({k: phase_entries[k] for k in sorted(phase_entries)}, sort_keys=True)


def short(s, n=10):
    return hashlib.sha1(s.encode()).hexdigest()[:n]


def median(xs):
    return statistics.median(xs) if xs else None


def load_manifest(path):
    with open(path) as f:
        return json.load(f)


def site_map(man):
    return {s["id"]: s for s in man["sites"]}


def plugin_for(site):
    return plugins.load(site["plugin"]) if site.get("plugin") else plugins.for_kernel(site["kernel"])


def compiler_version():
    try:
        from importlib.metadata import version

        return version("neuronx-cc")
    except Exception:  # noqa: BLE001
        pass
    try:
        out = subprocess.run([sys.executable, "-m", "pip", "show", "neuronx-cc"], capture_output=True, text=True,
                             timeout=60).stdout
        m = re.search(r"^Version:\s*(\S+)", out, re.M)
        return m.group(1) if m else None
    except Exception:  # noqa: BLE001
        return None


def image_tag(arg=None):
    if arg:
        return arg
    for v in IMAGE_ENV_VARS:
        if os.environ.get(v):
            return os.environ[v]
    return None


def explorer_bin():
    return shutil.which("neuron-explorer") or os.path.join(os.path.dirname(sys.executable), "neuron-explorer")


# ----------------------------------------------------------------------------------------
# results aggregation (shared by plan / rank / emit)
# ----------------------------------------------------------------------------------------
class Agg:
    """All measurements of one (site, phase-entry map)."""

    def __init__(self, entries):
        self.entries = entries
        self.lats = []  # passing latencies
        self.status = collections.Counter()  # per job (first line of a job)
        self.jobs = set()
        self.stages = set()
        self.check = None
        self.seed_src = set()

    @property
    def passed(self):
        return bool(self.lats)

    @property
    def best(self):
        return min(self.lats) if self.lats else None

    @property
    def med(self):
        return median(self.lats)

    @property
    def only_infra(self):
        return set(self.status) <= {"infra_fail"}


def stage_match(r, stages):
    """True if a result belongs to one of ``stages``, given as stage names (finals: every finals
    round) or job_id tags (finals2: only that round)."""
    return r.get("stage") in stages or (r.get("tag") or r["job_id"].split(":", 1)[0]) in stages


def final_status(results):
    """{job_id: status of its latest attempt} (a re-queued infra_fail job counts as its retry)."""
    out = {}
    for r in results:
        out[r["job_id"]] = r.get("status")
    return out


def aggregate(results, stages=None):
    """{site_id: {psig: Agg}} from result lines (optionally only the given stages)."""
    out = collections.defaultdict(dict)
    fin = final_status(results)
    for r in results:
        if stages and not stage_match(r, stages):
            continue
        ents = r.get("entries") or {}
        a = out[r["site_id"]].setdefault(psig(ents), Agg(ents))
        if r["job_id"] not in a.jobs:
            a.jobs.add(r["job_id"])
            a.status[fin[r["job_id"]]] += 1
        a.stages.add(r.get("stage"))
        if r.get("status") == "ok" and r.get("latency_us") is not None:
            a.lats.append(float(r["latency_us"]))
            a.check = a.check or r.get("check")
        for src in (r.get("seed_src") or "").split(","):
            if src:
                a.seed_src.add(src)
    return out


def load_seed_files(spec):
    """[(label, {key: entry})] from a comma list of tuned-config JSON files."""
    out = []
    for path in [p for p in (spec or "").split(",") if p]:
        with open(path) as f:
            table = json.load(f)
        if not isinstance(table, dict):
            sys.exit(f"--seed-json {path}: expected a {{key: entry}} object")
        out.append((os.path.basename(path), table))
    return out


def seed_tuples(site, P, seeds):
    """{psig: (map, [source labels])} built from the seed files for this site, plus rejections.

    Per file: single-phase sites get {key: entry}; multi-phase sites get the file's full map (every
    key the file has, the rest at default) and each of its phases alone with the others at default.
    Entries the plugin rejects (legal()) are skipped and reported.
    """
    keys = P.site_phases(site)
    out, rejected = collections.OrderedDict(), []
    norm = getattr(P, "normalize", lambda e: e)
    check = getattr(P, "entry_legal", None)
    for label, table in seeds:
        ents = {}
        for k in keys:
            if table.get(k) is None:
                continue
            ok, why = check(site, k, table[k]) if check else (True, "")
            e = norm(table[k])
            if ok:
                ents[k] = e
            else:
                rejected.append(f"{site['id']}:{k} from {label}: {why}")
        if not ents:
            continue
        maps = []
        if len(keys) > 1 and len(ents) > 1:
            maps.append({k: ents.get(k) for k in keys})
        for k, e in ents.items():
            maps.append({kk: (e if kk == k else None) for kk in keys})
        for m in maps:
            rec = out.setdefault(psig(m), (m, []))
            if label not in rec[1]:
                rec[1].append(label)
    return out, rejected


def all_default(site, P):
    return {k: None for k in P.site_phases(site)}


def best_map(site_aggs):
    """Entries of the site's best passing phase-entry map (by screening latency), or None."""
    passing = [a for a in site_aggs.values() if a.passed]
    return dict(min(passing, key=lambda a: a.best).entries) if passing else None


def ranked_for(site, P, site_aggs, context=None, owned=None):
    """The plugin's ``ranked`` input for one site.

    ``context`` ({key: entry|None}, default all-default) is what the other phases are held at:
    by_key[k] ranks the maps that differ from ``context`` only in phase k (plus ``context`` itself),
    best first; tried[k] holds the entries of phase k already measured in that context.
    """
    keys = P.site_phases(site)
    context = dict(context) if context else {k: None for k in keys}
    by_key = {k: [] for k in keys}
    tried = {k: set() for k in keys}
    for a in site_aggs.values():
        diff = [k for k in keys if esig(a.entries.get(k)) != esig(context.get(k))]
        if len(diff) > 1:
            continue
        for k in keys:
            if diff and diff[0] != k:
                continue
            e = a.entries.get(k)
            if not a.only_infra:
                tried[k].add(esig(e))
            if a.passed:
                by_key[k].append({"entry": e, "latency_us": a.best, "median_us": a.med, "n": len(a.lats)})
    for k in keys:
        by_key[k].sort(key=lambda r: r["latency_us"])
    return {"by_key": by_key, "tried": tried, "aggs": site_aggs, "context": context,
            "owned": set(keys) if owned is None else set(owned)}


def key_owners(sites, P_of):
    """{key: site id that screens it}. A key shared by several sites (e.g. a prequant forward key
    that is also a fused-backward dX key) is screened once, in the site with the fewest phases
    (ties: lowest id); the others get its top-k in `fused` and measure it in context in finals."""
    owners = {}
    for s in sorted(sites, key=lambda s: (len(P_of[s["id"]].site_phases(s)), s["id"])):
        for k in P_of[s["id"]].site_phases(s):
            owners.setdefault(k, s["id"])
    return owners


def job_tag(job_id):
    return job_id.split(":", 1)[0]


def varied_keys(entries, context):
    return [k for k in entries if esig(entries.get(k)) != esig((context or {}).get(k))]


def round_gains(results, site_id, keys, stage="neighbors"):
    """[(tag, key, before_us, round_best_us, gain)] per round (job_id tag) of ``stage`` on a site.

    before = the site's best passing latency from jobs that started before the round;
    round_best = the best latency of the round's jobs that varied ``key``.
    """
    rs = [r for r in results if r["site_id"] == site_id]
    rounds = collections.OrderedDict()
    for r in sorted((r for r in rs if r.get("stage") == stage), key=lambda r: r.get("ts_start") or ""):
        rounds.setdefault(job_tag(r["job_id"]), []).append(r)
    out = []
    for tag, rows in rounds.items():
        t0 = min(r.get("ts_start") or "" for r in rows)
        prior = [r["latency_us"] for r in rs if r.get("status") == "ok" and r.get("latency_us") is not None
                 and job_tag(r["job_id"]) != tag and (r.get("ts_start") or "") < t0]
        before = min(prior) if prior else None
        for k in keys:
            mine = [r["latency_us"] for r in rows if r.get("status") == "ok" and r.get("latency_us") is not None
                    and k in (r.get("varies") or _infer_varies(r, keys))]
            if not mine:
                continue
            rb = min(mine)
            gain = max(0.0, (before - rb) / before) if before else None
            out.append((tag, k, before, rb, gain))
    return out


def _infer_varies(r, keys):
    nonnull = [k for k in keys if (r.get("entries") or {}).get(k) is not None]
    return nonnull if len(keys) == 1 or len(nonnull) == 1 else []


# ----------------------------------------------------------------------------------------
# manifest
# ----------------------------------------------------------------------------------------
def _executed_keys(paths):
    keys = set()
    for p in paths or ():
        with open(p) as f:
            for ln in f:
                ln = ln.strip()
                if ln.startswith("{"):
                    try:
                        keys.update(json.loads(ln).get("keys") or ())
                        continue
                    except json.JSONDecodeError:
                        pass
                keys.update(re.findall(r"key=(\S+)", ln))
    return keys


def record_sig(r):
    body = {"kernel": r["kernel"], "operands": r.get("operands", {}), "kwargs": r.get("kwargs", {})}
    return body, short(json.dumps(body, sort_keys=True), 16)


def build_sites(records):
    """Dedupe dump records into sites. Count = number of identical records."""
    groups = collections.OrderedDict()
    for r in records:
        body, fullsig = record_sig(r)
        g = groups.setdefault(fullsig, dict(body, keys=list(r.get("keys", [])), count=0, fullsig=fullsig, hits=[]))
        g["count"] += 1
        if r.get("hits"):
            g["hits"] = [bool(x) or bool(y) for x, y in itertools.zip_longest(g["hits"], r["hits"], fillvalue=False)]
        if list(r.get("keys", [])) != g["keys"]:
            g.setdefault("key_variants", []).append(r.get("keys"))
    sites = []
    for i, g in enumerate(groups.values()):
        g["id"] = f"s{i:02d}"
        sites.append(g)
    return sites


def periodic_blocks(seq, max_period=64):
    """Greedy periodic compression of a sequence: [(period, repeats)], longest coverage first."""
    out, i, n = [], 0, len(seq)
    while i < n:
        best = None
        for p in range(1, min(max_period, (n - i) // 2) + 1):
            if seq[i:i + p] != seq[i + p:i + 2 * p]:
                continue
            r = 2
            while i + (r + 1) * p <= n and seq[i + r * p:i + (r + 1) * p] == seq[i:i + p]:
                r += 1
            if best is None or r * p > best[0] * best[1]:
                best = (p, r)
        if best:
            out.append((seq[i:i + best[0]], best[1]))
            i += best[0] * best[1]
        else:
            out.append((seq[i:i + 1], 1))
            i += 1
    return out


def calls_per_step(call_order):
    """{site id: executed calls per training step}, from the per-layer blocks of the call order.

    A compiled graph is traced more than once (the dump's forward block can repeat 3x the layer
    count), so raw record counts over-weight forward sites. Each distinct repeating block is one
    graph's per-layer call sequence; it executes once per layer per step, and the layer count is
    the smallest repeat count. Returns {} when the order has no repeating block (then use count)."""
    reps = [(min(tuple(b[i:] + b[:i]) for i in range(len(b))), r)  # rotation-canonical
            for b, r in periodic_blocks(list(call_order)) if r >= 2]
    if not reps:
        return {}
    layers = min(r for _, r in reps)
    calls = collections.Counter()
    for b in dict.fromkeys(b for b, _ in reps):
        for sid in b:
            calls[sid] += layers
    return dict(calls)


def weight(s):
    """A site's share of step time per unit kernel time: executed calls per step, else record count."""
    return s.get("calls") or s["count"]


TRACE_ONLY_RATIO = 10  # a site called >= 10x less often than the median site is trace-only


def trace_only_flags(sites, P_of):
    """{site id: reason} for sites that look trace-only (traced on un-sharded shapes, never run).

    1. Count: the site's count is <= median(count) / TRACE_ONLY_RATIO (a trace-only site appears
       once per compile; executed sites once per layer).
    2. Un-sharded weight (supporting evidence): its weight [out, in] equals another site's weight
       with one dim multiplied by an integer >= 2 (the TP degree) while the other site is called
       >= TRACE_ONLY_RATIO times more often.
    """
    counts = sorted(s["count"] for s in sites)
    if not counts:
        return {}
    med = statistics.median(counts)
    wd = {}
    for s in sites:
        P = P_of.get(s["id"])
        try:
            wd[s["id"]] = tuple(P.weight_dims(s)) if P is not None and hasattr(P, "weight_dims") else None
        except Exception:  # noqa: BLE001
            wd[s["id"]] = None
    out = {}
    for s in sites:
        why = []
        if med >= TRACE_ONLY_RATIO and s["count"] * TRACE_ONLY_RATIO <= med:
            why.append(f"count {s['count']} vs median {med:g}")
        w = wd.get(s["id"])
        matches = []
        for t in sites:
            v = wd.get(t["id"])
            if not w or not v or t is s or t["count"] < s["count"] * TRACE_ONLY_RATIO:
                continue
            for i in (0, 1):
                if w[1 - i] == v[1 - i] and v[i] and w[i] % v[i] == 0 and w[i] // v[i] >= 2:
                    matches.append((w[i] // v[i], t["id"], v))
        if matches:
            k, tid, v = min(matches)
            why.append(f"un-sharded weight {list(w)} = {k}x {list(v)} of {tid}")
        if why:
            out[s["id"]] = "trace-only? " + "; ".join(why)
    return out


def cmd_manifest(a):
    records = []
    for d in a.dump:
        records += [r for r in read_jsonl(d) if "kernel" in r]
    if not records:
        sys.exit(f"no records in {a.dump}")
    if a.site_kwargs:  # before dedupe, so they are part of each site's fullsig (operand cache, seed)
        extra = json.load(open(a.site_kwargs))
        for r in records:
            r.setdefault("kwargs", {}).update(extra)
    sites = build_sites(records)
    executed = _executed_keys(a.executed)
    unsharded = {tuple(int(x) for x in s.lower().split("x")) for s in (a.drop_unsharded or "").split(",") if s}
    P_of = {}
    for s in sites:
        try:
            P_of[s["id"]] = plugins.for_kernel(s["kernel"])
        except KeyError:
            pass
    suspects = trace_only_flags(sites, P_of)
    kept, dropped = [], []
    for s in sites:
        reason = None
        try:
            P = plugins.for_kernel(s["kernel"])
            s["plugin"] = P.__name__.rsplit(".", 1)[-1]
        except KeyError as e:
            reason = str(e)
            P = None
        if P is not None:
            try:
                s["info"] = P.describe(s)
            except Exception as e:  # noqa: BLE001
                s["info"] = []
                reason = f"describe failed: {type(e).__name__}: {e}"
            s["problems"] = P.validate_site(s)
            if s["problems"] and not a.keep_invalid and not reason:
                reason = "untunable: " + "; ".join(s["problems"])
            if hasattr(P, "filled_defaults"):
                s["filled_defaults"] = P.filled_defaults(s)
        if not reason and executed and not set(s["keys"]) & executed:
            reason = "trace-only (keys never executed)"
        if not reason and unsharded and P is not None and hasattr(P, "weight_dims"):
            try:
                if tuple(P.weight_dims(s)) in unsharded:
                    reason = f"trace-only (un-sharded weight {P.weight_dims(s)})"
            except Exception:  # noqa: BLE001
                pass
        if not reason and s["id"] in suspects:
            # A low count alone also fits real sites of a minority layer type (e.g. a few dense
            # layers in an MoE model); only the un-sharded-weight evidence is strong enough to drop.
            if a.keep_trace_only or "un-sharded weight" not in suspects[s["id"]]:
                s["warning"] = suspects[s["id"]]
            else:
                reason = suspects[s["id"]] + " (auto-dropped; --keep-trace-only keeps it)"
        hay = [s["id"], s["kernel"], s["fullsig"]] + list(s["keys"])
        if not reason and a.keep and not any(re.search(a.keep, h) for h in hay):
            reason = f"--keep {a.keep!r} did not match"
        if not reason and a.drop and any(re.search(a.drop, h) for h in hay):
            reason = f"--drop {a.drop!r} matched"
        if reason:
            s["dropped"] = reason
            dropped.append(s)
        else:
            kept.append(s)
    # call_order: the site of every dumped call, in trace order (kept sites only). Its periodic blocks are the per-layer
    # call sequences, which the framework's in-graph tooling uses to attribute profiled kernel invocations to sites.
    id_of = {s["fullsig"]: s["id"] for s in kept}
    call_order = [id_of[sig] for sig in (record_sig(r)[1] for r in records) if sig in id_of]
    calls = calls_per_step(call_order)
    for s in kept:
        if s["id"] in calls:
            s["calls"] = calls[s["id"]]
    # Count variants (dense MoE: the balanced receive count, plus one per tail size with --tails)
    expanded = []
    for s in kept:
        P = plugin_for(s)
        vs = P.expand_site(s, tails=a.tails, full=a.full_count) if hasattr(P, "expand_site") else [s]
        for i, v in enumerate(vs):
            if v is not s:
                v["fullsig"] = record_sig(v)[1]
                v["info"] = P.describe(v)
            if i:
                v["id"] = f"{s['id']}t{i}"
                v["calls"] = 1  # how often a tail runs depends on routing skew: set it with --calls
                v["warning"] = "tail count variant: calls/step unknown (1); set it with --calls"
            expanded.append(v)
    kept = expanded
    for item in (a.calls or "").split(","):  # hand-set executed calls/step, e.g. when the dump has no layer blocks
        if item:
            sid, n = item.split("=")
            hit = [s for s in kept if s["id"] == sid]
            for s in hit:
                s["calls"] = int(n)
                s.pop("warning", None)
            if not hit:  # a typo here would leave the site at its default weight and skew the emit prediction
                print(f"WARNING: --calls {sid}={n} matches no kept site (kept: {', '.join(s['id'] for s in kept)})",
                      file=sys.stderr)
    if a.proxy:
        for s in list(kept):
            P = plugin_for(s)
            p = P.proxy_site(s, a.proxy) if hasattr(P, "proxy_site") else None
            if not p:
                continue
            p.update(id=s["id"] + "p", proxy_of=s["id"], screen_only=True, keys=list(s["keys"]),
                     count=s["count"], hits=[])
            p["fullsig"] = record_sig(p)[1]
            if s.get("calls"):
                p["calls"] = s["calls"]
            p["info"] = P.describe(p)
            s["proxy"] = p["id"]
            kept.append(p)
    man = {"version": 1, "created": now(), "host": socket.gethostname(), "dumps": [os.path.abspath(d) for d in a.dump],
           "records": len(records), "sites": kept, "dropped": dropped, "call_order": call_order}
    with open(a.out, "w") as f:
        json.dump(man, f, indent=1, sort_keys=True)
    print_manifest(man)
    print(f"\n{len(records)} records -> {len(sites)} sites: {len(kept)} kept, {len(dropped)} dropped -> {a.out}")
    auto = [s for s in dropped if s["id"] in suspects and "auto-dropped" in s.get("dropped", "")]
    if auto:
        print(f"WARNING: auto-dropped {len(auto)} site(s) that look trace-only: {', '.join(s['id'] for s in auto)}. "
              "Confirm their weights are un-sharded copies of executed sites (below); --keep-trace-only keeps them.")
        dims = sorted({f"{d[0]}x{d[1]}" for s in auto if hasattr(plugin_for(s), "weight_dims")
                       for d in [plugin_for(s).weight_dims(s)]})
        if dims:
            print(f"  un-sharded weight shapes of those sites: --drop-unsharded {','.join(dims)}")
    warn = [s for s in kept if s.get("warning")]
    if warn:
        print(f"WARNING: kept {len(warn)} site(s) with a low call count (a minority layer type, or trace-only; drop with --drop-unsharded or --drop if they never execute): "
              + ", ".join(f"{s['id']} ({s['warning']})" for s in warn))


def print_manifest(man):
    rows = [("site", "kernel", "count", "calls/step", "keys (eM x K x eN per phase)", "note")]
    for s in man["sites"] + man.get("dropped", []):
        note = s.get("dropped", "") or s.get("warning", "")
        if not note and s.get("filled_defaults"):
            note = "filled: " + ",".join(s["filled_defaults"])
        rows.append((s["id"], s["kernel"], str(s["count"]), str(s.get("calls", "-")), " | ".join(s["keys"]), note))
    w = [max(len(r[i]) for r in rows) for i in range(4)]
    for r in rows:
        print("  ".join(r[i].ljust(w[i]) for i in range(4)) + "  " + r[4])


# ----------------------------------------------------------------------------------------
# plan
# ----------------------------------------------------------------------------------------
def base_tuple(site, P, overlay):
    t = all_default(site, P)
    for k in t:
        if overlay and overlay.get(k) is not None:
            t[k] = overlay[k]
    return t


def fused_tuples(site, P, rankings, k, context=None, max_keys=3, site_aggs=None):
    """Top-k x top-k phase pairs (plus the default per phase). ``rankings`` is a list of
    {key: [ranked rows]} sources, most relevant first (best-pair context, default context, and the
    owner site's ranking for a key screened elsewhere); each phase takes k distinct entries.

    Sites with more than two phase keys (e.g. a four-phase MoE backward plus its kernel-wide knobs)
    would explode as a full product, so: per key, its gain = the context's latency minus the best
    other entry's (from the best-map context); the ``max_keys`` keys that gained most take
    (context entry + top-k) each, the rest stay at the context; plus the "greedy" map of every
    key's best entry measured against the kernel default (independent winners combined)."""
    keys = P.site_phases(site)
    if len(keys) < 2:
        return []
    if len(keys) > 2 and context is not None:
        src0 = rankings[0] if rankings else {}
        gains, opts = {}, {}
        for key in keys:
            rows = src0.get(key, [])
            ctx_rows = [r for r in rows if esig(r["entry"]) == esig(context.get(key))]
            others = [r for r in rows if esig(r["entry"]) != esig(context.get(key))]
            seen, o = {esig(context.get(key))}, [context.get(key)]
            for src in rankings:
                for r in src.get(key, []):
                    if len(o) == k + 1:
                        break
                    if esig(r["entry"]) not in seen:
                        seen.add(esig(r["entry"]))
                        o.append(r["entry"])
            opts[key] = o
            gains[key] = (ctx_rows[0]["latency_us"] - others[0]["latency_us"]) if (ctx_rows and others) else 0.0
        chosen = [x for x in sorted(keys, key=lambda x: -gains[x]) if len(opts[x]) > 1][:max_keys]
        out = []
        for combo in itertools.product(*[opts[x] for x in chosen]):
            out.append(dict(context, **dict(zip(chosen, combo))))
        if len(rankings) > 1:  # greedy: each key's best against the kernel default
            greedy = {key: (rankings[1].get(key) or [{"entry": None}])[0]["entry"] for key in keys}
            out.append(greedy)
        uniq, seen = [], set()
        for t in out:
            if psig(t) not in seen:
                seen.add(psig(t))
                uniq.append(t)
        return uniq
    per_key = []
    for key in keys:
        seen, opts = {"default"}, [None]
        for src in rankings:
            for r in src.get(key, []):
                if len(opts) == k + 1:
                    break
                if r["entry"] is not None and esig(r["entry"]) not in seen:
                    seen.add(esig(r["entry"]))
                    opts.append(r["entry"])
        per_key.append(opts)
    return [dict(zip(keys, combo)) for combo in itertools.product(*per_key)]


def finals_tuples(site, P, site_aggs, top, base):
    passing = sorted((a for a in site_aggs.values() if a.passed), key=lambda a: a.best)
    out, seen = [base], {psig(base)}
    for a in passing:
        if psig(a.entries) not in seen:
            seen.add(psig(a.entries))
            out.append(a.entries)
        if len(out) == top + 1:
            break
    return out


def add_shared_key_crosses(chosen, sites, cap):
    """For keys shared by several sites, measure each site with the other sites' picks for that
    key too, so emit can choose one entry per key from measured data (call-count weighted)."""
    key_sites = collections.defaultdict(list)
    for sid, tuples in chosen.items():
        for k in tuples[0]:
            key_sites[k].append(sid)
    for k, sids in key_sites.items():
        if len(sids) < 2:
            continue
        union = []
        for sid in sids:
            for t in chosen[sid]:
                if t.get(k) is not None and esig(t[k]) not in {esig(u) for u in union}:
                    union.append(t[k])
        for sid in sids:
            have = {esig(t.get(k)) for t in chosen[sid]}
            best = chosen[sid][1] if len(chosen[sid]) > 1 else chosen[sid][0]
            added = 0
            for e in union:
                if esig(e) in have or added >= cap:
                    continue
                t = dict(best, **{k: e})
                if psig(t) not in {psig(x) for x in chosen[sid]}:
                    chosen[sid].append(t)
                    added += 1


def cmd_plan(a):
    man = load_manifest(a.manifest)
    sites = site_map(man)
    full_map = dict(sites)
    if a.sites:
        want = set(a.sites.split(","))
        want |= {full_map[w]["proxy"] for w in list(want) if w in full_map and full_map[w].get("proxy")}
        sites = {k: v for k, v in sites.items() if k in want}
    screening = a.stage in SCREEN_STAGES and not a.exact
    # Proxy routing: screening stages run on a site's proxy, finals on the exact call.
    if screening:
        sites = {k: v for k, v in sites.items() if not (v.get("proxy") and v["proxy"] in full_map)}
    else:
        sites = {k: v for k, v in sites.items() if not v.get("screen_only")}
    results = read_jsonl(a.results)
    aggs = aggregate(results)
    overlay = json.load(open(a.base_overlay)) if a.base_overlay else None
    reps = a.reps or (3 if a.stage in ("baseline", "finals") else 1)
    tag = a.tag or a.stage
    all_sites = man["sites"]
    P_of = {s["id"]: plugin_for(s) for s in all_sites}
    owner_pool = [s for s in all_sites if (not (s.get("proxy") and s["proxy"] in full_map)) == screening
                  or not (s.get("proxy") or s.get("screen_only"))]
    owners = {} if a.screen_shared_everywhere else key_owners(owner_pool, P_of)
    chosen, contexts, skipped = {}, {}, []
    seeds = load_seed_files(a.seed_json) if a.stage == "seeds" else []
    seed_srcs, rejected_seeds = {}, []
    for sid, site in sites.items():
        P = P_of[sid]
        keys = P.site_phases(site)
        site_aggs = aggs.get(sid, {})
        # finals of a site screened on its proxy: candidates come from the proxy's screening results
        rank_aggs = aggs.get(site["proxy"], {}) if (a.stage == "finals" and site.get("proxy")) else site_aggs
        base = base_tuple(site, P, overlay)
        # A key is screened here unless another planned site owns it.
        owned = {k for k in keys if owners.get(k, sid) == sid or owners.get(k) not in sites}
        # Multi-phase sites: hold the other phases at the best measured map, not at default.
        context = best_map(site_aggs) if (len(keys) > 1 and a.seed_context == "best") else None
        context = context or {k: None for k in keys}
        if a.stage == "neighbors" and a.stop_gain > 0:
            last = {}
            for t, k, before, rb, gain in round_gains(results, sid, keys):
                last[k] = (t, gain)
            for k in sorted(owned):
                if k in last and last[k][1] is not None and last[k][1] < a.stop_gain:
                    owned.discard(k)
                    skipped.append(f"{sid}:{k} (round {last[k][0]} gained {last[k][1] * 100:.2f}%)")
        seed_src = {}
        if a.stage == "seeds":
            if not seeds:
                sys.exit("plan --stage seeds needs --seed-json a.json[,b.json...]")
            context = {k: None for k in keys}
            built, rej = seed_tuples(site, P, seeds)
            rejected_seeds += rej
            tuples = [m for m, _ in built.values()]
            seed_src = {psig(m): ",".join(srcs) for m, srcs in built.values()}
            seed_srcs[sid] = seed_src
        elif a.stage == "baseline":
            tuples = [base]
        elif a.stage == "fused":
            srcs = [ranked_for(site, P, site_aggs, context)["by_key"], ranked_for(site, P, site_aggs)["by_key"]]
            for k in keys:  # a key screened in its owner site: take the owner's ranking too
                o = owners.get(k)
                if o and o != sid and o in site_map(man):
                    osite = site_map(man)[o]
                    srcs.append({k: ranked_for(osite, P_of[o], aggs.get(o, {}))["by_key"].get(k, [])})
            tuples = fused_tuples(site, P, srcs, a.top or (2 if len(keys) > 2 else 4), context=context,
                                  max_keys=a.fused_keys, site_aggs=site_aggs)
        elif a.stage == "finals":
            tuples = finals_tuples(site, P, rank_aggs, a.top or 4, base)
            for inc in (a.include_json or "").split(","):  # e.g. an existing tuned JSON, re-measured alongside
                if inc:
                    ov = json.load(open(inc))
                    t = {k: ov.get(k) for k in keys}
                    if any(v is not None for v in t.values()) and psig(t) not in {psig(x) for x in tuples}:
                        tuples.append(t)
        else:
            if not owned:
                continue
            tuples = P.candidates(site, a.stage, ranked_for(site, P, site_aggs, context, owned), a) or []
        if a.stage not in ("baseline", "finals"):
            # never re-measure a phase-entry map that already has a (non-infra) result
            tuples = [t for t in tuples if psig(t) not in site_aggs or site_aggs[psig(t)].only_infra]
        if tuples:
            chosen[sid] = tuples
            contexts[sid] = context
    for line in skipped:
        print(f"  stop rule: skip {line}")
    for line in rejected_seeds:
        print(f"  seed rejected (illegal): {line}")
    if rejected_seeds:
        print("  WARNING: the seeds jobs do NOT reproduce the seed JSON: the rejected entries run at the defaults here,\n"
              "  while the kernel may still accept them in training (e.g. a JSON tuned for the other weight layout).\n"
              "  Don't read seed-vs-tuned gains as gains over that JSON; compare the JSONs by step time (Step 5).")
    if a.stage == "finals":
        add_shared_key_crosses(chosen, sites, a.cross_cap)
    jobs = []
    for rep in range(reps):
        for sid, tuples in chosen.items():
            for t in tuples:
                job = {"job_id": f"{tag}:{sid}:{short(psig(t))}:r{rep}", "site_id": sid, "phase_entries": t,
                       "rep": rep, "stage": a.stage, "tag": tag, "varies": varied_keys(t, contexts.get(sid))}
                if sid in seed_srcs:
                    job["seed_src"] = seed_srcs[sid].get(psig(t))
                jobs.append(job)
    write_jsonl(a.out, jobs)
    per_site = collections.Counter(j["site_id"] for j in jobs)
    for sid in sorted(per_site):
        print(f"  {sid}  {per_site[sid]:4d} jobs  {' | '.join(sites[sid]['keys'])}")
    print(f"{a.stage}: {len(jobs)} jobs ({len(chosen)} sites, {reps} rep(s), rep-major) -> {a.out}")


# ----------------------------------------------------------------------------------------
# run
# ----------------------------------------------------------------------------------------
def parse_cores(spec, parallel):
    if spec in (None, "", "auto"):
        n_dev, per = device_layout()
        return auto_cores(n_dev, per, parallel)
    out = []
    for part in spec.split(","):
        rng, _, step = part.partition(":")
        if "-" in rng:
            lo, hi = (int(x) for x in rng.split("-"))
            out += list(range(lo, hi + 1, int(step or 1)))
        else:
            out.append(int(rng))
    return out[:parallel]


def auto_cores(n_dev, per, parallel):
    """Spread ``parallel`` jobs evenly over devices: one per device first, then a second slot per
    device at the farthest logical core (trn3 LNC2, 16x4: --parallel 32 -> 0,4,...,60,2,6,...,62)."""
    if not n_dev:
        return list(range(parallel))
    slots = min(per, -(-parallel // n_dev))
    stride = max(1, per // slots)
    cores = [d * per + j * stride for j in range(slots) for d in range(n_dev)]
    return cores[:parallel]


def device_layout():
    """(device count, logical cores per device) from neuron-ls; (0, 0) if unavailable."""
    try:
        cp = subprocess.run(["neuron-ls", "--json-output"], capture_output=True, text=True, timeout=60)
        devs = json.loads(cp.stdout)
        n = len(devs)
        # neuron-ls reports the logical cores of the current LNC config (trn3, LNC2: 4 per device)
        per = len(devs[0].get("neuroncore_ids") or []) or int(devs[0].get("nc_count") or 1) if devs else 0
        return n, max(1, per)
    except Exception:  # noqa: BLE001
        return 0, 0


def worker_env(core, outdir, neff_dir=None):
    env = dict(os.environ)
    env.pop("MXFP8_NKI_TUNED_CONFIGS_DUMP", None)  # replay must not append to the dump
    env.update(
        NEURON_RT_VISIBLE_CORES=str(core),
        NKI_ENABLE_TRACE_CACHE="0",
        # A per-job torch-neuronx NEFF cache: the job compiles fresh (no stale hit from another
        # config) and the kernel NEFF lands in a known place for neuron-explorer.
        TORCH_NEURONX_NEFF_CACHE_DIR=neff_dir or os.path.join(outdir, "neff"),
        OMP_NUM_THREADS=env.get("KCT_OMP_THREADS", "8"),
        PYTHONUNBUFFERED="1",
    )
    return env


def summary_from_view(stdout):
    i = stdout.find("{")
    if i < 0:
        raise ValueError("no JSON in view output")
    d = json.loads(stdout[i:])
    if "total_time" not in d:
        d = next(iter(d.values()))
    return d


ENGINE_FIELDS = ("tensor_engine_active_time_percent", "vector_engine_active_time_percent",
                 "scalar_engine_active_time_percent", "gpsimd_engine_active_time_percent", "dma_active_time_percent",
                 "mfu_estimated_percent")


def _exec_index(path):
    m = re.search(r"_exec_(\d+)\.ntff$", path)
    return int(m.group(1)) if m else -1


def capture(neff, core, n, outdir, timeout, keep=False, skip=1, ifmaps=None):
    """[(latency_us, engine metrics, exec index)] for ``n`` warm executions of ``neff`` on ``core``,
    plus the discarded warm-up latencies and an error string: None only when all ``n`` warm
    executions were read, otherwise what failed (the latencies that did parse are still returned).

    One ``neuron-explorer capture --profile-nth-exec=2 --num-exec=2*(n+skip)`` call profiles
    executions 2, 4, ...; the first ``skip`` profiled executions are dropped. Execution 2 of a fresh
    load reads 1.5-2.5x high on ~1/3 of captures for ~400 us kernels (trn3, 2026-10), while
    executions 4+ agree within ~1%.
    """
    exp = explorer_bin()
    env = dict(os.environ, NEURON_RT_VISIBLE_CORES=str(core))
    prefix = os.path.join(outdir, "cap")
    for old in glob.glob(prefix + "*.ntff"):
        os.remove(old)
    try:
        cp = subprocess.run([exp, "capture", "-n", neff, "-s", prefix + ".ntff", "--profile-nth-exec=2",
                             f"--num-exec={2 * (n + skip)}", *(ifmaps or [])], capture_output=True, text=True, env=env,
                            timeout=timeout, cwd=outdir)
    except subprocess.TimeoutExpired:
        return [], [], f"capture timeout after {timeout}s"
    ntffs = sorted(glob.glob(prefix + "*.ntff"), key=_exec_index)
    if cp.returncode != 0 or not ntffs:
        return [], [], f"capture rc={cp.returncode}: {(cp.stdout + cp.stderr)[-600:]}"
    out, warm, errs = [], [], []
    for i, nt in enumerate(ntffs):
        v = None
        try:
            v = subprocess.run([exp, "view", "--output-format", "summary-json", "-n", neff, "-s", nt],
                               capture_output=True, text=True, timeout=timeout, cwd=outdir)
            d = summary_from_view(v.stdout)
            lat = float(d["total_time"]) * 1e6
            if i < skip:
                warm.append(round(lat, 3))
            else:
                out.append((lat, {k: d.get(k) for k in ENGINE_FIELDS}, _exec_index(nt)))
        except Exception as e:  # noqa: BLE001
            errs.append(f"view {os.path.basename(nt)}: {type(e).__name__}: {str(e)[-300:]} "
                        f"{v.stderr[-300:] if v else ''}")
    if not keep:
        for f in ntffs:
            os.remove(f)
    err = None
    if len(out) < n:
        err = f"{len(out)}/{n} warm executions read" + (f"; {errs[-1]}" if errs else "")
    return out[:n], warm, err


class Runner:
    def __init__(self, a, man):
        self.a = a
        self.sites = site_map(man)
        self.lock = threading.Lock()
        self.cc = compiler_version()
        # Default: next to the results file, so two campaigns never share jobs or caches.
        self.workdir = os.path.abspath(a.workdir or os.path.join(os.path.dirname(os.path.abspath(a.results)), "work"))
        self.cache = os.path.abspath(a.cache_dir or os.path.join(self.workdir, "cache"))
        os.makedirs(os.path.join(self.workdir, "jobs"), exist_ok=True)
        self.neffs = {}  # (site fullsig, psig) -> (neff, check)
        self.counts = collections.Counter()
        for r in read_jsonl(a.results):
            s = self.sites.get(r["site_id"])
            if s and r.get("status") == "ok" and r.get("neff") and os.path.exists(r["neff"]) \
                    and r.get("fullsig", s["fullsig"]) == s["fullsig"]:
                self.neffs[(s["fullsig"], psig(r.get("entries") or {}))] = (r["neff"], r.get("check"), r.get("ifmaps"))

    def append(self, recs):
        with self.lock:
            with open(self.a.results, "a") as f:
                for r in recs:
                    f.write(json.dumps(r, sort_keys=True) + "\n")
                f.flush()

    def spawn(self, mode, payload, core, outdir, timeout, neff_dir=None):
        os.makedirs(outdir, exist_ok=True)
        jf = os.path.join(outdir, "job.json")
        with open(jf, "w") as f:
            json.dump(payload, f)
        resf = os.path.join(outdir, "result.json")
        if os.path.exists(resf):
            os.remove(resf)
        t0 = time.time()
        with open(os.path.join(outdir, "worker.log"), "w") as log:
            try:
                p = subprocess.run([self.a.python or sys.executable, WORKER, mode, jf], stdout=log,
                                   stderr=subprocess.STDOUT, env=worker_env(core, outdir, neff_dir), timeout=timeout)
                rc = p.returncode
            except subprocess.TimeoutExpired:
                return dict(status="infra_fail", err=f"worker timeout after {timeout}s", wall_s=time.time() - t0)
        try:
            with open(resf) as f:
                res = json.load(f)
        except Exception:  # noqa: BLE001
            tail = open(os.path.join(outdir, "worker.log")).read()[-1500:]
            res = dict(status="infra_fail", err=f"worker rc={rc}, no result.json: {tail}")
        res["wall_s"] = round(time.time() - t0, 1)
        if res.get("status") not in ("ok", None) and not str(res.get("err_code") or "").startswith("NCC_"):
            # Compiler messages often reach only the worker log (subprocess stderr), not the exception.
            try:
                log = open(os.path.join(outdir, "worker.log"), errors="replace").read()
            except OSError:
                log = ""
            code = kct_worker.err_code(log) if kct_worker._CODE.search(log) else None
            if code:
                res["err_code"] = code
                res["err_msg"] = kct_worker.err_msg(log)
                if res["status"] in ("run_fail", "infra_fail") and kct_worker._VALIDATION.search(log) \
                        and not res.get("err", "").startswith(("worker timeout", "build:")):
                    res["status"] = "compile_fail"
        return res

    def prepare_sites(self, site_ids, cores):
        def cached(sid):  # the cache is keyed by fullsig and records it; the worker re-checks shapes
            mp = os.path.join(self.cache, self.sites[sid]["fullsig"], "meta.json")
            try:
                return json.load(open(mp)).get("fullsig") == self.sites[sid]["fullsig"]
            except Exception:  # noqa: BLE001
                return False

        todo = [s for s in site_ids if not cached(s)]
        if not todo:
            return {}
        print(f"preparing operands + CPU references for {len(todo)} site(s)", flush=True)
        q = queue.Queue()
        for s in todo:
            q.put(s)
        failed = {}

        def work(core):
            while True:
                try:
                    sid = q.get_nowait()
                except queue.Empty:
                    return
                out = os.path.join(self.workdir, "prepare", sid)
                res = self.spawn("prepare", {"site": self.sites[sid], "cache_dir": self.cache}, core, out,
                                 self.a.timeout * 2)
                print(f"  prepare {sid} core{core}: {res.get('status')} {res.get('wall_s')}s {res.get('err') or ''}"[:300],
                      flush=True)
                if res.get("status") != "ok":
                    failed[sid] = res.get("err")

        ts = [threading.Thread(target=work, args=(c,)) for c in cores[: len(todo)]]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        return failed

    def execute(self, job, core):
        sid, pe = job["site_id"], job["phase_entries"]
        key = (self.sites[sid]["fullsig"], psig(pe))
        outdir = os.path.join(self.workdir, "jobs", re.sub(r"[^A-Za-z0-9_.-]", "_", job["job_id"]))
        base = dict(job_id=job["job_id"], site_id=sid, stage=job.get("stage"), rep=job.get("rep", 0), entries=pe,
                    core=core, compiler_version=self.cc, ts_start=now(), tag=job.get("tag", job_tag(job["job_id"])),
                    varies=job.get("varies"), fullsig=self.sites[sid]["fullsig"])
        if job.get("seed_src"):
            base["seed_src"] = job["seed_src"]
        os.makedirs(outdir, exist_ok=True)
        reuse = None if self.a.no_reuse_neff else self.neffs.get(key)
        worker_timed = getattr(plugin_for(self.sites[sid]), "TIMING", None) == "worker"
        if reuse and os.path.exists(reuse[0]) and not worker_timed:
            res = dict(status="ok", neff=reuse[0], check=reuse[1], reused_neff=True,
                       ifmaps=reuse[2] if len(reuse) > 2 else None)
        else:
            payload = {"job": job, "site": self.sites[sid], "cache_dir": self.cache, "outdir": outdir,
                       "reps": self.a.reps, "warmup": self.a.warmup_profiles}
            # Worker-timed plugins re-run the call in the worker; an earlier job's NEFF cache dir skips the compile.
            ndir = None
            if worker_timed and reuse and os.path.exists(reuse[0]):
                ndir = reuse[0][: reuse[0].index(os.sep + "neff" + os.sep) + 5] if (os.sep + "neff" + os.sep) in reuse[0] else None
            res = self.spawn("job", payload, core, outdir, self.a.timeout, neff_dir=ndir)
            if ndir:
                res["reused_neff"] = True
        recs = []
        if res.get("status") == "ok":
            if res.get("latencies"):  # worker-timed plugin
                caps = [(lat, {}, i) for i, lat in enumerate(res["latencies"])]
                warm, err = res.get("warm_us") or [], None
            else:
                caps, warm, err = capture(res["neff"], core, self.a.reps, outdir, self.a.timeout,
                                          keep=self.a.keep_ntff, skip=self.a.warmup_profiles,
                                          ifmaps=res.get("ifmaps"))
            if caps:
                with self.lock:
                    self.neffs[key] = (res["neff"], res.get("check"), res.get("ifmaps"))
                # A partial capture keeps its latencies but says so: cap_err names how many of the
                # requested reps were read, so medians built on fewer samples are visible in rank.
                for i, (lat, eng, ex) in enumerate(caps):
                    recs.append(dict(base, status="ok", latency_us=round(lat, 3), cap=i, exec=ex, warm_us=warm,
                                     eng=eng, err=None, **({"cap_err": err} if err else {})))
            else:
                res = dict(res, status="infra_fail", err=err or "no capture", err_code="CAPTURE",
                           err_msg=(err or "no capture")[:200])
        if not recs:
            recs.append(dict(base, status=res.get("status", "infra_fail"), latency_us=None, err=res.get("err"),
                             err_code=res.get("err_code"), err_msg=res.get("err_msg")))
        for r in recs:
            r.update(ts=now(), wall_s=res.get("wall_s"), neff=res.get("neff"), check=res.get("check"),
                     compile_s=res.get("compile_s"), reused_neff=bool(res.get("reused_neff")), hits=res.get("hits"),
                     ifmaps=res.get("ifmaps"),
                     n_neffs=res.get("n_neffs"))
        self.append(recs)
        with self.lock:
            self.counts[recs[0]["status"]] += 1
            done = sum(self.counts.values())
        lat = recs[0].get("latency_us")
        print(f"{recs[0]['ts']} [{done}/{self.total}] core{core} {job['job_id']} {recs[0]['status']} "
              f"{'' if lat is None else f'{lat:.1f}us'} {'(reused neff)' if res.get('reused_neff') else ''} "
              f"{(recs[0].get('err') or '')[:160]}", flush=True)


def cmd_run(a):
    man = load_manifest(a.manifest)
    jobs = read_jsonl(a.jobs)
    prior = read_jsonl(a.results)
    done = collections.defaultdict(set)
    for r in prior:
        done[r["job_id"]].add(r.get("status"))
    pending = [j for j in jobs if j["job_id"] not in done or (a.retry_infra and done[j["job_id"]] <= {"infra_fail"})]
    unknown = {j["site_id"] for j in pending} - set(site_map(man))
    if unknown:
        sys.exit(f"jobs reference sites not in the manifest: {sorted(unknown)}")
    cores = parse_cores(a.cores, a.parallel)
    print(f"{len(pending)} pending of {len(jobs)} jobs; cores {cores}; reps/job {a.reps}", flush=True)
    if not pending:  # still print the sentinel pollers wait for (e.g. the --retry-infra pass with nothing to retry)
        print(f"STAGE_DONE {os.path.basename(a.jobs)}: 0 jobs", flush=True)
        return
    R = Runner(a, man)
    R.total = len(pending)
    envrec = dict(ts=now(), host=socket.gethostname(), compiler_version=R.cc, image=image_tag(a.image_tag),
                  cores=cores, parallel=a.parallel, jobs=a.jobs, python=a.python or sys.executable)
    try:
        cp = subprocess.run([a.python or sys.executable, WORKER, "env"], capture_output=True, text=True, timeout=300,
                            env=worker_env(cores[0], R.workdir))
        envrec["env"] = json.loads(cp.stdout[cp.stdout.find("{"):])
    except Exception as e:  # noqa: BLE001
        envrec["env_err"] = str(e)
    with open(a.results + ".env.jsonl", "a") as f:
        f.write(json.dumps(envrec, sort_keys=True) + "\n")
    need = sorted({j["site_id"] for j in pending})
    failed = R.prepare_sites(need, cores)
    t0 = time.time()
    q = queue.Queue()
    for j in pending:
        if j["site_id"] in failed:
            R.append([dict(job_id=j["job_id"], site_id=j["site_id"], stage=j.get("stage"), rep=j.get("rep", 0),
                           entries=j["phase_entries"], status="infra_fail", latency_us=None,
                           err=f"prepare failed: {failed[j['site_id']]}"[:1500], ts=now(), compiler_version=R.cc)])
            with R.lock:
                R.counts["infra_fail"] += 1
        else:
            q.put(j)

    def work(core):
        while True:
            try:
                j = q.get_nowait()
            except queue.Empty:
                return
            try:
                R.execute(j, core)
            except Exception as e:  # noqa: BLE001
                R.append([dict(job_id=j["job_id"], site_id=j["site_id"], stage=j.get("stage"), rep=j.get("rep", 0),
                               entries=j["phase_entries"], status="infra_fail", latency_us=None,
                               err=f"runner: {type(e).__name__}: {e}"[:1500], ts=now(), compiler_version=R.cc)])
                with R.lock:
                    R.counts["infra_fail"] += 1

    ts = [threading.Thread(target=work, args=(c,), daemon=True) for c in cores]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    wall = time.time() - t0
    n = sum(R.counts.values())
    # One fixed, greppable last line per round, for pollers: "STAGE_DONE <jobs file>" (same as the empty-round path).
    print(f"STAGE_DONE {os.path.basename(a.jobs)}: {n} jobs in {wall / 60:.1f} min = {n / max(wall, 1e-9) * 60:.1f} items/min "
          f"(parallel {len(cores)}); {dict(R.counts)}", flush=True)


# ----------------------------------------------------------------------------------------
# rank
# ----------------------------------------------------------------------------------------
def _ts(s):
    return datetime.datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").timestamp()


def _busy_minutes(intervals):
    """Minutes covered by the union of [start, end] intervals (gaps between runs excluded)."""
    tot, cur_s, cur_e = 0.0, None, None
    for s0, e0 in sorted(intervals):
        if cur_e is None or s0 > cur_e:
            if cur_e is not None:
                tot += cur_e - cur_s
            cur_s, cur_e = s0, e0
        else:
            cur_e = max(cur_e, e0)
    if cur_e is not None:
        tot += cur_e - cur_s
    return tot / 60


def stage_throughput(results, by="tag"):
    """{tag (or stage): dict(stage, jobs, measurements, minutes, items_per_min, status counts)}.

    minutes = the union of the jobs' [ts_start, ts] intervals, so time between runs (another
    stage, an idle agent) is not counted against the round.
    """
    groups = collections.OrderedDict()
    fin = final_status(results)
    for r in sorted(results, key=lambda r: r.get("ts_start") or r.get("ts") or ""):
        g = (r.get("tag") or job_tag(r["job_id"])) if by == "tag" else r.get("stage")
        s = groups.setdefault(g, dict(stage=r.get("stage"), jobs=set(), meas=0, iv=[], status=collections.Counter()))
        if r["job_id"] not in s["jobs"]:
            s["jobs"].add(r["job_id"])
            s["status"][fin[r["job_id"]]] += 1
        s["meas"] += 1
        if r.get("ts_start") and r.get("ts"):
            s["iv"].append((_ts(r["ts_start"]), _ts(r["ts"])))
    out = collections.OrderedDict()
    for g, s in groups.items():
        mins = _busy_minutes(s["iv"]) if s["iv"] else None
        out[g] = dict(stage=s["stage"], jobs=len(s["jobs"]), measurements=s["meas"], minutes=mins,
                      items_per_min=(len(s["jobs"]) / mins) if mins else None, status=dict(s["status"]))
    return out


_SHORT = {"TILES_IN_BLOCK_M": "BM", "TILES_IN_BLOCK_N": "BN", "TILES_IN_BLOCK_K": "BK", "TILES_IN_LOAD_M": "LM",
          "TILES_IN_LOAD_N": "LN"}


def _short_entry(e):
    """Compact entry for tables: BM/BN/BK, load tiles and the rest by name."""
    if e is None:
        return "default"
    return " ".join(f"{_SHORT.get(k, k)}={v}" for k, v in sorted(e.items()))


def _fmt_entry(e):
    return "default" if e is None else json.dumps(e, sort_keys=True)


def _err_code_of(r):
    if r.get("err_code"):
        return r["err_code"]
    m = re.search(r"\bNCC_[A-Z]+[0-9]+\b", r.get("err") or "")
    return m.group(0) if m else None


def _value_order(item):
    v = item[0]
    return (0, v, "") if isinstance(v, (int, float)) else (1, 0, str(v))


def _tried_hist(results, sid, key):
    """Distinct configs measured for one key of one site; per-knob value counts in _tried_hist.last.
    Answers 'were the priors tried?' (e.g. an exact-divisor tile_n) without reading results.jsonl."""
    seen = {}
    for r in results:
        e = (r.get("entries") or {}).get(key)
        if r.get("site_id") == sid and isinstance(e, dict):
            seen[json.dumps(e, sort_keys=True)] = e
    hist = collections.defaultdict(collections.Counter)
    for e in seen.values():
        for knob, v in e.items():
            if isinstance(v, (int, float, str, bool)) or v is None:
                hist[knob][v] += 1
    _tried_hist.last = {k: c for k, c in hist.items() if len(c) > 1}
    return len(seen)


def cmd_rank(a):
    man = load_manifest(a.manifest)
    results = read_jsonl(a.results)
    stages = [a.stage] if a.stage else None
    aggs = aggregate(results, stages)
    all_aggs = aggregate(results)
    print(f"{'site':5s} {'cnt':>4s} {'baseline_med':>12s} {'best_med':>10s} {'gain':>7s} {'n':>3s} {'tried':>5s}  keys / best map")
    for s in man["sites"]:
        P = plugin_for(s)
        keys = P.site_phases(s)
        sa = aggs.get(s["id"], {})
        b = all_aggs.get(s["id"], {}).get(psig(all_default(s, P)))
        bmed = b.med if b else None
        cand = sorted((x for x in sa.values() if x.passed), key=lambda x: x.med)
        best = cand[0] if cand else None
        gain = (1 - best.med / bmed) * 100 if best and bmed else None
        print(f"{s['id']:5s} {s['count']:4d} {bmed or float('nan'):12.1f} {best.med if best else float('nan'):10.1f} "
              f"{gain if gain is not None else float('nan'):+6.1f}% {len(best.lats) if best else 0:3d} {len(sa):5d}  "
              f"{' | '.join(keys)}")
        if best and best.seed_src:
            print(f"{'':12s}(from seeds: {', '.join(sorted(best.seed_src))})")
        if best and any(e is not None for e in best.entries.values()):
            for k in keys:  # every phase, so a winning fused pair is visible
                print(f"{'':12s}{k}: {_fmt_entry(best.entries.get(k))}")
        if a.per_key:
            ctx = best_map(all_aggs.get(s["id"], {})) if len(keys) > 1 else None
            r = ranked_for(s, P, sa, ctx)
            for k, rows in r["by_key"].items():
                print(f"{'':12s}{k}: top {a.per_key} (* = default{'; others at best map' if ctx else ''})")
                for x in rows[: a.per_key]:
                    print(f"{'':14s}{x['latency_us']:9.1f}{'*' if x['entry'] is None else ' '} {_short_entry(x['entry'])}")
        if a.tried:
            for k in keys:
                print(f"{'':12s}{k}: tried values ({_tried_hist(results, s['id'], k)} distinct configs)")
                for knob, c in _tried_hist.last.items():
                    print(f"{'':14s}{knob}: " + " ".join(f"{v}x{n}" for v, n in sorted(c.items(), key=_value_order)))
        for tag, k, before, rb, g in round_gains(results, s["id"], keys):
            print(f"{'':12s}round {tag:12s} {k}: {before or float('nan'):.1f} -> {rb:.1f} us "
                  f"({(g or 0) * 100:+.2f}%)")
    print("\nper round (job_id tag; minutes = busy time of its jobs):")
    for tag, v in stage_throughput(results).items():
        ipm = f"{v['items_per_min']:.1f} items/min" if v["items_per_min"] else ""
        mins = f"{v['minutes']:.1f} min" if v["minutes"] else ""
        print(f"  {tag:12s} {v['stage'] or '':10s} {v['jobs']:5d} jobs {v['measurements']:5d} meas {mins:>10s} "
              f"{ipm:>16s}  {v['status']}")
    fails, example = collections.Counter(), {}
    fin = final_status(results)
    seen = set()
    for r in results:
        if fin[r["job_id"]] == "ok" or r["job_id"] in seen or (stages and r.get("stage") not in stages):
            continue
        seen.add(r["job_id"])
        keys = list((r.get("entries") or {}).keys())
        vk = r.get("varies") or _infer_varies(r, keys) or keys
        tok = ",".join(sorted({k.split("_", 1)[-1] for k in vk}))
        g = (fin[r["job_id"]], _err_code_of(r) or "-", tok)
        fails[g] += 1
        example.setdefault(g, (r.get("err_msg") or r.get("err") or "")[:160].replace("\n", " "))
    if fails:
        print("\nfailures (status, err_code, varied phase):")
        for g, n in fails.most_common(a.fail_lines):
            print(f"  {n:4d} {g[0]:13s} {g[1]:13s} {g[2]}\n{'':8s}{example[g]}")
    partial = {r["job_id"] for r in results if r.get("cap_err") and (not stages or r.get("stage") in stages)}
    if partial:
        print(f"\nWARNING: {len(partial)} job(s) read fewer warm executions than requested (cap_err); their "
              "medians rest on fewer samples. Re-run them if they are finalists.")


# ----------------------------------------------------------------------------------------
# emit
# ----------------------------------------------------------------------------------------
def components(sites, P_of):
    """Groups of site ids connected by shared keys."""
    parent = {s["id"]: s["id"] for s in sites}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    owner = {}
    for s in sites:
        for k in P_of[s["id"]].site_phases(s):
            if k in owner:
                parent[find(s["id"])] = find(owner[k])
            else:
                owner[k] = s["id"]
    groups = collections.defaultdict(list)
    for s in sites:
        groups[find(s["id"])].append(s)
    return list(groups.values())


MAX_COMBOS = 2_000_000  # choose(): exhaustive-search cap


def choose(comp, options, base, counts, max_per_site=32):
    """Minimise sum(count * median) over consistent per-site choices (same entry for a shared key).

    Each site's list also holds its baseline, so the all-default combo always exists. Dense count
    variants (base, tails, full count) put 4 sites on shared keys; with a top-12 cut a site could miss
    every map the others kept, the search found nothing and emit crashed on None."""
    lists = [sorted(options[s["id"]].values(), key=lambda o: o["med"])[:max_per_site] for s in comp]
    for lst, s in zip(lists, comp):
        if not any(o is base[s["id"]] for o in lst):
            lst.append(base[s["id"]])
    # The search is exhaustive (product of the lists). Several sites on shared keys (dense count variants)
    # can make it 33^n; past MAX_COMBOS drop each longest list's slowest non-baseline map until it fits.
    while math.prod(len(lst) for lst in lists) > MAX_COMBOS:
        lst, s = max(zip(lists, comp), key=lambda x: len(x[0]))
        drop = [o for o in lst if o is not base[s["id"]]]
        if not drop:
            break
        lst.remove(max(drop, key=lambda o: o["med"]))
    best, best_obj = None, None
    for combo in itertools.product(*lists):
        assign, ok = {}, True
        for o in combo:
            for k, e in o["entries"].items():
                if k in assign and esig(assign[k]) != esig(e):
                    ok = False
                    break
                assign[k] = e
            if not ok:
                break
        if not ok:
            continue
        obj = sum(counts[s["id"]] * o["med"] for s, o in zip(comp, combo))
        if best_obj is None or obj < best_obj:
            best, best_obj = combo, obj
    base_obj = sum(counts[s["id"]] * base[s["id"]]["med"] for s in comp)
    if best is None:  # no consistent combination (baselines disagree on a shared key): keep the defaults
        best, best_obj = tuple(base[s["id"]] for s in comp), base_obj
    return best, best_obj, base_obj


def predicted_saving_ms(comps):
    """Shipped components' weighted (calls/step) baseline - winner time, in ms per training step."""
    return sum(c["baseline_weighted_us"] - c["winner_weighted_us"] for c in comps if c["shipped"]) / 1e3


def write_tuned(path, tuned):
    """A tuned-config JSON, one entry per line, sorted (the format emit and torchao read).

    For plugins whose framework takes another file format (``framework_json``), also writes
    ``<path stem>.<FRAMEWORK_SUFFIX>.json`` from the keys the plugin owns (e.g. the NTT MoE tuning JSON)."""
    with open(path, "w") as f:
        body = ",\n".join(f"  {json.dumps(k)}: {json.dumps(tuned[k], sort_keys=True)}" for k in sorted(tuned))
        f.write("{\n" + body + "\n}\n" if tuned else "{}\n")
    for name in plugins.plugin_names():
        mod = plugins.load(name)
        if not (hasattr(mod, "framework_json") and hasattr(mod, "owns_key")):
            continue
        mine = {k: v for k, v in tuned.items() if mod.owns_key(k)}
        if mine or all(mod.owns_key(k) for k in tuned):
            out = (path[:-5] if path.endswith(".json") else path) + f".{mod.FRAMEWORK_SUFFIX}.json"
            with open(out, "w") as f:
                json.dump(mod.framework_json(mine), f, indent=1, sort_keys=True)
                f.write("\n")


def finals_options(sites, P_of, aggs, min_n, overlay=None):
    """Per site: (passing maps sorted by median [dict(entries, med, n)], baseline option or None)."""
    out = {}
    for s in sites:
        sa = aggs.get(s["id"], {})
        opts = sorted((dict(entries=v.entries, med=v.med, n=len(v.lats)) for v in sa.values()
                       if v.passed and len(v.lats) >= min_n), key=lambda o: o["med"])
        b = psig(base_tuple(s, P_of[s["id"]], overlay))
        base = next((o for o in opts if psig(o["entries"]) == b), None)
        out[s["id"]] = (opts, base)
    return out


# ----------------------------------------------------------------------------------------
# in-graph selection: variants -> (framework profiles) -> ingraph
# ----------------------------------------------------------------------------------------
def _write_variant(a, index, name, picks, sites):
    """Write variant ``name`` from per-site picks {sid: dict(picked, rank, standalone_med_us,
    standalone_base_us)}; resolve shared keys (heavier site first) and record what each site runs."""
    tuned, owner = {}, {}
    order = sorted(sites, key=lambda s: (-weight(s), s["id"]))
    for s in order:
        p = picks.get(s["id"])
        if p is None:
            continue
        for k, e in p["picked"].items():
            if e is not None and k not in tuned:
                tuned[k], owner[k] = e, s["id"]
    rec = {}
    for s in order:
        p = picks.get(s["id"])
        if p is None:
            continue
        r = dict(p)
        # What the site actually runs with: a shared key is set once for all its sites (the heavier
        # site's pick wins), and a default in one site's pick is overridden by another site's entry.
        r["entries"] = {k: tuned.get(k) for k in r["picked"]}
        r["conflicts"] = [f"{k}: runs {owner.get(k, 'default')}'s entry" for k in r["picked"]
                          if esig(r["picked"][k]) != esig(r["entries"][k])]
        rec[s["id"]] = r
    fn = f"{name}.json"
    write_tuned(os.path.join(a.out_dir, fn), tuned)
    index["variants"][name] = dict(file=fn, keys=len(tuned), sites=rec)
    nconf = sum(len(r["conflicts"]) for r in rec.values())
    print(f"  {name:16s} {len(tuned):3d} keys -> {os.path.join(a.out_dir, fn)}"
          + (f"  ({nconf} shared-key conflict(s), heavier site kept)" if nconf else ""))


def cmd_variants(a):
    """Write candidate tuned JSONs for in-graph A/B.

    - `base`: all defaults; `v<i>`: every site's i-th best finals map by median (its best map where it
      has fewer than i finalists).
    - `--phase-default`: for multi-phase (fused) sites, variants equal to v1 with one phase set to the
      kernel default. `all` (default when given without a value) adds one variant per phase index,
      `v1-p<j>def`, covering every fused site at once (per-site in-graph times are read per kernel, so
      sites don't interfere unless they share a key); `per-site` adds `v1-<site>-p<j>def` per site.
    - `--extra-variant name=file.json`: a hand-made tuned JSON, recorded like the others.
    variants.json maps (variant, site) -> picked / actually-run entries, rank, standalone medians."""
    man = load_manifest(a.manifest)
    results = read_jsonl(a.results)
    stages = a.stages.split(",") if a.stages else ["finals"]
    sites = [x for x in man["sites"] if not x.get("screen_only")]
    P_of = {s["id"]: plugin_for(s) for s in sites}
    opts = finals_options(sites, P_of, aggregate(results, stages), a.min_n)
    os.makedirs(a.out_dir, exist_ok=True)
    index = {"created": now(), "manifest": os.path.abspath(a.manifest), "results": os.path.abspath(a.results),
             "stages": stages, "top": a.top, "variants": {}}

    def standalone(sid, entries):
        ranked, base = opts[sid]
        m = next((o for o in ranked if psig(o["entries"]) == psig(entries)), None)
        return m["med"] if m else None

    def pick(sid, entries, rank):
        base = opts[sid][1]
        return dict(picked=entries, rank=rank, standalone_med_us=standalone(sid, entries),
                    standalone_base_us=base["med"] if base else None)

    v1 = {}
    for vi in range(0, a.top + 1):
        name = "base" if vi == 0 else f"v{vi}"
        picks = {}
        for s in sites:
            ranked, base = opts[s["id"]]
            if vi == 0:
                picks[s["id"]] = pick(s["id"], all_default(s, P_of[s["id"]]), 0)
            elif ranked:
                rank = vi if vi <= len(ranked) else 1  # fewer finalists: fall back to the best map
                picks[s["id"]] = pick(s["id"], ranked[rank - 1]["entries"], rank)
        if vi == 1:
            v1 = picks
        _write_variant(a, index, name, picks, sites)

    if a.phase_default:
        fused = [s for s in sites if len(P_of[s["id"]].site_phases(s)) > 1 and s["id"] in v1]
        nph = max([len(P_of[s["id"]].site_phases(s)) for s in fused] or [0])
        groups = []
        if a.phase_default == "per-site":
            groups = [(f"v1-{s['id']}-p{j}def", [s], j) for s in fused for j in range(len(P_of[s["id"]].site_phases(s)))]
        else:
            groups = [(f"v1-p{j}def", fused, j) for j in range(nph)]
        for name, members, j in groups:
            picks = dict(v1)
            changed = 0
            for s in members:
                keys = P_of[s["id"]].site_phases(s)
                if j >= len(keys) or v1[s["id"]]["picked"].get(keys[j]) is None:
                    continue  # that phase is already at default in v1
                entries = dict(v1[s["id"]]["picked"], **{keys[j]: None})
                picks[s["id"]] = dict(pick(s["id"], entries, None), phase_default=keys[j])
                changed += 1
            if changed:
                _write_variant(a, index, name, picks, sites)

    for spec in a.extra_variant or []:
        name, _, path = spec.partition("=")
        if not name or not path:
            sys.exit(f"--extra-variant {spec!r}: expected name=file.json")
        if name in index["variants"]:
            sys.exit(f"--extra-variant {name}: name already used")
        table = json.load(open(path))
        picks = {}
        for s in sites:
            keys = P_of[s["id"]].site_phases(s)
            entries = {k: table.get(k) for k in keys}
            picks[s["id"]] = dict(pick(s["id"], entries, None), source=os.path.abspath(path))
        _write_variant(a, index, name, picks, sites)

    with open(os.path.join(a.out_dir, "variants.json"), "w") as f:
        json.dump(index, f, indent=1, sort_keys=True)
    print(f"{len(index['variants'])} variants -> {os.path.join(a.out_dir, 'variants.json')}. Profile each in-graph "
          "(16 layers), build T.csv (variant,site_id,ingraph_us), then run `kct.py ingraph`.")


def read_times(path):
    """{(variant, site_id): in-graph us} from a CSV with columns variant, site_id, ingraph_us."""
    import csv

    out = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if row.get("ingraph_us") not in (None, "", "nan"):
                out[(row["variant"].strip(), row["site_id"].strip())] = float(row["ingraph_us"])
    return out


def read_counts(path, variant):
    """{site_id: invocations profiled} for one variant, from T.csv's optional n column."""
    import csv

    out = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if row["variant"].strip() == variant and row.get("n") not in (None, ""):
                out[row["site_id"].strip()] = int(float(row["n"]))
    return out


def ingraph_weights(sites, n):
    """Per-site weights for in-graph selection: profiled invocation counts when T.csv has them.

    The profile counts every execution, including ones the dump never saw (full AC re-runs forward
    kernels in the backward graph), so it beats the manifest's calls/step. It is scaled to a whole
    step with the largest calls/n ratio (sites the profile didn't re-run); else calls/step."""
    w = {s["id"]: weight(s) for s in sites}
    if not n or any(s["id"] not in n or not n[s["id"]] for s in sites):
        return w
    ratios = [w[s["id"]] / n[s["id"]] for s in sites]
    scale = max(ratios)
    if scale > 2.5 * min(ratios):  # full AC re-runs make calls/n 1x-2x; wider means n is not a per-site count
        print(f"WARNING: T.csv n column looks pooled or hand-written (calls/step per profiled call spans "
              f"{min(ratios):.2f}x-{scale:.2f}x across sites); in-graph weights follow it as given. "
              f"Check the n column.", file=sys.stderr)
    return {s["id"]: n[s["id"]] * scale for s in sites}


def cmd_ingraph(a):
    """Pick, per site, the variant entry with the lowest in-graph time and write the tuned JSON."""
    man = load_manifest(a.manifest)
    index = json.load(open(a.variants))
    times = read_times(a.times)
    sites = [x for x in man["sites"] if not x.get("screen_only")]
    P_of = {s["id"]: plugin_for(s) for s in sites}
    counts = ingraph_weights(sites, read_counts(a.times, a.baseline_variant))
    bname = a.baseline_variant
    options, base, usable, noise = {}, {}, [], {}
    prov = {"created": now(), "host": socket.gethostname(), "manifest": os.path.abspath(a.manifest),
            "variants": os.path.abspath(a.variants), "times": os.path.abspath(a.times), "baseline_variant": bname,
            "min_gain": a.min_gain, "sites": {}, "components": [], "keys": {}, "skipped_sites": {}}
    profiled = {name for name, _ in times}
    if bname not in profiled and not a.allow_missing:
        sys.exit(f"T.csv has no rows for the baseline variant {bname!r} (its profile matched no call block?): "
                 "every site would keep the default. Fix the attribution (e.g. ingraph_times.py --gflop-tol), "
                 "or pass --allow-missing.")
    missing = [(name, s["id"]) for s in sites for name, v in index["variants"].items()
               if name in profiled and (name, s["id"]) not in times and s["id"] in v["sites"]
               and (name == a.baseline_variant
                    or any(e is not None for e in v["sites"][s["id"]]["entries"].values()))]
    if missing and not a.allow_missing:
        sys.exit("T.csv has no in-graph time for sites these profiled variants change: "
                 + ", ".join(f"{n}/{sid}" for n, sid in missing)
                 + ". The site would silently keep the default: fix the attribution (e.g. ingraph_times.py "
                 "--gflop-tol), or pass --allow-missing.")
    for s in sites:
        sid = s["id"]
        readings = collections.OrderedDict()  # psig -> [(variant, us)]
        recs = {}
        for name, v in index["variants"].items():
            rec = v["sites"].get(sid)
            if rec is None or (name, sid) not in times:
                continue
            sig = psig(rec["entries"])
            readings.setdefault(sig, []).append((name, times[(name, sid)]))
            recs.setdefault(sig, rec)
        # The same map run in several variants: score it by the median of its readings (a min would
        # favour maps that ran more often, including the baseline). Report the variant of the
        # median-nearest reading (the first variant on ties).
        opts = {}
        for sig, rd in readings.items():
            med = statistics.median(us for _, us in rd)
            rep = min(rd, key=lambda x: abs(x[1] - med))[0]
            opts[sig] = dict(entries=recs[sig]["entries"], med=med, n=len(rd), variant=rep,
                             variants=[n for n, _ in rd], readings={n: us for n, us in rd},
                             standalone_med_us=recs[sig].get("standalone_med_us"))
        bsig = psig(all_default(s, P_of[sid]))
        if bsig not in opts:
            prov["skipped_sites"][sid] = f"no in-graph time for baseline variant {bname!r}"
            continue
        options[sid], base[sid] = opts, opts[bsig]
        usable.append(s)
        # Profile noise: the same map measured in several variants. The largest relative spread of any
        # map at this site bounds how far apart two readings can be by chance.
        spreads = [(max(o["readings"].values()) - min(o["readings"].values())) / o["med"]
                   for o in opts.values() if len(o["readings"]) > 1 and o["med"]]
        noise[sid] = max(spreads) if spreads else None
        prov["sites"][sid] = dict(noise=noise[sid],
                                  ingraph_us={n: us for o in opts.values() for n, us in o["readings"].items()},
                                  ingraph_map_us={"+".join(o["variants"]): o["med"] for o in opts.values()},
                                  standalone_us={n: index["variants"][n]["sites"][sid].get("standalone_med_us")
                                                 for n in index["variants"] if sid in index["variants"][n]["sites"]})
    tuned = {}
    for comp in components(usable, P_of):
        pick, obj, base_obj = choose(comp, options, base, counts)
        gain = 1 - obj / base_obj if base_obj else 0.0
        # A gain inside the component's measured profile noise is not evidence: keep the default.
        measured = [noise[s["id"]] for s in comp if noise.get(s["id"]) is not None]
        # No map at these sites ran in more than one variant, so the profile noise is unmeasured:
        # require the --noise-floor instead of 0 (a profile-jitter "gain" must not ship).
        cnoise = max(measured) if measured else a.noise_floor
        need = max(a.min_gain, 0.0 if a.ignore_noise else cnoise)
        ship = pick is not None and gain >= need
        prov["components"].append(dict(sites=[s["id"] for s in comp], baseline_weighted_us=base_obj,
                                       winner_weighted_us=obj, gain=gain, noise=cnoise,
                                       noise_measured=bool(measured), shipped=ship))
        for s, o in zip(comp, pick or [base[x["id"]] for x in comp]):
            won = o if ship else base[s["id"]]
            prov["sites"][s["id"]].update(winner=won["variant"], winner_variants=won.get("variants"),
                                          winner_ingraph_us=won["med"], baseline_ingraph_us=base[s["id"]]["med"],
                                          winner_standalone_us=won.get("standalone_med_us"),
                                          entries=won["entries"])
            if not ship:
                continue
            for k, e in o["entries"].items():
                if e is not None:
                    tuned[k] = e
                    prov["keys"][k] = dict(entry=e, site=s["id"], variant=o["variant"])
    write_tuned(a.out, tuned)
    prov["predicted_step_saving_ms"] = predicted_saving_ms(prov["components"])
    pp = os.path.splitext(a.out)[0] + ".provenance.json"
    with open(pp, "w") as f:
        json.dump(prov, f, indent=1, sort_keys=True)
    print(f"{'site':5s} {'winner':8s} {'in-graph us (per variant)':60s} standalone")
    for sid, rec in sorted(prov["sites"].items()):
        ig = " ".join(f"{n}={v:.1f}" for n, v in sorted(rec["ingraph_us"].items()))
        st = rec.get("winner_standalone_us")
        print(f"{sid:5s} {str(rec.get('winner')):8s} {ig:60s} {'' if st is None else f'{st:.1f}'}")
    for c in prov["components"]:
        why = "SHIP" if c["shipped"] else ("keep default (inside noise)" if c["gain"] >= a.min_gain else "keep default")
        print(f"  {','.join(c['sites']):20s} in-graph weighted {c['baseline_weighted_us']:.1f} -> "
              f"{c['winner_weighted_us']:.1f} us ({c['gain'] * 100:+.2f}%, noise {c['noise'] * 100:.1f}%) {why}")
    for sid, why in prov["skipped_sites"].items():
        print(f"  {sid}: skipped ({why})")
    print(f"predicted saving: {prov['predicted_step_saving_ms']:.1f} ms per training step (in-graph time x calls/step)")
    print(f"{len(tuned)} key(s) -> {a.out}, provenance -> {pp}")


def cmd_emit(a):
    man = load_manifest(a.manifest)
    results = read_jsonl(a.results)
    stages = a.stages.split(",") if a.stages else ["finals"]
    aggs = aggregate(results, stages)
    overlay = json.load(open(a.base_overlay)) if a.base_overlay else {}
    sites = [x for x in man["sites"] if not x.get("screen_only")]
    P_of = {s["id"]: plugin_for(s) for s in sites}
    counts = {s["id"]: weight(s) for s in sites}
    tuned = dict(overlay)
    prov = {"created": now(), "host": socket.gethostname(), "manifest": os.path.abspath(a.manifest),
            "results": os.path.abspath(a.results), "stages": stages, "min_gain": a.min_gain, "keys": {},
            "components": [], "skipped_sites": {}}
    options, base = {}, {}
    usable = []
    for s in sites:
        P = P_of[s["id"]]
        sa = aggs.get(s["id"], {})
        opts = {k: dict(entries=v.entries, med=v.med, n=len(v.lats), best=v.best)
                for k, v in sa.items() if v.passed and len(v.lats) >= a.min_n}
        b = psig(base_tuple(s, P, overlay))
        if b not in opts:
            prov["skipped_sites"][s["id"]] = f"no baseline with >= {a.min_n} passing reps in stages {stages}"
            continue
        options[s["id"]], base[s["id"]] = opts, opts[b]
        usable.append(s)
    for comp in components(usable, P_of):
        pick, obj, base_obj = choose(comp, options, base, counts)
        gain = 1 - obj / base_obj if base_obj else 0.0
        ship = pick is not None and gain >= a.min_gain
        crec = dict(sites=[s["id"] for s in comp], baseline_weighted_us=base_obj, winner_weighted_us=obj,
                    gain=gain, shipped=ship)
        prov["components"].append(crec)
        if not ship:
            continue
        for s, o in zip(comp, pick):
            P = P_of[s["id"]]
            for k, e in o["entries"].items():
                if e is None:
                    tuned.pop(k, None)  # kernel default
                    continue
                tuned[k] = e
                rec = prov["keys"].setdefault(k, dict(entry=e, sites={}, stage=",".join(stages), component_gain=gain,
                                                      builtin_entry=P.baseline_entry(k)
                                                      if hasattr(P, "baseline_entry") else None))
                rec["sites"][s["id"]] = dict(kernel=s["kernel"], count=s["count"], calls=weight(s), baseline_med_us=base[s["id"]]["med"],
                                             baseline_n=base[s["id"]]["n"], winner_med_us=o["med"], winner_n=o["n"],
                                             winner_entries=o["entries"])
    write_tuned(a.out, tuned)
    env = read_jsonl(a.results + ".env.jsonl")
    last = env[-1] if env else {}
    ccs = sorted({r.get("compiler_version") for r in results if r.get("compiler_version")})
    prov["global"] = dict(
        neuronx_cc=ccs[0] if len(ccs) == 1 else ccs,
        neuronx_cc_at_emit=compiler_version(),
        image=image_tag(a.image_tag) or last.get("image"),
        libraries=last.get("env", {}),
        tuned_on_host=last.get("host"),
        date=now(),
    )
    if len(ccs) > 1:
        print(f"WARNING: results span several compilers {ccs}; a tuned JSON is valid for one compiler only")
    prov["predicted_step_saving_ms"] = predicted_saving_ms(prov["components"])
    pp = os.path.splitext(a.out)[0] + ".provenance.json"
    with open(pp, "w") as f:
        json.dump(prov, f, indent=1, sort_keys=True)
    for c in prov["components"]:
        print(f"  {','.join(c['sites']):20s} weighted {c['baseline_weighted_us']:.1f} -> {c['winner_weighted_us']:.1f} us "
              f"({c['gain'] * 100:+.2f}%) {'SHIP' if c['shipped'] else 'keep default'}")
    for sid, why in prov["skipped_sites"].items():
        print(f"  {sid}: skipped ({why})")
    print(f"predicted saving: {prov['predicted_step_saving_ms']:.1f} ms per training step (standalone median x calls/step); "
          "compare with the in-graph A/B")
    print(f"{len(prov['keys'])} tuned key(s) -> {a.out}, provenance -> {pp}")


def cmd_swaps(a):
    """Step-time arbitration candidates between two tuned JSONs of one campaign (e.g. emit vs ingraph).

    Per-kernel in-graph spans are a proxy: a kernel can read slower in-graph yet shorten the step
    (its time overlaps work on other engines or queues). When two candidate JSONs disagree, the
    training step decides. For every component (sites linked by shared keys) on which --base and
    --other differ, write --base with that component taken from --other (<out-dir>/swap_<sites>.json),
    plus all of them at once (swap_all.json). A/B these against --base; keep the fastest."""
    man = load_manifest(a.manifest)
    sites = [x for x in man["sites"] if not x.get("screen_only")]
    P_of = {s["id"]: plugin_for(s) for s in sites}
    base, other = json.load(open(a.base)), json.load(open(a.other))
    os.makedirs(a.out_dir, exist_ok=True)
    allswap, wrote = dict(base), []
    for comp in components(sites, P_of):
        keys = sorted({k for s in comp for k in P_of[s["id"]].site_phases(s)})
        if all(esig(base.get(k)) == esig(other.get(k)) for k in keys):
            continue
        out = dict(base)
        for k in keys:
            for t in (out, allswap):
                if k in other:
                    t[k] = other[k]
                else:
                    t.pop(k, None)
        name = "swap_" + "_".join(s["id"] for s in comp)
        write_tuned(os.path.join(a.out_dir, name + ".json"), out)
        wrote.append((name, [s["id"] for s in comp], sum(weight(s) for s in comp)))
    if not wrote:
        print("the two files agree on every component")
        return
    write_tuned(os.path.join(a.out_dir, "swap_all.json"), allswap)
    for name, sids, w in sorted(wrote, key=lambda x: -x[2]):
        print(f"  {name}.json  sites {','.join(sids)} (calls/step {w:g})")
    print(f"{len(wrote)} differing component(s) -> {a.out_dir}/ (+ swap_all.json). A/B each against {a.base}; ship the fastest step.")


def cmd_merge(a):
    """One tuned JSON from several (e.g. one per recipe x batch campaign of a model).

    Keys encode the call (shape, recipe, orientation), so files from different campaigns rarely
    share keys; a shared key must carry the same entry in every file, else this fails and names it
    (e.g. SAC and FAC in-graph selection picked differently: ship one file per cell instead)."""
    merged, src, clash = {}, {}, []
    for path in a.tuned:
        for k, e in json.load(open(path)).items():
            if k in merged and esig(merged[k]) != esig(e):
                clash.append(f"{k}: {src[k]} vs {path}")
                continue
            merged.setdefault(k, e)
            src.setdefault(k, path)
    if clash:
        sys.exit("conflicting entries:\n  " + "\n  ".join(clash))
    write_tuned(a.out, merged)
    print(f"{len(merged)} key(s) from {len(a.tuned)} file(s) -> {a.out}")


# ----------------------------------------------------------------------------------------
# doctor
# ----------------------------------------------------------------------------------------
def cmd_doctor(a):
    checks = []

    def add(level, name, msg):
        checks.append((level, name, msg))

    add("INFO", "python", f"{sys.executable} {sys.version.split()[0]}")
    cc = compiler_version()
    add("PASS" if cc else "FAIL", "neuronx-cc", cc or "not installed in this venv (install the Neuron SDK first)")
    if a.expect_compiler and not a.deps_only:
        # A prefix must end at a version boundary: 2.0.415950 matches 2.0.415950.0a0+0d7875e6,
        # but 2.0.41595 must not match 2.0.415951.
        v, e = str(cc or ""), a.expect_compiler
        same = bool(cc) and (v == e or v.startswith(e) and v[len(e)] in ".+-")
        add("PASS" if same else "FAIL", "compiler parity",
            f"{cc} matches {e}" if same else f"neuronx-cc {cc or 'missing'} != expected {e}: results will not transfer")
    if not a.deps_only:
        n_dev, per = device_layout()
        add("PASS" if n_dev else "FAIL", "devices", f"{n_dev} device(s), {per} logical core(s) each"
            f" (NEURON_LOGICAL_NC_CONFIG={os.environ.get('NEURON_LOGICAL_NC_CONFIG', 'unset')})")
    exp = explorer_bin()
    if not a.deps_only:  # jobs are timed in the worker; neuron-explorer is only for in-graph device profiles
        add("PASS" if os.path.exists(exp) else "WARN", "neuron-explorer",
            exp if os.path.exists(exp) else "not on PATH (needed only to read training device profiles)")
    wd = os.path.abspath(a.workdir or "/tmp/kct_doctor")
    os.makedirs(wd, exist_ok=True)
    cp = subprocess.run([a.python or sys.executable, WORKER, "env"], capture_output=True, text=True, timeout=600,
                        env=worker_env(0, wd))
    try:
        env = json.loads(cp.stdout[cp.stdout.find("{"):])
    except Exception:  # noqa: BLE001
        env = {}
        add("FAIL", "worker env", (cp.stdout + cp.stderr)[-800:])
    for name in ("torch", "torch_neuronx", "nki", "nkilib"):
        d = env.get(name) or {}
        lvl = "PASS" if d.get("path") else "FAIL"
        add(lvl, name, f"{d.get('version') or ''} {d.get('path') or d.get('error') or ''}".strip())
    m = env.get("moe") or {}
    add("PASS" if m.get("block_configs") else "FAIL", "nkilib MoE block configs",
        m.get("nkilib_msg", "") if m.get("block_configs") else f"no per-block-size phase configs: {m.get('nkilib_msg')}")
    add("PASS" if m.get("load_k") else "WARN", "nkilib MoE TILES_IN_LOAD_K",
        "reaches the matmuls" if m.get("load_k") else "dropped before the matmuls (older nkilib): not tuned")
    add("PASS" if m.get("ntt") else "FAIL", "torchtitan-neuron MoE ops", m.get("ntt_msg", "missing"))
    add("PASS" if m.get("tuning_path") else "FAIL", "experts converter tuning_path",
        "NeuronMXFP8GroupedExpertsConverter.Config.tuning_path" if m.get("tuning_path") else
        "no tuning_path: use KCT_MOE_TUNING_PATH with an NTT that reads $TORCHTITAN_NEURON_MXFP8_MOE_TUNING, or upgrade")
    if a.deps_only:
        _doctor_report(checks, env, a)
    tc = env.get("trace_cache_env")
    add("PASS" if tc == "0" else "FAIL", "trace cache (tuning workers)", f"NKI_ENABLE_TRACE_CACHE={tc}")
    sh = os.environ.get("NKI_ENABLE_TRACE_CACHE")
    add("PASS" if sh == "0" else "WARN", "trace cache (this shell)",
        f"NKI_ENABLE_TRACE_CACHE={sh or 'unset'}: training A/Bs must run with 0, or a cached trace keeps the old tiling")
    add("INFO", "environment tag", image_tag(a.image_tag) or "unset (pass --image-tag or set KCT_IMAGE_TAG to record it)")
    _doctor_report(checks, env, a)


def _doctor_report(checks, env, a):
    width = max(len(c[1]) for c in checks)
    for lvl, name, msg in checks:
        print(f"[{lvl:4s}] {name.ljust(width)}  {msg}")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(dict(checks=checks, env=env, ts=now(), host=socket.gethostname()), f, indent=1)
    bad = [c for c in checks if c[0] == "FAIL"]
    print("doctor: " + ("FAIL" if bad else "PASS"))
    sys.exit(1 if bad else 0)


# ----------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(prog="kct.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("manifest", help="dedupe call dump(s) into sites")
    p.add_argument("--dump", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--executed", nargs="*", help="files listing executed keys (MXFP8_AUTOTUNE log lines or dumps); "
                   "sites none of whose keys appear are dropped as trace-only")
    p.add_argument("--drop-unsharded", help="comma list of un-sharded weight shapes OUTxIN; sites on them are dropped")
    p.add_argument("--keep", help="regex; keep only sites whose id/kernel/fullsig/key matches")
    p.add_argument("--drop", help="regex; drop sites whose id/kernel/fullsig/key matches")
    p.add_argument("--keep-invalid", action="store_true", help="keep sites the plugin flags as untunable")
    p.add_argument("--keep-trace-only", action="store_true",
                   help="keep sites that look trace-only (count << median, un-sharded weight); default drops them")
    p.add_argument("--calls", help="SITE=N,...: executed calls per training step for these sites (overrides the "
                   "call-order estimate; e.g. MoE: forward = layers x (1 + full-AC recompute), backward = layers)")
    p.add_argument("--full-count", action="store_true",
                   help="dense MoE sites: add a site at the full receive capacity (every block runs)")
    p.add_argument("--tails", action="store_true",
                   help="dense MoE sites: add one site per tail size (balanced count + one shortened block)")
    p.add_argument("--site-kwargs", help="JSON object merged into every dumped call's kwargs before dedupe (e.g. "
                   "the replay routing from moe_routing.py)")
    p.add_argument("--proxy", type=int, default=0,
                   help="add a screening proxy site per site the plugin can shrink (scale factor, e.g. 8); screening "
                   "stages then run on the proxy and finals on the exact call")
    p.set_defaults(fn=cmd_manifest)

    p = sub.add_parser("plan", help="generate jobs for one stage")
    p.add_argument("--manifest", required=True)
    p.add_argument("--stage", required=True, choices=STAGES)
    p.add_argument("--results")
    p.add_argument("--top", type=int, help="seeds per key (neighbors/ratios, default 3), k (fused, 4), finalists (finals, 4)")
    p.add_argument("--per-key-cap", type=int, help="max candidates per key (stock 48, neighbors 36, ratios 6)")
    p.add_argument("--reps", type=int, help="rep jobs per item (default 3 for baseline/finals, else 1)")
    p.add_argument("--sites", help="comma list of site ids")
    p.add_argument("--tag", help="job_id prefix (default: stage); use e.g. finals2 to re-run finals")
    p.add_argument("--cross-cap", type=int, default=4, help="finals: shared-key cross candidates per site")
    p.add_argument("--base-overlay", help="existing tuned JSON used as the baseline instead of the kernel default")
    p.add_argument("--stop-gain", type=float, default=0.01,
                   help="neighbors: skip a key whose last neighbors round improved its site by less than this "
                   "(0 disables)")
    p.add_argument("--seed-context", choices=("best", "default"), default="best",
                   help="multi-phase sites: hold the other phases at the best measured map (best) or at the "
                   "kernel default (default) while varying one phase")
    p.add_argument("--screen-shared-everywhere", action="store_true",
                   help="screen a key in every site that uses it (default: once, in its owner site)")
    p.add_argument("--seed-json", help="seeds: comma list of tuned-config JSONs ({key: entry}) to measure as "
                   "screening candidates")
    p.add_argument("--include-json", help="finals: comma list of tuned JSONs ({key: entry}) whose maps are measured "
                   "too (e.g. an existing tuning, for a same-session comparison)")
    p.add_argument("--exact", action="store_true", help="screen on the exact sites even where a proxy exists")
    p.add_argument("--fused-keys", type=int, default=3,
                   help="fused, sites with > 2 phase keys: combine the top-k of at most this many keys (the ones the "
                   "screening improved most), the others held at the best map")
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_plan)

    p = sub.add_parser("run", help="execute jobs (resume-safe)")
    p.add_argument("--manifest", required=True)
    p.add_argument("--jobs", required=True)
    p.add_argument("--results", required=True)
    p.add_argument("--cores", default="auto", help="auto (spread over devices) | 0-15 | 0-63:2 | 0,4,8")
    p.add_argument("--parallel", type=int, default=32,
                   help="concurrent jobs (default 32 = two per trn3 device; pilot: within +-1%% of one per device)")
    p.add_argument("--reps", type=int, default=1, help="profiled warm executions per job (one result line each)")
    p.add_argument("--warmup-profiles", type=int, default=1,
                   help="profiled executions to discard first (exec 2 of a fresh load is often 1.5-2.5x high)")
    p.add_argument("--timeout", type=int, default=900)
    p.add_argument("--workdir", help="job dirs, NEFFs and operand cache (default: <dir of --results>/work)")
    p.add_argument("--cache-dir", help="operand/reference cache (default WORKDIR/cache)")
    p.add_argument("--python", help="interpreter for workers (default: this one)")
    p.add_argument("--no-reuse-neff", action="store_true", help="recompile even if this config's NEFF exists")
    p.add_argument("--retry-infra", action="store_true", help="re-run jobs whose only results are infra_fail")
    p.add_argument("--keep-ntff", action="store_true")
    p.add_argument("--image-tag")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("rank", help="tables from results")
    p.add_argument("--manifest", required=True)
    p.add_argument("--results", required=True)
    p.add_argument("--stage")
    p.add_argument("--per-key", type=int, default=0, help="show the top N single-phase latencies per key, with their configs")
    p.add_argument("--tried", action="store_true",
                   help="per key: how many distinct configs were measured and how often each knob value was tried")
    p.add_argument("--fail-lines", type=int, default=15)
    p.set_defaults(fn=cmd_rank)

    p = sub.add_parser("emit", help="write tuned.json + provenance")
    p.add_argument("--manifest", required=True)
    p.add_argument("--results", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--min-gain", type=float, default=0.01)
    p.add_argument("--min-n", type=int, default=3, help="minimum passing measurements for a finalist (median of "
                   "fewer than 3 is a mean of outliers: single captures can read 2-3x high)")
    p.add_argument("--stages", help="comma list of stages or job_id tags to read (default finals; finals2 = that round only)")
    p.add_argument("--base-overlay", help="existing tuned JSON the baseline used (kept for untuned keys)")
    p.add_argument("--image-tag")
    p.set_defaults(fn=cmd_emit)

    p = sub.add_parser("variants", help="write top-K candidate tuned JSONs from finals for in-graph selection")
    p.add_argument("--manifest", required=True)
    p.add_argument("--results", required=True)
    p.add_argument("--top", type=int, default=3)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--min-n", type=int, default=3)
    p.add_argument("--stages", help="comma list of stages or job_id tags to read (default finals, which already "
                   "pools every finals round: finals2, finals_ref, ...)")
    p.add_argument("--phase-default", nargs="?", const="all", choices=("all", "per-site"),
                   help="add v1 variants with one phase of each fused site at the kernel default")
    p.add_argument("--extra-variant", action="append", metavar="NAME=FILE.json",
                   help="add a hand-made tuned JSON as a variant (recorded in variants.json)")
    p.set_defaults(fn=cmd_variants)

    p = sub.add_parser("ingraph", help="pick per-site variants by in-graph kernel time")
    p.add_argument("--manifest", required=True)
    p.add_argument("--variants", required=True, help="variants.json written by `variants`")
    p.add_argument("--times", required=True, help="CSV: variant,site_id,ingraph_us (median over layers)")
    p.add_argument("--out", required=True)
    p.add_argument("--baseline-variant", default="base")
    p.add_argument("--min-gain", type=float, default=0.01)
    p.add_argument("--noise-floor", type=float, default=0.03,
                   help="gain required where no map ran in two variants, so the noise is unmeasured")
    p.add_argument("--ignore-noise", action="store_true",
                   help="switch a site even when its gain is inside the spread of repeated in-graph readings")
    p.add_argument("--allow-missing", action="store_true",
                   help="don't fail when a profiled variant has no time for a site it changes")
    p.set_defaults(fn=cmd_ingraph)

    p = sub.add_parser("swaps", help="per-component swaps between two tuned JSONs, for step-time arbitration")
    p.add_argument("--manifest", required=True)
    p.add_argument("--base", required=True, help="tuned JSON to start from (e.g. the in-graph selection)")
    p.add_argument("--other", required=True, help="tuned JSON to take components from (e.g. emit)")
    p.add_argument("--out-dir", required=True)
    p.set_defaults(fn=cmd_swaps)

    p = sub.add_parser("merge", help="combine tuned JSONs with disjoint or agreeing keys into one file")
    p.add_argument("--tuned", nargs="+", required=True, help="tuned JSONs (emit / ingraph outputs)")
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_merge)

    p = sub.add_parser("doctor", help="environment checks")
    p.add_argument("--expect-compiler")
    p.add_argument("--image-tag")
    p.add_argument("--python")
    p.add_argument("--workdir")
    p.add_argument("--out")
    p.add_argument("--deps-only", action="store_true",
                   help="check only the Python packages and their plumbing (no devices, profiler or compiler "
                        "parity); scripts/setup_env.sh uses it")
    p.set_defaults(fn=cmd_doctor)

    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
