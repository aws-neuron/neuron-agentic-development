# Disaggregated Inference (DI) for a ported model

Read this before Step 12 (and Step 1i) of the autoport skill. It covers what a new port has to satisfy
so that it serves under Disaggregated Inference. Prefill engines (`kv_producer`) ship KV over
NIXL/LIBFABRIC to decode engines (`kv_consumer`), and a CPU-only proxy routes each request.
It also covers how to prove DI works for both deployment flavors:

| Flavor | Layout | Launch | CI `nodeCount` |
|---|---|---|---|
| **Colocated** (single-node) | P and D engines on one trn2, each on a disjoint `NEURON_VISIBLE_DEVICES` window | `mpirun -n P+D` on one node | 1 |
| **Multi-node** | One engine per node, each on cores `0..TP-1` of its own node | one MPI rank per node from any launcher (§4 D3) | P+D |
| **Multi-node, engine across nodes** | Each engine spans `N` nodes: an API (head) node plus `N-1` headless nodes (§7) | as above | (P+D)×N |

Reference implementation: Gemma4-31B on `feat/gemma4-di-tests`. See
`test/models/gemma4/gemma4_31b/bf16/e2e/test_logits_di.py`, `test_gsm8k_di.py`,
`performance/test_di_throughput.py`, and the Gemma4 entries in `ci/test-manifest-di.yaml`.
The generic xPyD pattern, which covers colocated and multi-node in one body, is in
`test/vllm_neuron/model/gpt_oss/bf16/e2e/test_logits_di.py`. The design doc is in-tree at
`docs/design/vllm/disaggregated-inference.md` and the tutorial at `docs/tutorials/tutorial-di-1p1d-xpyd.md`.
Both trees use the same paths for these two docs.

## 1. Model-side contract

DI needs **no DI-specific model code** when P and D run at the same TP. Gemma4 shipped DI with
zero changes under `vllm_neuron/model/gemma4/`; every DI commit there is a test or an
infrastructure change. What the model *does* own is the KV layout that the connector registers.
Which of the rules below the connector asserts depends on the branch. The
`feat/gemma4-di-tests` connector asserts the 5-D K/V shape, the absence of mamba state, and
uniform slab sizes inside `register_kv_caches`. `integ/neuron-staging-nki06` asserts only
uniform `block_lens` at handshake. **Do not rely on an assert to catch a violation.** Check
every rule statically, in D0. A violated rule can fail at startup, fail at the first transfer,
or decode silently wrong output.

The model's DI-relevant surface is `get_kv_spec()`, which returns `KVSpec`/`LayerSpec`
(`vllm_neuron/model/kv_cache.py`), plus `bind_kv_cache`, plus one flag vLLM derives from the HF config
rather than the port: `model_config.use_mla` (K9). The runner allocates one
`(2, num_blocks, kv_heads_per_rank, block_size, head_size)` tensor per layer and binds `[k, v]`
views into the model. `NeuronNixlConnector.register_kv_caches` registers the K slab and the V slab
of every layer as NIXL regions.

| # | Requirement | Where it is enforced | Typical violator |
|---|---|---|---|
| K1 | Every layer's cache is the runner's 5-D `(2, …)` K/V pair. A `LayerSpec` with `k_cache_only` / `key_only` set (on branches whose `LayerSpec` has these fields) gives a K-only cache. | `cache.dim() == 5 and cache.shape[0] == 2` in `register_kv_caches` (gemma4-branch connector) | `deepseek_v4_flash` (`k_cache_only=True`) → **DI unsupported**, record ❌. MLA stored as a 1-head K/V pair (`deepseek_v32`: `num_kv_heads=1, head_size=576`) passes K1 on the model side, but see K9: vLLM still flags it as MLA. |
| K2 | **Every piece of per-request state the decode step reads lives in the KV cache that NIXL transfers** | Partly: `assert not self._has_mamba` (gemma4-branch connector). Nothing catches state kept in model buffers. | Linear-attention / DeltaNet / SSM hybrids that keep recurrent and conv state in model buffers (indexed by request slot), or list only the full-attention layers in `get_kv_spec`. The state is never shipped, so decode runs on missing state → **DI unsupported**, record ❌. Placeholder or state-sized specs also tend to break K4. |
| K3 | Every layer has the same `num_blocks` | `register_kv_caches` | — |
| K4 | **Per-rank page bytes = `kv_heads_per_rank × head_size × dtype_bytes` are identical for every layer** | slab-size assert in `register_kv_caches` plus the uniform-`block_lens` asserts in the handshake | Hybrid SWA/global models whose two layer types have different `(kv_heads, head_dim)`. Gemma4 passes at TP8 because SWA is 2×256 and global is 1×512, but at other TP degrees the two can diverge. |
| K5 | `get_kv_spec()` reports **per-rank** `num_kv_heads` (after GQA replication) and sets `sliding_window_size` on SWA layers | `NeuronModelRunner.get_kv_cache_spec` | Reporting global heads, or omitting the window (the connector's SWA N-1 alignment then never engages) |
| K6 | `bind_kv_cache` keeps the runner's tensors (views only, no realloc/copy) | NIXL registered the runner's tensors | A model that clones or re-lays-out the cache in `bind_kv_cache` |
| K7 | The decode graph handles the "last prompt token recompute": decode loads KV for tokens `0..N-2` and runs token `N-1` itself as a decode-shaped step | `core/scheduler.py` (DI path) | Usually free for attention KV, because overwriting the slot for token `N-1` is idempotent. **Any recurrent state (DeltaNet, GDN, SSM, conv) breaks K7 even when it lives inside the transferred KV cache.** Prefill has already folded token `N-1` into the state, so decode applies it twice → **DI unsupported** unless the framework ships the state from before token `N-1` or skips the state update on the re-run, which is a connector/scheduler change and not a port change. Any model with other prefill-only state outside the KV cache, such as a vision prefix, must recreate it on decode, or the first decode token is wrong. |
| K8 | When KV heads are replicated or sharded across more ranks than there are KV heads, **the KV-head shard each rank holds must follow the connector's rank mapping** (rank `r` holds head `r // replicas`, contiguous blocks). The connector reads decode rank `r`'s KV from the prefill rank it maps `r` to | `neuron_nixl_connector.py` TP mapping (`head_ratio`, `(r // k) * k` source rank) | A port that assigns `rank % num_kv_heads` (interleaved): every decode rank reads the wrong head's KV and decodes **silently wrong output**, even at equal TP. Seen in a MiniMax-M2 port. Check it with a CPU test, or by arithmetic from the source when the mapping is simple: for every decode rank `r`, compute the KV head the port gives rank `r` and the head the connector reads for `r` (`(r // k) * k` source rank, head `r // replicas`), and require them equal. Fix: give the port the connector's shard order. A framework-side alternative is a connector rule that, when P TP == D TP with no DCP and head_ratio 1, decode rank r reads prefill rank r, which works for any head order (confirmed on device: Step-3.7 sigma 11.96 → 0.58, Step-3.5 5.84 → 0.95 at 4 nodes); use it only if the tree's connector already has it (`grep -n _same_rank_layout vllm_neuron/vllm/kv_connector/neuron_nixl_connector.py`), not as a change carried in a port. Symptom, both at equal P/D TP: prefill ranks other than 0, R, 2R, … log "retrieved by 0 remote worker(s)" **and** the DI logits are wrong. |
| K9 | **vLLM's `model_config.use_mla` is False on every DI engine.** vLLM decides MLA from the HF config, not from the port: `model_type` in its DeepSeek-MLA list (`deepseek_v2`, `deepseek_v3`, `deepseek_v32`, `kimi_k2`, …) with `kv_lora_rank` set gives `use_mla=True` even when the Neuron port stores MLA as a 1-head K/V pair. Upstream NIXL then registers the runner's `(2, …)` tensor as ONE region per layer (no K/V split) | Upstream NIXL `register_kv_caches`: `assert cache.shape[0] == num_blocks` → `AssertionError: All kv cache tensors must have the same number of blocks` at startup; the server log shows `Registering KV_Caches. use_mla: True`. With a layout that slips past the assert it would read the wrong bytes | `deepseek_v32` (confirmed on device). Set `VLLM_MLA_DISABLE=1` on every DI engine (the DI test env, the launch scripts and the DI CI entries' `env:`); the log then shows `use_mla: False` and registration splits K and V. Registration with the flag was confirmed on device; an end-to-end DI logit result for an MLA port has not been recorded yet, so treat its D2/D3 as the proof. If the port relies on vLLM's MLA path, DI is unsupported: record ❌ |

**Path to supporting recurrent-state models (framework work, not a port change).** Upstream vLLM (0.31, `kv_connector/v1/nixl/base_scheduler.py` `_prefill_backoff`) already solves K7 when the state is declared as a vLLM `MambaSpec` group. The prefiller stops one token short, and the decoder recomputes `h(N)` from the transferred `h(N-1)`. On Neuron two pieces are missing:
1. The port must expose its recurrent and conv state through `get_kv_spec` / `get_kv_cache_spec` as a `MambaSpec`, not as model buffers or a widened attention spec.
2. `NeuronNixlConnector.register_kv_caches` must register those SSM slabs. Today it asserts `not self._has_mamba`.

Until both land, record such a model as **unsupported on the current Neuron stack**, and name this path in the verdict.

**Where a recurrent-state port keeps its state today.** Any of the current patterns is fine for the non-DI port: model-owned buffers indexed by request slot (for example `block_table[:, 0]`, sized by `num_gpu_blocks_override`), or a widened attention spec. None of them makes DI work (K2/K7). The port must not pretend support: no DI tests, no DI CI entries, no ✅ DI rows, and no placeholder `get_kv_spec` entries that only exist to pass the connector asserts. The upstream route is the `MambaSpec` path above.

Hybrid TP (prefill TP ≠ decode TP) adds two rules:

- **H1:** prefill TP > decode TP is rejected unless the model implements DCP.
- **H2:** head_ratio uses one global `get_total_num_kv_heads()`, so hybrid TP is only correct when
  **every layer has the same KV-head count**.

Models with mixed KV-head counts must use equal TP on P and D, which is the Gemma4 rule.

DCP adds platform checks: `tp >= dcp * num_kv_heads`, `(num_q_heads/num_kv_heads) % dcp == 0`,
`tp % dcp == 0`, `cp_kv_cache_interleave_size == block_size`. It also needs DCP-aware attention in
the model, which `llama3` has. **Do not add DCP during a port.** Record it as ❌/deferred.

### K4 check (run it, do not eyeball it)

For every distinct layer type and every TP you plan to ship:

```
kv_heads_per_rank = max(1, num_kv_heads // tp)     # GQA replication when tp > num_kv_heads
page_bytes        = kv_heads_per_rank * head_size * dtype_bytes
```

All layer types must give the same `page_bytes` at that TP. If they differ at a TP, DI is
unsupported **at that TP**. List the TPs where it holds and test only those. Prefer to confirm
against the real spec rather than the formula. Instantiate the model on `meta` (the equivalence
adapter already does this), call `get_kv_spec()`, and compare the products per layer. Building the attention
modules usually needs a TP group: stub it (for example `types.SimpleNamespace(world_size=tp, rank_in_group=0)` for the
group the layers query) and build only the attention modules. When every layer has the same
`(num_kv_heads, head_dim, dtype, sliding_window)` in the HF config, the formula is enough; record which you used.

## 2. Connector and serve flags

- **Always name `NeuronNixlConnector`** in `--kv-transfer-config`. It extends upstream
  `NixlConnector` with the Neuron K/V-slab registration, DCP mapping and sliding-window
  alignment. Some branches rewrite `NixlConnector` → `NeuronNixlConnector` in
  `vllm_neuron/vllm/platform.py`, but `integ/neuron-staging-nki06` does not. Naming it
  explicitly works on both.
- `"kv_buffer_device": "cuda"` is required: `"neuron"` is rejected. `"kv_connector_extra_config":
  {"backends": ["LIBFABRIC"]}` selects the transport.
- Models whose `get_kv_spec()` sets `sliding_window_size` on some layers: add `--no-disable-hybrid-kv-cache-manager`. A port that declares its sliding layers as full-length caches does not need it. The
  connector's SWA N-1 alignment only engages when a `SlidingWindowSpec` group exists. The GPT-OSS
  DI examples pass this flag.
- Multimodal checkpoints served text-only: add `--limit-mm-per-prompt` with **0 for every modality the model's
  processor supports** (`supported_mm_limits`; Gemma4 is `{"image":0,"video":0,"audio":0}`, Qwen3-VL has no
  `audio`). With every limit at 0 vLLM treats the model as text-only (`supports_multimodal_inputs` is False), so no
  `vision_neuron_config` is needed. That does **not** by itself keep the KV consumer off the multimodal path (on
  vllm-neuron 0.31.0.1.2.0 the decode engine still logs `Multimodal on-device encoder cache path enabled`). Whether
  the two §5 hazards hit depends on the model, so check both in D0 rather than applying fixes blindly:
  - **Encoder warmup crash**: the platform injects an encoder config only when the HF config has a `vision_config`
    (Qwen3-VL, Gemma4); an audio-only model (Qwen3-ASR) gets none. For a `vision_config` model set
    `VLLM_NEURON_SKIP_ENCODER_WARMUP=1` on every server (test env, launch scripts, DI CI `env:`) up front.
  - **Encoder inputs in the decode graph**: read the runner's encoder-input gate in `_prepare_inputs`
    (`grep -n 'is_prefill_step' vllm_neuron/vllm/worker/neuron_model_runner.py`). It is a hazard only when the gate
    can be true on the consumer's first step: `is_prefill_step` is derived from request state
    (`not self._is_decode()`) **and** the model has an encoder cache (`encoder_cache is not None`; vision models do,
    the audio-only Qwen3-ASR port did not). Then add the step-shape gate (§5) as a separate framework commit before
    the first device run. If the gate already uses `_is_decode_shaped(attn_metadata)`, or the model never builds an
    encoder cache, no change is needed.
- Role-specific warmup is automatic. The worker skips prefill graphs on a pure `kv_consumer`
  and decode graphs on a pure `kv_producer`. `kv_both` compiles both. The model needs
  nothing for this. The exception is a model whose `factory.py` picks a role-dependent variant,
  as GPT-OSS does with giga-kernel decode via `should_use_gk_decode(..., kv_role)`.

## 3. Environment and layout

| Setting | Value | Why |
|---|---|---|
| `NEURON_VISIBLE_DEVICES` | colocated: engine `i` (prefill first) → `i*TP .. (i+1)*TP-1`; multi-node: `0..TP-1`, or `0..TP/N-1` on each node of an engine across `N` nodes | Disjoint, contiguous, zero-based-per-process windows (see the Step 9 feasibility gates) |
| `(P + D) × TP` | `<= 64` on trn2.48xlarge (LNC2) | Colocated only |
| `VLLM_NIXL_SIDE_CHANNEL_HOST` | `0.0.0.0` | |
| `VLLM_NIXL_SIDE_CHANNEL_PORT` | `5559 + i*100` per engine | Must be distinct per engine on one node |
| HTTP ports | prefill `8100+k`, decode `8200+k`, proxy `8000` | The convention every helper assumes. A port whose own multi-node serve command uses one API port for every engine (often `8000`) collides with the proxy on the decode API node: override `--port` per role, or move the proxy (one port used `8300`) |
| Engine master / rendezvous ports | `29650 + i` in the templates (`ENGINE_MASTER_BASE_PORT`) | Check them against the port's own helper ports (status boards, TCPStores, launcher rendezvous) and move the DI base when they collide; one port's status board used `29650` |
| `engine_id` | unique per engine, deterministic, and the same on every node of an engine that spans nodes (`<role>-<i>-<engine node 0 IP>`) | NIXL tracks handshakes per engine; the head serves the metadata of all its ranks |
| `VLLM_NEURON_BACKEND` | the route the CI entry declares: `backends: [neuron_native]` → `neuron_native` (set it explicitly; tree and image defaults vary). Confirm the route from the server log line `... on the Neuron native route` (`platform.py`); vLLM's `Unknown vLLM environment variable detected: VLLM_NEURON_BACKEND` warning is harmless (the plugin reads it, vLLM does not) | The XLA route (`vllm_neuron`) is deprecated and gave false DI failures. Check `node*/env.txt` or the server log for the route that ran |
| `FI_EFA_ENABLE_SHM_TRANSFER` | `"0"` on colocated runs | Without it, single-node DI can return **silently wrong** output |
| `VLLM_CACHE_ROOT` | per engine, private and node-local (`/tmp/$USER/vllm_cache_<role>_<i>`, the template default) | Avoids compile-cache races between engines on one node and lock-file clashes with other users |
| `VLLM_NEURON_NIXL_PROG_THREAD` | `0` with many engines, where present | Stops every worker spinning a host core |
| `--distributed-timeout-seconds` / `VLLM_ENGINE_READY_TIMEOUT_S` | raise for 4 or more colocated engines | Staggered worker spawn exceeded the 300 s default for 1P3D TP16 |

## 4. Validation ladder

Run the rungs in order and stop at the first failure. Then triage with §5. Run every device
rung on the route the CI entry declares (`backends: [neuron_native]` → `VLLM_NEURON_BACKEND=neuron_native`,
the default; check neighbouring entries of the tree). Results from the deprecated XLA route
(`vllm_neuron`) do not count, in either direction.

**Backend preflight (before any device rung).** Confirm the image can run that route on every node:
`python -c "import libtorch_neuronx_lite, torch.distributed as d; print('neuron' in d.Backend.backend_list)"` must
print `True`. The `neuron` c10d backend is registered when `libtorch_neuronx_lite` is imported (vLLM imports it
at engine start), so the import must come first: without it the check prints `False` even on a working image. An
`ImportError` on `libtorch_neuronx_lite` means the image cannot run the native route.
Also check `pip show vllm` against the tree's pin (`requirements/core.txt`): a tree and an image from different
vLLM lines do not run together. If the image cannot run `neuron_native`, get the tree's CI image (the image its
CI dispatches, with the event-matched Neuron driver) rather than running on the XLA route. If none is available,
you may run the rungs on `vllm_neuron` for a smoke signal (the template test then needs `DI_ALLOW_XLA_SMOKE=1`), but report them as **XLA-route, not counted** and
record D2/D3 as `not run (neuron_native unavailable: <error>)`, never ✅.

1. **D0 — static contract.** K1–K9 and H1/H2 hold (K9 needs vLLM's `ModelConfig.use_mla` for the port's HF config, not just `get_kv_spec()`); for a multimodal config also check that the DI checker reads `get_text_config().vocab_size` (§5), and the K4 table is recorded for each shipped TP.
   No device time.
2. **D1 — colocated smoke.** Generate the launch scripts from `run_di_server.sh.template` and
   `run_di_proxy.sh.template`. Start prefill, then decode, then the proxy, and send one
   completion. Pass: both servers healthy, the decode log shows a NIXL handshake and a completed
   transfer, and the output text matches a non-DI server started with the same flags (`KV_CONNECTOR=none
   ./run_di_server.sh` on a free core window), not `run.py`, whose prompt and config usually differ. A divergence
   at a near tie (check the HF top-2 margin) is not a failure; D2 is the correctness gate.
   Skip D1/D2 (record N/A) when one engine needs more than one node.
3. **D2 — colocated DI logit validation.** Generate `test_logits_di.py` from the template and run
   `FI_EFA_ENABLE_SHM_TRANSFER=0 mpirun --oversubscribe -n 2 -x FI_EFA_ENABLE_SHM_TRANSFER pytest ...::test_di_1p1d_logit_validation -k tp<N>`
   (add `--allow-run-as-root` when running as root, as in most containers). D2 runs pytest directly rather than through
   `run_di_server.sh`, so `FI_EFA_ENABLE_SHM_TRANSFER=0` (§3) must be in the pytest environment and forwarded to every
   rank with `-x`; without it a colocated run can return silently wrong KV (§5). `--oversubscribe` avoids "not enough slots" when a scheduler gave the shell a one-slot allocation. It reuses the colocated
   goldens and tolerances, so the result is directly comparable with Step 10. This is the
   correctness gate: a throughput run cannot detect a wrong KV transfer. Pass needs both the
   logit check and `Num successful transfers=N` with N > 0 in the decode log (the test asserts both).
4. **D3 — multi-node DI**, `test_di_multi_node_1p1d_logit_validation` on `(P+D) × NODES_PER_ENGINE`
   nodes. It runs on whatever cluster the user has; the only requirement is the launch contract
   below. Ask the user how they start multi-node MPI jobs (or detect it: `sinfo`/`squeue`,
   `kubectl`, a hostfile, a PBS/LSF `mpiexec`) rather than assuming a scheduler.

   **Launch contract.** One MPI rank per node, all in one `COMM_WORLD`, ranks ordered prefill
   nodes first. The template's `_discover_nodes` allgathers each rank's address, so no hostname
   convention is needed (`DI_NODE_IP=<addr>` overrides a node's address when it has several
   interfaces). A world of size 1 falls back to the tree's `detect_di_role`, which resolves only
   MPIJob pod hostnames (`<prefix>-worker-<i>`); anywhere else the template's assert stops a run
   that discovered just one address. Examples, all with one rank per node:

   | Cluster | Launch |
   |---|---|
   | Hosts reachable over SSH (EC2, ParallelCluster without a scheduler) | `mpirun -N 1 --hostfile <hosts> -x <VAR> ... pytest <test>` (Open MPI; `-x` forwards each env var) |
   | Slurm | `srun -N <n> --ntasks-per-node=1 --mpi=pmix pytest <test>` inside an `sbatch -N <n> --exclusive` job |
   | Kubernetes / EKS (MPI operator) | an MPIJob with one worker pod per node. In CI, register the §6 entry with `nodeCount` = (P+D) × nodes per engine. Interactively, inside a running MPIJob, run from the **launcher** pod: `mpirun --allow-run-as-root -N 1 --hostfile /etc/mpi/hostfile -x PATH ... /opt/conda/bin/python -m pytest <test>` (the launcher has root ssh to every worker) |
   | PBS / LSF | `mpiexec -n <n> -ppn 1 pytest <test>` (or the site's per-node flag) |

   **Every node also needs** (whatever the launcher):
   - the vllm-neuron tree, the checkpoint and the golden cache at the same path on every node
     (shared filesystem or an identical copy), and the test helpers pointed at them: `get_model_checkpoint` looks in
     `NXDI_CHECKPOINT_CACHE/<org>_<name>` first (if the model is not there, download
     it from the HF Hub once into a shared directory named `<org>_<name>` and point `NXDI_CHECKPOINT_CACHE` at its parent),
     and `VLLM_NEURON_GOLDEN_CACHE_DIR` should be a shared directory. Compute the golden on CPU **before** taking
     the devices (run the reference hook once on a CPU host or node into that directory): the template computes it on
     the checker after both servers are healthy, which leaves the devices idle, for minutes on small models and
     much longer for multimodal references;
   - the route the CI entry declares (`VLLM_NEURON_BACKEND=neuron_native`) and the entry's `env:`;
   - `FI_PROVIDER=efa FI_EFA_USE_DEVICE_RDMA=1 FI_EFA_FORK_SAFE=1` (pytest forks the servers after
     libfabric/MPI init) and `FI_EFA_ENABLE_SHM_TRANSFER` **unset** (colocated only);
   - **no** job-wide `MASTER_ADDR`/`MASTER_PORT`/`NODE_RANK`/`NNODES`: vllm-neuron builds the
     Neuron CCOM root from `MASTER_ADDR`, and a job-wide `MASTER_ADDR=<node 0>` made a one-node
     decode engine fail to bind (`bind(<node0 ip>:61234) Cannot assign requested address`). The
     template and port launchers set these per engine;
   - compile caches on node-local disk (§5), and a private, writable `/tmp` cache dir;
   - a per-node log directory, so each node's `pytest.log` and server logs survive the run: set
     `VLLM_NEURON_TEST_LOG_DIR` (otherwise the test helpers write server logs to pytest's
     cwd);
   - the right interpreter in a **non-login** shell: `ssh`/`mpirun`-started processes do not source the image's
     profile, so `python3` may resolve to a system Python without torch/vllm/mpi4py. Pass the full path (for example
     `/opt/conda/bin/python -m pytest`) and forward the environment explicitly: `mpirun -x PATH -x LD_LIBRARY_PATH
     -x VLLM_NEURON_BACKEND -x <every var the test or entry sets>`. Under Open MPI as root also add
     `--allow-run-as-root`.

   **Node preflight** (run it on every node before the test; one line per node):
   `ls /dev/neuron[0-9]* | wc -l` (16 on trn2.48xlarge), `/opt/amazon/efa/bin/fi_info --version` (libfabric; not on a non-login PATH; ≥ 2.6
   when an engine spans nodes), `cat /sys/module/efa/version` (efa driver; ≥ 3.3 when an engine
   spans nodes), `grep -o 'isolcpus=[^ ]*' /proc/cmdline`. Keep nodes that fail out of the run.

   Pass: pytest rc 0 on every node and decode transfers > 0. If there are not enough nodes, or no
   multi-node launcher is available, record `multi-node: not run` rather than ✅. If nodes exist but
   none passes the preflight, one empirical attempt is allowed (a one-engine-per-node run can still
   pass, §5). If it fails, record `multi-node: not run` with the failure signature (the log line
   and the job id) and the preflight output; it is not ❌ unless the failure is the model's.
   Without MPI, the launch scripts still give a manual smoke: `COLOCATED=0` servers on each node,
   then `PREFILL_HOSTS=<A> DECODE_HOSTS=<B> ./run_di_proxy.sh`.
5. **D4 — optional.** Colocated throughput (`test_di_throughput.py`, `suites: [manual]`), and
   a GSM8K DI test only if the model's colocated `test_gsm8k.py` exposes the limit, threshold and buckets as
   importable constants for the DI shape (pattern: Gemma4 `test_gsm8k_di.py`, where the tree has it). If they are
   inlined in `pytest.param` literals or only cover another size, skip it and record why.

Like Step 10, a D2 or D3 sigma failure is reported, not treated as a hard blocker. A startup assert
from K1–K4 is a real "DI unsupported" result (at this TP, for K4). Record it as such and do not try
to work around it inside the connector.

## 5. Failure triage

| Symptom | Cause | Fix |
|---|---|---|
| `assert cache.dim() == 5 and cache.shape[0] == 2` | K-only cache (K1) | DI unsupported for this architecture; record ❌ with the reason |
| `no mamba support`, or decode output wrong from the first token on a linear-attention hybrid | Recurrent state not in the transferred KV (K2) | DI unsupported; record ❌ |
| `AssertionError: All kv cache tensors must have the same number of blocks` at startup, with `Registering KV_Caches. use_mla: True` in the log | vLLM treats the architecture as MLA (K9), so NIXL registers the `(2, …)` K/V tensor as one region | Set `VLLM_MLA_DISABLE=1` on every DI engine (test env, launch scripts, CI `env:`) and confirm the log shows `use_mla: False`. Not a K4 problem |
| Slab size mismatch / `block_lens not uniform` | Per-layer page bytes differ at this TP (K4) | Pick a TP where K4 holds, or record DI unsupported at this TP |
| `kv_buffer_device` rejected | `"neuron"` passed | Use `"cuda"` |
| `DCP requires kv_connector='NeuronNixlConnector'` | Plain connector with DCP | Name `NeuronNixlConnector` |
| Hangs at handshake / decode never leaves `WAITING_FOR_REMOTE_KVS` | Side-channel ports collide, `engine_id` reused, or `VLLM_NIXL_SIDE_CHANNEL_HOST` not reachable | Distinct `5559+i*100` ports and a unique `engine_id`; host `0.0.0.0`; for multi-node, check `prefill_ips`/`decode_ips` |
| Colocated output wrong but each server alone is fine | `FI_EFA_ENABLE_SHM_TRANSFER` not `0` | Export `FI_EFA_ENABLE_SHM_TRANSFER=0` |
| First decode token wrong, later tokens right | Prefill-only state not rebuilt on decode (K7), or SWA window not reported (K5) so the N-1 alignment is off | Fix `get_kv_spec`/the decode path; add `--no-disable-hybrid-kv-cache-manager` for SWA |
| `nixlNotFoundError: NIXL_ERR_NOT_FOUND` at `createBackend` | The NIXL LIBFABRIC plugin cannot load `libfabric.so.1` / `libcudart.so.*` | Put the host EFA libfabric (`/opt/amazon/efa/lib`) and a cudart (for example from the torch cu13x wheels) on `LD_LIBRARY_PATH` |
| `404 Not Found` from the prefill server via the proxy | The proxy's `model` differs from the served model name (servers started on a local path) | Pass the same `MODEL_ID` to both scripts; the server template sets `--served-model-name "$SERVED_MODEL_NAME"` |
| `Invalid device index ... must match the rank` / `len(neuron_visible_devices) == num_local_ranks` | Core window wrong for the engine | Recompute the window from §3 |
| Prefill logs "retrieved by 0 remote worker(s)" / "potentially invalid KV blocks" while pytest still passes | Decode's first (cold) step pulled the KV after the KV lease expired (30 s default). Blocks may already be freed, so a pass is luck | Set `"kv_lease_duration": 180` (or more) in `kv_connector_extra_config` for tests whose decode engine may compile or warm up after prefill finishes; count a run as a pass only without these lines |
| `N/M clients joined` at distributed init | Many engines starting at once | Raise `--distributed-timeout-seconds` and `VLLM_ENGINE_READY_TIMEOUT_S` |
| DI logit check misses by a hair (one-token K5 spike, or aggregate sigma just over 1.0) while non-DI passes; KV transfers all OK | The decode engine recomputes the last prompt token in the decode graph, which differs at bf16 level from the prefill graph. In MoE models this flips near-tie experts and spikes later tokens. Reproduce it without DI by splitting the prompt into prefill of N-1 tokens plus a 1-token decode step | Not a transfer bug. Look for a real precision defect first: a bf16 router parameter (the MiMo-V2 fix took sigma 1.03 → 0.94). Without one, check whether the tree has the keep-prefill-KV switch (`grep -rn VLLM_NEURON_DI_KEEP_PREFILL_LAST_KV vllm_neuron/envs.py`). If it does, set `VLLM_NEURON_DI_KEEP_PREFILL_LAST_KV: "1"` in the DI test env and the DI manifest entries only. If it does not, report the miss (as Step 10 does for sigma failures) and note the cause; do not implement the switch in a port. The switch makes the decode engine keep prefill's KV for the last prompt token: the recompute step's KV write goes to the null slot. Generated tokens 1+ become bitwise equal to non-DI (phi-4: 240/240). Token 0 also matches when the model's attention reads the current token from the cache. It does not act on SWA/hybrid KV groups. Never loosen a tolerance. |
| Decode engine compiles prefill buckets | `kv_both` used | Use `kv_producer` / `kv_consumer` (the throughput template uses `kv_both` on purpose, matching the in-tree runs) |
| Prefill ranks other than 0, R, 2R, … log "retrieved by 0 remote worker(s)" **and** DI logits are wrong (sigma ≫ 1) at equal P/D TP; non-DI passes | The port shards KV heads in another order than the connector's mapping (K8) | Fix the port's shard order (K8). Only if the tree's connector already has the same-rank rule (rank r reads rank r) may you rely on it instead. The log lines alone, with correct logits, are the harmless GQA-replica case |
| Every worker dies at startup with `AssertionError: Unknown backend type neuron` (or `Invalid backend: 'neuron'`) on `VLLM_NEURON_BACKEND=neuron_native` | The image has no `neuron` c10d backend: a vllm-neuron *dependencies* image or another image without `libtorch-neuronx-lite`/`torch_neuronx` native support. Not a DI or model bug | Use the tree's CI image (§4 backend preflight). Do not switch to the XLA route and count the result |
| A DI test fails that the same port passes without DI, on the XLA route | Test run on `VLLM_NEURON_BACKEND=vllm_neuron` (deprecated) | Re-run on the route the CI entry declares (`neuron_native`); do not debug XLA-route results |
| Every worker of both engines dies at `os.fork()` (`parallel_trace.py`) with `OSError: [Errno 12] Cannot allocate memory` right after NIXL registers the KV slabs, with plenty of host memory free (multi-node, ≥32 workers per node) | `NEURON_SKIP_EFA_AFFINITY=1`: each worker opens all 16 EFA NICs and fork copies their pinned pages | Drop `NEURON_SKIP_EFA_AFFINITY` from the multi-node DI entries (leave a comment saying why); keep the port's non-DI entries as they are. This was seen at ≥32 workers per node on one image, but an in-tree TP32 multi-node DI entry runs with the variable set, so it depends on the image: keep what the neighbouring entries do unless you see this ENOMEM |
| On the decode engine only, for a multimodal architecture: `no registered multimodal processor` / a multimodal budget error (XLA route), or the first DI request kills the engine with `Detected recompile ... fail_on_recompile` (native route). The decode log has `Multimodal on-device encoder cache path enabled` | The KV consumer takes the multimodal path, and the runner decides prefill vs decode from request state (`_is_decode()`), so the consumer's first step (1 token, `num_computed = N-1`) counts as prefill and passes encoder inputs into the decode-shaped graph. Independent of the vLLM version; vLLM ≥0.31 also forces multimodal embedding inputs on every consumer, even with `--language-model-only` | The port registers the upstream processor on its class (`@MULTIMODAL_REGISTRY.register_processor(...)`, as Gemma4 does with the `gemma4_mm` classes) and accepts the encoder-input kwargs in `forward` (raising on a non-empty one). The runner must gate encoder inputs on the step shape: in `_prepare_inputs` (`vllm_neuron/vllm/worker/neuron_model_runner.py`) the request-state test `is_prefill_step = not self._is_decode()` becomes `not self._is_decode_shaped(attn_metadata)`. 0.31.0.1.2.0 still had the request-state form. Make that change as a separate framework commit, record `framework_changes`, and re-run the port's non-DI logit sanity test plus one multimodal (image) logit test. The processor-registration half of this fix applies only to a port that is not already registered as multimodal |
| Prefill engine (and a plain non-DI server) crash at warmup with `AttributeError: 'NoneType' object has no attribute 'buffer'` in `_build_encoder_trace_jobs`, multimodal checkpoint with every `--limit-mm-per-prompt` at 0 | The platform injects a default encoder config whenever the HF config has a `vision_config`, but text-only mode builds no encoder cache | Not DI-specific. Set `VLLM_NEURON_SKIP_ENCODER_WARMUP=1` on the servers (test env, launch scripts, DI CI `env:`) and report the framework bug |
| `AttributeError: ... has no attribute 'vocab_size'` in the DI checker (`create_di_debug_logits_generate_fn` or a logit-flow helper), multimodal config | The helper reads the top-level `config.vocab_size`; multimodal configs keep it in the text sub-config | Read `config.get_text_config().vocab_size` in the helper (a small test-utils change, its own commit) |
| `compiler_workdir (...) is on a remote filesystem (NFS or Lustre)` (`libtorch_neuronx_lite/compile/backend.py`) | `VLLM_CACHE_ROOT` on a shared filesystem; the native route refuses it | Keep compile caches node-local: `VLLM_CACHE_ROOT` and `TORCH_NEURONX_NEFF_LOCAL_CACHE_DIR` under a private `/tmp` dir |
| `Failed to open lock file: /tmp/local_cache/locks/...` or `PermissionError` on `/tmp/hlo_cache/<key>.lock` | Node-shared default `TORCH_NEURONX_NEFF_LOCAL_CACHE_DIR` / `TORCH_NEURONX_HLO_CACHE_DIR` owned by another user | Point both at private node-local dirs (for example `/tmp/$USER/neff_cache` and `/tmp/$USER/hlo_cache`) |
| Weight load crawls, load average ≈ thread count, every vLLM thread on one CPU (`ps -eLo psr,comm`) | The host boots with `isolcpus` and the job's cpuset includes those CPUs (a scheduler cpuset or a bare host can) | Run under `taskset --cpu-list` without them, as the CI entrypoint's `taskset` prefix does, with `NEURON_RT_LOW_LATENCY_TASKS_CPU_AFFINITY` outside them; check with `ps -eLo psr,stat,comm` |
| Workers miss the gloo 1800 s timeout in `WorkerProc` init after a slow weight load (engine across nodes, checkpoint on Lustre/NFS) | Each rank pre-reads only its own files; the rest are strided reads from the shared filesystem | Stage the checkpoint on node-local disk first and point the checkpoint variable at the copy. Keep the source's basename as the copy's last path component: ports derive `checkpoint_revision()` from it |
| An engine across nodes fails at warmup: `libnccom-net.so load failed due to unsupported libfabric version`, `failed to init hierarchical communicators`, `Remote scatter-gather list too short`, `Message too long` | The cluster image's Neuron collectives (`libnccom-net.so`) refuse host libfabric 2.1, and efa driver 2.17.2g breaks the cross-node CCOM handshake, so an engine that spans nodes cannot init its collectives. NIXL KV transfer between nodes is not affected: one engine per node passed on libfabric 2.1 hosts | Run the §4 D3 node preflight (libfabric ≥ 2.6, efa driver ≥ 3.3) and keep failing nodes out of the job (the scheduler's exclude list, or leave them out of the hostfile). With no good node, see §4 D3 for what to record |
| `Debug logits file not written by worker: /dev/shm/vllm_debug_logits/port_<p>/...` with transfers > 0 | The check runs on another node than the decode API server, or the port's serve helper writes the dump under another base (`/tmp/vllm_debug_logits`) than `di_utils` reads (`/dev/shm/vllm_debug_logits`) | Run the check on decode-0's API node (the template does); make writer and reader use the same base and port |
| Decode log has no `Num successful transfers` line although requests went through | The decode server was stopped within its 10 s stats interval | Poll the decode log for the line, with a timeout, before stopping decode (the template does) |
| Other nodes fail with "node 0 exit code 0" / "engine part exited" after the checker passed | The watcher treated the checker's planned shutdown (and its headless workers exiting with it) as a failure | Treat a local exit as planned when the checker goes down within a grace period; the checker's pytest result is the verdict (the template does) |

## 6. CI manifest entries (`ci/test-manifest-di.yaml`)

Only for ports contributed to a vllm-neuron tree whose CI registers DI tests in this manifest. A
user validating on their own cluster skips this section and records the §4 results.

Copy the neighbouring DI entries of the same tree for every field this section does not name:
the id naming, `suites: [di]`, `owningTeam`, `instanceType`, the timeout field and its value,
`secret_env` and the colocated model's `env`. Raise the timeout only when a measured run needs
more (for example a long cold TP64+ compile), and keep the pytest `--timeout` below it.

- **Colocated logit validation.** `nodeCount: 1`, `backends: [neuron_native]` (the convention for
  these ports; check the neighbouring entries), the DI keys `VLLM_ENGINE_READY_TIMEOUT_S: 3600`,
  `FI_EFA_ENABLE_SHM_TRANSFER: "0"` and `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS: "1200"` in `env`, and
  an `mpirun --allow-run-as-root -n 2 pytest ... test_logits_di.py::test_di_1p1d_logit_validation -k 'tp<N>'`
  entrypoint.
- **Multi-node logit validation.** `nodeCount` = (P+D) × nodes per engine, the same `backends`, no
  SHM env var, and plain `pytest ... test_logits_di.py::test_di_multi_node_1p1d_logit_validation -k 'tp<N>'`
  with no `mpirun`: the CI's MPI operator starts one rank per pod. Follow the neighbouring
  multi-node entries on `NEURON_SKIP_EFA_AFFINITY`, and drop it if the run hits the fork ENOMEM in §5.
- **Engine across nodes (§7).** Copy the inter-node env of the port's own multi-node entry
  (`NEURON_RT_*`, `NCCL_SOCKET_IFNAME`/`GLOO_SOCKET_IFNAME: "eth0"`, the CPU-affinity vars, a larger
  `VLLM_ENGINE_READY_TIMEOUT_S`) and its `taskset --cpu-list ...` entrypoint prefix, and set
  `nodeCount: 4` for 1P1D with 2 nodes per engine. Use `suites: [manual]` when the tree registers
  large multi-node runs that way.
- **Throughput.** `suites: [manual]`, the neighbouring throughput entries' timeout, the 43200 s
  `VLLM_NEURON_BARRIER_TIMEOUT` / `VLLM_ENGINE_READY_TIMEOUT_S` / `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS`
  env, and plain `pytest` with no `mpirun`.

`pytest.ini` uses `--strict-config` but not `--strict-markers`. A new `di_*` marker only
warns. Still, reuse the existing ones: `di_test`, `di_1p1d`, `di_2p1d`, `di_1p2d`, `bs1`, `tp<N>`.

## 7. Engines that span several nodes

Large MoE ports serve one engine at TP64–TP256 across `N` = 2–4 trn2 nodes. DI then runs whole
engines of `N` nodes each. Colocated DI is N/A for them; register only the multi-node entry.
Use the port's existing multi-node serve helper and add the DI flags to it; do not invent a
second engine layout.

| Item | Rule |
|---|---|
| Nodes | `nodeCount = (P + D) × N`. Node order: prefill engines' nodes first, then decode engines' nodes; engine `e` owns nodes `e·N .. e·N+N-1` |
| Head and headless | Node 0 of each engine runs the API server: `vllm serve ... --nnodes N --node-rank 0 --master-addr <engine node 0 IP> --master-port <port> --port <8100+k / 8200+k>`. Nodes 1..N-1 run the same command with `--node-rank r --headless` (no HTTP endpoint, so start them with `subprocess.Popen`, not a health-checked `start_server`). These ports used `--nnodes/--node-rank`, not `--data-parallel-*` |
| Same flags everywhere | Every node of an engine passes identical flags, `--kv-transfer-config` included: each node reads the engine config from its own command line |
| `engine_id` | One per engine, shared by its nodes and deterministic: `<role>-<i>-<engine node 0 IP>`. A per-process uuid breaks the handshake |
| Side channel | `VLLM_NIXL_SIDE_CHANNEL_PORT = 5559 + e·100`, the same on every node of engine `e`; the head serves the handshake metadata of all its ranks |
| `prefill_ips` / `decode_ips` | The API (head) node of each engine only; the proxy gets the same lists |
| `MASTER_ADDR` | The engine's own node 0 (or unset and passed as `--master-addr`). Never one job-wide node 0: the Neuron worker builds its CCOM root from it. Drop an inherited `NEURON_RT_ROOT_COMM_ID` |
| Cores | `NEURON_VISIBLE_DEVICES = 0..TP/N-1` on each node |
| Checker and proxy | The decode-0 API node: the debug-logits dump is in its `/dev/shm`, and `create_di_debug_logits_generate_fn` talks to the proxy on `localhost` |
| Reference, prompts, tolerances | The port's own: whatever its logit or serving test uses (`run_logit_test_flow`, or `multi_prompt_logit_validation` with its own HF reference), so DI compares directly with the non-DI run. Fill the template's reference hook with it; never copy a tol map from a helper the port does not use (`None` when the port passes none). A large port computes its fp32 HF reference in the background while the engines compile: start it as a background process when the job starts (a launcher can do this on the checker), or on an idle node such as a headless one, and serve the result to the checker over a store (a shared file, a TCPStore) or HTTP. The checker waits for it with a deadline, then runs the check |
| Ports | Both engines' API servers may come from a helper that uses one port (often `8000`); give prefill and decode `8100`/`8200` or move the proxy, so the proxy on the decode API node does not collide. Check the engine master (`--master-port`) and any rendezvous ports against the port's own helper ports (status boards, TCPStores) too; one port's status board sat on the template's `29650` |
| Teardown | The checker stops its API server when done; its headless nodes exit with it. Other nodes watch the checker and treat a local exit as planned when the checker goes down within a grace period. The checker's result is the verdict |
| Env | The port's inter-node env (`NEURON_RT_*`, socket ifnames, CPU affinity, `taskset` prefix), no `NEURON_SKIP_EFA_AFFINITY`, `VLLM_ENGINE_READY_TIMEOUT_S` and test/job limits that cover a cold TP64+ compile (§6) |
| Env restore | The tree's module-scoped `_env_leak_detector` (`test/vllm_neuron/conftest.py`) fails the module when `os.environ` differs at teardown. Restore every env var the test sets (`NEURON_VISIBLE_DEVICES`, the side-channel vars, `MASTER_ADDR`, ...) at the scope that sets it: a module fixture that sets them must restore them in its own teardown |

The template supports this with `NODES_PER_ENGINE` (`test_logits_di.py.template`) and
`NNODES`/`NODE_RANK`/`ENGINE_MASTER` (`run_di_server.sh.template`). A port whose multi-node
tests use a launcher (`launch_*.py` that discovers the nodes and sets per-engine env, then runs
pytest) keeps that pattern for DI: discover `(P+D)·N` nodes, split them into engines, set the
engine's `NODE_RANK`/`MASTER_ADDR`/node list, run the DI test. Worked examples, by family, where
the tree has them: Hy3 (`hy_v3`: 2 nodes per engine, pytest entrypoint, `di.py` topology class),
Step-3.7-Flash (`step3p7`: 2 nodes per engine, launcher), MiMo-V2.5-Pro (2 nodes per engine,
launcher, SWA), MiniMax-M2.5 (2 nodes per engine, status-board teardown), GLM-5.2 (4 nodes per
engine, 8 nodes, launcher).

Any launcher that meets the §4 D3 contract works for engines across nodes: every rank gets its
global rank and the full address list from the allgather, and a port launcher runs as the
per-rank command. Preflight every node, stage the checkpoint on node-local disk (keep its
basename: ports derive `checkpoint_revision()` from it), and apply the entrypoint's `taskset`
prefix.
