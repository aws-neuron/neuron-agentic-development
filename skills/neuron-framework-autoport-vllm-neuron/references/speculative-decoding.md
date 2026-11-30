# Speculative decoding for a ported model

Read before Step 1j and Step 13. A draft proposes `k` tokens per decode step; the ported
(target) model verifies `1+k` positions in one decode pass, and the rejection sampler keeps the
longest accepted prefix plus one bonus token. With greedy sampling the output must equal the
target's own greedy output: spec decode changes how many positions are verified per pass,
never which token the target picks.

Find the in-tree references before writing code: `grep -rln SupportsEagle3 vllm_neuron/model/`
(dense: `qwen3/model.py` or `llama3/model.py`; MoE/EP: `gpt_oss/model_bf16.py`), the proposers in
`vllm_neuron/vllm/spec_decode/`, and the tutorials in `docs/tutorials/*eagle3*`.

## 1. Methods and feasibility (Step 1j)

**What the runner accepts.** vLLM accepts more methods than the Neuron runner has proposers
for; anything else raises `Unsupported speculative decoding method` at startup:

```bash
grep -n 'speculative_config.method ==' vllm_neuron/vllm/worker/neuron_model_runner.py
```

`eagle3` (and P-EAGLE, passed as `eagle3`) and `dflash` are the common set. Native MTP
(`method: "mtp"`) needs an `mtp` proposer in the runner; if the grep does not show one, record
`mtp: framework-blocked` and use EAGLE3. `ngram`, `draft_model` and `medusa` have no Neuron
proposer. Spec decode runs only on model runner V1 (MRv2 routes any spec config away).

**Pick the method**, first match wins:
1. Native MTP weights in the checkpoint (nextn / `mtp.*` keys) and an `mtp` proposer in the tree
   → `mtp` (§3). Vendor MTP layers usually accept best.
2. A published EAGLE3 head for this exact target (§4) → `eagle3`. A head trained for a sibling
   with the same hidden size, vocab and tokenizer is acceptable: record "sibling head".
3. No draft → implement the EAGLE3 target side anyway and validate it with the synthetic head
   (§4.3). Record `target-side ready (synthetic head)`, never ✅.

**Rules F1-F8.** Record each with evidence; any failing rule makes that method unsupported (or
blocked at that TP) with the reason.

| # | Rule | Typical failure |
|---|---|---|
| F1 | The port serves on model runner V1 | a port that reads V2-only request-state slots |
| F2 | No per-request recurrent state, or it is rolled back to the last accepted position (§3.2) | Mamba/SSM, DeltaNet/GDN, conv, linear attention: the verify pass advances the state over all `1+k` tokens |
| F3 | DCP is off | the platform raises "DCP does not support speculative decoding" |
| F4 | Prefill vs decode is decided only by `max_query_len > decode_token_threshold`; decode fast paths keyed on `max_query_len == 1` can be turned off | a port that tests `max_query_len == 1` |
| F5 | The draft shards at the target TP (q heads, KV heads, intermediate size, vocab). The Llama EAGLE3 draft does not replicate q heads: TP above the head's q-head count gives 0 heads per rank | a 24- or 64-head head on a TP-128 port |
| F6 | Draft compatibility: draft `hidden_size` = target's (padded) `config.hidden_size`, same vocab and tokenizer (a smaller draft vocab with `d2t` is fine) | a head for another checkpoint |
| F7 | KV: draft layers land in one KV cache group; on SWA layers the sliding frame reaches the `k` new tokens of a verify step | hybrid SWA ports with per-layer specs, ports reading a block table trimmed to the current page |
| F8 | The draft loads with every checkpoint tensor and config flag consumed (`scripts/spec/adapt_eagle3_head.py --check --tree <tree>`) | a head with tensors or flags the draft class ignores, which are dropped silently |

Run `scripts/spec/check_spec_config.py --target <ckpt> --method <m> [--draft <head>] --tp <TP>`
for each planned method and TP. It builds vLLM's `SpeculativeConfig` on CPU, the way serving
does, and shows draft-config rejections and the resolved draft architecture before any code is
written. `"ok": true` means vLLM accepts the config, not that F1-F8 hold.

Record: method(s), draft id or `none`, the TPs where F5 holds, `k` (3 by default), the aux layer
ids (§4.4), and F2/F7 notes. For an F2 failure also record a `rollback_path` estimate (feasible,
files, rough LOC, blockers).

## 2. EAGLE3 target contract

Write this with the model in Step 4. Copy the in-tree reference (`qwen3/model.py`: the backbone's
layer loop and the CausalLM's `forward`):

```python
from vllm.model_executor.models.interfaces import SupportsEagle3
from vllm_neuron.vllm.spec_decode.decorator import async_speculative_decoding

class XModel(nn.Module):
    def forward(self, input_ids, positions, attn_metadata=None, ...):
        aux = []
        for idx, layer in enumerate(self.layers):
            if idx in self.aux_hidden_state_layers:   # set by the runner; [] otherwise
                aux.append(hidden_states)              # the INPUT of layer idx (residual stream)
            hidden_states = layer(hidden_states, ...)
        hidden_states = self.norm(hidden_states)
        if sp and self.world_size > 1:                 # sequence-parallel prefill: gather both
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
            aux = [self.tp_group.all_gather(a, dim=0) for a in aux]
        return hidden_states, aux

@async_speculative_decoding
class XForCausalLM(nn.Module, SupportsEagle3):
    def forward(self, input_ids, positions, ..., attn_metadata=None,
                sampling_positions=None, sampling_params=None,
                spec_decode_metadata=None, **kwargs): ...
    def set_aux_hidden_state_layers(self, layers): ...
    def get_eagle3_aux_hidden_state_layers(self): ...  # default (2, L//2, L-3)
```

1. **Decorator and interface.** `positions`, `attn_metadata` and `spec_decode_metadata` are
   keywords, and `**kwargs` absorbs what the decorator injects on async steps (it also applies
   the on-device position correction). The port's factory must pass `positions` by keyword.
2. **Aux tap** = the residual stream at the layer *input* (`hidden + residual` for
   fused-residual layers), the tensor HF's `output_hidden_states[idx]` returns. It is in the
   model dtype; do not cast to hide an fp32 leak. A wrong tap gives no error, only acceptance ≈ 1.
3. **Return arity.** Run spec with on-device sampling (ODS) on; the templates do.

   | ODS | step | return |
   |---|---|---|
   | on | spec | `(rejection_sampled_tokens, aux_concat, gathered_logits)` |
   | on | non-spec | `(sampled_tokens, aux_concat, gathered_logits)`, or `(sampled_tokens, gathered_logits)` without aux |
   | off | any | `(logits, aux_concat)`, or `logits` without aux |

   This is what the model's own `forward` returns (test it there in S1); on spec steps the
   decorated forward adds a fourth value, `last_accepted_token`. `aux_concat = torch.cat(aux,
   dim=-1)` on device. Rejection: `rejection_sampler(spec_decode_metadata,
   sampled_tokens)` from `vllm_neuron.nn.rejection_sampler`, after the sampler.
4. **Verify pass.** Decode now carries `1+k` tokens per request: causal mask in decode attention,
   logits for all `B*(1+k)` rows, and no decode shortcut that assumes one token per request.
   Kernel guards can differ at `S=1+k`; S3 at each planned `k` is the empirical check.
5. **The non-spec decode graph still compiles**: the runner uses it near `max_model_len`.
6. **Padded hidden size**: `config.hidden_size` is the padded width the draft sees; a
   de-interleaved pad layout exposes `get_eagle3_hidden_pad_groups()`.

MoE/EP targets: the draft MLP uses `draft_mlp_dp_size`; copy the EP reference's handling.

## 3. Native MTP and recurrent state

Only where §1's grep shows an `mtp` proposer.

### 3.1 MTP contract
- **Target:** `enable_mtp_hidden_output()`. The forward returns the `[T, H]` hidden state in the aux
  slot, using the same arity as §2. Return the hidden state the upstream vLLM model returns to its
  MTP drafter (post-final-norm for most families, pre-norm for some); read the installed vLLM
  model file.
- **Drafter:** a port-side module over the checkpoint's own nextn weights, registered under the
  draft architecture vLLM assigns. To find that name, run `check_spec_config.py --method mtp`.
  - It shares the target's embedding and lm_head; load non-strict for exactly those.
  - Its KV specs follow the target's rules (MLA, SWA, key-only) and block size, so it joins the
    target's KV group.
  - It takes its parallel layout from the target.
  - It honours `kv_fill_only`.
  - It copies the family's per-step "recycle" rule from the installed vLLM `*_mtp.py`.
- **Depth:** with `n_predict > 1` nextn layers, vLLM requires `k % n_predict == 0`.

### 3.2 Recurrent-state rollback (F2)
A target with recurrent state (SSM, GDN, conv) speculates only if:
- the verify pass keeps the state at every draft position;
- the state of the last accepted position is committed: `commit_spec_state(rows, num_valid, ...)`,
  inside the verify graph with ODS;
- the port declares `has_recurrent_state = True`.

The verify loop runs the decode step's own arithmetic per position, including any rounding the
decode step applies to the stored state. The gate is a CPU test where verify(S) + commit(n) leaves
the state pages bitwise equal to n sequential decodes for every n. A loop without the rounding, an
off-by-one n, and a missing commit must each fail it. Without this, record F2 unsupported with the
`rollback_path`.

## 4. The draft

### 4.1 Finding a head
Search the HF API (`/api/models?search=<target>+eagle3`, also `eagle`, `speculator`). Prefer
publishers that name the verifier (RedHatAI `*-speculator.eagle3`, lmsys, nvidia). Read the head's
`config.json` and check F5/F6 before downloading only the head. MLP "accelerator" speculators are
not EAGLE3 heads.

### 4.2 Formats
- **Speculators format** (`Eagle3DraftModel`) loads as is.
- **SpecForge format** (`LlamaForCausalLMEagle3`, most community heads) fails on two counts. The
  draft architecture is renamed to an unregistered name, and the head omits `embed_tokens.weight`.
  The templates pass every real head through `loadable_head` from `scripts/spec/adapt_eagle3_head.py`
  (copy it to `test/utils/eagle3_head_adapter.py`). It renames the architecture and adds the target
  embedding; a head that needs neither is returned unchanged.
- **TorchSpec heads** (`fc_norm`, `norm_output` flags) need draft-class support; F8 catches it.

### 4.3 Synthetic head (no published draft)
`scripts/spec/make_synthetic_eagle3_head.py` writes a random-init head matching the target's hidden
size and vocab, with head counts that divide TP. Copy it to `test/utils/synthetic_eagle3_head.py`;
the tests build it per run, and it is never committed as weights. Nearly every draft is rejected,
so it checks the verify graph, return arity, rejected-slot overwrite and the non-spec fallback, but
not accepted positions, the aux tap or speed.

### 4.4 Aux layer ids
Ids from the head's top-level `eagle_aux_hidden_state_layer_ids` are layer inputs, as Neuron taps
them. SpecForge heads keep them under `eagle_config` in SGLang numbering, which counts layer
**outputs**, so the Neuron tap is `id + 1`. If your runner reads `eagle_config` ids as-is, write the
shifted ids into the adapted head's config as top-level ids. A real head whose acceptance is ≈ 1.0
with S1 passing means the aux ids or the tap are wrong.

## 5. Validation ladder (Step 13)

Run device rungs on the route the port's CI uses, at the port's single-node TP when one exists.
Concurrent single-node runs on one trn2 need disjoint `NEURON_VISIBLE_DEVICES` windows (logical
core ids; do not also set `NEURON_RT_VISIBLE_CORES`) and their own server port ranges; stop a run by its process group (a SIGTERM'd pytest can
survive and hold the cores).

| Rung | What | Pass |
|---|---|---|
| S0 | §1 recorded | — |
| S1 | CPU test: aux tensors at the chosen ids vs HF `output_hidden_states[idx]` on a reduced random config, for a prefill and a `1+k` verify step with ≥ 2 requests; aux dtype; return arity per ODS/spec case. MTP: the drafter vs a reference built from HF parts | bf16 noise. Two mutations must fail it: tap moved to the layer output, and a non-causal verify mask |
| S2 | `test_spec_no_recompile.py`: generate to `max_model_len` with `fail_on_recompile`, then with `ignore_eos` | both reach `length`, no recompile |
| S3 | `test_spec_target_logits.py`: target logits through the spec server vs the port's own reference, prompts and tolerances, at `k` = 3 and 5 (MTP: multiples of `n_predict`) | `result.passed`; report sigma next to the non-spec sigma |
| S4 | `test_spec_acceptance.py`: greedy completions of fixed prompt ids, spec vs a non-spec MRv1 control, plus acceptance length (`1 + accepted/drafts` from `/metrics`) | every prompt identical or a near-tie flip; acceptance ≥ 1.5 (trusted head), ≥ 1.2 (community or sibling head), ≥ 2.0 (vendor MTP); not asserted for a synthetic head |
| S5 | optional: output tok/s and TPOT, spec vs non-spec, concurrency 1 and 8, same cores, back to back | report; the gain usually shrinks at high concurrency and can turn negative |

- **Near-ties (S4).** The verify graph's shape differs from the plain decode step, so a bf16
  near-tie can flip one token and everything after it. The test reads the control's logits at each
  first difference and accepts the flip when the spec token's logit is within `NEAR_TIE_ULPS` bf16
  steps of the top logit: 2 for dense targets, 8 for MoE, where an expert flip moves the whole
  hidden state. Any other mismatch is a port bug. Both sides use the same prompt ids, `max_tokens`
  and stop rule.
- **S1 harness.** Build the port on CPU at TP 2 the way its CPU tests do. The tree's model-test
  conftest destroys the process group around tests, so build parallel state per test, and call
  `stamp_spmd_rank_tensors("cpu")` after initializing it. `NeuronConfig()` turns on-device
  sampling on by default, so set it to `None` for the ODS-off case. Give the reduced config at
  most one KV head per rank, and a decode context that is a multiple of 128. For two requests, run
  two prefill steps on separate blocks, then one batched `1+k` verify.
- **HBM headroom** (`VLLM_NEURON_RESERVED_HEADROOM_GIB`): the draft and the extra graphs need more
  than non-spec serving. Too little shows as a device OOM at runtime under concurrency, not only at
  warmup. Changing it changes the KV block count, which forces a recompile.
- **Acceptance length is the only gate on the draft path**: a wrong tap, wrong aux ids or wrong
  padding keep the logits right and drop acceptance to ≈ 1.0.
- **Multi-node engines**: run the rungs through the port's own multi-node launcher. The offline-LLM
  S2 becomes a served no-recompile check.
- **Generated scripts keep the template's fixed flags** (`--no-enable-prefix-caching`, the MRv1 pin).

## 6. Failure triage

| Symptom | Cause | Fix |
|---|---|---|
| `Unsupported speculative decoding method: <m>` | no proposer for `<m>` in this tree | another method, or record framework-blocked |
| `Model does not support auxiliary hidden-state capture` | target lacks `SupportsEagle3` | §2.1 |
| `ValueError` listing draft architectures, or missing `embed_tokens.weight` at draft load | SpecForge head | `loadable_head` (§4.2) |
| unpack error in the runner after the target graph | wrong return arity | §2.3 |
| `got multiple values for argument 'positions'` | positions passed positionally through the decorator | pass by keyword (factory and CPU harness) |
| target logits wrong only after the first decode step | non-causal verify mask, a one-token decode shortcut left on, or an SWA frame not reaching the new tokens | §2.4, F7 |
| garbage logits right after an **accepted** draft, CPU gates pass | verify rows ≥ 1 are wrong (a fully rejected step emits only row 0, which hides it), e.g. the logits gather `index_select(hidden, sampling_positions)` returning wrong rows on device | read the hidden state and logits back from a 3-4 layer real-weight run; if verify samples every token, skip the gather on verify steps |
| tokens drift from non-spec after a correct prefix, recurrent target | state not rolled back | §3.2 |
| acceptance ≈ 1.0 with a real head, logits fine | aux tap or ids wrong, or hidden padding | S1; §4.4 |
| one isolated S3 token fails at one `k`, MoE target, every other token ≈ baseline error | router top-k near-tie flipped by the verify graph's rounding | check the router top-k margins at that position and that a passing `k` crosses the same KV page; then record a near-tie, not a bug |
| `Largest bucket (N) is smaller than encoder_attention_block_size` | multimodal checkpoint served text-only; encoder buckets still apply | pin token buckets ≥ the encoder block in every spec test and script |
| `... has no attribute 'vocab_size'` / `'num_hidden_layers'` on a multimodal config | a helper reads the wrapper config instead of `get_text_config()` | read the text config |
| recompile near `max_model_len` | non-spec decode graph or a bucket not warmed | check the port's bucket overrides |
| `Checkpoint key(s) not found for parameter 'embed_tokens.weight'` at MTP drafter load | the drafter aliases the target embedding but still maps the key | load non-strict for the aliased weights only (§3.1) |
| control logits missing or stale in S3/S4 | the test clears and reads one debug-logits directory, the server writes another | use the reader that matches the server |
| OOM at warmup, or a device OOM under concurrency | draft plus three graphs per bucket | raise `VLLM_NEURON_RESERVED_HEADROOM_GIB` and re-measure at the highest planned concurrency, fewer buckets |

## 7. Tests, scripts and CI

- Tests go next to the port's logit test (a separate `spec/` directory if a CI entry sweeps that
  directory).
- Fill only `{{UPPER_SNAKE}}` tokens; in the Python f-strings a bare `{{` / `}}` is a brace escape.
- Every checkpoint lookup goes through the templates' hook functions.
- If the checkout has CI manifests, add one entry per spec test next to the port's entries, with
  the same backend, suite, team and env. Spec graphs compile on device, so no CPU-compile phase.
