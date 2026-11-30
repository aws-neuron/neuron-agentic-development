# Adding a kernel plugin

The engine is kernel-agnostic. A plugin tells it four things:
- how to turn a dumped call into a runnable call on device;
- which configuration knobs exist and what to try;
- how to apply a candidate the way the framework does;
- how to check the output.

## Prerequisite: the kernel needs a resolver with a call dump

The framework must pass configuration to the kernel through a host-side resolver. Without one,
the tuned file has nothing to plug into. For `matmul_mxfp8`, nkilib's `matmul_mxfp8_tuning`
maps `(call arguments, overlay JSON)` to explicit kernel arguments.

The resolver must also be able to dump each call: operand shapes and dtypes, every keyword
argument, and the keys it resolved. Use an env var (e.g. `<KERNEL>_TUNED_CONFIGS_DUMP=<path>`),
write from rank 0 only, and append one JSON line per call. This is what makes the tuning
faithful: the plugin replays the exact call, including arguments the key doesn't encode.

## Plugin module: `scripts/plugins/<kernel>.py`

See `scripts/README.md` ("Plugin API") for signatures. In short:

| function | purpose |
|---|---|
| `KERNELS` | dump `kernel` values the plugin handles |
| `FIELDS` | knob → description and legal values |
| `site_phases(site)` | the keys a site resolves (fused kernels resolve several) |
| `baseline_entry(key)` | the kernel's built-in entry, for seeding and reporting |
| `candidates(site, stage, ranked, args)` | configs for `stock`, `neighbors` and `ratios` (return `None` to let the engine run `baseline`, `fused` and `finals`) |
| `prepare(site, cache_dir)` / `build(site, cache_dir)` | synthesise operands and the CPU reference once per site; load them for a job |
| `call(ctx, entries)` | run the framework's call with `entries` as the resolver overlay; assert every set key resolved to a hit |
| `check(ctx, output)` | correctness metrics + `passed` |

## Rules that make tuning results transfer

1. **Derive keys with the kernel's own code** (descriptor builder or resolver), never by
   parsing key strings. Check that the re-derived keys match the dump.
2. **Generate candidates from the kernel's own legality rules.** Then add the families the
   kernel's generator misses (for tiled kernels: exact-divisor tiles, balanced block counts).
3. **Ban known-bad regions up front.** Configs that compile but give wrong output are worse
   than compile failures.
4. **Handle fused kernels as one site with several phase keys.** The engine's `fused` stage
   then tunes pairs.
5. **Keep the CPU reference independent of the config,** and validate it against the default
   config on the baseline run.

## Tests

- Put CPU-only tests in `scripts/tests/test_<kernel>_plugin.py`: key derivation from a recorded
  dump, candidate legality, and operand synthesis shapes.
- Commit at least one real dump under `scripts/tests/data/`.
