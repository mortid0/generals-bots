# LG-45 production BC trainer: H100 readiness audit

Date: 2026-08-15. Branch: Marathon. This document records what was built to
close the pre-H100 trainer blockers, the evidence behind each closure, and
what remains open. The bootstrap trainer (`training/lg45/bc.py`,
`scripts/lg45_train_bc.py`) stays frozen as the depth-3 control; everything
below is the new production path.

## Blockers closed

### 1. Throughput architecture (was: 162.7 samples/s materialization, ~274 samples/s end-to-end, single device)

The synchronous whole-epoch materialization path is replaced by
`training/lg45/bc_stream.py`:

* **Canonical sample store** — perspective-baked inputs, expert labels, and
  auxiliary targets are materialized once per record in the identity
  orientation and reused by every epoch of every run over the same split.
  D4 selectors come from the epoch plan and are applied on-device inside the
  jitted step (`transform_production_batch`), so no stored byte is
  plan-specific. Storage ≈ 127 KB/sample (124 KB inputs + ~2.5 KB aux
  sidecar).
* **Incremental coverage** — the store grows to cover exactly the records
  each epoch plan touches (`build_canonical_store(record_indices=...)`),
  so pilots never front-load a whole-split materialization (the full train
  split would be ≈ 82 GB; a 1M-sample epoch touches only its share).
* **Multi-process build** — record groups are independent; CPU-pinned
  worker processes replay whole games with 256-slot scan groups (falling
  back to the sealed 32-slot materializer API when `max_slots` is absent)
  and write group files atomically. Interrupted builds resume by structural
  revalidation.
* **Asynchronous assembly** — an ordered background thread pool gathers
  plan rows from a digest-verified LRU of group payloads several batches
  ahead of the device; batch content is a pure function of (store, plan,
  cursor), so scheduling never influences bytes.
* **Pipelined dispatch** — the driver fetches step k-1 diagnostics while
  step k runs, which both overlaps host/device work and bounds the dispatch
  queue to one step in flight.

### 2. Multi-GPU (was: single-device script vs a 4× H100 allocation)

`train_step` is written entirely in global-batch reductions (masked means
with global denominators), so the driver jits it once over a 1-D device
mesh: state replicated, batch sharded on its leading axis, gradients
averaged by XLA in exactly one all-reduce per optimizer step (plan §4).
`--require-device-count N` binds the topology into the run contract;
`--batch-size` is global and must divide by the device count. A single
device is the same program on a trivial mesh.

### 3. EMA (plan §3: required in the full-tree state and for every promotion)

`ProductionBCState.ema_params` tracks the deployed actor tree from step 0
(`ema' = ema·d + params'·(1−d)`, contract-bound `ema_decay`), is serialized
in every exact-resume checkpoint, is transformed alongside the online tree
at depth transitions, and is exported standalone by `--milestone-every`
(EMA-actor milestone checkpoints).

### 4. LR schedule (was: constant float, contract-bound)

`learning_rate_for_step`: linear warmup → cosine decay → floor, a pure
float32 function of the update step with all four parameters
(`base_learning_rate`, `warmup_steps`, `schedule_steps`,
`final_learning_rate_fraction`) in the config contract. Exact resume
recomputes it from the step counter; nothing is stored.

### 5. Auxiliary heads (was: LG45Outputs is policy+value only)

`training/lg45/network_exits.py` adds a **training-only** auxiliary tree
(832,477 params; deployed count stays exactly 45,933,583 and the native
traversal is untouched) with every plan-§3 head:
hidden-owner, hidden-army-bin, and enemy-general belief;
opponent-next-action (type + cell); next-public-observation (owner view +
army delta); own-general-capture-horizon; hostile-arrival-time and
effective-margin; returnable-friendly-mass; same-stack-continuation; and
attack-versus-defense-arrival. Labels are computed in numpy from the
omniscient compact at materialization time
(`training/lg45/bc_aux_labels.py`, exact bin semantics documented there),
stored canonically, D4-transformed on device, and masked (fog mask, board
canvas, validity flags). Heads exist from step 0 — the param/Adam trees
never change shape — while per-head coefficients may be zero, annealed, or
retired freely. Zeroed coefficients leave actor gradients bitwise
untouched (tested).

### 6. Multi-exit deep supervision

`actor_forward_exits` runs one trunk pass and applies the **shared**
deployed heads/norms/decoder at each requested exit of (3, 7, 9, 11); a
single exit reproduces `actor_forward` bitwise (tested). Exit sets and
weights are contract fields; supervising 7/9/11 adds zero parameter
leaves, keeping Stage 0's "same tree at exits 7/9/11" contract literal.

### 7. Depth transitions (was: uncalled library function; trainer rejected new active_depth)

`--transition-parent-dir` makes the transition a first-class driver mode:
load + validate the parent run, zero newly exposed LayerScales in the
online AND EMA trees (`transition_state`), prove exact prefix preservation
on probe inputs in bf16 and fp32 for both trees (`verify_depth_transition`,
fails closed), embed a lineage block (parent contract/checkpoint digests,
step, examples, previous depth) in the new contract, and start the new
stage with the sampler clock reset and all cross-stage clock identities
lineage-aware (they hold under batch-size changes; tested). Optimizer
moments, the auxiliary tree, the step counter, and the RNG key carry over.

### 8. Exact resume (was: never tested) and the uint32 wrap

* The sampler clock (`epoch`, `cursor`, `examples_seen`) is host-side
  arbitrary-precision Python integers serialized as checkpoint literals —
  there is no wrapping dtype anywhere in the identity checks
  (`examples_seen > 2^32` validates; tested).
* Module-level proof: N straight steps vs k + save + load + (N−k) steps is
  bitwise equal over the full state tree (params, aux, EMA, both Adam
  trees, RNG, clock) on a reduced-width spec
  (`test_interrupted_resume_is_bitwise_equal_to_uninterrupted`).
* Driver-level proof at the full 45,933,583-parameter spec on the real
  authenticated development split: 1-step run + 2-step resume vs 3-step
  straight run → **860 leaves compared, 0 mismatches** (2026-08-15, CPU).
  The post-transition contract also resumes (depth-7 continuation resumed
  to step 5).

### 9. Illegal-label policy (bc.py:217 class of failure)

Production NLL terms average only legally labeled rows (type, move, build,
build-decision all masked by the `legal` flag), so an illegal label
contributes exactly zero instead of −inf. The old driver's hard crash on
any illegal label is replaced by a contract-bound tolerance:
`--max-illegal-fraction` (default 1e-6 of cumulative examples) with the
cumulative count persisted in checkpoint metadata and reported in every
health record. One reconstruction edge case now degrades to an observable
exclusion instead of killing a multi-day job.

## Contract and provenance notes

* Production run contracts reuse the sealed v1 contract format string with
  production content (config format
  `generals-bots.lg45-bc-production-config`, optional `lineage` block), so
  the sealed `checkpoint.py` needs no modification, ever. The frozen
  depth-3 parent seal (`artifacts/lg45_bc_depth3_bootstrap_65k_20260813`)
  was broken transiently by in-place edits on 2026-08-15; this session's
  two (network.py, checkpoint.py) were restored byte-exact from the index
  and the additions relocated to `network_exits.py`. `bc.py`/`replay.py`
  remain in-place-edited by the BC-review session pending the
  restore-vs-reseal decision.
* The driver pins its own SOURCE_FILES list (including
  `network_exits.py`, `bc_aux_labels.py`, `bc_production.py`,
  `bc_stream.py`).
* `bc_stream` works against both the sealed 32-slot materializer API and
  the extended `max_slots=256` variant.

## Evidence index

* `tests/test_lg45_bc_production.py` — 11 tests: config/digest strictness,
  LR schedule shape, legality masking, single-exit bitwise equivalence,
  zero-coefficient gradient isolation, EMA closed form, beyond-uint32
  clocks, lineage identities, transition proof + tamper detection, bitwise
  resume.
* `tests/test_lg45_bc_aux_labels.py` — 8 tests: engine-exact visibility
  replica, canvas padding, fog/mountain masks, opponent action targets,
  BFS threat geometry, capture horizon, stack continuation + terminal-row
  guard, contract rejections.
* `tests/test_lg45_bc_stream.py` — 8 tests: store contract, group content
  vs direct sealed materialization, interrupted-build resume, multi-worker
  equality, plan indexing/assembly, ordered async streaming, incremental
  coverage, missing-record rejection.
* Driver runs (CPU, real dev split): fresh smoke, exact-resume proof,
  depth-3→7 transition with verified prefix preservation, post-transition
  resume. Health logs under the session scratch runs.

## Measured throughput (RTX 3090, 2026-08-15, dev split, exclusive GPU window)

Baseline being replaced: 162.7 samples/s single-threaded materialization,
~274 samples/s end-to-end at batch 2.

* **Store build (one-time)**: 142,685 samples / 352 records in 135.7 s with
  12 CPU workers = **1,052 samples/s** (6.5× the old materializer, and the
  cost never recurs: the second run opened the same coverage in 0.012 s).
  Store size ≈ 124.7 KB/sample on disk.
* **Depth-3 steady state** (batch 256, warm store): **2,971 samples/s
  median** (p90 3,372) without determinism flags; **2,592 samples/s median**
  (p90 2,911) with the now-default deterministic XLA flags (~13% cost).
  Median data-wait fraction ≈ 3% — the GPU, not the pipeline, is the
  bottleneck, which is the property that transfers to H100s. End-to-end
  gain vs baseline: **~9.5×** on the same hardware, with the H100 gap now
  bounded by device compute rather than the input pipeline.
* **Depth-11, exits (7,9,11)** (batch 128): thin sample (80-step run;
  logged medians contaminated by the larger 3-exit compile); late-run rate
  ≈ **1.2k samples/s** as a floor. Depth 3 is the binding starvation case
  (shallower trunks demand more samples/s), and it is clean.
* **GPU exact resume**: initially **failed** — 501/865 leaves diverged,
  root cause XLA per-process autotuning selecting different kernels in the
  resumed process. Fixed: the driver now always sets
  `--xla_gpu_deterministic_ops=true` plus a per-run persisted autotune
  cache dir on GPU (both recorded in the contract's runtime identity;
  `--xla_gpu_autotune_level=0` also restores bit equality but costs ~33×
  on the conv trunk and is not used). With the shipped flags: **865
  leaves, 0 mismatches**, clock equal. This finding is why exact resume
  must be proven on the training platform, not only on CPU.

## Full-suite regression sweep (CPU venv)

1,004 passed / 21 skipped across the repository, plus my 27 new tests.
Remaining failures are not trainer regressions: 13 errors in the corpus
rollout lane are environment-gated (`corpus_v2_runtime.preflight` requires
the `jax-cuda13-pjrt` distribution, absent from `.venv-cpu` by design),
and the provenance-comparison failures (step192 handoff, plan source
identity) trace leaf-by-leaf to the `bc.py`/`replay.py` sealed-source
drift owned by the BC-review session and pending the restore-vs-reseal
decision. Every file this work added is new; every sealed file it touched
was restored byte-exact.

## Open items (not trainer-side)

* H100-node numbers and the 4/8-device strong-scaling gates run at Stage-2
  start via the BC-review session's `scripts/lg45_bc_scaling_audit.py`
  (this box has one GPU; only the 1-device row is measurable here).
* Corpus-side blockers (admission deadlock, pilot stall) are outside the
  trainer and unchanged by this work.
* The `bc.py`/`replay.py` seal decision (restore-to-finish-v4 vs reseal-v5)
  is with Alex; this trainer is unaffected either way (its store builder
  degrades gracefully to the sealed 32-slot materializer API).
