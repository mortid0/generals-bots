# Stage 6 — PPO learner and checkpointing

This document records the first complete collect-and-learn path at
`LEARNER_STATE_VERSION = 1`, `OPTIMIZER_STATE_VERSION = 1`,
`PPO_OBJECTIVE_VERSION = 1`, and `MIXED_PRECISION_POLICY_VERSION = 1`.
The outer learner checkpoint uses `FORMAT_VERSION = 1`, and immutable run
provenance uses `RUN_PROVENANCE_VERSION = 1`. The post-hardening implementation
and acceptance evidence are recorded below. All Stage 6 exit gates pass.

## Learner contract

`training.learner.make_ppo_update` consumes the canonical Stage 5
`RolloutChunk` directly and returns one `jax.jit`-compiled multi-epoch update.
For player perspective `i`, its float32 GAE is exactly:

```text
delta[t,i] = reward[t,i] + gamma * bootstrap_value[t,i] - value[t,i]
A[t,i]     = delta[t,i]
             + gamma * lambda * (not reset[t]) * A[t+1,i]
return[t,i] = A[t,i] + value[t,i]
```

The collector has already selected `bootstrap_value`: it is zero for a true
termination, the old episode's successor value for a time-limit truncation,
and the next-state value for ordinary continuation. Both termination and
truncation set `reset`, so both stop the recursive term; the truncation
bootstrap remains in the current delta. This prevents return leakage across
auto-reset episodes without discarding the valid old-episode truncation value.
Advantages are normalized once, in float32, over the complete `T x B x 2`
training batch before shuffling or minibatch slicing. In this contract,
"training batch" means the entire freshly collected rollout across time,
environment lanes, and both seat perspectives—not a minibatch, one epoch, one
lane, or one seat. The same normalized values are reused through every epoch.

The default discount is `gamma = 0.999`, chosen for the competition's long
horizon: `0.999^400` is approximately `0.670`, whereas `0.99^400` is only
approximately `0.018`. `gae_lambda = 0.95` remains a separate variance-control
parameter.

The learner does not materialize seat-expanded actor and critic inputs for a
whole 1,024x64 chunk. Each epoch receives its own deterministic permutation;
the update gathers only the current flat `(time, game, seat)` minibatch and
lazily reconstructs:

- actor inputs from the stored wire frame, that seat's memory, seat index,
  `grid_dims`, and the episode's D4 transform;
- centralized critic inputs from the stored physical state, both observed
  memories, the evaluated seat, and the same D4 transform.

The policy is rescored against `RolloutStep.actions`, the exact canonical
D4-policy-frame action sampled by the behavior policy. It never substitutes
`env_actions`, which is the inverse-D4 physical action sent to the engine.
Acceptance coverage uses a non-identity symmetry and proves the reconstructed
behavior ratio is one within `1e-6` before an update.

## PPO objective, optimizer, and diagnostics

The policy term is standard clipped PPO over the exact hierarchical joint
log-probability:

```text
ratio    = exp(new_logp - behavior_logp)
L_policy = -mean(min(ratio * A,
                     clip(ratio, 1-epsilon, 1+epsilon) * A))
```

The asymmetric critic trains its full-game head against `A + V`. Value loss is
float32 half-MSE; when value clipping is enabled it takes the larger squared
error from the raw and clipped predictions. The reserved opening head is not
updated in Stage 6. Type, move-site, and build-site entropy have independent
coefficients. The legal-build exploration term is the planned penalty, with no
behavior-distribution blending:

```text
L_floor = coefficient * mean(
    eligible * max(0, log(p_min) - log(P(build)))^2
)
```

Ineligible samples are replaced before subtraction, so a masked `-inf` cannot
produce `0 * inf`. The defaults use `p_min = 0.02`; the unchanged actor
initializer retains its 2.5% eligible build-type prior.

`LearnerState` owns float32 actor and critic master parameters, separate Adam
first and second moments, learner RNG, an outer-update counter, and an exact
logical environment-step counter stored as two uint32 limbs. One successful
chunk increments the outer counter once, environment steps by `T x B` (not by
the two seat samples), and the optimizer counter once per epoch/minibatch.
Epoch permutations are derived from the checkpointed learner RNG.

The in-tree Adam implementation clips actor and critic gradient trees
independently, with separate default maxima of `1.0`, before applying
bias-corrected moments. This prevents one network's scale from consuming the
other's clipping budget.

Learning rate uses gradient-step linear warmup followed by cosine decay to a
fixed end fraction. By default, the cosine horizon is derived from an intended
environment-step budget rather than a hard-coded optimizer count:

```text
decay_optimizer_steps = ceil(
    environment_budget * epochs * minibatches / (batch_size * rollout_length)
)
```

Thus the 100,000,000-step production budget at 1,024x64, four epochs, and 64
minibatches resolves to 390,625 optimizer steps. An explicit
`decay_gradient_steps` remains available as an override. Warmup steps `0..N-1`
rise linearly, and step `N`—the first post-warmup step—starts exactly at the
cosine peak rather than silently skipping its first decay point. The schedule
and optimizer counter are checkpoint-bound and expressed in gradient steps.

The explicit mixed-precision policy is float32 master parameters, outputs,
losses, reductions, optimizer state, and diagnostics, with either BF16 or
float32 convolution/linear compute. Collector inference and PPO rescoring use
the same policy, avoiding a behavior/learner dtype mismatch. The public actor
and critic parameter schemas and forward architecture are unchanged.

Every update reports float32 means for total, policy, value, and build-floor
loss; the three conditional entropies; approximate KL and the maximum
minibatch approximate KL; clip fraction; eligible and selected-build
frequencies; actor-logit and critic-value RMS; learning rate; and
pre-normalization advantage mean and standard deviation. It also reports
`P(build) | eligible`, aggregated as the probability sum divided by the exact
eligible count rather than an unweighted mean of minibatch means. With no
eligible states it is finite zero.

Actor and critic pre-clip gradient norms, clipped norms, and maximum
minibatch pre-clip norms are separate diagnostics, so short spikes are not
hidden by an update mean. `tree_statistics` additionally exposes per-leaf RMS
and maximum-absolute values for early-training parameter or gradient-proxy
checks.

## Checkpoint and exact continuation contract

`training.checkpoint.save_checkpoint` stores one complete update-boundary
continuation: actor and critic masters, all Adam moments and counters, learner
RNG, update and environment-step counters, the exact reset pool, environment
and rules metadata, complete `PPOConfig`, immutable initial-seed run
provenance, curriculum state, opponent archive metadata, and the portable
collector snapshot.

One checkpoint is an uncompressed ZIP container with no pickle. It has an
exact-schema JSON manifest and SHA-256 digest, plus fixed-name numeric members
whose logical/storage dtype, shape, byte count, and SHA-256 digest are checked
before use. Both saving and loading reject non-finite actor parameters, critic
parameters, and Adam first or second moments. They also reject negative Adam
second moments and negative optimizer/update counters, including corruption
whose bytes and manifest checksum were recomputed. Typed and legacy JAX PRNG
keys are preserved. Saving constructs a fresh pool/rules-bound collector
snapshot, serializes it through
`collector_persistence.save_snapshot`, embeds those exact bytes, fsyncs a
temporary sibling, atomically replaces the destination, and fsyncs the parent
directory. An injected final-replace failure leaves the prior checkpoint
unchanged and removes temporary artifacts.

Loading rejects duplicate or unknown members, malformed or non-finite JSON,
wrong schemas, unsupported formats, incompatible versions, impossible array
sizes, dtype/shape/byte-count mismatches, and checksum corruption. It
reconstructs the pool and environment, loads the embedded collector bytes
through `collector_persistence.load_snapshot`, and then calls the collector's
fail-closed `resume`. A rechecksummed but changed pool and changed rules are
therefore still rejected by the snapshot's pool SHA-256 and environment
signature.

Checkpoint serialization and loading reproduce every stored leaf exactly. The
strengthened default smoke checkpoints after its first outer update, reloads
the complete session exactly, and continues from a 7,037,849-byte (6.711816
MiB) checkpoint. Forced-CPU fresh-process and branch-resume tests are bit-exact
for the next chunk, diagnostics, counters, learner, and collector.

An independently compiled accelerator continuation has one narrower contract:
reduction-order drift is allowed only for learner floating leaves at
`rtol=1e-5, atol=1e-10`. Learner integer leaves and counters, collected chunks,
diagnostics, and collector state remain exact. This tolerance applies only to
comparing the subsequent separately compiled update; it does not relax the
checkpoint serialization/load round trip itself.

## Bounded real-training smoke

The default `scripts/stage6_smoke.py` mode now drives the real collector and
learner through `scripts.stage6_train`. Its competition pool and active lanes
contain all 16 ordered `(H,W)` pairs in 18..21 exactly once. It executes three
outer updates, two optimizer minibatches per update, and four rollout steps for
16 lanes: three outer updates, six optimizer steps, and 192 logical
environment transitions in total.

Each newly collected on-policy batch is evaluated immediately before and after
its own update. The deterministic acceptance trace is:

| Update | Fixed PPO objective decrease | Value half-MSE decrease | Mean `delta_logp * advantage` |
|---:|---:|---:|---:|
| 1 | `4.484e-5` | `2.274e-6` | `4.323e-5` |
| 2 | `4.736e-5` | `2.784e-6` | `4.469e-5` |
| 3 | `5.149e-5` | `1.817e-6` | `4.934e-5` |

The first rollout is also retained as a fixed reference for the original exit
criterion. Its exact PPO objective is `-0.0010397331789135933` at
initialization and `-0.0011178955901414156` after all three updates, a decrease
of `7.81624112278223e-5`. Because that batch participates in update one, this
checks that the bounded run improves and retains an initialization-relative
optimization result; it is not a held-out-generalization claim.

Every objective and critic-error delta improves, every policy-alignment value
is positive, and every diagnostic is finite. After update one, the run
checkpoints and reloads the session, requires an exact complete-session
fingerprint, and runs a parallel replay whose chunks, diagnostics, learner
state, and collector state remain exact through all three updates. This is the
Stage 6 deterministic optimization exit gate. It demonstrates repeated
improvement on each fresh on-policy batch, not improved gameplay or win rate.

### Secondary gradient-direction check

`scripts/stage6_smoke.py --mode gradient-direction` retains the original
one-step 4x4, two-seat, non-identity-D4 check. It is useful for isolating loss
algebra: the positive-advantage selected action moves up, the
negative-advantage action moves down, critic half-MSE falls, diagnostics and
gradient proxies stay finite, and a repeated update is tree-exact. It is
deliberately secondary and is not the multi-update Stage 6 exit gate.

## Bounded collect-update-checkpoint driver

`scripts/stage6_train.py` is the reusable Stage 6 orchestration entry point. It
uses the production defaults—1,024 environments and pool members, 64 rollout
steps, four epochs, 64 minibatches, and BF16 compute—and performs only the
canonical sequence:

```text
collect -> PPO update -> log -> checkpoint at an exact update boundary
```

A new 100-million-transition run can be started with:

```bash
.venv-train/bin/python scripts/stage6_train.py --platform gpu \
  --checkpoint artifacts/checkpoints/stage6_latest.checkpoint \
  --target-environment-steps 100000000 \
  --checkpoint-interval 10 \
  --log-path artifacts/logs/stage6.jsonl
```

After an interruption, resume the same absolute target with:

```bash
.venv-train/bin/python scripts/stage6_train.py --platform gpu \
  --resume \
  --checkpoint artifacts/checkpoints/stage6_latest.checkpoint \
  --target-environment-steps 100000000 \
  --checkpoint-interval 10 \
  --log-path artifacts/logs/stage6.jsonl
```

At least one absolute `--target-updates` or
`--target-environment-steps` bound is mandatory; when both are supplied, the
first reached stops the run. Environment targets can overshoot only to the next
whole `B x T` update boundary. A new run refuses to overwrite an existing
checkpoint without `--overwrite-checkpoint`. Resume rejects a new seed and
treats explicitly repeated shape, dtype, optimizer, discount, clip, and
schedule options as compatibility assertions against checkpoint-bound config,
not mutable overrides. `--resume-from` can read one checkpoint and write an
explicitly authorized branch to another.

The CLI rejects symbolic-link output paths. Source checkpoint, output
checkpoint, and log roles use canonical adjacent-sidecar locks acquired in
canonical path order. Canonical path aliases deduplicate to one persistent
sidecar; every existing data file also holds an exclusive nonblocking inode
lease, so differently named hardlinks conflict rather than bypass exclusion.
Output and log sidecar/inode locks remain held for the process lifetime. A
distinct resume-source lock covers load, streamed SHA-256 attribution, target
validation, and the initial output commit, then is released so its trainer and
other branches can continue. Lock ownership—not sidecar existence or pathname
alone—is the exclusion signal.

Before any log write, the driver protects the device/inode identities of the
resume source and pre-replace output, atomically commits the exact
initial/resumed boundary, and then protects the committed output's new inode as
well. The log is opened without following symlinks and its descriptor identity
must differ from every protected pre- and post-replace identity, closing
hard-link and atomic-replacement alias races.
Every checkpoint generation is fully written and fsynced, then its temporary
inode is locked before `os.replace` publishes it. The output guard holds both
old and new inode leases across the atomic replacement, adopts the new, and
releases the old. If replacement commits and then surfaces an asynchronous
exception, the guard confirms the published identity and adopts its lease
before propagating the interruption.


If an update-event log write fails after a later update completes, that exact
boundary is checkpointed before the error propagates. If `KeyboardInterrupt`
arrives during the final save, the interrupt handler retries the same completed
session as an `interrupted` checkpoint before the interruption leaves the
training loop.

The three counters have distinct meanings:

| Counter | Increment |
|---|---|
| `update_step` | one per completed collect-and-PPO outer update |
| `optimizer_step` | `epochs x minibatches` per outer update |
| `environment_steps` | `B x T` logical transitions; seats are not double-counted |

The uint32-limb environment counter is exact through uint64 range. JSON Lines
events are standards-compliant, finite-only, flushed to stdout, and optionally
appended and fsynced to `--log-path`. `session`, `run_start`, `update`,
`checkpoint`, and `run_stop` records expose backend/mode, new-run seed or
resume source and its SHA-256, immutable lineage seed, resolved schedule
horizon, all three counters, collector and learner timings, rollout
completions/terminations/truncations, per-seat reward sums, completed lengths,
complete PPO diagnostics, checkpoint reason/size, and stop reason. Periodic,
final, and interrupt checkpoints are written only after a complete update;
final state is saved even when its step is not a periodic multiple.

## RTX 3090 collect-and-update performance

The final post-hardening measurements ran 2026-08-04 UTC with seed 20260803,
JAX/JAXlib 0.11.0, BF16 compute, and the GPU backend on an NVIDIA GeForce RTX
3090. Pool/model setup, compilation, and first execution are excluded from
steady timing. Allocator peak is a process high-water mark that includes setup,
compilation, first execution, and steady samples.

| Configuration | Samples | Collector env steps/s | Learner s/update | Learner rollout-equiv env steps/s | Full-loop env steps/s | Peak |
|---|---:|---:|---:|---:|---:|---:|
| 64 envs x 8 steps, 1 epoch, 8 minibatches | 3 | 16,685.744 median | 0.088093699 median | 5,811.993 | 4,333.091 | 293,913,344 B (0.274 GiB) |
| 1,024 envs x 64 steps, 4 epochs, 64 minibatches | 1 | 29,024.209 | 30.022057328 | 2,182.928 | 2,030.233 | 6,552,249,344 B (6.102 GiB) |

The representative 64x8 run has 1,024 two-seat PPO samples and 128 samples per
minibatch. The frozen production 1,024x64 shape has 65,536 environment
transitions, 131,072 two-seat PPO samples, 2,048 samples per minibatch, and 256
gradient steps per update. All diagnostics are finite. The production row is
one steady sample, not a multi-sample estimate.

Exact benchmark commands:

```bash
.venv-train/bin/python scripts/stage6_benchmark.py --platform gpu \
  --batch-size 64 --rollout-length 8 \
  --num-epochs 1 --num-minibatches 8 --samples 3 \
  --compute-dtype bfloat16 --seed 20260803

.venv-train/bin/python scripts/stage6_benchmark.py --platform gpu \
  --batch-size 1024 --rollout-length 64 \
  --num-epochs 4 --num-minibatches 64 --samples 1 \
  --compute-dtype bfloat16 --seed 20260803
```

No actor width, depth, parameter shape, or forward operation changed, and the
critic architecture likewise remains unchanged. Consequently the Stage 6
architecture-scaling guardrail was not triggered; these measurements
characterize the training path rather than justify an architecture bump.

## Verification and scope

Run the focused acceptance gate, deterministic smoke, benchmark harness, and
whitespace check with:

```bash
make test-stage6
make stage6-smoke
make bench-stage6
git diff --check
```

Final verification on the frozen tree:

| Gate | Final result |
|---|---|
| `make test-stage6` | pass; 148 tests in 126.28s |
| CUDA `.venv-train` learner/driver suite | pass; 81 tests in 68.89s |
| `make test-focused` | pass; 400 tests in 296.56s |
| `make test` | pass; 488 tests in 326.66s |
| default multi-update `make stage6-smoke` | pass; 3/6/192 counters, exact replay, 7,037,849-byte checkpoint |
| both RTX 3090 benchmark shapes | pass; final rates/peaks above, all diagnostics finite |

Coverage includes exact GAE boundaries and full-batch normalization, clipped
objectives, legal-only floor safety, BF16/f32 policy, independent actor/critic
clipping, budget-derived schedule endpoints, weighted eligible-build
probability, maximum KL/gradient spikes, strict config and driver parsing,
multi-update real-pool improvement, semantic learner-state rejection on save
and load, every compatibility-version class, corruption/schema rejection,
atomic overwrite, canonical sidecar-plus-inode locking, prelocked replacement,
inode-alias defense, final-save interrupt retry, pool/rules mismatch, bit-exact
CPU continuation, and the bounded accelerator learner-leaf tolerance above.

Stage 6 adds only learner, checkpoint, and bounded training-driver contracts.
Existing versions remain `WIRE_ABI_VERSION = 1`, `MEMORY_ABI_VERSION = 1`,
actor channel/scalar ABI 1,
`ACTION_ABI_VERSION = 1`, actor `WEIGHT_ABI_VERSION = 1` with initialization
version 2, critic input/model/initialization version 1, collector state/snapshot
version 2, and collector persistence format 1. Checkpoint loading fails closed
on behavioral/state ABI versions. Actor and critic initialization versions are
positive provenance fields: future values may load only when the exact
parameter schema and every behavioral compatibility contract still match.

The strengthened smoke proves an initialization-relative fixed-reference
decrease and repeated fixed-batch optimization on three fresh on-policy chunks,
not better gameplay, convergence, or win rate. The production
benchmark is one steady sample and cannot replace a long-run training study.
Opening shaping, build-opportunity sampling, deathtouch tactics, opponent
curricula, and held-out gameplay evaluation remain owned by later stages.
All post-hardening gates above pass. Stage 6 is complete and the Stage 7
handoff is unblocked.
