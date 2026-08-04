# Stage 5 — batched rollout collector

This document records the reusable competition self-play collector at
`COLLECTOR_STATE_VERSION = 2` and `SNAPSHOT_VERSION = 2`. The portable
on-disk snapshot container has its own `FORMAT_VERSION = 1`. All Stage 5 exit
gates and the pre-Stage-6 follow-up gates pass as recorded on 2026-08-03.

## Collector contract

`training.collector.make_rollout_chunk` returns one `jax.jit`-compiled
function whose hot loop uses `jax.vmap` over games and `jax.lax.scan` over a
static rollout length. The function takes actor parameters, critic parameters,
a `CollectorState`, and an immutable pre-generated reset pool. It returns a
time-major `RolloutChunk` and an exactly resumable final carry.

`CollectorState` holds these device-resident values:

| Field | Leading shape | Meaning |
|---|---:|---|
| `game_state` | `B` | physical pre-action `GameState` |
| `observations` | `B,2` | perspective-relative `WireFrame`s |
| `observed_memories` | `B,2` | both post-observation memories plus source turns |
| `rng_keys` | `B` | one independently advanced key per game |
| `symmetries` | `B` | D4 selector fixed within the current episode |
| `episode_ids` | `B` | per-lane reset counter |
| `episode_steps` | `B` | pre-action step within the current episode |

Each `RolloutStep` stores canonical physical state, wire frames, and memories
rather than duplicating derived 31-plane actor and critic inputs. It also
stores the exact canonical action returned by `policy.sample`, a separate
inverse-D4 action sent to the engine, the exact joint behavior log-probability,
two-seat rewards, both critic heads, both bootstrap heads, D4 metadata,
episode metadata, and separate terminated/truncated/reset flags. A leading
time axis is added by `lax.scan`.

The physical `GameState` is retained because Stage 6 must reconstruct the
centralized critic input. Actor inputs remain reconstructible exclusively from
the stored wire frame, actor memory, seat, `grid_dims`, and symmetry. No
privileged state enters the actor path.

## Boundary and bootstrap semantics

`GeneralsEnv.step` observes the post-reset `final_state`, while
`TimeStep.last_state` is the post-action state from the old episode. The
collector uses the following exact split:

| Transition | Next carry memory | Bootstrap value | Continue GAE recursion |
|---|---|---:|---|
| ongoing | update old memory with next frame | next-state critic | yes |
| true termination | initialize from reset frame | exactly zero | no |
| terminal draw, `winner == -1` | initialize from reset frame | exactly zero | no |
| time-limit truncation | initialize from reset frame | critic on `last_state` plus updated old memory | no |

Termination is determined only from `terminated`, never from `winner`, because
a terminal mutual-capture/deathtouch draw and an ordinary truncation both use
winner `-1`. At truncation, the collector separately observes both seats from
`last_state`, updates the old memories once, binds their turns atomically, and
evaluates the critic before discarding the old episode.

Ordinary transitions do not pay for a second critic evaluation. The scan
stores current `V(s_t)`, evaluates the final carry once, and shifts those
values for ongoing bootstraps. A device-side conditional compacts between one
and 32 truncated lanes into a static 32-lane critic batch. Zero truncations
skip that critic evaluation, and more than the default
`TRUNCATION_BOOTSTRAP_CAPACITY = 32` use a correctness-preserving full-batch
fallback. The final `bootstrap_values` field already selects zero, the sparse
old-episode truncation value, or the shifted next value for each lane and
head. Both the sparse path and overflow path match the independent reference
collector exactly.

Reset lanes select memory initialized from the reset frame, while ongoing
lanes receive exactly one ordinary update. The old `_fresh_reset_memories`
per-lane conditional has been removed: one vectorized fresh candidate is
initialized and `reset_or_update` selects it only for reset lanes. Ongoing
turn tags are sanitized only for eager frame-zero validation; their unused
fresh candidates are discarded. The `(B,2)` reset mask must match every batch
and player axis of memory leaves shaped `(B,2,H,W)`.

## D4, actions, RNG, and snapshots

One D4 selector is sampled per environment at initialization and remains fixed
within that episode. An auto-reset samples the next episode's selector; chunk
and snapshot boundaries do not change it. Actor and critic numeric inputs use
the same selector.

Dynamic square-board transforms use precomputed output-to-input D4 index maps
and gathers instead of `vmap(lax.switch)`. Dynamic action transforms likewise
gather the transformed coordinate and direction directly. On a representative
batched four-plane leaf, recursive jaxpr counts changed from 12 `rev`, four
`transpose`, and nine `select_n` operations to zero of each and two `gather`
operations. This removes evaluation of all eight spatial branches for every
lane while remaining bit-identical to every static Stage 2 transform and its
inverse.

`RolloutStep.actions` is the untouched int32 engine-form action returned by
`policy.sample` in the transformed policy frame. `RolloutStep.env_actions` is
its canonical inverse transform on the physical 21x21 canvas and is the only
copy passed to `GeneralsEnv.step`. The collector never decodes a sampled
action into semantic coordinates and re-encodes it, so `encode_action`'s legal
pass sentinel cannot hide an invalid intermediate coordinate.

Per-game keys are split four ways on every turn: next carry key, reset-symmetry
candidate key, and two seat action keys. The candidate is consumed whether or
not the lane resets, keeping the RNG schedule independent of reset behavior.
Fixed seeds reproduce complete states, observations, memories, actions,
log-probabilities, rewards, values, and per-episode D4 assignments on the same
backend.

Actor parameter routing is an explicit static collector contract. The default
`actor_params_mode="shared"` applies one actor tree to both seats.
`actor_params_mode="per_seat"` expects a leading two-seat axis and applies the
corresponding actor to each seat. Stage 10 should form homogeneous lane groups
by opponent weights and seat assignment, then invoke the per-seat collector
for each group; it does not require a full parameter tree for every lane.

`CollectorSnapshot` stores the entire carry, including engine `pool_idx`, RNG,
D4, and episode counters. Resume validates snapshot, collector-state, wire,
and memory versions, exact reset-pool size and SHA-256 content identity, and
the complete environment/rules signature before returning the saved carry
without re-observing its frame or aging memory. Pool hashing intentionally
synchronizes at the host persistence boundary and never runs in the jitted
scan.

`training.collector_persistence.save_snapshot(path, saved)` and
`load_snapshot(path)` make that continuation portable across processes without
pickle. The format is a ZIP container with a checksummed, versioned JSON
manifest and a named, checksummed raw binary member for every state leaf,
including exact dtype, shape, static metadata, and typed or legacy PRNG-key
representation. A save writes and fsyncs a temporary sibling, atomically
replaces the destination, then fsyncs its directory. Loading rejects corrupt
members, malformed schemas, and unknown formats before reconstructing arrays;
`resume` remains the separate fail-closed pool/rules validation step. A
subprocess writer/reader test proves actual cross-process loading and resume.

The host-boundary APIs `select_collector_lanes`, `snapshot_lanes`,
`replace_collector_lanes`, and `inject_snapshot_lanes` preserve or replace the
complete physical state, observations, both memories, RNG, D4, and episode
context for selected lanes between chunks. Indices must be concrete, unique,
and in range; replacement trees must preserve trailing shapes and dtypes; and
snapshot injection re-runs pool/rules validation. These are the continuation
reservoir primitives required by Stages 8 and 9.

Snapshot/chunk composition tests prove that two resumed chunks exactly equal
one uninterrupted chunk. A hard-state test drives a real scout capture and
fog aging, builds a castle, snapshots at turn 799, crosses into active
deathtouch at turn 800, and resumes to the same deathtouch win. The physical
state and both memories are stored directly, never flattened or reconstructed.

Competition pools are created before the hot loop. `create_competition_pool`
requires a size divisible by 16 and uses the competition preset's equal batches
of every ordered `(H,W)` pair in 18..21, padded physically to 21x21 while
retaining `grid_dims`. Initial collector lanes come from pool members rather
than the extra max-size state returned by `env.reset`, and their reset cursors
are staggered instead of all pointing at pool entry zero.

## Correctness evidence

The Stage 5 suite uses tiny scripted policy/value functions for exact boundary
logic and public initialized models for end-to-end ABI coverage. It checks:

- exact full-tree equality between the jitted scan and a non-jitted Python
  oracle with independently sequenced RNG, environment, bootstrap, and reset
  operations;
- exact fixed-seed reproduction and exact uninterrupted versus snapshot-resume
  composition;
- time-major shapes and state/frame/memory temporal alignment;
- `PolicyDist.log_prob` on the exact stored canonical action under a nontrivial
  D4 transform, plus the inverse-D4 engine action;
- fixed D4 within each episode and exact reset-key resampling at auto-reset;
- a mixed batch with one true termination, one truncation, and one ongoing
  transition;
- zero terminal bootstrap, old-episode truncation bootstrap, and shifted
  ongoing bootstrap for both critic heads;
- exact parity for one sparse truncation and for truncation counts above the
  static capacity that take the full-batch fallback;
- fresh reset memory with no stale castle/memory marker, while the ongoing lane
  ages exactly once;
- a real build/fog-age/turn-800/deathtouch continuation across snapshot resume;
- portable snapshot round trips, atomic overwrite behavior, typed and legacy
  PRNG keys, cross-process load/resume, and fail-closed corruption/format
  handling;
- exact full-context lane selection, snapshot, replacement, and injection plus
  invalid-index, shape, dtype, pool, and rules rejection;
- `shared` and `per_seat` actor routing plus invalid-mode rejection;
- rejection of incompatible snapshot/collector/wire/memory versions, corrupted
  pool size, changed same-size pool contents, and changed environment rules;
- negative coverage for `_pool_size`, every collector-state shape/type/dtype
  category and D4 range, mutable environment-signature values, and a
  collector/environment pool-size mismatch;
- recursive jaxpr inspection proving there is no host callback in the scan and
  that the dynamic D4 path contains gathers rather than eight switch branches.

A forced-CPU acceptance gate creates a real competition pool of size 32,
checks that all 16 ordered 18..21 dimension pairs occur exactly twice under
the competition preset, and executes the collector on it. A separate forced-
CPU smoke test runs the public actor and critic together for two environments
and two scan steps, checks finite outputs and legal actions, and independently
reconstructs and re-scores a stored behavior action. The real model path is
therefore a test gate rather than only a manual GPU pre-sweep check.

## RTX 3090 performance

All measurements used seed 20260803, JAX/JAXlib 0.11.0, the GPU backend, and
the NVIDIA GeForce RTX 3090 exposed with 17.670 GiB allocator capacity. Map
generation, compilation, and first execution are excluded from steady rates.
Each timed full-collector call materializes state/wire/memory sequence history.
The allocator peak is a process high-water mark; configurations were ordered
by logical history size.

### Original synchronized baseline

The following table is retained as the original Stage 5 baseline. Timed calls
chained their final carries, but every lane began at turn zero and the
initialized actor drove the lanes to the 1,200-turn limit together. At the
selected 1,024-lane shape, it therefore measured the old full-batch truncation
critic only about once per 1,200 steps and is a synchronized upper-bound
diagnostic, not representative training throughput.

The original sweep used one synchronized steady sample per cell:

```bash
.venv-train/bin/python scripts/stage5_benchmark.py --platform gpu \
  --batch-sizes 512 1024 2048 4096 8192 \
  --rollout-lengths 32 64 128 \
  --samples 1 --min-sample-seconds 0.1 --seed 20260803
```

Pool/map setup took 22.382 seconds. Every stored competition transition was
exactly 29,783 logical bytes.

| Batch | Length | Compile s | First s | Env steps/s | Logical GiB | Peak GiB | Result |
|---:|---:|---:|---:|---:|---:|---:|---|
| 512 | 32 | 7.623 | 1.217 | 13,551 | 0.454 | 1.009 | pass |
| 512 | 64 | 4.049 | 2.408 | 13,626 | 0.909 | 1.359 | pass |
| 512 | 128 | 4.039 | 4.802 | 13,612 | 1.818 | 2.552 | pass |
| 1,024 | 32 | 7.843 | 2.428 | 13,536 | 0.909 | 1.986 | pass |
| 1,024 | 64 | 4.102 | 4.832 | 13,553 | 1.818 | 2.684 | pass |
| 1,024 | 128 | 4.141 | 9.649 | 13,572 | 3.636 | 5.058 | pass |
| 2,048 | 32 | 7.848 | 4.890 | 13,404 | 1.818 | 3.917 | pass |
| 2,048 | 64 | 4.187 | 9.738 | 13,468 | 3.636 | 5.314 | pass |
| 2,048 | 128 | 4.181 | 19.423 | 13,486 | 7.271 | 10.086 | pass |
| 4,096 | 32 | 7.805 | 9.992 | 13,125 | 3.636 | 7.787 | pass |
| 4,096 | 64 | 4.184 | 19.862 | 13,190 | 7.271 | 10.582 | pass |
| 4,096 | 128 | — | — | — | 14.543 | — | OOM |
| 8,192 | 32 | 10.204 | 21.148 | 12,394 | 7.271 | 15.495 | pass |
| 8,192 | 64 | — | — | — | 14.543 | — | OOM |
| 8,192 | 128 | — | — | — | 29.086 | — | OOM |

The original throughput was effectively flat through the practical range; the
8,192-game batch was slower and consumed 87.7% of allocator capacity even at
length 32. The three OOM cells are reported rather than omitted.

### Current synchronized and desynchronized sweeps

The current collector was rerun over the same complete shape grid after the
sparse truncation critic, gather-based D4 transform, per-episode D4 lifecycle,
and four-way RNG split landed. The synchronized sweep chains final carries as
before. Its pool setup took 22.515 seconds.

The desynchronized sweep uses `--desynchronized`, changes only the benchmark
truncation horizon from 1,200 to 400, and deterministically exposes 20% of
lanes to truncation. Exposed episode ages are uniform in `[0,400)`; other
lanes are sampled below `400 - T`, so they cannot truncate during that scan.
Every timed invocation starts from the same injected carry, making every
sample retain the intended pressure instead of evolving back toward a
synchronized workload. Pool setup took 22.346 seconds.

```bash
.venv-train/bin/python scripts/stage5_benchmark.py --platform gpu \
  --desynchronized --desync-truncation-fraction 0.20 \
  --desync-horizon 400 \
  --batch-sizes 512 1024 2048 4096 8192 \
  --rollout-lengths 32 64 128 \
  --samples 1 --min-sample-seconds 0.1 --seed 20260803
```

The pressure columns are computed from the materialized `(T,B)` truncation
flags: the fraction of scan steps containing any truncation, mean truncations
per scan step, and fraction exceeding sparse capacity 32. All successful
desynchronized cells had zero full-batch fallback steps.

| Batch | Length | Current sync steps/s | Sync peak GiB | Desync steps/s | Any-trunc step | Mean trunc./step | Full fallback | Desync peak GiB | Result |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 512 | 32 | 13,280.482 | 1.004 | 13,279.952 | 25.0000% | 0.281250 | 0% | 1.007 | pass |
| 512 | 64 | 13,424.903 | 1.405 | 13,372.799 | 20.3125% | 0.203125 | 0% | 1.405 | pass |
| 512 | 128 | 13,469.573 | 2.546 | 13,389.117 | 17.9688% | 0.218750 | 0% | 2.547 | pass |
| 1,024 | 32 | 13,345.317 | 1.975 | 13,280.910 | 53.1250% | 0.593750 | 0% | 1.941 | pass |
| 1,024 | 64 | 13,456.154 | 2.776 | 13,341.316 | 50.0000% | 0.640625 | 0% | 2.736 | pass |
| 1,024 | 128 | 13,427.198 | 5.046 | 13,356.298 | 40.6250% | 0.539062 | 0% | 5.018 | pass |
| 2,048 | 32 | 13,316.148 | 3.894 | 13,268.324 | 46.8750% | 0.937500 | 0% | 3.842 | pass |
| 2,048 | 64 | 13,345.628 | 5.499 | 13,312.463 | 59.3750% | 1.109375 | 0% | 5.434 | pass |
| 2,048 | 128 | 13,359.953 | 10.064 | 13,342.211 | 59.3750% | 0.937500 | 0% | 9.993 | pass |
| 4,096 | 32 | 13,043.933 | 7.735 | 12,949.200 | 71.8750% | 1.531250 | 0% | 7.619 | pass |
| 4,096 | 64 | 13,112.483 | 10.947 | 12,997.079 | 89.0625% | 2.015625 | 0% | 10.815 | pass |
| 4,096 | 128 | — | — | — | — | — | — | — | OOM |
| 8,192 | 32 | 12,254.609 | 15.390 | 12,251.490 | 96.8750% | 3.875000 | 0% | 15.165 | pass |
| 8,192 | 64 | — | — | — | — | — | — | — | OOM |
| 8,192 | 128 | — | — | — | — | — | — | — | OOM |

The three OOM cells have the same 14.543, 14.543, and 29.086-GiB logical
history sizes as the original sweep. At the selected 1,024x64 shape, half of
all scan steps now contain at least one truncation and average 0.640625
truncated lanes, yet the sweep sample reaches 13,341.316 steps/s and never
invokes the full-batch fallback. That is 0.85% below the matching current
synchronized single sample, rather than the projected roughly 14% loss from
evaluating the critic for all 1,024 lanes.

An exact-source three-sample desynchronized confirmation measured a median
13,376.641 steps/s from 4.894098, 4.899287, and 4.904275-second samples. It
again measured 50% any-truncation steps, 0.640625 mean truncations per step,
zero fallback steps, and a 2.699-GiB peak. This is only 0.57% below the
13,453.832 synchronized three-sample median. The old unqualified 13,582
steps/s claim is retired; it is retained only as historical context.

The current 1,024x64 collector was rerun with three samples and component
ablations:

```bash
.venv-train/bin/python scripts/stage5_benchmark.py --platform gpu \
  --batch-sizes 1024 --rollout-lengths 64 \
  --samples 3 --min-sample-seconds 0.5 --components \
  --component-batch-size 1024 --component-rollout-length 64 \
  --seed 20260803
```

| Scan | Env-step equivalents/s |
|---|---:|
| raw environment | 4,920,170 |
| environment/wire/memory + three 42-round distance fields | 435,215 |
| environment/wire/memory + all actor features | 385,831 |
| actor policy path: features + network + sample/log-prob + environment | 22,241 |
| critic path: features + network + environment | 34,415 |
| isolated two-seat actor network forward | 24,158 |
| isolated two-seat critic network forward | 35,446 |
| full stored collector | 13,453.832 |

The full-collector samples took 4.867308, 4.871177, and 4.880896 seconds;
compile took 8.828 seconds, first execution took 4.871 seconds, and peak
allocation was 2.757 GiB. The broad fused-path marginal estimates are 57.0043%
for the actor-policy path over actor features and 38.8191% for the critic path
over the raw environment. They are not additive profiler intervals. The
isolated public-model forwards, using prebuilt two-seat inputs, estimate actor
and critic network inference at 55.6915% and 37.9554% of full-collector time.
Input construction is excluded while materialized model outputs are included.
`DISTANCE_HORIZON = 42` remains frozen; its three-field scan is reported
independently and was not shortened. The former 13,582 synchronized median
came from the pre-follow-up collector and is not used as the selected rate.

The original collector also ran 19 carried chunks at 1,024x64 and crossed the
competition horizon:

```bash
.venv-train/bin/python scripts/stage5_benchmark.py --platform gpu \
  --batch-sizes 1024 --rollout-lengths 64 \
  --samples 19 --min-sample-seconds 0.1 --seed 20260803
```

It sustained 13,512 environment steps/s, completed 1,024 games at 40,016.4
games/hour, and measured average completed length 1,200.0. Every game reached
the configured time limit under the untrained initialized actor on the same
step. This remains boundary-correctness and synchronized-fallback evidence,
not realistic steady-rate evidence. Peak allocator use was 2.771 GiB.

## Selected configuration and Stage 6 handoff

V1 selects 1,024 environments x 64 steps, or 65,536 transitions per chunk.
It is within 0.36% of the best successful desynchronized cell while retaining
twice the simultaneous map and episode diversity of 512x128. Its 1.818-GiB
logical history and 2.699–2.776-GiB current measured peak leave substantial
RTX 3090 headroom for gradients, optimizer state, shuffled minibatches, and
checkpoint work in Stage 6. The accepted evidence is 13,453.832 synchronized
steps/s over three samples and 13,376.641 steps/s under deliberately
desynchronized truncation pressure.

Stage 6 must reconstruct actor/critic inputs from canonical stored state,
frames, memories, and D4 metadata. It must score `actions`, not
`env_actions`, against the D4-transformed actor input. GAE must stop recursion
at both reset types, use exact zero on termination, and retain the supplied
old-episode value on truncation. Checkpoints must call `save_snapshot` and
`load_snapshot` for the collector continuation and must store or
deterministically reconstruct its exact reset pool before fail-closed
`resume`; the snapshot binds the pool but intentionally does not duplicate it.

## Verification

```text
make test-stage5  -> 156 passed in 143.33s
make test-focused -> 252 passed in 174.73s
make test         -> 340 passed in 211.02s
git diff --check  -> clean
```

No wire, memory, actor channel/scalar, action, actor weight, critic input, or
critic model ABI changed in Stage 5. Collector state version 2 records the
per-episode D4/four-way-RNG continuation contract; snapshot version 2 retains
the fail-closed reset-pool content and environment/rules binding. Portable
snapshot format version 1 serializes that complete snapshot without pickle.
