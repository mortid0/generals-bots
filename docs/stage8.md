# Stage 8 — build-opportunity curriculum

Recorded 2026-08-04 America/Los_Angeles. The implementation and acceptance
checks pass, including the production-shape performance run. No trained Stage
8 checkpoint or held-out gameplay report is present, so its gameplay exit gate
remains open. Stage 7's gameplay gates are also still open; neither stage is
claimed complete from implementation evidence alone.

## Opportunity reservoir and mixture

`training.build_reservoir.BuildOpportunityConfig` is checkpoint-bound at
`BUILD_CURRICULUM_VERSION = 1`. Its production defaults are:

| Setting | Default |
|---|---:|
| Reservoir capacity | 4,096 lanes |
| Eligible-lane target | 0.15 of each rollout batch |
| Reservoir source | full games only |
| Minimum initial seed | 128 lanes, bounded by batch size |
| Seed-funnel horizon | 160 turns |

The initial funnel is a discarded deterministic policy. It repeatedly feeds
one general-adjacent owned tile and passes as soon as a legal build exists.
It never contributes learner samples, optimizer steps, rewards, or persistent
policy behavior. The resulting state is captured only at a collector boundary.

A regression now runs that production helper with its unmodified 160-turn
budget on a real 16-lane `mode="competition"` pool containing every ordered
18–21 dimension once. Every lane reaches a legal full-game opportunity. The
review measurement reached all lanes at step 91, a 1.75× budget-to-observed
margin; the test gates the budget rather than freezing that incidental turn.

Qualifying lanes are detected from the exact wire frame and retained actor
memory for both seats. `update_from_state` feeds them through deterministic
Algorithm R and captures accepted lanes with `collector.snapshot_lanes`.
Random choices are domain-separated from collector and learner RNG and derive
from the immutable run seed, completed update number, operation, and stream
index. Replaying an exact checkpoint therefore makes the same replacements.

Before each rollout, the driver measures natural full-game eligibility on the
untouched carry. It injects only
`max(ceil(0.15 * batch_size) - natural_eligible_lanes, 0)` lanes, bounded by
reservoir availability. Sources and ineligible targets are sampled without
replacement and inserted with `collector.inject_snapshot_lanes`. Thus the
mixture begins near 15% and automatically falls to zero as natural eligibility
reaches the target. Every injected unit is a complete collector context:
physical state, both observations, both memories and observed turns, action
RNG, D4 selector, episode identity and counters, opening/full assignment,
PBRS scale, and the build lifecycle tracker. Untargeted lanes remain bit-exact.

Replacing a target also replaces its lifecycle tracker. If that tracker has
occupied build slots, those records cannot later be finalized. The mixer now
counts this explicitly as `discarded_attributions`, reports the update-local
and cumulative totals, and checkpoints the cumulative uint64 counter. It makes
the loss visible without weakening exact whole-context injection.

The reservoir is embedded in the atomic learner checkpoint as a canonical
`collector_persistence.save_snapshot` payload. Its Algorithm-R seen count and
cumulative injection/discard counts are manifest fields. Loading checks the
payload checksum, collector/pool/rules binding, capacity, current ABI versions,
and that every retained lane is still a legal full-game build opportunity.
Saving hashes the large sidecar incrementally and streams it into the outer
ZIP, avoiding a second capacity-sized Python `bytes` allocation.

## Build attribution and learning diagnostics

The collector records exact pre-move build availability, legal-site count,
selection, successful execution, engine price, post-payment army, distance to
the builder's general, and adjacent frontier count. The engine's public
`legal_build_mask` is authoritative for resolution and lifecycle attribution.
Reservoir eligibility and the collector's eligible/site counts use
`features.actor_inputs(...).build_mask`, the exact mask seen by the policy.
Stage 2 parity tests pin those predicates equal, and the compact host reducer
raises if an executed build was not feature-eligible. Thus pricing and
resolution have one engine source while policy-visibility diagnostics retain
an explicit checked boundary.

Each lane retains eight lifecycle slots per player across rollout chunks.
For each executed build it records ownership loss/capture time, production
earned while the builder still owns the castle, survival duration, and final
win/draw/loss outcome. Attribution is emitted exactly once at the episode
boundary; slot exhaustion is an explicit logged overflow, never silent reuse.

The compact host reducer reports:

- eligible-state frequency and legal-site counts;
- eligible-only build-type probability;
- selected and executed build rates;
- cost and post-build-army distributions;
- capture, survival, production, and outcome;
- lifecycle results conditioned independently on timing, cost, remainder,
  distance to the general, and frontier count;
- natural, requested, injected, and post-mixture lane counts.

The learner continues the Stage 6 legal-only 2% build-probability floor. It is
exactly inactive when building is unavailable. Type entropy and eligible-only
build-site entropy are aggregated and logged independently, including site
entropy normalized by the number of legal sites. Stage 8 adds no build reward;
PPO continues to learn from game outcomes and the existing potential-based
shaping contract.

Compatibility versions changed to:

| Contract | Version |
|---|---:|
| Build curriculum / reservoir / tracker / metrics | 1 / 1 / 1 / 1 |
| Collector state / snapshot | 4 / 4 |
| Collector persistence | 3 |
| PPO objective | 3 |
| Learner checkpoint | 2 |

The actor ABI, feature/scalar ABI, action ABI, actor weights, critic inputs,
and critic parameter schema are unchanged. Older checkpoints lack durable
build lifecycle state and the embedded reservoir descriptor, so they are
intentionally rejected rather than guessed into Stage 8. Start a new Stage 8
run or use a separately reviewed explicit migration.

## Operational measurements and V1 limits

`make bench-stage8` measures the real non-log production update path: mixture,
both capacity-scale reservoir validations, final-boundary Algorithm R update,
compiled collection, scalar tripwire, and PPO update. Its discarded setup
fills the reservoir to 4,096 by repeating whole valid seed contexts; fill,
compilation, and warmup are excluded from steady timing. The recorded RTX 3090
run used 1,024 lanes × 64 turns, four epochs, 64 minibatches, bfloat16, and one
steady sample:

| Measurement | Result |
|---|---:|
| Collector + reservoir | 3.807 s; 17,213.6 environment steps/s |
| PPO learner | 30.037 s/update |
| Full update | 33.848 s; 1,936.168 environment steps/s |
| JAX allocator high-water mark | 8,954,340,352 bytes; 8.339 GiB |
| Process peak RSS | 5,148,766,208 bytes |
| Reservoir snapshot | 124,030,976 bytes; 30,281 bytes/lane |

All diagnostics were finite. Against the frozen Stage 7 production row, full
loop throughput is 5.01% lower and the allocator high-water mark is 2.233 GiB
higher. As in earlier stage reports, that allocator peak includes setup,
compilation, first executions, and steady work; it is a conservative process
high-water mark, not an isolated steady-only allocation. Array accounting also
puts the extra build leaves for one 1,024×64 chunk at roughly 47 MB. Their work
includes two build-cost grids per lane/scan step, the legal mask, four frontier
shifts, and tracker state/update.

The snapshot is stored with `ZIP_STORED`. Its 118.285 MiB raw payload alone is
17.62× the documented 7,037,849-byte Stage 6 checkpoint, so a default Stage 8
checkpoint is intentionally about 18× larger. The manifest records the exact
byte count and checksum. Incremental hashing and `ZipFile.write` remove the
previous additional full-payload copy during save, but do not conceal the real
on-disk or resident reservoir cost.

The held-out evaluator was separately measured at 3.7 ms/turn on CPU. The full
2,048-game gate has at most 2,457,600 turns and is therefore about 2.5 hours
single-process when games reach the 1,200-turn boundary; decisive games finish
earlier.

Two deliberate V1 sampling limitations remain:

- `update_from_state` consumes only `chunk.final_state`. At the default
  `rollout_length=64`, exactly one of every 64 visited states per lane can
  become a reservoir candidate. The rollout still trains and diagnoses every
  state, but reservoir state coverage is boundary-thin.
- A reinjected lane retains its saved `rng_keys`. Reinjecting the same snapshot
  therefore replays the same action-key stream while the evolving policy can
  choose different actions. Folding in the update number would diversify the
  stream but would violate the bit-exact whole-context continuation contract;
  Stage 8 deliberately keeps exact continuation.

## Training and held-out evaluation

Stage 8 defaults to full games: opening-only episode probability is zero and
the Stage 7 PBRS scale is fixed at its terminal value of 0.10. A bounded run
can be started with:

```bash
.venv-train/bin/python scripts/stage8_train.py --platform gpu \
  --checkpoint artifacts/checkpoints/stage8_latest.checkpoint \
  --target-environment-steps 100000000 \
  --checkpoint-interval 10 --log-interval 10 \
  --log-path artifacts/logs/stage8.jsonl
```

This is a standalone Stage 8 run, not a weight-transfer step between Stage 7
and Stage 9. The combined V1 production path is
`scripts/stage9_bootstrap_train.py`, documented in `docs/stage9.md`.

`scripts/stage8_evaluate.py` plays the checkpoint actor directly against a
same-checkpoint no-build ablation. The ablation empties only the build mask at
the policy boundary and renormalizes move/pass probabilities; it is asserted
to select and execute zero builds. Evaluation covers every ordered 18–21 board
dimension, both normal-policy seats, all eight D4 selectors, and eight held-out
boards by default. The training seed is rejected.

Confidence intervals cluster all seat/D4 replays of one generated board into
one independent board score and use a two-sided 95% Student-t interval. Scores
are +1/-1 for a terminal win/loss and otherwise the normalized final land
margin at the 1,200-turn boundary. The report includes decisive and truncated
game counts/fractions, normal-policy wins/losses, and turns played, so the
mixed-score tolerance is auditable for each run. The gate requires complete
coverage and at least eight independent boards in every
dimension×D4×seat bucket, mean eligible build probability of at least 0.005,
both selected and executed eligible-state rates strictly between 0 and 0.95,
an exactly enforced no-build mask, and a lower confidence bound no worse than
-0.05. A positive lower bound is separately reported as superiority. Quick
evaluation or a horizon below 1,200 is explicitly gate-ineligible.

```bash
.venv-cpu/bin/python scripts/stage8_evaluate.py \
  artifacts/checkpoints/stage8_latest.checkpoint \
  --seed-start 40000000 --seeds 8 --horizon 1200 \
  --require-exit-gate
```

Retain the exact seed range, checkpoint SHA-256, and emitted JSON report with
the final evidence.

## Verification and remaining gate

The Stage 8 suite covers real-trajectory reachability, exact whole-context
capture/injection, the real 16-board competition seed funnel, deterministic
Algorithm R, mixture decay under natural eligibility, explicit attribution
discard accounting, streamed snapshot/checkpoint persistence and corruption,
no memory re-observation drift, authoritative pre-move pricing, cross-chunk
lifecycle attribution, unavailable-build floor behavior, the production
benchmark surface, evaluator score composition, and independent entropies.
`scripts/stage8_smoke.py` additionally reaches four genuine opportunities,
injects one lane to a 25% target, executes legal builds, and round-trips the
reservoir exactly.

| Verification | Result |
|---|---|
| `.venv-cpu/bin/python -m pytest -q tests` | pass; 592 tests in 485.97s |
| `.venv-cpu/bin/python scripts/stage8_smoke.py` | pass; 4-lane reservoir, 1 injection, 2 executed builds, exact persistence |
| `git diff --cached --check` | pass |

No trained Stage 8 checkpoint exists in this worktree. Consequently there is
not yet evidence that eligible-state build probability is noncollapsed, that
the learned actor builds selectively, or that its paired full-game confidence
interval matches or beats the no-build ablation. Those are gameplay
measurements, not implementation tests; none is claimed here.

Because Stage 7's trained gameplay gates are also open, Stage 8 implementation
evidence does not silently promote either stage to gameplay-complete.
