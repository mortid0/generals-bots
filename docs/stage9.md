# Stage 9 — deathtouch curriculum and tactical resolver

Recorded 2026-08-04 America/Los_Angeles. Stage 9 adds a turn-window
continuation source, regime diagnostics, exact checkpoint persistence, and a
JAX/Python one-tick tactical reference. It does not add an actor input or
change the deployed learned-policy ABI. No trained Stage 9 checkpoint or
held-out Stage 9 gameplay report is present, so the gameplay exit gate remains
open. Stages 7 and 8 also remain implementation-complete but gameplay-pending.

## Frozen learned-policy contract

All learned-policy inputs requested for this stage were deliberately frozen in
Stage 2 and are reused without reinterpretation:

- scalar ABI 1 contains the continuous signed phase coordinate
  `clip((turn - 800) / 100, -1, 1)` and the `turn >= 800` active flag;
  the existing scalar MLP supplies this conditioning to every FiLM block;
- channel ABI 1 contains geodesic distance to the current own general and to
  persistent discovered-enemy-general memory, visible enemy `army >= 2`
  threat sources, their eight-hop proximity sampled against the own-general
  distance field, immediate enemy touch sources, and own immediate touch
  sources around the remembered enemy general;
- the actor still consumes 31 ordered `float32` planes, 16 ordered `float32`
  scalars, and the existing move/build legality masks on the 21×21 canvas.

There is no dedicated relative-reach or control plane. Relative reach/control
remains implicit in paired `dist_own_general` and `dist_enemy_general` distance
planes. The other relevant channels are visible threat-source and
source-sampled proximity planes, not another distance/control field.

Consequently Stage 9 learns this regime by changing which genuine
continuations reach PPO, not by expanding the observation. Wire ABI 1, memory
ABI 1, channel ABI 1, scalar ABI 1, action ABI 1, weight ABI 1, actor parameter
shapes, critic inputs, and the PPO objective are unchanged. The new tactical
module is a semantic oracle and resolver boundary; it is not wired into the
learned network and does not authorize simulator state as an actor feature.

## Inclusive turn-window reservoir and stacked mixture

`training.deathtouch_reservoir.DeathtouchCurriculumConfig` is checkpoint-bound
at deathtouch curriculum/reservoir version 1. Its defaults are:

| Setting | Default |
|---|---:|
| Reservoir capacity | 4,096 lanes |
| Target lane fraction | 0.15 of each rollout batch |
| Eligible pre-action turns | 750 through 850, inclusive |
| Reservoir source | genuine full games only |
| Minimum initial seed | 128 lanes, bounded by batch size |
| Seed scan chunk | 50 turns |

The initial source is a discarded deterministic pass policy run from genuine
full-game resets. It advances in bounded scan chunks and shortens the final
chunk so custom configurations land exactly on `window_start`; it never
contributes learner samples, rewards, optimizer steps, or persistent policy
behavior. The required initial size is the smaller of the batch size and
`max(128, ceil(0.15 * batch_size))`. Configuration and reservoir validation
require the live environment to enable deathtouch and require its threshold to
lie inside the configured window. The funnel snapshots exactly that required
number even when the batch contains more eligible lanes.

At the production batch size of 1,024, the target is 154 lanes. Reaching turn
750 advances 768,000 discarded environment steps (`750 * 1,024`) in 15 reused
50-turn chunks before snapshotting. The competition seed-funnel test covers
all 16 ordered dimensions and asserts that physical state, both wire turns,
and episode counters land exactly on turn 750.

Pass-funnel lanes are explicitly checkpointed as a contiguous bootstrap
prefix; they are not treated as learned-policy observations by Algorithm R.
`eligible_seen` counts only genuine learned-policy continuations. Each such
continuation deterministically replaces the last remaining bootstrap-prefix
slot, so all seed lanes are gone after the reservoir has seen the same number
of genuine continuations. Only after the prefix reaches zero does an update
append below capacity or apply ordinary Algorithm R. Partial retirement is
therefore exactly replayable, rather than relying on eventual dilution after
the 4,096-lane capacity is reached.

At each post-rollout host boundary, each qualifying lane retires bootstrap
state while the prefix remains; subsequent lanes use append or deterministic
Algorithm R. Random choices are domain-separated from collector, learner,
Stage 8, and Stage 9 mixture streams and derive from the immutable run seed,
completed update, operation, and candidate ordinal. Capture uses
`collector.snapshot_lanes`; each stored unit is therefore an indivisible full
collector lane rather than a bare `GameState`. It includes physical state,
both wire observations and memories, observation turns, action RNG, D4
selector, episode identity and counters, curriculum assignment/PBRS state,
and the Stage 8 build lifecycle tracker. Exact checkpoint replay preserves the
next Algorithm-R and mixture decisions.

Before collection, Stage 9 counts naturally eligible carry lanes and injects
only
`max(ceil(0.15 * batch_size) - natural_window_lanes, 0)`, bounded by reservoir
size and available non-window targets. Sources and targets are sampled without
replacement, and `collector.inject_snapshot_lanes` replaces the whole context.
Untargeted lanes remain bit-exact. Mixture diagnostics expose
`bootstrap_lanes_remaining`, its current reservoir fraction, and the exact
`bootstrap_injected_lanes` selected for that collection. Replacing a target
whose build tracker has
occupied lifecycle slots is reported as a discarded attribution and retained
in a cumulative `uint64` counter. Early transition-regime metrics can still
contain pass-bootstrap continuations until `bootstrap_lanes_remaining` reaches
zero; these fields make that warm-up population explicit.

With the default `rollout_length=64`, an ongoing lane injected at turn 750
reaches turn 814 at the final boundary and remains eligible for recapture. The
bootstrap prefix can therefore retire around the first update. Resets,
terminations, and natural candidates can change the exact count, so the
bootstrap mixture diagnostics are the source of truth.

Stage 9 retains the complete Stage 8 build-opportunity source in its curriculum
metadata. The driver applies the turn-window mixture first, then asks the
Stage 8 mixer to fill its own natural-eligibility shortfall while treating all
750–850 lanes as protected targets. A build continuation therefore cannot
overwrite a just-selected deathtouch continuation. The default Stage 9 run uses
full games only, fixes the mature Stage 7 PBRS scale at 0.10, and retains the
default Stage 8 build reservoir. Both reservoirs consume the rollout's final
boundary after PPO collection. They are independent dataclasses with exact
type guards in the reservoir APIs, shared driver, and checkpoint boundary, so
swapping the build and deathtouch streams fails before mutation or saving.

As in Stage 8, reservoir discovery is intentionally boundary-thin:
`update_from_state` sees `chunk.final_state`, not every intermediate state in a
rollout. Reinjecting an exact snapshot also retains its saved action-key stream;
the changing policy may choose a different action, but Stage 9 does not fold a
new update number into that collector context because doing so would break
bit-exact continuation.

## Regime diagnostics

`training.deathtouch_metrics` partitions every transition by the canonical
pre-action wire turn:

| Regime | Exact boundary |
|---|---|
| `pre` | `turn < 750` |
| `transition` | `750 <= turn <= 850` |
| `post` | `turn > 850` |

The reducer transfers only compact rollout leaves: both observed turns,
actions, shaped rewards, environment rewards, termination flags, and winners.
It does not transfer `RolloutStep.game_state` or either spatial wire grid. Both
seats must report the same nonnegative pre-action turn, and the three masks are
checked to be a mutually exclusive, exhaustive partition.

Each regime reports transitions/decisions, move/build/pass counts and rates by
seat, shaped and environment reward sums and means, terminal episode count,
and wins/draws/losses by seat. A draw is exactly
`terminated & (winner == -1)`; winner `-1` without termination is an ongoing
game. Empty regimes retain the full schema with finite numeric zeroes. The
turn-window mixture counters are copied into the same JSON-safe record, and
nonfinite or spatial values fail closed.

## Exact format-v3 checkpoints

Stage 9 advances the learner checkpoint container to exact format version 3.
The atomic, `ZIP_STORED`, pickle-free archive contains the ordinary collector
continuation plus both curriculum sources:

```text
collector.snapshot
build_reservoir.snapshot
deathtouch_reservoir.snapshot
```

The exact-key manifest and the manifest itself are SHA-256 protected. The
deathtouch descriptor records version 1, genuine-policy `eligible_seen`,
`injected_lanes`, `discarded_attributions`, `bootstrap_lanes`, canonical member
name, byte count, and SHA-256. All four counters must fit `uint64`. An empty
reservoir has the single canonical representation: no member, zero byte count
and counters, and a null digest.

Saving first emits canonical collector-persistence sidecars. The two
capacity-scale reservoir files are hashed incrementally and streamed into the
outer archive, so saving does not materialize another reservoir-sized `bytes`
copy. The completed temporary archive is fsynced, atomically replaces the
destination under the existing run-lock contract, and its parent directory is
fsynced.

The writer always emits format 3. The loader additionally recognizes the exact
historical format-v2 Stage 6–8 root and component-version schemas. A loaded v2
bundle has no deathtouch reservoir and resaves as canonical v3; Stage 9 in v2
and any v2/v3 schema hybrid fail closed. Loading also rejects unknown or
duplicate members, noncanonical keys, unsupported component versions, missing
Stage 9 reservoirs, a deathtouch reservoir on a prior-stage curriculum, wrong
member names, byte-count/checksum mismatches, nonstored members, invalid
counters, and malformed snapshots. It resumes each snapshot through the
canonical collector persistence layer and validates the pool/environment/rules
binding, configured capacity, inclusive turn eligibility, and full-game
requirement. The tactical manifest version comes from the constant-only
`training.tactical_version` module, so importing checkpoint persistence does
not import the JAX tactical oracle.

## Tactical oracle, knowledge boundary, and minimax ranking

`training.tactical` is the exact JAX/Python semantic reference for a later C++
port. Its public predictor consumes `GameState` so tests can compare rule
semantics directly with the engine. That simulator state is not a deployment
permission. `known_mask` must expose only cells whose current owner and army
are known to the actor, and `enemy_general_known` must remain false until the
enemy general has been discovered. Immediate sources around a visible general
are visible under the competition fog rule, so no stale army estimate is
needed. If there is no known immediate finish for either side, the resolver
preserves a legal actor fallback; an illegal fallback is sanitized to pass.

For each seat, the bounded local set contains pass, legal moves onto the enemy
general, legal chases onto a source that can finish, legal pre-deathtouch
reinforcements of a threatened own general, and the actor fallback. There are
at most 49 rule actions per seat (pass, eight general attacks, 32 source
chases, and eight general reinforcements), plus the fallback. Padded candidate
slots are masked and cannot affect a result. The opponent shares the same
`known_mask`; its target is the actor's own, currently known general, so only
the actor-side enemy-general discovery flag can suppress direct candidates.

Every own candidate is evaluated against every valid opponent response. Its
score is the worst joint outcome, and the resolver maximizes that score using
the exact order:

```text
forced win > game continues > forced draw > forced loss
```

Equal best scores prefer a direct finish, then the actor fallback, then the
first canonical rule action. A direct touch therefore wins a tie but cannot
outrank a third-cell defense whose worst case continues the game instead of
drawing. The resolver engages only when at least one locally known immediate
finish exists and always returns an exact-legal canonical action.

Post-800, a visible direct finish and the actor fallback often both have
worst-case `CONTINUE`, because the opponent can spend its move chasing the
source. The direct-finish tie-break deliberately overrides the fallback in
that equal-score case. Resolver engagement and override rates can therefore be
high; the held-out resolver-versus-policy-only gameplay gate measures whether
this behavior helps.

The independent one-tick predictor rewrites build actions to canonical passes
before deathtouch evaluation, then mirrors exact move ordering and first/second
execution. Its pinned edge semantics include:

- deathtouch activates on turn 800, and a valid touch ignores the defending
  general's army;
- before turn 800, ordinary general capture still depends on exact moved and
  defending armies;
- chasing a source can capture it, leave it with one army, or leave at least
  two armies, with those cases producing different immediate outcomes;
- head-on defense honors exact army ties and the engine's absolute-seat move
  order;
- two valid touches on one tick are a draw;
- mutual general capture is a draw both before and after turn 800;
- build cost and placement cannot affect this terminal-only one-move oracle,
  because builds are rewritten to passes before the deathtouch modifier.

The tactical reference intentionally does not model the environment's
1,200-turn truncation boundary. It predicts the base/deathtouch result of the
current ongoing tick around the turn-800 regime. The C++ deployment port is
owned by Stage 11 and is not claimed here.

## Training, smoke, and held-out evaluation

The Stage 7, 8, and 9 entry points are strict siblings, not a resumable chain:
each requires its own exact curriculum stage, and its curriculum factory runs
only for a new session. For the V1 production run, start one Stage 9 session
that composes both reservoirs with the real Stage 7 opening schedule. First
retain an integrated opening-phase reference from that same session:

```bash
.venv-train/bin/python scripts/stage9_bootstrap_train.py --platform gpu \
  --checkpoint artifacts/checkpoints/stage9_bootstrap_opening.checkpoint \
  --target-environment-steps 20000000 \
  --decay-environment-steps 100000000 \
  --checkpoint-interval 10 --log-interval 10 \
  --log-path artifacts/logs/stage9_bootstrap_opening.jsonl
```

Then continue the same weights and curriculum lineage to the final target:

```bash
.venv-train/bin/python scripts/stage9_bootstrap_train.py --platform gpu \
  --resume-from artifacts/checkpoints/stage9_bootstrap_opening.checkpoint \
  --checkpoint artifacts/checkpoints/stage9_bootstrap_latest.checkpoint \
  --target-environment-steps 100000000 \
  --decay-environment-steps 100000000 \
  --checkpoint-interval 10 --log-interval 10 \
  --log-path artifacts/logs/stage9_bootstrap.jsonl
```

The resulting checkpoint is Stage 9, has a base opening-assignment probability
of 0.90 for the first 20 million environment steps and decays it to zero over
the next 60 million, and carries both default reservoirs. Reservoir injection
can dilute the observed opening-lane fraction; 0.90 is the assignment schedule,
not a guaranteed batch composition. Bootstrap resume accepts only this exact
integrated curriculum lineage, so mature Stage 9 and Stage 7/8 checkpoints fail
closed. The original `stage9_train.py` remains the explicit mature-only entry
point with opening probability fixed at zero and PBRS fixed at 0.10.

Use the retained integrated opening checkpoint—not a standalone Stage 7
checkpoint—as `stage7_evaluate.py --reference-checkpoint`; the evaluator
requires reference and current checkpoints to share exact curriculum metadata
and run provenance. The final integrated checkpoint also contains the build
and deathtouch configurations required by the Stage 8 and Stage 9 evaluators.
The 20-million target stops at the first complete rollout boundary at or above
that value. The explicit 100-million decay horizon is checkpoint-bound in
phase one and repeated on resume as a compatibility assertion.

The deterministic CPU smoke checks the already-frozen turn-799/800/900
feature values, captures and reinjects one genuine full collector lane,
continues that lane exactly after injection, and compares the third-cell
tactical defense with the composed build/deathtouch engine:

```bash
.venv-cpu/bin/python scripts/stage9_smoke.py
```

The smoke is a bounded implementation check, not training or gameplay
evidence.

`scripts/stage9_evaluate.py` requires an exact Stage 9 checkpoint and its
deathtouch reservoir. For every ordered 18–21 competition dimension it scans
consecutive `uint32` candidates from `--seed-start` until it obtains the
requested `--seeds` qualifying continuations or reaches the per-dimension
`--max-seed-attempts` bound. The bound counts genuine continuation-generation
attempts. If the scan encounters the checkpoint's training seed, it records
and skips that seed before board construction without consuming an attempt.
There is no wraparound at `uint32` exhaustion.

Each candidate is advanced by deterministic same-checkpoint policy-only
self-play with identity D4. A genuine trajectory that terminates before the
exact turn-750 pre-action boundary is recorded as rejected and the ascending
scan continues; other failures propagate. For each selected candidate, the
complete physical state, both wire frames, and both memories are fingerprinted
together. That identical context is then reused for all eight D4 orientations
and both resolver-seat assignments; the opponent always uses the same
checkpoint without the tactical resolver. Because survival can differ by
board shape, selected seeds are recorded independently for every ordered
dimension rather than treated as one Cartesian seed set.

Games execute turns 750 through 900 inclusive. The resolver receives the
current visible/active known mask and only receives the enemy-general flag
after persistent memory records discovery. Terminal wins/losses score
+1/-1, a terminal draw identified by `is_done` and winner `-1` scores zero,
and a still-running game scores normalized final land margin.

The default full profile contains exactly 2,048 games after all quotas are
filled: 16 ordered dimensions × eight selected continuations × eight D4
orientations × two resolver seats. D4/seat results for one selected
dimension-and-seed board are averaged into one independent board score before
a two-sided 95% Student-t interval is computed. The report retains the
requested quota, attempt bound, attempted/selected/rejected seeds, rejection
reasons, and exhaustion status in canonical dimension order. Rejected
candidates do not invalidate a filled quota, but exhausting any dimension's
bound or the `uint32` domain leaves the quota incomplete and fails the gate.

The exit gate requires the default eight-continuation full profile over the
exact inclusive turn-750-through-900 horizon, complete per-dimension quotas,
exact selected-case D4/seat coverage and context pairing, at least eight
independent boards, exact-legal resolver actions, and a lower confidence bound
strictly greater than an improvement margin of at least 0.05. A stricter
margin remains eligible; a weaker margin or any shorter or extended horizon
is diagnostic-only. `--quick` is always gate-ineligible.

```bash
.venv-cpu/bin/python scripts/stage9_evaluate.py \
  artifacts/checkpoints/stage9_latest.checkpoint \
  --seed-start 50000000 --seeds 8 \
  --max-seed-attempts 64 \
  --start-turn 750 --end-turn 900 \
  --require-exit-gate
```

Retain the checkpoint SHA-256, complete per-dimension seed-scan audit, and
emitted JSON report with final gameplay evidence.

## Verification and remaining gate

The Stage 9 target covers frozen feature behavior, base deathtouch and move
ordering, mutual capture, full-lane Algorithm R and mixture stacking, compact
regime metrics, format-v3 checkpoint round trips/corruption, seed-funnel
integration, evaluator schemas and coverage, and the tactical resolver. The
exhaustive bounded tactical domain is the complete product of turns
`{799, 800}` and general, touch-source, and third-cell armies `{1, 2, 4}`.
Across those 54 states, all 1,283 valid local joint resolver-candidate pairs
match the composed engine's winner and terminal status. Focused boundary tests
also mirror invalid moves, ordinary captures, neutral move order, builds,
chase/head-on defense, exact ties, mutual capture/touch, and both seats.
A separate opponent-completeness test evaluates every exact-legal actor action
against every exact-legal opponent action for both seat perspectives on the
same domain. Across all 78,960 composed-engine pairs, the worst outcome from
the bounded opponent candidates equals the exhaustive opponent worst outcome
for every pass, move, or build actor fallback.

Deterministic randomized differential fuzz adds 12,288 seeded comparisons:
16 generated competition topologies × eight randomized live-state strata × 96
exact-legal joints. Sampling is split evenly between uniform legal actions and
local tactical candidates. Turn assignment rotates independently by topology,
so every stratum slot covers all eight configured fuzz turns exactly twice
rather than being bound to one phase. The corpus covers every ordered 18–21
dimension,
generals on board edges and adjacent to one another, generals beside mountains
and built castles, and at least two simultaneous finishing sources per side.
Predictor winner, terminal status, and perspective outcome have zero mismatches
against the composed engine.

Integration coverage also advances the default Stage 9 seed funnel on all 16
competition dimensions and checks that physical state, both wire turns, and
episode counters land exactly at turn 750. The evaluator hot path runs a
randomly initialized actor on a real 18×21 competition state under partial
fog, observes a resolver engagement through the real `known_mask`, and verifies
that the emitted action is exact-legal.

| Verification | Result |
|---|---|
| `make test-stage9` | pass; 286 tests in 221.96s (0:03:41) |
| `.venv-cpu/bin/python scripts/stage9_smoke.py` | pass; frozen ABI, exact continuation, legal tactical defense, and engine parity |
| `.venv-cpu/bin/python -m pytest -q tests` | pass; 730 tests in 564.17s (0:09:24) |

No trained Stage 9 checkpoint exists in this worktree, and the full held-out
evaluation command above has not been run. There is therefore no claim yet
that the learned turn-window policy is competent or that the policy plus
resolver substantially outperforms the same-checkpoint policy-only ablation.
The gameplay exit gate remains pending, and Stage 9 remains in progress
despite its passing implementation checks.
