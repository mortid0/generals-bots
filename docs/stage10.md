# Stage 10 — opponent population, hard-state mining, and promotion

Updated 2026-08-05 America/Los_Angeles. Stage 10 now has an executable,
versioned population-training and promotion system. It is contract-complete
and outcome-unproven: its implementation and CPU contract gates pass, but its
gameplay exit gate remains open. This worktree has no trained Stage 7–10
checkpoints, no real 8–16-entry opponent archive, and no held-out promotion
report. Synthetic smoke evidence is not policy-competence evidence and cannot
promote a candidate.

## Checkpoint-bound adaptive population contract

`training.opponent_population` owns opponent archive version 1, mixture version
1, PFSP allocation, and the fixed homogeneous collector plan. The initial
mixture is exactly:

| Population category | Requested fraction | Lanes at batch 1,024 |
|---|---:|---:|
| Latest self | 0.65 | 666 |
| Historical networks | 0.25 | 256 |
| Scripted adapters | 0.10 | 102 |

Finite lane budgets use Hamilton largest-remainder allocation, with stable
input-order tie breaking. Historical allocations use draw-as-one-half score
and the PFSP difficulty `4 * p * (1 - p)`. Unplayed opponents receive maximal
cold-start weight. If every played opponent has zero difficulty, allocation
falls back to uniform rather than dropping the historical category.

The group plan is fixed between explicit PFSP re-plan boundaries. Every update
aggregates completed, non-opening historical games into checkpointed pending
W/L/D counters; latest-self, scripts, and opening-curriculum cutoffs do not
enter PFSP. At the absolute checkpoint-bound interval (10 updates by default),
pending counts merge into the cumulative matchup matrix, Hamilton allocation
is recomputed, and the new plan, counters, and boundary update are atomically
bound into the checkpoint. That boundary forces a save and executable refresh.
An interrupted run resumes the exact pending counts and absolute schedule, so
changing process lifetime cannot change when adaptation occurs.

These are population-training outcomes attributed to the historical opponent
assigned at the completion transition. Episode-source replay deliberately
rebinds physical continuations, so these counters are useful sampling feedback,
not clean whole-game promotion evidence. Promotion uses its separate frozen
full-game evaluator.

Every group is homogeneous:

- latest-self lanes use one shared actor tree and train both seats;
- a historical lane stacks exactly two actor trees on the seat axis, with the
  learner and archived actor reversed when the learner seat is swapped;
- scripted lanes use a two-seat route adapter, with one learner route and one
  explicit wire-only script route;
- non-self allocations are balanced globally between learner seats to within
  one lane;
- the complete `(batch, 2)` trainability mask is derived from and checked
  against those groups.

`training.population_collector` invokes the shared-network, per-seat-network,
and routed-script collectors separately, then scatters every rollout leaf and
the exact final collector state back into original lane order. It rejects
overlap, gaps, missing archived trees, plan/mask disagreement, and mismatched
learner/archive tree structure, leaf shape, or dtype. Canonical actor shapes
are enforced by the ordinary learner/archive checkpoint loaders; the generic
stacking helper does not guess whether an arbitrary leading dimension is a
batch axis. Script actions use only wire-derived actor inputs and legality
masks. They never receive simulator state.

The default production script set is `expander`, `harvester`, and `hunter`;
`random` and `pass` remain explicit diagnostic options. Script policy version 2
uses one implementation in training and evaluation. Its expander exactly
mirrors the Stage 7/competition Python/C++ contract: integer armies are
recovered with a rounded log-feature decode, and score ties plus the no-capture
fallback scan row, column, then direction. Hunter and Harvester run the
repository's BFS general-hunting and city-banking logic on an `Observation`
reconstructed only from frozen actor inputs. The inactive canvas is impassable,
and every emitted action passes the actor legality mask before use; simulator
state is never available to a script. Production collection selects one lazy
callable per script on the host, so an Expander or Random group does not trace
or execute the unrelated BFS policies. The batched evaluator likewise
specializes its compiled runner by script name.

Homogeneous routing still means one collector invocation per group: 23 calls
with eight archive entries and the three default scripts, or 39 at the 16-entry
maximum. Update metrics therefore report isolated `grouped_collector_seconds`,
total collector/reservoir time, group count, and group lane-size signatures.
PFSP allocation changes can introduce new group lane shapes and therefore new
XLA compilations. Re-plan refresh retains the existing collector and PPO
callable objects and their caches, so it does not recreate the unchanged
full-batch update or every route wrapper. The first real GPU run must compare
grouped collection with learner time and watch warm-up compilations. Padding
remains an evidence-driven optimization because changing batch shapes can
change XLA numeric choices and must be checkpointed and versioned before it can
participate in exact continuation.

## Immutable archive and actor provenance

An archive manifest contains 1–16 sorted champion/exploiter entries. Each entry
binds all of the following:

- a relative immutable checkpoint path below an explicit archive root;
- SHA-256 of the complete checkpoint file;
- a framework-independent semantic SHA-256 of the actor tree, including name,
  dtype, shape, and exact little-endian bytes;
- update and environment-step counters;
- role and protected status;
- the wire, memory, feature, action, actor-weight, and initializer provenance
  needed to interpret the actor.

Loading an archived actor first runs the ordinary exact learner-checkpoint
loader, then rechecks file hash before and after loading, actor hash, ABI,
counters, and path containment. Archive promotion copies to a content-addressed
immutable filename and atomically updates the canonical JSON manifest. A full
archive deterministically evicts the oldest unprotected logical checkpoint;
it refuses eviction when every entry is protected. Eviction removes only the
manifest entry and does not delete the old checkpoint file.

A running lineage can adopt new archive members at an explicit update boundary
with `training.stage10_training.rebind_archive` or
`--rebind-archive-manifest`. Rebinding requires a strict authenticated manifest
extension: every old entry must remain exactly identical and at least one new
ID must be added. It preserves the learner and collector, Stage 8–9 reservoirs,
both Stage 10 reservoirs and their provenance, committed and pending matchup
counts, and the absolute PFSP interval/clock. New IDs enter with normal PFSP
cold-start weight, the group plan is recomputed immediately, and the CLI saves
the rebound envelope before another PPO update.

This rebind is deliberately not an archive-eviction migration. Removing,
replacing, or mutating an old entry fails closed because reservoir provenance
may still name it. A lineage can grow monotonically to its configured capacity
(16 by default); adopting a capacity-evicting manifest still requires a new
lineage or a future versioned reservoir-provenance migration.

The promotion gate requires at least eight archive entries. The archive type
allows a smaller bootstrap population for early training, but no report with
fewer than eight historical opponents can pass the full profile.

## Actor-only PPO masking

The established Stage 6–9 all-seat objective remains `PPO_OBJECTIVE_VERSION=3`
and retains its original two-argument compiled entrypoint. Stage 10 adds the
separate `POPULATION_PPO_OBJECTIVE_VERSION=1` entrypoint with a runtime
`(batch, 2)` ownership mask.

Frozen opponent actions remain in the rollout because the centralized critic
trains both perspectives. They are excluded from every actor-side quantity:

- advantage moments and normalized advantages;
- clipped PPO policy loss and probability ratios;
- type/move/build entropy bonuses;
- legal-build probability-floor regularization;
- approximate KL, clipping, selected-build, and actor-logit diagnostics;
- actor gradients.

Before exponentiation, a frozen action's new log probability is replaced with
its old log probability. Its ratio is therefore exactly one and a script's
unrelated log-probability convention cannot introduce an infinity, NaN, or
gradient. Empty actor masks have finite zero actor loss/diagnostics while the
critic still updates. The critic losses, values, targets, and diagnostics are
never actor-masked.

## Hard seeds and failure continuations

`training.hard_state_reservoir` defines hard-state curriculum/reservoir version
1 with two independently sampled streams:

| Setting | Default |
|---|---:|
| Hard-seed capacity | 4,096 lanes |
| Failure-continuation capacity | 4,096 lanes |
| Hard-seed target fraction | 0.05 |
| Failure target fraction | 0.10 |
| Failure minimum turn | 100 |
| Failure privileged-score threshold | -0.15 |

A hard seed is the exact rollout-start context of an episode that terminates
in a decisive loss for the learner-controlled seat during that chunk. On
latest-self lanes either decisive winner makes the start useful because both
seats are learner-controlled. A failure continuation is an ongoing final
boundary at or after the configured turn whose mean normalized land/army
margin is below the threshold. Resets and terminal/truncated boundaries are
excluded from the failure stream.

Both streams use deterministic Algorithm R with separate domain-separated
random streams. Stored units preserve the complete Stage 5 collector context:
physical state, both wire observations and memories, action RNG, D4 state,
episode identity, curriculum state, and build attribution. Parallel metadata
stores source opponent ID and learner seat.

At each update boundary, hard/failure bindings and eligibility are fully
validated and resumed once, then the prepared states are reused by both mixing
and mining. Injection selects and replaces exact state lanes directly. Mining
captures only the finally accepted Algorithm-R candidates, edits the existing
device reservoir state, and reuses its already-validated immutable pool/rules
binding instead of snapshotting every retained lane again. Public calls without
a prepared context retain full fail-closed validation. Rollout-start equality
is reduced on device and transfers only a compact mismatch vector to the host,
not the complete first observation/memory tree.

Episode-source and opponent-source mixtures are independent. Injection keeps
the target lane's fixed opponent group and learner seat rather than restoring
the source assignment. Source/target opponent and seat mismatches are counted
per update and cumulatively, making this deliberate rebinding auditable.

The Stage 10 update order is:

1. Stage 9 deathtouch continuation mixture;
2. Stage 8 build-opportunity mixture, protecting deathtouch lanes;
3. failure-continuation injection;
4. hard-seed injection, protecting all earlier selected episode sources;
5. grouped population collection under the fixed target assignments;
6. Stage 8/9 boundary mining and Stage 10 hard/failure mining;
7. masked-actor, all-seat-critic PPO.

Failure continuations precede hard seeds and both target sets are sampled
without replacement. Untargeted lanes stay bit-exact. Injecting over an
occupied build-attribution target is reported and counted.

## Exact Stage 10 continuation envelope

Stage 10 does not alter or reinterpret the canonical format-3 learner
checkpoint. `training.stage10_checkpoint` adds a separate atomic outer format
version 2 containing:

```text
manifest.json
manifest.sha256
base.checkpoint
hard_seed.snapshot                  # optional
failure_continuation.snapshot       # optional
```

Every member is `ZIP_STORED` and bound by exact name, byte count, and SHA-256.
The canonical manifest binds all population, archive, grouped-collector,
script, masked-PPO, Stage 10 runtime, collector-snapshot, and hard-state
versions; exact mixture configuration; fixed group plan and mask; archive
manifest and hash; committed and pending matchup statistics; the absolute PFSP
re-plan interval and last boundary; hard configuration and reservoir counters
and provenance; and all member descriptors.

The embedded base checkpoint carries a second exact Stage 10 binding in its
existing `opponent_archive_metadata` field. The writer requires the in-memory
base to be explicitly rebound before saving and never silently serializes a
different session. The completed temporary outer archive is fsynced, adopted
by the existing checkpoint run-lock on its new inode, atomically replaces the
destination, and fsyncs the parent directory.

Loading rejects duplicate, extra, missing, compressed, encrypted, corrupt, or
noncanonical members; version/schema hybrids; plan/config/stat mismatches;
base-binding mismatches; malformed hard provenance; missing snapshot
sidecars; and archive paths that are absolute, escape the explicit root, or no
longer match their complete checkpoint/actor hashes. Archived actor trees are
validated but remain external and ephemeral, avoiding 8–16 duplicates inside
every learner checkpoint.

Full reservoir replay and failure-eligibility validation run at external load,
save, export, and executable-construction boundaries. Update-local immutable
bundle replacement keeps structural, capacity, provenance, plan, and PFSP
schedule checks. The prepared hard-state update described above avoids a second
mix/mining validation pass. Resume
preflight reads only the authenticated outer manifest to discover immutable
dependencies; the ordinary full loader remains mandatory after those paths
are locked.

## Promotion evidence and gameplay runner

`training.promotion` owns an immutable promotion-seed manifest, terminal
win/loss/draw records, board-clustered Student-t 95% confidence intervals,
seat-specific and aggregate matchup matrices, scoped regression overrides,
and the fail-closed decision report.

A full report requires exact board/seat coverage for latest, every configured
archive opponent, and every configured script; at least 32 independent boards
per seat in production; at least eight archive opponents; and recorded
disjointness from the required training and hard-mining seed domains. The
manifest should freeze 32–64 genuinely independent board keys—normally 32–64
distinct seeds for one dimension schedule. Thirty-two is a fail-closed floor,
not a claim of universal statistical power. Latest head-to-head must
demonstrate superiority. Archive and script gates compare candidate and
incumbent on the same board, seat, and opponent, so their nonregression interval
is paired rather than inferred from unrelated samples.

Only a sufficiently sampled, completely paired measured regression against an
explicitly protected non-latest baseline can receive an override. The override
records a unique ID, exact opponent scope, reason, approver, timezone-aware
timestamp, and evidence. Missing evidence, an unprotected regression, a latest
gate failure, an unused waiver, or a quick/incomplete profile remains a hard
failure. Beating latest alone can never promote a candidate.

`scripts/stage10_evaluate.py` plays deterministic full competition games on a
frozen seed/dimension manifest, both candidate seats, through terminal outcome
or the competition truncation draw. Candidate, latest, and historical network
actors use greedy wire/memory inference with the Stage 9 exact tactical layer;
scripts use the same adapters as training. Archive/script rows also replay the
explicit incumbent against the identical board, opponent, and seat to produce
the paired baseline score. The script writes canonical atomic result/report
evidence; its bounded quick profile is useful for plumbing only and is barred
from promotion.

Production evaluation runner version 2 batches every manifest board and both
seat orientations for one evaluated/opponent policy pairing inside a JIT
`while_loop`. Terminal lanes freeze independently, legality is accumulated on
device and fails closed after one compact transfer, and random-script keys
remain functions only of seed, dimension, turn, and seat. This reduces a full
default matrix to 23 accelerator invocations at eight archive entries or 39 at
the 16-entry maximum, while retaining the scalar runner as a parity reference.
Raw row order and promotion-report hashes remain canonical.

Each evidence cell is one greedy deterministic game with identity actor
symmetry and the canonical `replicate_id="default"`. Both player seats are
covered, but there are no additional D4-orientation replicates; confidence
intervals therefore measure board-to-board variation only. This is why the
32-board production minimum is a floor and the manifest should prefer 32–64
genuinely independent boards.

## Operational commands

A new Stage 10 run starts only from a validated Stage 9 checkpoint and an
external immutable archive manifest:

```bash
.venv-train/bin/python scripts/stage10_train.py --platform gpu \
  --source-checkpoint artifacts/checkpoints/stage9_latest.checkpoint \
  --archive-manifest artifacts/opponents/manifest.json \
  --archive-root artifacts/opponents \
  --checkpoint artifacts/checkpoints/stage10_latest.checkpoint \
  --target-updates 10000 --checkpoint-interval 10 \
  --pfsp-replan-interval 10 --log-interval 10 \
  --log-path artifacts/logs/stage10.jsonl
```

Exact continuation uses `--resume`; a deliberate branch uses `--resume-from`
and requires explicit output replacement. The archive root is mandatory on
every load because archived actors are external checkpoint dependencies. New
runs may override all mixture fields and all six hard-state settings directly;
on resume, supplied values are immutable assertions against the checkpoint.
The PFSP interval is also checkpoint-bound and every due re-plan forces a save,
even when it does not coincide with `--checkpoint-interval`.

After an archive command adds immutable members without evicting any old ID,
the same lineage can adopt the expanded manifest in place:

```bash
.venv-train/bin/python scripts/stage10_train.py --platform gpu \
  --resume \
  --checkpoint artifacts/checkpoints/stage10_latest.checkpoint \
  --rebind-archive-manifest artifacts/opponents/manifest.json \
  --archive-root artifacts/opponents \
  --target-updates 10000 --checkpoint-interval 10 \
  --log-path artifacts/logs/stage10.jsonl
```

Preflight locks the checkpoint, requested manifest, and the union of old and
new actor files. The command validates the strict extension, publishes an
`archive_rebind` checkpoint at the current update counter, then continues. It
does not reset either reservoir or either matchup-stat stream.

An optional frozen-champion best-response run is now a bounded CLI workflow.
Its bootstrap manifest must contain exactly one immutable champion; the profile
sets the population mixture to latest/historical/scripted = 0/1/0:

```bash
.venv-train/bin/python scripts/stage10_train.py --platform gpu \
  --source-checkpoint artifacts/checkpoints/stage9_latest.checkpoint \
  --archive-manifest artifacts/opponents/exploiter_bootstrap.json \
  --archive-root artifacts/opponents \
  --training-profile exploiter \
  --checkpoint artifacts/checkpoints/exploiter.stage10 \
  --target-updates 2000 --checkpoint-interval 10 \
  --pfsp-replan-interval 10 \
  --log-path artifacts/logs/exploiter.jsonl

.venv-cpu/bin/python scripts/stage10_archive.py add-exploiter \
  --manifest artifacts/opponents/exploiter_bootstrap.json \
  --archive-root artifacts/opponents \
  --checkpoint artifacts/checkpoints/exploiter.stage10 \
  --checkpoint-id exploiter-001
```

`add-exploiter` accepts either a canonical base learner checkpoint or a Stage
10 envelope. For an envelope it validates the exact external archive binding,
exports the embedded canonical base to a protected temporary file, and archives
that actor; it never treats the outer ZIP as a base checkpoint.

Candidate evaluation consumes an explicit incumbent, a frozen board manifest,
and nonempty seed-domain evidence:

```bash
.venv-train/bin/python scripts/stage10_evaluate.py \
  --candidate-checkpoint artifacts/checkpoints/stage10_latest.checkpoint \
  --candidate-id champion-001 \
  --archive-root artifacts/opponents \
  --latest-checkpoint artifacts/checkpoints/latest_incumbent.checkpoint \
  --seed-manifest artifacts/evaluation/stage10_seeds.json \
  --seed-evidence artifacts/evaluation/stage10_seed_evidence.json \
  --output artifacts/evaluation/champion-001.json \
  --require-promotion-gate
```

Archive inspection, bootstrap exploiter insertion, and gated champion
promotion use one bounded CLI:

```bash
.venv-cpu/bin/python scripts/stage10_archive.py validate \
  --manifest artifacts/opponents/manifest.json \
  --archive-root artifacts/opponents

.venv-cpu/bin/python scripts/stage10_archive.py status \
  --manifest artifacts/opponents/manifest.json \
  --archive-root artifacts/opponents

.venv-cpu/bin/python scripts/stage10_archive.py add-exploiter \
  --manifest artifacts/opponents/manifest.json \
  --archive-root artifacts/opponents \
  --checkpoint artifacts/checkpoints/exploiter.checkpoint \
  --checkpoint-id exploiter-001

.venv-cpu/bin/python scripts/stage10_archive.py add-champion \
  --manifest artifacts/opponents/manifest.json \
  --archive-root artifacts/opponents \
  --checkpoint artifacts/checkpoints/stage10_latest.checkpoint \
  --latest-checkpoint artifacts/checkpoints/latest_incumbent.checkpoint \
  --checkpoint-id champion-001 \
  --evaluation artifacts/evaluation/champion-001.json \
  --protected
```

`add-champion` accepts only canonical, complete, full-profile evidence bound to
the exact Stage 10 envelope, archive, scripts, and candidate ID. It revalidates
all raw rows and the reconstructed report, requires every production gate to
pass, exports the exact embedded base checkpoint, and then publishes a
content-addressed immutable archive member. Training, evaluation, and archive
mutation reject symlink, hard-link, and lexical aliases among mutable outputs
and protected inputs; canonical multi-path locks and post-lock identity/hash
checks close replacement races before atomic publication. Training loads its
source through the inode descriptor held by that lock and verifies the exact
digest before and after deserialization. A fresh or branched output without
`--overwrite-checkpoint` uses atomic no-replace publication for its first
checkpoint; only that committed inode, an in-place resume, or explicit
overwrite authority can be replaced later.

The deterministic implementation smoke is:

```bash
make stage10-smoke
```

It pins the 1,024-lane allocation, seat balance, masked normalization, exact
empty-reservoir rebinding, complete synthetic promotion coverage, and the rule
that a quick report cannot promote. Its synthetic outcomes and placeholder
archive entries are labelled as such and are not a Stage 10 gameplay artifact.

The focused correctness suite is:

```bash
make test-stage10
```

On the recorded CPU environment it passes all 153 Stage 10 tests in 141.45
seconds, and the complete repository passes all 883 tests in 704.78 seconds.
`make stage10-smoke` also passes and emits
`"kind":"synthetic_contract_smoke"` so its evidence cannot be mistaken for
measured gameplay competence.

## Current gate status

Implementation contracts are complete and CPU-tested, but outcomes are not
proven. Stage 10 remains in progress at the gameplay gate until all of the
following artifacts exist:

- a real immutable archive containing at least 8 and at most 16 distinct,
  fully validated champion/exploiter checkpoints;
- a frozen promotion seed manifest disjoint from training, hard mining, and
  later Stage 12 evaluation domains;
- a complete both-seat latest/archive/script matchup matrix from the actual
  candidate and incumbent;
- confidence intervals satisfying the configured gates, or narrowly scoped
  explicit decisions for measured protected-baseline regressions;
- a canonical promotion report whose full-profile `passed` gate is true.

Stages 7, 8, and 9 are also gameplay-pending in this worktree. It would be
incorrect to manufacture those missing policies or treat random-weight smoke
games as evidence that Stage 10 can promote a useful actor.
