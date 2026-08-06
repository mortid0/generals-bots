# Competition CNN Bot — V1 Implementation Plan

## V1 outcome

V1 ends with a self-contained C++17 competition agent that:

- speaks the repository's stdin/stdout protocol;
- reproduces the JAX observation-memory and feature pipeline;
- runs a trained dense-CNN policy with hierarchical move/build/pass actions;
- applies an exact one-turn tactical layer for capture, mutual capture, and
  deathtouch cases;
- stays within the arena's per-move latency and packaging limits;
- builds and runs without Python, JAX, or a GPU;
- has been evaluated on held-out, seat-swapped competition seeds.

The training system is JAX-based and targets a single RTX 3090. The deployed
actor uses only information available on the wire. A separate asymmetric
critic may use privileged simulator state during training and is never
exported.

## Stage roadmap and current status

| Stage | Scope | Dependency | Current status |
|---|---|---|---|
| 0 | Environments, constraints, baselines | none | complete; recorded 2026-08-02 |
| 1 | Wire and memory automaton | 0 | complete; recorded 2026-08-02 |
| 2 | Features, actions, legality, D4 | 1 | complete; recorded 2026-08-03 |
| 3 | Dense CNN actor | 2 | complete; recorded 2026-08-03 |
| 4 | Asymmetric critic | 2 | complete; recorded 2026-08-03 |
| 5 | Batched rollout collector | 1–4 | complete; recorded 2026-08-03 |
| 6 | PPO learner/checkpoints | 5 | complete; recorded 2026-08-03 |
| 7 | Opening curriculum/PBRS | 6 | in progress; implementation/CPU gates pass, gameplay gates pending |
| 8 | Build-opportunity curriculum | 6 | in progress; implementation/performance gates pass, gameplay gates pending |
| 9 | Deathtouch curriculum/tactics | 6 | in progress; implementation gates pass, gameplay gate pending |
| 10 | Opponent population/promotion | 6–9 | in progress; implementation/CPU gates pass, archive/gameplay gate pending |
| 11 | Export and C++ target | 1–3, 9 | in progress; implementation/local gates pass, trained/arena-image gates pending |
| 12 | Held-out evaluation/submission | 10–11 | in progress; implementation/local gates pass, trained/evaluation/arena gates pending |

Run each stage as a separate bounded task. A stage may inspect later-stage
interfaces but should not implement them. At completion, record the commands,
test results, benchmark results, artifacts, and any contract change directly in
this document before starting the next stage.

## Verified observation contract

These rules are load-bearing. Tests should fail loudly if the engine or wire
protocol changes.

### Visibility

`generals/core/game.py:get_visibility` computes the union of a 3x3
Chebyshev-radius-one neighborhood around every currently owned cell. This
includes the owned cell itself, four orthogonal neighbors, and four diagonal
neighbors. Visibility is recomputed from current ownership every frame; the
engine does not retain exploration history for the agent. Mountains do not
occlude this dilation, and every disconnected owned cell grants its own 3x3
visibility neighborhood. In this API, `fog_cells` means invisible now, not
never explored.

`generals/core/game.py:get_observation` then applies these rules:

- Armies are exact on visible cells and zero outside visibility.
- Every own cell is necessarily visible.
- Own ownership, visible opponent ownership, and visible neutral ownership are
  sent as separate masks. Outside visibility, owner is unknown.
- Generals are present in the `generals` mask only while visible.
- Mountains and castles are typed exactly while visible.
- An invisible mountain or castle is marked in `structures_in_fog`.
- `structures_in_fog` is exactly
  `invisible & (state.mountains | state.castles)` and therefore excludes
  generals.
- An invisible general is included in ordinary `fog_cells`, because
  `fog_cells = invisible & ~(state.mountains | state.castles)`.
- Hidden plain, neutral, opponent-owned, and general cells all collapse to the
  same ordinary fog type until visible; only the global totals distinguish
  aggregate hidden ownership/armies.
- Both players' total land and total army counts remain exact global scalars
  through fog.

`competition/protocol.py:encode_observation` maps those masks to wire types in
this precedence order: plain, fog, structure-in-fog, mountain, castle,
general. Consequently, an unseen enemy general is wire type `TYPE_FOG`, never
`TYPE_STRUCTURE_IN_FOG`.

### Turn-zero mountain inference

The match runner asks both agents for an action from the initial state before
executing any transition. Under `mode="competition"`, neutral castles are
stripped before that first observation and no player has yet had an opportunity
to build. Therefore, on frame zero only:

```text
type in {TYPE_MOUNTAIN, TYPE_STRUCTURE_IN_FOG} => permanent mountain
```

This recovers the complete mountain map and cannot consume the hidden enemy
general, which is `TYPE_FOG`. Freeze this initial-mountain mask for the episode.

After frame zero:

```text
TYPE_STRUCTURE_IN_FOG on an initial-mountain cell => mountain
TYPE_STRUCTURE_IN_FOG elsewhere                  => built castle
```

A cell remembered as plain may later become a castle. Castle presence is
monotone, while its owner and army are not. Last-seen owner/army and their ages
must remain updateable. This inference is specific to the competition preset
and must not be reused in a ruleset with neutral initial castles.

### Existing local foundation

At the time this plan was written, the worktree already contained untracked
user work in:

- `training/wire.py`
- `training/memory.py`
- `training/features.py`
- `training/symmetry.py`
- `training/policy.py`
- `training/network.py`
- `tests/test_memory_automaton.py`
- `tests/test_features.py`
- `tests/test_symmetry.py`
- `tests/test_network.py`
- `competition/agents/my_bot/`

The plan treats these files as an implementation candidate for the early
stages, not as disposable scaffolding. The default shell Python did not contain
JAX or pytest, but the repository `.venv` did: the 26 focused
memory/feature/symmetry/network tests passed there when this plan was created.
C++ parity does not exist yet, so those passing tests validate only the JAX
side. Passing the current actor tests does not freeze the ABI: active-masked
pooling, fixed padded normalization, rectangular padded goldens, and the
within-k threat feature remain explicit pre-freeze work.

### Verified deployment contract

The live [competition environment documentation](https://www.generals.bot/docs)
was checked when this plan was written. The v1 gates assume:

- the submission is a zip containing one agent directory;
- `run.sh` is required and `build.sh` is optional;
- build and runtime are offline;
- the C++ toolchain is g++ 12.2 with C++17/20 support;
- execution is CPU-only on one dedicated core with 2 GB RAM;
- the first response has a 10-second allowance and later responses have a
  150-ms allowance;
- a late or malformed response is treated as a pass and a fault, with 50
  faults forfeiting the game;
- exactly one action line must be written per observation;
- the zip is limited to 50 MB, with unpacked limits of 512 MB and 10,000 files.

Recheck these values immediately before the final upload because arena
constraints can change. The internal target is p99 end-to-end response time at
or below 100 ms, leaving safety margin under a 150-ms limit.

## Cross-cutting rules

Every stage follows these rules:

1. The actor consumes only a perspective-relative wire frame, persistent actor
   memory, board dimensions, and handshake seat.
2. Privileged state is confined to the training-only critic, reward shaping,
   curriculum selection, and teacher targets.
3. JAX and C++ implementations share explicit channel, scalar, action, weight,
   and memory version numbers.
4. A stage is complete only when its acceptance tests and stage gate pass.
5. Training seeds and held-out evaluation seeds are disjoint and recorded.
6. Every reported throughput excludes first-time JIT compilation unless the
   report labels compilation separately.
7. Every reported win rate includes draws and seat-specific results.
8. No later stage silently changes an earlier wire/memory/action contract.

### Fixed actor tensor convention

Before model training, standardize this convention in every JAX and C++ path:

- Actor tensors are always 21x21.
- The real HxW rectangle comes from generated-map metadata in training and
  from the handshake in deployment.
- `active` marks the real rectangle; all conditional action masks exclude
  inactive cells.
- All non-`active` feature planes are zero outside the real rectangle. Synthetic
  padding may remain impassable internally, but it is not presented as a real
  discovered mountain feature.
- D4 transforms operate on the complete padded tensor and active mask together.
- Land fractions and per-cell aggregate means divide by `sum(active)`, not 441.
- Distance normalization uses one explicitly frozen convention in both
  languages; it must not depend accidentally on whether a test used an
  unpadded tensor.

This requires a small correction to the current foundation: `film_scalars`
must receive active-map information before the feature ABI is frozen.

---

## Stage 0 — Reproducible environments and baselines

### Objective

Create separate reproducible training and submission environments, establish
baseline correctness/performance, and pin arena constraints before model work.

### Deliverables

- A GPU training dependency specification containing the chosen CUDA-enabled
  JAX build and optimizer/model dependencies.
- A CPU test environment matching `competition/requirements.txt` where
  applicable.
- A command that prints JAX version, backend, GPU name, and memory.
- A benchmark command for competition map generation and batched environment
  stepping.
- Baseline matchup results for the bundled scripted/reference bots.
- A written record of the live arena limits: per-move deadline, CPU features,
  thread limit, memory, submission size, compiler, and permitted files.

### Tests and measurements

- Run the repository's full test suite.
- Run the existing memory/feature/symmetry goldens separately.
- Verify `GeneralsEnv(mode="competition")` produces every H/W pair in 18..21,
  no initial castles, 1200-turn truncation, and deathtouch at 800.
- Record that 0.24–0.26 is the configured mountain density before the generator
  carves 9–11 castle sites out of mountains and competition mode strips those
  castles to plain. The realized playable mountain density is therefore lower;
  training must use the preset itself rather than reconstructing the
  distribution from the headline density.
- Record map-generation boards/second and environment steps/second for batch
  sizes 512, 1024, 2048, 4096, and 8192 where memory permits.
- Build and run the reference C++ bot through `competition/matchup.py`.

### Exit gate

- All pre-existing tests pass in a documented environment.
- CUDA JAX is confirmed on the 3090.
- The C++ reference target builds from a clean directory.
- Arena constraints are verified rather than assumed; the working latency gate
  is set from those constraints.

### Completion record — 2026-08-02

Stage 0 is complete. The reproducible commands, environment versions, arena-source
links, benchmark table, baseline table, and remaining toolchain risk are in
docs/stage0.md.

- Added separate CPython 3.12.10 CPU and CUDA environment specifications plus
  complete transitive lock files. The Makefile enforces uv 0.9.18 and installs
  the locks idempotently; both environments pass uv pip check. The CPU
  environment starts from competition/requirements.txt, while the training
  environment uses JAX/jaxlib 0.11.0 CUDA 13 and Optax 0.2.8.
- .venv-train/bin/python scripts/environment_report.py --require-gpu
  confirmed the GPU backend on an NVIDIA GeForce RTX 3090 (24,576 MiB,
  driver 595.84). JAX reported a 17.67-GiB allocator limit.
- .venv-cpu/bin/python -m pytest -q passed all 114 tests. The 26 focused
  memory/feature/symmetry/network tests pass, and the new Stage 0 contract
  tests cover the 16 dimension pairs and their retained pool metadata, castle
  stripping, preset constants, and the 26% mountain-density ceiling.
- .venv-train/bin/python bench.py measured map generation at all five required
  pool sizes. Median throughput was 16.5K, 30.8K, 55.7K, 93.0K, and 101.4K
  boards/s at sizes 512 through 8192. Full environment stepping measured
  2.072M, 2.881M, 3.306M, 3.657M, and 3.749M steps/s at the same sizes.
  Each rate is the median of three samples lasting at least 0.5 seconds;
  compile/warmup is separate. Actions are dynamic JIT inputs and every scan
  materializes the full TimeStep history to prevent dead-code elimination.
- A tracked-only export of the C++ expander built from a clean temporary
  directory. Against the Python expander on seed 0, both seat orders reached
  the 1200-turn limit as draws with no castles built. This is a protocol/build
  smoke baseline, not a statistical evaluation.
- The arena documentation was rechecked on 2026-08-02. The 10-second first
  reply, 150-ms later replies, 50-fault forfeit, CPU-only execution on one
  dedicated core, 2-GB memory limit, offline build/runtime, CPython 3.12.10,
  g++ 12.2, 50-MB zip, 512-MB unpacked, and 10,000-file limits remain current.
  run.sh is required; build.sh is optional and runs once at intake. The working
  full-path latency gate is p99 <= 100 ms. The docs do not publish a CPU ISA or
  numeric thread/process cap.

Configured mountain density remains 0.24–0.26 *before* the generator carves
9–11 castle cells out of the mountain set. Competition mode then strips those
castles to plain, so realized playable mountain density is lower. Training must
use the competition preset rather than reconstruct this distribution.

No wire, memory, feature, action, or model contract changed. Three Stage 0
corrections are explicit: every GameState now retains the exact unpadded H/W
needed to derive the training active mask; competition/matchup.py accepts
clean-copy agent paths outside the repository; and the map generator's static
mountain capacity now honors configured densities above 25% instead of clipping
them before castle carving. The latter changes seeds that sample a pre-carve
density over 25%.
The local clean build used g++ 13.3 because arena g++ 12.2 is not installed;
exact compiler parity remains a Stage 12 submission rehearsal check.

---

## Stage 1 — Wire mirror and memory automaton

### Objective

Define the exact information boundary used by both JAX training and C++
deployment.

### Deliverables

- `WireFrame`: the exact JAX representation of protocol type, owner, army, and
  scalar fields.
- `MemoryState` with:
  - frozen complete initial-mountain mask;
  - monotone known-castle mask;
  - persistent discovered-enemy-general location;
  - last-seen owner and army;
  - turns-since-seen and ever-seen masks.
- Reset and continuation-snapshot semantics.
- A serialized golden-frame format that C++ tests can replay later.
- A small version identifier embedded in checkpoints and exported models.

### Required golden cases

- Hidden enemy general is `TYPE_FOG`, not structure-in-fog.
- All turn-zero mountains, visible and fogged, enter `initial_mountains`.
- A turn-zero fog cell is not classified as a mountain.
- Remembered plain becomes an enemy-built fogged castle.
- A castle changes ownership without losing structure identity.
- Enemy-general location persists after re-fogging.
- Fogged owner/army values age without being overwritten by wire zeros.
- Auto-reset clears all prior-episode memory.
- Continuation snapshot/resume does not observe the snapshot frame twice.
- All memory transitions commute with each D4 transform.

### Exit gate

- The JAX automaton passes all golden tests.
- A protocol-oracle test proves the JAX `WireFrame` equals
  `competition/protocol.py` for multi-turn random trajectories.
- No training feature code accepts `GameState` where a `WireFrame` should be
  required.


### Completion record — 2026-08-02

Stage 1 is complete. The frozen contract, replay grammar, C++ consumer rules,
and command-level evidence are recorded in `docs/stage1.md`.

- `WireFrame` and `MemoryState` are frozen independently at
  `WIRE_ABI_VERSION = 1` and `MEMORY_ABI_VERSION = 1`. Later checkpoints,
  continuation artifacts, and exports must store and exactly validate both.
- Continuations use a typed post-observation `ContinuationSnapshot`; its wire
  and memory ABI versions are static pytree metadata, and `resume` fails
  closed on either mismatch without observing the stored frame twice. Snapshot
  equality and hashing use object identity, making snapshots safe cache keys
  and static JAX arguments without comparing array payloads.
- Added the canonical, integer-only
  `tests/goldens/stage1_memory_v1.txt` fixture and
  `scripts/stage1_golden.py` generation/check command. The strict parser and
  replayer reject invalid codes, ranges, shapes, dtypes, ABI headers, and
  non-contiguous steps. The original completion fixture SHA-256 was
  `56460b4cd36bc56fc0d0b1d9057baafd7648b3156937238c745448e5a7465f52`;
  Stage 11's append-only contact extension changes the live digest to
  `3316b5048fa7744875d9902edad291a2dbd5c8e3f69834bba8549990e147d549`.
- The replay scenarios cover visible and fogged frame-zero mountains, an
  ordinary-fog hidden general, plain-to-fogged-castle discovery, castle
  capture, nonzero stale owner/army preservation, enemy-general re-fogging,
  auto-reset, and typed continuation resume. A fifth scenario records 43
  exact-size 18x21 frames from an untouched generated competition opening,
  driven through public `GeneralsEnv.step` with a singleton pool. A real
  frontier capture refogs exactly three cells and produces 15 consecutive age
  increments. Its realistic `known_castles` and `enemy_general` remain false.
  Stage 11 adds a sixth, 123-frame competition-sized trajectory that builds a
  castle and contacts the enemy general, making both persistent fields
  nonzero without changing either ABI.
- Reset masks must exactly match every batch axis before the two spatial axes.
  D4 transforms dispatch field-aware `WireFrame` and `MemoryState` leaves
  even when nested in collector dicts or tuples, so multi-axis wire scalars are
  never rotated as spatial grids.
- The protocol oracle covers both seats, all six cell-type codes, multi-turn
  randomized trajectories, rectangular and 18x21 boards, plus generated
  competition frame-zero maps across sizes and seeds. The generated property
  uses the public reset pool and pins `initial_mountains == state.mountains`,
  including synthetic training padding; Stage 2 must mask that padding using
  real grid dimensions because deployment receives an exact-size unpadded
  board.
- Castle birth under fog is exercised through a real `build_castles`
  transition. The production frame-zero path avoids a Python/device
  synchronization; explicit JAX debug checks retain eager mid-game rejection.
  Invalid reset-mask shapes, malformed golden values, and ABI dtype drift are
  rejected. Actor boundary tests inspect executable structure across features,
  policy, and network code.
- `make stage1-golden` passed; `make test-stage1` passed 36 tests in 21.65s,
  `make test-focused` passed 55 tests in 40.26s, and the full suite passed 143
  tests in 69.43s. Stage 1 has no throughput benchmark gate, so no performance
  number is reported.

This freezes the wire and memory semantics that the existing feature/network
candidate consumes. It does not freeze the Stage 2 channel, scalar, action, or
legality ABI and does not implement any later-stage training or C++ inference
work.

---

## Stage 2 — Features, actions, legality, and D4

### Objective

Freeze the actor input/output contract before implementing the network.

### Spatial inputs

At minimum include:

- active map, current visibility, ordinary fog, and structure silhouette;
- visible plain, complete mountains, known castles;
- own general/castles and discovered enemy general;
- current own/visible-opponent/visible-neutral ownership;
- `log1p` and clipped-linear current armies;
- remembered owner, `log1p` remembered army, staleness, never-seen;
- build cost, legal build, affordability margin, post-build army;
- geodesic distance to own structures, own general, and discovered enemy
  general;
- immediate enemy touch sources and own touch sources.
- distance or within-k threat representation from every currently visible
  opponent source with army at least two to our general; immediate adjacency
  alone is not the complete requested deathtouch feature.

Global scalars include turn fraction, turns remaining, structure-production
parity, next-step 50-turn land-production phase, continuous signed deathtouch
countdown, active flag, seat, active-board fraction, land/army totals and
differences, and build availability.

### Action representation

Use a hierarchical distribution:

```text
P(move action) = P(move type) * P(cell, direction, split | move)
P(build cell)  = P(build type) * P(cell | build)
P(pass)        = P(pass type)
```

The conditional move head has eight logits per cell. The build head has one
logit per cell. Build type is masked when no legal build exists; move type is
masked when no legal move exists. Pass remains legal.

### D4 contract

- Transform planes, active mask, memory, coordinates, and direction codes
  together.
- Keep one transform fixed within an episode and resample it only at reset;
  chunk and checkpoint boundaries preserve the current episode's transform.
- Support inverse transformation of conditional move/build log-probabilities.
- Keep type probabilities separate from conditional spatial probabilities.

### Tests

- Build costs and masks match `build_castles.build_cost_grid` and engine
  behavior for both seats.
- Move masks match true engine passability through fog using the turn-zero
  mountain mask.
- Hierarchical probabilities sum to one under every availability combination.
- Sampled actions are legal; encode/decode round trips exactly.
- Masked reductions remain finite when a conditional action set is empty.
- D4 plane, coordinate, direction, action, mask, and log-probability round trips
  pass on rectangular 18x21 and 21x18 boards, including their 21x21 padded
  active-mask forms.

### Exit gate

- Channel/scalar/action order is frozen and versioned.
- Features are finite and D4-equivariant.
- No action sampled by the policy distribution violates a known exact legality
  rule.

### Completion record — 2026-08-03

Stage 2 is complete. The frozen channel, scalar, action, legality, padding,
policy, and D4 contracts and their C++ consumer rules are recorded in
`docs/stage2.md`.

- `CHANNEL_ABI_VERSION = 1`, `SCALAR_ABI_VERSION = 1`, and
  `ACTION_ABI_VERSION = 1` are frozen independently. The actor consumes 31
  ordered `float32` planes, 16 ordered `float32` scalars, and exact Boolean
  move/build masks on one physical 21x21 canvas.
- Real competition rectangles are top-left active before augmentation. Exact
  deployment wire/memory grids are padded only on the bottom and right;
  training must retain `grid_dims`. Every feature and conditional mask is
  zero/false outside the active mask, and land normalization counts only
  active cells.
- The scalar ABI exposes the next 50-turn land-production tick and active
  board area explicitly. Channel 28 uses high-valued eight-hop proximity at
  visible enemy threat sources rather than low-valued normalized distance.
- Build costs exactly mirror the engine's 35-base Manhattan surcharge and
  builds require an active own plain cell with army at least cost. Moves
  require an active own source with army at least two and an active,
  non-mountain destination, using the complete frozen frame-zero mountain map
  through fog. Half-move aliases are masked at army two, where half and
  all-but-one execute the same engine action.
- The frozen hierarchical action ABI uses move/build/pass type order, eight
  channel-major move conditionals, row-major build conditionals, canonical
  engine actions, a canonical-pass sentinel for invalid semantic encodes,
  exact negative-infinity legality masks, finite inert empty
  heads, fail-closed malformed-action log-probabilities, and first-index
  greedy ties in move/build/pass priority.
- D4 transforms use exact physical tensor dimensions. Planes, active and
  legality masks, coordinates, directions, actions, and conditional
  log-probabilities transform together; split groups are preserved and type
  probabilities remain separate. Padded rectangles move within the 21x21
  canvas rather than being repacked to their real dimensions.
- Actor feature, policy, and network executable structure remains on the
  `WireFrame`/`MemoryState` side of the privileged-state boundary. Engine
  state appears only in oracle tests.
- `make test-stage2` passed 67 tests in 40.04s, `make test-focused` passed 112
  tests in 70.74s, and the full suite passed 200 tests in 98.39s. Stage 2 has
  no performance or throughput benchmark gate, so no benchmark is reported.
- The Stage 3 network candidate is not frozen by this completion. Its trunk
  pool-broadcast and type-head mean/max reductions still include inactive
  canvas cells; Stage 3 must make those reductions active-masked.

---

## Stage 3 — Dense CNN actor

### Objective

Implement the deployable actor architecture and demonstrate stable forward and
backward passes.

### Locked architecture

- Input projection: dense 3x3 convolution to 48 channels.
- Six residual blocks with dilations `1, 2, 4, 1, 2, 4`.
- Two dense 3x3 convolutions per residual block.
- No depthwise-separable convolutions.
- Global scalar MLP generates FiLM conditioning.
- Active-masked mean/max global pooling is projected and broadcast into blocks
  2, 4, and 6.
- A 1x1 move head emits eight conditional logits per cell.
- A 1x1 build head emits one conditional logit per cell.
- The type MLP consumes:
  - active-masked trunk mean and max;
  - scalar embedding;
  - max, mean, count, and availability summaries from masked move/build heads.
- Type logits are not derived by log-sum-exp of site logits.

Prefer deployment-simple operations: dense convolution, bias, ReLU or another
explicitly frozen activation, addition, multiplication, masked reductions, and
small dense layers. Avoid a normalization layer unless its measured training
benefit justifies C++ complexity.

### Tests and measurements

- Shape and finite-value tests for all 16 board-size combinations.
- Gradient finite checks under ordinary, no-move, and build-eligible batches.
- Verify type-head build bias initializes eligible `P(build)` near 2–3%.
- Verify the receptive field permits corner-to-corner influence.
- Measure JAX actor inference throughput for both players inside the rollout,
  not only isolated model calls.
- Save a deterministic parameter/input/output fixture for later C++ parity.

### Exit gate

- Forward, sampling, log-probability, entropy, and gradients are stable.
- The actor has no dependency on privileged state.
- The architecture uses only operations accepted for the C++ inference plan.

### Evaluation and follow-up — 2026-08-03

The first evaluation passed the golden check (superseded SHA-256
`54e9a7b8e7f416f6475ac9f8cd936222c6a0d7f2faaddd5b4d2181c429ed5518`),
25 Stage 3 tests, the RTX 3090 benchmark, and `git diff --check`. It failed both
cross-cut suites on the same obsolete `training.network` helper re-export
assertion: focused had 1 failure and 127 passes; full had 1 failure and 215
passes. The stage therefore did not pass its initial exit gate.

The follow-up removes that stale assertion, includes the Stage 2 policy suite
in `make test-stage3`, pins the three gradient-scenario mask counts, and
introduces initializer version 2 without changing weight ABI 1. Its first
fixture hardening passed all CPU gates, but later review found four additional
type-input blind spots; its SHA-256
`4a7e3090eb2de6c3f8007340bf9363cdf5bf621476bdf099e43bfea00fc73420` is
therefore superseded.

The second fixture hardening now distinguishes eight plausible C++ port errors,
including the final trunk and conditional-summary concatenation orders and both
normalized log-count semantics. CPU verification passed the golden check
with SHA-256
`0076feded47fe6ee775e05a594285f525f389ad91f4a70514673f8463a7f9613`,
but that fixture is superseded after further review found that all 16 ReLUs
were no-ops and residual/pool ordering was unobservable.

The third hardening gives every ReLU site an independently observable negative
sentinel and pins pool-after-residual-ReLU ordering at blocks 2, 4, and 6. Final
CPU verification passed the golden check (SHA-256
`83954fa7118183288f9db716c3e596c4933c267ebb14fb44d0231fc5c969165f`),
75 Stage 3 tests, 159 focused tests, 247 full tests, and `git diff --check`.
The recorded v2 diagnostic reduced post-block activation standard deviation
from a v1 endpoint of `7.97` to `0.90` and absolute maximum from `42.4` to
`6.88`; nonzero per-block `conv1`/`conv2` gradient RMS ranges confirm that the
scaled initializer did not create a dead first step. The full timings,
historical failures, explicit fixture limitations, and RTX 3090 benchmark are
recorded in `docs/stage3.md`.

All Stage 3 acceptance gates pass. Stage 3 is complete, and Stage 4 is
unblocked from `WEIGHT_ABI_VERSION = 1` and `INITIALIZATION_VERSION = 2`.

---

## Stage 4 — Asymmetric centralized critic

### Objective

Reduce fog-induced variance without increasing deployment cost.

### Deliverables

- A separate critic network with no exported weights.
- Full-state channels for true armies, ownership, generals, castles,
  mountains, passability, and time.
- Both actors' memory states, because continuation value depends on what each
  actor believes as well as the physical state.
- Learner seat and opponent/checkpoint context where needed.
- A full-game value head and a separate opening auxiliary-value head.
- Optional zero-sum consistency loss between opposite perspectives.

The critic must not share a fog-limited trunk that prevents it from using its
privileged information. Conversely, no privileged critic channel may enter the
actor or exported feature fixture.

### Tests

- Actor outputs are unchanged when hidden true state changes but the actor's
  wire frame and memory do not.
- Critic outputs may change under that same hidden-state change.
- Perspective/seat transformations produce the expected reward sign.
- Terminal targets are exact and opening/full-game heads are independently
  addressable.

### Exit gate

- The critic trains on synthetic trajectories and reduces value loss below a
  fog-only critic baseline.
- An interface-level test prevents passing `GameState` or importing critic
  modules on the actor side.

### Completion record — 2026-08-03

The contract and full evidence are recorded in `docs/stage4.md`. Stage 4 adds
the separate, training-only `training.critic_features` `GameState` adapter and
critic network. Critic input ABI 1 provides 31 planes, 16 scalars, and both
players' memories, with perspective, terminal win/loss/draw, and truncation
validity semantics pinned. Atomic `ObservedMemories` bundles bind both
memories to source-frame turns and reject or NaN-poison state/memory
misalignment. The critic input, model, and initialization versions are all 1;
model 1 has independent full-game and opening heads, 221,506 parameters, and a
direct 43x43 receptive field. Batched `CriticInputs` now have an explicit D4
path that never transforms scalar ABI rows. All actor ABIs and the Stage 3
golden fixture remain unchanged.

The paired RTX 3090 fit used seed 20260803 and 400 Adam steps. Privileged raw
MSE fell from `1.00121891` to `0.00000000`, while fog-only raw MSE went from
`1.00027132` to `1.00000000`, for a final ratio of `0.00000000`. This is a
constructed, 16-point in-sample identifiability smoke test, not evidence of
realistic-state capacity or held-out generalization.

The same-run batch-1,024 RTX 3090 diagnostic measured two-seat actor inference
at 42.641 ms, critic inference at 29.153 ms (0.6837x actor time), and fused
critic features plus inference at 32.370 ms (0.7591x actor time). Stage 5 must
remeasure this marginal cost inside the complete collector.

Verification passed the unchanged Stage 3 golden SHA-256
`83954fa7118183288f9db716c3e596c4933c267ebb14fb44d0231fc5c969165f`,
`make test-stage4` (63 tests in 44.32s), `make test-focused` (194 tests in
82.78s), and `make test` (282 tests in 113.75s); `git diff --check` was clean.
All Stage 4 exit gates pass.

---

## Stage 5 — Batched rollout collector

### Objective

Run competition-correct self-play end to end on the GPU with correct memory,
reset, truncation, and D4 behavior.

### Deliverables

- One `jax.jit`-compiled rollout chunk using `vmap` over games and `lax.scan`
  over time.
- Both player observations, actor memories, actions, behavior log-probabilities,
  rewards, values, and reset state carried on device.
- Store the canonical engine actions emitted by `sample`/`greedy` directly;
  never reconstruct them from semantic type/site coordinates. Any such
  coordinate path must retain and check validity before `encode_action`, whose
  invalid-input sentinel is a legal pass rather than a loud failure.
- Pre-generated competition map pools covering all 16 H/W combinations.
- Per-environment D4 transform held constant within an episode and resampled
  at auto-reset from the collector's fixed four-way RNG schedule.
- Correct handling of `TimeStep.last_state` for truncation bootstrap before
  auto-reset.
- Sparse truncation bootstrap critic batches with a bounded static capacity
  and a correctness-preserving full-batch overflow fallback.
- Correct memory associated with the pre-reset last state; reset observations
  must initialize new memory rather than age old memory.
- Rollout state snapshots capable of resuming genuine build/deathtouch/hard
  continuations.
- Portable, atomic cross-process snapshot persistence and host-boundary
  full-context lane selection/injection for future continuation reservoirs.
- Explicit shared-actor and per-seat-actor parameter routing, with opponent
  weights grouped outside the collector rather than replicated per lane.

### Correctness tests

- A small jitted rollout matches a non-jitted Python reference step for step.
- Fixed seeds reproduce states, actions, rewards, and memories.
- Mixed terminated/truncated/ongoing batches reset only the correct elements.
- True termination bootstraps zero.
- Configured truncation uses the intended `last_state` value path.
- Sparse and overflow truncation paths match the independent reference.
- No stale actor memory crosses an episode boundary.
- A real competition-preset pool runs through the collector on CPU.
- The public actor and critic run together for at least two environments and
  two scan steps on CPU.
- Collector, pool, environment-signature, actor-routing, persistence, and lane
  injection validation surfaces reject malformed inputs.
- No host callback or per-step synchronization appears in the hot scan.

### Performance sweep

Account for feature construction as its own hot-path component. Report raw
environment-only, wire/memory/features, actor-plus-features, and full-collector
throughput so actor inference share does not hide preprocessing.

A Stage 2 diagnostic measured roughly 340K feature env-steps/s versus the
Stage 0 raw-environment baseline of roughly 3.3M env-steps/s. Around 90% of
feature time was in the three 42-round geodesic fields. Testing one pad per
relaxation round and fusing all three fields into one loop produced no
measurable gain after XLA, so this is currently intrinsic sequential work.

The Stage 3 two-actor RTX 3090 sweep measured 21,168–22,598 environment
steps/s from batch 512 through 8,192, with no scaling trend across that 16x
range. A separate batch-1,024 timing split measured features at 2.64 ms (5.9%),
actor inference at 41.82 ms (93.4%), and `env.step` at 0.29 ms (0.7%). Actor
time was 15.8x feature time. The current planning baseline is therefore
actor-bound; the earlier feature-only result remains useful component context,
not the end-to-end bottleneck.

The Stage 4 batch-1,024 same-run diagnostic measured two-seat critic inference
at 68.4% of actor time and fused privileged feature construction plus critic
inference at 75.9%. This is an isolated marginal-cost baseline, not a predicted
collector rate. Stage 5 must report critic inference separately and remeasure
the combined actor/critic workload inside the rollout scan.

`DISTANCE_HORIZON = 42` is frozen by the feature ABI. Stage 5 must report its
cost separately and must not silently shorten the horizon to meet a throughput
target. It must remeasure after critic inference, sampling, storage, and
sequence handling change the workload. Batch and sequence selection should
consider actor cost and peak VRAM rather than optimizing the horizon from a
feature-only rate.

Benchmark environment counts 512 through 8192 and rollout lengths 32, 64, and
128. Record:

- environment steps/second;
- completed games/hour;
- actor inference share;
- peak VRAM;
- average episode length;
- first compile time separately.

Repeat the shape sweep from a deterministic deliberately desynchronized carry.
Report the fraction of steps containing any truncation, mean truncations per
step, and full-batch fallback fraction so a synchronized opening cannot hide
the real cost of truncation bootstrap.

### Exit gate

- The collector is bit-reproducible for a fixed seed.
- Correctness matches the reference loop.
- A batch/sequence configuration is selected from measured 3090 throughput,
  including deliberately desynchronized truncation pressure, not guesswork.

### Completion record — 2026-08-03

The complete contract and evidence are recorded in `docs/stage5.md`. Stage 5
adds `training.collector` version 2: one jitted `vmap`-over-games,
`lax.scan`-over-time self-play chunk carrying the physical state, both wire
frames and observed memories, per-game RNG, per-episode D4 assignment, and
episode metadata entirely on device. Its time-major history stores the exact
canonical policy action, separate inverse-D4 engine action, exact joint
behavior log-probability, rewards, both critic heads, bootstrap values, and
separate termination/truncation/reset flags. The per-turn RNG split is fixed as
next carry, reset-symmetry candidate, and two seat action keys. D4 stays fixed
within an episode and is resampled only after reset.

The auto-reset boundary is pinned. True terminations bootstrap zero. A
truncation separately observes `TimeStep.last_state`, updates the old episode's
memories, and evaluates the critic there, while the next carry independently
initializes memory from the reset frame. Ordinary transitions use shifted
current values and one final-tail evaluation. Between one and 32 truncations
are compacted into a static 32-lane critic batch; counts above capacity use a
correctness-preserving full-batch fallback. Both paths match the independent
reference exactly. The dead per-lane fresh-memory conditional is gone; one
vectorized fresh candidate plus `reset_or_update` preserves exact reset and
ongoing semantics.

Dynamic spatial D4 now uses precomputed output-to-input gathers rather than
`vmap(lax.switch)`, and dynamic actions gather transformed coordinates and
directions directly. A representative batched four-plane jaxpr changed from
12 `rev`, four `transpose`, and nine `select_n` operations to zero of each
and two gathers. Static/dynamic transform and inverse tests remain exact.
Actor routing is explicit: `shared` applies one tree to both seats and
`per_seat` consumes a leading two-seat parameter axis, giving Stage 10 a
homogeneous opponent-group hook without per-lane weight replication.

Snapshot version 2 preserves the complete continuation without re-observing
or aging the saved frame and binds it to the exact reset-pool SHA-256 plus
environment/rules signature. Portable format version 1 adds checksummed named
raw leaves and a versioned JSON manifest without pickle; `save_snapshot`
writes by fsync plus atomic replace, and `load_snapshot` works across real
process boundaries before fail-closed `resume`. Host-boundary
`select_collector_lanes`, `snapshot_lanes`, `replace_collector_lanes`, and
`inject_snapshot_lanes` preserve full physical, observation, memory, RNG, D4,
and episode context for the Stage 8/9 reservoirs.

The CPU gates now create a real size-32 competition pool covering every ordered
18..21 dimension pair twice and execute the collector on it. Another gate runs
the public actor and critic together for two environments and two scan steps,
checks finiteness and legality, and independently re-scores a stored action.
Negative tests cover collector-state shapes/types/dtypes/D4 range, pool shape
and size, environment-signature normalization, collector/environment pool
mismatch, persistence corruption and versions, actor routing, and lane
injection. The jitted scan still matches the independent Python oracle and
contains no host callback.

The current synchronized and deliberately desynchronized RTX 3090 sweeps
covered every batch 512, 1,024, 2,048, 4,096, and 8,192 at lengths 32, 64,
and 128. The same 4,096x128, 8,192x64, and 8,192x128 cells OOMed at logical
history sizes 14.543, 14.543, and 29.086 GiB. The selected configuration
remains 1,024x64. Its synchronized three-sample median is 13,453.832 steps/s.
A deterministic horizon-400 carry with 20% truncation exposure produced
50% any-truncation steps, 0.640625 mean truncations per step, no full fallback,
and a three-sample median 13,376.641 steps/s at a 2.699-GiB peak, only 0.57%
below synchronized. The prior 13,582 figure came from the synchronized
pre-follow-up collector and is retained only as historical baseline evidence.

Current component rates are 4,920,170 raw environment steps/s, 435,215 for
wire/memory plus the frozen three 42-round distance fields, 385,831 for all
actor features, 22,241 for the actor-policy path, 34,415 for the critic path,
24,158 for isolated two-seat actor forward, and 35,446 for isolated two-seat
critic forward. Verification passed `make test-stage5` (156 tests in 143.33s),
`make test-focused` (252 tests in 174.73s), and `make test` (340 tests in
211.02s); `git diff --check` was clean. All Stage 5 exit gates pass. No earlier
wire, memory, actor, action, or critic ABI changed.

---

## Stage 6 — PPO learner and checkpointing

### Objective

Train the hierarchical actor and asymmetric critic stably from collected
trajectories.

### Deliverables

- Correct GAE over terminated, truncated, and continuation boundaries, with a
  long-horizon default `gamma = 0.999`.
- Normalize advantages exactly once over the full `T x B x 2` collected
  training batch, before shuffling; reuse those values for every epoch.
- PPO clipped policy objective using exact hierarchical behavior log-probs.
- Centralized critic loss and optional clipped value loss.
- Separate entropy coefficients for type, move site, and build site.
- Build probability-floor penalty applied only when a build is legal.
- Independent actor and critic gradient clips, a warmup/cosine schedule derived
  from an intended environment-step budget, mixed-precision policy, and
  float32 reductions/losses.
- Diagnostics for mean and maximum minibatch KL, weighted
  `P(build) | eligible`, eligible/selected build frequencies, and separate
  mean/max actor and critic pre-clip norms plus clipped norms.
- A bounded `collect -> update -> checkpoint -> resume` driver with mandatory
  absolute update/environment targets, production defaults, durable JSONL
  events, exact counters, update-boundary checkpoints, canonical adjacent
  sidecars plus data-inode leases for source/output/log roles, prelocked atomic
  replacements, pre/post-replace inode-alias defense, and exact-boundary retry
  on final-save interruption.
- Checkpoints containing actor, critic, optimizer, RNG, immutable initial-seed
  run provenance, curriculum state, opponent archive metadata, channel/model
  versions, the exact reset pool, and the portable collector snapshot to which
  that pool is SHA-256-bound.
- Saving and loading reject non-finite actor/critic/Adam leaves, negative Adam
  second moments, and negative optimizer/update counters.
- Use `training.collector_persistence.save_snapshot`/`load_snapshot` at the
  checkpoint boundary, then fail-closed `resume` against the pool and rules.
- Checkpoint serialization/load is exact. CPU continuation tests are bit-exact;
  separately compiled accelerator continuation permits only learner floating
  leaves at `rtol=1e-5, atol=1e-10` while chunks, diagnostics, counters, and
  collector state remain exact.

### Initial build exploration

- Initialize the eligible build-type bias near 2–3%.
- Use the penalty form, not behavior-distribution blending:

```text
L_floor = lambda * eligible * max(0, log(p_min) - log(P(build)))^2
```

- Track eligible-state frequency, weighted `P(build) | eligible`, and
  selected-build frequency separately.

### Architecture-scaling guardrail

Any actor width or depth change must report actor time, full-collector
throughput, learner-update throughput, and peak VRAM against the frozen 48x6
baseline; increasing batch alone did not improve the Stage 3 rollout harness.
Track activation and gradient statistics at initialization and during early
PPO. Initializer-only adjustments bump `INITIALIZATION_VERSION`; changes to
parameter shapes or forward operations bump `WEIGHT_ABI_VERSION`.

### Exit gate

- A short deterministic training run improves against its initialization on a
  fixed reference rollout retained from the first update; this is an
  optimization check, not a gameplay or held-out-generalization claim.
- A bounded deterministic run exercises all 16 ordered competition dimensions,
  completes multiple outer and optimizer updates, and improves fixed objective,
  critic half-MSE, and policy alignment on every fresh on-policy batch.
- Checkpoint serialization/load preserves every stored leaf exactly. CPU
  continuation is bit-exact; an independently compiled accelerator resume may
  differ only in learner floating leaves within `rtol=1e-5, atol=1e-10`.
  Chunks, diagnostics, counters, and collector continuation remain exact.
- PPO diagnostics show finite mean/max KL, entropy, clip fraction, value loss,
  conditional build probability, and separate actor/critic gradient means and
  maxima.
- Checkpoint save/load rejects invalid learner numeric state before it can
  become a continuation.
- The production driver refuses an unbounded invocation, checkpoints only at
  complete update boundaries, protects source/output/log identities with
  canonical sidecars and data-inode leases, locks and adopts each new checkpoint
  inode across atomic replacement, and retries the exact boundary if final save
  is interrupted.

### Completion record — 2026-08-03

The complete contract and evidence are recorded in
[docs/stage6.md](docs/stage6.md). Stage 6 adds boundary-aware GAE with
`gamma = 0.999`, exact once-per-full-`T x B x 2` advantage normalization, and
a lazy-input PPO learner that rescores the collector's canonical D4 action.
BF16 compute retains float32 masters/reductions/losses; actor and critic clips
are independent; and the cosine horizon derives from the intended environment
budget (390,625 optimizer steps for 100 million production transitions).

The bounded JSONL training driver owns the complete collect-update-checkpoint
loop, preserves immutable initial-seed lineage in every checkpoint, and
separates outer-update, optimizer-step, and exact logical environment-step
counters. Source, output, and log roles use canonical adjacent sidecars plus
data-inode leases, so differently named hardlinks conflict. Each fully fsynced
checkpoint inode is locked before atomic replacement and adopted before the
old lease is released. Pre-replace source/output and committed output identities
are protected before any log write. A `KeyboardInterrupt` during or just after
final replacement retains the published lease and retries the same exact
boundary. The strengthened default smoke covers all 16
ordered 18..21 dimensions and reaches 3 outer updates, 6 optimizer steps, and
192 environment steps. Its per-update objective decreases are
`4.484e-5 / 4.736e-5 / 5.149e-5`; value half-MSE decreases are
`2.274e-6 / 2.784e-6 / 1.817e-6`; and policy alignments are
`4.323e-5 / 4.469e-5 / 4.934e-5`. On the fixed first-rollout reference, the
objective falls from `-0.0010397331789135933` at initialization to
`-0.0011178955901414156` after update three. The 7,037,849-byte checkpoint
reload and parallel replay are exact.

Atomic checkpoints validate immutable run provenance, the exact reset pool,
portable collector snapshot, every behavioral ABI, and rule binding. Save and
load also reject non-finite model/Adam state, negative Adam second moments, and
negative optimizer/update counters. Serialization/load and CPU continuation are
exact. Only learner floating leaves after a separately compiled accelerator
update receive the bounded `rtol=1e-5, atol=1e-10` allowance; chunks,
diagnostics, counters, and collector state stay exact. The final RTX 3090
measurements reach 4,333.091 full-loop environment steps/s at
0.274 GiB peak for the representative 64x8 run and 2,030.233 steps/s at
6.102 GiB peak for the one-sample production 1,024x64 run; all diagnostics are
finite. The Stage 3 actor golden is unchanged; no prior ABI, parameter shape,
forward architecture, or deployment contract changed. Final verification passes
148 Stage 6 tests, 81 CUDA learner/driver tests, 400 focused tests, and 488 full
tests; the standalone multi-update smoke and `git diff --check` also pass.
Stage 6 is complete and the Stage 7 handoff is unblocked.

---

## Stage 7 — Opening curriculum and potential-based shaping

### Objective

Perfect reusable early expansion behavior without creating an opening book or
changing the final win/loss objective.

### Deliverables

- A shared simulator-side `ever_contact`/contact-turn event: either player has
  observed the other.
- A time- and contact-dependent zero-sum potential:

```text
Phi_i(s,t) = w(t, shared_contact) * alpha
             * (land_i - land_j) / playable_cells
r'_i       = r_i + gamma * Phi_i(s',t+1) - Phi_i(s,t)
Phi_j      = -Phi_i
```

- Smooth time decay, with contact accelerating the shared decay.
- Opening-only 80–100 turn episodes with a distinct opening score and distinct
  auxiliary-value head.
- A curriculum schedule that transitions from opening-heavy batches to full
  games and eventually keeps only low-strength PBRS.

### Tests and metrics

- Per-step shaped rewards are zero-sum.
- Discounted shaped returns telescope to the intended boundary term.
- Both players use the same contact event and weight.
- Opening/full-game phase changes do not reuse a miscalibrated value target.
- Track land at turns 25/50/75/100, new cells per move, pass rate, reinforcement
  loops, and expansion performance over topology buckets.

### Exit gate

- The actor materially exceeds bundled expansion baselines on held-out openings
  across all dimensions and D4 orientations.
- Full-game fine-tuning does not catastrophically erase opening performance.

### Implementation record — 2026-08-04

The hardened Stage 7 implementation is recorded in `docs/stage7.md`. It
includes shared contact state, smooth contact-accelerated zero-sum PBRS,
per-episode 80–100 turn opening assignments and frozen shaping strength,
distinct opening scores and critic targets, schedule/checkpoint persistence,
compact log-gated training metrics, and a clustered held-out dimension×D4
evaluator with Student-t intervals, an eight-board-per-bucket minimum, and a
declared retention tolerance. Retention references must share immutable run,
PPO, and curriculum lineage and have a strictly earlier environment counter.
The enabled-curriculum compiled/reference oracle is covered, the frozen
Stage 5/6 action-key streams are pinned, and the bundled-expander mirror
matches its Python implementation over 4,000 deterministic random frames.
`make test-stage7` passes 210 tests, `make stage7-smoke` passes, and the full
repository passes 539 tests.

The enabled initial-curriculum RTX 3090 measurement at the production
1,024×64 shape reaches 29,082.615 collector environment steps/s, 2,038.192
full-loop environment steps/s, and a 6.106-GiB peak. Relative to the frozen
Stage 6 row, those are +0.20%, +0.39%, and +3.46 MiB respectively; all
diagnostics are finite.

No trained checkpoint or held-out/fine-tuning report has yet demonstrated
either gameplay exit gate. Stage 7 remains in progress; this is an
implementation record, not a completion record.

---

## Stage 8 — Build-opportunity curriculum

### Objective

Ensure the actor sees enough genuine affordable-build decisions to learn when
and where castles are valuable without rewarding castle spam.

### Deliverables

- A continuation reservoir containing genuine rollout states with at least one
  legal build, including both actors' memories and rollout context. Extract
  qualifying lanes between chunks with `snapshot_lanes`, persist them with
  `save_snapshot`, and mix them back with `inject_snapshot_lanes`; do not
  reconstruct partial contexts leaf by leaf.
- Optional temporary funneling policies used only to seed the first reservoir.
- A training mixture that initially devotes roughly 10–20% of batches to build
  opportunities and decays as natural eligibility rises.
- Build-specific diagnostics:
  - eligible states;
  - build type probability;
  - selected and successfully executed builds;
  - cost and post-build army;
  - survival/capture time;
  - production accumulated;
  - outcome conditioned on build timing and site features.

Do not add a permanent direct reward for constructing a castle. Let PPO learn
the strategic value from outcomes, aided by the exploration floor and state
coverage.

### Tests

- Every continuation is reachable from a real competition trajectory.
- Lane selection and injection preserve exact physical state, both
  observations/memories, RNG, per-episode D4, and episode metadata while
  leaving untargeted lanes unchanged.
- Snapshot memory resumes without double-observation or fog-age drift.
- Build actions exactly match engine pricing and pre-move resolution.
- The floor does not apply when build is unavailable.
- Site entropy and type entropy are logged independently.

### Exit gate

- Eligible build states no longer have collapsed near-zero build probability.
- The policy builds selectively rather than at every affordable opportunity.
- A held-out full-game evaluation beats or matches a no-build ablation with
  confidence intervals reported.

Paired counterfactual build rollouts are deliberately deferred until after v1.
When added, regenerate their current-policy targets continuously and keep the
auxiliary loss modest.

### Implementation record (2026-08-04)

The hardened Stage 8 implementation is recorded in `docs/stage8.md`. It adds a
deterministic Algorithm-R reservoir of exact full-lane collector snapshots, a
discarded seed-only opportunity funnel, shortfall-based 15% mixture injection,
atomic checkpoint persistence, and a cross-chunk build lifecycle tracker.
The engine predicate owns resolution and lifecycle attribution while the exact
feature-derived policy mask owns opportunity eligibility; Stage 2 parity tests
and the host safety check bind the two. Injection now reports occupied
lifecycle slots it necessarily discards and checkpoints the cumulative count.
Compact training diagnostics cover eligibility, probability,
selection/execution, cost/remainder, capture/survival, production, outcome,
and independent timing/site conditioning; type and site entropies remain
separate. No direct construction reward was added.

Acceptance coverage reaches opportunities through real collector trajectories,
and now runs the default 160-turn funnel across a real 16-board competition
pool containing every ordered 18–21 dimension. It pins exact whole-context
selection/injection and untargeted lanes, verifies snapshot memory continuation
without a second observation, exercises exact pricing/resolution and
unavailable-build floor behavior, checks deterministic reservoir continuation
and streamed checkpoint saving, and validates the no-build counterfactual
mask. The held-out evaluator covers every competition dimension, D4 selector,
and seat assignment with board-clustered Student-t intervals, explicit score
composition, and noncollapse/selectivity/noninferiority gates.

The production RTX 3090 benchmark at 1,024×64 with a capacity-full reservoir
measures 17,213.6 collector-plus-reservoir environment steps/s, 1,936.168
full-loop environment steps/s, and an 8.339-GiB allocator high-water mark. The
4,096-lane raw array payload is 124,030,976 bytes (30,281 per lane); checkpoint
saving hashes and embeds it incrementally. Full-loop throughput is 5.01% below
the frozen Stage 7 row. The deterministic Stage 8 reservoir/build smoke also
passes. The final implementation worktree passes all 592 repository tests in
485.97 seconds.

No trained Stage 8 checkpoint or held-out report exists in this worktree.
Stage 8 therefore remains in progress at the gameplay exit gate; this is an
implementation record, not a gameplay-completion claim. Stage 7's gameplay
gates also remain open, so these two stages are explicitly stacked as
implementation-complete but gameplay-pending work.

---

## Stage 9 — Deathtouch curriculum and tactical resolver

### Objective

Learn the turn-800 perimeter-control regime and guarantee exact handling of
immediate tactical cases at deployment.

### Learned-policy deliverables

- Continuous signed countdown and active flag through FiLM.
- Discovered-enemy-general distance plane.
- Immediate `army >= 2` touch-source planes.
- Own- and discovered-enemy-general geodesic distance planes plus visible
  threat-source and source-sampled proximity planes; relative reach/control
  remains implicit in the paired distances rather than a dedicated plane.
- A continuation reservoir concentrated around turns 750–850, sourced from
  genuine trajectories and mixed with ordinary full games through the same
  host-boundary `snapshot_lanes`/`inject_snapshot_lanes` contract as Stage 8.
- Metrics split into pre-750, inclusive 750–850 transition, and post-850
  regimes, centered on the turn-800 rule boundary.

### Exact tactical layer

Implement a JAX/Python oracle first and port it to C++ later. Enumerate locally
known joint tactical actions and rank own actions by worst-case outcome:

```text
forced win > survive with game continuing > forced draw > forced loss
```

Do not implement unconditional "always touch." A touch is preferred when it
secures the best available outcome, but a third-cell forced defense may turn a
mutual-touch draw into survival. The layer must account for:

- touch validity independent of defending-general army;
- chase-before-touch defense;
- source capture versus source left with at least two armies;
- head-on general defense and exact army/seat tie;
- both touch on one tick yielding a draw;
- mutual general capture yielding a draw before and after turn 800;
- build actions being rewritten to passes before deathtouch evaluation.

### Tests

- Mirror every existing `tests/test_deathtouch.py` and move-order edge case at
  the tactical-layer boundary.
- Add turn-799/turn-800 pairs.
- Exhaustively enumerate small local army configurations and compare tactical
  predictions with the engine transition.
- Run deterministic randomized differential fuzz on generated competition
  topologies and exact-legal joint actions.
- Verify both seats in exact ties.
- Verify the rule layer never emits an illegal action.

### Exit gate

- Zero winner/done/outcome mismatches against the engine on both the declared
  54-state bounded-local suite and at least 10,000 seeded exact-legal joints on
  generated competition boards.
- The trained policy plus resolver substantially outperforms the policy-only
  ablation on held-out 750–900 continuations.

### Implementation record (2026-08-04)

The hardened Stage 9 implementation is documented in `docs/stage9.md`. The
learned-policy side reuses the Stage 2 countdown, active flag, discovered
general, touch-source, and geodesic planes without changing wire, memory,
channel, scalar, action, weight, actor-shape, critic, or PPO ABIs. A
deterministic, full-lane Algorithm-R reservoir now captures genuine full-game
continuations at inclusive pre-action turns 750–850. It is mixed before the
retained Stage 8 build source through the existing collector snapshot/injection
boundary, with selected turn-window lanes protected from build replacement.
The bounded pass-policy seed captures exactly its requested lane count and is
tracked as a checkpointed bootstrap prefix. Genuine learned-policy
continuations retire that prefix deterministically before normal append or
Algorithm-R replacement, and mixture metrics expose the remaining count so
early transition diagnostics reveal whether bootstrap lanes still contribute.
The build and deathtouch reservoirs are independent exact dataclasses, and
shared-driver, reservoir, and checkpoint guards reject swapped stream types.
Compact rollout diagnostics report pre-750, inclusive 750–850 transition, and
post-850 action, reward, and terminal outcomes for both seats.

The format-v3 exact checkpoint persists both Stage 8 and Stage 9 reservoirs,
their deterministic counters, version bindings, streamed byte counts, and
SHA-256 digests. Strict loading rejects malformed, mismatched, or noncanonical
reservoir state. Stage 6–8 checkpoints remain valid format-v3 sessions with no
Stage 9 reservoir. The loader also accepts the exact historical format-v2
Stage 6–8 schema; loading and resaving produce canonical format 3, while
v2/v3 hybrids and Stage 9 metadata in v2 fail closed. Tactical manifest
versioning comes from a constant-only module, so checkpoint import no longer
loads the JAX tactical implementation.

The new JAX/Python tactical oracle performs bounded, locally known, one-tick
minimax with the required ordering `win > continue > draw > loss`. It handles
touch validity, chase/source survival, third-cell and head-on defense, exact
army/seat ties, simultaneous touches, mutual capture on both sides of turn 800,
and build-to-pass rewriting. It always preserves or emits a canonical legal
action. The exhaustive bounded domain is the complete product of turns
`{799, 800}` and general, touch-source, and third-cell armies `{1, 2, 4}`:
54 local states and all 1,283 valid joint resolver-candidate pairs have zero
engine mismatches. Focused boundary tests also mirror the existing deathtouch,
move-order, invalid-move, ordinary-capture, build, and mutual-capture edges.
A separate opponent-completeness test crosses every exact-legal actor action
with every exact-legal opponent action for both seats on the 54-state domain:
all 78,960 composed-engine pairs prove that restricting the opponent to the
bounded response set preserves the exhaustive worst outcome for every actor
fallback.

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

The held-out evaluator deterministically scans bounded, ascending candidate
seeds per ordered dimension for exact turn-750 continuations, audits training
seed skips and early-terminal rejections, and requires every qualifying quota
to fill. It reuses each full state/wire/memory context across all D4
orientations and both resolver-seat assignments, compares one-checkpoint
resolver play with its policy-only ablation through exact turn 900, and applies
a board-clustered 95% Student-t lower-confidence gate above a margin of at
least 0.05. Weaker margins, changed horizons, and the quick profile are
explicitly gate-ineligible.

Integration coverage also advances the default Stage 9 seed funnel on all 16
competition dimensions and checks that physical state, both wire turns, and
episode counters land exactly at turn 750. The evaluator hot path runs a
randomly initialized actor on a real 18×21 competition state under partial
fog, observes a resolver engagement through the real `known_mask`, and verifies
that the emitted action is exact-legal.

`make test-stage9` passes all 286 Stage 9 acceptance and regression tests in
221.96 seconds, `make stage9-smoke` passes the frozen-feature, exact-reservoir,
legal-defense, and engine-parity checks, and the complete worktree passes all
730 repository tests in 564.17 seconds. No trained Stage 9 checkpoint or
held-out gameplay report exists in this worktree, so policy competence and the
resolver-versus-policy-only performance gate are not claimed. Stage 9 remains
in progress at that gameplay exit gate.

#### Operational amendment — 2026-08-05

The Stage 7, 8, and 9 training entry points are strict siblings: their driver
requires an exact checkpoint curriculum stage, and the curriculum factory is
used only when creating a new session. Sequentially invoking those siblings
therefore neither transfers weights nor upgrades curriculum metadata. V1
production training now starts through `scripts/stage9_bootstrap_train.py`.
That direct Stage 9 wrapper composes the build and deathtouch reservoirs with
the canonical Stage 7 opening schedule: base assignment probability 0.90
through 20 million environment steps, decay to zero over the following 60
million, and PBRS 1.0 to 0.10. Its resume-lineage validator accepts only that
exact integrated curriculum and rejects mature Stage 9 or Stage 7/8 metadata.
Both phases explicitly bind the cosine learning-rate decay horizon to the full
100-million-step budget.
Operators retain an opening-phase checkpoint from the integrated run, then
resume the same Stage 9 lineage to the final target; the early checkpoint is
the Stage 7 retention reference, while the final checkpoint also satisfies
the Stage 8 build-config and Stage 9 deathtouch-config evaluator boundaries.
The mature zero-opening `stage9_train.py` remains available for explicit
standalone use.

---

## Stage 10 — Opponent population, hard-state mining, and promotion

### Objective

Avoid self-play cycles and make each promoted actor robust beyond its latest
mirror opponent.

### Initial opponent mixture

- Approximately 65% latest self.
- Approximately 25% historical checkpoints, prioritized by current matchup
  win rate or PFSP-style difficulty.
- Approximately 10% scripted/reference opponents.

Opponent mixture is independent of the episode-source mixture. For efficient
JAX execution, group environments by opponent weights and seat assignment
rather than requiring a different parameter set for every environment.
Latest-self groups use `actor_params_mode="shared"`; historical-network
groups stack learner/opponent trees on the leading seat axis and use
`actor_params_mode="per_seat"`. Seat-swapped groups reverse that axis.
Scripted/reference policies remain separate homogeneous groups or policy
adapters.

### Deliverables

- An archive of at least 8–16 champion/exploiter checkpoints.
- A matchup matrix with win/loss/draw and both seats.
- Hard-seed and failure-continuation reservoirs using the Stage 5 full-context
  lane snapshot/injection APIs.
- Candidate promotion gates against latest self, archive, scripts, and a frozen
  held-out seed set.
- Optional frozen-champion best-response exploiter runs after the stable v1
  loop exists.

### Exit gate

- A candidate cannot be promoted solely by beating the latest policy.
- No material regression against any protected baseline without an explicit
  decision.
- Promotion reports confidence intervals and seat-specific performance.

### Implementation record (2026-08-05)

Stage 10 now has a versioned, executable implementation while remaining open
at its real-gameplay exit gate. `training.opponent_population` supplies the
immutable 1–16-entry archive, exact actor/checkpoint provenance, Hamilton
allocation, PFSP, balanced seat assignment, and homogeneous group plan. The
plan stays fixed for exact continuation between explicit checkpointed PFSP
boundaries. Completed non-opening historical games accumulate as pending
W/L/D inside every run; at the absolute configured interval those counts merge
into the matchup matrix and deterministically re-plan the historical lanes.
The boundary forces an atomic checkpoint and executable refresh, and resumes
retain both the pending counts and schedule exactly.

`training.population_collector` executes shared latest-self, per-seat archived,
and wire-only scripted groups and reassembles exact global lane order. Its
validation now checks actor tree structure, leaf shape, and dtype at the actual
inputs rather than relying on a tautological post-stack dimension test. Update
telemetry isolates grouped collection time and records invocation and lane-size
signatures, so the first real GPU run can determine whether versioned padded
groups are warranted without weakening exact-continuation semantics first.
Script policy version 2 makes the Stage 10 `expander` action-equivalent to the
Stage 7/competition row-major implementation, including rounded integer-army
decode and exact tie/fallback order. The production default replaces random
with the repository's wire-only BFS Hunter and city-banking Harvester, while
random/pass remain diagnostic routes.

The original Stage 6–9 PPO format and two-argument update entrypoint remain
unchanged. A separately versioned Stage 10 entrypoint masks every actor-side
loss, normalization, regularizer, and diagnostic while retaining both seats
for centralized-critic learning. `training.hard_state_reservoir` adds exact,
provenance-bearing Algorithm R hard-seed and failure-continuation streams with
protected source mixing and explicit assignment-rebinding counters. Each update
now validates/resumes those streams once, reuses the prepared state for mixing
and mining, materializes only accepted Algorithm-R replacements, and reduces
rollout-start equality on device before a compact host transfer.

`training.stage10_checkpoint` wraps the unchanged format-3 base checkpoint in
an atomic version-2 exact-resume envelope binding the runtime schema, archive,
fixed plan, scripts, committed and pending statistics, re-plan schedule,
hard-state configuration, counters, provenance, and optional snapshots.
External actors remain immutable dependencies and are fully revalidated at
trust boundaries. `training.stage10_training` requires an exact Stage 9 base,
fingerprints the complete runtime session, and rejects cross-session executable
reuse.

The lineage can grow its archive without reinitializing. An explicit strict
rebind requires every old entry to remain identical, authenticates one or more
new entries, preserves all four reservoirs, both matchup-stat streams, and the
absolute PFSP clock, cold-starts the new IDs, and publishes a rebound checkpoint
before further training. Removal/replacement remains fail-closed because stored
reservoir provenance may name an old opponent; monotonic growth is supported up
to the configured capacity, while eviction requires a future versioned
provenance migration or a new lineage.

`scripts/stage10_train.py`, `scripts/stage10_evaluate.py`, and
`scripts/stage10_archive.py` provide bounded training, deterministic both-seat
full-game evidence, and alias/race-safe archive mutation. The trainer exposes
every mixture and hard-state setting plus an optional frozen-champion exploiter
profile; `add-exploiter` accepts that Stage 10 envelope, validates its bound
archive, and exports its embedded canonical base before publication.

Production evaluation runner version 2 JIT-batches all frozen boards and both
seat orientations for one policy pairing, freezes completed lanes, and reports
device-accumulated legality failures after one compact transfer. A production
promotion now requires at least 32 independent boards per seat, with 32–64
recommended, as well as at least eight archive opponents and nonempty
training/hard-mining seed evidence. Champion insertion reconstructs and
validates the canonical report, verifies exact runner and candidate provenance,
and exports the embedded base checkpoint before immutable publication.
Training binds source bytes through the locked inode, checks their digest
around deserialization, and atomically refuses a late first output unless
in-place or explicit overwrite authority exists.
PFSP boundary refresh retains the existing collector/PPO callable identities
and compilation caches while updating plan, archive, and runtime bindings; only
new group lane shapes compile lazily. Promotion evidence remains greedy and
identity-symmetry deterministic, so its confidence interval is over independent
boards rather than repeated orientations.
The detailed frozen contract and operating commands are recorded in
`docs/stage10.md`.

`make test-stage10` passes all 153 Stage 10 tests in 141.45 seconds, the full
repository passes all 883 tests in 704.78 seconds, and `make stage10-smoke`
passes its explicitly synthetic contract checks. This worktree still contains
no trained Stage 7–10 policy, no real 8–16-entry archive, and no held-out
full-profile promotion report. Those missing gameplay artifacts are not
synthesized or claimed, so Stage 10 remains in progress.

---

## Stage 11 — Export and C++ inference target

### Objective

Produce a self-contained CPU agent whose decisions match JAX and which obeys
the arena protocol and deadline.

### Target layout

Create a dedicated C++ target, separate from the Python starter, for example:

```text
competition/agents/my_bot_cpp/
  main.cpp
  agent.hpp
  memory.hpp
  features.hpp
  model.hpp
  tactical.hpp
  weights.bin or generated_weights.hpp
  build.sh
  run.sh
```

### Deliverables

- C++ wire parser using only the handshake and per-turn integer frames.
- The identical memory automaton and feature ordering.
- Dense-convolution inference, FiLM, global broadcast, hierarchical heads,
  finite masks, and action decode.
- The deathtouch/mutual-capture tactical layer.
- A versioned export format with shape, channel, scalar, model, and checksum
  metadata.
- Float32 inference first; optimize or quantize only after parity is established.
- Weight loading and checksum validation before the first action, with a safe
  legal heuristic fallback rather than a crash if loading fails.
- Optional eight-way D4 ensemble. Average inverse-transformed conditional
  log-probabilities and type log-probabilities separately.
- No stdout output except exactly one action line per observation; diagnostics
  go to stderr or are disabled.

### Parity tests

- Replay recorded wire frames through JAX and C++ memory/features.
- Compare every feature plane and scalar.
- Compare each layer or selected intermediate tensors on a fixed fixture.
- Compare type, move, and build log-probabilities within a frozen tolerance.
- Require identical final actions outside declared near-tie tolerance.
- Compare tactical overrides exactly.
- Test 18x18 through 21x21 rectangles and all D4 transforms.
- Before parity acceptance, add a competition-sized contact-phase trajectory
  that makes both `known_castles` and `enemy_general` nonzero; Stage 1's
  realistic aging trajectory deliberately does not cover those discoveries.

### Performance tests

- Build with the exact arena compiler/flags from a clean copy.
- Pin to one CPU core if the arena does so.
- Measure median, p95, p99, and maximum latency over realistic 1200-turn frame
  sequences.
- Measure both one-pass and eight-way ensemble modes.
- Include wire parsing, memory, features, inference, tactical checks, and flush
  in the latency measurement.
- Keep the ensemble only if the full path remains comfortably below the
  verified deadline.
- Add a submission-fidelity harness: unlike local `matchup.py`, it must enforce
  the first/later response deadlines, malformed/stale-line behavior, fault
  counting, crash handling, and exactly-one-reply-per-frame semantics.

### Exit gate

- Clean C++17 build with no Python/JAX/runtime-library dependency.
- JAX/C++ golden parity passes.
- Zero protocol failures, hangs, NaNs, or illegal actions in stress matches.
- Full-path p99 latency has explicit safety margin under the arena deadline.

### Implementation record (2026-08-05)

Stage 11 is in progress. `training.actor_export` and
`scripts/stage11_export.py` define an atomic, version-1 little-endian
float32 actor binary. Its fixed header binds every deployment ABI and model
dimension, its named tensor records follow the canonical actor manifest, and a
trailing SHA-256 authenticates all preceding bytes. The strict Python reader
rejects metadata, order, shape, dtype, count, finite-value, length, and digest
drift. Canonical base checkpoints are the production source; deterministic
initialized fixture export is explicitly testing-only.

`training.deployment` freezes the non-privileged tactical adapter: current
wire frame, exact dimensions, persistent memory, and handshake seat are its
only inputs. Unknown cells are neutral with zero armies, the enemy general is
available only after discovery, and bottom/right padding is impassable.
`competition.submission_fidelity` separately enforces first/later reply
deadlines, exact five-int32 grammar, stale-debt/extra/malformed/missing-line
faults, deadline-bounded nonblocking pipe I/O, crash and fault-limit forfeits,
and one reply per observation without claiming to replace engine legality
checks.

The C++ core currently supplies the 21×21 memory automaton, all 31 feature
planes and 16 scalars, finite masks and D4 transforms, strict authenticated
weight loading, float32 dense-convolution/FiLM/global-broadcast inference,
hierarchical heads, separately averaged inverse-transformed D4 conditional
log-probabilities, and the wire-only Stage 9 tactical layer. The standalone
entry point parses bounded handshake/frame integers, emits canonical pass for
a malformed recoverable frame, and flushes exactly one action line per frame.
Missing/corrupt weights, non-finite inference, or illegal decoded/tactical
actions fall back to a row-major legal wire heuristic, with diagnostics
confined to stderr. An EMA deadline guard degrades expensive inference to that
heuristic while retaining the tactical resolver and periodically probing for
recovery. `run.sh` self-builds a missing binary. `build.sh` uses portable `-O3`
without `-march` and deliberately omits `-Werror`; clean-copy CI adds `-Werror`
without making compiler-specific intake warnings fatal.

The convolution path packs output-contiguous weights, caches layer references,
reuses residual buffers, and runtime-dispatches AVX2/FMA only when supported;
the portable scalar path remains parity-tested. Eight-way D4 is now the shipping
default, with exact runtime choices `{1,2,4,8}`. `parity.cpp` exposes Stage 1
memory replay, intermediate/log-probability/action dumps, and versioned tactical
resolver and outcome batch modes. Those batches carry the Stage 9 exhaustive
domains and fuzz samples across the actual C++ boundary.

`scripts/stage11_benchmark.py` provides separate quiet and turn-800 engaged
full-stdio workloads, verifies real C++ engagement/override counts, reports
build eligibility honestly, and disables/reports the runtime guard during raw
timing. `scripts/stage11_closed_loop.py` applies deployed subprocess actions to
the live engine against the tracked expander and in focused build/contact
positions. `make test-stage11` and `make bench-stage11` expose the current
contracts; detailed commands and open gates are in `docs/stage11.md`.

`make test-stage11` passes all 128 tests in 99.94 seconds, and the full
repository passes all 1,011 tests in 802.63 seconds. A source-only clean copy
builds the production and parity binaries under local g++ 13.3 with the
strict C++17 warning set plus `-Werror`, and its dynamic closure contains no
Python/JAX/ML runtime. C++ memory replay matches all 6 Stage 1 scenarios and
180 frames, including the 123-frame 18×21 contact trajectory that makes both
persistent discovery fields nonzero. The all-56-tensor nonzero fixture passes
all 16 dimension pairs from 18×18 through 21×21, all D4 views, exact
memory/features/scalars/masks/actions/tactical metadata, and selected
intermediate/head/log-probability comparisons. Frozen absolute tolerances are
`3e-7` for features, `5e-6` for intermediates, and `3e-6` for heads and
log-probabilities. A seat-1 19×20 trajectory adds all 64 memory ages 0..63,
refogged owner/army, remembered castle/general, and exact 64/64 network-action
agreement; its aged eight-way subset is 18/18. The declared near-tie tolerance
is `1e-5` on the complete hierarchical score, and no observed action uses it.

The C++ tactical resolver passes 464 action/metadata cases. Its predictor passes
92,532 joints: 1,283 bounded pairs, 78,960 opponent-completeness pairs, all
12,288 Stage 9 seeded fuzz joints, and the preserved negative-index wrap case.
The build-biased production probe emits 2/2 legal builds through the benchmark
harness. An eight-way 64-turn closed-loop fixture match records 14 causally
state-changing moves and zero faults, illegal actions, forfeits, or noncanonical
passes; the focused C++ tactical action exactly matches the Python oracle and
wins the real turn-800 transition.

On one pinned core, all 1/2/4/8-way fixture modes replayed 1,200 contiguous
18×21 frames with zero faults and zero illegal actions. Their steady p99 values
were 6.753/9.815/17.296/25.889 ms. Shipping eight-way had a 25.233 ms median,
25.607 ms p95, and 33.163 ms maximum, leaving 124.111 ms of p99 margin below
the 150 ms deadline. The separate six-frame workload records five post-discovery
C++ tactical engagements and five overrides; eight-way engaged p99 was
25.459 ms. The quiet fixture still emits zero builds despite 551 eligible
frames, so the dedicated build-biased and closed-loop probes carry build
execution evidence rather than overstating the latency replay.

No trained actor or deployment weights exist in this worktree. Exact g++ 12.2
arena-image verification and retained full-game stress for the eventual trained
champion also remain unrecorded. Those gaps keep the Stage 11 exit gate open;
the implemented contracts, fixture parity, tactical differential, aged-memory
trajectory, local clean build, protocol/build/closed-loop legality evidence,
and eight-way local latency gate are complete. Full commands and evidence are
recorded in `docs/stage11.md`.

---

## Stage 12 — Held-out evaluation and submission rehearsal

### Objective

Select and package a viable v1 champion based on reproducible evidence.

### Evaluation protocol

- Use held-out seeds never used for training, curricula, hard mining, or model
  selection.
- For every seed/opponent, play the candidate as both player 0 and player 1.
- Report wins, losses, draws, average turns, seat split, map dimensions, and
  bootstrap/Wilson or exact binomial confidence intervals as appropriate.
- Evaluate against:
  - every bundled scripted/reference bot;
  - latest self and protected checkpoints;
  - selected exploiters/hard opponents;
  - actor ablations: no build, no tactical layer, no ensemble.
- Use fast JAX evaluation for large statistical samples, followed by a
  substantial exact C++ subprocess suite to catch export/runtime bugs.

### Submission rehearsal

- Copy only the intended submission directory to a clean temporary directory.
- Build it using the arena command and environment.
- Run complete 1200-turn games under a watchdog at the arena deadline.
- Verify executable permissions and relative paths in `build.sh`/`run.sh`.
- Confirm EOF exits cleanly and every frame is flushed exactly once.
- Confirm package/model size limits.
- Record actor checkpoint hash, exported-weight hash, source commit, feature
  version, model version, compiler, and benchmark output.

### Final v1 gate

V1 is ready to submit when:

- all correctness and parity suites pass from a clean environment;
- the C++ target builds and completes stress matches without protocol errors;
- p99 end-to-end latency has a documented safety margin;
- paired-seat held-out evaluation beats every bundled baseline plus at least
  one selected latest/protected checkpoint;
- the exact artifact to upload is frozen and checksummed.

### Implementation record — 2026-08-05

Stage 12 now has strict, versioned contracts for explicit held-out board
manifests, raw training/curriculum/hard-mining/model-selection seed evidence,
opponent categories, paired JAX/C++ game records, exact coverage, baseline
gates, and board-clustered confidence intervals. The shipping eight-way policy
and its no-build, no-tactical, and no-ensemble ablations run through the same
wire-only deployment path. The full JAX runner hashes every input and can merge
an authenticated, substantial paired-seat C++ subprocess envelope whose
candidate was rebuilt from the production allowlist in a clean temporary tree.
The final envelope reconstructs raw seed-domain evidence against the
checkpoint's immutable training seed and binds each selected C++ checkpoint
opponent to the same JAX actor export and clean-built executable/source
implementation. A separate non-parity C++ section now launches the bundled
C++, Python, and Rust expander agents through their real stdin/stdout boundary
on every held-out board in both seats. It hashes their source and runtime
members and gates only exact coverage, protocol, legality, latency, clean EOF,
and no-forfeit behavior; it does not require a synthetic matching JAX outcome.

The selected minimum-baseline suite is now distinct from the complete opponent
report. Final-policy eligibility requires exactly the five machine-known
bundled/scripted rows, every one selected, and at least one latest/protected
checkpoint in that suite. The JAX catalog bijection binds those five rows to
the shared scripted-opponent catalog exactly once. Bundled
rows require a 95% clustered-bootstrap lower bound strictly above zero (or a
stricter configured margin), while latest/protected checkpoints use a `-0.05`
floor; exploiter and hard opponents remain report-only. JAX and
checkpoint-backed C++ rows carry one aggregate hash of their ordered
joint-action trace. Detailed per-turn digests are streamed to authenticated
fresh, non-overwriting sidecars and scanned once only after aggregate hashes
differ. Packed temporary storage preserves a first-divergent-turn diagnostic without
inflating or repeatedly rebuilding the final report. Exact action agreement replaces terminal score/turn equality as
the cross-runtime gate; terminal outcomes remain reported. Bootstrap
resampling is vectorized and cached without changing the specified SplitMix64
stream. The JAX loop selects
candidate versus opponent on the Python-static seat-orientation axis, avoiding
the doubled network work of a vmapped traced conditional, and Stage 10 plus
both Stage 12 runners now import one shared fixed-board generator.

The rehearsal path deterministically packages only the intended C++ sources
and explicit actor export, safely reinspects and extracts the zip, rebuilds it,
checks permissions, relative execution, size/file limits, exactly-one reply
behavior, and clean EOF, then binds evaluation, Stage 11 benchmark, fresh arena
constraints, checkpoint/export/source/compiler provenance, and archive hashes
into one strictly reconstructed report. Live one-core, 2 GiB,
offline/CPU-only runtime attestations are required for C++ evaluation and
benchmark evidence; the full correctness suite is forced through the requested
compiler, and all evaluated, benchmarked, and rehearsed built-agent hashes must
agree. `make test-stage12` exercises these local contracts and the
same tests are included in `make test-focused`; the operational workflow and
open evidence are recorded in `docs/stage12.md`.

No trained champion checkpoint, trained export, or real held-out results exist
in this worktree. Exact g++ 12.2 and arena-image resource evidence, a clean
full-suite run in that image, retained trained-artifact full-game stress and
latency results, and the frozen upload checksum are also unrecorded. Therefore
the implementation/local gates pass, but the Stage 12 evaluation, trained
artifact, arena, and final V1 readiness gates remain open.

Two evidence meanings remain deliberately operational because the current
training artifacts do not encode exhaustive producer histories: the
curriculum/hard-mining/model-selection seed lists must be audited against the
retained logs, and latest/protected/exploiter/hard checkpoint labels must be
frozen against the retained Stage 10 archive/promotion evidence. Stage 12 binds
those supplied seeds, files, actors, sources, and binaries exactly; it cannot
infer an omitted historical seed or a mislabeled role from the checkpoint
bytes alone. V1 readiness therefore also requires retaining and reviewing that
operator audit evidence.

## Post-v1 priorities

After the first real arena result, use the external failures to prioritize:

1. Paired counterfactual build rollouts and a continuously refreshed build
   advantage auxiliary head.
2. Frozen-champion exploiters and richer PFSP sampling.
3. Hard-map topology mining and CVaR-style objectives.
4. Int8 or other inference optimization only if latency blocks a larger actor
   or the eight-way ensemble.
5. Architecture scaling based on measured CPU headroom and arena matchups.
