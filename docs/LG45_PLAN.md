# LG-45 architecture, training, and submission plan

Status: frozen v2 architecture, public-history, and single-tree checkpoint
contract. The local supervised path is suitable for bootstrap and contract
testing, but it is not a production run until the production data and native
v2 gates below pass. Exact dimensions are machine-checked by
`training/lg45/spec.py` and `configs/lg45/model.json`.

## 1. Decision and model contract

LG-45 is the stateless local-global candidate. It is preferred over XL-46 for
the first large run because actor turns remain independently shuffleable: no
KV cache, burn-in, recurrent-state reconstruction, sequence PPO, or stale
hidden state is required. Chronological trajectories are still retained so a
future temporal model can reuse the data.

The deployed actor is:

- Input: 57 public planes on a padded 21x21 board: 31 engineered planes, twoer
  coordinates, 12 own-army summaries, and 12 last-observed-enemy summaries.
  The public carry retains all 1,200 int32 deltas per player; the model sees
  exact lags 0-3 followed by signed sums over `[4,8)`, `[8,16)`, `[16,32)`,
  `[32,64)`, `[64,128)`, `[128,256)`, `[256,512)`, and `[512,1200)`.
- History: all 1,200 public values for both players' army and land, left-zero
  padded in chronological order. Army is grouped as own-then-opponent and land
  uses the same ordering, producing two 2,400-value inputs. Each is encoded by
  a `2400 -> 192 -> 512` SiLU MLP into one history token. This is deterministic
  public actor state, not learned recurrent state.
- Local encoder: width 192, four pre-norm residual blocks; each uses a 5x5
  depthwise convolution and bias-free SwiGLU pointwise expansion to 384.
- Global encoder: a learned 3x3/stride-3 projection creates 49 width-512 patch
  tokens. Two history tokens, policy/value tokens, and four learned
  belief/scratch tokens make 57 total tokens. Eleven pre-RMS Transformer
  blocks use eight heads, SwiGLU width 1792, 2-D RoPE, factorized relative
  bias, and LayerScale.
- Local decoder: contextual patches are broadcast to their nine cells, fused
  with the retained local skip, and refined by three local residual blocks.
- Policy: one move/build/pass type head; relational source-destination-
  direction scoring with separate full/half logits; a per-cell build head;
  exact legality masks. There is one semantic pass logit, not one per cell.
- Value: a public 128-bin distributional value head. A larger privileged
  critic and auxiliary belief/dynamics heads exist only during training.

The exact deployed ledger is 45,933,583 parameters. A one-byte-per-logical-
parameter rehearsal stream is 43.806 MiB; the projected packed production
payload is specified below. Worst-case dense arithmetic is 3,326,498,112
MAC/reply. One complete 11-block tree is initialized and checkpointed from the
start; active depth changes only the forward prefix:

| Active prefix in the same tree | Global blocks | Active parameters | Estimated MAC/reply |
|---|---:|---:|---:|
| Bootstrap prefix | 3 | 15,508,495 | 1,566,586,176 |
| Training/deployment prefix | 7 | 30,721,039 | 2,446,542,144 |
| Deployment-only prefix | 9 | 38,327,311 | 2,886,520,128 |
| Full candidate | 11 | 45,933,583 | 3,326,498,112 |

These are prefixes and exits from one parameter/checkpoint topology, not four
models. Run `make spec` for the full ledgers.

## 2. Training data contract

The durable unit is a chronological compact trajectory, never an expanded
57x21x21 training tensor. Each episode stores:

- canonical board/rules/seat/episode/tick identity and reset markers;
- the raw public wire frame and chosen action;
- behavior policy ID, log-probability, value, and terminal result;
- the deterministic memory/history ABI version;
- opponent action when available for a training target;
- build-legal/build-taken, first-contact, recontact, phase, deathtouch, and
  hard-draw tags;
- public early-general-security tags: opponent banking signal, first visible
  approach to the own general, minimum visible threat distance, effective
  visible attack margin, returnable friendly mass, and whether the actor
  redirects a reserve toward home;
- public long-horizon conversion tags: same-stack continuation length,
  source/destination owner class, mass collected or lost, target-discovery age,
  public attack/defense arrival ordering, and whether the actor continues,
  reroutes, splits, intercepts, or recalls.

Simulator truth is stored in a separately authenticated privileged sidecar.
The actor-input function must not accept that sidecar. Split by canonical
initial board, never by individual positions, and generate D4 transforms
online with exact direction and coordinate transformations.

The privileged sidecar also stores training targets for own-general capture
within 4/8/16/32 turns, terrain-aware hostile arrival time, attack mass after
route attrition, and friendly mass able to arrive first. Recoverability uses an
additional authenticated interval-v4 sidecar; immutable v3 scalar fields are
not reinterpreted, and v4 admission composes with rather than upgrades the
validated base-v3 production decision. The public-history identity contains
only the defender's wire history and own prior actions; episode IDs and outcome
provenance remain separate authenticated bindings. For public information set
`I`, the provider proves
`W subset I subset O` and records `L=R(O) <= R(I) <= U=R(W)`. Failed searches
normalize to lower zero/upper one, while failed inclusion proofs are hard
integrity failures. Complete-episode suffix targets use `Jlo/Jhi` with bottom
`-1`; an exact scalar exists only when the interval collapses. A temporary
ordinal head trains with negative log summed probability mass on `[Jlo,Jhi]`.
These fields are critic, auxiliary, sampling, and audit targets only. They must
never enter the public actor input, legality mask, or deployed tactical layer.
The done mask, not `winner`, defines completion; because v3 cannot faithfully
encode a terminated draw with `winner=-1`, interval-v4 promotion fails closed
on that case until a separately versioned outcome ABI represents it.

The retained BC split has 643,668 training labels: 623,911 moves, 17,988
passes, and only 1,769 builds. It is suitable for initialization and regression
tests, but it is not a production corpus for a 45M actor. Its `strong-winner`
seat policy also omits precisely the losing decisions needed to repair a
demonstrator's blind spots. Do not treat omitted losses as evidence that those
states are safe, and do not use a losing demonstrator action as a positive
target merely because its trajectory is retained.

Accordingly, any current local run over this retained split is a bootstrap and
contract test only. It can validate chronological v2 reconstruction, separated
losses, full-tree checkpoint/resume, and optimization plumbing; it cannot be
promoted or described as the production LG-45 training run.

Data gates before the main run:

- an explicit turns 40-100 early-general-security stratum containing ordinary
  expansion, opponent banking, committed rushes, interceptions, aborted
  rushes, and feints;
- recurring reserve-evacuation security strata at later production phases and
  mid/late play, rather than treating home defense as a turns 40-100 problem;
- an explicit persistent-collector/frontier-sweep stratum containing safe
  continuations, profitable collection, route attrition, interceptions,
  necessary reroutes and recalls, and both sides of base races;
- 50-200M compact actor-turns for production pretraining;
- at least 100,000 build-eligible positions and 10,000 actual builds;
- a castle-economy stratum covering first builds around turns 110-180 at
  terrain distance 6-9, build ROI, anti-castle raids, production-hub defense
  and capture, and multi-castle chains;
- explicit recontact, turns 800-1199, deathtouch, and hard-draw strata;
- immutable natural-distribution development/final sets plus separate rare
  stress sets;
- 0.5-2 TB NVMe budget, assuming roughly 0.5-2 KB compressed per actor-turn
  including privileged targets.

### Early general-security stress family

The retained public ResBot audit contains a rare but repeated failure family:
games 88624, 115097, and 129493 consolidate the turn-50 land-production bonus
into one stack and capture ResBot's lightly defended general on turns 82-86.
The Jirik/BNZ94 slice converted only 2 of 42 attempts, and nearby stacks of
similar peak size sometimes turned away or were intercepted. Therefore neither
an unconditional rush nor a fixed `army >= 17` rule belongs in the champion.
The relevant quantity is effective committed attack mass after path attrition
versus friendly mass able to intercept or return before arrival.

Create a board-disjoint generated family that:

- plays both seats and varies departure tick, terrain-aware route length,
  ownership along the route, visibility, stack size roughly 10-24, full/half
  movement, feints, turns away, and defender reserve placement;
- retains public-observation prefixes and continuation snapshots near turns
  45/55/65/75, first contact, first visible inward approach, and distances
  4/2/1 from the own general;
- counterfactually perturbs stack mass and path while holding the board prefix
  fixed, so a model cannot pass by memorizing three replay IDs or one threshold;
- labels the latest public-information defense that survives when one exists;
  use losing ResBot choices as negative or preference-pair examples, not BC
  targets;
- keeps natural games and failed/feinted rushes in the same audit so a universal
  home-reserve habit is charged for its lost expansion and initiative.

Keep the 42 observed Jirik/BNZ94 games as an immutable diagnostic suite, with
88624, 115097, and 129493 as mechanism regressions and survivors such as 88622,
108404, 115098, and 118838 as over-defense controls. Promotion statistics come
from hundreds of unseen generated boards, not from passing the named replays.

### Persistent collector/frontier-sweep stress family

The retained Kubic audit exposes a second long-horizon primitive. Across 597
reconstructed wins, Kubic's terminal stack has a median 20-turn uninterrupted
source-to-destination continuation; 75.9% last at least 15 turns, versus 17.9%
for ResBot. Only 9 of 11,792 traced steps are half-moves. Long batons usually
begin on owned territory, collect a median 18 army while moving, and in 75.4%
of wins start before the enemy general has ever been public. Treat this as a
public-belief collector and frontier sweep, not an oracle route to a hidden
coordinate.

Create a board-disjoint generated family that:

- starts with distributed friendly reserves and one movable stack, then varies
  profitable collection, low-attrition and direct routes, mountains,
  chokepoints, blockers, interception, direction changes, and general discovery;
- pairs simulator truths with the same public prefix but different plausible
  hidden-general regions, so continuation cannot depend on leaked coordinates;
- compares continue versus collect, direct versus safe route, full versus half
  move, attack versus recall, and race versus defense using continuation
  outcomes rather than the demonstrator's identity;
- uses sound Kubic winning continuations as positive examples but includes
  aborted attacks, failed races, and outward reserves that must return;
- attacks the learner with 15-30-turn collector/sweeps and trains early
  interception, cheap split blockers, reserve recall, and counter-races only
  when the public attack ETA is no worse.

Freeze 114735 and 114736 as offensive-conversion mechanisms; 140075 and 114732
as early/close-defense checks; and 118453, 139385, and 151920 as failed-base-race
controls. Keep late games as a separate stratum because the retained Kubic
sample after deathtouch is too small to diagnose a general late-game weakness.
This family is a learned policy and belief target, not an expansion of the
deployed tactical resolver.

Kubic's castle schedule is also a useful coverage target: 390 of 624 retained
games built, with median first build on turn 123 and 303 of 390 first castles
at terrain distance exactly seven. Train ROI and counterplay around that
schedule, but do not turn its clock or radius into a champion rule.

Do not destroy sequence order after LG training. It is the asset that lets a
future XL model learn temporal residuals; isolated LG embeddings cannot replace
it.

## 3. Optimization recipe

### Supervised initialization

Train type, conditional move, conditional build, and value branches
separately so rare builds are not numerically drowned by moves. Add temporary
hidden-owner/army-bin/enemy-general belief, opponent-next-action, and
next-public-observation heads. Add temporary own-general-capture-horizon,
hostile-arrival-time/effective-margin, returnable-friendly-mass,
same-stack-continuation, and attack-versus-defense-arrival heads. These learn
from the privileged sidecar or public trajectory tags but consume the same
public trunk as the actor. Start auxiliary weights modestly, normalize or log
their gradient norms, and anneal them if they compete with policy learning.

Old A9/Run3/Run4 policies may provide soft targets at the start, but distillation
weight must decay to zero. They are behavior teachers, not compatible weight
initializers. Finish supervised training with a natural-distribution
calibration pass after any rare-state oversampling. For recoverable threat
prefixes, obtain positive actions from bounded continuation search, a stronger
defender, or subsequent RL improvement; never repair a failure by cloning the
failed action sequence more heavily.

Initialize and checkpoint one complete 11-block parameter tree from the first
step. Bootstrap with `active_depth=3`; the remaining blocks are present in the
same tree but excluded from the forward pass. Move that same checkpoint through
`active_depth=7` and then `active_depth=11`, without topology conversion or
weight splicing. At each transition, zero the attention and feed-forward
LayerScale vectors only in the newly exposed blocks so the deeper prefix
initially reproduces the shallower logits, and verify that equality before
optimization. The optimizer, EMA, and exact-resume state retain the full tree
throughout. Any matched direct-depth control is a separate diagnostic using
the identical 11-block topology; it is not one of several production models
and never replaces the single candidate checkpoint lineage.

### Reinforcement learning

Use exact competition rules, sparse win/draw/loss, clipped PPO, and one epoch
initially. Sweep GAE lambda over 0.90, 0.95, and 0.98. Replicate a training-only
privileged critic, but keep a public value head and distill the critic into it.
Use EMA for every promotion decision.

Compare full-sample PPO against top-25%-absolute-normalized-advantage selection
rather than assuming the AverageJoe setting transfers. If top-k is used, select
globally, or verify that per-device selection has no material bias. Only
learner-controlled seats contribute policy loss against frozen opponents.

Promotion is based on paired games, not NLL or PPO loss. Retain immutable
snapshots and introduce a league only after cross-play demonstrates cycling or
exploitability.

Include a small, measured fraction of bank-and-rush, feint, general-pressure,
persistent collector/sweep, and anti-baton exploiter lanes during pilots. They
are curriculum opponents, not the natural opponent distribution. Track
conditional survival after first public warning, conversion after a sound
commitment, abort quality when defense wins the ETA race, ordinary paired score,
expansion cost against non-rushers, and calibration under hidden threats
separately. Promote only when the safety gain survives a natural-distribution
recalibration and does not come from permanently parking a large stack at home.

Use one frozen or scripted periodic-consolidator opponent that approximates
Kubic's expand/gather/release and castle-ring schedule, with clock jitter,
multi-front pressure, and feints so the actor cannot memorize phase numbers.

## 4. Distributed organization

Use synchronous Anakin-style SPMD on one tightly connected 4-8 GPU node:

1. Replicate the complete LG actor, privileged critic, optimizer, and EMA on
   every GPU. A 45M model does not justify parameter/model sharding.
2. Shard environment lanes and learner samples only. Co-locate the pure-JAX
   simulator, inference, rollout, GAE, and learner on each device in one
   compiled step.
3. Keep compact trajectories local; reconstruct 57-plane inputs only for
   selected learner samples. Never all-gather expanded rollout tensors.
4. Globally normalize advantages and average gradients once per optimizer
   step. All-gather only scalar advantages when an exact global top fraction is
   required.
5. Strong-scale a fixed global workload first. Do not inflate the PPO batch
   just because more GPUs are available.

Initial scaling audit, fixed at 524,288 actor-turns/update:

| GPUs | Actor-turns/GPU/update |
|---:|---:|
| 1 | 524,288 |
| 2 | 262,144 |
| 4 | 131,072 |
| 8 | 65,536 |

Require at least 80% throughput efficiency at four GPUs and 70% at eight, with
score-vs-environment-frame curves agreeing within about 5%. Beyond eight GPUs,
run independent seed/league/data/evaluation pods instead of growing one PPO
batch. An asynchronous actor-learner design is a fallback only if profiling
shows a real simulator/learner imbalance or training spans multiple nodes.

## 5. Stages, resources, and gates

GPU-day estimates are planning ranges, not purchase commitments. Measure
actor-turns/s and optimizer steps/s at each gate before reserving the next
stage.

| Stage | Work and exit gate | Compute and storage | Durable output |
|---|---|---|---|
| 0. Native v2 feasibility | Requalify the exact 45,933,583-parameter random INT8 actor and full-ring/grouped-history C++ path; benchmark the same tree at exits 7/9/11 before production training | Local RTX 3090; Ryzen 7950X; one older AVX2-only CPU; <100 GB scratch; roughly 3-7 engineering days | Frozen v2 model/export ABI, random submission ZIP, latency/RSS report |
| 1. Sequential data store | Convert retained replays; generate exact-rule games and privileged sidecars; freeze board splits | 32-64 CPU cores, 128 GB RAM, 0.5-2 TB NVMe; 1-4 GPUs if teacher labeling dominates | 1-5M-turn pilot then 50-200M-turn corpus |
| 2. Active-depth experiments | Compare patch baseline, local decoder, relational head, and auxiliaries with one full tree at active depth 3; at least three seeds for finalists | 4x H100/H200 for 1-3 days, about 4-12 GPU-days | Chosen spatial design and full-tree checkpoint at active depth 3 |
| 3. Progressive BC | Continue that checkpoint through active depths 3 -> 7 -> 11; zero newly exposed LayerScales and verify exact prefix preservation | 4x 80 GB GPUs for 1-3 days, about 4-12 GPU-days | BF16 full-tree milestones and teacher outputs |
| 4. Scaling audit | Fixed-workload 1/2/4/8-GPU run, exact resume, failure recovery | One 8-GPU NVLink/NVSwitch node, about 4-8 GPU-days | Throughput curve and selected pod size |
| 5. RL pilots | Three seeds; GAE/filter/critic controls; exact-rule anchors | 8-24 H100/H200 GPU-days | Validated objective and failure diagnostics |
| 6. Main run | Sparse self-play, EMA, immutable snapshots, held-out arenas | 8x H100/H200 for 8-16 days: 64-128 GPU-days | Main actor, critic, league snapshots, hard-state reservoir |
| 7. League, conditional | Exploiters and independent seeds only if cross-play warrants it; distill diversity | Optional 8-24 extra GPUs, 64-192 GPU-days | Diverse teachers and distilled champion |
| 8. QAT and final export | Final 10-20% with exact activation/weight semantics; native parity and arenas | 2-4 GPUs for 1-3 days; two CPU types; 1 TB active storage | Qualified INT8 actor and deterministic ZIP |

A full actor/critic optimizer checkpoint may be 1.5-3 GB. Every curriculum
stage stores the same complete 11-block parameter, optimizer, and EMA tree;
`active_depth` is checkpoint metadata and never changes leaf shapes. No
shallow model is converted, copied into, or spliced with a deeper model. Keep
two rolling exact-resume checkpoints, full-tree milestone actors, and small
actor-only league snapshots. The base plan is roughly 90-170 H100/H200-
equivalent GPU-days before an optional league. AverageJoe's 15.35M run used
16 H200-days; LG-45 has about 3.4x its inference arithmetic, so 50-60 H200-days
is only a lower bound for matching frame exposure.

## 6. Submission design

Official checked-in limits are 50 MiB ZIP, 512 MiB unpacked, 2 GiB RSS, one CPU
core, 10 s first reply, 150 ms later replies, at most 50 faults, CPU-only, and
offline. The CPU model and ISA are unpublished. Use stricter internal gates:

| Resource | Internal gate | LG-45 planning estimate |
|---|---:|---:|
| ZIP | <=48 MiB | 44.049 MiB / 46,188,272 B projected |
| Unpacked | <=64 MiB | roughly 44-48 MiB before compilation |
| Peak RSS | <=256 MiB, goal <=128 MiB | roughly 65-105 MiB; v2 remeasurement pending |
| First reply | <=2 s preferred, <=5 s hard internal | historical v1 was <0.5 s; v2 unproven |
| Later replies | p99 <=75 ms, max <=100 ms | historical v1 only; v2 is Stage 0's gate |
| Files | <=16 | about 12 |

The frozen v2 serialization projection, using the native packer's accounting
for one complete 11-block tree, is:

| Member | Bytes |
|---|---:|
| Packed q8 matrices, including alignment | 45,922,176 |
| FP16 non-matrix parameters | 79,774 |
| FP16 per-output scales | 157,452 |
| Header/version/hash allowance | 4,096 |
| Total production payload | 46,163,498 |

Holding the historical stored-source ZIP overhead constant at 24,774 bytes
projects a 46,188,272-byte archive. That leaves 6,240,528 bytes, or 5.951 MiB,
below the official 52,428,800-byte limit. Payload accounting is exact for the
frozen dimensions; source/archive overhead remains a projection until the
exact v2 submission is built reproducibly.

Freeze a versioned production v2 q8 ABI; do not extend the Run4 FP16-on-disk/
FP32-compute format or treat the random feasibility stream as an exporter.
Use per-output-channel symmetric INT8 weights, per-row dynamic activation
quantization, int32 accumulators, FP32 residual/norm/softmax/logit paths, and
runtime-ordered packed weights. Never retain or repack a full FP32 copy.

Compile generic C++17/20 without `-march=native`; runtime-dispatch VNNI, AVX2,
and portable implementations. Deep-supervise exits after global blocks 7, 9,
and 11 in the same complete parameter tree. On startup, benchmark the exact
kernels briefly and select one prefix for the entire process. The portable path
may fall back to exit 7 or a legal heuristic; it must never time out. No exit
loads a separately trained model.

### Tactical safety boundary

Port the current exact, public-state one-tick terminal resolver to C++ and keep
its actor fallback, legality, simultaneous-action, build, and deathtouch parity.
It protects immediate general captures and defenses; it is not a planning layer.

The early-rush family is a general-reachability problem several turns before an
ending. An adjacent-only resolver detects those losses after defense is forced.

If a multi-turn shield survives ablation, constrain it to public known cells and
activate it only when a visible hostile stack has arrival time within a small
configured horizon and positive effective margin over the garrison plus mass
able to arrive first. Score a bounded local set of intercept, recall, and route-
blocking actions. Unknown cells must never be treated as observed, privileged
training targets must never enter the resolver, and no fixed 17-army threshold
belongs in deployed logic.

Benchmark shield-plus-actor against actor-only for paired strength, feint cost,
and end-to-end p99 latency. If it has no robust gain, leave multi-turn safety in
the learned policy and ship only the exact terminal layer. Every path must meet
the same native reply deadline and fail closed to a legal action.

The production ZIP allowlist is expected to contain `build.sh`, `run.sh`, the
protocol/state/features/agent sources, quantized model and kernel headers,
SHA-256 code, and `weights-q8.bin`. Benchmark, inspector, parity, and packaging
tools remain in the repository but not in the upload. Store the high-entropy
weight member without assuming compression.

Final qualification order:

1. Random full-shape v2 q8 feasibility for the 45,933,583-parameter tree on
   VNNI, forced AVX2, and an older AVX2 host. Redesign before production
   training if exit 7 misses the internal gate.
2. Python/JAX execution of exact integer semantics; parity for full circular
   rings, fog-safe enemy deltas, 12 exposed summary planes per player, grouped
   army/land history, features, masks, accumulators, logits, and greedy actions
   across all dimensions and complete 1,200-turn reset trajectories.
3. Clean offline g++ 12.2 process stress: zero faults/illegal actions/crashes,
   exact child-process VmHWM, EOF and malformed-input behavior, dependency and
   network-symbol audit.
4. Paired BF16-QAT versus native-INT8 arenas. Tensor error and action agreement
   are diagnostics, not acceptance criteria.
5. General-security, long-horizon conversion, and terminal suites: exact
   resolver parity, named mechanism and over-defense/base-race controls, and
   unseen paired rush/feint/collector continuations.
6. Deterministic ZIP timestamps/order/permissions; safely extract, clean-build,
   replay, and evaluate those exact SHA-256 bytes.

Final strength needs at least 2,048 held-out paired boards/seats against the
exact-rule AverageJoe-style control and diverse frozen policies. Require the
paired 95% lower confidence bound above 50%; prefer observed score above about
53%, with no material build, late, deathtouch, recontact, opening, or early-
general-security regression and no material loss of sound long-horizon
conversion.

Include a frozen Kubic-family checkpoint as a named paired gate in both seats;
use the exact Sprint checkpoint if reproducibly available. Report natural
paired score separately from collector/base-race exploit stress.

The general-security suite is blocking, not report-only. Require zero terminal-
resolver parity errors and a positive paired 95% lower confidence bound for
survival-score improvement over actor-only on recoverable, unseen threat
prefixes. On the matched natural/feint controls, require the paired 95% lower
bound on score difference to remain above -1 percentage point. Freeze these
sets and thresholds before evaluating the candidate.

## 7. Criticism and kill criteria

This plan has several ways to fail:

- Capacity may not be the bottleneck. The prior 4.92M Run42 improved held-out
  likelihood yet failed its strength gate. If active-prefix curves from the
  same tree overlap at matched frames and compute, stop scaling.
- The full actor is 3.326B MAC. Small depthwise convolutions and token GEMMs may
  be kernel-bound; an unknown weak CPU can erase the capacity advantage.
- The retained labels are tiny and build-poor relative to 45M parameters.
  Starting the main run before fixing coverage will produce a larger imitation
  of the same mistakes.
- Active-depth curriculum can entrench the three-block prefix. Keep the
  matched full-topology control as a diagnostic and require arena evidence
  before attributing gains to progressive depth.
- A privileged critic or belief auxiliaries can optimize simulator truth while
  hurting wins. Measure downstream arena effects and leakage, not auxiliary
  accuracy alone.
- The hierarchical type gate can collapse so good conditional move/build heads
  never act. Log separate type entropy/KL, legal build opportunity rate, and
  conditional calibration.
- Pure self-play can cycle and overfit map/opponent fingerprints. Use secret
  board families, cross-play snapshots, and add a league only on evidence.
- INT8 close-logit flips change whole trajectories. QAT and native paired games
  are mandatory; FP32-on-load is not an acceptable fallback.

Hard kill criteria are: v2 exit 7 cannot meet CPU margins; the exact v2 archive
exceeds 48 MiB with incompressible weights; LG topology is not better than an
equal-parameter patch baseline; the shallow prefix is not representation-
limited; useful GPU scaling falls below the thresholds above; or native INT8 is
materially weaker than the QAT actor. A failed gate changes the design before
more compute is purchased.

## 8. Assets produced for a later XL model

LG-45 should leave chronological public trajectories, privileged sidecars,
belief/opponent/dynamics targets, hard-state reservoirs, league snapshots,
behavior distributions, global-token representations, distributed collection,
exact-resume checkpoints, and quantized native kernels.

A later XL model can attach a zero-initialized temporal residual adapter so it
first reproduces LG-45 exactly, train the adapter on sequence auxiliaries, then
jointly fine-tune. LG action distillation alone will teach XL to ignore memory;
the stored sequences and recurrent RL phase are indispensable.
