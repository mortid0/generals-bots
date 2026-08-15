# LG-45/S v3: single-line, function-preserving, staged-search engine plan

Status: v3, 2026-08-15, after the second design review. Changes from v2:
G-FORK is resolved — **no dual-res line; the LG-45 trunk and its nested exits
are the blueprint**, extended function-preservingly. Five defects from the
review are fixed: fresh-BC v3 (now function-preserving surgery), incomplete
particle states (now complete scenario states), the residual cached-logit
language (micro-policy is the only rollout policy), the critic MAC
arithmetic (params ≠ MACs for convs; critic is now early-downsampled), and
the over-claimed "exact" race solver (now a certifying bound solver). The
scalar-tier latency contradiction is removed, the missing exit-11+search
ablation is added, and G2 is decomposed so failures are diagnosable.

Days 13-14 remain untouchable buffer.

---

## 0. Deliverable tree (the spine)

```
guaranteed:
    function-preserving v3 blueprint (starts as exactly v2)
    + exact one-ply tactical/deathtouch guard
search gate 1 (G2b):
    true-state oracle root search + micro rollout policy + cheap leaf critic
search gate 2 (G2c/G2d):
    structured hidden-state scenarios + robust aggregation
search gate 3 (G4/G5):
    persistent learned particle updates + reanalysis distillation
```

Each rung is independently shippable and independently falsifiable. The
decomposition exists so a broken belief model cannot masquerade as "search
is bad" — the oracle rung isolates search machinery from imagination.

Why the guard is in the guaranteed tier: the ruleset's simultaneous-
resolution pathology (builds resolve first; chase > reinforce >
smaller-source priority; simultaneous captures draw; deathtouch chase
semantics from turn 800) means a strategically excellent policy can donate a
game to a one-turn corner case. The guard ships in the primary once G2a
shows non-regression; the safe submission stays policy-only.

---

## 1. Constraints, measurements, and measurement doctrine

| Fact | Value | Note |
|---|---|---|
| Official | 150 ms/move, 1 core, 2 GiB, 50 MiB ZIP, 10 s first reply | unknown CPU/ISA |
| Blueprint p99 (7950X, 2026-08-15) | exit 7: 49.9 / 63.1 / 96.2 ms; exit 9: n/a recorded; exit 11: 56.7 / 78.1 / 112.5 (VNNI/AVX2/scalar) | exit 11 marginal cost over exit 7: **6.8 ms VNNI, 15.0 ms AVX2** |
| ZIP | 46.19 / 50 MiB | ≈6.2M spare int8 params for critic + heads + widened stem |
| RSS | 110 MB measured | scenarios and arenas effectively free |

**Latency doctrine (corrected):** component numbers in this plan are
*allocation targets*. Adding a measured blueprint p99 to estimated search
means is not a p99. Qualification measures the **integrated turn** — parse,
feature update, blueprint, scenario update, candidates, rollouts, critic,
aggregation, format+flush — as a distribution over dense adversarial boards
and all supported batch shapes, on both pinned CPUs. The startup benchmark
runs complete representative turns, not matrix kernels: **cpuid selects
kernels; the benchmark selects budgets.**

**Tier policy (contradiction removed):** the old 75 ms internal rule is
retired for the scalar tier (scalar exit-7 alone is 96.2 p99 / 101 max).
Budgets per tier against the official 150 with a 25-30 ms reserve:
- VNNI: exit 7 or 11 + rounds 0-2 (config D vs F decided by ablation);
- AVX2: exit 7 + rounds 0-1 (round 2 host-permitting);
- scalar: exit 7 + round-0 guard only (~101-106 p99 projected, measured
  before ship).
The anytime deadline (internal stop ≈ 125-130 ms, best-completed-round
result, IO reserve) is the actual safety mechanism on every tier.

---

## 2. Blueprint: function-preserving v3

**No new trunk, no fresh BC.** v3 is surgery on the v2 tree such that the
initial v3 function is numerically the v2 function (bf16/fp32; export
quantization noise aside), verified by the same equality-proof pattern the
depth transitions already use:

- `input_plane_gains`: old 57 kept; new planes' gains init 1.0.
- `local_stem.w [192, 57→C_v3, 5, 5]`: old channels copied; **new input
  channels zero** → new planes contribute exactly 0 through the stem
  (anchor: `network.py::_local_encode`).
- Scoreboard/history MLP `hidden_w`: new input columns zero.
- FiLM (new, every global block + local stem): `y = (1+γ)x + β` with the
  generating projection zero-initialized → γ=β=0 → identity.
- Action-Q head: residual form `q(h,a) = v(h) + δq(h,a)` with the final δq
  layer zero → q starts as the value, cannot vandalize candidate ordering
  while larval.
- Belief/intent heads: training-time from step 0 (aux tree precedent);
  promoted to deployment only when consumed by the engine.
- Optimizer/EMA: new leaves zeroed, lineage offsets recorded — the exact
  discipline `bc_production` depth transitions already implement and prove.

**G1 is redefined by this:** not "can a fresh v3 rediscover v2 and improve"
but "**starting from exact v2 behavior, do the new inputs produce additional
held-out and arena gains** under continued BC at matched steps." The
guaranteed floor is thereby genuinely guaranteed. (Caveat recorded: the v2
parent is the depth-3 bootstrap; production strength still comes from the
harvest corpus. The surgery pattern applies identically to any later
checkpoint.)

The sealed v2 parent contract is untouched (frozen corpus parent stays v2);
v3 trains under a new run contract per the established format-string-reuse
rule. Exits 7/9/11 unchanged. ZIP delta: widened stem rows + FiLM + heads,
well inside the 6.2M-param headroom.

**Dropped:** the dual-res Line B, and with it the native-port risk and the
parallel training lane. What is lost is full search on scalar hosts; the
scalar tier runs the round-0 guard only (§1). The marginal-return question
Line B asked ("is a smaller blueprint + more search better?") is answered
inside the exit family instead — including the previously missing **config
F: exit 11 + search**, whose marginal trunk cost on VNNI is only 6.8 ms.

---

## 3. Observation v3 (corrected definitions)

All planes remain O(cells)/turn incremental computations from the public
carry; every definition below is implemented once in a shared feature module
and mirrored in C++ with golden 1,200-turn parity trajectories.

**Scalars (~22, FiLM + history-MLP append; never broadcast as planes):**
turn/1200, time-to-800, time-to-1200, turn mod 2, turn mod 50, own/opp army
and land, visible & hidden enemy army/land, ratios, structure counts, board
h/w — raw and log1p forms.

**Boundary-corrected banking rates (fix):** raw `Δhidden` moves when *our
visibility* changes — scouting ten units drops hidden army by ten with no
opponent action. Correct boundary crossings before the EMA:
`Δh*_t = Δh_t + mass_newly_visible − mass_newly_hidden` (analogously for
land), then EMA-8. Imperfect around simultaneous boundary movement;
documented as such. Without this, a "banking rate" scalar partly measures
our own scouting while wearing an opponent-intent name tag.

**Armies, tri-channel:** min(a,32)/32 · log1p(a)/log1p(a_ref) ·
a/max(total_army,1). Search keeps exact integers.

**Memory planes (fixed semantics):**
- **P58 enemy-presence age** = log(1+min(age,1200))/log(1201) where age =
  ticks since the cell was last *observed enemy-owned or containing enemy
  army* (observed occupancy, not deltas — a stationary visible stack is
  presence; a negative delta may be departure). **Never-observed encodes as
  the maximum value, not 0** (0 aliased "never" with "now"); current
  presence = 0.
- **P59 event evidence (decayed peak):** `M_t(c) = max(|δ_t(c)|,
  e^(−1/τ)·M_{t−1}(c))` — an exact O(1) recurrence — with the sign of the
  maximizing event, τ ∈ {32, 64} swept; paired with the age of that event.
  The all-time ring maximum is retired: a turn-40 skirmish must not remain
  equally salient at turn 900 (the immortal-anecdote bug).
- Positive and negative enemy-army delta windows 4/16/64 (unsigned pair
  preserves transient sightings that signed sums cancel).
- **P60 last-visible age** = log(1+min(age,1200))/**log(1201)**; never
  visible = maximal staleness.
- Last observed enemy army at cell (magnitude retained, not clipped).

**P61 general-candidate (fixed semantics):** means "**not ruled out as the
enemy's original general location**", not "never-visible ∧ known-passable"
(unknown cells have no deterministically known passability). The mask:
excludes known mountains; excludes every cell previously visible as
anything other than the enemy general; excludes cells contradicted by spawn
rules (≥17 BFS separation — verified `grid.py:151` / competition preset
`env.py:81` — applied under **optimistic and conservative terrain
completions**, since the hidden BFS graph is uncertain); becomes **one-hot
permanently once the general is ever observed** (generals do not move).
Unknown-terrain cells stay possible; probabilities come from the belief head
and map completions, not the mask. Derived planes: mask, masked posterior,
min-distance-to-feasible, posterior-expected distance.

**Own last-4 actions:** sparse source/destination planes + split/build
flags.

**Castle-build forensics:** every castle is player-built (neutral castles
generated-then-stripped, `env.py:75`), so builds are detectable by (a) a
scoreboard army drop matching the exact cost schedule 35 + crowding
surcharge — the paid surcharge brackets the build's distance to their other
structures — and (b) a structure appearing in fog on a cell previously
observed plain. Emitted: known-enemy-castle plane, census scalars,
suspected-build-region plane.

---

## 4. Scenario bank (complete states; a bank, not a posterior)

A scenario the exact simulator can step must contain the **complete**
physical hypothesis plus both information states:

1. **Terrain completion** of unknown cells (generator-conditional: density
   0.24-0.26 of playable, connectivity guaranteed, 17-step separation
   honored). Two to three completions: conditional sample; corridor-variant;
   stress completion blocking the most optimistic route. Unknown ≠ plain.
2. **Enemy ownership mask** with **exact cardinality**: k_hidden = opp land
   − visible enemy land; per-cell ownership logits → gumbel-top-k selecting
   *exactly* k_hidden cells, with connectivity/reachability/history
   penalties. (Mass logits alone cannot produce this.)
3. **Army allocation:** legal floors l_i ∈ {0, 1} — zero is legal for
   exact-price builds *and* exact-tie attack survivors — then exact
   largest-remainder allocation of the pinned residual over softmax(z/τ).
4. **Castles:** hypotheses constrained by the forensics census, elapsed
   turns, legal build locations, historical affordability, observed
   production patterns. **The mountain prior comes from map generation; the
   castle prior comes from inferred opponent economics** — mixing them
   manufactures impossible particles.
5. **General:** sampled from the masked posterior (§3 P61).
6. **Information states:** ours (exact, shared); the opponent's
   (per-scenario). Persistent scenarios carry the opponent's public carry
   **exactly** — deterministic memory makes hypothetical opponents
   simulable (~4.2 MB × 8-12 scenarios ≈ 50 MB, irrelevant). Rejuvenated
   scenarios initialize opponent memory from current visibility + a
   conservative seen-map; every in-search policy is history-dropout-trained
   to tolerate this.
7. **Active option state** for both seats.

v1 composition: **8-12 structured scenarios** = 2-3 terrain completions ×
2 general-region modes × 2 ownership/mass modes, stratified pairing (never
the full product). Deterministic posterior-mode + stress scenarios are the
ship default; the persistent learned filter (transition → reject → reweight
→ resample → rejuvenate) replaces the bank only after it beats it (G5).

Calibration nuance, recorded: fog-free replays supervise with the *actual*
hidden state — an exact sample, not the exact posterior; the belief model
learns the posterior statistically across the corpus.

**Critic conditioning:** the leaf critic estimates v(s, i_self, i_opp), not
v(s). Two physically identical boards differ in value by who knows what; a
full-state critic without information inputs learns the shortcut of
evaluating as if everyone knows the truth, which systematically undervalues
scouting.

---

## 5. The engine

### 5.0 Exact tier: guard and race bounds

- **One-ply tactical/deathtouch guard (exact, guaranteed tier):** enumerate
  immediate wins; actions permitting a visible forced capture of our
  general; from t ≥ 800 exact local deathtouch resolution (touch wins;
  third-tile chase pre-empts by priority; general-into-attacker loses the
  head-on to smaller-army — semantics verified against
  `modifiers/deathtouch.py`); chase/reinforce/counter-capture responses
  become mandatory candidates. Simulator parity: every reconstructed ladder
  game (0 unexplained ticks) + differential fuzz vs JAX, including
  same-tick builds and priority corners.
- **Certifying race-bound solver (renamed; "exact" was aspirational):**
  arrival-time DP does not solve blocking, army-dependent captures,
  simultaneous chases, multi-stack attacks, sacrifices, or hidden-terrain
  reroutes — so it certifies *bounds*: our earliest possible touch;
  opponent's earliest possible touch; earliest legal chase of each source;
  latest guaranteed reinforcement; route bounds under both terrain
  completions. **Override the policy only on a proven forced win; restrict
  to refutations only on a proven forced loss; otherwise inject race
  candidates and ETA features into search.** Horizon spans the window
  entry: activation at t ≥ 760 requires bounds reaching past 800, so the
  horizon is ≥ (800 − t) + margin, not a fixed 24. "Exact" stays attached
  to the rules simulation and certified local cases only.

### 5.1 Candidates (10-14, eviction not growth)

policy top-k + q top-k (q used as tiebreak-near-behavior until reanalysis
matures, §6) + 2-3 gumbel samples + mandatory tactical + scripted option
first-moves (gather/attack/defend/scout/build compiled by the deterministic
planner) + plausible builds + pass. Offline metric: **candidate recall ≥
90%** vs large reanalysis search.

### 5.2 Rounds (fixed shapes, preallocated `[action, scenario, reply, step]`)

- **Round 0 — screen (no critic):** all candidates × 6-8 scenarios × 2
  replies, exact one-ply joint transitions, terminal/deathtouch/build
  checks, q + deterministic evaluation (material with hidden-mass
  correction, guard outcomes, race bounds). Keep 5-7.
- **Round 1:** 5-7 actions × 6-8 scenarios × 2 replies × depth 3-4,
  micro-policy rollouts, **one batched critic call**.
- **Round 2 (host-permitting):** 2-4 actions × 8-12 scenarios × 2 replies ×
  depth 6-8, **one batched critic call**. Rounds 1+2 share a total leaf
  budget of 128-192 until measured.

**Micro rollout policy (the only in-rollout policy — cached root logits are
not a policy and do not appear in this engine):** deterministic proposal
rules generate 6-10 plausible actions per simulated state (option
continuations, tactical responses, frontier moves); an action-feature scorer
ranks them: 32-48 exact features (source/dest ownership & type, armies,
combat margin incl. 0-army edge cases, distances to both generals and the
active option target, local threat counts, frontier/structure distances,
flags, phase, totals, previous action) → 32 hidden → logit. ≈1.3k MAC per
action ⇒ ~1,500 rollout states × 8 candidates ≈ **16M MAC per turn** plus
feature extraction — three orders of magnitude below any conv-net-per-step
design. One net serves both seats; **each seat receives only its own
rendered observation within its scenario**, restoring the hidden-state ↔
opponent-behavior correlation. Trained by: blueprint distillation on
rendered observations (with history dropout) → supervision on reconstructed
ladder actions → fine-tuning on rollout states → exact tactical labels.
Fallback if it misses its gate: search stays at 1-2 plies as a tactical
root guard — depth-8 static-logit rollouts are theater with arrays.

The deployed opponent-next-action head is used **only** as p(opponent root
action | our history) to seed root reply candidates; it is not a substitute
for p(action | opponent's observation in scenario k).

### 5.3 Leaf critic (early-downsampled; MAC arithmetic corrected)

Params ≠ MACs for convs (weights are reused per position): a full-res 48ch
4-block critic is ~7.2M MAC/state (stem 441·12·48·9 ≈ 2.3M; each dw+pw
block ≈ 1.2M) — 432 leaves ≈ 3.1G MAC, unusable for planning. Therefore:

21×21 full-state planes → 3×3 space-to-depth → 7×7×(9C) → project to 32-48
→ 3-4 cheap blocks → global pool ⊕ **exact tactical scalars** (army & ETA
around both generals, immediate capture/touch status, castle counts &
production, largest-stack distances, visible/hidden totals, info-state
summaries, race bounds) → WDL + margin, three bootstrap heads,
`v_safe = v̄ − λσ`. ≈1.2-1.6M MAC/state ⇒ 150 leaves ≈ 0.2-0.25G MAC ≈
2-5 ms AVX2-int8. Inputs include both information-state summaries (§4).
Training: outcomes + continuation rollouts, forced alternative roots,
deliberately unusual joint actions, horizon mix {0,2,4,8,16}, league-style
opponents, and **belief-consistency states drawn from our own sampler**.

### 5.4 Aggregation (staged; each step gated)

1. **Ship default:** expected value under the per-scenario opponent
   distribution: q(a) = Σ_k w_k Σ_b p_k(b|s_k) v(a,b,s_k).
2. **Tested upgrade:** mild per-scenario soft-min (τ_o high → expectation).
3. **Last:** the full regularized matrix solve — only after (2) is
   Elo-positive, because opponent-candidate recall is incomplete, the
   critic is weakest exactly on unusual joint actions, and low τ_o lets the
   most pessimistic hallucination dominate.

Across scenarios: mean + a modest lower-tail penalty (CVaR-style, weight
swept from 0). q0 as control variate: search on the paired delta
`q̂(a) = q0(a) + E[v_rollout(a) − v_rollout(a_blueprint)]` under CRN
(identical scenarios, seeds, option perturbations, terrain pairings per
candidate). Root update `π_η ∝ p0 exp(η q̂)` with **η by bisection to
KL(π_η‖p0) ≤ κ ∈ [0.03, 0.08]**, relaxed only on certified tactical
evidence with low critic disagreement; sample from π_η.

**Invariant clarified:** *our* root distribution is common across scenarios
(anti-strategy-fusion). The opponent's simulated response is per-scenario
*by design* — its private observation differs; forcing it common would
delete correct opponent information use.

### 5.5 Oracle mode and tripwires

The debug/eval harness supports **true-state oracle mode** (scenario bank
replaced by the actual state) — it is the diagnostic upper bound G2b needs.
The submission build refuses to compile it. Tripwires in all builds: root
policy computed only after aggregation; no scenario-specific action can
escape; scenario permutation invariance; each rollout actor receives only
its own rendered observation.

### 5.6 Anytime and warmup

Budget 0 ⇒ blueprint exactly. Round deadlines with best-completed-round
results; if the critic batch cannot safely start → q + guard results; any
component failure → legal blueprint action. First-turn 10 s warms model,
quantized paths, simulator, both critic batch shapes, scorer, and every
fixed-shape branch.

---

## 6. Training

1. **Day-0 harvest** (perishable rolling window): ladder replays + exact
   action reconstruction (0 unexplained ticks required); fog-free sidecars
   feed belief/critic/forensics labels and fix build coverage.
2. **Continued BC from the surgically-extended v2** (G1's definition).
   **Weighted BC, not winner-only** (final outcome is a noisy per-action
   label over 1,000-turn games; winner-only filtering is hindsight
   selection that discards strong defensive play in disadvantaged states):
   winner actions full weight; strong-loser actions before detected value
   collapse (privileged sidecar margin trajectory) reduced weight;
   post-collapse/obvious-blunder actions zero or preference-negative;
   weights modulated by bot strength, phase, value margin, swing proximity.
   Distribution target ≈ 65-70% natural competition games / 10%
   contact-rush-banking-transient snapshots / 8% castle affordability / 7%
   turns 740-900 / 5-10% general-hunt & high-fog — snapshots perturbed
   legally from real trajectories. Deathtouch = phase transition (feature,
   strata, exact supervision, mandatory candidates, regressions), not a
   curriculum stage.
3. **Heads:** belief from true hidden states; general head one-hot targets;
   intent maps from compressed future flows; micro-policy distillation
   (history dropout); critic per §5.3. **Action-Q while larval:** n-step
   returns only supervise taken actions, so until reanalysis exists q ranks
   only near-behavior actions, stays a zero-init residual over value, gets
   disagreement-clipped, and cannot evict policy candidates on a
   hallucinated value. After counterfactual reanalysis it becomes a real
   evaluator.
4. **Asynchronous reanalysis** on 5-10% of interesting roots (entropy,
   top-2 gap, p0/q0 disagreement, contact, threat, castle affordability,
   t > 700, belief entropy, past overturns): large offline search →
   π_search, action values, counterfactual root deltas, best intent target,
   calibration stats → train q0/policy/intent. Budgets randomized
   {0,16,32,64}.
5. **Contingent league RL** only if the fused-JAX PPO assembly lands by
   ~day 6 (none exists today — verified); 50/25/15/10 opponent mix; online
   search on 2-5% of turns only after G2d. Not on the submission path.
6. **QAT + native export** per Stage-8 machinery (blueprint + critic +
   scorer int8), paired QAT-vs-native arenas.

---

## 7. Gates, experiments, ablations

**G2 decomposed (the review's point: bundled G2 is undiagnosable):**

| Gate | Question | Isolates |
|---|---|---|
| **G2a** | v3 policy + exact one-ply guard ≥ v3 policy, no regressions | simulator + mandatory candidates |
| **G2b** | *oracle mode* (true state, offline only): search > policy with common root action | candidates, micro-policy, critic, update machinery — belief is innocent here |
| **G2c** | true state + unmarked decoy scenarios: how much of G2b's gain survives aggregation | robustness of belief-averaged decisions |
| **G2d** | deployed constrained scenarios replace the oracle | the complete engine |

If G2b fails, fix search, not belief. If G2b passes and G2d fails, fix
imagination, not search. Refusing to build oracle mode would forfeit the
most useful upper bound.

**Full ledger:** G0 unblock (day 1: seal decision, harvest running, feature
parity green) · G1 function-preserving ontology gain (day 3) · G2a (day 4-5)
· G2b (day 5-6) · G2c/G2d (day 6-8) · G3 capacity/latency frontier incl.
**config F** (day 6-7) · G4 reanalysis recovers ≥30% of the search gap at
budget 0 (day 9) · G5 learned filter beats the deterministic bank (day 8+,
ship default is the bank) · ship gates (day 11: integrated-turn p99 on both
pinned CPUs, fault-free stress, deterministic ZIP, no stress-family
regression beyond bounds).

**Equal-p99 ablation table (config F added):**

| Config | Blueprint | Engine |
|---|---|---|
| A | exit 7 | none (safe) |
| B | exit 11 | none (params-only control) |
| C | exit 7 | round-0 guard |
| D | exit 7 | rounds 0-2 |
| E | exit 9 | rounds 0-1 |
| **F** | **exit 11** | **rounds 0-1** |

On VNNI the deeper trunk costs 6.8 ms at the margin — perhaps exit 7
already holds nearly all the strength, but spending six milliseconds to
find out beats forming a philosophical position about it. Also measured:
Elo vs rollout units {0,16,32,64,128}, scenarios {1,4,8}, horizons
{0,4,8,12} via successive halving; the marginal ΔElo/Δms rule allocates the
final budget; **paired counterfactual overturn value** (continue both
branches from disagreement roots under identical true state, seeds, and
continuation policies — raw win-rate-given-overturn is confounded because
search overturns precisely in hard positions).

Ship gates for the engine: ≥ +20 Elo paired vs policy-only at equal
integrated p99 < 130 ms; positive paired overturn value; candidate recall
> 90%; no stress regression beyond agreed bounds; G5 decides bank vs
learned filter.

---

## 8. 12-day schedule (single line; fork lane reallocated)

| Day | Lane T (data/training) | Lane E (engine/native) |
|---|---|---|
| 1 | Seal decision executed · harvest + recon running · corrected v3 feature modules (§3) | C++ simulator port + replay/fuzz parity · guard v0 |
| 2 | Feature parity vs C++ (golden trajectories) · **surgery + equality proof** (v3(x)=v2(x)) · continued-BC launch on 3090 | Fixed-array search skeleton · candidate generator · integrated-turn latency harness |
| 3 | **G1** · H100 continued-BC on harvest corpus (weighted scheme) | Round-0 screen end-to-end · deterministic evaluator · race-bound solver v0 |
| 4 | Micro-policy distillation · critic v0 (downsampled) · q0/belief/intent heads training | **G2a** · oracle mode + tripwires in eval harness |
| 5 | Critic belief-consistency set · scorer fine-tune on rollout states | **G2b** oracle search (rounds 0-1, micro-policy, critic) |
| 6 | Reanalysis pipeline assembly on H100 | **G2c** decoy scenarios · scenario bank v1 (8-12 structured) · G3/config-F latency sweep |
| 7 | Reanalysis targets accumulating · weighted-BC refresh | **G2d** deployed scenarios · aggregation staging (expectation → soft-min) |
| 8 | **Submit policy-only probe to ladder** · G5 first pass | Engine RC1 fidelity battery (faults, RSS, EOF, malformed input, both CPUs) |
| 9 | **G4** · blueprint/q0/intent refresh from reanalysis | RC fixes · per-tier budget selection from integrated measurements |
| 10 | QAT (blueprint + critic + scorer) | Deterministic ZIP · sandbox-exact integrated p99/memory |
| 11 | Full frozen-gauntlet promotion (≥2,048 paired) + mechanism regressions | Bounded tactical fixes only |
| 12 | **Freeze and submit primary + controls** | Ladder monitoring; rollback rehearsed |
| 13-14 | Buffer | Buffer |

Standing rules: sealed files never edited in place; GPU windows announced;
promotion by paired games only. Logistics day 1: confirm concurrent ladder
submission slots.

---

## 9. Submissions

| Slot | Build | Purpose |
|---|---|---|
| Safe | exit-7 policy-only v3 | floor; day-8 probe = live corpus-quality calibration |
| Policy control | exit-9 or exit-11 policy-only | pure capacity at equal data |
| Primary | config D or F (chosen by ablation) + engine | the barbell claim |
| Optional | best remaining config | isolates search-vs-depth on the ladder |

Identical data, interfaces, and safety logic across slots.

---

## 10. Risks

| Risk | Mitigation |
|---|---|
| Feature-definition churn poisons BC | corrected definitions frozen in §3; golden parity before any training batch; planes are pure functions of the trusted carry |
| Critic exploited by search | ensemble penalty, κ trust region, staged aggregation, off-policy perturbation training, G2b/G2c isolation |
| Scenario impossibility (castle/terrain priors mixed) | ontology split (§4.4), rejection checks, oracle-vs-deployed gap tracked (G2c→G2d delta) |
| Micro-policy misses latency or quality gate | 1-2-ply root guard fallback is already Elo-positive per G2a |
| Integrated p99 surprises on unknown host | anytime deadline + per-tier budgets from startup full-turn benchmark; scalar tier ships guard-only |
| Reanalysis late → q head immature | larval constraints (§6.3) keep q harmless by construction |
| Ladder meta shifts | weekly re-harvest; probe gives live drift signal |
| carried | sealed-file rule, GPU windows, gauntlet-clone overfit guards, deterministic ZIP reproduction |

---

## 11. Deferred (unchanged)

Autoregressive hidden-board generator; large learned particle filters
before the 8-scenario bank works; any grid net in the rollout loop;
delta-latent search; generic MCTS/PUCT; full tree reuse under fog;
variable-length macro decoder; full matrix solver before soft-min wins;
search on every self-play action; width morphing; PPO as a competition
dependency; XL-46 temporal residual.

---

## Appendix: allocation targets (not measurements; superseded by the integrated-turn harness)

MAC accounting (the quantity that matters; params are not MACs):
- Micro-policy: ~1.3k MAC/action × ~12k scored actions ≈ **16M MAC/turn**.
- Critic (downsampled): 1.2-1.6M MAC/state × 128-192 leaves ≈ **0.2-0.3G
  MAC/turn** (the rejected full-res version: 7.2M/state ≈ 3.1G at 432
  leaves — the v2 appendix's 2.5 MFLOP/state figure conflated params with
  MACs and is void).
- Exact simulator: ~900-1,200 joint transitions ≈ 2-3 ms.
- Feature render for critic/scorer batches: 3-6 ms target.
- Aggregation + η-bisection: <0.5 ms.

Per-tier integrated-turn targets (verify, then re-cut): VNNI D ≈ 80-95 ms /
F ≈ 85-100 ms; AVX2 D-minus-round-2 ≈ 90-105 ms; scalar guard-only ≈
101-106 ms. All ≥ 25 ms official reserve; internal stop 125-130 ms.
