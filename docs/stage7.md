# Stage 7 — opening curriculum and potential-based shaping

Recorded 2026-08-04 America/Los_Angeles. The implementation, acceptance, and
performance gates pass, but the gameplay exit gates have not yet been run.
Stage 7 therefore remains in progress.

## Curriculum and reward contract

`training.curriculum.OpeningCurriculumConfig` is checkpoint-bound at
`CURRICULUM_VERSION = 1`. Its default schedule is:

| Setting | Default |
|---|---:|
| Opening horizon | uniformly sampled, inclusive turns 80–100 |
| Initial opening-episode probability | 0.90 |
| Opening-heavy interval | first 20,000,000 environment steps |
| Smooth transition interval | next 60,000,000 environment steps |
| Final opening-episode probability | 0.0 |
| PBRS scale | 1.0 smoothly decaying to 0.10 |
| Land-potential alpha | 0.25 |
| Ordinary time half-life | 100 turns |
| Post-contact half-life | 12 turns |

The interpolation is cubic smoothstep, resolved from the exact checkpointed
environment-step counter at each rollout boundary. Opening/full assignment,
horizon, and PBRS scale are sampled or captured at episode start. PBRS scale
is frozen until that episode resets, so a schedule change between chunks
cannot break telescoping.

Opening probability is an episode-start probability, not a promised fraction
of transitions in each rollout. Episode duration changes the steady-state
mixture: at probability 0.90, a representative 90-turn opening and a 1,200-turn
full game imply approximately
`0.9 * 90 / (0.9 * 90 + 0.1 * 1200) = 40.3%` opening transitions. The measured
`opening_sample_frequency` diagnostic, rather than the schedule probability,
is the authoritative batch-level fraction.

Contact is one privileged simulator-side, episode-monotone event shared by
both seats: it fires when either player's visibility contains an
opponent-owned cell. The first physical turn is stored once. For contact turn
`t_c`, the shared potential weight is:

```text
w(t) = 2^(-t / 100)                                  before contact
w(t) = 2^(-t / 100) * 2^(-(t - t_c) / 12)           after contact
Phi_0 = episode_scale * 0.25 * w(t)
        * (land_0 - land_1) / playable_cells
Phi_1 = -Phi_0
```

Playable cells exclude padding and mountains. Every PBRS transition is
`gamma * Phi(s') - Phi(s)` and is exactly antisymmetric. True terminations
and artificial opening cutoffs use a zero terminal successor potential.
Full-game time-limit truncations retain `Phi(last_state)` because the
Stage 5/6 contract also bootstraps the full-game critic from that pre-reset
successor.

Opening episodes replace the full-game environment reward with zero until
their boundary, then emit the normalized zero-sum land score
`(land_i - land_j) / playable_cells`. PBRS is added throughout. Their opening
critic bootstrap is exactly zero. Full games retain environment win/loss
reward plus PBRS and retain the established timeout bootstrap.

## Collector, learner, and persistence

The collector now persists, per lane:

- shared `ever_contact` and first `contact_turn`;
- `opening_episode` and its inclusive `episode_horizon`;
- frozen `episode_pbrs_scale`.

Rollouts separately expose environment reward, shaping reward, opening score,
opening/full phase, contact state, exact first-contact events and weight,
post-action land, reinforcement destinations, and exact new-cell claims. A new
cell means a move destination was not owned before the turn and is owned after
both actions resolve. Auto-reset scoring always uses `TimeStep.last_state`,
never the reset pool state. The new episode-assignment RNG consumes a fifth
key while preserving the frozen Stage 5/6 action-key streams at indices 2–3.

The learner selects full/opening old values and bootstraps before GAE. Each
minibatch routes critic predictions to the same head, applies independently
masked clipped losses, and gives an absent head finite zero loss and exact
zero gradient. Diagnostics report both value losses and opening sample
frequency.

Compatibility versions changed to:

| Contract | Version |
|---|---:|
| Curriculum | 1 |
| Collector state / snapshot | 3 / 3 |
| Collector persistence | 2 |
| PPO objective | 2 |

The actor ABI, action ABI, feature contract, actor weights, critic inputs, and
critic parameter schema are unchanged. Checkpoints validate curriculum
metadata at save and load. Checkpoints written before these Stage 7 schema
versions are intentionally rejected; no implicit migration guesses missing
episode state. `stage7_train.py` also refuses a disabled Stage 6 curriculum
checkpoint rather than silently running without Stage 7. Start a new Stage 7
run or provide a separately reviewed explicit migration.

## Metrics and held-out evaluator

Training records land at turns 25/50/75/100, exact new cells per move, pass
rate over all decisions (including builds in the denominator), reinforcement
destination rate, immediate two-turn edge-reversal rate, contact events,
reward components, and completed-opening topology scores. Topology endpoint
scores count each completed opening once, so 100-turn episodes do not
overweight 80-turn episodes. Obstacle buckets use realized mountain density:
open below 0.22, mixed below 0.23, and dense otherwise.

The collector records reinforcement and active-mountain counts as compact
rollout leaves. One vectorized canonical summarizer now serves both the
training JSONL and opening diagnostics, so metrics no longer copy the full
ownership or mountain histories to the host and the two metric definitions
cannot drift. The production loop materializes the rollout summary only at
configured log boundaries (and the final boundary); Stage 7 defaults that
interval to 10 updates. Scalar PPO diagnostics are still transferred and
checked for finiteness after every update, then attached to logged boundaries.
JSONL retains the aggregate `truncations` field for compatibility while also
reporting separate `opening_cutoffs` and `full_game_timeouts` counters.

`scripts/stage7_evaluate.py` uses held-out boards for all 16 ordered 18–21
dimensions, both actor seats, and all eight D4 selectors. Its baseline mirrors
the frozen deterministic behavior shared by the bundled Python and C++
expanders, including scan order and tie-breaking.

Confidence intervals cluster the 16 seat/D4 replays of one generated board
into one independent board score and use two-sided 95% Student-t critical
values. The gameplay gate requires at least eight independent boards overall
and in every requested dimension, D4, and dimension×D4 bucket, plus a positive
lower confidence bound in each. The default is therefore eight seeds;
`--quick` remains a one-seed wiring check but is explicitly gate-ineligible.
The paired fine-tuning comparison clusters deltas the same way, applies the
same minimum-sample rule, and uses a declared normalized-land-score
noninferiority tolerance of 0.05 by default. It reports retention demonstrated,
catastrophic erasure, or an inconclusive interval separately. A retention
reference must match the current checkpoint's immutable run provenance, PPO
configuration, and curriculum metadata, and its environment-step counter must
be strictly earlier; self-reference and unrelated checkpoints fail closed.

A new bounded training run can be started with:

```bash
.venv-train/bin/python scripts/stage7_train.py --platform gpu \
  --checkpoint artifacts/checkpoints/stage7_latest.checkpoint \
  --target-environment-steps 100000000 \
  --checkpoint-interval 10 \
  --log-interval 10 \
  --log-path artifacts/logs/stage7.jsonl
```

This is a standalone Stage 7 run for its stage-specific evidence. It cannot be
resumed into the Stage 8 or Stage 9 entry points. The combined V1 production
path is `scripts/stage9_bootstrap_train.py`, documented in `docs/stage9.md`.
For the combined run's retention gate, preserve the earlier Stage 9 bootstrap
checkpoint from that same run; a standalone Stage 7 checkpoint has different
curriculum metadata and is not a valid reference.

After retaining an opening-phase reference checkpoint and completing
full-game fine-tuning, run the exit evaluator with:

```bash
.venv-cpu/bin/python scripts/stage7_evaluate.py \
  artifacts/checkpoints/stage7_latest.checkpoint \
  --reference-checkpoint artifacts/checkpoints/stage7_opening_reference.checkpoint \
  --seed-start 30000000 --seeds 8 --horizon 100 --require-exit-gate
```

The exact seed range, reference/current checkpoint SHA-256 values, counters,
and emitted JSON report must be retained with the final Stage 7 evidence.

## RTX 3090 collect-and-update performance

The post-hardening production-shape measurement ran 2026-08-04 UTC with seed
20260803, JAX/JAXlib 0.11.0, BF16 compute, and the enabled initial Stage 7
runtime (`p = 0.90`, PBRS scale `1.0`) on the NVIDIA GeForce RTX 3090. Setup,
compilation, and first execution are excluded from steady timing. Allocator
peak is the process high-water mark and includes those excluded phases.

| Workload | Samples | Collector env steps/s | Learner s/update | Learner rollout-equiv env steps/s | Full-loop env steps/s | Peak |
|---|---:|---:|---:|---:|---:|---:|
| Stage 6 disabled baseline, 1,024×64 | 1 | 29,024.209 | 30.022057328 | 2,182.928 | 2,030.233 | 6,552,249,344 B (6.102 GiB) |
| Stage 7 initial curriculum, 1,024×64 | 1 | 29,082.615 | 29.900541967 | 2,191.800 | 2,038.192 | 6,555,879,424 B (6.106 GiB) |

Against the frozen Stage 6 measurement, Stage 7 changes collector throughput
by +0.20%, full-loop throughput by +0.39%, and peak memory by +3,630,080 bytes
(3.46 MiB, +0.06%). These sub-percent timing differences come from a
one-sample production-shape comparison, not a variance estimate; they show no
material regression. All diagnostics were finite, and
`opening_sample_frequency = 0.89453125` confirms that the enabled curriculum,
rather than the constant-disabled compatibility path, was measured. The
benchmark compiles the runtime as a fifth dynamic collector argument so XLA
cannot specialize away PBRS and opening work.

Exact command:

```bash
make bench-stage7
```

## Verification and remaining gate

| Gate | Result |
|---|---|
| `make test-stage7` | pass; 210 tests in 144.28s |
| `make stage7-smoke` | pass; zero-sum, cutoff, head isolation, finite diagnostics |
| `make test` | pass; 539 tests in 377.82s |
| `make bench-stage7` | pass; 1,024×64 enabled-curriculum rates/peak above, all diagnostics finite |
| Stage 5 bounded 16×1 benchmark smoke | pass; `.lower().compile()` API retained |
| Stage 6 bounded 16×1 collect/update benchmark smoke | pass; all diagnostics finite |

No trained Stage 7 checkpoint or held-out evaluator report exists in this
worktree. Consequently there is not yet evidence that the actor materially
beats the bundled expanders across every dimension×D4 bucket, and no paired
post-fine-tuning report demonstrates retention. Those are gameplay
measurements, not implementation tests; neither is claimed here.
