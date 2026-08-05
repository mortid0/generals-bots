# Stage 4 — asymmetric centralized critic

This document records the training-only privileged input contract and critic at
`CRITIC_INPUT_ABI_VERSION = 1`, `CRITIC_MODEL_VERSION = 1`, and
`CRITIC_INITIALIZATION_VERSION = 1`. All Stage 4 acceptance gates pass as
recorded on 2026-08-03.

## Privileged boundary

`training.critic_features` is the only Stage 4 adapter that accepts
`generals.core.game.GameState`. It combines physical truth with the two
players' post-observation `MemoryState` values and returns numeric
`CriticInputs`. `training.critic` consumes only that numeric bundle and owns a
parameter tree and trunk separate from the actor.

The deployable actor remains restricted to its perspective-relative
`WireFrame`, its own memory, handshake seat, and board dimensions. Neither
critic module is called by `training.features`, `training.policy`, or
`training.network`; critic weights are training-only and are never exported to
C++. An executable AST boundary test rejects actor-side imports of either
critic module as well as actor-side `GameState` references. The Stage 3 actor
golden remains byte-for-byte unchanged.

The critic adapter requires this temporal alignment:

```text
physical state before action t
+ player 0 frame t and memory after observing it
+ player 1 frame t and memory after observing it
```

`stack_observed_memories` binds both memories to their source `WireFrame`
turns in one `ObservedMemories` pytree. `critic_inputs` requires both turns
to equal `state.time`: concrete mismatches raise, while traced mismatches
poison every float input with NaN. A negative test pairs state `t+1` with the
bundle from `t` and pins both paths. Stage 5 must store and carry this bundle
atomically. In particular, the pre-reset `TimeStep.last_state` must be paired
with its own observed-memory bundle, not the already-reset observation.

## Critic input ABI 1

`CriticInputs` has the fixed structure:

| Field | Shape | Exact dtype |
|---|---:|---|
| `planes` | `(31,21,21)` | `float32` |
| `scalars` | `(16,)` | `float32` |
| `active` | `(21,21)` | `bool` |

Competition pool states may already have physical shape 21x21; their retained
`grid_dims` is the sole authority for the real rectangle. Exact smaller states
are padded on the bottom and right. Truth, both memory groups, and every scalar
numerator exclude inactive cells. All planes are exactly zero outside
`active`. Constructed critic inputs, rather than raw `GameState`, are the unit
transformed by D4; transforming raw state would mishandle `general_positions`
and `grid_dims`. `transform_spatial_tree` has an explicit `CriticInputs`
branch so arbitrary leading batch/sequence axes are preserved: only
`planes` and `active` move, while `scalars` remain byte-for-byte fixed.

The adapter requires the engine's exact field dtypes: `int32` armies,
positions, dimensions, time, winner and pool index; Boolean ownership and map
masks; and the Stage 1 Boolean/int32 memory leaf contract. Concrete invalid
learner seats and observation-turn mismatches raise. A traced invalid seat is
gathered through a clipped safe index; either traced violation poisons every
float input with NaN, making a batched contract violation loud without an
out-of-bounds gather.

### Ordered truth channels

The first 13 channels are privileged physical truth:

| Index | Name | Active-cell value |
|---:|---|---|
| 0 | `active` | real-board mask |
| 1 | `passable_true` | exact engine passability |
| 2 | `mountains_true` | exact mountain mask |
| 3 | `owner_learner_true` | learner ownership |
| 4 | `owner_opponent_true` | opponent ownership |
| 5 | `owner_neutral_true` | engine neutral ownership |
| 6 | `general_learner_true` | learner general identity |
| 7 | `general_opponent_true` | opponent general identity |
| 8 | `castle_learner_true` | castle and learner-owned |
| 9 | `castle_opponent_true` | castle and opponent-owned |
| 10 | `castle_neutral_true` | castle and neutral-owned |
| 11 | `army_log_true` | `ln(1 + max(army,0)) / ln(500)` |
| 12 | `army_linear_true` | `clip(army / 64, 0, 4)` |

General identity comes from `general_positions[player]`, not from current
ownership. The engine transfers all loser ownership to a winner at termination
but leaves both general positions and the combined general mask in place; the
identity planes therefore remain correct after capture.

`castle_neutral_true` is structurally zero under the competition preset:
neutral castles are stripped at map initialization, valid builds occur only on
owned cells, and later captured castles are player-owned. It remains reserved
in input ABI 1 because the adapter has coherent semantics for custom rulesets
and removing it alone would churn every critic checkpoint shape. When Stage 10
already changes the input ABI for opponent context, channel 10 should be
removed or reassigned with an explicit critic input/model/checkpoint bump; it
must not be silently reinterpreted under ABI 1.

### Ordered memory channels

Channels 13–21 describe the learner's memory and channels 22–30 describe the
opponent's memory. Both groups use this nine-channel order:

| Offset | Name | Value |
|---:|---|---|
| 0 | `initial_mountains` | frozen frame-zero mountain inference |
| 1 | `known_castles` | monotone discovered-castle mask |
| 2 | `enemy_general` | persistent discovered enemy general |
| 3 | `last_owner_me` | `ever_seen & (last_owner == OWNER_ME)` |
| 4 | `last_owner_opp` | `ever_seen & (last_owner == OWNER_OPP)` |
| 5 | `last_owner_neutral` | `ever_seen & (last_owner == OWNER_NEUTRAL)` |
| 6 | `last_army_log` | `ln(1 + max(last_army,0)) / ln(500)`, zero if unseen |
| 7 | `staleness` | `min(turns_since_seen,64) / 64` |
| 8 | `never_seen` | `~ever_seen` |

The `ObservedMemories.memory` leaves are stacked in absolute player order
with shape `(2,H,W)`; `observed_turns` has shape `(2,)` and exact dtype
`int32`. For learner seat `p`, blocks are emitted as `memory[p]` then
`memory[1-p]`. Each memory already uses its observer's relative
`OWNER_ME`/`OWNER_OPP` encoding, so the adapter reorders the blocks but never
rewrites their owner codes.

All nine projection formulas are checked independently against every
transition in the committed Stage 1 fixture. The original Stage 4 record had
57 transitions; Stage 11 extends the live fixture to 180 with a 123-frame
competition contact trajectory. Coverage includes the 43-frame opening with
real refog aging through 15 turns and the castle/enemy-general histories whose
monotone channels become nonzero. The existing learner/opponent reorder test
then pins the same projection for both 9-plane blocks.

### Ordered scalar channels

All divisions use float32. `cells = max(sum(active),1)`, the game horizon is
1200, the deathtouch threshold is 800, and the army log denominator is
`ln(2000)`.

| Index | Name | Value |
|---:|---|---|
| 0 | `turn_frac` | `time / 1200` |
| 1 | `turns_left_frac` | `(1200 - time) / 1200` |
| 2 | `structure_parity` | `time % 2` |
| 3 | `land_tick_phase` | `((time + 1) % 50) / 50` |
| 4 | `deathtouch_countdown` | `clip((time - 800) / 100, -1, 1)` |
| 5 | `deathtouch_active` | `time >= 800` |
| 6 | `learner_seat` | absolute seat 0 or 1 |
| 7 | `active_frac` | `cells / 441` |
| 8 | `learner_land_frac_true` | true learner land / `cells` |
| 9 | `opponent_land_frac_true` | true opponent land / `cells` |
| 10 | `learner_army_log_true` | `ln(1 + true learner army) / ln(2000)` |
| 11 | `opponent_army_log_true` | `ln(1 + true opponent army) / ln(2000)` |
| 12 | `land_diff_frac_true` | `(learner land - opponent land) / cells` |
| 13 | `army_diff_log_true` | log-army difference using `ln(2000)` |
| 14 | `learner_castle_frac_true` | true learner castles / `cells` |
| 15 | `opponent_castle_frac_true` | true opponent castles / `cells` |

No opponent checkpoint identifier is encoded in ABI 1. Stage 4 has one current
policy and no opponent population, so an arbitrary ordinal identifier would
not provide stable context. Stage 10 may add a meaningful policy embedding or
metadata vector; doing so must bump `CRITIC_INPUT_ABI_VERSION` and the critic
model/checkpoint contract. Engine `pool_idx` is reset bookkeeping and is never
a feature.

## Critic model 1

The critic has no shared actor parameters or fog-limited trunk. Its float32
forward graph is:

1. dense 3x3 projection from 31 planes to 48 channels, then ReLU;
2. four two-convolution residual blocks with dilations `1,2,4,3`;
3. a shared 16-to-64-to-32 scalar embedding;
4. scalar FiLM after each block's first convolution;
5. active-masked mean/max pool-broadcast after one-based blocks 2 and 4;
6. final active-masked 48-channel mean and max concatenated with the 32-value
   scalar embedding;
7. independent 128-to-64-to-1 full-game and opening heads.

Convolutions are dense OIHW/NCHW cross-correlations with SAME padding and JAX
`Precision.HIGHEST`. There is no normalization layer. Values are unbounded
float32 scalars; PPO clipping and GAE remain Stage 6 responsibilities.

Model 1 contains 221,506 float32 parameters (0.845 MiB). The stem, scalar and
value-hidden layers plus every residual block's first convolution use He
initialization. Each residual second convolution is scaled by `1/sqrt(8)`.
FiLM and pool projections start at zero,
while each value output kernel has standard deviation 0.01 so the trunk
receives gradients on the first update. The two output heads have distinct
parameter subtrees and can be trained or masked independently.

The direct convolutional radius is
`1 + 2 * (1 + 2 + 4 + 3) = 21`, for a 43x43 receptive field over the
21x21 canvas. An engineered zero-parameter sentinel propagates a delta from
one corner to the opposite corner with every pool projection held at zero.
The active-masked pool broadcasts therefore supplement a genuinely global
spatial path rather than serving as its only long-range conduit.

## Targets and losses

`terminal_target(terminated, winner, learner_seat)` returns both a value and a
valid bit:

| True terminal outcome | Learner value | Valid |
|---|---:|---|
| learner wins | `+1` | true |
| opponent wins | `-1` | true |
| mutual capture/deathtouch draw (`winner == -1`) | `0` | true |
| ongoing or time-limit truncation | placeholder `0` | false |

The valid bit is load-bearing because a terminal draw and a truncation both
carry engine winner `-1`; Stage 5 must bootstrap the latter from `last_state`.
`transform_value_perspective` preserves a value for the same seat and negates
it for the opposite seat.

`critic_loss` computes separately masked half-MSE components for the full and
opening heads. Empty masks produce finite zero loss. The optional
`zero_sum_consistency_loss` is the masked mean of `(V_0 + V_1)^2`; Stage 6 may
schedule its coefficient but it is not silently included in the base loss.

## Paired hidden-state identifiability gate

`scripts/stage4_synthetic_fit.py` is an interface-identifiability and
training-path smoke test, not a throughput benchmark or a claim about real
self-play accuracy. It builds eight D4-related pairs of constructed 10x10
turn-800 states. Within each pair,
hidden opponent armies 3 and 1 swap between a cell two steps from the learner
general and a far cell. The learner's complete wire frame, memory, global land
and army totals, and actor input are exactly identical across the pair.

All scripted actions are legal. With the strong nearby army, the opponent
touches the learner general after two turns and the target is -1. With the weak
nearby army, the opponent passes while the learner follows a three-turn path to
the opponent general and the target is +1. Outcomes are generated and asserted
through the real deathtouch engine.

The privileged model and fog-only baseline use the exact same critic
architecture, seeded initialization, full-batch Adam optimizer, learning rate
and number of updates. The baseline receives the learner's 31 actor planes and
16 actor scalars in the shape-compatible numeric bundle. Each fog input is
therefore paired with opposite labels, giving every deterministic fog-only
model a raw-MSE floor of 1.0.

That floor is algebraic: every identical fog input occurs once with target -1
and once with target +1. The script also asserts that each privileged pair has
identical `active` and `scalars`, and that only `army_log_true`,
`army_linear_true`, and `opponent_memory_last_army_log` differ. This guards
against accidental scalar leakage while pinning the intended privileged
signal.

The diagnostic deliberately fits and evaluates the same 16 constructed start
states. It proves that the privileged interface exposes a learnable signal the
learner observation cannot identify and that the model/loss/optimizer path can
interpolate it; it does not measure realistic-state capacity, sample
efficiency, or held-out generalization. The minimally synthesized memories are
initialized from the constructed current observations, rather than replayed
from frame zero, and
the start states were not sampled from a competition self-play collector.
Stage 5 must add genuine state/memory trajectories; Stage 12 owns held-out game
evaluation.

Final RTX 3090 result:

| Setting | Value |
|---|---:|
| JAX backend/device | GPU / `cuda:0` |
| seed | 20260803 |
| trajectories | 16 (8 opposite-label D4 pairs) |
| trajectory lengths | 2 and 3 turns |
| optimizer | Adam, learning rate 0.001 |
| updates | 400 |
| compile + first update | 1.818 s |
| remaining fit + final evaluation | 1.801 s |
| privileged raw MSE | 1.00121891 to 0.00000000 |
| fog-only raw MSE | 1.00027132 to 1.00000000 |
| final privileged/fog ratio | 0.00000000 |

The executable gate requires privileged MSE below 0.10, fog MSE at least 0.95,
and a ratio below 0.10. Values displayed as zero are below eight decimal places;
the gate uses the unrounded values.

## Isolated inference-cost diagnostic

`scripts/stage4_inference_benchmark.py` measures both seats of one
competition pool using prebuilt inputs, and optionally measures
`critic_inputs + critic_forward` as one fused kernel. Compilation, an
explicit warmup, and pool/input setup are timed separately and excluded from
steady state. Every output tree is synchronized. This is a same-run marginal
cost baseline, not an end-to-end collector throughput claim.

The final RTX 3090 run used seed 20260803, 1,024 states (2,048 seat
evaluations), three alternating samples of at least 0.5 seconds, JAX/JAXlib
0.11.0, actor weight ABI 1, and critic model 1:

| Component | Compile | Median per 1,024 states | Seat evaluations/s | Actor-time ratio |
|---|---:|---:|---:|---:|
| actor forward | 3.585 s | 42.641 ms | 48,029 | 1.0000x |
| critic forward | 2.957 s | 29.153 ms | 70,250 | 0.6837x |
| critic features + forward | 0.434 s | 32.370 ms | 63,269 | 0.7591x |

The 23.140-second one-time pool/setup cost is excluded. Isolated critic
inference is 68.4% of actor inference, matching the static spatial-work
estimate of 79.1M versus 115.8M multiply-accumulates per perspective.
Including privileged feature construction raises the measured marginal cost
to 75.9% of actor time. Stage 5 must remeasure this inside the scan with
sampling, environment stepping, storage, and sequence handling; summing
component medians is not a collector throughput result.

## Acceptance status

The final verification commands and results are:

| Command | Result |
|---|---|
| `make stage3-golden` | pass; unchanged SHA-256 `83954fa7118183288f9db716c3e596c4933c267ebb14fb44d0231fc5c969165f` |
| `make test-stage4` | pass; 63 tests in 44.32 s |
| `make test-focused` | pass; 194 tests in 82.78 s |
| `make test` | pass; 282 tests in 113.75 s |
| `make bench-stage4` | pass; GPU fit and inference results above |
| `git diff --check` | clean |

Tests cover every competition dimension, finite forwards and gradients,
strict shape/dtype validation, active padding, learner-seat and memory-block
reordering, all committed Stage 1 memory histories (57 in this original
record; 180 after the Stage 11 extension), enforced observation-turn
alignment, mixed-seat batched JIT conversion, terminal general identity,
hidden-state actor invariance and deterministic critic sensitivity, exact
win/loss/draw signs, truncation validity, independent head parameters and
losses, empty masks, optional zero-sum consistency, all-eight-symmetry batched
D4 round trips, direct corner-to-corner spatial reach, and actor rejection of
`GameState` and critic-module imports.

Stage 4 changes none of `WIRE_ABI_VERSION`, `MEMORY_ABI_VERSION`,
`CHANNEL_ABI_VERSION`, `SCALAR_ABI_VERSION`, `ACTION_ABI_VERSION`,
`WEIGHT_ABI_VERSION`, or actor `INITIALIZATION_VERSION`. The critic's three
training-only versions are new checkpoint metadata. All Stage 4 acceptance
gates pass; Stage 5 is unblocked from this interface.
