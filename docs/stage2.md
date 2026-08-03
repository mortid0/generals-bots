# Stage 2 — features, actions, legality, and D4

This document freezes the deployable actor input and action contract at
`CHANNEL_ABI_VERSION = 1`, `SCALAR_ABI_VERSION = 1`, and
`ACTION_ABI_VERSION = 1`. The final section records the Stage 2 integration
commands and acceptance evidence.

## Actor-only information boundary

Every production feature and legality value is a pure function of the current
perspective-relative `WireFrame`, that player's persistent `MemoryState`,
the handshake seat, and the real board dimensions. The actor may not consume a
`GameState`, the other player's frame or memory, true fogged ownership or
armies, an undiscovered general, or any other simulator-only value. The engine
is used only as an oracle in tests. Executable-structure tests reject
`GameState` imports or references in the feature, policy, and actor-network
modules and require the feature entry points to accept `WireFrame`.

The Stage 1 `WIRE_ABI_VERSION = 1` and `MEMORY_ABI_VERSION = 1` contracts
remain prerequisites. Checkpoints, continuations that contain actor inputs,
goldens, and eventual C++ exports must record all five wire, memory, channel,
scalar, and action ABI versions and consumers must require exact equality
before interpreting their payloads.

## Fixed 21×21 actor canvas

Competition boards have real dimensions `18 <= H,W <= 21`, but the actor
always receives one physical `21x21` canvas. For real dimensions `(H,W)`:

```text
active[r,c] = (0 <= r < H) and (0 <= c < W),  0 <= r,c < 21
```

The active rectangle is top-left anchored before augmentation. All feature
planes and both conditional action masks are exactly zero/false wherever
`active` is false. Global land fractions divide by
`max(sum(active), 1)`, never by 441. The active mask, rather than a padding
cell value, is the sole authority for the real board extent.

Training competition frames already have physical shape `(21,21)` and must
pass their retained `grid_dims=(H,W)` to `actor_inputs`. An exact deployment
frame may omit `grid_dims`; its pre-padding shape is then the real dimensions.
Exact frames and memory are padded only on the bottom and right:

| Value | Inactive padding fill |
|---|---|
| wire type | `TYPE_MOUNTAIN` |
| wire owner | `OWNER_NEUTRAL` |
| wire army | `0` |
| `initial_mountains` | `true` |
| `known_castles`, `enemy_general`, `ever_seen` | `false` |
| `last_owner` | `OWNER_NEUTRAL` |
| `last_army` | `0` |
| `turns_since_seen` | `NEVER_SEEN = 10000` |

Wire and memory grids must have identical shapes before padding. Every spatial
side must be in `[1,21]`; already-padded training input without real
`grid_dims` is invalid usage because it would make the synthetic band active.

`actor_inputs` returns this field order:

| Index | Field | Shape | Exact dtype |
|---:|---|---|---|
| 0 | `planes` | `(31,21,21)` | `float32` |
| 1 | `scalars` | `(16,)` | `float32` |
| 2 | `move_mask8` | `(8,21,21)` | `bool` |
| 3 | `build_mask` | `(21,21)` | `bool` |
| 4 | `active` | `(21,21)` | `bool` |

## Feature channel ABI 1

The constants used below are frozen:

```text
ACTOR_BOARD_SIZE = 21
DISTANCE_HORIZON = 42
THREAT_PROXIMITY_HORIZON = 8
LAND_PRODUCTION_PERIOD = 50
TOTAL_TURNS = 1200
DEATHTOUCH_TURN = 800
BASE_COST = 35
PROXIMITY_PENALTY = 14
PROXIMITY_DECAY = 2
direction order = up, down, left, right
army plane log denominator = ln(500)
army scalar log denominator = ln(2000)
```

Let `A` be `active`; `t,o,a` the wire type, owner, and army grids;
`V = (t != FOG) & (t != STRUCTURE_IN_FOG)`; `M` the frozen
`initial_mountains`; and `P = A & ~M`. Boolean expressions become
`float32` zero or one in the feature stack. The final stack is multiplied by
`A`, so every formula below is zero outside the active rectangle.

### Exact build price and legality

An own structure is an active cell currently visible as an own castle or own
general. For a target `x`, the exact integer build price is:

```text
cost(x) = 35 + sum over own structures y of
                   max(0, 14 - 2 * ManhattanDistance(x,y))
```

Thus a structure contributes `14,12,10,8,6,4,2` at distances zero through
six and zero thereafter. Inactive structures contribute nothing and inactive
output prices are zero. This mirrors
`generals.modifiers.build_castles.build_cost_grid` exactly.

```text
build_legal(x) = A(x)
               & (owner(x) == ME)
               & (type(x) == PLAIN)
               & (army(x) >= cost(x))
```

Equality is legal and leaves zero post-build army. Own cells are always
visible, so no remembered owner or army is used.

### Exact distance rule

All three geodesic fields use four-neighbour motion through `P`. Sources
outside `P` are ignored. Initialize sources to zero and all other cells to
42, perform exactly 42 plus-kernel min-relaxation rounds, clip at 42, and divide
by 42. Mountains, inactive cells, unreachable cells, and paths clipped at the
horizon therefore have value exactly `1.0`. The denominator and iteration
count do not depend on the real rectangle or whether deployment input was
padded first.

### Ordered channel table

`training.features.CHANNELS` is load-bearing and has this exact order:

| Index | Name | Exact value on an active cell |
|---:|---|---|
| 0 | `active` | `A` |
| 1 | `visible` | `V` |
| 2 | `fog` | `t == FOG` |
| 3 | `structure_in_fog` | `t == STRUCTURE_IN_FOG` |
| 4 | `plain_visible` | `t == PLAIN` |
| 5 | `mountains_known` | `initial_mountains` |
| 6 | `castles_known` | `known_castles` |
| 7 | `own_general` | `(t == GENERAL) & (o == ME)` |
| 8 | `own_castles` | `(t == CASTLE) & (o == ME)` |
| 9 | `enemy_general_known` | persistent `enemy_general` memory |
| 10 | `owner_me` | `o == ME` |
| 11 | `owner_opp_visible` | `o == OPP` |
| 12 | `neutral_visible` | `V & (o == NEUTRAL)` |
| 13 | `army_log` | `ln(1+a) / ln(500)` |
| 14 | `army_lin` | `clip(a / 64, 0, 4)` |
| 15 | `last_owner_me` | `ever_seen & (last_owner == ME)` |
| 16 | `last_owner_opp` | `ever_seen & (last_owner == OPP)` |
| 17 | `last_army_log` | `ln(1+last_army) / ln(500)` |
| 18 | `staleness` | `min(turns_since_seen,64) / 64` |
| 19 | `never_seen` | `~ever_seen` |
| 20 | `build_cost` | `cost / 64` |
| 21 | `build_legal` | exact Boolean build legality |
| 22 | `afford_margin` | `clip((a-cost) / 64, -1, 1)` |
| 23 | `post_build_army_log` | `ln(1 + (a-cost if build_legal else 0)) / ln(500)` |
| 24 | `dist_own_structures` | geodesic distance to current own general or castle |
| 25 | `dist_own_general` | geodesic distance to the current own general |
| 26 | `dist_enemy_general` | geodesic distance to persistent discovered-enemy-general memory |
| 27 | `visible_enemy_threat_sources` | `V & (o == OPP) & (a >= 2)` |
| 28 | `enemy_threat_proximity_to_general` | `clip(1 - dist_own_general*(float32(42)/8), 0, 1)` at each visible enemy threat source, zero elsewhere |
| 29 | `touch_threat_sources` | visible enemy threat sources four-neighbour adjacent to the own general |
| 30 | `own_touch_sources` | own cells with army at least two four-neighbour adjacent to the remembered enemy general |

`neutral_visible` follows the wire owner code, not engine
`GameState.ownership_neutral`: visible mountains carry wire owner `NEUTRAL`
even though the engine's neutral-ownership mask is false there. A C++ port must
therefore implement the table formula directly from `WireFrame.owner_grid`.

Channel 28 is a source-sampled eight-hop proximity signal, not another full
distance field. A threat one hop from the own general is `0.875`, four hops is
`0.5`, and eight or more hops is zero; non-source cells are also zero. Channel
27 supplies the source bit; channel 29 identifies immediate deathtouch sources.

`CHANNEL_ABI_VERSION` is exactly `1`. Increment it for any change to channel
count, order, name, dtype, formula, constant, clipping, distance normalization,
visibility/memory meaning, padding rule, or inactive-cell behavior.

## Scalar ABI 1

Let `n = max(sum(active),1)`, `b = sum(build_legal & active)`, and let all
wire totals be perspective-relative. `training.features.SCALARS` has this
exact order and returns `float32`:

| Index | Name | Exact formula |
|---:|---|---|
| 0 | `turn_frac` | `turn / 1200` |
| 1 | `turns_left_frac` | `(1200-turn) / 1200` |
| 2 | `structure_parity` | `turn mod 2` |
| 3 | `land_tick_phase` | `((turn+1) mod 50) / 50` |
| 4 | `deathtouch_countdown` | `clip((turn-800) / 100, -1, 1)` |
| 5 | `deathtouch_active` | `1` if `turn >= 800`, else `0` |
| 6 | `seat` | handshake seat converted to `float32` |
| 7 | `active_frac` | `n / (21*21)` |
| 8 | `my_land_frac` | `my_land / n` |
| 9 | `opp_land_frac` | `opp_land / n` |
| 10 | `my_army_log` | `ln(1+my_army) / ln(2000)` |
| 11 | `opp_army_log` | `ln(1+opp_army) / ln(2000)` |
| 12 | `land_diff_frac` | `(my_land-opp_land) / n` |
| 13 | `army_diff_log` | `(ln(1+my_army)-ln(1+opp_army)) / ln(2000)` |
| 14 | `has_legal_build` | `1` if `b > 0`, else `0` |
| 15 | `num_legal_builds_log` | `ln(1+b) / ln(32)` |

The turn and logarithmic values are not otherwise clipped. The
`deathtouch_countdown` name denotes the signed, clipped phase coordinate:
it is `-1` through turn 700, zero at turn 800, and `1` from turn 900.

`land_tick_phase` is intentionally based on `turn+1`: the actor observes time
`t`, then production resolves at `t+1`; zero therefore marks an imminent
all-owned-land production tick. `structure_parity` permits the same forecast
for the two-turn structure cycle.

`active_frac` makes board area explicit under active-masked network pooling.
It is invariant under D4, while the active plane retains the rectangle shape.

`SCALAR_ABI_VERSION` is exactly `1` and is independent of the channel
version. Increment it for any change to scalar count, order, name, dtype,
formula, constant, clipping, seat interpretation, total interpretation, or
active-cell normalization.

## Exact move legality and the eight conditional channels

For source `x=(r,c)` and engine direction `d` in
`(up,down,left,right)`:

```text
source_ok(x) = A(x) & (owner(x) == ME) & (army(x) >= 2)
dest_ok(x,d) = destination is inside the active rectangle
             & ~initial_mountains(destination)
move_legal(x,d) = source_ok(x) & dest_ok(x,d)
```

The frozen frame-zero mountain mask is the complete competition mountain map,
so this is true engine passability even when the destination is fogged.
Ownership, armies, generals, and castles do not block a destination. The
direction-last `(H,W,4)` base mask feeds the eight policy channels. The first
four are all-but-one moves. The second four are half moves with exact mask
`move_legal(x,d) & (army(x) > 2)`. At army two, all-but-one and half both move
one army in the engine, so the half alias is suppressed; this removes duplicate
probability mass and entropy without removing any reachable engine outcome.

## Action ABI 1 and codec

The engine action is an integer array in this exact field order:

```text
ACTION_FIELDS = (kind, row, col, direction, split)
engine kind: move=0, pass=1, build=2
direction: up=0, down=1, left=2, right=3
split: all-but-one=0, half=1
```

The policy type order is intentionally different:
`TYPE_NAMES = (move, build, pass)`, with semantic codes `0,1,2`.
Conditional move channels and flattening are:

```text
0 all_but_one_up       4 half_up
1 all_but_one_down     5 half_down
2 all_but_one_left     6 half_left
3 all_but_one_right    7 half_right

move_index = (direction + 4*split) * (H*W) + row*W + col
build_index = row*W + col
move flatten order = channel, row, col
build flatten order = row, col
```

Canonical encoding emits `[0,row,col,direction,split]` for a move,
`[2,row,col,0,0]` for a build, and `[1,0,0,0,0]` for pass. An invalid semantic
type or conditional index also emits the canonical `[1,0,0,0,0]` pass
sentinel. It is therefore an engine no-op and a valid Stage 11 wire line even
if accidentally forwarded; callers constructing arbitrary semantic
coordinates must retain their separate validity predicate.
The pass conditional index is ignored.

Decoding requires shape `(5,)` and an integer dtype. Moves require in-range
row, column, direction, and split. Builds require only in-range row and column;
their direction and split fields are protocol aliases and are ignored. Pass
ignores all four auxiliary fields. Decoding returns a clipped, gather-safe
conditional index plus a separate structural-validity flag. Structural
validity is distinct from legality against the current board masks.

`ACTION_ABI_VERSION` is exactly `1`. Increment it for any change to action
fields, engine or semantic codes, direction/split meaning, channel or type
order, flattening, canonicalization, accepted aliases, codec validity, masking,
normalization, log-probability, entropy, sampling, or deterministic tie
semantics.

## Hierarchical distribution and masking

The network supplies unmasked logits with exact shapes
`move=(8,H,W)`, `build=(H,W)`, and
`type=(3,)` in move/build/pass order. `training.policy.make_dist` owns
legality masking and rejects any shape mismatch.

```text
P(move action i) = P(type=move)  * P(i | move)
P(build cell j)  = P(type=build) * P(j | build)
P(pass)          = P(type=pass)
```

The type availability mask is
`[any(move_mask8), any(build_mask), true]`. For a nonempty conditional head,
illegal entries are set to exact negative infinity before log-softmax; finite
logits, however extreme, cannot defeat the mask. If a conditional mask is
empty, its stored conditional log-probabilities are finite inert zeroes, its
conditional entropy is exactly zero, and its type log-probability is exact
negative infinity. Pass is always available. These rules keep construction,
sampling, entropy, and masked reductions finite while the joint distribution
over legal engine actions still sums to one.

Sampling draws type and both conditional candidates from independent splits of
the supplied key, selects only the available sampled type, emits a canonical
engine action, and returns its joint log-probability. `log_prob` returns that
same joint value for a legal action and exact negative infinity for malformed
or structurally valid but board-illegal moves/builds. Protocol-valid pass and
build aliases receive the same probability as their canonical forms.

`entropies` returns
`(H(type), H(site|move), H(site|build))`; it is not a single joint entropy.
`greedy` chooses the maximum-probability joint engine action. Within a
conditional head, equal logits choose the smallest flat legal index. Equal
joint totals use type priority move, then build, then pass. These first-index
ties are part of ABI 1.

## D4 contract

A symmetry selector `s` must be a static Python integer in `[0,7]`:

```text
s = 0..3: rotate counter-clockwise by 90*s degrees
s = 4..7: rotate counter-clockwise by 90*(s-4) degrees, then flip left-right
```

Rotation uses NumPy/JAX `rot90` semantics on the last two axes. One CCW
coordinate step is
`(r,c;H,W) -> (W-1-c,r;W,H)`; after all rotations a reflection maps
`c -> W-1-c`. Odd rotations swap exact rectangular dimensions. Rotations
invert with `(4-s) mod 4`; every declared reflection is its own inverse.

Old directions map to new directions as follows:

| `s` | up | down | left | right |
|---:|---:|---:|---:|---:|
| 0 | up | down | left | right |
| 1 | left | right | down | up |
| 2 | down | up | right | left |
| 3 | right | left | up | down |
| 4 | up | down | right | left |
| 5 | right | left | down | up |
| 6 | down | up | left | right |
| 7 | left | right | up | down |

Planes, wire grids, every memory grid, the active mask, build mask, coordinates,
and direction codes transform together. Wire and actor scalars do not move.
Four- and eight-channel movement tensors permute direction channels as well as
spatial cells while preserving the all-but-one/half split group. Typed pytree
handling is mandatory because batched wire scalars can have two or more axes
and must not be mistaken for spatial planes.

Actions retain their engine kind. Moves transform row, column, and direction
and preserve split. Builds transform row and column and canonicalize
direction/split to zero. Pass canonicalizes to `[1,0,0,0,0]`. Flattened
conditional move and build log-probabilities are reshaped, permuted, and
flattened in ABI order without renormalization; leading batch axes and exact
negative infinities are preserved. Type probabilities remain separate and are
not transformed. The inverse helper receives the original physical dimensions
and uses the transformed dimensions internally.

For padded actor data, every transform uses the physical `21x21` canvas,
never the smaller active `H,W`. The active rectangle moves within that
canvas; for example a 180-degree rotation of an 18x21 active region occupies
the bottom 18 rows rather than being repacked at the top. Actions and
conditional heads use physical dimensions `21,21`, and transformed planes and
masks stay zero/false outside the transformed active mask. Apply one fixed
symmetry to an entire rollout sequence, including every frame, memory state,
actor input, selected action, and conditional policy output.

## Stage boundary and acceptance evidence

Stage 2 freezes preprocessing, legality, action semantics, and D4. It does not
freeze or accept the Stage 3 actor network. In particular, the current
`training.network` candidate still computes trunk mean/max pooling over the
whole physical canvas in its pool-broadcast blocks and type head. Zero actor
inputs do not make that safe because convolution biases and FiLM can create
nonzero inactive activations. Stage 3 must pass the active mask through the
network and use active-masked mean/max pooling everywhere those trunk
statistics are consumed.

A non-gating diagnostic measured about 340K feature env-steps/s against the
Stage 0 raw-environment baseline of about 3.3M. Roughly 90% of feature time is
the three 42-round geodesic fields; a single pad per relaxation round and a
fused three-field loop produced no measurable improvement after XLA. Stage 5
must account for this preprocessing cost separately; the frozen horizon is not
a throughput tuning knob.

Run the Stage 2 acceptance target, the adjacent focused suite, and the full
repository suite:

```bash
make test-stage2
make test-focused
make test
```

`make test-stage2` intentionally contains only
`tests/test_features.py`, `tests/test_policy.py`, and
`tests/test_symmetry.py`. The focused suite retains
`tests/test_network.py` as adjacent Stage 3 candidate coverage and also runs
the Stage 2 policy tests.

| Evidence | Result |
|---|---|
| Stage 2 acceptance target | `make test-stage2`: 67 passed in 40.04s. |
| Adjacent focused suite | `make test-focused`: 112 passed in 70.74s. |
| Full repository suite | `make test`: 200 passed in 98.39s. |
| Benchmark command/result | Not applicable: Stage 2 has no performance or throughput gate. |
| Base revision | `f1b8fa0`; Stage 2 diff; verified 2026-08-03. |

Acceptance requires exact build-price and engine-behavior agreement for both
seats, true move passability through fog, finite and equivariant features,
joint normalization under all move/build availability combinations, legal
sampling, exhaustive action-codec round trips, fail-closed malformed actions,
frozen greedy ties, and exact/invertible D4 behavior on 18x21, 21x18, and
padded 21x21 physical canvases.
