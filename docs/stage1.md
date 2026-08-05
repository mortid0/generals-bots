# Stage 1 — wire mirror and memory automaton

This document freezes the actor-visible wire and memory contract at
`WIRE_ABI_VERSION = 1` and `MEMORY_ABI_VERSION = 1`; the final section records
the acceptance evidence for the Stage 1 integration.

## Actor information boundary

At inference time the actor may consume only:

- the handshake player/seat and real board dimensions `(H, W)`;
- the current perspective-relative `WireFrame` received from stdin; and
- that player's persistent `MemoryState` derived exclusively from earlier
  `WireFrame` values.

The exact global land and army totals in a frame are legal actor inputs because
the competition wire publishes them. The actor, its feature builders, legal
masks, policy, exported weights, and eventual C++ replay path must not receive a
`GameState`, the other player's observation or memory, true fogged ownership or
armies, the hidden general location, generator metadata beyond `(H, W)`, or any
other simulator-only state. `training.wire.encode_wire(Observation)` is a
training-side boundary adapter used to reproduce the protocol; the actor starts
at its `WireFrame` result. Privileged state may later be used by the
training-only critic, reward shaping, curricula, or teacher targets, but none of
those values may enter actor inputs or exports.

## Wire ABI 1

`training.wire.WireFrame` is a `NamedTuple`. Field order is ABI-significant:

| Index | Field | Per-frame shape | Exact dtype | Meaning |
|---:|---|---|---|---|
| 0 | `type_grid` | `(H, W)` | `int32` | Protocol cell-type code. |
| 1 | `owner_grid` | `(H, W)` | `int32` | Perspective-relative owner code. |
| 2 | `army_grid` | `(H, W)` | `int32` | Exact visible army, zero outside visibility. |
| 3 | `turn` | `()` | `int32` | Current protocol turn. |
| 4 | `my_land` | `()` | `int32` | Exact global land total for this actor. |
| 5 | `my_army` | `()` | `int32` | Exact global army total for this actor. |
| 6 | `opp_land` | `()` | `int32` | Exact global opponent land total. |
| 7 | `opp_army` | `()` | `int32` | Exact global opponent army total. |

Batched use prepends identical batch dimensions: the grids have shape
`(..., H, W)` and the five scalars have shape `(...)`. It does not change field
order or dtype.

Cell-type codes are `TYPE_FOG=0`, `TYPE_PLAIN=1`, `TYPE_MOUNTAIN=2`,
`TYPE_CASTLE=3`, `TYPE_GENERAL=4`, and `TYPE_STRUCTURE_IN_FOG=5`. Owner codes
are `OWNER_NEUTRAL=0` (neutral or unknown), `OWNER_ME=1`, and `OWNER_OPP=2`.
Owner identity is already perspective-relative; handshake seat must not be
used to reinterpret these codes.

The engine's textual frame has the five scalars in the order shown above,
followed by all rows of `type_grid`, all rows of `owner_grid`, and all rows of
`army_grid`. Type construction uses this overwrite order, with later writes
winning: plain, ordinary fog, structure-in-fog, mountain, castle, general.
Consequently a hidden enemy general is ordinary `FOG`, not
`STRUCTURE_IN_FOG`.

`WIRE_ABI_VERSION` is exactly `1`. Increment it whenever any `WireFrame` field,
field order, dtype, shape convention, code value, visibility meaning, scalar
meaning, or protocol-to-frame mapping changes. A refactor that preserves all
of those does not require a bump. Checkpoints, continuation artifacts that
contain frames, generated goldens, and Stage 11 exports must record the wire
version and consumers must require exact equality before interpreting data.

## Memory ABI 1

`training.memory.MemoryState` is also a `NamedTuple`. Every per-player field has
shape `(H, W)` (or `(..., H, W)` under batching), and its order is
ABI-significant:

| Index | Field | Exact dtype | Invariant |
|---:|---|---|---|
| 0 | `initial_mountains` | `bool` | Complete frame-zero mountain mask; frozen thereafter. |
| 1 | `known_castles` | `bool` | Monotone set of directly seen or safely inferred castles. |
| 2 | `enemy_general` | `bool` | Monotone discovered enemy-general location. |
| 3 | `last_owner` | `int32` | Last visible perspective owner; valid where `ever_seen`. |
| 4 | `last_army` | `int32` | Last visible army; valid where `ever_seen`. |
| 5 | `turns_since_seen` | `int32` | Zero when visible; saturated age otherwise. |
| 6 | `ever_seen` | `bool` | Monotone mask of cells ever directly visible. |

`MEMORY_ABI_VERSION` is exactly `1` and is independent of the wire version.
Increment it when a memory field, order, dtype, shape convention, sentinel,
transition, initialization, reset, or snapshot interpretation changes. A wire
change need not pretend to be a memory change, or vice versa; an artifact must
store and validate both versions independently and fail closed on either
mismatch.

### Initialization and transition

`blank((H, W))` initializes every Boolean mask false, `last_owner` and
`last_army` to zero, and `turns_since_seen` to the `NEVER_SEEN = 10000`
sentinel. A cell's remembered owner/army is meaningful only where `ever_seen`
is true.

For a frame, define:

```text
visible = type_grid not in {FOG, STRUCTURE_IN_FOG}
```

`init_from_frame(frame0)` starts from blank memory, sets
`initial_mountains`, and then applies the ordinary observation transition once.
`update(memory, frame)` applies that transition while passing
`initial_mountains` through unchanged:

```text
known_castles' = known_castles
               | (type_grid == CASTLE)
               | ((type_grid == STRUCTURE_IN_FOG) & ~initial_mountains)

enemy_general' = enemy_general
               | ((type_grid == GENERAL) & (owner_grid == OPP))

last_owner' = owner_grid where visible, else last_owner
last_army'  = army_grid  where visible, else last_army

turns_since_seen' = 0 where visible,
                    min(turns_since_seen + 1, 10000) otherwise

ever_seen' = ever_seen | visible
```

Thus a fogged cell ages but wire zeros do not overwrite its remembered owner
or army. Castle identity survives capture and re-fogging, and a discovered
enemy general remains known after it leaves visibility.

### Competition-only frame-zero inference

For a genuine new episode, before either player has acted:

```text
initial_mountains = (type_grid == MOUNTAIN)
                  | (type_grid == STRUCTURE_IN_FOG)
```

This is sound only for `mode="competition"`: neutral castles are stripped
before the initial observation, neither player could have built yet, every
mountain is either visible as `MOUNTAIN` or hidden as
`STRUCTURE_IN_FOG`, and an invisible general is ordinary `FOG`. The resulting
complete mountain mask is frozen for the episode. On later frames a structure
silhouette on an initial-mountain cell remains a mountain; a silhouette
elsewhere is a built castle, even when that cell was previously seen as plain.

`init_from_frame` treats `turn == 0` as a production and traced-call
precondition. It deliberately does not inspect a concrete JAX turn from Python
on the default path, because doing so forces a device synchronization on every
reset. With `jax_enable_checks` enabled, an eager non-traced call rejects a
nonzero turn for reference/debug diagnosis. Do not apply this inference to
custom rulesets with neutral initial castles, to an arbitrary mid-game frame,
or to the first frame seen after reconnecting.

### Training padding versus deployment dimensions

Competition training states are padded to the environment maximum. On a
generated `(H, W)` board smaller than that maximum, the padding band is marked
in `state.mountains`, is encoded as mountains in the frame-zero wire, and is
therefore included in `initial_mountains`. This equality is intentional:
`initial_mountains == state.mountains` over the full padded array.

The real dimensions still come from `GameState.grid_dims` during training and
from the handshake during deployment. The deployed wire has exactly `(H, W)`
cells and no padding band. Stage 2 must use the real-dimension mask when
building actor features so synthetic training padding is never presented as a
real discovered-mountain feature. The exact-size 18x21 golden scenario also
exercises the deployment representation without padding.

## Episode resets, partial batches, and continuation snapshots

A fresh auto-reset computes `fresh = init_from_frame(new_frame0)` and selects
that state. No bit of the prior episode's memory may cross the boundary.

For batched collectors,
`reset_or_update(reset_mem, mem, frame, was_reset)` has this exact behavior for
each batch element:

```text
was_reset == true  -> reset_mem
was_reset == false -> update(mem, frame)
```

`was_reset` is Boolean and has exactly the batch dimensions. Selection appends
two singleton spatial axes so masks such as `(B,)` or `(B1, B2)` broadcast over
memory leaves `(B, H, W)` or `(B1, B2, H, W)`. A scalar mask works only for an
unbatched state. A missing or extra mask axis, a mismatched batch shape, or
mismatched reset/update leaf shapes is rejected instead of being allowed to
broadcast accidentally. Mixed batches therefore reset only selected elements
and advance every other element exactly once.

A `ContinuationSnapshot` is the typed post-observation pair of a `WireFrame`
and `MemoryState`, with both ABI versions stored as static metadata.
`init_snapshot(frame0)` and `update_snapshot(memory, frame)` each store memory
*after* observing their frame exactly once. `resume(snapshot)` validates both
ABI versions and returns the stored pair without applying a transition. The
first new memory transition consumes frame `t+1`. Re-observing stored frame
`t` would incorrectly add a second unit of age to every fogged cell. Because
the version metadata is static pytree data, mismatches also fail closed when
`resume` is used through `jit` or `vmap`. Snapshot equality and hashing use
object identity, so snapshots can be dictionary/cache keys and static JAX
arguments without comparing array payloads; compare their frame and memory
trees explicitly when payload equality is required.

In a mixed reset path, `reset_mem` may therefore be either freshly initialized
memory or the restored memory returned by `resume(snapshot)`. For a
continuation element, `was_reset=true` selects that memory unchanged even if
`frame` is the stored snapshot frame. Persist the typed snapshot itself;
constructing an unversioned raw `(frame, memory)` continuation is outside this
contract.

## Plain-text golden contract

The canonical fixture is `tests/goldens/stage1_memory_v1.txt`, generated by
`scripts/stage1_golden.py`. It is ASCII text containing only decimal integers,
identifiers, spaces, and newlines. Grids are row-major: a grid keyword is
followed by exactly `H` rows, each containing exactly `W` space-separated
integers. Boolean grids use `0` and `1`. Its grammar is:

```text
STAGE1_GOLDEN 1
WIRE_ABI_VERSION 1
MEMORY_ABI_VERSION 1
NEVER_SEEN 10000
SCENARIO_COUNT <scenario_count>

SCENARIO <scenario_id> <H> <W> <step_count>
STEP <zero_based_index> <INIT|UPDATE|RESET|RESUME> <step_id>
FRAME <turn> <my_land> <my_army> <opp_land> <opp_army>
TYPE
<H rows of W integers>
OWNER
<H rows of W integers>
ARMY
<H rows of W integers>
EXPECTED
INITIAL_MOUNTAINS
<H rows of W 0-or-1 integers>
KNOWN_CASTLES
<H rows of W 0-or-1 integers>
ENEMY_GENERAL
<H rows of W 0-or-1 integers>
LAST_OWNER
<H rows of W integers>
LAST_ARMY
<H rows of W integers>
TURNS_SINCE_SEEN
<H rows of W integers>
EVER_SEEN
<H rows of W 0-or-1 integers>
END_STEP
[additional STEP blocks]
END_SCENARIO
[additional SCENARIO blocks]
END_STAGE1_GOLDEN
```

Counts, dimensions, zero-based step indices, keywords, ABI values, and the
sentinel are part of the format and are validated, not ignored. Type, owner,
and remembered-owner codes must be declared ABI values; Boolean grids must be
0 or 1; armies must be nonnegative int32 values; age must be in
`[0, NEVER_SEEN]`; and frame scalars must be nonnegative int32 values. Parsed
wire fields and integer memory fields are constructed as `int32`, Boolean
memory fields as `bool`, and replay compares dtype as well as shape and value.
Scenario and step identifiers are labels for diagnostics; readers must not
derive transition behavior from their spelling. No Python/JAX serialization
or floating-point parsing is involved.

The later C++ parity test should parse each frame into the ABI-ordered
`WireFrame`, maintain one `MemoryState` per scenario, and interpret operations
as follows:

- `INIT`: start a genuine episode with `init_from_frame(frame)`.
- `UPDATE`: apply `update(memory, frame)` exactly once.
- `RESET`: discard the previous state and use `init_from_frame(frame)`.
- `RESUME`: perform no observation transition. The frame intentionally repeats
  the typed snapshot frame and memory must remain byte-for-byte/elements-wise
  equal; the following `UPDATE` demonstrates that fog ages only once.

After every operation, compare all seven fields against the `EXPECTED` grids
element by element. Reject a fixture before replay if either ABI version or
`NEVER_SEEN` differs from the compiled constants, and reject missing, extra,
mis-sized, or out-of-range grammar elements rather than accepting a partial
fixture.

## Reproduction and acceptance evidence

Regenerate and check the committed fixture using the exact CLI documented by
the generator:

```bash
.venv-cpu/bin/python scripts/stage1_golden.py
.venv-cpu/bin/python scripts/stage1_golden.py --check
```

The default output is `tests/goldens/stage1_memory_v1.txt`; `--output PATH`
selects a different target. Generation writes the canonical bytes. Check mode
regenerates those bytes in memory, compares them with the selected fixture, and
fails on missing or stale content without rewriting it. Alongside the compact
semantic cases, the fixture contains a 43-step, engine-derived, exact 18x21
trajectory from an untouched generated competition opening. Every transition
uses public `GeneralsEnv.step` with a singleton reset pool, so later competition
modifier composition changes make fixture check mode fail instead of silently
bypassing the modifier. A real frontier capture makes exactly three previously
visible cells re-enter fog, then ages them from 1 through 15.

This opening scenario covers competition-sized mountains, visibility
transitions, and fog aging while deliberately ending before either persistent
discovery. Stage 11 extends the same canonical fixture with a second,
engine-derived 18x21 trajectory. Player 0 waits for production, advances seven
walking steps, builds a real castle under the competition price rule, waits for
that castle to produce enough army, and advances until the enemy general is
visible. The 123 contiguous frames make both `known_castles` and
`enemy_general` nonzero and retain the complete post-observation memory for
the C++ replay consumer.

Run the Stage 1 acceptance tests and the repository suite:

```bash
make stage1-golden
make test-stage1
make test-focused
make test
```

Final evidence:

| Evidence | Result |
|---|---|
| Golden regeneration/check command and fixture digest | Stage 11 extension: `make stage1-golden` passed; `sha256=3316b5048fa7744875d9902edad291a2dbd5c8e3f69834bba8549990e147d549`. |
| Stage 1 focused tests | `make test-stage1`: 36 passed in 21.65s. Adjacent early-stage suite, `make test-focused`: 55 passed in 40.26s. |
| Full repository test suite | `make test`: 143 passed in 69.43s. |
| Benchmark command/result | Not applicable: Stage 1 has no performance or throughput gate. |
| Integration identifier and verification date | Stage 1 integration based on `9f8907b`; verified 2026-08-02. |

The acceptance evidence must show that protocol-oracle trajectories match
`competition/protocol.py`, every required memory scenario and D4 transform
passes, partial batched resets isolate the selected elements, continuation
resume does not double-observe, fixture check mode reports no drift, and actor
feature entry points do not accept privileged `GameState` in place of a
`WireFrame`.
