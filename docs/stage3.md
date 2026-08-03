# Stage 3 — dense CNN actor

This document freezes the proposed deployable actor at
`WEIGHT_ABI_VERSION = 1` and its reproducible initializer at
`INITIALIZATION_VERSION = 2`. The implementation, acceptance artifacts, and
measured results are recorded below. All acceptance gates pass, and Stage 3 is
complete as recorded on 2026-08-03.

## Actor boundary and input

`actor_forward` accepts one `ActorInputs` value rather than five unrelated
arrays. This makes the Stage 2 `active` mask a required part of every call and
keeps the actor on the wire/memory side of the privileged-state boundary.

The input contract remains unchanged:

| Field | Shape | Dtype |
|---|---:|---|
| planes | `(31,21,21)` | `float32` |
| scalars | `(16,)` | `float32` |
| move mask | `(8,21,21)` | `bool` |
| build mask | `(21,21)` | `bool` |
| active | `(21,21)` | `bool` |

The network rejects another shape or dtype instead of silently interpreting a
different ABI. Conditional logits are deliberately unmasked; legality and
normalization remain exclusively owned by `training.policy`.

## Frozen forward architecture

All activations and parameters are float32. Activations use NCHW and convolution
kernels use OIHW. Convolutions are dense cross-correlations with stride one and
explicit SAME zero padding. Both convolution and dense dot products request JAX
`Precision.HIGHEST`; this disables TF32 operands on the RTX 3090 but does not
promise bit-identical reduction order across GPU and C++. The parity fixture
therefore uses exactly representable values, while later arbitrary-weight
parity should declare a small numerical tolerance.

The spatial trunk is:

1. one dense 3x3 projection from 31 planes to 48 channels, followed by ReLU;
2. six residual blocks with dilations `1,2,4,1,2,4`;
3. two dense 3x3 convolutions per block, with FiLM and ReLU after the first;
4. active-masked pool-broadcast after one-based blocks 2, 4, and 6.

There is no normalization layer and no depthwise convolution. For block
`i`, shared scalar embedding `e`, and input `x`:

```text
h = conv3x3_i_1(x, dilation_i)
h = relu((1 + gamma_i(e)) * h + beta_i(e))
h = conv3x3_i_2(h, dilation_i)
x = relu(x + h)

if i in {2,4,6}:
    x = x + linear_i(masked_mean_max(x, active))
```

FiLM projection rows are gamma delta first, then beta. The initial gamma is
`1 + delta`. Pool vectors concatenate 48 active means followed by 48 active
maxima. For `n = sum(active)`:

```text
mean[c] = sum(x[c] where active) / max(n, 1)
max[c]  = max(x[c] where active), or 0 when n == 0
```

Every pool-broadcast site and the final type-head trunk pool uses this rule,
including when D4 moves an active rectangle away from the top-left. Intermediate
activations are not forced to zero outside `active`; only reductions and
conditional summaries exclude inactive cells. The Stage 2 input plane still
exposes the rectangle to the convolutions.

The receptive-field radius is
`1 + 2*sum(1,2,4,1,2,4) = 29`, for a 59x59 theoretical field, so the
dilated spatial path can connect opposite corners of the 21x21 canvas without
using global broadcast.

## Scalar and output heads

One shared two-layer scalar MLP is used everywhere:

```text
e = relu(linear_32(relu(linear_64(scalars))))
```

Each residual block owns only a 32-to-96 FiLM projection from `e`. The type
MLP consumes the same 32-value embedding rather than the raw scalar vector.

A 1x1 head emits eight move logits and another emits one build logit. The type
head input concatenates:

1. 48 active-masked trunk means and 48 active-masked trunk maxima;
2. the 32-value scalar embedding;
3. eight conditional-head summaries.

The summary order is:

```text
move_max, move_mean, move_log_count, move_available,
build_max, build_mean, build_log_count, build_available
```

Only legal, active sites contribute. For each head,
`log_count = log1p(number_legal) / log(32)`. An empty head contributes four
finite zeroes. Non-empty maxima use true negative infinity for masked entries,
so a legal logit below -1e9 remains the maximum when appropriate.

The 136-value type input passes through a 64-unit ReLU layer and a three-logit
`(move, build, pass)` output. It is independent of spatial log-sum-exp. At
initialization, the type bias is `log([0.90, 0.025, 0.075])` and the final
kernel uses standard deviation 0.001. When move and build are both available,
tests require initial build probability to remain in 2–3% over multiple seeds
and all competition dimensions.

## Weight and initialization contracts

`WEIGHT_ABI_VERSION` governs parameter paths, shapes, forward operations,
activation and pooling semantics, and numeric conventions. Existing weights
must fail closed if this version differs. `INITIALIZATION_VERSION` is
independent: changing how new parameters are sampled affects reproducibility
but does not make an already materialized compatible weight tree unreadable.

`named_parameters` defines export names by sorting dictionary keys and using
decimal list indices, joined with dots. Exporters must use these names rather
than framework pytree order. ABI 1 has 56 named float32 tensors and 308,396
parameters (1.176 MiB):

| Group | Tensor shapes |
|---|---|
| stem | weight `(48,31,3,3)`, bias `(48,)` |
| scalar hidden/out | `(64,16)`, `(64,)`; `(32,64)`, `(32,)` |
| each block conv | two weights `(48,48,3,3)`, two biases `(48,)` |
| each block FiLM | weight `(96,32)`, bias `(96,)` |
| blocks 2/4/6 pool | weight `(48,96)`, bias `(48,)` |
| move head | weight `(8,48,1,1)`, bias `(8,)` |
| build head | weight `(1,48,1,1)`, bias `(1,)` |
| type hidden/out | `(64,136)`, `(64,)`; `(3,64)`, `(3,)` |

Stem, residual `conv1`, scalar, and type-hidden kernels use He initialization.
Each residual `conv2` kernel uses He initialization multiplied by
`1 / sqrt(2 * len(DILATIONS)) = 1 / sqrt(12)`. This initializer-only change
keeps the residual branch trainable at the first step while damping growth
through six unnormalized blocks; it changed `INITIALIZATION_VERSION` from 1 to
2 without changing `WEIGHT_ABI_VERSION`.

The initializer change was evaluated with the same seeded random-input
diagnostic used for version 1:

| Initializer | Stem std | Post-block std, blocks 1–6 | Absolute maximum |
|---|---:|---|---:|
| v1 | 0.7527 | 0.97, 1.26, 1.89, 3.44, 5.64, 7.97 | 42.4 |
| v2 | 0.7527 | 0.75, 0.75, 0.78, 0.84, 0.90, 0.90 | 6.88 |

At version 2, per-block parameter-gradient `|grad|` RMS ranged from `4.96e-3`
to `1.64e-2` for `conv1` and from `3.03e-2` to `5.32e-2` for `conv2`. These
nonzero initialization-time gradients show that the `1 / sqrt(12)` scaling
damped residual growth without the dead-first-step behavior of zero-initialized
`conv2`. These are not early-PPO measurements; Stage 6 must record those
separately. FiLM and pool projections start at zero, conditional-head kernels
are scaled by 0.01, and the type-output kernel uses standard deviation 0.001.

## C++ parity fixture

`tests/goldens/stage3_actor_v1.txt` is a versioned ASCII fixture. It records
the wire, memory, channel, scalar, action, weight, and initialization versions.
Every parameter element starts at `PARAMETER_DEFAULT`; named row-major flat
overrides then define the complete tree. This is intentionally sparse rather
than an opaque framework archive.

The fixture uses an 18x20 active rectangle shifted to rows 3–20 and columns
1–20. Its 148 nonzero parameter elements exercise weights and biases in the
stem, shared scalar MLP, both convolutions and FiLM in all six blocks, all three
pool projections, both spatial heads, and the type MLP. Distinct exactly
representable coefficients distinguish the FiLM halves, all eight move
channels, and the move and build heads. The channel-0 route produces final
trunk values `36265` on active cells and `35536` outside. An otherwise unused
off-center stem route in channel 1 is nonuniform on active cells, with exact
mean `19` and maximum `20`; this makes the final trunk mean/max order
observable without changing the spatial heads. For move channel `c` in
`0..7`:

```text
move[c] active   = (c + 1) * 36265 + (c + 10)
move[c] inactive = (c + 1) * 35536 + (c + 10)
build active/inactive = 145161, 142245
type logits           = 2601087, 5202165, 7803245
```

Both conditional masks contain 31 active entries. The move-channel mixture
has exact maximum `290137` and mean `72541`; the build maximum and mean are
both `145161`. For both heads, `log1p(31) / log(32)` is exactly `1.0f` in the
pinned float32 execution. Nineteen distinct power-of-two coefficients connect
the trunk probes, scalar embedding, and all eight summary slots to the type
hidden unit. Every product, partial sum, and final expected integer stays below
`2^24`. Stage 11 must verify the same identity through its chosen C++ math path
rather than assuming separate system `log1p` and `log` entry points are
universally bit-equivalent.

Dedicated negative sentinel routes exercise all 16 activation sites: scalar
hidden/out, stem, FiLM and residual ReLU in each of six blocks, and type hidden.
Every canonical preactivation contains a negative value, and omitting any one
ReLU—or all of them—changes the expected type output. A separate post-ReLU
negative pool broadcast and downstream detector make injecting the pool before
the residual ReLU observable independently at blocks 2, 4, and 6.

This fixture freezes `rtol = 0` and `atol = 0`. It is an exact-output sentinel
for the specifically exercised routes and ordering choices, not proof of every
operation or the tolerance for later arbitrary learned weights. Mutation tests
verify that omitting bias addition, swapping FiLM gamma/beta halves, reversing
move channels, swapping the move/build heads, swapping the move/build summary
blocks, swapping the final trunk mean/max halves, using `log(2)` as the count
denominator, or using `log(n)` instead of `log1p(n)` changes the relevant
expected outputs. The activation and pool-order mutations above are checked as
separate code-path mutations because no parameter permutation represents them.

Passing this sparse fixture is not exhaustive actor parity. In particular, it
does not distinguish build-summary max from mean because the canonical build
logits are spatially uniform; it does not independently localize mean/max
wiring at each intermediate pool injection; and it does not cover empty-head
fallbacks, negative conditional-head masked maxima, legal counts other than 31,
every plane/scalar/trunk channel, every off-center or dilated kernel position,
or arbitrary learned-weight reduction tolerance. Stage 11 must retain the
semantic unit tests and add layerwise and arbitrary-weight comparisons; exact
zero tolerance applies only to this engineered fixture.

The parser requires `MOVE_MASK` and `BUILD_MASK` to be subsets of
`ACTIVE_RECT`. The actor's defensive second AND with `active` is therefore
deliberately unobservable in this well-formed parity fixture: including or
omitting it has identical behavior on every accepted fixture. Malformed-caller
behavior is outside this artifact's parity domain.

The parser rejects ABI mismatches, unknown tensor names, duplicate overrides,
and out-of-range flat indices. Regenerate only after an intentional contract
change:

```bash
make stage3-golden
make stage3-golden-update
```

`make stage3-golden` checks canonical bytes and exact JAX forward output and
prints the fixture SHA-256. Record that digest in this document only after the
check has actually run.

## Benchmark harness

`scripts/stage3_benchmark.py` is a measurement harness, not the reusable
Stage 5 collector. Inside one JIT-compiled scan, every environment turn:

- builds both perspective-relative wire frames;
- maintains separate memory for both seats, including auto-reset selection;
- creates both Stage 2 actor inputs;
- runs both actors and hierarchical policies;
- selects legal greedy actions and feeds them to `GeneralsEnv.step`.

Actions also remain in scan output, and they causally determine the next state,
so actor inference cannot be optimized away. The script reports map/setup time,
compile plus first rollout separately, steady environment steps/second, and
twice that rate as actor decisions/second. Raw sample durations and repetition
counts make each derived rate auditable. The default batch sweep is 512–8192
and reports memory failures as skips.

```bash
make bench-stage3
```

GPU throughput is a training-system measurement. It is not evidence for the
future one-core C++ p99 latency gate.

The 2026-08-03 RTX 3090 sweep measured:

| Batch | Env steps/s | Actor decisions/s | Compile + first rollout |
|---:|---:|---:|---:|
| 512 | 22,598 | 45,197 | 6.2 s |
| 1,024 | 21,168 | 42,335 | 6.9 s |
| 2,048 | 22,591 | 45,183 | 8.4 s |
| 4,096 | 22,416 | 44,831 | 11.5 s |
| 8,192 | 21,558 | 43,116 | 19.8 s |

The flat 16x batch sweep is consistent with this GPU being saturated by batch
512. The peak rate corresponds to about 67,794 1,200-turn-equivalent games per
hour; it is not a measured completed-games/hour rate.

A separate batch-1,024 timing split measured:

| Component | Time | Component env steps/s | Share |
|---|---:|---:|---:|
| features | 2.64 ms | 387,719 | 5.9% |
| actor | 41.82 ms | 24,484 | 93.4% |
| `env.step` | 0.29 ms | 3,483,811 | 0.7% |

Actor time was 15.8x feature time, making the current loop actor-bound rather
than distance-feature-bound. In this same RTX 3090 configuration,
`Precision.HIGHEST` took 41.82 ms versus 42.37 ms for `Precision.DEFAULT`
(`DEFAULT` delivered 0.99x the throughput), so there was no measurable Ampere
penalty. This is one measured configuration, not a universal hardware claim.

## Acceptance status

The intended acceptance commands are:

```bash
make stage3-golden
make test-stage3
make test-focused
make test
make bench-stage3
git diff --check
```

`tests/test_network.py` covers the full parameter manifest, all 16 competition
dimensions, shifted active pooling at every injection, policy sampling,
log-probability and entropy finiteness, ordinary/no-move/build gradients,
the 2–3% build prior, shared-scalar conditioning, and actual opposite-corner
influence. The three gradient scenarios pin their legal move/build counts to
ordinary `(8,0)`, no-move `(0,0)`, and build-eligible `(8,1)`, preventing their
labels from becoming vacuous. `tests/test_stage3_golden.py` owns the parity
artifact.

### Initial evaluation — superseded candidate

The first 2026-08-03 evaluation recorded the following results:

| Command | Result |
|---|---|
| `make stage3-golden` | pass; superseded SHA-256 `54e9a7b8e7f416f6475ac9f8cd936222c6a0d7f2faaddd5b4d2181c429ed5518` |
| `make test-stage3` | pass; 25 tests in 23.0 s |
| `make test-focused` | fail; 1 failed, 127 passed in 72.7 s |
| `make test` | fail; 1 failed, 215 passed in 100.1 s |
| `make bench-stage3` | pass; RTX 3090 results above |
| `git diff --check` | clean |

Both suite failures were the same stale Stage 2 assertion that
`training.network` re-exported `move_mask_to_channels`. That helper now belongs
to feature construction, so the initial candidate failed cross-cut acceptance.
The follow-up removes only that obsolete assertion and adds the Stage 2 policy
suite to `make test-stage3` so the stage-local gate cannot hide the regression.

### First follow-up verification — superseded fixture

After the cross-stage fix, fixture hardening, and initializer-version bump, the
2026-08-03 CPU verification recorded:

| Command | Result |
|---|---|
| `make stage3-golden` | pass; superseded SHA-256 `4a7e3090eb2de6c3f8007340bf9363cdf5bf621476bdf099e43bfea00fc73420` |
| `make test-stage3` | pass; 49 tests in 31.40 s |
| `make test-focused` | pass; 133 tests in 72.93 s |
| `make test` | pass; 221 tests in 101.60 s |
| `git diff --check` | clean |

Further review found four type-input blind spots in that fixture. The second
hardening pass made the final trunk halves and conditional-summary blocks
order-sensitive and routed both normalized log-counts into the type output.

### Second fixture-hardening verification — superseded fixture

| Command | Result |
|---|---|
| `make stage3-golden` | pass; superseded SHA-256 `0076feded47fe6ee775e05a594285f525f389ad91f4a70514673f8463a7f9613` |
| `make test-stage3` | pass; 53 tests in 31.72 s |
| `make test-focused` | pass; 137 tests in 74.08 s |
| `make test` | pass; 225 tests in 102.65 s |
| `git diff --check` | clean |

Further review found that every ReLU was a no-op and that pool placement was
not observable. The third hardening pass added independent activation and
pool-order sentinels without changing the actor graph or ABI.

### Third fixture-hardening verification and Stage 3 completion

| Command | Result |
|---|---|
| `make stage3-golden` | pass; SHA-256 `83954fa7118183288f9db716c3e596c4933c267ebb14fb44d0231fc5c969165f` |
| `make test-stage3` | pass; 75 tests in 33.42 s |
| `make test-focused` | pass; 159 tests in 74.98 s |
| `make test` | pass; 247 tests in 103.51 s |
| `git diff --check` | clean |

The GPU sweep predates the initializer-only version-2 adjustment, but the
forward graph, parameter shapes, operations, and benchmark workload are
unchanged, so it remains the accepted Stage 3 architecture measurement. All
Stage 3 acceptance gates now pass. Stage 3 is complete; Stage 4 may begin from
`WEIGHT_ABI_VERSION = 1` and `INITIALIZATION_VERSION = 2`. Stage 4 critic work
and Stage 5 collector implementation remain outside this completed stage.
