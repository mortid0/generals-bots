# Stage 11 — export and C++ inference target

Updated 2026-08-05 America/Los_Angeles. The Stage 11 implementation is in
place: versioned actor export, wire-only deployment tactics, strict
submission-process harness, full-path benchmark, standalone C++ target, and
executable Python/C++ parity. The local source-only build, fixture parity,
protocol/legality replay, closed-loop fixture stress, and eight-way latency
gates are recorded below.
Stage 11 remains in progress because this worktree has no trained deployment
weights, g++ 12.2 is unavailable on this host, and the eventual champion still
needs retained full-game arena-image stress evidence.

There is no trained Stage 7–11 actor or checked-in `weights.bin` in this
worktree. The exporter can deliberately create initialized fixture weights for
tests, but those weights are not trained, are not a gameplay candidate, and
must never be described as one.

## Actor export format

`training.actor_export` owns format version 1. It accepts exactly the current
canonical actor tree from `training.network.named_parameters` and writes one
dependency-free binary:

| Bytes | Meaning |
|---:|---|
| 16 | Magic `GENBOT_ACTOR\0\0\0\0` |
| 22 little-endian `u32` values | Format/header and wire, memory, channel, scalar, action, tactical, deployment-adapter, weight, board, model, and tensor-count metadata |
| 2 little-endian `u64` values | Total parameter count and tensor-section byte count |
| Variable | Canonical tensor records |
| 32 | SHA-256 of every preceding byte |

Each tensor record is, without alignment padding:

1. an ASCII name length (`u16`), rank (`u8`), and dtype code (`u8`);
2. one little-endian `u32` per dimension;
3. element and data-byte counts as little-endian `u64` values;
4. contiguous row-major little-endian IEEE-754 float32 data.

Dtype code 1 is the only accepted dtype. The Python reader and C++ loader
fail closed on a wrong version or fixed dimension, name/order/shape/dtype/count
drift, a non-finite value, truncation, trailing data, or a digest mismatch.
That strictness is intentional: format 1 is a frozen deployment ABI, not a
self-describing invitation to run an unknown architecture. The Python writer
validates the finished bytes and publishes them with a temporary file,
`fsync`, atomic replacement, and parent-directory `fsync`.

`scripts/stage11_export.py` loads only a canonical base
`training.checkpoint`. A Stage 10 outer envelope must first be exported to
that canonical base format through the Stage 10 tooling. The alternate
`--fixture-seed` source is explicitly testing-only.

## Deployment knowledge boundary

`training.deployment` is the Python reference for the state available to a
deployed actor and its bounded Stage 9 tactical resolver. Its inputs are only:

- the current perspective-relative wire frame;
- the persistent actor `MemoryState`;
- the exact active height and width; and
- the absolute seat from the handshake.

The adapter does not receive simulator state. A cell is currently known only
when it lies inside the active rectangle and is neither fog nor
structure-in-fog. Unknown armies become zero and unknown ownership stays
neutral. Absolute ownership and general-position planes are reconstructed from
the handshake seat, and the enemy general exists only after the memory
automaton has actually discovered it. Bottom/right 21×21 padding is
impassable.

The tactical candidate set is limited to known local sources and destinations.
Under the competition visibility rule, cells adjacent to visible own
territory or the own general are visible, so changing remembered hidden
owner/army values cannot affect a deployment tactical decision. Adapter
version 1 is stored in every actor export so a Python/C++ reconstruction
contract change cannot silently reuse old weights.

## C++ target and inference contract

The dedicated target is `competition/agents/my_bot_cpp/`. In the current
snapshot its implemented core is:

| File | Responsibility |
|---|---|
| `memory.hpp` | Exact-size observation representation, 21×21 padded memory automaton, and action representation |
| `features.hpp` | The frozen 31 feature planes, 16 scalars, finite move/build masks, distances/threats, and D4 input/action transforms |
| `model.hpp` | Strict export loader, packed float32 convolution with runtime AVX2/FMA dispatch and portable fallback, cached layers, FiLM/global broadcast, hierarchical decode, and D4 aggregation |
| `tactical.hpp` | Wire-only deathtouch/mutual-capture candidate search and exact fallback validation |
| `sha256.hpp` | Self-contained weight authentication |
| `agent.hpp` | Model/fallback selection, 1/2/4/8-way D4, EMA deadline guard, tactical application, and final finite/legality guards |
| `main.cpp` | Bounded recoverable frame parser and the exactly-one-flushed-action loop |
| `parity.cpp` | Scriptable memory/tensor/action dumps plus versioned tactical resolver/outcome batch surfaces |
| `build.sh` | Dependency-free C++17 production or parity build |
| `run.sh` | Submission wrapper that self-builds a missing agent and executes it from its own directory |

A generated `weights.bin` is a deployment input, not source code, and no
trained one exists here. The agent looks for `GENBOT_ACTOR_WEIGHTS` and
otherwise opens `weights.bin` relative to the target directory established by
`run.sh`.

The model path is float32 first. It implements the frozen 21×21 actor with a
48-channel stem/trunk, six dilated residual blocks, scalar FiLM, the three
global broadcasts, move/build heads, masked summaries, and the hierarchical
type head. The loader authenticates the complete binary before setting the
model ready. Load-time packing makes output channels contiguous, forward passes
reuse residual buffers and cached layer pointers instead of repeated map
lookups, and x86 builds dispatch AVX2/FMA only after checking the host CPU.
Non-AVX and non-x86 hosts retain the portable convolution; parity tests force
that path with `GENBOT_DISABLE_SIMD=1` and compare its traces, log-probabilities,
and actions with the dispatched path. Production uses `-O3` without `-march`.

An absent, corrupt, incompatible, or non-finite weight file is recoverable.
The loader reports the failure only to stderr and never marks a partially
loaded model ready. Runtime non-finite outputs or a decoded illegal action also
fall back. The wire-only heuristic scans row, column, then direction, remembers
the first legal full-army move, scores safely stronger moves by source army
with frozen visible-neutral/opponent multipliers, and otherwise uses the first
move or canonical pass. Tactical resolution applies after network/heuristic
selection, and a final legality guard returns to the heuristic if needed.
An EMA guard enters before repeated full-model latency can consume the 150 ms
deadline, uses the sub-millisecond heuristic while retaining tactical finishes,
and periodically probes for recovery. Malformed observation frames consume
their fixed line budget, emit canonical pass, and continue when synchronization
is recoverable. A malformed handshake still exits because dimensions are not
available to recover the stream.

Eight-way inference is the measured shipping default. `GENBOT_D4_ENSEMBLE`
accepts exactly `1`, `2`, `4`, or `8`; two-way uses identity plus reflection,
four-way uses the rotations, and eight-way covers the full group. The D4 path
transforms the complete actor input and legality masks, evaluates every
orientation, inverse-maps cells and directions, and averages type,
conditional-move, and conditional-build log-probabilities separately before
hierarchical action decode. It does not average flattened joint logits. The
runtime guard supplies a degradation path on a materially slower or contended
arena core.

## Submission-fidelity harness

`competition.submission_fidelity.SubmissionHarness` starts one `run.sh`,
sends the three-integer handshake once, and then sends one observation at a
time. Its defaults are a 10-second first reply deadline, 150-millisecond later
reply deadline, 50-fault limit, 2-millisecond extra-line grace poll, and
4,096-byte reply bound.

One syntactically valid reply is exactly five signed ASCII int32 values on one
line. The harness deliberately leaves game legality to the engine. A missing
or late line, malformed/oversized line, extra line, or unsolicited
pre-observation output consumes one fault and adjudicates that frame as
canonical pass. A timed-out observation accrues stale-reply debt: its eventual
line is discarded before any later reply can be accepted, without charging a
second fault. Because replies carry no turn identifier, debt remains
conservative if the old line never arrives. Child stdin and stdout are both
nonblocking and share the turn deadline, so a bot that stops reading cannot
hang the runner on a full pipe. A process crash or closed pipe forfeits
immediately; reaching the configured fault limit forfeits. Shutdown closes
stdin, then terminates/kills a child that does not exit within the configured
bound.

The command-line driver splits a frame as one scalar line plus exactly
`3 * height` grid rows. It prints only the adjudicated action stream on
stdout and writes fault/forfeit diagnostics to stderr. This is a protocol
harness, not a replacement for engine legality and stress-match checks.

## Commands

Run the Stage 11 Python contract tests:

```bash
make test-stage11
```

Export an actor from a canonical trained base checkpoint:

```bash
.venv-cpu/bin/python scripts/stage11_export.py \
  --checkpoint artifacts/checkpoints/champion.checkpoint \
  --output competition/agents/my_bot_cpp/weights.bin
```

Create deterministic initialized weights only for export/loader tests:

```bash
.venv-cpu/bin/python scripts/stage11_export.py \
  --fixture-seed 0 \
  --output /tmp/stage11-fixture-weights.bin
```

Build the standalone agent, then replay recorded frames through the strict
subprocess boundary:

```bash
bash competition/agents/my_bot_cpp/build.sh

.venv-cpu/bin/python competition/submission_fidelity.py \
  competition/agents/my_bot_cpp/run.sh \
  --player-id 0 --height 18 --width 21 \
  --frames artifacts/stage11/frames.txt
```

Build the scriptable C++ parity surface:

```bash
bash competition/agents/my_bot_cpp/build.sh parity

competition/agents/my_bot_cpp/parity \
  memory-golden tests/goldens/stage1_memory_v1.txt

competition/agents/my_bot_cpp/parity tactical-selftest
```

Its `dump WEIGHTS_PATH` mode accepts an ordinary handshake and one or more
ordinary frames on stdin. For every frame it emits padded memory, named
features/scalars, active and legality masks, selected network intermediates,
raw logits, conditional log-probabilities, network/tactical/final actions, and
tactical metadata. It is the machine-readable C++ half of parity; these
commands alone do not compare the dump with JAX or establish tolerances.
`tactical-batch` accepts serialized wire-frame, complete padded-memory, and
fallback triples and emits action plus every resolver metadata field.
`tactical-outcome-batch` accepts grouped tactical states and joint actions and
emits move order and outcome. Both streams carry an explicit version token.

The benchmark generates one deterministic contiguous 1,200-frame 18×21
competition workload plus a separate six-frame turn-800 contact workload. It
reports process-start and first-reply separately, and times the later end-to-end
write/flush, parse, memory, features, inference, tactical, format, flush, and
strict-read path. An untimed parity sidecar requires real C++ engagement and
override counts on the contact workload. Workload generation and Python audits
are outside the steady-state percentiles. The benchmark explicitly raises and
reports the EMA threshold and unsets the SIMD test override so heuristic bypass
cannot mask raw model cost. It can pin the child to one core and measure 1, 2,
4, 8, both endpoints, or all modes:

```bash
make bench-stage11

.venv-cpu/bin/python scripts/stage11_benchmark.py \
  --weights /tmp/stage11-fixture-weights.bin \
  --ensemble all --cpu-core 0
```

`make bench-stage11` first exports deterministic untrained fixture weights to
`/tmp/generals-bots-stage11-benchmark-fixture.bin`, then measures the shipping
eight-way default. `STAGE11_BENCH_WEIGHTS` and `STAGE11_BENCH_ARGS` can override
that path and append benchmark options. The automated
pass criterion is complete replay, no protocol faults, no illegal actions,
steady-state p99 at or below 100 ms against the 150 ms later deadline, zero
tactical engagement on the quiet replay, and nonzero audited C++ engagement
and overrides on the contact replay. Build eligibility is reported honestly;
a dedicated build-biased export test sends actual build actions through the
production binary and the same benchmark harness.

The latency replay is intentionally open-loop. Closed-loop evidence is a
separate live-engine driver: each subprocess reply is legality-checked and
applied before the next observation. It runs a generated competition match,
a funded build position, and a turn-800 contact position whose final action
must match the Python oracle and win in the real transition:

```bash
.venv-cpu/bin/python scripts/stage11_closed_loop.py \
  --weights /tmp/stage11-fixture-weights.bin --turns 250
```

## Recorded local evidence

All evidence below used the CPU test environment and local g++ 13.3.0. It does
not claim exact arena-compiler parity or trained-policy gameplay quality.

| Evidence | Result |
|---|---|
| Stage 11 suite | `make test-stage11`: 128 passed in 99.94 s. |
| Full repository | `make test`: 1,011 passed in 802.63 s. |
| Source-only target | Production and parity binaries compile from a temporary C++-source-only copy with `-O3 -std=c++17 -Wall -Wextra -Wpedantic -Wconversion -Wshadow`; CI repeats the clean build with `-Werror`. `build.sh` deliberately omits `-Werror` so a compiler-specific intake warning cannot turn a valid build into a forfeit. `ldd` finds no Python, JAX, CUDA, ONNX, or TensorFlow runtime. Clang also compiles the target with the production warning semantics. |
| Memory/contact | C++ replay matched all 6 Stage 1 scenarios and 180 frames. The 123-frame 18×21 contact scenario makes both persistent discovery fields nonzero; fixture SHA-256 is `3316b5048fa7744875d9902edad291a2dbd5c8e3f69834bba8549990e147d549`. |
| Python/C++ parity | All 16 Cartesian H×W pairs with each side in 18..21 passed. The all-56-tensor nonzero fixture covers every feature/scalar/mask, scalar embedding, stem, all six blocks, type hidden, raw heads, conditional/type log-probabilities, decoded/final actions, all eight D4 views, and exact tactical metadata. The 2- and 4-way subgroups pass independently on seat 1 at 21×19. The forced portable convolution matches the dispatched AVX2/FMA path. Frozen absolute tolerances remain `3e-7` features, `5e-6` traces, and `3e-6` heads/log-probabilities. |
| Tactical C++ differential | Resolver batches pass 464 cases: the 54-state domain across both seats and four fallback classes plus 32 wire/fuzz triples. Predictor batches pass 92,532 joints: 1,283 bounded pairs, 78,960 opponent-completeness pairs, all 12,288 Stage 9 seeded fuzz joints, and the isolated negative-index wrap case. Actions, move order, outcomes, and all five metadata fields are exact. |
| Aged trajectory | Seat-1 19×20 streaming parity compares every memory field, 31 planes, 16 scalars, all masks/log-probabilities, tactical metadata, and actions on all 64 ages 0..63, including refogged owner/army and remembered castle/general. Exact network-action agreement is 64/64; an 18-frame all-eight D4 replay is 18/18. The declared escape hatch is `1e-5` on the complete hierarchical action score; no observed action used it. |
| Four-mode full path | On core 0, all 1/2/4/8-way modes replayed 1,200 contiguous 18×21 frames with zero faults and zero illegal actions. Steady median/p95/p99/max were `3.460/4.681/6.753/12.166`, `6.632/8.220/9.815/14.283`, and `12.922/13.291/17.296/23.618` ms for 1/2/4. The final code-exact eight-way replay was `25.233/25.607/25.889/33.163` ms, leaving 124.111 ms of p99 margin below the 150 ms deadline. The guard was disabled and reported for raw timing. |
| Engaged full path | The separate six-frame workload has 5/5 post-discovery C++ engagements and 5/5 overrides with no parity mismatches. Final eight-way steady median/p95/p99/max were `25.144/25.421/25.459/25.469` ms. |
| Build decode | A build-biased validated export sent 2/2 legal build actions through the production C++ binary and benchmark harness. The ordinary fixture's quiet replay remains honestly recorded as 0 builds despite 551 build-eligible frames. |
| Closed loop | An eight-way fixture run applied every action to the live engine for 64/64 turns against the tracked expander: 14 moves changed state relative to a pass counterfactual, with zero faults, illegal actions, forfeits, or noncanonical passes and a 36.160 ms maximum reply. The focused build export creates a real castle, and the turn-800 C++ action exactly matches the Python tactical oracle and wins the engine transition. |

The benchmark used deterministic initialized fixture weights with SHA-256
`6923c8cd87fbe6a49d4472ef0f7a9be0723f88ff589f54ac8a383406ee0cadfa`.
They exercise the complete architecture and loader but are not trained and are
not a gameplay candidate.

## Open acceptance gates

The implementation, fixture parity, local clean build, tactical differential,
aged trajectory, strict protocol replay, legal build decode, closed-loop
fixture stress, and eight-way local latency gate are complete. Before claiming
the Stage 11 exit gate, preserve auditable artifacts for the remaining items:

- rebuild the source-only target under arena g++ 12.2 (or the live image) and
  rerun the parity/latency gates;
- export and validate the eventual trained champion rather than a deterministic
  initialized fixture;
- run retained full-game stress matches for that champion under the arena image
  and fidelity deadlines with zero faults, hangs, NaNs, or illegal actions.
