# Stage 0 — environments, constraints, and baselines

Recorded on 2026-08-02 America/Los_Angeles (2026-08-03 UTC) from commit
`949bfff` plus the Stage 0 worktree changes.

## Reproducible commands

The CPU correctness environment and CUDA training environment are deliberately
separate. Installing both JAX variants in one environment can make a nominal
CPU test silently load a CUDA plugin, or make a training run fall back to CPU.

```bash
make env-cpu
make test
make test-focused

make env-train
make env-report
make bench

make reference-build
make baseline
```

The Makefile enforces uv 0.9.18 and CPython 3.12.10. The two .txt files in
requirements/ are the direct input specifications; their corresponding .lock
files freeze every transitive package, and make lock regenerates them after a
deliberate spec change. The CPU lock starts from the exact library pins
published in competition/requirements.txt and selects the CPU-only PyTorch
wheel. The training lock selects JAX 0.11.0's CUDA 13 wheels and Optax 0.2.8.
The actor remains pure JAX, so no model framework is required. Both lock-created
environments pass uv pip check.

## Environment evidence

`make env-report` reported:

```text
Python: 3.12.10
JAX: 0.11.0
jaxlib: 0.11.0
Backend: gpu
JAX device 0: platform=gpu kind=NVIDIA GeForce RTX 3090 allocator_limit=17.67 GiB
NVIDIA GPU 0: NVIDIA GeForce RTX 3090, 24576 MiB, driver 595.84
```

The CPU test environment uses the arena's CPython 3.12.10, JAX/jaxlib 0.11.0
with the CPU backend, NumPy 2.4.6, pytest 9.1.1, and PyTorch 2.13.0+cpu. The
local compiler is g++ 13.3.0; the live arena documents g++ 12.2. make
reference-build uses git archive HEAD to export only tracked C++ agent sources,
then builds that export in a fresh temporary directory. Exact arena-compiler
parity remains part of the final submission rehearsal because g++ 12.2 is not
installed on this host.

## Correctness results

```text
.venv-cpu/bin/python -m pytest -q
114 passed

.venv-cpu/bin/python -m pytest -q \
  tests/test_memory_automaton.py tests/test_features.py \
  tests/test_symmetry.py tests/test_network.py
26 passed
```

The Stage 0 contract coverage also pins:

- all 16 `(H, W)` pairs in `18..21` are scheduled into a competition pool and
  retain their exact active dimensions after concatenation and shuffling;
- competition maps start without neutral castles;
- truncation is 1200 and deathtouch begins at turn 800;
- configured mountain density is 0.24–0.26 and 9–11 castle sites are generated;
- the generator can actually place the 26% upper bound without clipping it to
  25%.

The density is intentionally not reconstructed as a post-strip mountain
fraction. The generator first chooses `floor(density * H * W)` mountains, then
carves 9–11 of those cells into castles; competition mode strips those castles
to plain. The playable mountain fraction is therefore lower than 0.24–0.26 and
depends on dimensions and the sampled counts. Training must call the
competition preset rather than sampling from the headline density.

## RTX 3090 benchmark

Command: .venv-train/bin/python bench.py with seed 0. Both map generation and
environment stepping swept 512, 1024, 2048, 4096, and 8192. Step scans were 64
turns long. Every steady rate is the median of three samples lasting at least
0.5 seconds; the range shows the minimum and maximum sample. First-time
compile/warmup is separate and excluded from throughput.

| Map-pool size | Compile + first pool | Median boards/s | Sample range |
|---:|---:|---:|---:|
| 512 | 19.838 s | 16,451 | 16,159–16,696 |
| 1,024 | 20.180 s | 30,839 | 29,598–31,522 |
| 2,048 | 20.792 s | 55,707 | 54,576–56,595 |
| 4,096 | 20.840 s | 92,969 | 90,047–93,802 |
| 8,192 | 20.993 s | 101,437 | 100,074–101,977 |

| Step batch | Compile + first scan | Median steps/s | Sample range | Full 64-step history |
|---:|---:|---:|---:|---:|
| 512 | 1.364 s | 2,071,759 | 2,057,508–2,080,605 | 485.8 MiB |
| 1,024 | 1.341 s | 2,880,839 | 2,860,679–2,891,215 | 971.6 MiB |
| 2,048 | 1.381 s | 3,306,058 | 3,285,001–3,309,854 | 1,943.2 MiB |
| 4,096 | 1.346 s | 3,657,110 | 3,654,475–3,667,216 | 3,886.5 MiB |
| 8,192 | 1.444 s | 3,748,939 | 3,746,159–3,751,987 | 7,773.0 MiB |

All ten requested measurements completed, and the first generated pool at each
measured size had zero initial castles. Step actions are a dynamic JIT argument,
even though this baseline supplies pass values. Each scan returns and synchronizes the complete
TimeStep history, preventing XLA from deleting observation, reward, info, or
last-state work. The history sizes are logical output footprints, not peak
allocator measurements. These remain simulator-only results; actor-in-rollout
throughput belongs to Stage 3/5.

## Reference baseline

Seed 0 was played under `--mode competition` with the clean-built C++ expander
and bundled Python expander, then seat-swapped:

| Player 0 | Player 1 | Result | Turns | Castles built |
|---|---|---|---:|---:|
| C++ expander | Python expander | draw | 1200 | 0–0 |
| Python expander | C++ expander | draw | 1200 | 0–0 |

This is a build/protocol smoke baseline, not a statistically meaningful bot
evaluation. Held-out seed sets and confidence intervals are Stage 12 work.

## Live arena constraints

Reverified against the official documentation on 2026-08-02:

- [Bot evaluation interface](https://www.generals.bot/docs#bot-evaluation-interface):
  10 seconds for the first reply, then 150 ms wall-clock per reply; exactly one
  flushed action line per observation; a late, missing, or malformed reply is a
  pass plus one fault; stale replies are discarded; 50 faults forfeit the game;
  and a crash or process exit forfeits immediately. A correctly formatted but
  illegal game action becomes a pass without a runner fault.
- [Environment](https://www.generals.bot/docs#environment): CPython 3.12.10;
  CPU-only execution with one dedicated core per bot; a 2 GB hard memory cap;
  g++ 12.2 with C++17/20, make, cmake, and Eigen under
  /usr/include/eigen3; and unpacked limits of 512 MB and 10,000 files. The
  bot's HOME is writable. Build and matches have no network, so dependencies
  must be present in the image or shipped in the zip; offline vendoring is
  supported.
- [Submit](https://www.generals.bot/docs#submit): a directory zip no larger
  than 50 MB; `run.sh` is required and `build.sh` is optional.

The documentation does not publish a CPU model/ISA or a numeric process/thread
cap. “One dedicated core” is not treated as a documented one-thread rule. The
internal deployment target remains full-path p99 at or below 100 ms, leaving
50 ms of margin under the live deadline.

## Contract changes and remaining risk

Stage 0 does not change the wire, memory, feature, action, or model ABI. It adds
locked environment/benchmark commands and fast competition-preset tests. The
matchup runner now accepts a run.sh/build.sh from outside the repository, and
the baseline command rehearses a tracked-only temporary export.

Every `GameState` now carries its exact unpadded `(H, W)` as `grid_dims`.
Pool concatenation, shuffling, stepping, and auto-reset preserve that metadata,
so Stage 1 can derive the actor's active mask without guessing from synthetic
mountain padding. Unpadded deployment states default to their array shape.

The map generator did change: its static mountain-index capacity was
num_tiles // 4, which silently clipped density samples above 25% before castle
carving. The capacity now derives from the configured upper bound, and a
regression test proves a 26% request places 26 mountains on a 100-cell map. This
corrects competition seeds whose sampled pre-carve density exceeds 25%; the
result is recorded here rather than treated as a silent map-contract change.

The live constraints should be checked again before upload. The final C++
artifact must also be rebuilt under g++ 12.2 or the live image; this host's
successful g++ 13.3 build is a correctness gate, not a claim of exact toolchain
parity.
