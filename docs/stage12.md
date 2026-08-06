# Stage 12 — held-out evaluation and submission rehearsal

Updated 2026-08-05 America/Los_Angeles.

The Stage 12 implementation and local contract gates are in place. It freezes
held-out seed evidence, evaluates the shipping policy and its ablations in JAX,
replays a substantial paired-seat subset through exact subprocess boundaries,
binds both runners into one authenticated report, and rehearses the exact zip
artifact in a clean temporary tree.

This is not yet V1-readiness evidence. The repository has no trained champion
checkpoint, trained `weights.bin`, or real held-out result set. Exact g++ 12.2
and arena-image resource evidence, a clean full-suite run in that image, and
retained full-game subprocess/latency evidence for the trained artifact are
also absent. Fixture exports and quick profiles are wiring checks only.

## Implemented surfaces

| Surface | Responsibility |
|---|---|
| `training/final_evaluation.py` | Strict manifest, seed-domain, configuration, game-record, coverage, confidence-interval, and final-report contracts |
| `training/deployed_policy.py` | Shipping eight-way D4 policy and the exact no-build, no-tactical, and no-ensemble ablations |
| `scripts/stage12_evaluate.py` | Full JAX matrix, opponent loading, checkpoint hashing, optional C++ evidence merge, and authenticated evaluation envelope |
| `competition/subprocess_evaluation.py` | Live-engine, paired-seat subprocess games with legality, protocol, EOF, forfeit, and candidate-latency evidence |
| `scripts/stage12_cpp_evaluate.py` | Clean candidate build and substantial exact C++ scope, with immutable input/runtime provenance |
| `competition/submission_rehearsal.py` | Deterministic allowlisted zip, safe inspection/extraction, clean build, permissions, size limits, and EOF smoke |
| `scripts/stage12_rehearse.py` | Evaluation, benchmark, arena-constraint, checkpoint/export, source, archive, and final-gate binding |

Run the local Stage 12 contract suite with:

```bash
make test-stage12
```

`make test-focused` includes the same Stage 12 tests. Neither command produces
gameplay evidence or makes a fixture actor eligible.

## Freeze the evidence inputs

Keep the final inputs and outputs outside the submission source directory. Use
new paths for every candidate revision so an old report cannot be mistaken for
the current artifact. Keep them outside the repository as well: the full gate
requires a clean checkout. The examples use a sibling directory created with
`mkdir -p ../generals-bots-stage12-artifacts`.

1. The held-out manifest uses
   `generals-bots.final-evaluation-manifest` version 1. Each case explicitly
   records one unique `(seed, height, width)`; dimensions are 18 through 21.
   Freeze this manifest before looking at candidate results.
2. Seed evidence uses
   `generals-bots.final-evaluation-seed-evidence` version 1 and includes the
   raw seed lists for `training`, `curriculum`, `hard_mining`, and
   `model_selection`. Every held-out seed must be disjoint from every domain.
   The final envelope embeds this evidence, reconstructs the complete seed
   audit, and requires the candidate checkpoint's immutable initial training
   seed to appear in the training domain.
   The checkpoint stores that initial seed, but current checkpoints do not
   store exhaustive curriculum, hard-mining, or model-selection seed histories.
   Those three lists therefore remain an operator-produced audit from the
   retained training/evaluation logs; the schema detects overlap and tampering,
   but cannot infer an omitted historical seed.
3. The evaluation configuration uses
   `generals-bots.final-evaluation-config` version 1. It names the candidate,
   every opponent and category, minimum baselines and margin, minimum
   independent-board count, minimum C++ pair count, latency thresholds, and
   deterministic bootstrap settings. `minimum_baseline_ids` is the selected
   gate suite, while every opponent is still reported. A final-policy-eligible
   suite must contain exactly five configured `bundled` rows, include all five
   in `minimum_baseline_ids`, and include at least one configured `latest` or
   `protected` opponent. Their opponent IDs must be exactly `expander`,
   `harvester`, `hunter`, `pass`, and `random`, from the same pure script
   catalog re-exported as `population_collector.SCRIPT_NAMES`; the runner's
   separate bijection check also proves those five rows map to the matching
   script implementation exactly once.
   Bundled/scripted rows
   require the 95% clustered bootstrap lower bound to be strictly above the
   configured margin (whose final-policy floor is zero); selected
   latest/protected rows require it to be strictly above `-0.05`. Exploiter,
   hard, and ablation rows are report-only, even when named in the selected
   suite.
4. A full configuration represents all bundled, latest, protected, exploiter,
   hard, and ablation categories. Ablations are exactly `no_build`,
   `no_tactical`, and `no_ensemble`.
   Canonical JAX/C++ game records and the final-evaluation report are version 3.
   Each row carries one `action_trace_sha256` over the complete ordered stream
   of per-turn joint wire-action digests. The detailed digests live in
   authenticated streaming JSONL sidecars and are never embedded in the final
   report. Sidecars use fresh, non-overwriting output paths, so a failed rerun
   cannot invalidate an envelope that already references an older sidecar.
5. The JAX opponent catalog uses
   `generals-bots.stage12-opponent-catalog` version 1. It maps every
   non-ablation opponent ID to either a checkpoint or a bundled script. The
   bundled category represents `expander`, `harvester`, `hunter`,
   `random`, and `pass` exactly once; ablations are derived from the
   candidate and do not appear in the catalog.
6. The C++ opponent catalog uses
   `generals-bots.stage12-cpp-opponent-catalog` version 2. Its nonempty
   `opponents` list selects a subset of the configured
   latest/protected/exploiter/hard checkpoint opponents. Every full-run entry
   points to the same exact production source allowlist as the candidate,
   supplies its own authenticated actor export, uses ensemble 8, and has no
   environment overrides. Its separate `references` list contains
   `expander_cpp`, `expander_python`, and `expander_rust`, in that order, with
   each `run_sh` path. Those real bundled implementations are process-safety
   evidence and never require a matching JAX row. Candidate ablations remain
   in the large JAX matrix and cannot stand in for checkpoint actors in the
   C++ parity subset. The chosen
   manifest-board × opponent scope must meet `minimum_cpp_board_pairs`.
   Category meaning is also an operational selection boundary: freeze the
   latest/protected/exploiter/hard IDs against the retained Stage 10
   archive/promotion evidence before viewing final results. The evaluator binds
   the selected checkpoint files and actors exactly, but current Stage 10
   artifacts do not expose one machine-verifiable manifest for every one of
   those four labels.

Use canonical base checkpoints. A Stage 10 outer envelope must first be
exported through the Stage 10 tooling to the base `training.checkpoint`
contract. Export the exact candidate once:

```bash
.venv-cpu/bin/python scripts/stage11_export.py \
  --checkpoint ../generals-bots-stage12-artifacts/champion.ckpt \
  --output ../generals-bots-stage12-artifacts/weights.bin
```

Do not use `--fixture-seed` for a candidate. The evaluation and rehearsal
tools rehash protected inputs and bind the checkpoint actor to the exported
bytes; changing any input requires a new evidence run.

## Evaluation workflow

The paths below illustrate the artifact roles. Use immutable, candidate-specific
paths in the real run and inspect each command's `--help` before execution.

### 1. Run the statistical JAX matrix

```bash
.venv-cpu/bin/python scripts/stage12_evaluate.py \
  --candidate-checkpoint ../generals-bots-stage12-artifacts/champion.ckpt \
  --manifest ../generals-bots-stage12-artifacts/heldout-manifest.json \
  --config ../generals-bots-stage12-artifacts/evaluation-config.json \
  --seed-evidence ../generals-bots-stage12-artifacts/seed-evidence.json \
  --opponent-catalog ../generals-bots-stage12-artifacts/jax-opponents.json \
  --action-traces-output ../generals-bots-stage12-artifacts/jax-only.action-traces.jsonl \
  --output ../generals-bots-stage12-artifacts/jax-only.json \
  --require-jax-gate
```

The full profile evaluates every manifest board against every configured
opponent with the candidate in both seats. It fails closed on illegal or
non-finite policy output and reports wins/losses/draws, mean turns, seat and
dimension splits, opponent/category splits, and deterministic board-clustered
bootstrap intervals. Its canonical envelope hashes all checkpoints and source
inputs. `--quick` is deliberately final-gate ineligible.

### 2. Run the substantial exact subprocess subset

Build the bundled C++ and Rust reference executables first:

```bash
make reference-build
```

```bash
.venv-cpu/bin/python scripts/stage12_cpp_evaluate.py \
  --candidate-run-sh competition/agents/my_bot_cpp/run.sh \
  --candidate-weights ../generals-bots-stage12-artifacts/weights.bin \
  --candidate-checkpoint ../generals-bots-stage12-artifacts/champion.ckpt \
  --candidate-ensemble 8 \
  --compiler /arena/toolchain/bin/g++ \
  --manifest ../generals-bots-stage12-artifacts/heldout-manifest.json \
  --config ../generals-bots-stage12-artifacts/evaluation-config.json \
  --opponent-catalog ../generals-bots-stage12-artifacts/cpp-opponents.json \
  --action-traces-output ../generals-bots-stage12-artifacts/cpp-evidence.action-traces.jsonl \
  --output ../generals-bots-stage12-artifacts/cpp-evidence.json \
  --require-cpp-gate
```

For a full run, the candidate is copied as the production allowlist into a
clean temporary tree and built there. Each selected opponent is then run by
that same clean-built executable and exact source set with only its
checkpoint-bound actor export changed. The merged report requires every C++
opponent actor-export digest to equal the corresponding JAX checkpoint actor.
Every selected board/opponent pair is played in both seats through stdin/stdout
for the exact 1200-turn horizon or until terminal. Checkpoint parity is gated
on exact aggregate action-trace agreement. Matching aggregate hashes do not
open either trace sidecar. On a mismatch, each authenticated sidecar is scanned
exactly once. Selected JAX digests are packed into a temporary file and C++
rows are compared one at a time, reporting the first divergent turn and both
per-turn digests without retaining a systemic mismatch set in memory;
terminal score and turn-count differences are retained as diagnostics but do
not independently fail parity. Stage 11's
bounded numerical checks remain the authority for floating-point score parity.

The same clean-built candidate also plays every manifest board in both seats
against the bundled C++, Python, and Rust expander processes. These rows live
under `reference_records` and are explicitly non-parity evidence: terminal
outcomes are reported but do not need matching JAX outcomes. The independent
`reference_coverage` gate requires exact coverage, canonical protocol replies,
legal actions, no forfeits, clean EOF, and first-reply/steady-p99 limits for
both processes. Its provenance hashes every launcher, source file, build file,
and runtime binary needed by the three references.

The output retains unsafe outcomes rather than dropping them. Overall
eligibility requires both the checkpoint parity section and the process
reference section, the configured substantial pair count, an eight-way export
verified against a trained checkpoint, an arena-compatible g++ 12.2 clean
build, and a passing live runtime attestation for one CPU, at most 2 GiB,
loopback-only networking, and no accelerator devices.

The C++ catalog is how the exact suite selects a substantial subset; the JAX
catalog remains the complete statistical opponent set. Raw C++ row arrays and
`--quick` are accepted only for quick-profile wiring checks and cannot satisfy
the final gate.

### 3. Merge C++ evidence into the final evaluation

Rerun the JAX command with the same frozen inputs and add:

```text
--cpp-records ../generals-bots-stage12-artifacts/cpp-evidence.json
--action-traces-output ../generals-bots-stage12-artifacts/final-evaluation.action-traces.jsonl
--output ../generals-bots-stage12-artifacts/final-evaluation.json
```

The final `generals-bots.stage12-evaluation` envelope embeds the strict C++
evidence reference and requires the C++ candidate checkpoint/export identity
to match the JAX candidate. Each `--action-traces-output` path must be unused;
retain both JSONL sidecars with the evidence. Their
compact descriptors are embedded, but passing validation and rehearsal do not
read them. Confirm that the inner final-evaluation report has
all gates passing; `--require-jax-gate` checks the JAX portion, while the
rehearsal below enforces the complete merged gate.

## Benchmark and artifact rehearsal

Run the Stage 11 full-path benchmark on the exact candidate source and export,
in the arena image on one pinned CPU core. Keep the canonical JSON written to
stdout as the benchmark report:

```bash
.venv-cpu/bin/python scripts/stage11_benchmark.py \
  --agent competition/agents/my_bot_cpp/run.sh \
  --weights ../generals-bots-stage12-artifacts/weights.bin \
  --ensemble both \
  --frames 1200 \
  --cpu-core 0 \
  --compiler /arena/toolchain/bin/g++ \
  > ../generals-bots-stage12-artifacts/benchmark.json
```

The accepted version-3 report must cover both one-way and shipping eight-way
modes on the quiet 1200-frame and tactical engagement workloads, with no faults
or illegal actions, the same ten-file content manifest and export hash, a
g++ 12.2 build on one pinned core, a 10-second first-response bound, and steady
p99 no greater than 100 ms. It also embeds and validates the same live runtime
attestation contract used by the exact C++ evaluation.

Immediately before rehearsal, recheck the live competition documentation and
refresh `competition/arena_constraints.json`. Its exact values and
`verified_at` timestamp are accepted only for seven days. A fresh file is an
auditable snapshot, not proof that the local host reproduces the arena image.

Then freeze the upload:

```bash
.venv-cpu/bin/python scripts/stage12_rehearse.py \
  --source-directory competition/agents/my_bot_cpp \
  --weights ../generals-bots-stage12-artifacts/weights.bin \
  --checkpoint ../generals-bots-stage12-artifacts/champion.ckpt \
  --evaluation-report ../generals-bots-stage12-artifacts/final-evaluation.json \
  --benchmark-report ../generals-bots-stage12-artifacts/benchmark.json \
  --arena-constraints competition/arena_constraints.json \
  --compiler /arena/toolchain/bin/g++ \
  --archive ../generals-bots-stage12-artifacts/my_bot_cpp.zip \
  --report ../generals-bots-stage12-artifacts/rehearsal.json \
  --require-final-gate
```

The rehearsal stages exactly these archive members:

```text
my_bot_cpp/build.sh
my_bot_cpp/run.sh
my_bot_cpp/main.cpp
my_bot_cpp/agent.hpp
my_bot_cpp/memory.hpp
my_bot_cpp/features.hpp
my_bot_cpp/model.hpp
my_bot_cpp/tactical.hpp
my_bot_cpp/sha256.hpp
my_bot_cpp/weights.bin
```

It rejects extra files, symlinks, unsafe paths, wrong script permissions,
oversized archives or extraction, stale constraints, aliased input/output
paths, source drift, checkpoint/export/report mismatches, a non-g++ 12.2 build,
or an unclean EOF smoke. A full rehearsal automatically runs the complete test
suite with the exact requested compiler forced through both `PATH` and `CXX`.
The final report strictly reconstructs every gate and requires the compiler and
built-agent hashes from C++ evaluation, benchmark, correctness suite, and the
fresh archive rebuild to agree. Archive construction is deterministic; it is
reinspected immediately before and after report publication, and the report
records the archive, content-manifest, source, checkpoint, export, compiler,
benchmark, evaluation, and runtime-attestation hashes. Upload exactly the
reported archive; do not repack or mutate it after the report is written.

`--fixture-seed`, `--unverified`, and `--quick` exist for negative and
wiring tests. They cannot produce a trained, full-profile passing artifact.

## Open V1 gate

The implementation/local gates are complete, but the following required
evidence does not exist in this worktree:

- a trained champion checkpoint with positive training provenance and its
  matching exported `weights.bin`;
- a frozen, disjoint held-out manifest and real paired-seat JAX/C++ results
  that report the complete opponent matrix and pass the selected minimum
  baseline suite;
- retained operator audit evidence that the curriculum, hard-mining, and
  model-selection seed lists are exhaustive, and that the frozen checkpoint
  category labels correspond to the intended Stage 10 archive/promotion roles;
- an exact g++ 12.2 build and clean correctness/parity suite in the arena image;
- retained one-core, 2 GB, CPU-only/offline resource and full-game stress
  evidence for the trained shipping binary;
- a trained-artifact benchmark with documented p99 margin; and
- the final rehearsal report and checksum of the exact zip to upload.

Until all of those are recorded and the merged evaluation plus rehearsal gates
pass, Stage 12 and V1 submission readiness remain open.
